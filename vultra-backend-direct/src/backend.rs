use super::native::{Display, Pose};
use crate::atw::{Atw, Source};
use crate::{
    AetherPreset, AetherUniformBlock, DirectRenderer, Eye, Panorama, Surface, SurfaceEffect,
    Texture,
};
use ag_xrui_schema::theme::{PackagedSkyField, compile_installed_theme};
use anyhow::{Context, Result, ensure};
use ash::vk;
use hyperspace_scene::spatial::Frame;
use hyperspace_scene::{Geometry, SurfaceSource, backend::*};
use std::hash::{Hash, Hasher};
use std::{
    collections::BTreeMap,
    rc::Rc,
    time::{Duration, Instant},
};
use vultra_compositor::{
    environment::Environment,
    renderer::{AlphaView, DmabufStream, PanelImages, PanoramaTexture, SampledDmabuf},
    timeline,
};
use vultra_gpu::Gpu;

struct Sampler {
    gpu: Rc<Gpu>,
    handle: vk::Sampler,
}
impl Drop for Sampler {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_sampler(self.handle, None) }
    }
}

// All render inputs and both eyes refer to one fixed scene epoch. The producer
// retains its tile and DMA-BUF leases until every band has been submitted.
struct SceneJob {
    source: Source,
    eyes: [Eye; 2],
    plan: Rc<super::DrawPlan>,
    has_projections: bool,
    camera: Option<crate::qsp1::StereoCamera>,
    band: u32,
    count: u32,
    edges: Vec<u32>,
}

pub struct Backend {
    display: Rc<Display>,
    controllers: Option<crate::controllers::Controllers>,
    atlas: Option<crate::atw::OpticalAtlas>,
    pub controller_visuals: u8,
    pub optical_rays: Option<[Option<super::ControllerRay>; 2]>,
    replay_native_trace: Option<std::path::PathBuf>,
    trace_scan_cpu: bool,
    pub controller_hits: [Option<hyperspace_scene::spatial::RayFeedback>; 2],
    last_hand_mask: u8,
    replay_visuals: [Option<super::ControllerRay>; 2],
    atw: Option<Atw>,
    job: Option<SceneJob>,
    band_budget: crate::band_budget::BandBudget,
    strip_timers: [vultra_compositor::gpu_timing::Timer; 2],
    measured_strips: [Option<(i64, crate::band_budget::Strip)>; 2],
    capture: Option<crate::atw_capture::Capture>,
    focus_id: Option<String>,
    scene_ready: bool,
    last_native_latch: i64,
    retire_recovery: bool,
    pub opaque_session: Option<u64>,
    pub overlay_session: Option<u64>,
    revision: u64,
    gpu: Rc<Gpu>,
    profile: DeviceCapabilityProfile,
    renderer: DirectRenderer,
    last_companion: Option<xr_agent_avatar::Presentation>,
    pub streams: DmabufStream,
    tiles: PanelImages,
    sampled: [Vec<SampledDmabuf>; 2],
    sampler: Sampler,
    panoramas: [Option<PanoramaTexture>; 3],
    packaged_materials: [Option<AetherUniformBlock>; 3],
    passthrough_material: AetherUniformBlock,
    camera: Option<crate::qsp1::Camera>,
    pano_from: Option<(usize, f32)>,
    pano_to: Option<usize>,
    pano_changed: Instant,
    previous: AetherUniformBlock,
    next: AetherUniformBlock,
    changed: Instant,
    pub dim_environment: Option<bool>,
    stationary_anchor: Option<([Pose; 2], i64)>,
    pub display_period_ns: i64,
    pub last_head: Option<([f32; 3], [f32; 4])>,
    still_glass: BTreeMap<String, (Frame, Instant)>,
    pub frames: u64,
}

fn preset(sky: Sky) -> AetherPreset {
    match sky {
        Sky::Clear | Sky::Lingtou => AetherPreset::Lingtou,
        Sky::Qingkong => AetherPreset::Qingkong,
        Sky::Liuxia => AetherPreset::Liuxia,
        Sky::Xingye => AetherPreset::Xingye,
    }
}

fn panorama_slot(sky: Sky) -> Option<usize> {
    match sky {
        Sky::Qingkong => Some(0),
        Sky::Liuxia => Some(1),
        Sky::Xingye => Some(2),
        Sky::Clear | Sky::Lingtou => None,
    }
}

impl Backend {
    /// Force native frames only while the isolated pose stream is active.
    pub fn measure_native_replay(&mut self, trace: std::path::PathBuf) {
        self.replay_native_trace = Some(trace);
        if std::env::var("XR_SHELL_GPU_TIMING").as_deref() == Ok("1") {
            self.renderer.native_timers = Some(std::array::from_fn(|_|
                vultra_compositor::gpu_timing::Timer::new(Rc::clone(&self.gpu))));
        }
    }

    pub fn new(
        display: Rc<Display>,
        panorama_path: Option<&std::path::Path>,
        camera_path: Option<&std::path::Path>,
        initial_sky: Sky,
        host_keyboard_pointer: bool,
    ) -> Result<Self> {
        let gpu = display.gpu()?;
        let streams = DmabufStream::new(Rc::clone(&gpu), AlphaView::Unorm, true);
        let (vertices, indices) = display.mesh();
        let mut renderer = DirectRenderer::new(
            Rc::clone(&gpu),
            [display.info.render_pass, display.overwrite_target(0)?.0],
            vertices,
            indices,
            display
                .info
                .eyes
                .map(|e| (e.first_index, e.index_count, e.rotation)),
            display.openxr_enabled(),
            camera_path.is_some(),
            display.atw,
        )?;
        renderer.mirrored = display.mirrored();
        let policy = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .anisotropy_enable(gpu.anisotropy > 1.)
            .max_anisotropy(gpu.anisotropy.clamp(1., 4.))
            .max_lod(vk::LOD_CLAMP_NONE);
        let sampler = Sampler {
            handle: unsafe { gpu.device.create_sampler(&policy, None)? },
            gpu: Rc::clone(&gpu),
        };
        let f = display.info.eyes[0].tan_fov;
        let angle = |a: f32, b: f32| {
            FieldOfView::degrees((a.atan() - b.atan()).abs().to_degrees() as f64)
                .map_err(anyhow::Error::msg)
        };
        let profile = DeviceCapabilityProfile {
            form_factor: if display.additive { FormFactor::TetheredArGlasses } else { FormFactor::StandaloneHmd },
            tracking_dof: if display.info.position_tracking_supported != 0 {
                TrackingDof::Six
            } else {
                TrackingDof::Three
            },
            horizontal: angle(f[1], f[0])?,
            vertical: angle(f[2], f[3])?,
            supported_blend_modes: vec![if display.additive { BlendMode::Additive } else { BlendMode::Opaque }],
            input_capabilities: if host_keyboard_pointer {
                vec![Input::HostKeyboardPointer]
            } else {
                Vec::new()
            },
        };
        let tiles = PanelImages::new(Rc::clone(&gpu));
        let initial = if display.additive { AetherPreset::Jingtou } else { preset(initial_sky) }.uniform();
        let panorama = panorama_path
            .map(|p| PanoramaTexture::load(Rc::clone(&gpu), p))
            .transpose()?;
        let camera = camera_path
            .map(|path| crate::qsp1::Camera::open(&display, Rc::clone(&gpu), path))
            .transpose()?;
        let atlas = (display.atw || !host_keyboard_pointer)
            .then(|| crate::atw::OpticalAtlas::new(&gpu, &display)).transpose()?;
        let controllers = if host_keyboard_pointer {
            None
        } else {
            Some(crate::controllers::Controllers::new(Rc::clone(&gpu), display.controller_pass()?,
                atlas.as_ref().unwrap().optics())?)
        };
        let atw = display.atw.then(|| Atw::new(&gpu, &display)).transpose()?;
        Ok(Self {
            capture: if atw.is_some() {
                crate::atw_capture::Capture::configured()?
            } else {
                None
            },
            controllers, atlas, controller_visuals: 3, optical_rays: None, controller_hits: [None; 2], last_hand_mask: 0, replay_visuals: [None; 2],
            atw,
            replay_native_trace: None,
            trace_scan_cpu: std::env::var("XR_SHELL_SCAN_CPU_TIMING").as_deref() == Ok("1"),
            job: None,
            band_budget: Default::default(),
            strip_timers: std::array::from_fn(|_| vultra_compositor::gpu_timing::Timer::with_enabled(Rc::clone(&gpu), display.atw)),
            measured_strips: [None; 2],
            focus_id: None,
            scene_ready: true,
            last_native_latch: 0,
            retire_recovery: false,
            opaque_session: None,
            overlay_session: None,
            revision: 0,
            camera,
            panoramas: [panorama, None, None],
            packaged_materials: [None; 3],
            passthrough_material: AetherPreset::Lingtou.uniform(),
            pano_from: None,
            pano_to: None,
            pano_changed: Instant::now(),
            display,
            gpu,
            profile,
            renderer,
            last_companion: None,
            streams,
            tiles,
            sampled: Default::default(),
            sampler,
            previous: initial,
            next: initial,
            changed: Instant::now(),
            dim_environment: None,
            stationary_anchor: None,
            display_period_ns: 0,
            last_head: None,
            still_glass: BTreeMap::new(),
            frames: 0,
        })
    }
    pub fn aether_settled(&self) -> bool {
        self.changed.max(self.pano_changed).elapsed() >= Duration::from_millis(600)
    }

    pub fn scene_locked(&self) -> bool {
        self.job.is_some()
    }
    pub fn invalidate_scene(&mut self) -> Result<()> {
        if self.job.take().is_some() {
            self.display.hold_inputs(false);
            self.display.drain()?;
        }
        if let Some(atw) = &mut self.atw {
            atw.invalidate();
        }
        Ok(())
    }

    pub fn prepare_scan(&mut self, focus: Option<&str>, scene_ready: bool, revision: u64) {
        self.focus_id = focus.map(str::to_owned);
        self.scene_ready = scene_ready;
        self.revision = revision;
    }
    pub fn finish(&mut self) -> Result<()> {
        self.display.hold_inputs(false);
        self.display.drain()?;
        if let Some(c) = &mut self.capture {
            c.retire(0)?;
            c.retire(1)?;
        }
        self.streams.release_dmabufs()?;
        self.streams.drain()
    }
    pub fn last_companion(&self) -> Option<xr_agent_avatar::Presentation> {
        self.last_companion
    }
    pub fn load_panorama(&mut self, sky: Sky, manifest: &std::path::Path) -> Result<()> {
        let slot = panorama_slot(sky).context("only virtual skies can own a panorama")?;
        let environment = Environment::load(manifest)?;
        let theme = manifest.with_file_name("theme.json");
        let (descriptor, material) =
            compile_installed_theme(&theme, Some(environment.linear_envelope()))?;
        ensure!(
            descriptor.id.as_str() == preset(sky).id(),
            "Aether theme {} does not match its preset",
            descriptor.id.as_str()
        );
        ensure!(
            matches!(
                &descriptor.sky_field,
                PackagedSkyField::Equirectangular(texture) if texture.sha256 == environment.sha256
                    && texture.width == environment.width && texture.height == environment.height
            ),
            "Aether descriptor and environment disagree on the panorama"
        );
        let uniform = with_material(preset(sky), material);
        self.panoramas[slot] = Some(PanoramaTexture::from_environment(
            Rc::clone(&self.gpu),
            environment,
        )?);
        self.packaged_materials[slot] = Some(uniform);
        Ok(())
    }

    pub fn load_passthrough_material(&mut self, theme: &std::path::Path) -> Result<()> {
        let (descriptor, material) = compile_installed_theme(theme, None)?;
        ensure!(
            descriptor.id.as_str() == AetherPreset::Lingtou.id()
                && matches!(descriptor.sky_field, PackagedSkyField::Passthrough),
            "Lingtou requires a passthrough descriptor"
        );
        self.passthrough_material = with_material(AetherPreset::Lingtou, material);
        Ok(())
    }

    pub fn has_panorama(&self, sky: Sky) -> bool {
        panorama_slot(sky).is_some_and(|slot| self.panoramas[slot].is_some())
    }

    pub fn restore_aether(&mut self, scene: &Scene, generated: Option<AetherUniformBlock>) {
        let uniform = generated.unwrap_or_else(|| self.uniform(scene.theme));
        self.previous = uniform;
        self.next = uniform;
        self.pano_to = panorama_slot(scene.theme).filter(|_| scene.panorama_visible);
        self.pano_from = self.pano_to.map(|slot| (slot, 1.));
    }

    fn uniform(&self, sky: Sky) -> AetherUniformBlock {
        if self.display.additive { return AetherPreset::Jingtou.uniform(); }
        if sky == Sky::Lingtou {
            return self.passthrough_material;
        }
        panorama_slot(sky)
            .and_then(|slot| self.packaged_materials[slot])
            .unwrap_or_else(|| preset(sky).uniform())
    }

    fn panorama_at(&self, now: Instant) -> Option<(usize, f32)> {
        let t = (now.duration_since(self.pano_changed).as_secs_f32() / 0.6).min(1.);
        match (self.pano_from, self.pano_to) {
            (Some((id, weight)), Some(next)) if id == next => {
                Some((id, weight + (1. - weight) * t))
            }
            (Some((id, weight)), None) => Some((id, weight * (1. - t))),
            (None, Some(id)) => Some((id, t)),
            (Some((id, weight)), Some(_)) if t < 0.5 => Some((id, weight * (1. - 2. * t))),
            (Some(_), Some(next)) => Some((next, 2. * t - 1.)),
            (None, None) => None,
        }
    }
    fn eyes(&self, poses: [Pose; 2]) -> [Eye; 2] {
        std::array::from_fn(|i| {
            let o = self.display.info.eyes[i];
            let [x, y, w, h] = o.viewport;
            Eye {
                rotation: poses[i].rotation,
                origin: if self.renderer.mirrored {
                    std::array::from_fn(|j| (poses[0].position[j] + poses[1].position[j]) * 0.5)
                } else {
                    poses[i].position
                },
                fov: o.tan_fov,
                panel_rotation: o.rotation,
                viewport: vk::Rect2D {
                    offset: vk::Offset2D {
                        x: x as i32,
                        y: y as i32,
                    },
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                },
                first_index: o.first_index,
                index_count: o.index_count,
            }
        })
    }
    fn surfaces(
        &mut self,
        geometry: &[Geometry],
        now: Instant,
        slot: usize,
        target: Option<&str>,
        frame_time_ns: i64,
    ) -> Result<Vec<Surface>> {
        let mut islands = BTreeMap::new();
        let bare_glass = |g: &Geometry| {
            g.source == SurfaceSource::AnalyticGlass && g.radius == 0. && g.border == 0.
        };
        self.still_glass
            .retain(|id, _| geometry.iter().any(|g| g.id == *id && bare_glass(g)));
        let mut surfaces = Vec::new();
        for g in geometry {
            let mut chroma = None;
            let (view, coverage) = match &g.source {
                SurfaceSource::ShadowMask => continue,
                SurfaceSource::AnalyticGlass => (None, Default::default()),
                SurfaceSource::ImportedBuffer(id) => {
                    let sample = self.streams.sample(id)?;
                    let view = sample.view();
                    chroma = sample.chroma();
                    let coverage = hyperspace_scene::coverage::AlphaCoverage {
                        solid: sample.opaque_cells(),
                        texel_uv: sample.texel_uv(),
                        encoding: if sample.opaque() {
                            hyperspace_scene::coverage::SampleEncoding::Opaque
                        } else {
                            hyperspace_scene::coverage::SampleEncoding::SrgbPremultiplied
                        },
                        ..Default::default()
                    };
                    self.sampled[slot].push(sample);
                    (Some(view), coverage)
                }
                SurfaceSource::PanelRaster => {
                    let (view, coverage) = self.tiles.sample(&g.id)?;
                    (Some(view), coverage)
                }
            };
            let mut island = None;
            if bare_glass(g) {
                let frozen = match self.still_glass.get_mut(&g.id) {
                    Some(record) => record,
                    None => self
                        .still_glass
                        .entry(g.id.to_owned())
                        .or_insert((g.frame, now)),
                };
                if frozen.0 != g.frame {
                    *frozen = (g.frame, now);
                }
                // Beyond the WM's 4 m grab range, a patch unchanged for a full
                // theme transition can participate in exact same-island joins.
                let far = self.last_head.is_some_and(|(eye, _)| {
                    eye.iter()
                        .zip(g.frame.position)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f32>()
                        > 16.
                });
                let index = islands.len() as u64;
                let id = *islands.entry(&g.group).or_insert(index);
                island = Some(crate::IslandPatch::new(
                    id,
                    far && now.duration_since(frozen.1) >= Duration::from_millis(600),
                ));
            }
            surfaces.push(Surface {
                footer_plane: g.footer_plane,
                coverage,
                island,
                frame: g.frame,
                corner_radius_px: g.radius,
                glass_edge: g.border > 0.,
                effect: SurfaceEffect::deixis(&g.id, target, frame_time_ns),
                tint: if view.is_some() { [1.; 4] } else { g.tint },
                texture: view.map(|view| Texture {
                    chroma,
                    view,
                    sampler: self.sampler.handle,
                }),
            });
        }
        Ok(surfaces)
    }
}

fn with_material(
    preset: AetherPreset,
    material: ag_xrui_schema::theme::CompiledGlass,
) -> AetherUniformBlock {
    let mut uniform = preset.uniform();
    uniform.glass = material.glass;
    uniform.foreground = material.foreground;
    uniform.accent = material.accent;
    uniform.optics[3] = material.inner_shadow_attenuation;
    uniform
}

impl CompositorBackend for Backend {
    type Error = anyhow::Error;
    fn capabilities(&self) -> &DeviceCapabilityProfile {
        &self.profile
    }
    fn present(&mut self, scene: &Scene) -> Result<()> {
        self.present_with_aether(scene, self.uniform(scene.theme))
    }
}

impl Backend {
    /// Isolated input is a render-only source here. The physical input seat
    /// and haptics never consume these model poses or trigger indicators.
    pub fn set_replay_visuals(
        &mut self,
        sample: Option<(u64, [xr_component_ipc::debug_replay::Hand; 2])>,
    ) -> Result<()> {
        use xr_component_ipc::debug_replay::{Hand, Head, MAX_AGE_NS};
        ensure!(
            self.display.isolated_replay(),
            "virtual controller models require an isolated replay"
        );
        self.replay_visuals = sample.map_or([None; 2], |(time, hands)| {
            hands.map(|h| {
                // A neutral sample in the wire format has no hand in the scene.
                if h == Hand::default() || !h.valid() {
                    return None;
                }
                let [x, y, z] = h.direction;
                let orientation = Head {
                    angles: [
                        (-x).atan2(-z).to_degrees(),
                        y.clamp(-1., 1.).asin().to_degrees(),
                        0.,
                    ],
                    position: h.origin,
                }
                .rotation();
                Some(super::ControllerRay {
                    received_ns: time,
                    expires_ns: time.saturating_add(MAX_AGE_NS),
                    origin: h.origin,
                    direction: h.direction,
                    trigger: f32::from(h.trigger),
                    grip: Pose {
                        rotation: orientation,
                        position: h.origin,
                    },
                    aim_orientation: orientation,
                    controls_valid: 1,
                    ..Default::default()
                })
            })
        });
        Ok(())
    }

    pub fn present_with_aether(
        &mut self,
        scene: &Scene,
        next_theme: AetherUniformBlock,
    ) -> Result<()> {
        if std::mem::take(&mut self.retire_recovery) {
            // An expensive native desktop recovery is already on the scan
            // queue. Retire it before acquiring another scan and latching the
            // next pose. This path never holds external projection images.
            self.display.drain()?;
        }
        let f = self.display.begin()?;
        let slot = f.slot as usize;
        self.renderer.retire(slot)?;
        if let Some((frame, strip)) = self.measured_strips[slot].take()
            && let Ok([producer, warp]) = self.strip_timers[slot].intervals(&mut [0; 3])
        {
            self.band_budget.measured(strip, producer as i64, warp as i64);
            eprintln!("DIRECT_BAND_TIMING scan={frame} producer_ns={producer:.0} warp_ns={warp:.0}");
        }
        if let Some(c) = &mut self.capture {
            c.retire(slot)?;
        }
        if let Some(atlas) = &mut self.atlas {
            atlas.upload_optics(f.cmd);
        }
        let capture_request = self.capture.as_ref().map(crate::atw_capture::Capture::request).transpose()?.flatten();
        let query = if let Some(controller) = &mut self.controllers {
            controller.prepare_queries(f.cmd, slot, f.id, capture_request.is_some())?
        } else { None };
        self.sampled[slot].clear();
        self.tiles.retire(slot);
        for pano in self.panoramas.iter_mut().flatten() {
            pano.record_upload(f.cmd, slot)?;
        }
        if let Some(panels) = scene.updated_panels {
            let tile_ids: std::collections::BTreeSet<_> = scene
                .surfaces
                .iter()
                .filter(|g| g.source == SurfaceSource::PanelRaster)
                .map(|g| g.id.as_str())
                .collect();
            self.tiles
                .update(f.cmd, slot, panels, |id| tile_ids.contains(id))?;
        }
        let now = Instant::now();
        let session = self.display.opaque_session();
        if self.opaque_session != session {
            if let Some(atw) = &mut self.atw { atw.invalidate(); }
            self.job = None;
            self.display.hold_inputs(false);
            self.band_budget = Default::default();
            self.measured_strips.fill(None);
            self.opaque_session = session;
        }
        let immersive = session.is_some();
        let pure = immersive && self.overlay_session != session;
        let target = scene.companion.and_then(CompanionScene::deictic_target);
        let mut surfaces = self.surfaces(if pure { &[] } else {scene.surfaces}, now, slot, target, f.predicted_ns)?;
        if self.next != next_theme {
            self.previous = self
                .previous
                .transition(&self.next, now.duration_since(self.changed));
            self.next = next_theme;
            self.changed = now;
        }
        let mut theme = self
            .previous
            .transition(&self.next, now.duration_since(self.changed));
        let next = if scene.panorama_visible {
            panorama_slot(scene.theme)
        } else {
            None
        };
        if self.pano_to != next {
            self.pano_from = self.panorama_at(now).filter(|(_, weight)| *weight > 0.);
            self.pano_to = next;
            self.pano_changed = now;
        }
        if scene.theme == Sky::Lingtou {
            // A closed tap or missing recorded pose leaves the real-world background black.
            theme.sky = [[0.; 4]; 3];
            self.pano_from = None;
        }
        if immersive { theme.sky = [[0.; 4]; 3]; }
        let panorama = self.panorama_at(now).filter(|_| !immersive).and_then(|(slot, blend)| {
            let p = self.panoramas[slot].as_ref().filter(|_| blend > 0.)?;
            Some(Panorama {
                texture: Texture {
                    chroma: None,
                    view: p.view(),
                    sampler: p.sampler(),
                },
                yaw_radians: p.yaw(),
                blend,
            })
        });
        let camera_selected = !immersive && scene.theme == Sky::Lingtou;
        let camera = if immersive {
            if let Some(source) = &self.camera { source.set_visible(false); }
            None
        } else if let Some(job) = &self.job {
            job.camera
        } else if let Some(source) = &self.camera {
            source.set_visible(camera_selected);
            if camera_selected {
                source.prepare(f.cmd, f.slot)?
            } else {
                None
            }
        } else {
            None
        };
        let clear = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0., 0., 0., if self.atw.is_some() { 0. } else { 1. }],
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.,
                    stencil: 0,
                },
            },
        ];
        let (overwrite_pass, overwrite_fb) = self.display.overwrite_target(f.image_index)?;
        let device = &self.gpu.device;
        let extent = self.display.info.extent;
        let depth_pass = self.display.info.render_pass;
        let panel = vk::Rect2D {
            offset: Default::default(),
            extent,
        };
        let begin_area = |overwrite, area| {
            let (render_pass, fb, values): (_, _, &[vk::ClearValue]) = if overwrite {
                (overwrite_pass, overwrite_fb, &[])
            } else {
                (depth_pass, f.framebuffer, &clear)
            };
            let info = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(fb)
                .render_area(area)
                .clear_values(values);
            unsafe { device.cmd_begin_render_pass(f.cmd, &info, vk::SubpassContents::INLINE) };
        };
        let begin = |overwrite| begin_area(overwrite, panel);
        let trace_cpu = self.trace_scan_cpu && self.display.isolated_replay();
        let cpu = || if trace_cpu { timeline::thread_cpu() } else { 0 };
        self.renderer.plan_profile = trace_cpu.then(super::PlanProfile::default);
        let first_cpu = cpu();
        let (mut flags, poses) = self.display.latch()?;
        let mut latch_ns = timeline::now();
        let first_latched_cpu = cpu();
        let (mut new_job_cpu, mut band_record_cpu, mut band_copy_cpu) = (0, 0, 0);
        let (mut relatch_cpu, mut scan_record_cpu) = (0, 0);
        let projections = if poses.is_some() {
            self.display.projections()?
        } else {
            None
        };
        if let Some(projections) = &projections {
            eprintln!(
                "DIRECT_OPENXR frame_id={} projection_layers={}",
                f.id, projections.count
            );
        }
        let mut scan_poses = poses;
        // Optical aim uses the same calibrated beam and endpoint, without a controller body.
        let visuals = if self.optical_rays.is_some() { self.controller_visuals & 2 } else { self.controller_visuals };
        let read_hands = || std::array::from_fn(|side| {
            if pure || poses.is_none() || self.controllers.is_none() || visuals == 0 { return None; }
            if self.display.isolated_replay() {
                let now = timeline::now() as u64;
                self.replay_visuals[side].filter(|r| r.received_ns <= now && now <= r.expires_ns)
            } else if let Some(rays) = self.optical_rays {
                rays[side].filter(|r| r.expires_ns > timeline::now() as u64)
            } else {
                self.display.controller_ray(side as u32)
            }
        });
        let mut hands: [Option<super::ControllerRay>; 2] = read_hands();
        // The acquisition path checked freshness at decode. The scanout target
        // can be later, especially if the application missed a display period.
        let target_ns = u64::try_from(f.predicted_ns.max(latch_ns))?;
        let camera = camera.filter(|pair| poses.is_some() && pair.fresh_at(target_ns));
        self.dim_environment = camera.map(|pair| pair.dim);
        if camera_selected {
            if let Some(pair) = &camera {
                eprintln!(
                    "DIRECT_QSP1 frame_id={} fresh=1 left_age_ns={} right_age_ns={}",
                    f.id,
                    target_ns - pair.received_ns[0],
                    target_ns - pair.received_ns[1]
                );
            } else {
                eprintln!("DIRECT_QSP1 frame_id={} fresh=0", f.id);
            }
        }
        let mut scan = self
            .atw
            .as_ref()
            .map(|_| self.display.scanout())
            .transpose()?;
        self.display_period_ns = scan.as_ref().map_or(f.period_ns, |s| s.physical_period_ns);
        if let Some(status) = &scan
            && status.gpu_valid != 0
        {
            self.band_budget.completed(status.completed_frame, status.completed_gpu_ns as i64);
        }
        let mature = self
            .atw
            .as_mut()
            .zip(scan.as_ref())
            .and_then(|(atw, scan)| atw.mature(scan));
        let video = surfaces.iter().any(|s| s.texture.is_some_and(|t| t.chroma.is_some()));
        let focus = scene
            .surfaces
            .iter()
            .filter(|g| g.source != SurfaceSource::ShadowMask)
            .zip(&surfaces)
            .find(|(g, _)| {
                g.id.strip_prefix("window:") == self.focus_id.as_deref() && self.focus_id.is_some()
            })
            .map(|(_, s)| *s)
            .filter(|s| s.texture.is_some_and(|t| t.chroma.is_none()) && s.frame.curve == 0.);
        let mut identity = std::collections::hash_map::DefaultHasher::new();
        self.focus_id.hash(&mut identity);
        let focus_key = identity.finish();
        self.renderer.atw_focus = focus.and_then(|s| Some((s.frame, s.texture?.view)));
        // Both A/B arms preheat the ordinary desktop. Force native frames
        // only while the isolated runner owns its immutable trajectory.
        let replay_native_scenes = self.replay_native_trace.as_ref().is_some_and(|trace| trace.is_file());
        let mut fresh = None;
        let mut copy_native_history = false;
        let mut warped = None;
        let mut reuse_fallback = false;
        let mut reuse_reject_mask = crate::atw::NO_MATURE;
        let mut band_report = None;
        let mut timed_strip = None;
        let mut warp_stats = crate::atw::WarpStats::default();
        let (stats, companion) = if let Some(poses) = poses {
            let eyes = self.eyes(poses);
            let companion = self
                .renderer
                .append_companion(scene.companion.filter(|_| !immersive), &eyes, &mut surfaces);
            let centre =
                std::array::from_fn(|i| (poses[0].position[i] + poses[1].position[i]) * 0.5);
            self.last_head = Some((centre, poses[0].rotation));
            let physical = scan.as_ref().map_or(f.period_ns, |s| s.physical_period_ns);
            let full_cost = self.atw.as_ref().map_or(0, |a| a.last_scene_gpu_ns as i64);
            let settled = !video && !camera_selected
                && projections.is_none()
                && now.duration_since(self.changed) >= Duration::from_millis(600)
                && now.duration_since(self.pano_changed) >= Duration::from_millis(600)
                && scene.companion.and_then(|c| c.deictic_target()).is_none();
            let static_source = mature.is_some_and(|(old, _)| {
                settled
                    && old.settled
                    && old.revision == self.revision
                    && f.predicted_ns.saturating_sub(old.predicted) < 350_000_000
                    && old.near(&poses, 0.10, 0.0003)
                    && old.presentation.map(|p| (p.model, p.halo_progress))
                        == companion.map(|p| (p.model, p.halo_progress))
            });
            // A full-frame probe goes on the display queue. Run it only after
            // motion settles, at most once per second between completed jobs.
            let anchor = self.stationary_anchor.get_or_insert((poses, latch_ns));
            if !crate::atw::poses_near(&anchor.0, &poses, 0.10, 0.0003) {
                *anchor = (poses, latch_ns);
            }
            let refresh_estimate = latch_ns - anchor.1 >= 500_000_000
                && self.job.is_none() && self.scene_ready
                && projections.is_none() && !camera_selected
                && mature.is_some_and(|(old, _)| old.near(&poses, 0.10, 0.0003))
                && latch_ns - self.last_native_latch >= 1_000_000_000;
            // The scene worker owns UI changes, not head motion. Its latest
            // immutable scene can be drawn natively from fresh 6DoF eye poses
            // while the next UI tick is still running.
            let motion = mature.map(|(old, _)| {
                let (angle, pivot) = crate::atw::turn_delta(&old.poses, &poses);
                crate::atw::HistoryMotion {
                    age: f.predicted_ns.saturating_sub(old.predicted),
                    angle,
                    pivot,
                }
            });
            let fast_entry = motion.is_some_and(|m| m.age > 0 &&
                (m.angle * 1e9 >= 60. * m.age as f32 || m.pivot * 1e9 >= 0.1 * m.age as f32));
            // A retired sky-facing redraw cannot certify the next scan's
            // cost during rapid entry into a multi-window desktop.
            let changing_view = fast_entry && projections.is_none() && !camera_selected &&
                surfaces.iter().filter(|s| s.texture.is_some()).take(2).count() == 2;
            self.renderer.native_probe = (replay_native_scenes && self.renderer.native_timers.is_some()).then_some(f.id);
            let fits = immersive || replay_native_scenes || !changing_view && self.atw.as_ref().is_none_or(|a| a.native_fits(physical, projections.is_some() || camera_selected));
            let waiting_for_scene = !self.scene_ready && !fits;
            let pending_history = scan.as_ref().is_some_and(|status| {
                self.atw.as_ref().is_some_and(|atw| atw.history_pending(status.completed_frame))
            });
            let prefetch = motion.is_some_and(|m| m.refresh());
            let writable = mature.and_then(|(source,_)| {
                self.atw.as_ref()?.writable_target(source.frame, scan.as_ref()?.completed_frame)
            });
            let produce = !refresh_estimate && self.job.is_none() && writable.is_some()
                && self.scene_ready && (!static_source || prefetch) && !fits;
            let native_readback = self.job.is_none() && capture_request.as_deref()
                .is_some_and(|request| request.split_whitespace().next() == Some("scene"));
            let reuse = mature.filter(|(old, _)| {
                use crate::atw::{CAMERA, FOCUS, READBACK, REFRESH, SESSION, VIDEO};
                let motion = motion.expect("motion measured for mature source");
                reuse_reject_mask = motion.reject()
                    | (SESSION * u32::from(immersive))
                    | (READBACK * u32::from(native_readback))
                    | (FOCUS * u32::from(old.focus_key != focus_key || old.focus != focus.map(|s| s.frame)))
                    | (CAMERA * u32::from(old.camera_until != 0 && old.camera_until <= f.predicted_ns))
                    | (VIDEO * u32::from(video && motion.age >= 12 * physical))
                    | (REFRESH * u32::from(refresh_estimate || replay_native_scenes));
                let pending = self.job.is_some() || pending_history;
                (reuse_reject_mask == 0 && (static_source || pending || waiting_for_scene || produce))
                    || motion.keep_in_flight(reuse_reject_mask, pending || produce, fits)
            });
            reuse_fallback = !replay_native_scenes && reuse.is_none() && mature.is_some()
                && (self.job.is_some() || pending_history || waiting_for_scene || produce);
            // A queued clean history can suppress a duplicate transfer, but
            // only a retired image returned by mature() can supply a warp.
            let same_history = |old: &crate::atw::Source| {
                settled && old.settled && old.revision == self.revision
                    && old.focus_key == focus_key && old.focus == focus.map(|s| s.frame)
                    && old.presentation.map(|p| (p.model, p.halo_progress))
                        == companion.map(|p| (p.model, p.halo_progress))
            };
            let recent_history = self.atw.as_ref().and_then(Atw::latest_submitted_source)
                .is_some_and(|old| same_history(&old)
                    && f.predicted_ns.saturating_sub(old.predicted) < 3 * physical
                    && old.near(&poses, 4.5, 0.012));
            // A probe coming out of sustained warp should measure the actual
            // native draw. Its existing retired source remains usable if the
            // probe is slow. The next native draw can refresh that history.
            let probing_with_history = refresh_estimate && mature.is_some_and(|(old, _)| {
                same_history(&old) && f.predicted_ns.saturating_sub(old.predicted) < 600_000_000
                    && crate::atw::within_turn(&old.poses, &poses)
            });
            copy_native_history = !immersive && self.atw.is_some() && reuse.is_none()
                && !recent_history && !probing_with_history;
            self.retire_recovery = reuse_fallback && copy_native_history && !immersive
                && projections.is_none() && !camera_selected
                && self.job.as_ref().is_none_or(|job| !job.has_projections && job.camera.is_none());
            let capturing = copy_native_history || produce;
            let clear = if self.atw.is_some() && capturing {
                self.renderer
                    .focus_core(&eyes, focus.as_ref(), &surfaces, projections.is_some())
            } else {
                [Default::default(); 2]
            };
            let source = Source {
                revision: self.revision,
                settled,
                clear,
                presentation: companion,
                sensor_ns: scan.as_ref().map_or(0, |s| s.sensor_sample_ns),
                packets: scan.as_ref().map_or(0, |s| s.tracker_packets),
                frame: f.id,
                predicted: f.predicted_ns,
                read: latch_ns,
                poses,
                focus: focus.map(|s| s.frame),
                focus_key,
                camera_until: camera.as_ref().map_or(0, |c| {
                    *c.received_ns.iter().min().unwrap() as i64 + 150_000_000
                }),
            };
            let stats = if let Some((old, view)) = reuse {
                if produce {
                    let start = cpu();
                    let along_x = eyes[0].panel_rotation[2] != 0.;
                    let side = if along_x { extent.width } else { extent.height };
                    let plan = Rc::new(self.renderer.prepare_plan(&eyes, &surfaces, &theme, panorama,
                                                                  projections.as_ref(), camera.as_ref())?);
                    self.band_budget.observe_scene(plan.band_work(along_x,side), full_cost);
                    let count = self.band_budget.band_count(
                        physical, full_cost, projections.is_some() || camera_selected,
                    );
                    // Delayed measurements from empty sky underestimate the
                    // first window strip after a fast turn. Keep two history
                    // generations inside the emergency angular envelope.
                    let count = if video {
                        count.min(4)
                    } else if fast_entry && projections.is_none() && !camera_selected {
                        let ceiling = ((300_000_000 / physical.max(1) - 1) / 2).clamp(2, 24) as u32;
                        count.max(8.min(ceiling))
                    } else { count };
                    let edges = self.band_budget.boundaries(count, side, self.display.ffr_enabled);
                    let count = edges.len() as u32 - 1;
                    self.atw.as_mut().unwrap().reserve(writable.expect("selected producer target"));
                    self.job = Some(SceneJob {
                        source,
                        eyes,
                        plan,
                        has_projections: projections.is_some(),
                        camera,
                        band: 0,
                        count,
                        edges,
                    });
                    self.display.hold_inputs(true);
                    new_job_cpu = cpu() - start;
                }
                if let Some(job) = &mut self.job {
                    // Follow the calibrated native mesh rows. Both eyes then
                    // submit only triangles that can reach this panel strip.
                    let along_x = job.eyes[0].panel_rotation[2] != 0.;
                    let side = if along_x { extent.width } else { extent.height };
                    let edge = |i: u32| job.edges[i as usize];
                    let start = edge(job.band);
                    let end = edge(job.band + 1);
                    let width = end - start;
                    let mut region = panel;
                    if along_x {
                        region.offset.x = start as i32;
                        region.extent.width = width;
                    } else {
                        region.offset.y = start as i32;
                        region.extent.height = width;
                    }
                    self.renderer.producer_clip = Some(region);
                    self.strip_timers[slot].begin(f.cmd);
                    let start_cpu = cpu();
                    let strip_stats = self.renderer.record_band(
                        f.cmd, slot, &job.eyes, extent, &job.plan,
                        |overwrite| begin_area(overwrite, region),
                    )?;
                    unsafe {
                        device.cmd_end_render_pass(f.cmd);
                    }
                    band_record_cpu = cpu() - start_cpu;
                    self.renderer.producer_clip = None;
                    job.band += 1;
                    let complete = job.band == job.count;
                    let start_cpu = cpu();
                    self.atw.as_mut().unwrap().copy(
                        f.cmd,
                        scan.as_ref().unwrap().image,
                        job.source,
                        f.id,
                        region,
                        complete,
                    );
                    band_copy_cpu = cpu() - start_cpu;
                    band_report = Some((job.source.frame, job.band, job.count, strip_stats, start, end));
                    self.strip_timers[slot].mark(f.cmd, 1);
                    timed_strip = Some(crate::band_budget::Strip { start, end, extent: side });
                    if complete {
                        self.job = None;
                        self.display.hold_inputs(false);
                    }
                }
                // Planning and recording a source strip can cross several
                // tracker packets. Sample again immediately before the scan draw.
                let mut warp_pose = poses;
                if band_report.is_some() {
                    let start_cpu = cpu();
                    let (latest_flags, latest) = self.display.latch()?;
                    // The first latch already certified this scan. A missing second
                    // packet must not invalidate it or discard the completed strip.
                    if let Some(pose) = latest {
                        flags = latest_flags;
                        warp_pose = pose;
                        scan_poses = Some(pose);
                        latch_ns = timeline::now();
                    }
                    let sample = self.display.scanout()?;
                    let status = scan.as_mut().unwrap();
                    status.sensor_sample_ns = sample.sensor_sample_ns;
                    status.tracker_packets = sample.tracker_packets;
                    relatch_cpu = cpu() - start_cpu;
                }
                let start_cpu = cpu();
                let latest_eyes = self.eyes(warp_pose);
                hands = read_hands();
                begin(true);
                warp_stats = self.renderer.warp(
                    f.cmd, slot, &latest_eyes, old, view, self.atw.as_mut().unwrap(),
                    self.atlas.as_ref().unwrap(), 1,
                    focus.as_ref(), panorama, &theme, extent,
                )?;
                scan_record_cpu = cpu() - start_cpu;
                warped = Some(old);
                warp_stats.scan
            } else {
                if !crate::atw::compatible_job(reuse_reject_mask) {
                    self.job = None;
                }
                self.display.hold_inputs(self.job.is_some());
                fresh = Some(source);
                self.last_native_latch = latch_ns;
                let start_cpu = cpu();
                let native_stats = self.renderer
                    .record(
                        f.cmd,
                        slot,
                        &eyes,
                        &surfaces,
                        &theme,
                        panorama,
                        projections.as_ref(),
                        camera.as_ref(),
                        extent,
                        begin,
                    )
                    .context("record direct optical mesh")?;
                scan_record_cpu = cpu() - start_cpu;
                native_stats
            };
            (stats, companion)
        } else {
            self.job = None;
            self.display.hold_inputs(false);
            begin(false);
            // Present a clear panel during tracking loss. A later valid pose must
            // still pass the original age, position, orientation and focus checks.
            // Retired images remain immutable across a missed tracker packet.
            self.stationary_anchor = None;
            self.last_head = None;
            (crate::VisibilityStats::default(), None)
        };
        let end_scan_cpu = cpu();
        let visible_hands = hands.iter().enumerate().fold(0u8, |mask, (i,h)| mask | (u8::from(h.is_some()) << i));
        let controller_eyes = scan_poses.map(|poses| self.eyes(poses));
        let draw_hands = || {
            if let (Some(controller), Some(eyes)) = (&self.controllers, &controller_eyes) {
                controller.draw(device, f.cmd, eyes, &hands, query, visuals, &self.controller_hits);
            }
        };
        unsafe { self.gpu.device.cmd_end_render_pass(f.cmd) };
        self.renderer.native_probe = None;
        if self.renderer.native_samples[slot] == Some(f.id) {
            self.renderer.native_timers.as_ref().unwrap()[slot].mark(f.cmd, 2);
        }
        if let (Some(atw), Some(scan), Some(src)) = (&mut self.atw, &scan, fresh) {
            atw.submitted_native(f.id);
            if copy_native_history {
                atw.copy_native(f.cmd, scan.image, src, f.id, panel, self.job.is_some(),
                                mature.map(|(old, _)| old.frame));
            }
        }
        if visible_hands != 0 {
            // Native history has already been captured clean. Load scanout colour
            // and clear its transient depth for late tracked geometry only.
            let controller = self.controllers.as_ref().unwrap();
            let area = controller.render_area(self.atlas.as_ref().unwrap(), controller_eyes.as_ref().unwrap(),
                &hands, &self.controller_hits, visuals);
            let info = vk::RenderPassBeginInfo::default().render_pass(controller.pass)
                .framebuffer(self.display.controller_target(f.image_index)?).render_area(area).clear_values(&clear);
            unsafe {
                // Reload completed panel colour and order reuse of any shared D16 view.
                // After a history copy the panel transfer read must also finish
                // before this pass transitions the scanout image and writes it.
                use vk::{AccessFlags as A, PipelineStageFlags as S};
                let depth = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
                let stages = S::COLOR_ATTACHMENT_OUTPUT | depth;
                let mut src_stages = stages;
                let mut src_access = A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
                if copy_native_history {
                    src_stages |= S::TRANSFER;
                    src_access |= A::TRANSFER_READ;
                }
                let barrier = vk::MemoryBarrier::default().src_access_mask(src_access)
                    .dst_access_mask(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE |
                                     A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE);
                device.cmd_pipeline_barrier(f.cmd, src_stages, stages, vk::DependencyFlags::empty(),
                    &[barrier], &[], &[]);
                device.cmd_begin_render_pass(f.cmd, &info, vk::SubpassContents::INLINE);
            }
            draw_hands();
            unsafe { device.cmd_end_render_pass(f.cmd); }
        }
        let end_hands_cpu = cpu();
        if query.is_some() {
            self.controllers.as_mut().unwrap().submitted_queries(slot, visible_hands, visuals);
        }
        if visible_hands != self.last_hand_mask || (visible_hands != 0 && self.frames % 72 == 0) {
            eprintln!("DIRECT_CONTROLLERS frame={} hands={} visuals={} stereo={} path={} source={}",
                f.id,visible_hands,visuals, if visible_hands != 0 {2} else {0},
                if warped.is_some() {"warp"} else {"native"},
                if self.display.isolated_replay() {"isolated-replay"} else if self.optical_rays.is_some() {"hands"} else {"physical"});
            self.last_hand_mask = visible_hands;
        }
        if let Some(scan) = &scan {
            if let Some(strip) = timed_strip && self.strip_timers[slot].enabled() {
                self.strip_timers[slot].mark(f.cmd, 2);
                self.measured_strips[slot] = Some((f.id, strip));
            } else if timed_strip.is_some() || (warped.is_some() && band_report.is_none()) {
                self.band_budget.submitted(f.id, timed_strip);
            }

            if let Some((source, band, count, stats, start, end)) = band_report {
                eprintln!(
                    "DIRECT_ATW_BAND scan={} source={} band={} total={} published={} start={} end={} draws={} opaque_cores={} culled_scissor_px={} union_culled_px={}",
                    f.id,
                    source,
                    band,
                    count,
                    u8::from(band == count), start, end, stats.optical_draws, stats.opaque_cores, stats.culled_scissor_pixels, stats.union_culled_pixels
                );
            }
            let src = warped.or(fresh);
            if let (Some(c), Some(src), Some(poses), Some(request)) = (&mut self.capture, src, scan_poses, capture_request.as_deref()) {
                c.record(
                    &self.gpu,
                    &self.display,
                    &f,
                    scan,
                    src,
                    poses,
                    latch_ns,
                    if warped.is_some() { "warp" } else { "scene" },
                    self.renderer.atw_focus.is_some(),
                    request,
                )?;
            }
            eprintln!(
                "DIRECT_ATW frame={} mode={} source_frame={} source_prediction_ns={} prediction_ns={} source_latch_ns={} latch_ns={} tracked={} completed_frame={} completed_ns={} gpu_valid={} completed_gpu_ns={} counter_valid={} vblank={} sensor_sample_ns={} tracker_packets={} source_sensor_ns={} source_packets={} angle_degrees={:.6} reuse_fallback={} reuse_reject_mask={} native_probe={} focus_original={} focus_core_left_px={} focus_core_right_px={} scene_revision={} source_revision={} hidden_left_px={} hidden_right_px={} ffr_available={} ffr_enabled={} history_copy={} warp_identity_eyes={} warp_moving_panorama_eyes={}",
                f.id,
                if warped.is_some() {
                    "warp"
                } else if fresh.is_some() {
                    "scene"
                } else {
                    "untracked"
                },
                src.map_or(-1, |s| s.frame),
                src.map_or(0, |s| s.predicted),
                f.predicted_ns,
                src.map_or(0, |s| s.read),
                latch_ns,
                u8::from(scan_poses.is_some()),
                scan.completed_frame,
                scan.completed_ns,
                scan.gpu_valid,
                scan.completed_gpu_ns,
                scan.counter_valid,
                scan.counter,
                scan.sensor_sample_ns,
                scan.tracker_packets,
                src.map_or(0, |s| s.sensor_ns),
                src.map_or(0, |s| s.packets),
                src.zip(scan_poses).map_or(0., |(s, p)| {
                    let q = crate::atw::relative(s.poses[0].rotation, p[0].rotation);
                    (2. * q[..3]
                        .iter()
                        .map(|n| n * n)
                        .sum::<f32>()
                        .sqrt()
                        .atan2(q[3].abs()))
                    .to_degrees()
                }),
                u8::from(reuse_fallback),
                reuse_reject_mask,
                u8::from(replay_native_scenes),
                u8::from(self.renderer.atw_focus.is_some()),
                warp_stats.focus_pixels[0],
                warp_stats.focus_pixels[1],
                self.revision,
                src.map_or(0, |s| s.revision),
                warp_stats.hidden_pixels[0],
                warp_stats.hidden_pixels[1],
                u8::from(self.display.ffr_available),
                u8::from(self.display.ffr_enabled),
                u8::from(copy_native_history), warp_stats.identity_eyes, warp_stats.moving_panorama_eyes
            );
        }
        if let Some(profile) = self.renderer.plan_profile {
            let total = cpu() - first_cpu;
            let telemetry = total - (end_hands_cpu - first_cpu);
            eprintln!("DIRECT_SCAN_CPU frame={} total_ns={} first_latch_ns={} new_job_ns={} band_record_ns={} band_copy_ns={} relatch_ns={} scan_record_ns={} history_and_hands_ns={} telemetry_ns={} plan_regions_ns={} plan_descriptors_ns={} plan_layers_ns={} plan_builds={} plan_binds={}",
                f.id, total, first_latched_cpu - first_cpu, new_job_cpu, band_record_cpu, band_copy_cpu,
                relatch_cpu, scan_record_cpu, end_hands_cpu - end_scan_cpu, telemetry, profile.regions_ns, profile.descriptors_ns, profile.layers_ns, profile.builds, profile.binds);
        }
        self.display.present()?;
        self.last_companion = warped.map_or(companion, |s| s.presentation);
        self.frames += 1;
        eprintln!(
            "DIRECT_FRAME frame_id={} opaque_app={} system_overlay={} nv12={} image={} predicted_ns={} period_ns={} latch_ns={} pose_flags={} overwrite_panel={} visible={} panel_upload_bytes={} copy_regions={} sky_upload_bytes={} joined_static={} occluded_l={} occluded_r={} generic_windows={} planar_windows={} opaque_cores={} full_rgb_windows={} culled_scissor_px={} union_culled_px={} opaque_colour_px={} constant_field_px={} constant_triangle_px={} draws={} ordered_draws={} split_draws={} rank_draws={} submitted_indices={} busiest_region={} transition_ms={} surface_px_l={} surface_px_r={} sky_px_l={} sky_px_r={} depth_planes={} companion_model={} companion_halo={}",
            f.id,
            u8::from(immersive),
            u8::from(immersive && !pure),
            u8::from(video),
            f.image_index,
            f.predicted_ns,
            f.period_ns,
            latch_ns,
            flags,
            u8::from(stats.overwrites_panel),
            stats.visible,
            self.tiles.bytes_uploaded,
            self.tiles.copy_regions,
            self.panoramas
                .iter()
                .flatten()
                .map(PanoramaTexture::bytes_uploaded)
                .sum::<u64>(),
            stats.joined_static_patches,
            stats.occluded[0],
            stats.occluded[1],
            stats.generic_windows,
            stats.planar_windows,
            stats.opaque_cores,
            stats.full_rgb_windows,
            stats.culled_scissor_pixels,
            stats.union_culled_pixels,
            stats.opaque_colour_pixels,
            stats.constant_field_pixels,
            stats.constant_triangle_pixels,
            stats.optical_draws,
            stats.ordered_draws,
            stats.split_draws,
            stats.rank_draws,
            stats.submitted_indices,
            stats.busiest_region,
            now.duration_since(self.changed).as_millis(),
            stats.surface_pixels[0],
            stats.surface_pixels[1],
            stats.sky_pixels[0],
            stats.sky_pixels[1],
            stats.depth_planes,
            self.last_companion.map_or("none", |p| match p.model {
                xr_agent_avatar::Model::Crystal => "crystal",
                xr_agent_avatar::Model::Bird => "bird",
                xr_agent_avatar::Model::Porcelain => "porcelain",
                xr_agent_avatar::Model::Dot => "light",
                xr_agent_avatar::Model::Capsule => "capsule",
                xr_agent_avatar::Model::Halo => "halo",
            }),
            u8::from(
                self.last_companion
                    .is_some_and(|p| p.halo_progress.is_some())
            ),
        );
        Ok(())
    }
}

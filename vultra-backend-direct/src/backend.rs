use super::native::{Display, Pose};
use crate::{AetherPreset, AetherUniformBlock, DirectRenderer, Eye, Panorama, Surface, Texture};
use anyhow::{Context, Result};
use ash::vk;
use hyperspace_scene::spatial::Frame;
use hyperspace_scene::{Geometry, SurfaceSource, backend::*};
use std::{
    collections::BTreeMap,
    rc::Rc,
    time::{Duration, Instant},
};
use vultra_compositor::{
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

pub struct Backend {
    display: Rc<Display>,
    gpu: Rc<Gpu>,
    profile: DeviceCapabilityProfile,
    renderer: DirectRenderer,
    pub streams: DmabufStream,
    tiles: PanelImages,
    sampled: [Vec<SampledDmabuf>; 2],
    sampler: Sampler,
    panorama: Option<PanoramaTexture>,
    camera: Option<crate::qsp1::Camera>,
    pano_from: f32,
    pano_to: f32,
    pano_changed: Instant,
    previous: AetherUniformBlock,
    next: AetherUniformBlock,
    selected: Sky,
    changed: Instant,
    pub last_head: Option<([f32; 3], [f32; 4])>,
    still_glass: BTreeMap<String, (Frame, Instant)>,
    pub frames: u64,
}

fn uniform(sky: Sky) -> AetherUniformBlock {
    match sky {
        Sky::Clear | Sky::Lingtou => {
            let mut clear = AetherPreset::Qingkong.uniform();
            clear.sky = [[0.0; 4]; 3];
            return clear;
        }
        Sky::Qingkong => AetherPreset::Qingkong,
        Sky::Liuxia => AetherPreset::Liuxia,
        Sky::Xingye => AetherPreset::Xingye,
    }
    .uniform()
}

impl Backend {
    pub fn new(
        display: Rc<Display>,
        panorama_path: Option<&std::path::Path>,
        camera_path: Option<&std::path::Path>,
        initial_sky: Sky,
        host_keyboard_pointer: bool,
    ) -> Result<Self> {
        let gpu = display.gpu()?;
        let streams = DmabufStream::new(Rc::clone(&gpu), AlphaView::Unorm);
        let (vertices, indices) = display.mesh();
        let renderer = DirectRenderer::new(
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
        )?;
        let policy = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .anisotropy_enable(gpu.anisotropy > 1.)
            .max_anisotropy(gpu.anisotropy.max(1.))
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
            form_factor: FormFactor::StandaloneHmd,
            tracking_dof: if display.info.position_tracking_supported != 0 {
                TrackingDof::Six
            } else {
                TrackingDof::Three
            },
            horizontal: angle(f[1], f[0])?,
            vertical: angle(f[2], f[3])?,
            supported_blend_modes: vec![BlendMode::Opaque],
            input_capabilities: if host_keyboard_pointer {
                vec![Input::HostKeyboardPointer]
            } else {
                Vec::new()
            },
        };
        let tiles = PanelImages::new(Rc::clone(&gpu));
        let initial = uniform(initial_sky);
        let panorama = panorama_path
            .map(|p| PanoramaTexture::load(Rc::clone(&gpu), p))
            .transpose()?;
        let camera = camera_path
            .map(|path| crate::qsp1::Camera::open(&display, Rc::clone(&gpu), path))
            .transpose()?;
        Ok(Self {
            camera,
            panorama,
            pano_from: 0.,
            pano_to: 0.,
            pano_changed: Instant::now(),
            display,
            gpu,
            profile,
            renderer,
            streams,
            tiles,
            sampled: Default::default(),
            sampler,
            previous: initial,
            next: initial,
            selected: initial_sky,
            changed: Instant::now(),
            last_head: None,
            still_glass: BTreeMap::new(),
            frames: 0,
        })
    }
    pub fn finish(&mut self) -> Result<()> {
        self.display.drain()?;
        self.streams.release_dmabufs()?;
        self.streams.drain()
    }
    fn eyes(&self, poses: [Pose; 2]) -> [Eye; 2] {
        std::array::from_fn(|i| {
            let o = self.display.info.eyes[i];
            let [x, y, w, h] = o.viewport;
            Eye {
                rotation: poses[i].rotation,
                origin: poses[i].position,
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
    ) -> Result<Vec<Surface>> {
        let mut islands = BTreeMap::new();
        let bare_glass = |g: &Geometry| {
            g.source == SurfaceSource::AnalyticGlass && g.radius == 0. && g.border == 0.
        };
        self.still_glass
            .retain(|id, _| geometry.iter().any(|g| g.id == *id && bare_glass(g)));
        let mut surfaces = Vec::new();
        for g in geometry {
            let (view, coverage) = match &g.source {
                SurfaceSource::ShadowMask => continue,
                SurfaceSource::AnalyticGlass => (None, Default::default()),
                SurfaceSource::ImportedBuffer(id) => {
                    let sample = self.streams.sample(id)?;
                    let view = sample.view();
                    let coverage = hyperspace_scene::coverage::AlphaCoverage {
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
                coverage,
                island,
                frame: g.frame,
                corner_radius_px: g.radius,
                glass_edge: g.border > 0.,
                tint: if view.is_some() { [1.; 4] } else { g.tint },
                texture: view.map(|view| Texture {
                    view,
                    sampler: self.sampler.handle,
                }),
            });
        }
        Ok(surfaces)
    }
}

impl CompositorBackend for Backend {
    type Error = anyhow::Error;
    fn capabilities(&self) -> &DeviceCapabilityProfile {
        &self.profile
    }
    fn present(&mut self, scene: &Scene) -> Result<()> {
        let f = self.display.begin()?;
        let slot = f.slot as usize;
        self.renderer.retire(slot)?;
        self.sampled[slot].clear();
        self.tiles.retire(slot);
        if let Some(pano) = &mut self.panorama {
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
        let surfaces = self.surfaces(scene.surfaces, now, slot)?;
        if self.selected != scene.theme {
            self.previous = self
                .previous
                .transition(&self.next, now.duration_since(self.changed));
            self.next = uniform(scene.theme);
            self.changed = now;
            self.selected = scene.theme;
        }
        let mut theme = self
            .previous
            .transition(&self.next, now.duration_since(self.changed));
        let blend_at = |from: f32, to: f32, elapsed: Duration| {
            from + (to - from) * (elapsed.as_secs_f32() / 0.6).min(1.)
        };
        let mut blend = blend_at(
            self.pano_from,
            self.pano_to,
            now.duration_since(self.pano_changed),
        );
        let next = f32::from(u8::from(scene.panorama_visible));
        if self.pano_to != next {
            self.pano_from = blend;
            self.pano_to = next;
            self.pano_changed = now;
            blend = self.pano_from;
        }
        if scene.theme == Sky::Lingtou {
            // A closed tap or missing recorded pose leaves the real-world background black.
            theme.sky = [[0.; 4]; 3];
        }
        let panorama = self
            .panorama
            .as_ref()
            .filter(|_| scene.theme != Sky::Lingtou && blend > 0.)
            .map(|p| Panorama {
                texture: Texture {
                    view: p.view(),
                    sampler: p.sampler(),
                },
                yaw_radians: p.yaw(),
                blend,
            });
        let camera_selected = scene.theme == Sky::Lingtou;
        let camera = if let Some(source) = &self.camera {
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
                    float32: [0., 0., 0., 1.],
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
        let begin = |overwrite| {
            let (render_pass, fb, values): (_, _, &[vk::ClearValue]) = if overwrite {
                (overwrite_pass, overwrite_fb, &[])
            } else {
                (depth_pass, f.framebuffer, &clear)
            };
            let info = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(fb)
                .render_area(vk::Rect2D {
                    offset: Default::default(),
                    extent,
                })
                .clear_values(values);
            unsafe { device.cmd_begin_render_pass(f.cmd, &info, vk::SubpassContents::INLINE) };
        };
        let (flags, poses) = self.display.latch()?;
        let latch_ns = timeline::now();
        // The acquisition path checked freshness at decode. The scanout target
        // can be later, especially if the application missed a display period.
        let target_ns = u64::try_from(f.predicted_ns.max(latch_ns))?;
        let camera = camera.filter(|pair| poses.is_some() && pair.fresh_at(target_ns));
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
        let stats = if let Some(poses) = poses {
            let eyes = self.eyes(poses);
            let centre =
                std::array::from_fn(|i| (poses[0].position[i] + poses[1].position[i]) * 0.5);
            self.last_head = Some((centre, poses[0].rotation));
            self.renderer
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
                .context("record direct optical mesh")?
        } else {
            begin(false);
            self.last_head = None;
            crate::VisibilityStats::default()
        };
        unsafe { self.gpu.device.cmd_end_render_pass(f.cmd) };
        self.display.present()?;
        self.frames += 1;
        eprintln!(
            "DIRECT_FRAME frame_id={} image={} predicted_ns={} period_ns={} latch_ns={} pose_flags={} overwrite_panel={} visible={} panel_upload_bytes={} copy_regions={} sky_upload_bytes={} joined_static={} draws={} ordered_draws={} submitted_indices={} busiest_region={} transition_ms={} surface_px_l={} surface_px_r={} sky_px_l={} sky_px_r={}",
            f.id,
            f.image_index,
            f.predicted_ns,
            f.period_ns,
            latch_ns,
            flags,
            u8::from(stats.overwrites_panel),
            stats.visible,
            self.tiles.bytes_uploaded,
            self.tiles.copy_regions,
            self.panorama.as_ref().map_or(0, |p| p.bytes_uploaded()),
            stats.joined_static_patches,
            stats.optical_draws,
            stats.ordered_draws,
            stats.submitted_indices,
            stats.busiest_region,
            now.duration_since(self.changed).as_millis(),
            stats.surface_pixels[0],
            stats.surface_pixels[1],
            stats.sky_pixels[0],
            stats.sky_pixels[1]
        );
        Ok(())
    }
}

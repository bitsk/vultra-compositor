// SPDX-License-Identifier: GPL-3.0-or-later
//! Rectilinear Vulkan stereo output and explicit DMA-BUF encoder handoff.

mod output;
#[cfg(feature = "vaapi")]
pub mod vaapi;

use anyhow::{Context, Result, ensure};
use ash::vk;
use hyperspace_scene::{
    SurfaceSource,
    backend::{BlendMode, CompositorBackend, DeviceCapabilityProfile, FormFactor, Scene, Sky},
    coverage::{AlphaCoverage, SampleEncoding},
};
use output::{Output, color};
use std::{
    os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd},
    rc::Rc,
};
use vultra_backend_direct::{
    AetherPreset, DirectRenderer, Eye, Panorama, Surface, SurfaceEffect, Texture,
};
use vultra_compositor::renderer::{
    AlphaView, DmabufStream, PanelImages, PanoramaTexture, SampledDmabuf,
};
use vultra_gpu::Gpu;
use xr_component_ipc::{DmabufFormat, DmabufImage};

const SYNC_FD: vk::ExternalSemaphoreHandleTypeFlags = vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD;

/// A fresh, side-by-side AR24 image with linear premultiplied RGB stored through
/// the sRGB transfer function. A missing acquire FD denotes already completed
/// Vulkan work. The encoder consumes both eye rectangles without optical warp.
pub struct StereoFrame {
    pub image: DmabufImage,
    pub eye_rects: [[u32; 4]; 2],
    pub acquire: Option<OwnedFd>,
}

/// The encoder returns either a Linux sync_file signaling after all image reads,
/// or proof by synchronous completion that it has finished using the image.
pub enum EncoderRelease {
    Pending(OwnedFd),
    Complete,
}

/// A WiVRn encoder adapter negotiates modifier, plane count and dimensions before
/// constructing the backend, then consumes exported image FDs through this API.
pub trait Encoder {
    fn submit(&mut self, frame: StereoFrame) -> Result<EncoderRelease>;
    fn finish(&mut self) -> Result<()>;
}

#[derive(Clone, Copy)]
pub struct View {
    pub rotation_xyzw: [f32; 4],
    pub position: [f32; 3],
    /// Left, right, up and down tangents in rectilinear optical coordinates.
    pub fov: [f32; 4],
}

struct Queue {
    gpu: Rc<Gpu>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    wait: vk::Semaphore,
    signal: vk::Semaphore,
    sampler: vk::Sampler,
    external: ash::khr::external_semaphore_fd::Device,
    in_flight: bool,
}

impl Queue {
    fn new(gpu: Rc<Gpu>) -> Result<Self> {
        let d = &gpu.device;
        let mut queue = Self {
            gpu: Rc::clone(&gpu),
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            wait: vk::Semaphore::null(),
            signal: vk::Semaphore::null(),
            sampler: vk::Sampler::null(),
            external: ash::khr::external_semaphore_fd::Device::new(&gpu.instance, d),
            in_flight: false,
        };
        unsafe {
            let mut caps = vk::ExternalSemaphoreProperties::default();
            gpu.instance
                .get_physical_device_external_semaphore_properties(
                    gpu.physical,
                    &vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(SYNC_FD),
                    &mut caps,
                );
            ensure!(
                caps.external_semaphore_features.contains(
                    vk::ExternalSemaphoreFeatureFlags::IMPORTABLE
                        | vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
                ),
                "Vulkan device lacks bidirectional sync_file handoff"
            );
            queue.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                    .queue_family_index(gpu.family),
                None,
            )?;
            queue.cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(queue.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            queue.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            queue.wait = d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
            let mut handle = vk::ExportSemaphoreCreateInfo::default().handle_types(SYNC_FD);
            queue.signal = d.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut handle),
                None,
            )?;
            queue.sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .anisotropy_enable(gpu.anisotropy > 1.)
                    .max_anisotropy(gpu.anisotropy.max(1.))
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )?;
        }
        Ok(queue)
    }

    fn retire(&mut self) -> Result<()> {
        if self.in_flight {
            unsafe {
                self.gpu
                    .device
                    .wait_for_fences(&[self.fence], true, u64::MAX)?
            };
            self.in_flight = false;
        }
        Ok(())
    }

    fn begin(&mut self, image: vk::Image, initial: bool) -> Result<()> {
        let d = &self.gpu.device;
        let (src, dst, old) = if initial {
            (
                vk::QUEUE_FAMILY_IGNORED,
                vk::QUEUE_FAMILY_IGNORED,
                vk::ImageLayout::UNDEFINED,
            )
        } else {
            (
                vk::QUEUE_FAMILY_FOREIGN_EXT,
                self.gpu.family,
                vk::ImageLayout::GENERAL,
            )
        };
        let acquire = vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(color())
            .old_layout(old)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(src)
            .dst_queue_family_index(dst)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
        unsafe {
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[acquire],
            );
        }
        Ok(())
    }

    fn submit(
        &mut self,
        image: vk::Image,
        release: Option<EncoderRelease>,
    ) -> Result<Option<OwnedFd>> {
        let d = &self.gpu.device;
        let release_image = vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(color())
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(self.gpu.family)
            .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
        unsafe {
            d.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[release_image],
            );
            d.end_command_buffer(self.cmd)?;
            let mut submit = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&self.cmd))
                .signal_semaphores(std::slice::from_ref(&self.signal));
            if let Some(EncoderRelease::Pending(fd)) = release {
                self.import_release(fd)?;
                submit = submit
                    .wait_semaphores(std::slice::from_ref(&self.wait))
                    .wait_dst_stage_mask(&[vk::PipelineStageFlags::TOP_OF_PIPE]);
            }
            d.reset_fences(&[self.fence])?;
            d.queue_submit(self.gpu.queue, &[submit], self.fence)?;
            self.in_flight = true;
            let fd = self.external.get_semaphore_fd(
                &vk::SemaphoreGetFdInfoKHR::default()
                    .semaphore(self.signal)
                    .handle_type(SYNC_FD),
            )?;
            Ok((fd >= 0).then(|| OwnedFd::from_raw_fd(fd)))
        }
    }
    fn import_release(&self, fd: OwnedFd) -> Result<()> {
        unsafe {
            self.external.import_semaphore_fd(
                &vk::ImportSemaphoreFdInfoKHR::default()
                    .semaphore(self.wait)
                    .flags(vk::SemaphoreImportFlags::TEMPORARY)
                    .handle_type(SYNC_FD)
                    .fd(fd.as_raw_fd()),
            )?;
        }
        let _ = fd.into_raw_fd();
        Ok(())
    }

    fn retire_encoder(&mut self, fd: OwnedFd) -> Result<()> {
        self.import_release(fd)?;
        let d = &self.gpu.device;
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(std::slice::from_ref(&self.wait))
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::TOP_OF_PIPE]);
        unsafe {
            d.reset_fences(&[self.fence])?;
            d.queue_submit(self.gpu.queue, &[submit], self.fence)?;
        }
        self.in_flight = true;
        self.retire()
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        if let Err(error) = self.retire() {
            eprintln!("retire WiVRn graphics submission: {error:#}");
        }
        unsafe {
            let d = &self.gpu.device;
            d.destroy_sampler(self.sampler, None);
            d.destroy_semaphore(self.signal, None);
            d.destroy_semaphore(self.wait, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

pub struct Backend<E: Encoder> {
    // Queue retires the frame before dropping sampled views, renderer or target.
    queue: Queue,
    sampled: Vec<SampledDmabuf>,
    panels: PanelImages,
    panorama: Option<PanoramaTexture>,
    streams: DmabufStream,
    renderer: DirectRenderer,
    last_companion: Option<xr_agent_avatar::Presentation>,
    outputs: [Output; 2],
    current: usize,
    encoder: E,
    profile: DeviceCapabilityProfile,
    views: [View; 2],
    eye_rects: [[u32; 4]; 2],
    image_states: [ImageState; 2],
}

enum ImageState {
    Initial,
    Released(EncoderRelease),
    Unavailable,
}

impl<E: Encoder> Backend<E> {
    /// The owner enables `dualSrcBlend` plus the DMA-BUF, DRM modifier, queue-family-foreign
    /// and external semaphore FD extensions when creating the Vulkan device.
    pub fn new(
        gpu: Rc<Gpu>,
        eye_size: [u32; 2],
        format: DmabufFormat,
        profile: DeviceCapabilityProfile,
        views: [View; 2],
        panorama: Option<PanoramaTexture>,
        encoder: E,
    ) -> Result<Self> {
        let [width, height] = eye_size;
        let stereo_width = width
            .checked_mul(2)
            .context("encode stereo width overflows")?;
        ensure!(
            width > 0 && height > 0 && stereo_width <= i32::MAX as u32 && height <= i32::MAX as u32,
            "invalid encoder extent"
        );
        ensure!(
            profile.form_factor == FormFactor::WirelessStreamHmd
                && profile
                    .supported_blend_modes
                    .contains(&BlendMode::AlphaBlend),
            "WiVRn requires a wireless capability profile with ALPHA_BLEND"
        );
        let extent = vk::Extent2D {
            width: stereo_width,
            height,
        };
        let output =
            Output::new(Rc::clone(&gpu), extent, format).context("create WiVRn video target")?;
        let renderer = DirectRenderer::new_rectilinear(Rc::clone(&gpu), output.pass)?;
        let second =
            Output::new(Rc::clone(&gpu), extent, format).context("create second WiVRn target")?;
        let queue = Queue::new(Rc::clone(&gpu))?;
        Ok(Self {
            queue,
            outputs: [output, second],
            current: 0,
            renderer,
            last_companion: None,
            encoder,
            profile,
            views,
            panorama,
            eye_rects: [[0, 0, width, height], [width, 0, width, height]],
            sampled: Vec::new(),
            panels: PanelImages::new(Rc::clone(&gpu)),
            streams: DmabufStream::new(gpu, AlphaView::Unorm, false),
            image_states: [ImageState::Initial, ImageState::Initial],
        })
    }

    pub fn streams(&mut self) -> &mut DmabufStream {
        &mut self.streams
    }

    /// The session adapter supplies the two current negotiated head-space views.
    pub fn set_views(&mut self, views: [View; 2]) {
        self.views = views;
    }
    pub fn last_companion(&self) -> Option<xr_agent_avatar::Presentation> {
        self.last_companion
    }

    pub fn finish(&mut self) -> Result<()> {
        self.queue.retire()?;
        for state in &mut self.image_states {
            if let ImageState::Released(EncoderRelease::Pending(fd)) =
                std::mem::replace(state, ImageState::Unavailable)
            {
                self.queue.retire_encoder(fd)?;
            }
        }
        self.sampled.clear();
        self.streams.release_dmabufs()?;
        self.streams.drain()?;
        self.encoder.finish()
    }

    fn scene_surfaces(&mut self, scene: &Scene, frame_time_ns: i64) -> Result<Vec<Surface>> {
        let target = scene
            .companion
            .and_then(hyperspace_scene::backend::CompanionScene::deictic_target);
        let mut surfaces = Vec::new();
        for item in scene.surfaces {
            let (view, coverage) = match &item.source {
                SurfaceSource::ShadowMask => continue,
                SurfaceSource::AnalyticGlass => (None, AlphaCoverage::default()),
                SurfaceSource::PanelRaster => {
                    let (view, coverage) = self.panels.sample(&item.id)?;
                    (Some(view), coverage)
                }
                SurfaceSource::ImportedBuffer(id) => {
                    let sample = self.streams.sample(id)?;
                    let view = sample.view();
                    let encoding = if sample.opaque() {
                        SampleEncoding::Opaque
                    } else {
                        SampleEncoding::SrgbPremultiplied
                    };
                    self.sampled.push(sample);
                    (
                        Some(view),
                        AlphaCoverage {
                            encoding,
                            ..Default::default()
                        },
                    )
                }
            };
            surfaces.push(Surface {
                footer_plane: None,
                frame: item.frame,
                corner_radius_px: item.radius,
                island: None,
                coverage,
                glass_edge: item.border > 0.,
                effect: SurfaceEffect::deixis(&item.id, target, frame_time_ns),
                tint: if view.is_some() { [1.; 4] } else { item.tint },
                texture: view.map(|view| Texture {
                    chroma: None,
                    view,
                    sampler: self.queue.sampler,
                }),
            });
        }
        Ok(surfaces)
    }
}

impl<E: Encoder> CompositorBackend for Backend<E> {
    type Error = anyhow::Error;

    fn capabilities(&self) -> &DeviceCapabilityProfile {
        &self.profile
    }

    fn present(&mut self, scene: &Scene) -> Result<()> {
        let release = match std::mem::replace(
            &mut self.image_states[self.current],
            ImageState::Unavailable,
        ) {
            ImageState::Initial => None,
            ImageState::Released(release) => Some(release),
            ImageState::Unavailable => {
                anyhow::bail!("WiVRn target unavailable after a failed submission")
            }
        };
        self.queue.retire()?;
        self.sampled.clear();
        self.panels.retire(0);
        let image = self.outputs[self.current].dmabuf()?;
        self.queue
            .begin(self.outputs[self.current].image, release.is_none())?;
        if let Some(panorama) = &mut self.panorama {
            panorama.record_upload(self.queue.cmd, 0)?;
        }
        let panorama = if scene.panorama_visible {
            let panorama = self
                .panorama
                .as_ref()
                .context("WiVRn panorama has no source image")?;
            Some(Panorama {
                texture: Texture {
                    chroma: None,
                    view: panorama.view(),
                    sampler: panorama.sampler(),
                },
                blend: 1.,
                yaw_radians: 0.,
            })
        } else {
            None
        };
        if let Some(panels) = scene.updated_panels {
            self.panels.update(self.queue.cmd, 0, panels, |id| {
                scene
                    .surfaces
                    .iter()
                    .any(|item| item.source == SurfaceSource::PanelRaster && item.id == id)
            })?;
        }
        let mut surfaces = self.scene_surfaces(scene, vultra_compositor::timeline::now())?;
        let mut theme = match scene.theme {
            Sky::Clear | Sky::Lingtou | Sky::Qingkong => AetherPreset::Qingkong,
            Sky::Liuxia => AetherPreset::Liuxia,
            Sky::Xingye => AetherPreset::Xingye,
        }
        .uniform();
        if matches!(scene.theme, Sky::Clear | Sky::Lingtou) {
            theme.sky = [[0.; 4]; 3];
            if panorama.is_some() {
                for sky in &mut theme.sky {
                    sky[3] = 1.;
                }
            }
        }
        let eyes = std::array::from_fn(|i| {
            let [x, y, width, height] = self.eye_rects[i];
            Eye {
                rotation: self.views[i].rotation_xyzw,
                origin: self.views[i].position,
                fov: self.views[i].fov,
                panel_rotation: [1., 0., 0., 1.],
                viewport: vk::Rect2D {
                    offset: vk::Offset2D {
                        x: x as i32,
                        y: y as i32,
                    },
                    extent: vk::Extent2D { width, height },
                },
                first_index: i as u32 * 4,
                index_count: 4,
            }
        });
        let companion = self
            .renderer
            .append_companion(scene.companion, &eyes, &mut surfaces);
        let d = &self.queue.gpu.device;
        let clears = [vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.; 4] },
        }];
        unsafe {
            d.cmd_begin_render_pass(
                self.queue.cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.outputs[self.current].pass)
                    .framebuffer(self.outputs[self.current].framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: self.outputs[self.current].extent,
                    })
                    .clear_values(&clears),
                vk::SubpassContents::INLINE,
            );
        }
        self.renderer.record_rectilinear(
            self.queue.cmd,
            0,
            &eyes,
            &surfaces,
            &theme,
            panorama,
            self.outputs[self.current].extent,
        )?;
        unsafe { self.queue.gpu.device.cmd_end_render_pass(self.queue.cmd) };
        let acquire = self
            .queue
            .submit(self.outputs[self.current].image, release)?;
        let release = self.encoder.submit(StereoFrame {
            image,
            eye_rects: self.eye_rects,
            acquire,
        })?;
        self.image_states[self.current] = ImageState::Released(release);
        self.current ^= 1;
        self.last_companion = companion;
        Ok(())
    }
}

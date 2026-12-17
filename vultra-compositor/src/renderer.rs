// SPDX-License-Identifier: GPL-3.0-or-later
use crate::environment::Environment;
use anyhow::{Context, Result, ensure};
use ash::{vk, vk::Handle};
use hyperspace_scene::SurfaceSource;
use openxr as xr;
use std::{io::Cursor, rc::Rc, sync::Arc};
use vultra_gpu::{Buffer, Gpu};

mod atlas_layout;
mod companion;
mod dmabuf;
pub use dmabuf::{AlphaView, DmabufStream, SampledDmabuf, SuspendedBuffers};
mod panel_images;
mod panorama;
pub use panel_images::PanelImages;
pub use panorama::PanoramaTexture;
mod drm;

struct DepthTarget {
    gpu: Rc<Gpu>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}
impl DepthTarget {
    fn new(gpu: Rc<Gpu>, extent: vk::Extent2D) -> Result<Self> {
        let mut depth = Self {
            gpu,
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
        };
        unsafe {
            let d = &depth.gpu.device;
            depth.image = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = d.get_image_memory_requirements(depth.image);
            depth.memory = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(depth.gpu.memory_type(
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )?),
                None,
            )?;
            d.bind_image_memory(depth.image, depth.memory, 0)?;
            depth.view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(depth.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )?;
        }
        Ok(depth)
    }
}
impl Drop for DepthTarget {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_image_view(self.view, None);
            self.gpu.device.destroy_image(self.image, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

struct ImageTarget {
    image: vk::Image,
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    depth: Option<DepthTarget>,
}
pub struct Eye {
    gpu: Rc<Gpu>,
    pub swapchain: xr::Swapchain<xr::Vulkan>,
    pub extent: vk::Extent2D,
    images: Vec<ImageTarget>,
}
impl Drop for Eye {
    fn drop(&mut self) {
        unsafe {
            for image in &self.images {
                self.gpu.device.destroy_framebuffer(image.framebuffer, None);
                self.gpu.device.destroy_image_view(image.view, None);
            }
        }
    }
}

struct AtlasEntry {
    position: (u32, u32),
    size: (u32, u32),
    pixels: Arc<hyperspace_scene::PanelPixels>,
}

struct AtlasUpload {
    staging: Option<Buffer>,
    copies: Vec<vk::BufferImageCopy>,
    gutters: Vec<vk::ImageBlit>,
    clear: bool,
    dirty_bounds: Option<Vec<[u32; 4]>>,
}
/// Diagnostic cost attribution only: `XR_SHELL_DRAW_SKIP` takes a comma list of
/// `background`, `panels`, `opaque` and `translucent`; the named draws are
/// omitted so GPU time can be compared between launches.
const SKIP_BACKGROUND: u8 = 1;
const SKIP_OPAQUE: u8 = 2;
const SKIP_TRANSLUCENT: u8 = 4;
fn draw_skip() -> u8 {
    static SKIP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| {
        std::env::var("XR_SHELL_DRAW_SKIP")
            .unwrap_or_default()
            .split(',')
            .map(|item| match item {
                "background" => SKIP_BACKGROUND,
                "panels" => SKIP_OPAQUE | SKIP_TRANSLUCENT,
                "opaque" => SKIP_OPAQUE,
                "translucent" => SKIP_TRANSLUCENT,
                _ => 0,
            })
            .fold(0, |a, b| a | b)
    })
}
pub struct Renderer {
    gpu: Rc<Gpu>,
    pub timing: crate::gpu_timing::Timer,
    pub render_mono_ns: [i64; 9],
    pub retire_mono_ns: [i64; 3],
    pub draw_spans: std::cell::RefCell<Vec<crate::timeline::DrawSpan>>,
    pub eyes: Vec<Eye>,
    pub format: vk::Format,
    pub quad: Option<Eye>,
    pub focus_quad: Option<FocusQuad>,
    pub controller_visuals: u8,
    pub optical_hands: [bool; 2],
    geometry: Vec<hyperspace_scene::Geometry>,
    window_projection: bool,
    quad_dirty: bool,
    quad_pixels: std::sync::Weak<hyperspace_scene::PanelPixels>,
    quad_updates: u64,
    quad_external: std::rc::Weak<dmabuf::Image>,
    pub dmabufs: DmabufStream,
    draw_batches: Vec<(vk::DescriptorSet, u32, u32)>,

    pass: vk::RenderPass,
    pipeline: vk::Pipeline,
    spatial_pipeline: vk::Pipeline,
    opaque_pipeline: vk::Pipeline,
    companion_draw: Option<companion::CompanionDraw>,
    companion_pose: Option<xr_agent_avatar::Presentation>,
    companion_tint: [f32; 3],
    aether_images: Vec<PanoramaTexture>,
    active_preset: xr_component_ipc::AetherPreset,
    deictic_rim: [f32; 2],
    #[cfg(feature = "input-avatars")]
    controllers: [Option<xr_input_avatars::Model>; 2],
    controller_states: [crate::hand_state::HandState; 2],
    pub hand_reference_capture: bool,
    #[cfg(feature = "input-avatars")]
    hand_models: [Option<xr_input_avatars::Model>; 2],
    hand_joints: [Option<xr::HandJointLocations>; 2],
    ray_feedback: [Option<crate::spatial::RayFeedback>; 2],
    draw_count: u32,
    uv_map: std::collections::BTreeMap<String, [f32; 4]>,
    layout: vk::PipelineLayout,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor: vk::DescriptorSet,
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    image_view: vk::ImageView,
    sampler: vk::Sampler,
    atlas_sampler: vk::Sampler,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    // Retained across XR release/end-frame, including their error paths. These
    // buffers must not be read or destroyed while the stereo batch is pending.
    pending_readbacks: Option<Vec<Option<Buffer>>>,
    shaders: Vec<vk::ShaderModule>,
    yaw: f32,
    sky_weights: [f32; 3],
    sky_from: [f32; 3],
    sky_to: [f32; 3],
    sky_transition: Option<std::time::Instant>,
    sky_yaw_offsets: [f32; 2],
    sky_upload_bytes: u64,
    sky_changes: u64,
    pub runtime_alpha_supported: bool,
    passthrough_requested: bool,
    passthrough_active: bool,
    atlas: Option<Atlas>,
    atlas_dimension_limit: u32,
    atlas_upload: Option<AtlasUpload>,
    retired_atlas_staging: Option<Buffer>,
    atlas_entries: std::collections::BTreeMap<String, AtlasEntry>,
    ui_uniform: Option<Buffer>,
    panel_uniforms: Vec<f32>,
    uniform_offset: Option<[f32; 3]>,
    panel_indices: Buffer,
    ui_offset: [f32; 3],
    ui_anchor_ready: bool,
}

impl Renderer {
    pub fn new(
        gpu: Rc<Gpu>,
        session: &xr::Session<xr::Vulkan>,
        views: &[xr::ViewConfigurationView],
        environment: &Environment,
        #[cfg(feature = "input-avatars")] meshes: &mut [xr_input_avatars::MeshCache; 2],
        scale: f32,
    ) -> Result<Self> {
        eprintln!(
            "XR_TEXTURE_FILTER mipmap=linear anisotropy={} atlas_max_lod={ATLAS_MAX_LOD} atlas_edge_padding=16",
            gpu.anisotropy
        );
        eprintln!("XR_INIT_STAGE=swapchain-formats STATUS=begin");
        let formats = session
            .enumerate_swapchain_formats()
            .context("xrEnumerateSwapchainFormats")?;
        eprintln!("XR_INIT_STAGE=swapchain-formats STATUS=complete FORMATS={formats:?}");
        let format = [vk::Format::R8G8B8A8_SRGB, vk::Format::B8G8R8A8_SRGB]
            .into_iter()
            .find(|f| formats.contains(&(f.as_raw() as _)))
            .ok_or_else(|| anyhow::anyhow!("no supported sRGB OpenXR swapchain format"))?;
        let mut r = Self {
            timing: crate::gpu_timing::Timer::new(gpu.clone()),
            render_mono_ns: [0; 9],
            retire_mono_ns: [0; 3],
            draw_spans: std::cell::RefCell::new(Vec::with_capacity(25)),
            panel_indices: panel_indices(gpu.clone())?,
            dmabufs: DmabufStream::new(Rc::clone(&gpu), AlphaView::Srgb, true),
            atlas_dimension_limit: unsafe {
                gpu.instance.get_physical_device_properties(gpu.physical)
            }.limits.max_image_dimension2_d,
            gpu,
            eyes: Vec::new(),
            format,
            quad: None,
            focus_quad: None,
            controller_visuals: if cfg!(feature = "input-avatars") {
                3
            } else {
                0
            },
            optical_hands: [false; 2],
            geometry: Vec::new(),
            window_projection: false,
            quad_dirty: false,
            quad_pixels: std::sync::Weak::new(),
            quad_updates: 0,
            quad_external: Default::default(),
            draw_batches: Vec::new(),
            pass: vk::RenderPass::null(),
            pipeline: vk::Pipeline::null(),
            spatial_pipeline: vk::Pipeline::null(),
            opaque_pipeline: vk::Pipeline::null(),
            companion_draw: None,
            companion_pose: None,
            aether_images: Vec::new(),
            active_preset: xr_component_ipc::AetherPreset::Qingkong,
            companion_tint: match environment.id.as_str() {
                "liuxia" => [0.70, 0.42, 0.27],
                "xingye" => [0.25, 0.34, 0.51],
                _ => [0.47, 0.66, 0.77],
            },
            deictic_rim: [0.; 2],
            #[cfg(feature = "input-avatars")]
            controllers: [None, None],
            controller_states: [crate::hand_state::HandState::default(); 2],
            hand_reference_capture: false,
            #[cfg(feature = "input-avatars")]
            hand_models: [None, None],
            hand_joints: [None, None],
            ray_feedback: [None; 2],
            draw_count: 0,
            uv_map: std::collections::BTreeMap::new(),
            layout: vk::PipelineLayout::null(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor: vk::DescriptorSet::null(),
            image: vk::Image::null(),
            image_memory: vk::DeviceMemory::null(),
            image_view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
            atlas_sampler: vk::Sampler::null(),
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            pending_readbacks: None,
            shaders: Vec::new(),
            yaw: environment.yaw,
            sky_weights: [1., 0., 0.],
            sky_from: [1., 0., 0.],
            sky_to: [1., 0., 0.],
            sky_transition: None,
            sky_yaw_offsets: [0.; 2],
            sky_upload_bytes: environment.rgba.len() as u64,
            sky_changes: 0,
            runtime_alpha_supported: false,
            passthrough_requested: false,
            passthrough_active: false,
            atlas: None,
            atlas_upload: None,
            retired_atlas_staging: None,
            atlas_entries: std::collections::BTreeMap::new(),
            ui_uniform: None,
            panel_uniforms: Vec::new(),
            uniform_offset: None,
            ui_offset: [0.; 3],
            ui_anchor_ready: true,
        };
        // Everything allocated below is already owned by r, including on error.
        unsafe {
            let d = &r.gpu.device;
            r.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(r.gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            r.cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(r.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            r.fence = d.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )?;
        }
        eprintln!("XR_INIT_STAGE=renderer-resources STATUS=begin FORMAT={format:?}");
        r.upload(environment)
            .context("upload panorama Vulkan texture")?;
        r.init_panels()
            .context("initialize spatial panel Vulkan resources")?;
        r.pipeline().context("create panorama Vulkan pipeline")?;
        r.create_spatial_pipeline()
            .context("create spatial Vulkan pipeline")?;
        #[cfg(feature = "input-avatars")]
        {
            r.controllers =
                xr_input_avatars::load_models(Rc::clone(&r.gpu), r.pass, meshes)?.map(Some);
        }
        eprintln!("XR_INIT_STAGE=renderer-resources STATUS=complete");
        for (index, v) in views.iter().enumerate() {
            let extent = vk::Extent2D {
                width: ((v.recommended_image_rect_width as f32 * scale).round() as u32)
                    .max(1)
                    .min(v.max_image_rect_width),
                height: ((v.recommended_image_rect_height as f32 * scale).round() as u32)
                    .max(1)
                    .min(v.max_image_rect_height),
            };
            eprintln!(
                "XR_INIT_STAGE=swapchain-create STATUS=begin EYE={index} SIZE={}x{} FORMAT={format:?} SAMPLES=1 RECOMMENDED_SAMPLES={} MAX_SAMPLES={} ARRAY_SIZE=1 FACE_COUNT=1 MIP_COUNT=1 USAGE=COLOR_ATTACHMENT|TRANSFER_SRC",
                extent.width,
                extent.height,
                v.recommended_swapchain_sample_count,
                v.max_swapchain_sample_count
            );
            let eye = r.create_target(session, extent)?;
            println!(
                "XR_EYE={index} SIZE={}x{} IMAGES={} FORMAT={format:?}",
                extent.width,
                extent.height,
                eye.images.len()
            );
            r.eyes.push(eye);
        }
        Ok(r)
    }

    pub fn load_aether(&mut self, root: &std::path::Path, base: &Environment) -> Result<()> {
        use crate::environment::verify_aether;
        verify_aether(root, "qingkong", Some(base))?;
        for (index, name) in ["liuxia", "xingye"].into_iter().enumerate() {
            let env = Environment::load(&root.join(name).join("environment.json"))?;
            verify_aether(root, name, Some(&env))?;
            let mut panorama = PanoramaTexture::from_environment(Rc::clone(&self.gpu), env)?;
            self.begin()?;
            panorama.record_upload(self.cmd, 0)?;
            self.submit()?;
            panorama.retire_upload(0);
            self.sky_upload_bytes += panorama.bytes_uploaded();
            self.sky_yaw_offsets[index] = (panorama.yaw() - self.yaw) / std::f32::consts::TAU;
            self.bind_sky(3 + index as u32, panorama.sampler(), panorama.view());
            self.aether_images.push(panorama);
        }
        verify_aether(root, "lingtou", None)
    }

    pub fn aether_settled(&self) -> bool {
        self.sky_transition.is_none()
    }

    pub fn select_aether(&mut self, preset: xr_component_ipc::AetherPreset) -> Result<()> {
        use xr_component_ipc::AetherPreset as P;
        if self.active_preset == preset {
            return Ok(());
        }
        ensure!(
            preset != P::Lingtou || self.runtime_alpha_supported,
            "Lingtou requires OpenXR ALPHA_BLEND"
        );
        self.set_passthrough_visible(preset == P::Lingtou);
        self.sky_changes += 1;
        if preset != P::Lingtou {
            self.sky_to = match preset {
                P::Qingkong => [1., 0., 0.],
                P::Liuxia => [0., 1., 0.],
                P::Xingye => [0., 0., 1.],
                _ => anyhow::bail!("unsupported panorama"),
            };
            self.sky_from = self.sky_weights;
            self.sky_transition = (self.active_preset != P::Lingtou).then(std::time::Instant::now);
        }
        self.companion_tint = match preset {
            P::Liuxia => [0.70, 0.42, 0.27],
            P::Xingye => [0.25, 0.34, 0.51],
            _ => [0.47, 0.66, 0.77],
        };
        self.active_preset = preset;
        Ok(())
    }

    fn bind_sky(&self, binding: u32, sampler: vk::Sampler, view: vk::ImageView) {
        let image = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        unsafe {
            self.gpu.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.descriptor)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&image)],
                &[],
            );
        }
    }

    pub fn sky_status(&self) -> serde_json::Value {
        serde_json::json!({"active": self.active_preset, "changes": self.sky_changes,
                           "uploaded_bytes": self.sky_upload_bytes})
    }

    fn begin(&self) -> Result<()> {
        unsafe {
            self.gpu
                .device
                .wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.gpu.device.reset_fences(&[self.fence])?;
            self.gpu
                .device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            self.gpu.device.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            Ok(())
        }
    }
    fn enqueue(&self) -> Result<[i64; 2]> {
        unsafe {
            self.gpu.device.end_command_buffer(self.cmd)?;
            let ended = crate::timeline::now();
            self.gpu.device.queue_submit(
                self.gpu.queue,
                &[vk::SubmitInfo::default().command_buffers(&[self.cmd])],
                self.fence,
            )?;
            Ok([ended, crate::timeline::now()])
        }
    }
    // Initialization uploads have local staging lifetimes and stay synchronous.
    fn submit(&self) -> Result<()> {
        self.enqueue()?;
        unsafe {
            self.gpu
                .device
                .wait_for_fences(&[self.fence], true, u64::MAX)?;
        }
        Ok(())
    }

    fn upload(&mut self, environment: &Environment) -> Result<()> {
        let staging = Buffer::host(
            self.gpu.clone(),
            environment.rgba.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        staging.write(&environment.rgba)?;
        let extent = vk::Extent3D {
            width: environment.width,
            height: environment.height,
            depth: 1,
        };
        let levels = mip_count(environment.width, environment.height);
        unsafe {
            let d = &self.gpu.device;
            let features = self
                .gpu
                .instance
                .get_physical_device_format_properties(self.gpu.physical, vk::Format::R8G8B8A8_SRGB)
                .optimal_tiling_features;
            ensure!(
                features.contains(
                    vk::FormatFeatureFlags::BLIT_SRC
                        | vk::FormatFeatureFlags::BLIT_DST
                        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
                ),
                "UI sRGB format needs filtered mip blits"
            );
            self.image = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_SRGB)
                    .extent(extent)
                    .mip_levels(levels)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::SAMPLED,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let req = d.get_image_memory_requirements(self.image);
            self.image_memory = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(self.gpu.memory_type(
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )?),
                None,
            )?;
            d.bind_image_memory(self.image, self.image_memory, 0)?;
            self.begin()?;
            let to_transfer = image_barrier(
                self.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            )
            .subresource_range(colour_range().level_count(levels));
            d.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_transfer],
            );
            d.cmd_copy_buffer_to_image(
                self.cmd,
                staging.handle,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(colour_layers())
                    .image_extent(extent)],
            );
            generate_mips(
                &self.gpu,
                self.cmd,
                self.image,
                environment.width,
                environment.height,
                levels,
                None,
            );
            self.submit()?;
            self.image_view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(self.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_SRGB)
                    .subresource_range(colour_range().level_count(levels)),
                None,
            )?;
            self.sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .anisotropy_enable(self.gpu.anisotropy > 1.)
                    .max_anisotropy(self.gpu.anisotropy)
                    .max_lod((levels - 1) as f32),
                None,
            )?;
            self.atlas_sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .anisotropy_enable(self.gpu.anisotropy > 1.)
                    .max_anisotropy(self.gpu.anisotropy)
                    // Sixteen duplicated edge texels isolate the first four levels,
                    // including the two-tap anisotropic footprint at the coarsest LOD.
                    .max_lod(ATLAS_MAX_LOD as f32),
                None,
            )?;
            self.descriptor_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(3)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(4)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX),
                ]),
                None,
            )?;
            self.descriptor_pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                            descriptor_count: 4,
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::STORAGE_BUFFER,
                            descriptor_count: 1,
                        },
                    ]),
                None,
            )?;
            self.descriptor = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&[self.descriptor_layout]),
            )?[0];
            for binding in [0, 3, 4] {
                self.bind_sky(binding, self.sampler, self.image_view);
            }
        }
        Ok(())
    }

    fn pipeline(&mut self) -> Result<()> {
        unsafe {
            let d = &self.gpu.device;
            let attachments = [
                vk::AttachmentDescription::default()
                    .format(self.format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                vk::AttachmentDescription::default()
                    .format(vk::Format::D32_SFLOAT)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            ];
            let colour = [vk::AttachmentReference {
                attachment: 0,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            }];
            let depth = vk::AttachmentReference {
                attachment: 1,
                layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            };
            let subpasses = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&colour)
                .depth_stencil_attachment(&depth)];
            let deps = [vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )];
            self.pass = d.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&deps),
                None,
            )?;
            for bytes in [
                include_bytes!(concat!(env!("OUT_DIR"), "/panorama.vert.spv")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/panorama.frag.spv")).as_slice(),
            ] {
                let code = ash::util::read_spv(&mut Cursor::new(bytes))?;
                self.shaders.push(d.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&code),
                    None,
                )?);
            }
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(self.shaders[0])
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(self.shaders[1])
                    .name(c"main"),
            ];
            self.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[self.descriptor_layout])
                    .push_constant_ranges(&[vk::PushConstantRange {
                        stage_flags: vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX,
                        offset: 0,
                        size: 64,
                    }]),
                None,
            )?;
            let vertices = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multi = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let colour = [
                vk::PipelineColorBlendAttachmentState::default().color_write_mask(
                    vk::ColorComponentFlags::R
                        | vk::ColorComponentFlags::G
                        | vk::ColorComponentFlags::B
                        | vk::ColorComponentFlags::A,
                ),
            ];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&colour);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let depth_state = vk::PipelineDepthStencilStateCreateInfo::default();
            let create = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertices)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multi)
                .depth_stencil_state(&depth_state)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.layout)
                .render_pass(self.pass)
                .subpass(0);
            match d.create_graphics_pipelines(vk::PipelineCache::null(), &[create], None) {
                Ok(p) => self.pipeline = p[0],
                Err((partial, error)) => {
                    for p in partial {
                        d.destroy_pipeline(p, None);
                    }
                    return Err(error.into());
                }
            }
            for shader in self.shaders.drain(..) {
                d.destroy_shader_module(shader, None);
            }
            Ok(())
        }
    }

    pub fn clear_hands(&mut self) {
        self.hand_joints = [None, None];
    }
    pub fn initialize_companion(&mut self) -> Result<()> {
        self.companion_draw = Some(companion::CompanionDraw::new(
            Rc::clone(&self.gpu),
            self.pass,
        )?);
        Ok(())
    }
    pub fn update_companion(
        &mut self,
        presence: Option<xr_agent_avatar::Presentation>,
        target: Option<&str>,
        xr_nanos: i64,
    ) {
        self.companion_pose = presence;
        self.deictic_rim = target
            .and_then(|target| {
                self.geometry
                    .iter()
                    .position(|item| item.id.strip_prefix("window:") == Some(target))
            })
            .map_or([0.; 2], |index| {
                let phase =
                    xr_nanos.rem_euclid(4_000_000_000) as f32 * (std::f32::consts::TAU / 4e9);
                [index as f32 + 1.0, phase]
            });
    }
    pub fn update_hands(&mut self, joints: [Option<xr::HandJointLocations>; 2]) -> Result<()> {
        self.hand_joints = joints;
        #[cfg(feature = "input-avatars")]
        for hand in 0..2 {
            if self.hand_joints[hand].is_some() && self.hand_models[hand].is_none() {
                self.hand_models[hand] = Some(xr_input_avatars::Model::hand(
                    Rc::clone(&self.gpu),
                    self.pass,
                )?);
            }
            if let Some(model) = self.hand_models[hand].as_mut() {
                model.update_hand(self.hand_joints[hand].as_ref())?;
            }
        }
        Ok(())
    }
    #[cfg(feature = "input-avatars")]
    pub fn hand_status(&self) -> serde_json::Value {
        serde_json::json!({"extension":"XR_EXT_hand_tracking","source":if self.hand_reference_capture{"recorded-capture-only"}else{"live-openxr"},"joint_count":26,"model":"rounded articulated palm and fingers","hands":(0..2).map(|h|serde_json::json!({"hand":if h==0{"left"}else{"right"},"active":self.hand_joints[h].is_some(),"model_loaded":self.hand_models[h].is_some(),"model_vertices":self.hand_models[h].as_ref().map_or(0,|m|m.vertex_count()),"joints":self.hand_joints[h].as_ref().map(|js|js.iter().map(|j|serde_json::json!({"flags":j.location_flags.into_raw(),"position":[j.pose.position.x,j.pose.position.y,j.pose.position.z],"orientation":[j.pose.orientation.x,j.pose.orientation.y,j.pose.orientation.z,j.pose.orientation.w],"radius":j.radius})).collect::<Vec<_>>())})).collect::<Vec<_>>()})
    }
    pub fn update_controllers(&mut self, states: &[crate::hand_state::HandState; 2]) {
        self.controller_states = *states;
    }

    pub fn update_ray_feedback(&mut self, feedback: [Option<crate::spatial::RayFeedback>; 2]) {
        self.ray_feedback = feedback;
    }

    #[cfg(feature = "input-avatars")]
    pub fn controller_status(&self) -> serde_json::Value {
        serde_json::json!({
            "source": "OpenXR action grip/aim spaces at predicted display time",
            "draw_mask":self.controller_visuals,
            "hand_tracking":self.hand_status(),
            "model_to_grip_calibrated": false,
            "model_binding_source": "Resource controller-anchors.json; model-only rotation, tracked grip and aim unchanged",
            "hands": self.controllers.iter().zip(&self.controller_states).enumerate().map(|(hand,(model,state))| {
                let pose = |p: xr::Posef| serde_json::json!({"position_m":[p.position.x,p.position.y,p.position.z],"orientation_xyzw":[p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]});
                serde_json::json!({"hand":if hand==0 {"left"} else {"right"}, "loaded":model.is_some(), "directory":model.as_ref().map(|m|&m.directory), "visible":self.controller_visuals & 1 != 0 && !self.optical_hands[hand] && model.is_some() && state.grip.is_some(), "rays_visible":self.controller_visuals & 2 != 0 && model.is_some() && state.aim.is_some(), "grip":state.grip.map(pose), "aim":state.aim.map(pose), "ray_feedback":self.ray_feedback[hand], "ray_length_m":self.ray_feedback[hand].map_or(crate::spatial::IDLE_RAY_LENGTH_M, |h|h.distance_m), "source_binding_present":model.as_ref().is_some_and(|m|m.source_binding_present), "source_rotation_xyzw":model.as_ref().map(|m|{let q=m.source_rotation;[q.x,q.y,q.z,q.w]}), "model_pose":model.as_ref().and_then(|m|state.grip.map(|p|pose(m.model_pose(p)))), "select":state.select,"secondary":state.secondary,"thumb_click":state.thumb_click,"trigger":state.trigger,"squeeze":state.squeeze,"menu":state.menu,"stick":state.stick})
            }).collect::<Vec<_>>()
        })
    }

    #[cfg(not(feature = "input-avatars"))]
    pub fn controller_status(&self) -> serde_json::Value {
        serde_json::json!({"avatars_enabled":false,"hands":self.controller_states.iter().enumerate().map(|(i,state)|serde_json::json!({
            "controls_active":state.controls_active,"grip_flags":state.grip_flags,"aim_flags":state.aim_flags,
            "hand_joints_active":self.hand_joints[i].is_some(),"ray_feedback":self.ray_feedback[i]
        })).collect::<Vec<_>>()})
    }

    fn create_target(
        &self,
        session: &xr::Session<xr::Vulkan>,
        extent: vk::Extent2D,
    ) -> Result<Eye> {
        let index = "layer";
        let format = self.format;
        let swapchain = session.create_swapchain(&xr::SwapchainCreateInfo {
                create_flags: xr::SwapchainCreateFlags::EMPTY,
                usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT
                    | xr::SwapchainUsageFlags::TRANSFER_SRC,
                format: format.as_raw() as _,
                sample_count: 1,
                width: extent.width,
                height: extent.height,
                face_count: 1,
                array_size: 1,
                mip_count: 1,
            }).with_context(|| format!("xrCreateSwapchain(eye={index}, {}x{}, format={format:?}, samples=1, array=1, usage=COLOR_ATTACHMENT|TRANSFER_SRC)", extent.width, extent.height))?;
        eprintln!("XR_INIT_STAGE=swapchain-create STATUS=complete EYE={index}");
        let mut eye = Eye {
            gpu: self.gpu.clone(),
            swapchain,
            extent,
            images: Vec::new(),
        };
        eprintln!("XR_INIT_STAGE=swapchain-images STATUS=begin EYE={index}");
        let images = eye
            .swapchain
            .enumerate_images()
            .with_context(|| format!("xrEnumerateSwapchainImages(eye={index})"))?;
        eprintln!(
            "XR_INIT_STAGE=swapchain-images STATUS=complete EYE={index} IMAGES={}",
            images.len()
        );
        for (image_index, image) in images.into_iter().enumerate() {
            eye.images.push(ImageTarget {
                image: vk::Image::from_raw(image),
                view: vk::ImageView::null(),
                framebuffer: vk::Framebuffer::null(),
                depth: None,
            });
            let target = eye.images.last_mut().unwrap();
            target.depth = Some(DepthTarget::new(self.gpu.clone(), extent)?);
            unsafe {
                target.view = self
                    .gpu
                    .device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(target.image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(colour_range()),
                        None,
                    )
                    .with_context(|| {
                        format!("vkCreateImageView(eye={index}, image={image_index})")
                    })?;
                target.framebuffer = self
                    .gpu
                    .device
                    .create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(self.pass)
                            .attachments(&[target.view, target.depth.as_ref().unwrap().view])
                            .width(extent.width)
                            .height(extent.height)
                            .layers(1),
                        None,
                    )
                    .with_context(|| {
                        format!("vkCreateFramebuffer(eye={index}, image={image_index})")
                    })?;
            }
        }
        Ok(eye)
    }
    fn record_eye(
        &self,
        target: &Eye,
        pass: DrawPass,
        eye_index: usize,
        image_index: usize,
        view: &xr::View,
        capture: bool,
    ) -> Result<Option<Buffer>> {
        ensure!(
            image_index < target.images.len(),
            "XR swapchain index out of bounds"
        );
        let mut mark = crate::timeline::now();
        let mut record = |stage| {
            let end = crate::timeline::now();
            self.draw_spans
                .borrow_mut()
                .push(crate::timeline::DrawSpan {
                    eye: eye_index,
                    pass: match pass {
                        DrawPass::All => "all",
                        DrawPass::Window => "window",
                    },
                    stage,
                    mono_ns: [mark, end],
                });
            mark = end;
        };
        let image = &target.images[image_index];
        let readback = if capture {
            Some(Buffer::host(
                self.gpu.clone(),
                target.extent.width as u64 * target.extent.height as u64 * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?)
        } else {
            None
        };
        unsafe {
            let d = &self.gpu.device;
            let rect = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: target.extent,
            };
            d.cmd_begin_render_pass(
                self.cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.pass)
                    .framebuffer(image.framebuffer)
                    .render_area(rect)
                    .clear_values(&[
                        vk::ClearValue::default(),
                        vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: 1.,
                                stencil: 0,
                            },
                        },
                    ]),
                vk::SubpassContents::INLINE,
            );
            let skip = draw_skip();
            let skip_background = skip & SKIP_BACKGROUND != 0 || self.passthrough_active;
            if matches!(pass, DrawPass::Window) || skip_background {
                // The shared pass uses DONT_CARE for the opaque panorama.
                // Alpha layers must explicitly clear reused swapchain images;
                // unwritten pixels otherwise retain undefined/previous content.
                d.cmd_clear_attachments(
                    self.cmd,
                    &[vk::ClearAttachment::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .color_attachment(0)
                        .clear_value(vk::ClearValue::default())],
                    &[vk::ClearRect::default()
                        .rect(rect)
                        .base_array_layer(0)
                        .layer_count(1)],
                );
            }
            d.cmd_set_viewport(
                self.cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: target.extent.width as f32,
                    height: target.extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            d.cmd_set_scissor(self.cmd, 0, &[rect]);
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.descriptor],
                &[],
            );
            let q = view.pose.orientation;
            let constants = [
                view.fov.angle_left.tan(),
                view.fov.angle_right.tan(),
                view.fov.angle_up.tan(),
                view.fov.angle_down.tan(),
                q.x,
                q.y,
                q.z,
                q.w,
                self.yaw.cos(),
                self.yaw.sin(),
                if self.passthrough_active { 1.0 } else { 0.0 },
                self.deictic_rim[1],
                view.pose.position.x,
                view.pose.position.y,
                view.pose.position.z,
                self.deictic_rim[0],
            ];
            let bytes = std::slice::from_raw_parts(constants.as_ptr() as *const u8, 64);
            d.cmd_push_constants(
                self.cmd,
                self.layout,
                vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX,
                0,
                bytes,
            );
            if matches!(pass, DrawPass::All) && !skip_background {
                let sky = [
                    self.sky_weights[1],
                    self.sky_weights[2],
                    self.sky_yaw_offsets[0],
                    self.sky_yaw_offsets[1],
                ];
                let weights = std::slice::from_raw_parts(sky.as_ptr().cast(), 16);
                let stages = vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX;
                d.cmd_push_constants(self.cmd, self.layout, stages, 48, weights);
                d.cmd_draw(self.cmd, 3, 1, 0, 0);
                d.cmd_push_constants(self.cmd, self.layout, stages, 48, &bytes[48..]);
            }
            record("background_and_setup");
            #[cfg(feature = "input-avatars")]
            for (hand, (model, state)) in self
                .controllers
                .iter()
                .zip(&self.controller_states)
                .enumerate()
            {
                if let Some(model) = model.as_ref().filter(|_| {
                    matches!(pass, DrawPass::All)
                        && self.controller_visuals & 1 != 0
                        && !self.optical_hands[hand]
                }) {
                    model.draw(
                        self.cmd,
                        view,
                        state.grip,
                        state.aim,
                        state.select || state.trigger > 0.5,
                        self.ray_feedback[hand].as_ref(),
                        false,
                    );
                }
            }
            record("controller_models");
            #[cfg(feature = "input-avatars")]
            if matches!(pass, DrawPass::All) {
                for hand in 0..2 {
                    if self.hand_joints[hand].is_some() {
                        if let Some(model) = self.hand_models[hand].as_ref() {
                            let state = &self.controller_states[hand];
                            model.draw_hand(self.cmd, view, state.select || state.trigger > 0.5);
                        }
                    }
                }
            }
            record("hand_models");
            // Controller drawing uses a separate descriptor and push-constant layout.
            d.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.descriptor],
                &[],
            );
            d.cmd_push_constants(
                self.cmd,
                self.layout,
                vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX,
                0,
                bytes,
            );
            if self.ui_anchor_ready && self.draw_count > 0 {
                // Opaque window/glyph cores establish per-pixel depth before
                // sorted translucent glass. Intersecting opaque panels no longer
                // depend on their centre-distance order.
                d.cmd_bind_index_buffer(
                    self.cmd,
                    self.panel_indices.handle,
                    0,
                    vk::IndexType::UINT16,
                );
                for (pipeline, omitted) in [
                    (self.opaque_pipeline, SKIP_OPAQUE),
                    (self.spatial_pipeline, SKIP_TRANSLUCENT),
                ] {
                    if skip & omitted != 0 {
                        continue;
                    }
                    d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    // Every side fragment is discarded by the opaque pipeline.
                    let count = if omitted == SKIP_OPAQUE {
                        FRONT_INDICES
                    } else {
                        PANEL_INDICES
                    };
                    for &(descriptor, first, instances) in &self.draw_batches {
                        d.cmd_bind_descriptor_sets(
                            self.cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.layout,
                            0,
                            &[descriptor],
                            &[],
                        );
                        d.cmd_draw_indexed(self.cmd, count, instances, 0, 0, first);
                    }
                }
            }
            record("spatial_panels");
            #[cfg(feature = "input-avatars")]
            for (hand, (model, state)) in self
                .controllers
                .iter()
                .zip(&self.controller_states)
                .enumerate()
            {
                if let Some(model) = model
                    .as_ref()
                    .filter(|_| matches!(pass, DrawPass::All) && self.controller_visuals & 2 != 0)
                {
                    model.draw(
                        self.cmd,
                        view,
                        state.grip,
                        state.aim,
                        state.select || state.trigger > 0.5,
                        self.ray_feedback[hand].as_ref(),
                        true,
                    );
                }
            }
            record("controller_rays");
            if matches!(pass, DrawPass::All)
                && let (Some(draw), Some(pose)) = (&self.companion_draw, self.companion_pose)
            {
                let tint = if self.passthrough_active {
                    [0.54, 0.68, 0.72]
                } else {
                    self.companion_tint
                };
                draw.record(self.cmd, view, pose, tint);
            }
            record("agent_companion");
            d.cmd_end_render_pass(self.cmd);
            if let Some(buffer) = &readback {
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[image_barrier(
                        image.image,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    )],
                );
                d.cmd_copy_image_to_buffer(
                    self.cmd,
                    image.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer.handle,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(colour_layers())
                        .image_extent(vk::Extent3D {
                            width: target.extent.width,
                            height: target.extent.height,
                            depth: 1,
                        })],
                );
                let host = [vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buffer.handle)
                    .size(vk::WHOLE_SIZE)];
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &host,
                    &[],
                );
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[image_barrier(
                        image.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )],
                );
            }
        }
        record("end_pass_and_capture_copy");
        Ok(readback)
    }

    pub fn set_passthrough_visible(&mut self, requested: bool) {
        self.passthrough_requested = requested;
        self.passthrough_active = requested && self.runtime_alpha_supported;
    }
    pub fn runtime_alpha_active(&self) -> bool {
        self.passthrough_active
    }
    pub fn passthrough_status(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "provider": "openxr-runtime", "supported": self.runtime_alpha_supported,
            "requested": self.passthrough_requested, "render_active": self.passthrough_active,
            "environment_blend_mode": if self.passthrough_active { "ALPHA_BLEND" } else { "OPAQUE" },
            "camera_pixels_available_to_application": false
        }))
    }
    /// Queue both eyes together. Vulkan enable2 permits XR release/end-frame
    /// while work on the bound VkQueue is pending. The caller must retire this
    /// batch after XR submission and before any next-frame resource updates.
    pub fn enqueue_stereo(
        &mut self,
        indices: &[u32],
        views: &[xr::View],
        capture: bool,
    ) -> Result<()> {
        ensure!(
            self.pending_readbacks.is_none(),
            "previous stereo batch has not been retired"
        );
        if let Some(start) = self.sky_transition {
            let t = (start.elapsed().as_secs_f32() / 0.24).min(1.);
            if t == 1. {
                self.sky_weights = self.sky_to;
                self.sky_transition = None;
            } else {
                let k = 1. - (1. + 8. * t) * (-8. * t).exp();
                self.sky_weights = std::array::from_fn(|i| {
                    self.sky_from[i] + k * (self.sky_to[i] - self.sky_from[i])
                });
            }
        } else {
            self.sky_weights = self.sky_to;
        }
        self.draw_spans.borrow_mut().clear();
        self.retire_mono_ns = [0; 3];
        self.render_mono_ns = [0; 9];
        self.render_mono_ns[0] = crate::timeline::now();
        if indices.is_empty() && self.atlas_upload.is_none() {
            self.timing.sample.intervals_ns = None;
            self.timing.sample.status = "no-submission".into();
            return Ok(());
        }
        self.begin()?;
        self.render_mono_ns[1] = crate::timeline::now();
        self.timing.begin(self.cmd);
        self.render_mono_ns[2] = crate::timeline::now();
        self.record_atlas_upload();
        self.timing.mark(self.cmd, 1);
        self.render_mono_ns[3] = crate::timeline::now();
        let mut readbacks = Vec::with_capacity(indices.len());
        if let Some(focus) = &self.focus_quad {
            if self.quad_dirty {
                readbacks.push(self.record_eye(
                    self.quad.as_ref().unwrap(),
                    DrawPass::Window,
                    0,
                    indices[0] as usize,
                    &focus.view(),
                    capture,
                )?);
            }
            self.timing.mark(self.cmd, 2);
            self.timing.mark(self.cmd, 3);
            self.render_mono_ns[4..6].fill(crate::timeline::now());
        } else {
            let pass = if self.window_projection {
                DrawPass::Window
            } else {
                DrawPass::All
            };
            for (eye, view) in views.iter().enumerate() {
                readbacks.push(self.record_eye(
                    &self.eyes[eye],
                    pass,
                    eye,
                    indices[eye] as usize,
                    view,
                    capture,
                )?);
                self.timing.mark(self.cmd, eye as u32 + 2);
                self.render_mono_ns[eye + 4] = crate::timeline::now();
            }
        }
        self.timing.mark(self.cmd, 4);
        self.render_mono_ns[6] = crate::timeline::now();
        // Transfer ownership before enqueue: even a submission error leaves
        // buffers alive until Renderer::drop has waited for device idle.
        self.pending_readbacks = Some(readbacks);
        let submit = self.enqueue()?;
        self.render_mono_ns[7..9].copy_from_slice(&submit);
        Ok(())
    }
    /// Complete the single in-flight batch after xrEndFrame. Only after this
    /// wait may queries/readbacks be read, staging freed, or frame data reused.
    pub fn retire_stereo(&mut self) -> Result<Vec<Option<Vec<u8>>>> {
        if self.focus_quad.is_some() && !self.quad_dirty && self.pending_readbacks.is_none() {
            return Ok(Vec::new());
        }
        self.retire_mono_ns[0] = crate::timeline::now();
        unsafe {
            self.gpu
                .device
                .wait_for_fences(&[self.fence], true, u64::MAX)?;
        }
        self.retire_mono_ns[1] = crate::timeline::now();
        self.timing.resolve();
        if let Some(upload) = self.atlas_upload.take() {
            self.retired_atlas_staging = upload.staging;
            self.atlas.as_mut().unwrap().initialized = true;
        }
        let readbacks = self.pending_readbacks.take().unwrap();
        let pixels = readbacks
            .into_iter()
            .map(|buffer| {
                buffer
                    .map(|buffer| {
                        let mut rgba = buffer.read()?;
                        if self.format == vk::Format::B8G8R8A8_SRGB {
                            for p in rgba.chunks_exact_mut(4) {
                                p.swap(0, 2);
                            }
                        }
                        Ok(rgba)
                    })
                    .transpose()
            })
            .collect();
        self.retire_mono_ns[2] = crate::timeline::now();
        pixels
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            self.pending_readbacks = None;
            self.quad = None;
            self.eyes.clear();
            self.dmabufs.external.clear();
            self.dmabufs.ownership_batches.clear();
            self.companion_draw = None;
            #[cfg(feature = "input-avatars")]
            {
                self.hand_models = [None, None];
                self.controllers = [None, None];
            }
            let d = &self.gpu.device;
            d.destroy_pipeline(self.spatial_pipeline, None);
            d.destroy_pipeline(self.opaque_pipeline, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            for shader in self.shaders.drain(..) {
                d.destroy_shader_module(shader, None);
            }
            d.destroy_render_pass(self.pass, None);
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            d.destroy_descriptor_set_layout(self.descriptor_layout, None);
            d.destroy_sampler(self.sampler, None);
            d.destroy_sampler(self.atlas_sampler, None);
            d.destroy_image_view(self.image_view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.image_memory, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

// The shader derives positions from the vertex index. Adjacent front strips
// share their boundary, while each perimeter edge keeps its own side normal.
const FRONT_INDICES: u32 = 32 * 6;
const PANEL_INDICES: u32 = FRONT_INDICES + 36 * 6;
fn panel_indices(gpu: Rc<Gpu>) -> Result<Buffer> {
    let mut bytes = Vec::with_capacity(PANEL_INDICES as usize * 2);
    for strip in 0..68u16 {
        let base = strip * 6;
        let (left_top, left_bottom) = if (1..32).contains(&strip) {
            (base - 5, base - 4)
        } else {
            (base, base + 5)
        };
        for index in [
            left_top,
            base + 1,
            base + 2,
            left_top,
            base + 2,
            left_bottom,
        ] {
            bytes.extend_from_slice(&index.to_ne_bytes());
        }
    }
    let buffer = Buffer::host(gpu, bytes.len() as u64, vk::BufferUsageFlags::INDEX_BUFFER)?;
    buffer.write(&bytes)?;
    Ok(buffer)
}

pub(crate) const ATLAS_MAX_LOD: u32 = 3;

fn mip_count(width: u32, height: u32) -> u32 {
    32 - width.max(height).leading_zeros()
}
fn align_tile(n: u32) -> u32 {
    (n + 15) & !15
}
// Partition the union into disjoint scanline bands. In particular two distant
// updates do not cause the intervening pixels or mip texels to be refreshed.
fn disjoint_regions(input: &[[u32; 4]]) -> Vec<[u32; 4]> {
    if input.len() <= 1 {
        return input.to_vec();
    }
    let mut edges: Vec<_> = input.iter().flat_map(|r| [r[1], r[3]]).collect();
    edges.sort_unstable();
    edges.dedup();
    let mut result: Vec<[u32; 4]> = Vec::new();
    let mut intervals = Vec::new();
    for band in edges.windows(2) {
        intervals.clear();
        intervals.extend(
            input
                .iter()
                .filter(|r| r[1] <= band[0] && r[3] >= band[1])
                .map(|r| (r[0], r[2])),
        );
        intervals.sort_unstable();
        for &(left, right) in &intervals {
            if let Some(last) = result.last_mut()
                && last[1] == band[0]
                && left <= last[2]
            {
                last[2] = last[2].max(right);
            } else {
                result.push([left, band[0], right, band[1]]);
            }
        }
    }
    result
}

// Eight non-overlapping destinations repeat the edge texels, including the
// alignment tail. Sources are strictly inside the tile, so a same-image blit
// never reads a destination region (including across other tiles).
fn gutter_blits(x: u32, y: u32, w: u32, h: u32, [l, t, r, b]: [u32; 4]) -> Vec<vk::ImageBlit> {
    let xs = [
        (x, x + 1, x - 16, x),
        (x + l, x + r, x + l, x + r),
        (x + w - 1, x + w, x + w, x - 16 + align_tile(w + 32)),
    ];
    let ys = [
        (y, y + 1, y - 16, y),
        (y + t, y + b, y + t, y + b),
        (y + h - 1, y + h, y + h, y - 16 + align_tile(h + 32)),
    ];
    let mut regions = Vec::with_capacity(8);
    let offset = |x, y, z| vk::Offset3D {
        x: x as i32,
        y: y as i32,
        z,
    };
    for (i, &(sx0, sx1, dx0, dx1)) in xs.iter().enumerate() {
        for (j, &(sy0, sy1, dy0, dy1)) in ys.iter().enumerate() {
            if (i == 1 && j == 1)
                || (i == 0 && l != 0)
                || (i == 2 && r != w)
                || (j == 0 && t != 0)
                || (j == 2 && b != h)
            {
                continue;
            }
            regions.push(
                vk::ImageBlit::default()
                    .src_subresource(colour_layers())
                    .src_offsets([offset(sx0, sy0, 0), offset(sx1, sy1, 1)])
                    .dst_subresource(colour_layers())
                    .dst_offsets([offset(dx0, dy0, 0), offset(dx1, dy1, 1)]),
            );
        }
    }
    regions
}
// A sub-blit must sample exactly the same positions as a full-level blit.
// Odd source extents can require a wider blit to preserve integer endpoints.
fn mip_interval(mut src: u32, level: u32, mut lo: u32, mut hi: u32) -> (u32, u32) {
    for _ in 0..level {
        let dst = (src / 2).max(1);
        // Adjacent mip levels satisfy src = 2*dst or 2*dst+1 (or 1 -> 1).
        // In the odd case src and dst are coprime, so only full-axis
        // integer endpoints preserve the original linear interpolation.
        if src % dst != 0 {
            lo = 0;
            hi = dst;
        } else {
            let step = src / dst;
            lo /= step;
            hi = hi.div_ceil(step);
        }
        src = dst;
    }
    (lo, hi)
}

fn mip_offsets(
    width: u32,
    height: u32,
    level: u32,
    dirty: Option<[u32; 4]>,
) -> ([vk::Offset3D; 2], [vk::Offset3D; 2]) {
    let offset = |x: u32, y: u32, z: i32| vk::Offset3D {
        x: x as i32,
        y: y as i32,
        z,
    };
    let sw = (width >> (level - 1)).max(1);
    let sh = (height >> (level - 1)).max(1);
    let dw = (width >> level).max(1);
    let dh = (height >> level).max(1);
    if let Some([l, t, r, b]) = dirty {
        let (x0, x1) = mip_interval(width, level, l, r);
        let (y0, y1) = mip_interval(height, level, t, b);
        return (
            [
                offset(x0 * sw / dw, y0 * sh / dh, 0),
                offset(x1 * sw / dw, y1 * sh / dh, 1),
            ],
            [offset(x0, y0, 0), offset(x1, y1, 1)],
        );
    }
    (
        [offset(0, 0, 0), offset(sw, sh, 1)],
        [offset(0, 0, 0), offset(dw, dh, 1)],
    )
}

#[test]
fn odd_window_tail_damage_stays_in_bounds_and_preserves_filter_phase() {
    let (width, height) = (515, 319);
    for level in 1..mip_count(width, height) {
        let (s, d) = mip_offsets(width, height, level, Some([513, 317, 515, 319]));
        let (sf, df) = mip_offsets(width, height, level, None);
        for (a, b, total_src, total_dst) in [
            (s[1].x, d[1].x, sf[1].x, df[1].x),
            (s[1].y, d[1].y, sf[1].y, df[1].y),
        ] {
            assert_eq!(a, total_src);
            assert_eq!(b, total_dst);
        }
        assert_eq!(s[0].x * df[1].x, d[0].x * sf[1].x);
        assert_eq!(s[0].y * df[1].y, d[0].y * sf[1].y);
    }
}

#[test]
fn scattered_damage_covers_each_changed_texel_once_and_only_touched_gutters() {
    let rects = [[1, 1, 5, 4], [3, 2, 7, 5], [9, 7, 10, 8]];
    let union = disjoint_regions(&rects);
    for y in 0..9 {
        for x in 0..11 {
            let covers = |r: &&[u32; 4]| r[0] <= x && x < r[2] && r[1] <= y && y < r[3];
            assert_eq!(
                union.iter().filter(covers).count(),
                usize::from(rects.iter().filter(covers).count() > 0)
            );
        }
    }
    assert!(gutter_blits(16, 16, 10, 8, rects[0]).is_empty());
    let corners = gutter_blits(16, 16, 10, 8, rects[2]);
    assert_eq!(corners.len(), 3);
    for region in corners {
        assert_eq!([region.src_offsets[0].x, region.src_offsets[0].y], [25, 23]);
        assert_eq!([region.src_offsets[1].x, region.src_offsets[1].y], [26, 24]);
    }
}

#[test]
#[cfg(test)]
fn partial_atlas_mips_use_the_same_filter_footprint_as_a_full_update() {
    for (width, height) in [(64, 8), (8, 64), (32, 32), (1, 16), (16, 1)] {
        for x in 0..width {
            for y in 0..height {
                let dirty = [x, y, (x + 7).min(width), (y + 3).min(height)];
                for level in 1..mip_count(width, height) {
                    let (src, dst) = mip_offsets(width, height, level, Some(dirty));
                    let (full_src, full_dst) = mip_offsets(width, height, level, None);
                    for (base, lo, hi, s0, s1, d0, d1, fs, fd) in [
                        (
                            width,
                            dirty[0],
                            dirty[2],
                            src[0].x,
                            src[1].x,
                            dst[0].x,
                            dst[1].x,
                            full_src[1].x,
                            full_dst[1].x,
                        ),
                        (
                            height,
                            dirty[1],
                            dirty[3],
                            src[0].y,
                            src[1].y,
                            dst[0].y,
                            dst[1].y,
                            full_src[1].y,
                            full_dst[1].y,
                        ),
                    ] {
                        let footprint = base / fd as u32;
                        assert_eq!(d0 as u32, lo / footprint);
                        assert_eq!(d1 as u32, hi.div_ceil(footprint));
                        assert_eq!((s0 * fd, s1 * fd), (d0 * fs, d1 * fs));
                    }
                }
            }
        }
    }
}
unsafe fn generate_mips(
    gpu: &Gpu,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    width: u32,
    height: u32,
    levels: u32,
    dirty_bounds: Option<&[[u32; 4]]>,
) {
    unsafe {
        let d = &gpu.device;
        for level in 1..levels {
            let range = colour_range().base_mip_level(level - 1);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[image_barrier(
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                )
                .subresource_range(range)],
            );
            let make_blit = |(src, dst)| {
                vk::ImageBlit::default()
                    .src_subresource(colour_layers().mip_level(level - 1))
                    .src_offsets(src)
                    .dst_subresource(colour_layers().mip_level(level))
                    .dst_offsets(dst)
            };
            let whole;
            let partial;
            let blits = if let Some(rects) = dirty_bounds {
                let dst: Vec<_> = rects
                    .iter()
                    .map(|&rect| {
                        let (_, [a, b]) = mip_offsets(width, height, level, Some(rect));
                        [a.x as u32, a.y as u32, b.x as u32, b.y as u32]
                    })
                    .collect();
                partial = disjoint_regions(&dst)
                    .into_iter()
                    .map(|[l, t, r, b]| {
                        let sw = (width >> (level - 1)).max(1);
                        let sh = (height >> (level - 1)).max(1);
                        let dw = (width >> level).max(1);
                        let dh = (height >> level).max(1);
                        let at = |x: u32, y: u32, z: i32| vk::Offset3D {
                            x: x as i32,
                            y: y as i32,
                            z,
                        };
                        make_blit((
                            [
                                at(l * sw / dw, t * sh / dh, 0),
                                at(r * sw / dw, b * sh / dh, 1),
                            ],
                            [at(l, t, 0), at(r, b, 1)],
                        ))
                    })
                    .collect::<Vec<_>>();
                partial.as_slice()
            } else {
                whole = [make_blit(mip_offsets(width, height, level, None))];
                &whole
            };
            d.cmd_blit_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                blits,
                vk::Filter::LINEAR,
            );
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[image_barrier(
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                )
                .subresource_range(range)],
            );
        }
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[image_barrier(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
            )
            .subresource_range(colour_range().base_mip_level(levels - 1))],
        );
    }
}

pub(crate) fn colour_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}
pub(crate) fn colour_layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1)
}
pub(crate) fn image_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: vk::AccessFlags,
    dst: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .image(image)
        .old_layout(old)
        .new_layout(new)
        .src_access_mask(src)
        .dst_access_mask(dst)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(colour_range())
}

struct Atlas {
    gpu: Rc<Gpu>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    width: u32,
    height: u32,
    levels: u32,
    initialized: bool,
}
impl Atlas {
    fn new(gpu: Rc<Gpu>, width: u32, height: u32, format: vk::Format) -> Result<Self> {
        Self::with_levels(
            gpu,
            width,
            height,
            mip_count(width, height).min(ATLAS_MAX_LOD + 1),
            format,
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::B,
                b: vk::ComponentSwizzle::R,
                ..Default::default()
            },
        )
    }

    fn with_levels(
        gpu: Rc<Gpu>,
        width: u32,
        height: u32,
        levels: u32,
        format: vk::Format,
        components: vk::ComponentMapping,
    ) -> Result<Self> {
        let mut a = Self {
            gpu,
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            width,
            height,
            levels,
            initialized: false,
        };
        unsafe {
            let d = &a.gpu.device;
            a.image = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(a.levels)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::TRANSFER_DST
                            | if format == vk::Format::ASTC_4X4_SRGB_BLOCK {
                                vk::ImageUsageFlags::empty()
                            } else {
                                vk::ImageUsageFlags::TRANSFER_SRC
                            }
                            | vk::ImageUsageFlags::SAMPLED,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = d.get_image_memory_requirements(a.image);
            a.memory = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(a.gpu.memory_type(
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )?),
                None,
            )?;
            d.bind_image_memory(a.image, a.memory, 0)?;
            a.view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(a.image)
                    // Both Wayland and shell tiles supply premultiplied BGRA. Swizzle
                    // the sampled view, including mip levels, instead of each pixel.
                    .components(components)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(colour_range().level_count(a.levels)),
                None,
            )?;
        }
        Ok(a)
    }
}
impl Drop for Atlas {
    fn drop(&mut self) {
        unsafe {
            let d = &self.gpu.device;
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
        }
    }
}
const UI_UNIFORM_BYTES: u64 = 2048 * 128;
impl Renderer {
    fn record_atlas_upload(&self) {
        let Some(upload) = &self.atlas_upload else {
            return;
        };
        let a = self.atlas.as_ref().unwrap();
        unsafe {
            let d = &self.gpu.device;
            d.cmd_pipeline_barrier(
                self.cmd,
                if a.initialized {
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[image_barrier(
                    a.image,
                    if a.initialized {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    if a.initialized {
                        vk::AccessFlags::SHADER_READ
                    } else {
                        vk::AccessFlags::empty()
                    },
                    vk::AccessFlags::TRANSFER_WRITE,
                )
                .subresource_range(colour_range().level_count(a.levels))],
            );
            if upload.clear {
                d.cmd_clear_color_image(
                    self.cmd,
                    a.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { float32: [0.; 4] },
                    &[colour_range()],
                );
                // Order the clear before interior writes to the same mip.
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[image_barrier(
                        a.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE,
                    )],
                );
            }
            if let Some(staging) = &upload.staging {
                d.cmd_copy_buffer_to_image(
                    self.cmd,
                    staging.handle,
                    a.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &upload.copies,
                );
            }
            if !upload.gutters.is_empty() {
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[image_barrier(
                        a.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    )],
                );
                d.cmd_blit_image(
                    self.cmd,
                    a.image,
                    vk::ImageLayout::GENERAL,
                    a.image,
                    vk::ImageLayout::GENERAL,
                    &upload.gutters,
                    vk::Filter::NEAREST,
                );
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[image_barrier(
                        a.image,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE,
                    )],
                );
            }
            generate_mips(
                &self.gpu,
                self.cmd,
                a.image,
                a.width,
                a.height,
                a.levels,
                upload.dirty_bounds.as_deref(),
            );
        }
    }
    fn init_panels(&mut self) -> Result<()> {
        self.ui_uniform = Some(Buffer::host(
            self.gpu.clone(),
            UI_UNIFORM_BYTES,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?);
        self.update_panels(&[])
    }
    #[cfg(feature = "input-avatars")]
    pub fn model_vertices(&self) -> [[u32; 2]; 2] {
        [
            self.controllers
                .each_ref()
                .map(|m| m.as_ref().map_or(0, |v| v.vertex_count())),
            self.hand_models
                .each_ref()
                .map(|m| m.as_ref().map_or(0, |v| v.vertex_count())),
        ]
    }
    pub fn panel_instances(&self) -> u32 {
        self.draw_count
    }

    pub fn pending_atlas_stats(&self) -> (usize, u64, bool) {
        self.atlas_upload.as_ref().map_or((0, 0, false), |u| {
            (
                u.copies.len(),
                u.copies
                    .iter()
                    .map(|c| c.image_extent.width as u64 * c.image_extent.height as u64 * 4)
                    .sum(),
                u.clear,
            )
        })
    }
    fn bind_panel_image(&self, descriptor: vk::DescriptorSet, view: vk::ImageView) {
        unsafe {
            let images = [vk::DescriptorImageInfo::default()
                .sampler(self.atlas_sampler)
                .image_view(view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let buffer = [vk::DescriptorBufferInfo::default()
                .buffer(self.ui_uniform.as_ref().unwrap().handle)
                .range(UI_UNIFORM_BYTES)];
            self.gpu.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&images),
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&buffer),
                ],
                &[],
            );
        }
    }
    pub fn update_panels(&mut self, panels: &[hyperspace_scene::Panel]) -> Result<()> {
        let started = std::time::Instant::now();
        ensure!(panels.len() <= 2048, "draw item limit");
        let existing = self.atlas.as_ref().map(|a| (a.width, a.height));
        let same_slots = panels.iter().all(|p| {
            self.atlas_entries.get(&p.id).is_some_and(|e| e.size == (p.width, p.height))
        });
        let ((width, height), packing) = if let Some(extent) = existing.filter(|_| same_slots) {
            (extent, panels.iter().map(|p| self.atlas_entries[&p.id].position).collect())
        } else {
            let sizes: Vec<_> = panels.iter().map(|p| (align_tile(p.width + 32), align_tile(p.height + 32))).collect();
            atlas_layout::pack(&sizes, self.atlas_dimension_limit, existing)
                .with_context(|| format!("{} padded panels exceed Vulkan atlas limit {}",
                                         panels.len(), self.atlas_dimension_limit))?
        };
        let replace_image = existing != Some((width, height));
        // An unsubmitted batch has no GPU contents that can be reused.
        let full = replace_image || self.atlas_upload.is_some();
        let layout_changed = replace_image || !same_slots || panels.len() != self.atlas_entries.len();
        let mut changed = Vec::new();
        for (i, p) in panels.iter().enumerate() {
            let prior = self.atlas_entries.get(&p.id);
            let same_location = !full && prior.is_some_and(|e|
                e.size == (p.width, p.height) && e.position == packing[i]);
            if !same_location || prior.is_some_and(|e| !Arc::ptr_eq(&e.pixels, &p.bgra)) {
                changed.push((i, same_location));
            }
        }
        if !changed.is_empty() || self.atlas.as_ref().is_none_or(|a| !a.initialized) {
            let mut regions = Vec::new();
            for &(i, same_location) in &changed {
                let p = &panels[i];
                if same_location && let Some(damage) = &p.damage {
                    regions.extend(disjoint_regions(damage).into_iter().map(|rect| (i, rect)));
                } else {
                    regions.push((i, [0, 0, p.width, p.height]));
                }
            }
            let upload_bytes: usize = regions
                .iter()
                .map(|(_, [l, t, r, b])| ((r - l) * (b - t) * 4) as usize)
                .sum();
            let staging = if upload_bytes == 0 {
                None
            } else {
                // Only a fence-retired buffer can be refilled. Keep a matching
                // allocation mapped across successive updates of the same size.
                match self.retired_atlas_staging.take() {
                    Some(buffer) if buffer.size == upload_bytes as u64 => Some(buffer),
                    _ => Some(Buffer::host(
                        self.gpu.clone(),
                        upload_bytes as u64,
                        vk::BufferUsageFlags::TRANSFER_SRC,
                    )?),
                }
            };
            let mut offset = 0;
            let mut copies = Vec::new();
            let mut gutters = Vec::new();
            let mut bounds = Vec::new();
            for &(i, rect @ [l, t, r, b]) in &regions {
                let p = &panels[i];
                let (x, y) = packing[i];
                let bytes = ((r - l) * 4) as usize;
                let pixels = p.bgra.read();
                let start = offset;
                let staging = staging
                    .as_ref()
                    .expect("nonempty copy region has staging storage");
                if l == 0 && r == p.width {
                    let range = (t * p.width * 4) as usize..(b * p.width * 4) as usize;
                    staging.write_at(offset, &pixels[range])?;
                    offset += bytes * (b - t) as usize;
                } else {
                    for row in t..b {
                        let src = ((row * p.width + l) * 4) as usize;
                        staging.write_at(offset, &pixels[src..src + bytes])?;
                        offset += bytes;
                    }
                }
                copies.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(start as u64)
                        .image_subresource(colour_layers())
                        .image_offset(vk::Offset3D {
                            x: (x + l) as i32,
                            y: (y + t) as i32,
                            z: 0,
                        })
                        .image_extent(vk::Extent3D {
                            width: r - l,
                            height: b - t,
                            depth: 1,
                        }),
                );
                gutters.extend(gutter_blits(x, y, p.width, p.height, rect));
                if !full {
                    bounds.push([
                        if l == 0 { x - 16 } else { x + l },
                        if t == 0 { y - 16 } else { y + t },
                        if r == p.width {
                            x - 16 + align_tile(p.width + 32)
                        } else {
                            x + r
                        },
                        if b == p.height {
                            y - 16 + align_tile(p.height + 32)
                        } else {
                            y + b
                        },
                    ]);
                }
            }
            // The preceding render completed before XR release. Keep this batch
            // alive through the next stereo submission and its completion fence.
            if replace_image {
                let atlas = Atlas::new(self.gpu.clone(), width, height, vk::Format::R8G8B8A8_SRGB)?;
                self.bind_panel_image(self.descriptor, atlas.view);
                self.atlas = Some(atlas);
            }
            self.atlas_upload = Some(AtlasUpload {
                staging,
                copies,
                gutters,
                clear: full,
                dirty_bounds: (!full && !changed.is_empty()).then_some(bounds),
            });
            if crate::ui_profile() || started.elapsed().as_millis() >= 8 {
                eprintln!(
                    "XR_UI_UPLOAD staged=true full={full} regions={} bytes={upload_bytes} atlas={}x{} elapsed_us={}",
                    regions.len(),
                    width,
                    height,
                    started.elapsed().as_micros()
                );
            }
        } // unchanged textures require neither allocation nor a GPU upload
        if layout_changed {
            self.uv_map.clear();
            for (p, (x, y)) in panels.iter().zip(&packing) {
                self.uv_map.insert(
                    p.id.clone(),
                    [
                        (*x as f32 + 0.5) / width as f32,
                        (*y as f32 + 0.5) / height as f32,
                        (p.width - 1) as f32 / width as f32,
                        (p.height - 1) as f32 / height as f32,
                    ],
                );
            }
            self.atlas_entries = panels
                .iter()
                .zip(packing)
                .map(|(p, position)| {
                    (
                        p.id.clone(),
                        AtlasEntry {
                            position,
                            size: (p.width, p.height),
                            pixels: p.bgra.clone(),
                        },
                    )
                })
                .collect();
            self.uniform_offset = None;
        } else {
            // The layout check above verified every entry. Only its pixel
            // snapshot can change until a panel moves within the atlas.
            for (i, _) in changed {
                let panel = &panels[i];
                self.atlas_entries.get_mut(&panel.id).unwrap().pixels = panel.bgra.clone();
            }
        }
        Ok(())
    }
    pub fn set_ui_anchor(&mut self, offset: Option<[f32; 3]>) {
        self.ui_anchor_ready = offset.is_some();
        self.ui_offset = offset.unwrap_or([0.; 3]);
    }

    pub fn update_panel_poses(
        &mut self,
        poses: Option<Vec<hyperspace_scene::Geometry>>,
        origin: [f32; 3],
    ) -> Result<()> {
        let offset = self.ui_offset;
        let order = |a: &hyperspace_scene::Geometry, b: &hyperspace_scene::Geometry| {
            let distance = |p: &hyperspace_scene::Geometry| {
                crate::spatial::add(p.anchor, offset)
                    .iter()
                    .zip(origin)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
            };
            if a.group == b.group {
                a.layer.total_cmp(&b.layer)
            } else {
                distance(b)
                    .total_cmp(&distance(a))
                    .then(a.group.cmp(&b.group))
            }
        };
        // Even with unchanged panel poses the head can cross a transparency
        // ordering boundary. Only a changed order (or atlas/anchor) needs a write.
        let uniforms_valid = self.uniform_offset == Some(offset);
        if let Some(mut poses) = poses {
            poses.sort_by(order);
            if uniforms_valid && poses == self.geometry {
                return Ok(());
            }
            self.geometry = poses;
        } else if self.geometry.is_sorted_by(|a, b| order(a, b).is_le()) {
            if uniforms_valid {
                return Ok(());
            }
        } else {
            self.geometry.sort_by(order);
        }
        self.draw_count = self.geometry.len() as u32;
        let values = &mut self.panel_uniforms;
        values.clear();
        values.reserve(self.geometry.len() * 32);
        self.draw_batches.clear();
        for (i, p) in self.geometry.iter().enumerate() {
            let mut f = p.frame;
            f.position = crate::spatial::add(f.position, self.ui_offset);
            let (descriptor, uv, sample_kind) = match &p.source {
                SurfaceSource::ImportedBuffer(id) => {
                    let image = &self
                        .dmabufs
                        .external
                        .get(id)
                        .with_context(|| format!("missing imported image for {id}"))?
                        .image;
                    let (w, h) = (image.size.width as f32, image.size.height as f32);
                    (
                        image.descriptor,
                        [0.5 / w, 0.5 / h, (w - 1.) / w, (h - 1.) / h],
                        f32::from(image.is_nv12()),
                    )
                }
                SurfaceSource::AnalyticGlass if p.id == "host_pointer" => {
                    (self.descriptor, [0.; 4], -1.)
                }
                SurfaceSource::PanelRaster
                | SurfaceSource::AnalyticGlass
                | SurfaceSource::ShadowMask => (
                    self.descriptor,
                    *self
                        .uv_map
                        .get(&p.id)
                        .with_context(|| format!("draw image missing for {}", p.id))?,
                    0.,
                ),
            };
            if let Some(last) = self.draw_batches.last_mut()
                && last.0 == descriptor
            {
                last.2 += 1;
            } else {
                self.draw_batches.push((descriptor, i as u32, 1));
            }
            values.extend_from_slice(&[
                f.position[0],
                f.position[1],
                f.position[2],
                p.material,
                f.right[0],
                f.right[1],
                f.right[2],
                f.size[0],
                f.down[0],
                f.down[1],
                f.down[2],
                f.size[1],
                uv[0],
                uv[1],
                uv[2],
                uv[3],
                f.logical[0],
                f.logical[1],
                p.radius,
                p.rim,
                p.border,
                f.curve,
                match p.material as u32 {
                    1 => 0.006,
                    2 => 0.003,
                    3 => 0.002,
                    _ => 0.,
                },
                sample_kind,
            ]);
            values.extend_from_slice(&p.tint);
            values.extend_from_slice(&p.controls);
        }
        self.ui_uniform.as_ref().unwrap().write(unsafe {
            std::slice::from_raw_parts(
                self.panel_uniforms.as_ptr() as *const u8,
                self.panel_uniforms.len() * 4,
            )
        })?;
        self.uniform_offset = Some(self.ui_offset);
        Ok(())
    }
    fn create_spatial_pipeline(&mut self) -> Result<()> {
        unsafe {
            let d = &self.gpu.device;
            let mut modules = Vec::new();
            for bytes in [
                include_bytes!(concat!(env!("OUT_DIR"), "/spatial.vert.spv")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/spatial.frag.spv")).as_slice(),
            ] {
                let code = ash::util::read_spv(&mut Cursor::new(bytes))?;
                modules.push(d.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&code),
                    None,
                )?);
            }
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(modules[0])
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(modules[1])
                    .name(c"main"),
            ];
            let vertices = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.);
            let multi = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
            let depth_state = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(false)
                .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
            let create = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertices)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multi)
                .depth_stencil_state(&depth_state)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.layout)
                .render_pass(self.pass);
            let result = d.create_graphics_pipelines(vk::PipelineCache::null(), &[create], None);
            self.spatial_pipeline = result.map_err(|(_, e)| e)?[0];
            let opaque_value = 1_u32.to_ne_bytes();
            let entries = [vk::SpecializationMapEntry::default()
                .constant_id(0)
                .offset(0)
                .size(4)];
            let specialization = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&opaque_value);
            let mut opaque_stages = stages;
            opaque_stages[1] = opaque_stages[1].specialization_info(&specialization);
            let opaque_depth = depth_state.depth_write_enable(true);
            let opaque_create = create
                .stages(&opaque_stages)
                .depth_stencil_state(&opaque_depth);
            let result =
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[opaque_create], None);
            for module in modules {
                d.destroy_shader_module(module, None);
            }
            self.opaque_pipeline = result.map_err(|(_, e)| e)?[0];
            Ok(())
        }
    }
}

include!("focus_quad.rs");

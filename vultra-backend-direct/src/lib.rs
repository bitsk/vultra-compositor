// SPDX-License-Identifier: GPL-3.0-or-later
//! Records the desktop directly into its owner's active sRGB scanout render pass.
mod atw;
mod atw_capture;
mod atw_optics;
mod backend;
mod companion;
mod controllers;
mod native;
mod optical_columns;
mod optical_indices;
mod optical_occlusion;
mod optical_opaque;
pub use backend::Backend;
pub use native::{ControllerRay, Display};
mod optical_tiles;
pub use optical_indices::OpticalIndices;
mod projection;
mod band_budget;
mod qsp1;
mod scene;
mod static_islands;
#[cfg(test)]
mod visibility_tests;
pub use scene::{
    Eye, IslandPatch, MAX_SURFACES, Panorama, Surface, SurfaceEffect, Texture, VisibilityStats,
};
pub use xr_component_ipc::{AetherPreset, AetherUniformBlock};

use anyhow::{Context, Result};
use ash::vk;
pub use optical_tiles::{OpticalGrid, OpticalRegion};
use projection::ProjectionFrame;
use scene::Scene;
use std::{io::Cursor, rc::{Rc, Weak}};
use vultra_gpu::{Buffer, Gpu};

const SLOTS: usize = 2;

// Only used with float arrays, mesh indices and the explicitly padded std140 Scene.
unsafe fn bytes<T>(items: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(items.as_ptr().cast(), std::mem::size_of_val(items)) }
}

struct Shaders<'a> {
    device: &'a ash::Device,
    modules: Vec<vk::ShaderModule>,
}
impl Shaders<'_> {
    fn module(&mut self, code: &[u8]) -> Result<vk::ShaderModule> {
        let words = ash::util::read_spv(&mut Cursor::new(code))?;
        let module = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
        };
        self.modules.push(module);
        Ok(module)
    }
}
impl Drop for Shaders<'_> {
    fn drop(&mut self) {
        for module in self.modules.drain(..) {
            unsafe { self.device.destroy_shader_module(module, None) }
        }
    }
}

struct Graphics {
    gpu: Rc<Gpu>,
    companions: companion::Meshes,
    depth_sampler: vk::Sampler,
    projection_sampler: vk::Sampler,
    descriptors: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    atw: bool,
    pipelines: [[vk::Pipeline; 49]; 2],
}
impl Drop for Graphics {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            for p in self.pipelines.into_iter().flatten() {
                d.destroy_pipeline(p, None)
            }
            d.destroy_sampler(self.depth_sampler, None);
            d.destroy_sampler(self.projection_sampler, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.descriptors, None);
        }
    }
}
impl Graphics {
    fn new(
        gpu: Rc<Gpu>,
        render_passes: [vk::RenderPass; 2],
        openxr: bool,
        camera: bool,
        coverage: bool,
        atw: bool,
    ) -> Result<Self> {
        let mut g = Self {
            atw,
            companions: companion::Meshes::new(Rc::clone(&gpu))?,
            gpu,
            depth_sampler: vk::Sampler::null(),
            projection_sampler: vk::Sampler::null(),
            descriptors: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipelines: [[vk::Pipeline::null(); 49]; 2],
        };
        let device = &g.gpu.device;
        let mut bindings = vec![
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(12)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(9)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX),
        ];
        if atw {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(11)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(10)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
            );
        }
        if openxr {
            for binding in [7, 8] {
                bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                );
            }
        }
        unsafe {
            if openxr {
                let properties = g
                    .gpu
                    .instance
                    .get_physical_device_properties(g.gpu.physical);
                anyhow::ensure!(
                    properties.limits.max_per_stage_descriptor_samplers
                        >= bindings
                            .iter()
                            .filter(
                                |b| b.descriptor_type == vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                            )
                            .map(|b| b.descriptor_count)
                            .sum::<u32>(),
                    "Vulkan device has too few sampled-image slots for direct OpenXR"
                );
                let sampling = vk::SamplerCreateInfo::default()
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
                g.projection_sampler = device.create_sampler(
                    &sampling
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR),
                    None,
                )?;
                g.depth_sampler = device.create_sampler(
                    &sampling
                        .mag_filter(vk::Filter::NEAREST)
                        .min_filter(vk::Filter::NEAREST),
                    None,
                )?;
            }
            g.descriptors = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
                .size(80)];
            g.layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[g.descriptors])
                    .push_constant_ranges(&push),
                None,
            )?;
        }
        let mut shaders = Shaders {
            device,
            modules: Vec::new(),
        };
        let vert = shaders.module(include_bytes!(concat!(env!("OUT_DIR"), "/mesh.spv")))?;
        let vertex_binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: 32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 16,
            },
        ];
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let rgba = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let background = [rgba];
        let dual_source = [rgba
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC1_COLOR)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(if coverage || atw {
                vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
            } else {
                vk::BlendFactor::ZERO
            })
            .alpha_blend_op(vk::BlendOp::ADD)];
        let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
        let entries = [vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: 4,
        }];
        let coverage_data = u32::from(coverage).to_ne_bytes();
        let specialization = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&coverage_data);
        macro_rules! shader {
            ($file:literal) => {
                shaders.module(include_bytes!(concat!(env!("OUT_DIR"), "/", $file)))?
            };
        }
        macro_rules! fragment {
            ($file:literal) => {
                (shader!($file), include!(concat!(env!("OUT_DIR"), "/", $file, ".dual")))
            };
        }
        let layer = shader!("layer-mesh.spv");
        let mut variants = vec![
            (0, vert, fragment!("sky.spv")),
            (
                16,
                shader!("opaque-core-mesh.spv"),
                fragment!("opaque-core.spv"),
            ),
            (
                17,
                shader!("sky-mesh-backdrop.spv"),
                fragment!("sky-window-backdrop.spv"),
            ),
            (
                31,
                shader!("sky-mesh-backdrop.spv"),
                fragment!("rgb-sky-window-backdrop.spv"),
            ),
            (
                34,
                shader!("sky-mesh-backdrop.spv"),
                fragment!("full-rgb-sky-window-backdrop.spv"),
            ),
            (
                18,
                shader!("panorama-mesh-backdrop.spv"),
                fragment!("panorama-window-backdrop.spv"),
            ),
            (
                32,
                shader!("panorama-mesh-backdrop.spv"),
                fragment!("rgb-panorama-window-backdrop.spv"),
            ),
            (
                35,
                shader!("panorama-mesh-backdrop.spv"),
                fragment!("full-rgb-panorama-window-backdrop.spv"),
            ),
            (1, shader!("panorama-mesh.spv"), fragment!("panorama-sky.spv")),
            (3, layer, fragment!("glass.spv")),
            (4, layer, fragment!("window.spv")),
            (22, layer, fragment!("flat-window.spv")),
            (5, layer, fragment!("rank-glass.spv")),
            (29, layer, fragment!("rank-flat-rgb.spv")),
            (30, layer, fragment!("rank-flat-glass.spv")),
            (43, layer, fragment!("desktop-flat.spv")),
            (44, layer, fragment!("desktop-bsp.spv")),
            (38, layer, fragment!("bsp-flat-rgb.spv")),
            (39, layer, fragment!("bsp-flat-glass.spv")),
            (40, layer, fragment!("bsp-rgb.spv")),
            (41, layer, fragment!("bsp-glass.spv")),
            (42, layer, fragment!("bsp-companion.spv")),
            (37, shader!("flat-core-mesh.spv"), fragment!("flat-core.spv")),
            (27, shader!("flat-core-mesh.spv"), fragment!("flat-core.spv")),
            (28, shader!("opaque-core-mesh.spv"), fragment!("opaque-core.spv")),
            (25, layer, fragment!("body-only.spv")),
            (26, layer, fragment!("body-halo.spv")),
            (6, layer, fragment!("rank-window.spv")),
            (10, shader!("planar-mesh.spv"), fragment!("planar-window.spv")),
        ];
        if camera {
            variants.push((
                19,
                shader!("camera-mesh-backdrop.spv"),
                fragment!("camera-window-backdrop.spv"),
            ));
            variants.push((
                33,
                shader!("camera-mesh-backdrop.spv"),
                fragment!("rgb-camera-window-backdrop.spv"),
            ));
            variants.push((
                36,
                shader!("camera-mesh-backdrop.spv"),
                fragment!("full-rgb-camera-window-backdrop.spv"),
            ));
            variants.push((2, shader!("camera-mesh.spv"), fragment!("camera-sky.spv")));
        }
        if openxr {
            variants.extend([
                (
                    20,
                    shader!("sky-mesh-backdrop.spv"),
                    fragment!("projection-with-sky.spv"),
                ),
                (15, shader!("planar-mesh.spv"), fragment!("fused-planar.spv")),
                (7, layer, fragment!("depth-glass.spv")),
                (8, layer, fragment!("depth-window.spv")),
                (9, shader!("projection-mesh.spv"), fragment!("projection.spv")),
                (11, layer, fragment!("band-glass.spv")),
                (12, layer, fragment!("band-window.spv")),
                (
                    13,
                    shader!("projection-mesh.spv"),
                    fragment!("rank-projection.spv"),
                ),
                (
                    14,
                    shader!("planar-band-mesh.spv"),
                    fragment!("planar-band.spv"),
                ),
            ]);
        }
        let mut position_only = None;
        if atw {
            let identity_mesh = shader!("atw-identity-mesh.spv");
            position_only = Some(identity_mesh);
            variants.push((21, shader!("atw-mesh.spv"), fragment!("atw-background.spv")));
            variants.push((23, shader!("atw-focus-mesh.spv"), fragment!("atw-colour.spv")));
            variants.push((47, shader!("atw-mesh.spv"), fragment!("atw-moving-bg.spv")));
            variants.push((48, shader!("atw-focus-mesh.spv"), fragment!("atw-moving-focus.spv")));
            variants.push((45, identity_mesh, fragment!("atw-identity-bg.spv")));
            variants.push((46, shader!("atw-focus-only.spv"), fragment!("atw-identity-focus.spv")));
            variants.push((24, shader!("atw-focus-only.spv"), fragment!("atw-focus-colour.spv")));
        }
        for (slot, vert, (fragment, writes_opacity)) in variants {
            let attributes = if Some(vert) == position_only { &attrs[..1] } else { &attrs[..] };
            let input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vertex_binding)
                .vertex_attribute_descriptions(attributes);
            let mut frag_stage = vk::PipelineShaderStageCreateInfo::default()
                .name(c"main")
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fragment);
            if !matches!(slot, 16 | 21 | 23 | 24 | 27 | 28 | 37 | 45..=48) {
                frag_stage = frag_stage.specialization_info(&specialization);
            }
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .name(c"main")
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vert),
                frag_stage,
            ];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(
                if writes_opacity { &dual_source } else { &background },
            );
            for (i, &pass) in render_passes.iter().enumerate() {
                if pass == vk::RenderPass::null() || (i == 1 && matches!(slot, 16 | 37)) {
                    continue;
                }
                let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                    .depth_test_enable(i == 0 && (slot < 15 || matches!(slot, 16 | 22 | 25..=30 | 37..=44)))
                    .depth_write_enable(i == 0 && matches!(slot, 16 | 37))
                    .depth_compare_op(vk::CompareOp::LESS);
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&multisample)
                    .depth_stencil_state(&depth)
                    .color_blend_state(&blend)
                    .dynamic_state(&dynamic)
                    .layout(g.layout)
                    .render_pass(pass);
                let result = unsafe {
                    device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
                };
                match result {
                    Ok(handles) => g.pipelines[i][slot] = handles[0],
                    Err((partial, e)) => {
                        for p in partial {
                            unsafe { device.destroy_pipeline(p, None) }
                        }
                        return Err(e).context("create direct optical graphics pipeline");
                    }
                }
            }
        }
        drop(shaders);
        Ok(g)
    }
}

#[derive(Default)]
struct PlanBindings {
    producer: Weak<DrawPlan>,
    sets: Vec<vk::DescriptorSet>,
    offsets: Vec<u32>,
}

impl PlanBindings {
    fn retains(&self, plan: &DrawPlan) -> bool {
        std::ptr::eq(self.producer.as_ptr(), plan)
    }

    fn descriptor(&self, draw: &OpticalDraw) -> (vk::DescriptorSet, u32) {
        (self.sets[draw.set], self.offsets[draw.uniform])
    }
}

struct Slot {
    bindings: PlanBindings,
    gpu: Rc<Gpu>,
    pool: vk::DescriptorPool,
    capacity: usize,
    uniform: Buffer,
    stride: u64,
}
impl Drop for Slot {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_descriptor_pool(self.pool, None) }
    }
}
impl Slot {
    fn new(graphics: &Graphics, capacity: usize) -> Result<Self> {
        let gpu = &graphics.gpu;
        let device = &gpu.device;
        let limits = unsafe { gpu.instance.get_physical_device_properties(gpu.physical) }.limits;
        let align = limits.min_uniform_buffer_offset_alignment.max(16);
        let stride = (size_of::<Scene>() as u64).next_multiple_of(align);
        let uniform = Buffer::host(
            Rc::clone(gpu),
            stride * capacity as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let mut slot = Self {
            gpu: Rc::clone(gpu),
            pool: vk::DescriptorPool::null(),
            bindings: PlanBindings::default(),
            capacity,
            uniform,
            stride,
        };
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                descriptor_count: capacity as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: capacity as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: (capacity + 2 * capacity * usize::from(graphics.atw)
                    + capacity
                        * if graphics.depth_sampler == vk::Sampler::null() {
                            2
                        } else {
                            4
                        }) as u32,
            },
        ];
        unsafe {
            slot.pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&sizes)
                    .max_sets(capacity as u32),
                None,
            )?;
        }
        Ok(slot)
    }
}

#[derive(Clone, Copy)]
struct OpticalDraw {
    pipeline: usize,
    desktop_rgba: bool,
    core: Option<(vk::Rect2D, u32, u32)>,
    set: usize,
    uniform: usize,
    params: [i32; 4],
    scissor: vk::Rect2D,
    first: u32,
    count: u32,
}

// A job retains the source image views and samplers. Draws reference logical
// indices only; descriptor sets and dynamic offsets belong to the retired slot.
#[derive(Default)]
struct DrawPlan {
    set_count: usize,
    uniforms: Vec<Scene>,
    textures: Vec<(usize, u32, Texture)>,
    stats: VisibilityStats,
    plans: [Vec<OpticalDraw>; 2],
    camera_window: [Option<vk::Rect2D>; 2],
    covers: [Vec<(usize, vk::Rect2D)>; 2],
}

impl DrawPlan {
    fn band_work(&self, along_x: bool, extent: u32) -> [i64; band_budget::CELLS] {
        let mut work = [1; band_budget::CELLS];
        for draw in self.plans.iter().flatten() {
            let s = draw.scissor;
            let (start, width, cross) = if along_x {
                (s.offset.x, s.extent.width, s.extent.height)
            } else {
                (s.offset.y, s.extent.height, s.extent.width)
            };
            let start = i64::from(start);
            let end = start + i64::from(width);
            for (i, cell) in work.iter_mut().enumerate() {
                let edge = |index: usize| i64::from(extent) * index as i64 / band_budget::CELLS as i64;
                let span = (end.min(edge(i+1)) - start.max(edge(i))).max(0);
                *cell += span * i64::from(cross);
            }
        }
        work
    }
}

#[derive(Clone, Copy, Default)]
struct PlanProfile {
    regions_ns: i64,
    descriptors_ns: i64,
    layers_ns: i64,
    builds: u32,
    binds: u32,
}

pub struct DirectRenderer {
    // Populated only for an explicitly profiled isolated replay. Durations are
    // scan-thread CPU time for visibility/partition, initial descriptors and
    // remaining per-eye plan construction, respectively.
    plan_profile: Option<PlanProfile>,
    native_probe: Option<i64>,
    native_timers: Option<[vultra_compositor::gpu_timing::Timer; SLOTS]>,
    native_samples: [Option<i64>; SLOTS],
    graphics: Graphics,
    vertices: Buffer,
    indices: Buffer,
    grids: [OpticalGrid; 2],
    panorama_uv_step: [[f32; 2]; 2],
    scene_optimizations: bool,
    panel_ranges: Option<[optical_indices::PanelRows; 2]>,
    columns: Option<optical_columns::Columns>,
    slots: Vec<Slot>,
    warp_slots:Vec<Slot>,
    producer_clip:Option<vk::Rect2D>,
    atw_periphery: [(u32,u32);2],
    atw_focus: Option<(hyperspace_scene::spatial::Frame, vk::ImageView)>,
}

impl DirectRenderer {
    /// Attach the existing companion meshes after latching the two real eye views.
    pub fn append_companion(
        &self,
        companion: Option<hyperspace_scene::backend::CompanionScene<'_>>,
        eyes: &[Eye; 2],
        surfaces: &mut Vec<Surface>,
    ) -> Option<xr_agent_avatar::Presentation> {
        self.graphics.companions.append(companion?, eyes, surfaces)
    }

    pub fn new(
        gpu: Rc<Gpu>,
        render_passes: [vk::RenderPass; 2],
        vertices: &[[f32; 8]],
        indices: &[u32],
        optics: [(u32, u32, [f32; 4]); 2],
        openxr: bool,
        camera: bool,
        atw: bool,
    ) -> Result<Self> {
        Self::with_mesh(
            gpu,
            render_passes,
            vertices,
            indices,
            optics,
            openxr,
            camera,
            false,
            atw,
        )
    }

    /// Undistorted stereo output with premultiplied alpha for a remote compositor.
    pub fn new_rectilinear(gpu: Rc<Gpu>, render_pass: vk::RenderPass) -> Result<Self> {
        let vertices = [
            [-1., -1., 0., 0., 0., 0., 0., 0.],
            [1., -1., 1., 0., 1., 0., 1., 0.],
            [-1., 1., 0., 1., 0., 1., 0., 1.],
            [1., 1., 1., 1., 1., 1., 1., 1.],
        ];
        let rotation = [1., 0., 0., 1.];
        Self::with_mesh(
            gpu,
            [vk::RenderPass::null(), render_pass],
            &vertices,
            &[0, 1, 2, 3, 0, 1, 2, 3],
            [(0, 4, rotation), (4, 4, rotation)],
            false,
            false,
            true,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_mesh(
        gpu: Rc<Gpu>,
        render_passes: [vk::RenderPass; 2],
        vertices: &[[f32; 8]],
        indices: &[u32],
        optics: [(u32, u32, [f32; 4]); 2],
        openxr: bool,
        camera: bool,
        coverage: bool,
        atw: bool,
    ) -> Result<Self> {
        let (grids, mut packed) = OpticalGrid::calibrate(vertices, indices, optics)?;
        // Upper bounds on the separation in optical UV of any two vertices in
        // a single nondegenerate calibration triangle. Include the original
        // untrimmed panel ranges, which the full-screen sky can address.
        let panorama_uv_step = optics.map(|(first, count, _)| {
            let mut step = [0.0_f32; 2];
            for tri in indices[first as usize..(first + count) as usize].windows(3) {
                if tri[0] == tri[1] || tri[0] == tri[2] || tri[1] == tri[2] {
                    continue;
                }
                for (axis, max_step) in step.iter_mut().enumerate() {
                    let uv = |i: usize| vertices[tri[i] as usize][4 + axis];
                    *max_step = max_step.max(uv(0).max(uv(1)).max(uv(2)) - uv(0).min(uv(1)).min(uv(2)));
                }
            }
            step
        });
        let panel_ranges = if render_passes[0] != vk::RenderPass::null()
            && optics.iter().all(|&(first, count, rot)| {
                optical_indices::covers_viewport(
                    vertices,
                    &indices[first as usize..first as usize + count as usize],
                    rot,
                )
            }) {
            let mut pack = |(first, count, _): (u32, u32, [f32; 4])| {
                optical_indices::pack_panel_strip(
                    vertices,
                    &indices[first as usize..(first + count) as usize],
                    &mut packed,
                )
            };
            Some([pack(optics[0])?, pack(optics[1])?])
        } else {
            None
        };
        let mut atw_periphery=[(0,0);2];
        if atw {
            anyhow::ensure!(panel_ranges.is_some(),"ATW requires a native rectangular mesh");
            for (eye,(first,count,_)) in optics.iter().copied().enumerate() {
                let native=&indices[first as usize..(first+count) as usize];
                let base=native[0];let cols=native[2]-base;let rows=1+count/(2*cols+2);
                let start=packed.len();
                for top in (0..rows-1).step_by(4) {
                    let bottom=(top+4).min(rows-1);
                    packed.push(base+top*cols);
                    for x in (0..cols-1).step_by(4).chain(std::iter::once(cols-1)) {
                        packed.extend_from_slice(&[base+top*cols+x,base+bottom*cols+x]);
                    }
                    packed.push(base+bottom*cols+cols-1);
                }
                atw_periphery[eye]=(u32::try_from(start)?,u32::try_from(packed.len()-start)?);
            }
        }
        let columns = panel_ranges.as_ref().map(|_| optical_columns::Columns::new(vertices, &mut packed)).transpose()?;
        let make_buffer = |usage, data: &[u8]| -> Result<Buffer> {
            let b = Buffer::host(Rc::clone(&gpu), data.len() as u64, usage)?;
            b.write(data)?;
            Ok(b)
        };
        let vertices = make_buffer(
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
            unsafe { bytes(vertices) },
        )?;
        let indices = make_buffer(vk::BufferUsageFlags::INDEX_BUFFER, unsafe {
            bytes(&packed)
        })?;
        let graphics = Graphics::new(
            Rc::clone(&gpu),
            render_passes,
            openxr,
            camera,
            coverage,
            atw,
        )?;
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            slots.push(Slot::new(&graphics, 2)?);
        }
        let warp_slots=if atw {
            (0..SLOTS).map(|_|Slot::new(&graphics,2)).collect::<Result<Vec<_>>>()?
        } else {Vec::new()};
        Ok(Self {
            producer_clip:None,warp_slots,
            plan_profile: None,
            native_probe: None,
            native_samples: [None; SLOTS],
            native_timers: None,
            graphics,
            vertices,
            indices,
            grids,
            panorama_uv_step,
            scene_optimizations: std::env::var_os("VULTRA_DIRECT_SCENE_BASELINE").as_deref()
                != Some(std::ffi::OsStr::new("1")),
            panel_ranges,
            columns,
            atw_periphery,
            atw_focus: None,
            slots,
        })
    }

    /// Record into an already active single-attachment colour render pass (e.g. WiVRn export).
    pub fn record_rectilinear(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        eyes: &[Eye; 2],
        surfaces: &[Surface],
        theme: &AetherUniformBlock,
        panorama: Option<Panorama>,
        extent: vk::Extent2D,
    ) -> Result<VisibilityStats> {
        self.retire(slot)?;
        self.record(
            cmd,
            slot,
            eyes,
            surfaces,
            theme,
            panorama,
            None,
            None,
            extent,
            |_| {},
        )
    }

    pub(crate) fn retire(&mut self, slot: usize) -> Result<()> {
        if let Some(frame) = self.native_samples[slot].take()
            && let Some(timers) = &self.native_timers
            && let Ok([sky, full, copy, overlay]) = timers[slot].intervals(&mut [0; 5])
        {
            eprintln!("DIRECT_NATIVE_TIMING frame={frame} sky_pass_ns={sky:.0} full_pass_ns={full:.0} incremental_surfaces_ns={:.0} history_copy_ns={copy:.0} post_history_overlay_ns={overlay:.0}", full - sky);
        }
        // Sets from the old recording can retain handles in unvisited bindings
        // when a projection or DMA-BUF disappears from the next scene.
        if let Some(w)=self.warp_slots.get(slot){
            unsafe{w.gpu.device.reset_descriptor_pool(w.pool,vk::DescriptorPoolResetFlags::empty())?;}
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_plan(
        &mut self,
        eyes: &[Eye; 2],
        surfaces: &[Surface],
        theme: &AetherUniformBlock,
        panorama: Option<Panorama>,
        projections: Option<&ProjectionFrame>,
        camera: Option<&qsp1::StereoCamera>,
    ) -> Result<DrawPlan> {
        let timing = self.plan_profile.is_some();
        let stamp = || if timing { vultra_compositor::timeline::thread_cpu() } else { 0 };
        let start_cpu = stamp();
        let (visible, mut stats) = Scene::visible(eyes, surfaces);
        let regions = [
            self.grids[0].regions(
                &eyes[0],
                &visible,
                projections.is_some(),
                self.scene_optimizations.then_some(&mut stats.occluded[0]),
            )?,
            self.grids[1].regions(
                &eyes[1],
                &visible,
                projections.is_some(),
                self.scene_optimizations.then_some(&mut stats.occluded[1]),
            )?,
        ];
        let regions_cpu = stamp();
        let mut textures = Vec::new();
        let mut bind = |set, binding, texture| textures.push((set, binding, texture));
        let mut uniforms = Vec::new();
        let mut next = 0;
        let mut plans: [Vec<OpticalDraw>; 2] = Default::default();
        let mut camera_window = [None; 2];
        let mut covers: [Vec<(usize, vk::Rect2D)>; 2] = Default::default();
        for (eye_index, (eye, regions)) in eyes.iter().zip(regions).enumerate() {
            let area = eye.viewport;
            let allow_cores = self.graphics.pipelines[0][0] != vk::Pipeline::null() && projections.is_none();
            let draws = &mut plans[eye_index];
            let grid = &self.grids[eye_index];
            let backdrop = projections.is_none()
                && regions.len() == 1
                && matches!(regions[0].surfaces.as_slice(), [s] if s.texture.is_some()
                    && s.frame.curve == 0. && !s.glass_edge && matches!(s.effect, SurfaceEffect::None)
                    && (camera.is_some() || grid.surface_mesh(eye,s.frame).is_some_and(|(r,_,_)| r == area)))
                && (camera.is_some() || panorama.is_some() || theme.sky != [[0.; 4]; 3]);
            let projection_sky = !self.graphics.atw
                && projections.is_some_and(|p| p.count == 1)
                && regions.len() == 1
                && matches!(regions[0].surfaces.as_slice(), [s] if s.texture.is_some() && s.frame.curve==0. && !s.glass_edge && matches!(s.effect, SurfaceEffect::None))
                && panorama.is_none()
                && camera.is_none();
            if !projection_sky
                && !backdrop
                && (camera.is_some() || panorama.is_some() || theme.sky != [[0.; 4]; 3])
            {
                let set = next;
                let uniform = uniforms.len();
                next += 1;
                let (mut scene, _) = Scene::pack(&[], [[0.; 4]; MAX_SURFACES], theme, panorama)?;
                let pipeline = if let Some(c) = camera {
                    scene.camera = c.eyes[eye_index];
                    bind(set, 3, c.texture);
                    2
                } else if let Some(p) = panorama {
                    bind(set, 3, p.texture);
                    1
                } else {
                    0
                };
                uniforms.push(scene);
                let (first, count) = grid.full_range();
                draws.push(OpticalDraw {
                    desktop_rgba: false,
                    pipeline,
                    core: None,
                    set,
                    uniform,
                    params: [0, 0, 0, if self.graphics.atw { 0 } else { -1 }],
                    scissor: area,
                    first,
                    count,
                });
                stats.optical_draws += 1;
                stats.submitted_indices += u64::from(count);
                stats.sky_pixels[eye_index] =
                    u64::from(area.extent.width) * u64::from(area.extent.height);
            }
            let mut surface_meshes = Vec::with_capacity(visible.len());
            for region in regions {
                let n = region.surfaces.len();
                let p = projections.map_or(0, |p| p.count);
                if n + p == 0 {
                    continue;
                }
                let ordered = n < 2 || region.ordered;
                let ranked = !ordered || p > 1;
                let flat_rank = ranked && p == 0 && region.surfaces.iter().all(|s|
                    s.frame.curve == 0. && matches!(s.effect, SurfaceEffect::None));
                let pair = if ranked && p == 0 {
                    companion::enclosing_halo(&region.surfaces)
                } else {
                    None
                };
                let fused = !self.graphics.atw
                    && p == 1
                    && matches!(region.surfaces.as_slice(),
                    [s] if s.frame.curve == 0. && s.texture.is_some() && !s.glass_edge && matches!(s.effect, SurfaceEffect::None));
                let (mut scene, _) = Scene::pack(
                    &region.surfaces,
                    region.bounds,
                    theme,
                    if backdrop { panorama } else { None },
                )?;
                if p == 0 && (!ranked || pair.is_some() || region.plane_draws.is_some()) {
                    self.graphics.companions.project_faces(
                        &mut scene, eye, &region.surfaces, &region.bounds,
                    );
                }
                if self.scene_optimizations && p == 0 && (ordered || region.plane_draws.is_some()) && !backdrop {
                    for (i, surface) in region.surfaces.iter().enumerate() {
                        stats.constant_field_pixels += grid.certify_colour(&mut scene, i, eye, surface);
                    }
                }
                if backdrop && let Some(c) = camera {
                    scene.camera = c.eyes[eye_index];
                }
                let uniform = uniforms.len();
                if let Some(frame) = projections {
                    let mut layers = frame.projections[eye_index];
                    if fused {
                        layers[0] = layers[0].relative_to(eye);
                    }
                    scene.set_projections(layers, frame.count);
                }
                uniforms.push(scene);
                let first_set = next;
                next += n + p;
                let mut scissors = Vec::with_capacity(n);
                for surface in &region.surfaces {
                    let frame = (surface.bounds_frame(), surface.volume_radius());
                    let scissor = surface_meshes
                        .iter()
                        .find(|(f, _)| *f == frame)
                        .map(|(_, rect)| *rect)
                        .unwrap_or_else(|| {
                            let rect = grid.surface_mesh_with_volume(eye, frame.0, frame.1);
                            surface_meshes.push((frame, rect));
                            rect
                        });
                    let rect = scissor.and_then(|(bounds, first, count)| {
                        let clipped = intersect_scissor(bounds, region.scissor)?;
                        Some(if count < region.count {
                            (clipped, first, count)
                        } else {
                            (clipped, region.first, region.count)
                        })
                    });
                    scissors.push(rect);
                }
                let mut pipelines = Vec::with_capacity(n + p);
                for i in 0..n + p {
                    let set = first_set + i;
                    if let Some(frame) = projections {
                        let first = frame.views[eye_index][0].0;
                        for (j, binding) in [7, 8].into_iter().enumerate() {
                            let d = frame.views[eye_index][j].1;
                            // The depth variant statically declares both bindings.
                            // Layers without depth return before sampling that binding.
                            bind(
                                set,
                                binding,
                                Texture {
                                    chroma: None,
                                    view: if d == vk::ImageView::null() { first } else { d },
                                    sampler: self.graphics.depth_sampler,
                                },
                            );
                        }
                        if fused && i == 0 {
                            bind(
                                set,
                                3,
                                Texture {
                                    chroma: None,
                                    view: first,
                                    sampler: self.graphics.projection_sampler,
                                },
                            );
                        }
                        if i >= n {
                            bind(
                                set,
                                1,
                                Texture {
                                    chroma: None,
                                    view: frame.views[eye_index][i - n].0,
                                    sampler: self.graphics.projection_sampler,
                                },
                            );
                            pipelines.push(if ranked { 13 } else { 9 });
                            continue;
                        }
                    }
                    if backdrop {
                        if let Some(c) = camera {
                            bind(set, 3, c.texture);
                        } else if let Some(p) = panorama {
                            bind(set, 3, p.texture);
                        }
                    }
                    let surface = &region.surfaces[i];
                    let texture = surface.texture;
                    if let Some(t) = texture {
                        bind(set, 1, t);
                        bind(set, 12, Texture { view: t.chroma.unwrap_or(t.view), ..t });
                    }
                    let group = if p != 0 {
                        if ranked { 7 } else { 11 }
                    } else if ranked {
                        5
                    } else {
                        3
                    };
                    let planar = texture.is_some()
                        && surface.frame.curve == 0.
                        && !surface.glass_edge
                        && matches!(surface.effect, SurfaceEffect::None);
                    let pipeline = match (group, planar) {
                        (_, _) if backdrop => {
                            let background = if camera.is_some() {
                                19
                            } else if panorama.is_some() {
                                18
                            } else {
                                17
                            };
                            match texture {
                                Some(t) if t.chroma.is_some() => background,
                                _ if grid.covers_optical_field(eye, surface) => background + 17,
                                _ => background + 14,
                            }
                        }
                        (_, _) if projection_sky => 20,
                        (_, _) if fused => 15,
                        (_, _) if pair.is_some() => 26,
                        (_, _) if flat_rank && texture.is_some() => 29,
                        (_, _) if flat_rank => 30,
                        (3, _) if matches!(surface.effect, SurfaceEffect::Mesh { .. }) => 25,
                        (3, false) if self.scene_optimizations
                            && texture.is_some()
                            && surface.frame.curve == 0.
                            && matches!(surface.effect, SurfaceEffect::None) => 22,
                        (3, true) => 10,
                        (11, true) => 14,
                        _ => group + usize::from(texture.is_some()),
                    };
                    if matches!(pipeline, 19 | 33 | 36) {
                        camera_window[eye_index] = scissors[i].map(|s| s.0);
                    }
                    pipelines.push(pipeline);
                }
                stats.busiest_region = stats.busiest_region.max(n + p);
                let mut draw = |i: usize, rank: i32| {
                    let flat_piece = p == 0 && rank >= 1 << 28
                        && region.surfaces[i].frame.curve == 0. && region.surfaces[i].volume_radius().is_none();
                    let (scissor, first, count) = if flat_piece {
                        let Some(frame) = optical_tiles::piece_frame(eye, &region.surfaces, i, rank) else {return};
                        let Some((rect, first, count)) = grid.surface_mesh(eye, frame) else {return};
                        let Some(rect) = intersect_scissor(rect, region.scissor) else {return};
                        (rect, first, count)
                    } else if i < n && !fused && !backdrop {
                        let Some(scissor) = scissors[i] else {
                            return;
                        };
                        scissor
                    } else {
                        (region.scissor, region.first, region.count)
                    };
                    let source = if i < n { i } else { i - n };
                    let mark = if self.graphics.atw {
                        i32::from(
                            i < n
                                && self.atw_focus.is_some_and(|(frame, view)| {
                                    region.surfaces[i].frame == frame
                                        && region.surfaces[i]
                                            .texture
                                            .is_some_and(|t| t.view == view)
                                }),
                        )
                    } else {
                        -1
                    };
                    // Plain rank occupies four bits. The optional exclusion
                    // mask leaves the Scene block and unpruned callers intact.
                    let command = if ranked && p == 0 && pair.is_none() && (0..16).contains(&rank) {
                        let exclude = ((1u32 << n) - 1) & !region.farther_masks[i];
                        rank | ((exclude as i32) << 4)
                    } else { rank };
                    let params = [source as i32, command, 0, mark];
                    let uncut = p == 0 && rank < 0 && (ordered || region.plane_draws.is_some());
                    let pipeline = if uncut && ranked {
                        let s = &region.surfaces[i];
                        match (s.texture, s.effect) {
                            (None, SurfaceEffect::Mesh { .. }) => 25,
                            (Some(_), SurfaceEffect::None) if s.frame.curve == 0. && !s.glass_edge => 10,
                            (Some(_), SurfaceEffect::None) if s.frame.curve == 0. && self.scene_optimizations => 22,
                            (texture, _) => 3 + usize::from(texture.is_some()),
                        }
                    } else if p == 0 && rank >= 1 << 28 {
                        let s = &region.surfaces[i];
                        match (flat_piece, s.texture, s.effect) {
                            (_, _, SurfaceEffect::Mesh { .. }) => 42,
                            (true, Some(_), _) => 38,
                            (true, None, _) => 39,
                            (false, Some(_), _) => 40,
                            (false, None, _) => 41,
                        }
                    } else { pipelines[i] };
                    let solid = if self.scene_optimizations && uncut && matches!(pipeline, 4 | 10 | 22) {
                        grid.solid_scissor(eye, &region.surfaces[i], scissor)
                    } else if self.scene_optimizations && flat_piece && pipeline == 38 {
                        let bounds = optical_tiles::piece_halfspaces(eye, &region.surfaces, i, rank);
                        grid.solid_piece(eye, &region.surfaces[i], scissor, &bounds)
                    } else {
                        None
                    };
                    if let Some(frame) = self.native_probe && i < n {
                        let s = &region.surfaces[i];
                        eprintln!("DIRECT_COVER_PROBE frame={frame} eye={eye_index} pipeline={pipeline} rank={rank} scissor_px={} curve={} alpha={} texture={} effect={} solid_hint={} flat_piece={flat_piece} uncut={uncut} proof_px={}",
                            u64::from(scissor.extent.width) * u64::from(scissor.extent.height),
                            s.frame.curve, s.tint[3], s.texture.is_some(), !matches!(s.effect, SurfaceEffect::None),
                            s.coverage.has_solid(), solid.map_or(0, |r| u64::from(r.extent.width)*u64::from(r.extent.height)));
                    }
                    if let Some(rect) = solid {
                        covers[eye_index].push((draws.len(), rect));
                    }
                    // Preserve the native overwrite render pass and its optical
                    // sampling grid when depth is optional. The certified colour
                    // pipeline overwrites the same interior in that pass.
                    let core = if allow_cores && uncut && pipeline == 22 && self.panel_ranges.is_none() {
                        solid.filter(|r| u64::from(r.extent.width) * u64::from(r.extent.height) >= 65536)
                            .map(|r| (r, first, count))
                    } else if allow_cores && uncut && pipeline == 10
                        && (region.surfaces[i].coverage.encoding == hyperspace_scene::coverage::SampleEncoding::Opaque
                            || self.scene_optimizations && region.surfaces[i].coverage.has_solid())
                        && region.surfaces[i].tint[3] == 1.
                    {
                        grid.opaque_core(eye, &region.surfaces[i], self.scene_optimizations)
                            .and_then(|(rect, first, count)| intersect_scissor(rect, scissor).map(|r| (r, first, count)))
                    } else {
                        None
                    };
                    let desktop_rgba = i < n && region.surfaces[i].texture.is_some_and(|t| t.chroma.is_none())
                        && region.surfaces[i].coverage.empty == [0; 2]
                        && matches!(region.surfaces[i].effect, SurfaceEffect::None);
                    draws.push(OpticalDraw {
                        desktop_rgba,
                        pipeline,
                        core,
                        set: first_set + i,
                        uniform,
                        params,
                        scissor,
                        first,
                        count,
                    });
                    stats.optical_draws += 1;
                    stats.split_draws += usize::from(rank >= 1 << 28);
                    stats.rank_draws += usize::from(matches!(pipeline, 5..=8 | 13 | 29 | 30));
                    stats.full_rgb_windows += usize::from(matches!(pipeline, 34..=36));
                    stats.generic_windows += usize::from(pipeline == 4);
                    stats.planar_windows += usize::from(matches!(pipeline, 10 | 22));
                    stats.ordered_draws += usize::from(uncut || !ranked || pair.is_some());
                    stats.submitted_indices += u64::from(count);
                    stats.surface_pixels[eye_index] +=
                        u64::from(scissor.extent.width) * u64::from(scissor.extent.height);
                };
                if fused {
                    draw(0, -1);
                } else if let Some((halo, body)) = pair {
                    draw(halo, body as i32);
                } else if p == 0 && let Some(plan) = &region.plane_draws {
                    for &(i, partition) in plan {
                        draw(i, partition);
                    }
                } else if p == 0 && n == 2 && ranked {
                    // Each channel of surface 0 lies on exactly one side of
                    // surface 1. Draw surface 1 once between the two halves.
                    draw(0, 0);
                    draw(1, -1);
                    draw(0, 1);
                } else if ranked {
                    for rank in 0..n + p {
                        for i in 0..n + p {
                            if p != 0 || (region.rank_bounds[i].0..=region.rank_bounds[i].1).contains(&rank) {
                                draw(i, rank as i32);
                            }
                        }
                    }
                } else if p == 1 {
                    for i in (0..n).rev() {
                        draw(i, 0);
                    }
                    draw(n, -1);
                    for i in (0..n).rev() {
                        draw(i, 1);
                    }
                } else {
                    for i in (0..n).rev() {
                        draw(i, -1);
                    }
                }
            }
        }
        if let Some(profile) = &mut self.plan_profile {
            profile.regions_ns += regions_cpu - start_cpu;
            profile.layers_ns += stamp() - regions_cpu;
            profile.builds += 1;
        }
        Ok(DrawPlan { set_count: next, uniforms, textures, stats, plans, camera_window, covers })
    }

    /// The owner retires this slot's fence before reuse and retains image views,
    /// samplers and imported memory through completion of its submitted draw.
    pub(crate) fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        eyes: &[Eye; 2],
        surfaces: &[Surface],
        theme: &AetherUniformBlock,
        panorama: Option<Panorama>,
        projections: Option<&ProjectionFrame>,
        camera: Option<&qsp1::StereoCamera>,
        extent: vk::Extent2D,
        begin: impl Fn(bool),
    ) -> Result<VisibilityStats> {
        let plan = self.prepare_plan(eyes, surfaces, theme, panorama, projections, camera)?;
        self.bind_plan(slot, &plan)?;
        self.record_bound_plan(cmd, slot, eyes, extent, &plan, begin)
    }

    fn record_band(&mut self, cmd: vk::CommandBuffer, slot: usize, eyes: &[Eye; 2],
                   extent: vk::Extent2D, plan: &Rc<DrawPlan>, begin: impl Fn(bool)) -> Result<VisibilityStats> {
        if !self.slots[slot].bindings.retains(plan) {
            self.bind_plan(slot, plan)?;
            self.slots[slot].bindings.producer = Rc::downgrade(plan);
        }
        self.record_bound_plan(cmd, slot, eyes, extent, plan, begin)
    }

    fn bind_plan(&mut self, index: usize, plan: &DrawPlan) -> Result<()> {
        let start = self.plan_profile.map(|_| vultra_compositor::timeline::thread_cpu());
        let slot = &mut self.slots[index];
        slot.bindings.producer = Weak::new();
        if slot.capacity < plan.set_count {
            *slot = Slot::new(&self.graphics, plan.set_count.next_power_of_two())?;
        }
        let device = &self.graphics.gpu.device;
        unsafe { device.reset_descriptor_pool(slot.pool, vk::DescriptorPoolResetFlags::empty())?; }
        slot.bindings.offsets.clear();
        for (i, scene) in plan.uniforms.iter().enumerate() {
            let offset = u32::try_from(slot.stride * i as u64)?;
            slot.uniform.write_at(offset as usize, unsafe { bytes(std::slice::from_ref(scene)) })?;
            slot.bindings.offsets.push(offset);
        }
        slot.bindings.sets.clear();
        if plan.set_count > 0 {
            let layouts = vec![self.graphics.descriptors; plan.set_count];
            slot.bindings.sets = unsafe { device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(slot.pool).set_layouts(&layouts),
            )? };
            let uniform = [vk::DescriptorBufferInfo::default().buffer(slot.uniform.handle).range(size_of::<Scene>() as u64)];
            let meshes = [self.graphics.companions.descriptor()];
            let images: Vec<_> = plan.textures.iter().map(|(_, _, t)| vk::DescriptorImageInfo::default()
                .image_view(t.view).sampler(t.sampler).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)).collect();
            let sets = &slot.bindings.sets;
            let mut writes = Vec::with_capacity(sets.len() * 2 + images.len());
            for &set in sets {
                writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC).buffer_info(&uniform));
                writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(9)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&meshes));
            }
            for ((set, binding, _), image) in plan.textures.iter().zip(&images) {
                writes.push(vk::WriteDescriptorSet::default().dst_set(sets[*set]).dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(std::slice::from_ref(image)));
            }
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
        if let (Some(profile), Some(start)) = (&mut self.plan_profile, start) {
            profile.descriptors_ns += vultra_compositor::timeline::thread_cpu() - start;
            profile.binds += 1;
        }
        Ok(())
    }

    fn record_bound_plan(&mut self, cmd: vk::CommandBuffer, slot: usize, eyes: &[Eye; 2],
                         extent: vk::Extent2D, plan: &DrawPlan, begin: impl Fn(bool)) -> Result<VisibilityStats> {
        // A timestamp inside a Turnip GMEM pass sees only its last tile.
        // Time a separate sky-only pass with the same clipped draw plan,
        // then the entire original pass. Only the latter reaches scanout.
        if let Some(frame) = self.native_probe
            && self.native_timers.as_ref().is_some_and(|t| t[slot].enabled())
            && plan.plans.iter().all(|draws| draws.first().is_some_and(|d| d.pipeline <= 2))
        {
            let timers = self.native_timers.as_mut().unwrap();
            timers[slot].begin(cmd);
            self.record_plan(cmd, slot, eyes, extent, plan, &begin, true)?;
            unsafe {
                let d = &self.graphics.gpu.device;
                d.cmd_end_render_pass(cmd);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)], &[], &[]);
            }
            self.native_timers.as_ref().unwrap()[slot].mark(cmd, 1);
            self.native_samples[slot] = Some(frame);
        }
        self.record_plan(cmd, slot, eyes, extent, plan, &begin, false)
    }

    fn record_plan(&self, cmd: vk::CommandBuffer, slot: usize, eyes: &[Eye; 2], extent: vk::Extent2D,
                   plan: &DrawPlan, begin: &impl Fn(bool), sky_only: bool) -> Result<VisibilityStats> {
        let bindings = &self.slots[slot].bindings;
        let mut stats = plan.stats;
        let mut plans = plan.plans.clone();
        let camera_window = &plan.camera_window;
        let covers = &plan.covers;
        if let Some(strip) = self.producer_clip {
            for draw in plans.iter_mut().flatten() {
                draw.core = draw.core.and_then(|(rect, first, count)| {
                    Some((intersect_scissor(rect, strip)?, first, count))
                });
            }
        }
        let device = &self.graphics.gpu.device;
        let layout = self.graphics.layout;
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        unsafe {
            device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertices.handle], &[0]);
            device.cmd_bind_index_buffer(cmd, self.indices.handle, 0, vk::IndexType::UINT32);
        }
        let panel_ranges = self.panel_ranges.as_ref().filter(|_| {
            panel_viewports([eyes[0].viewport, eyes[1].viewport], extent)
                && plans.iter().zip(eyes).all(|(draws, eye)| {
                    draws.first().is_some_and(|d| {
                        matches!(d.pipeline, 0..=2 | 17..=20 | 31..=36) && d.scissor == eye.viewport
                    }) && draws.iter().all(|d| d.core.is_none())
                })
        });
        stats.overwrites_panel = panel_ranges.is_some();
        begin(stats.overwrites_panel);
        let mut emitted_draws = 0;
        let mut emitted_indices = 0;
        for (eye_index, (eye, mut draws)) in eyes.iter().zip(plans).enumerate() {
            let area = eye.viewport;
            if let Some(ranges) = panel_ranges {
                let rows = &ranges[eye_index];
                let first = &mut draws[0];
                stats.submitted_indices -= u64::from(first.count);
                (first.first, first.count) = rows.full();
                if let Some(window) = camera_window[eye_index].filter(|&window| window != area) {
                    // The scissor includes every RGB window hit. All five pieces write
                    // opaque colour, including calibrated black outside the lens.
                    first.scissor = window;
                    (first.first, first.count) = rows.scissor(eye, window);
                    let fused = *first;
                    for rect in outside_window(area, window, eye.panel_rotation[2] != 0.) {
                        let (start, count) = rows.scissor(eye, rect);
                        draws.push(OpticalDraw {
                            pipeline: 2,
                            first: start,
                            count,
                            scissor: rect,
                            ..fused
                        });
                        let pixels = u64::from(rect.extent.width) * u64::from(rect.extent.height);
                        stats.sky_pixels[eye_index] += pixels;
                        stats.surface_pixels[eye_index] -= pixels;
                        stats.optical_draws += 1;
                    stats.split_draws += usize::from(rank >= 1 << 28);
                    stats.rank_draws += usize::from(matches!(pipeline, 5..=8 | 13 | 29 | 30));
                        stats.submitted_indices += u64::from(count);
                    }
                }
                stats.submitted_indices += u64::from(draws[0].count);
            }
            if !covers[eye_index].is_empty() {
                let rows = self.panel_ranges.as_ref().map(|r| &r[eye_index]);
                let proofs = optical_opaque::proofs(&draws, &covers[eye_index]);
                optical_occlusion::trim(&mut draws, &covers[eye_index], eye, eye_index, rows, self.producer_clip, &mut stats);
                optical_opaque::specialize(&mut draws, &proofs, eye, rows, self.producer_clip, &mut stats);
            }
            let viewport = vk::Viewport {
                x: area.offset.x as f32,
                y: area.offset.y as f32,
                width: area.extent.width as f32,
                height: area.extent.height as f32,
                min_depth: 0.,
                max_depth: 1.,
            };
            unsafe {
                device.cmd_set_viewport(cmd, 0, &[viewport]);
                device.cmd_push_constants(cmd, layout, stages, 0, bytes(&eye.push()));
            }
            // A 16-bit depth code must distinguish each optical layer, including
            // the panel clear. Only ordered groups can use constant layer depth.
            let m = draws.len();
            let constant = optical_opaque::constant_piece(&draws, &plan.uniforms, self.producer_clip);
            let mut emit_part = |d: &OpticalDraw, pipeline: usize, z: f32, uniform_triangle: bool| unsafe {
                let clip=if let Some(region)=self.producer_clip {
                    let Some(hit)=intersect_scissor(d.scissor,region) else{return false}; hit
                } else { d.scissor };
                let pass_index = usize::from(
                    stats.overwrites_panel || self.graphics.pipelines[0][0] == vk::Pipeline::null(),
                );
                let shader = match (d.desktop_rgba, pipeline) {
                    (true, 22) => 43,
                    (true, 38) => 44,
                    _ => pipeline,
                };
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.graphics.pipelines[pass_index][shader],
                );
                let (set, offset) = bindings.descriptor(d);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[set],
                    &[offset],
                );
                // Constant clip depth preserves the layer's D16 code with one
                // viewport per eye. A density-map pass patches viewport state
                // in every GMEM bin whenever a draw changes that state.
                let mut params = d.params;
                if pipeline == 1 {
                    let [du, dv] = self.panorama_uv_step[eye_index];
                    let [left, right, up, down] = eye.fov;
                    // A rotation preserves this upper bound in world-ray space.
                    params[1] = i32::from((du * (right-left)).hypot(dv * (down-up)) <= 0.10);
                }
                if uniform_triangle { params[1] = -2; }
                params[2] = i32::from_ne_bytes(z.to_ne_bytes());
                device.cmd_push_constants(cmd, layout, stages, 64, bytes(&params));
                device.cmd_set_scissor(cmd, 0, &[clip]);
                if uniform_triangle {
                    device.cmd_draw(cmd, 3, 1, 0, 0);
                    emitted_draws += 1;
                    return true;
                }
                let mut range = (d.first, d.count);
                if let Some(rows) = self.panel_ranges.as_ref().map(|r| &r[eye_index])
                {
                    let (base, total) = rows.full();
                    if d.first >= base && d.first + d.count <= base + total {
                        let (first, count) = rows.scissor(eye, clip);
                        let start = first.max(d.first);
                        range = (start, (first + count).min(d.first + d.count).saturating_sub(start));
                    }
                }
                if let Some(columns) = &self.columns { range = columns.clip(eye, clip, range); }
                if range.1 > 0 {
                    emitted_indices += u64::from(range.1);
                    device.cmd_draw_indexed(cmd, range.1, 1, range.0, 0, 0);
                    emitted_draws += 1;
                }
                range.1 > 0
            };
            let z = |i: usize| ((m - i) as f32 - 0.5) / (m + 1) as f32;
            let mut emit = |i: usize, d: &OpticalDraw, pipeline: usize| {
                if let Some((index, inner)) = constant
                    && index == i && matches!(d.pipeline, 27 | 28)
                {
                    // Keep the original depth and painter position for all
                    // pieces. Only the certified interior loses its native mesh.
                    for scissor in outside_window(d.scissor, inner, eye.panel_rotation[2] != 0.) {
                        emit_part(&OpticalDraw { scissor, ..*d }, pipeline, z(i), false);
                    }
                    let written = emit_part(&OpticalDraw { scissor: inner, ..*d }, pipeline, z(i), true);
                    stats.constant_triangle_pixels += u64::from(inner.extent.width) * u64::from(inner.extent.height);
                    written
                } else {
                    emit_part(d, pipeline, z(i), false)
                }
            };
            if !sky_only && panel_ranges.is_none() && m < u16::MAX as usize {
                for (i, d) in draws.iter().enumerate().rev() {
                    if let Some((scissor, first, count)) = d.core {
                        let emitted = emit(
                            i, &OpticalDraw {
                                scissor,
                                first,
                                count,
                                ..*d
                            },
                            if d.pipeline == 22 { 37 } else { 16 },
                        );
                        stats.opaque_cores += usize::from(emitted);
                        stats.optical_draws += 1;
                    stats.split_draws += usize::from(rank >= 1 << 28);
                    stats.rank_draws += usize::from(matches!(pipeline, 5..=8 | 13 | 29 | 30));
                        stats.submitted_indices += u64::from(count);
                    }
                }
            }
            for (i, d) in draws.iter().enumerate() {
                if !sky_only || d.pipeline <= 2 { emit(i, d, d.pipeline); }
            }
        }
        stats.optical_draws = emitted_draws;
        stats.submitted_indices = emitted_indices;
        Ok(stats)
    }
}

// The two wide bands follow native rows. The remaining strips stop at the
// window's ends along that axis, keeping each submitted strip range short.
fn outside_window(
    eye: vk::Rect2D,
    window: vk::Rect2D,
    rows_along_x: bool,
) -> impl Iterator<Item = vk::Rect2D> {
    let x = eye.offset.x;
    let y = eye.offset.y;
    let right = x + eye.extent.width as i32;
    let bottom = y + eye.extent.height as i32;
    let l = window.offset.x;
    let t = window.offset.y;
    let r = l + window.extent.width as i32;
    let b = t + window.extent.height as i32;
    let rects = if rows_along_x {
        [
            [x, y, l, bottom],
            [r, y, right, bottom],
            [l, y, r, t],
            [l, b, r, bottom],
        ]
    } else {
        [
            [x, y, right, t],
            [x, b, right, bottom],
            [x, t, l, b],
            [r, t, right, b],
        ]
    };
    rects
        .into_iter()
        .filter(|[l, t, r, b]| l < r && t < b)
        .map(|[x, y, r, b]| vk::Rect2D {
            offset: vk::Offset2D { x, y },
            extent: vk::Extent2D {
                width: (r - x) as u32,
                height: (b - y) as u32,
            },
        })
}

fn panel_viewports(eyes: [vk::Rect2D; 2], extent: vk::Extent2D) -> bool {
    let pixels = |e: vk::Extent2D| u64::from(e.width) * u64::from(e.height);
    eyes.iter().all(|r| {
        r.offset.x >= 0
            && r.offset.y >= 0
            && i64::from(r.offset.x) + i64::from(r.extent.width) <= i64::from(extent.width)
            && i64::from(r.offset.y) + i64::from(r.extent.height) <= i64::from(extent.height)
    }) && intersect_scissor(eyes[0], eyes[1]).is_none()
        && pixels(eyes[0].extent) + pixels(eyes[1].extent) == pixels(extent)
}

fn intersect_scissor(a: vk::Rect2D, b: vk::Rect2D) -> Option<vk::Rect2D> {
    let x = a.offset.x.max(b.offset.x);
    let y = a.offset.y.max(b.offset.y);
    let right = (a.offset.x + a.extent.width as i32).min(b.offset.x + b.extent.width as i32);
    let bottom = (a.offset.y + a.extent.height as i32).min(b.offset.y + b.extent.height as i32);
    (x < right && y < bottom).then(|| vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D {
            width: (right - x) as u32,
            height: (bottom - y) as u32,
        },
    })
}

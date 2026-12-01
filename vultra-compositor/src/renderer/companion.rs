// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Context, Result};
use ash::vk;
use openxr as xr;
use std::{io::Cursor, ops::Range, rc::Rc};
use vultra_gpu::{Buffer, Gpu};
use xr_agent_avatar::{Model, Presentation, mesh};

const CONSTANT_BYTES: u32 = 96;

pub(super) struct CompanionDraw {
    gpu: Rc<Gpu>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    vertices: Buffer,
    models: [(Model, Range<u32>); 6],
}

impl CompanionDraw {
    pub(super) fn new(gpu: Rc<Gpu>, pass: vk::RenderPass) -> Result<Self> {
        let mut vertex_bytes = Vec::new();
        let mut end = 0;
        let models = Model::ALL.map(|model| {
            let mesh = mesh::vertices(model);
            let start = end;
            end += mesh.len() as u32;
            for vertex in mesh {
                vertex_bytes.extend(vertex.into_iter().flat_map(f32::to_ne_bytes));
            }
            (model, start..end)
        });
        let vertices = Buffer::host(
            Rc::clone(&gpu),
            vertex_bytes.len() as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )
        .context("allocate companion mesh buffer")?;
        vertices
            .write(&vertex_bytes)
            .context("initialize companion meshes")?;
        let mut render = Self {
            gpu,
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            vertices,
            models,
        };
        render.build_pipeline(pass)?;
        Ok(render)
    }

    fn build_pipeline(&mut self, pass: vk::RenderPass) -> Result<()> {
        let d = &self.gpu.device;
        let shader = |shader: &[u8]| {
            let code = ash::util::read_spv(&mut Cursor::new(shader))?;
            Ok::<_, anyhow::Error>(unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?
            })
        };
        let constants = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .size(CONSTANT_BYTES)];
        self.layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&constants),
                None,
            )
        }
        .context("create companion pipeline layout")?;
        let vertex = shader(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/companion.vert.spv"
        )))?;
        let result = shader(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/companion.frag.spv"
        )))
        .and_then(|fragment| {
            let result = unsafe { self.create_pipeline(pass, vertex, fragment) };
            unsafe { d.destroy_shader_module(fragment, None) };
            result
        });
        unsafe { d.destroy_shader_module(vertex, None) };
        self.pipeline = result.context("create companion graphics pipeline")?;
        Ok(())
    }

    unsafe fn create_pipeline(
        &self,
        pass: vk::RenderPass,
        vertex: vk::ShaderModule,
        fragment: vk::ShaderModule,
    ) -> Result<vk::Pipeline> {
        let d = &self.gpu.device;
        let vertex_bindings = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: 28,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let vertex_attributes = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32_SFLOAT,
                offset: 24,
            },
        ];
        let input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_bindings)
            .vertex_attribute_descriptions(&vertex_attributes);
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fragment)
                .name(c"main"),
        ];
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
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let attachment = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachment);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default()
            .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
        let create = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blend)
            .depth_stencil_state(&depth)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .render_pass(pass)];
        match unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &create, None) } {
            Ok(pipelines) => Ok(pipelines[0]),
            Err((partial, error)) => {
                for pipeline in partial {
                    unsafe { d.destroy_pipeline(pipeline, None) };
                }
                Err(error.into())
            }
        }
    }

    pub(super) fn record(
        &self,
        cmd: vk::CommandBuffer,
        eye: &xr::View,
        presence: Presentation,
        tint: [f32; 3],
    ) {
        let d = &self.gpu.device;
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_bind_vertex_buffers(cmd, 0, &[self.vertices.handle], &[0]);
        }
        let alpha = match presence.model {
            Model::Crystal => 0.86,
            Model::Dot => 0.62,
            Model::Capsule => 0.72,
            _ => 1.0,
        };
        self.record_mesh(
            cmd,
            eye,
            presence,
            tint,
            presence.model,
            presence.radius_m,
            -1.0,
            alpha,
        );
        if let Some(progress) = presence.halo_progress {
            self.record_mesh(
                cmd,
                eye,
                presence,
                tint,
                Model::Halo,
                presence.radius_m * 1.28,
                progress,
                1.0,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_mesh(
        &self,
        cmd: vk::CommandBuffer,
        eye: &xr::View,
        presence: Presentation,
        tint: [f32; 3],
        model: Model,
        radius: f32,
        progress: f32,
        alpha: f32,
    ) {
        let (view, fov) = (eye.pose, eye.fov);
        let q = view.orientation;
        let t = view.position;
        let [x, y, z] = presence.position;
        let yaw = presence.yaw_rad
            + if presence.deictic && model == Model::Bird {
                -0.33
            } else {
                0.12
            };
        let constants = [
            fov.angle_left.tan(),
            fov.angle_right.tan(),
            fov.angle_up.tan(),
            fov.angle_down.tan(),
            q.x,
            q.y,
            q.z,
            q.w,
            t.x,
            t.y,
            t.z,
            0.0,
            x,
            y,
            z,
            radius,
            tint[0],
            tint[1],
            tint[2],
            yaw,
            progress,
            alpha,
            0.0,
            0.0,
        ];
        let bytes = unsafe {
            std::slice::from_raw_parts(constants.as_ptr().cast::<u8>(), CONSTANT_BYTES as usize)
        };
        let (_, span) = self
            .models
            .iter()
            .find(|(kind, _)| *kind == model)
            .expect("built-in companion mesh");
        unsafe {
            self.gpu.device.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytes,
            );
            self.gpu
                .device
                .cmd_draw(cmd, span.end - span.start, 1, span.start, 0);
        }
    }
}

impl Drop for CompanionDraw {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_pipeline(self.pipeline, None);
            self.gpu.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

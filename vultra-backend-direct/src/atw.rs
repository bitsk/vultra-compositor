// SPDX-License-Identifier: GPL-3.0-or-later
//! Full-resolution, already lens-corrected history. Only ordinary scene renders
//! populate this ring. A reprojected frame is never used as its own source.
use crate::atw_optics::{DIM, inverse};
use crate::{
    DirectRenderer, Eye, Surface, Texture, bytes,
    native::{Display, Pose, Scanout},
};
use anyhow::{Result, ensure};
use ash::vk;
use hyperspace_scene::spatial::Frame;
use std::rc::Rc;
use vultra_gpu::{Buffer, Gpu};

const RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};
struct HistoryImage {
    gpu: Rc<Gpu>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    source: Option<Source>,
}
#[derive(Clone, Copy)]
pub(crate) struct Source {
    pub frame: i64,
    pub predicted: i64,
    pub read: i64,
    pub poses: [Pose; 2],
    pub focus: Option<Frame>,
    pub focus_key: u64,
}
impl HistoryImage {
    fn new(gpu: &Rc<Gpu>, extent: vk::Extent2D, format: vk::Format) -> Result<Self> {
        let mut h = Self {
            gpu: gpu.clone(),
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            source: None,
        };
        let d = &gpu.device;
        unsafe {
            h.image = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = d.get_image_memory_requirements(h.image);
            let ty =
                gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            h.memory = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )?;
            d.bind_image_memory(h.image, h.memory, 0)?;
            h.view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(h.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(RANGE),
                None,
            )?;
        }
        Ok(h)
    }
}
impl Drop for HistoryImage {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_image_view(self.view, None);
            self.gpu.device.destroy_image(self.image, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}
pub(crate) struct Atw {
    images: Vec<HistoryImage>,
    next: usize,
    pub grid: [[i32; 3]; 2],
    lut: HistoryImage,
    staging: Buffer,
    uploaded: bool,
    sampler: vk::Sampler,
    extent: vk::Extent2D,
    pub last_scene_gpu_ns: u64,
}
impl Atw {
    pub fn new(gpu: &Rc<Gpu>, display: &Display) -> Result<Self> {
        let (vertices, indices) = display.mesh();
        let mut grid = [[0; 3]; 2];
        for (i, o) in display.info.eyes.iter().enumerate() {
            let strip = &indices[o.first_index as usize..(o.first_index + o.index_count) as usize];
            ensure!(
                crate::optical_indices::covers_viewport(vertices, strip, o.rotation),
                "ATW requires the calibrated rectangular native RGB mesh"
            );
            let cols = strip[2] - strip[0];
            grid[i] = [
                strip[0] as i32,
                cols as i32,
                1 + (strip.len() as i32 / (2 * cols as i32 + 2)),
            ];
        }
        let extent = display.info.extent;
        let images = (0..3)
            .map(|_| HistoryImage::new(gpu, extent, display.info.format))
            .collect::<Result<_>>()?;
        let lut_extent = vk::Extent2D {
            width: DIM as u32,
            height: DIM as u32 * 6,
        };
        let lut = HistoryImage::new(gpu, lut_extent, vk::Format::R16G16_UNORM)?;
        let table = inverse(vertices, indices, &display.info.eyes)?;
        let packed = unsafe { bytes(&table) };
        let staging = Buffer::host(
            gpu.clone(),
            packed.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        staging.write(packed)?;
        let sampler = unsafe {
            gpu.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .min_filter(vk::Filter::LINEAR)
                    .mag_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        Ok(Self {
            lut,
            staging,
            sampler,
            uploaded: false,
            images,
            next: 0,
            grid,
            extent,
            last_scene_gpu_ns: 0,
        })
    }
    pub fn texture(&self, view: vk::ImageView) -> Texture {
        Texture {
            view,
            sampler: self.sampler,
        }
    }
    pub fn optics(&self) -> Texture {
        self.texture(self.lut.view)
    }
    pub fn upload_optics(&mut self, cmd: vk::CommandBuffer) {
        if self.uploaded {
            return;
        }
        let d = &self.lut.gpu.device;
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
        let barrier = |old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .image(self.lut.image)
                .subresource_range(RANGE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
        };
        unsafe {
            d.cmd_pipeline_barrier(
                cmd,
                S::TOP_OF_PIPE,
                S::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    L::UNDEFINED,
                    L::TRANSFER_DST_OPTIMAL,
                    A::empty(),
                    A::TRANSFER_WRITE,
                )],
            );
            let regions = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: DIM as u32,
                    height: DIM as u32 * 6,
                    depth: 1,
                })];
            d.cmd_copy_buffer_to_image(
                cmd,
                self.staging.handle,
                self.lut.image,
                L::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            d.cmd_pipeline_barrier(
                cmd,
                S::TRANSFER,
                S::VERTEX_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    L::TRANSFER_DST_OPTIMAL,
                    L::SHADER_READ_ONLY_OPTIMAL,
                    A::TRANSFER_WRITE,
                    A::SHADER_READ,
                )],
            );
        }
        self.uploaded = true;
    }
    pub fn mature(&mut self, status: &Scanout) -> Option<(Source, vk::ImageView)> {
        if status.gpu_valid != 0
            && self
                .images
                .iter()
                .any(|i| i.source.is_some_and(|s| s.frame == status.completed_frame))
        {
            self.last_scene_gpu_ns = status.completed_gpu_ns;
        }
        self.images
            .iter()
            .filter_map(|i| Some((i.source?, i.view)))
            .filter(|(s, _)| s.frame <= status.completed_frame)
            .max_by_key(|(s, _)| s.frame)
    }
    pub fn copy(&mut self, cmd: vk::CommandBuffer, panel: vk::Image, source: Source) {
        let h = &mut self.images[self.next];
        let d = &h.gpu.device;
        let barrier = |image, old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(RANGE)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_access_mask(src)
                .dst_access_mask(dst)
        };
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
        unsafe {
            let old = if h.source.is_some() {
                L::SHADER_READ_ONLY_OPTIMAL
            } else {
                L::UNDEFINED
            };
            d.cmd_pipeline_barrier(
                cmd,
                S::COLOR_ATTACHMENT_OUTPUT | S::FRAGMENT_SHADER,
                S::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        panel,
                        L::PRESENT_SRC_KHR,
                        L::TRANSFER_SRC_OPTIMAL,
                        A::COLOR_ATTACHMENT_WRITE,
                        A::TRANSFER_READ,
                    ),
                    barrier(
                        h.image,
                        old,
                        L::TRANSFER_DST_OPTIMAL,
                        if h.source.is_some() {
                            A::SHADER_READ
                        } else {
                            A::empty()
                        },
                        A::TRANSFER_WRITE,
                    ),
                ],
            );
            let layer = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1);
            let region = vk::ImageCopy::default()
                .src_subresource(layer)
                .dst_subresource(layer)
                .extent(vk::Extent3D {
                    width: self.extent.width,
                    height: self.extent.height,
                    depth: 1,
                });
            d.cmd_copy_image(
                cmd,
                panel,
                L::TRANSFER_SRC_OPTIMAL,
                h.image,
                L::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            d.cmd_pipeline_barrier(
                cmd,
                S::TRANSFER,
                S::FRAGMENT_SHADER | S::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        panel,
                        L::TRANSFER_SRC_OPTIMAL,
                        L::PRESENT_SRC_KHR,
                        A::TRANSFER_READ,
                        A::empty(),
                    ),
                    barrier(
                        h.image,
                        L::TRANSFER_DST_OPTIMAL,
                        L::SHADER_READ_ONLY_OPTIMAL,
                        A::TRANSFER_WRITE,
                        A::SHADER_READ,
                    ),
                ],
            );
        }
        h.source = Some(source);
        self.next = (self.next + 1) % self.images.len();
    }
}
impl Drop for Atw {
    fn drop(&mut self) {
        unsafe { self.lut.gpu.device.destroy_sampler(self.sampler, None) }
    }
}
fn relative(reference: [f32; 4], current: [f32; 4]) -> [f32; 4] {
    let [x, y, z, w] = reference;
    let [a, b, c, d] = current;
    [
        w * a - x * d - y * c + z * b,
        w * b + x * c - y * d - z * a,
        w * c - x * b + y * a - z * d,
        w * d + x * a + y * b + z * c,
    ]
}
#[repr(C, align(16))]
struct WarpUniform {
    delta: [f32; 4],
    rotation: [f32; 4],
    fov: [f32; 4],
    panel: [f32; 4],
    rect: [f32; 4],
    right: [f32; 4],
    down: [f32; 4],
    offset: [f32; 4],
    origin: [f32; 4],
    grid: [i32; 4],
}
impl DirectRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn warp(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        eyes: &[Eye; 2],
        source: Source,
        history: Texture,
        optics: Texture,
        focus: Option<&Surface>,
        grid: [[i32; 3]; 2],
        extent: vk::Extent2D,
    ) -> Result<()> {
        let slot = &self.slots[slot];
        let d = &self.graphics.gpu.device;
        let layouts = [self.graphics.descriptors; 2];
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(slot.pool)
                    .set_layouts(&layouts),
            )?
        };
        unsafe {
            d.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.graphics.pipelines[1][21],
            );
            d.cmd_bind_vertex_buffers(cmd, 0, &[self.vertices.handle], &[0]);
            d.cmd_bind_index_buffer(cmd, self.indices.handle, 0, vk::IndexType::UINT32);
        }
        for (i, eye) in eyes.iter().enumerate() {
            let rect = eye.viewport;
            let x = rect.offset.x as f32;
            let y = rect.offset.y as f32;
            let width = rect.extent.width as f32;
            let height = rect.extent.height as f32;
            let focus = focus.filter(|f| f.texture.is_some() && Some(f.frame) == source.focus);
            let mut u = WarpUniform {
                delta: relative(source.poses[i].rotation, eye.rotation),
                rotation: eye.rotation,
                fov: eye.fov,
                panel: eye.panel_rotation,
                rect: [
                    x / extent.width as f32,
                    y / extent.height as f32,
                    width / extent.width as f32,
                    height / extent.height as f32,
                ],
                right: [0.; 4],
                down: [0.; 4],
                offset: [0.; 4],
                origin: [0.; 4],
                grid: [i as i32, grid[i][1], grid[i][2], i32::from(focus.is_some())],
            };
            if let Some(s) = focus {
                if s.coverage.encoding
                    == hyperspace_scene::coverage::SampleEncoding::SrgbPremultiplied
                {
                    u.grid[3] |= 4;
                }
                for k in 0..3 {
                    u.right[k] = s.frame.right[k] / s.frame.size[0];
                    u.down[k] = s.frame.down[k] / s.frame.size[1];
                    u.offset[k] = eye.origin[k] - s.frame.position[k];
                }
            }
            let offset = slot.stride * i as u64;
            slot.uniform
                .write_at(offset as usize, unsafe { bytes(std::slice::from_ref(&u)) })?;
            let ub = [vk::DescriptorBufferInfo::default()
                .buffer(slot.uniform.handle)
                .range(size_of::<WarpUniform>() as u64)];
            let vb = [vk::DescriptorBufferInfo::default()
                .buffer(self.vertices.handle)
                .range(vk::WHOLE_SIZE)];
            let info = |t: Texture| {
                vk::DescriptorImageInfo::default()
                    .sampler(t.sampler)
                    .image_view(t.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            };
            let cache = [info(history)];
            let lut = [info(optics)];
            let original = [info(focus.and_then(|s| s.texture).unwrap_or(history))];
            let write = |binding, ty| {
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(binding)
                    .descriptor_type(ty)
            };
            let writes = [
                write(0, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC).buffer_info(&ub),
                write(9, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&vb),
                write(10, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&lut),
                write(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&cache),
                write(3, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&original),
            ];
            let (first, count) =
                self.panel_ranges.as_ref().expect("validated regular mesh")[i].full();
            unsafe {
                d.update_descriptor_sets(&writes, &[]);
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.graphics.layout,
                    0,
                    &[sets[i]],
                    &[u32::try_from(offset)?],
                );
                d.cmd_set_viewport(
                    cmd,
                    0,
                    &[vk::Viewport {
                        x,
                        y,
                        width,
                        height,
                        min_depth: 0.,
                        max_depth: 1.,
                    }],
                );
                d.cmd_set_scissor(cmd, 0, &[rect]);
                d.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
            }
        }
        Ok(())
    }
}

// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Result, ensure};
use ash::vk;
use std::{
    os::fd::{FromRawFd, OwnedFd},
    rc::Rc,
};
use vultra_gpu::Gpu;
use xr_component_ipc::{DmabufFormat, DmabufImage, DmabufPlane};

const FORMAT: vk::Format = vk::Format::B8G8R8A8_SRGB;
const FOURCC: u32 = u32::from_le_bytes(*b"AR24");
const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::COLOR_ATTACHMENT;
const HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;

pub(crate) struct Output {
    pub gpu: Rc<Gpu>,
    pub extent: vk::Extent2D,
    pub image: vk::Image,
    pub pass: vk::RenderPass,
    pub framebuffer: vk::Framebuffer,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    external: ash::khr::external_memory_fd::Device,
    format: DmabufFormat,
    planes: Vec<(u32, u32)>,
}

impl Output {
    pub fn new(gpu: Rc<Gpu>, extent: vk::Extent2D, format: DmabufFormat) -> Result<Self> {
        ensure!(
            format.fourcc == FOURCC && (1..=4).contains(&format.memory_planes),
            "encoder must negotiate AR24 with one to four memory planes"
        );
        let d = &gpu.device;
        let mut modifier = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(format.modifier);
        let mut external_format =
            vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(HANDLE);
        let query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(FORMAT)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(USAGE)
            .push_next(&mut modifier)
            .push_next(&mut external_format);
        let mut external_properties = vk::ExternalImageFormatProperties::default();
        let mut properties =
            vk::ImageFormatProperties2::default().push_next(&mut external_properties);
        unsafe {
            gpu.instance.get_physical_device_image_format_properties2(
                gpu.physical,
                &query,
                &mut properties,
            )?;
        }
        let max = properties.image_format_properties.max_extent;
        ensure!(
            extent.width <= max.width && extent.height <= max.height,
            "encoder image exceeds Vulkan limits"
        );
        ensure!(
            external_properties
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE),
            "negotiated encoder modifier is not exportable"
        );

        let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
        let mut props = vk::FormatProperties2::default().push_next(&mut list);
        unsafe {
            gpu.instance
                .get_physical_device_format_properties2(gpu.physical, FORMAT, &mut props)
        };
        let mut modifiers = vec![
            vk::DrmFormatModifierPropertiesEXT::default();
            list.drm_format_modifier_count as usize
        ];
        let mut list = list.drm_format_modifier_properties(&mut modifiers);
        let mut props = vk::FormatProperties2::default().push_next(&mut list);
        unsafe {
            gpu.instance
                .get_physical_device_format_properties2(gpu.physical, FORMAT, &mut props)
        };
        ensure!(
            modifiers
                .iter()
                .any(|m| m.drm_format_modifier == format.modifier
                    && m.drm_format_modifier_plane_count == format.memory_planes),
            "encoder modifier memory-plane count disagrees with Vulkan"
        );

        let mut out = Self {
            gpu: Rc::clone(&gpu),
            extent,
            format,
            external: ash::khr::external_memory_fd::Device::new(&gpu.instance, d),
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            pass: vk::RenderPass::null(),
            framebuffer: vk::Framebuffer::null(),
            planes: Vec::new(),
        };
        let modifiers = [format.modifier];
        let mut modifier_list =
            vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&modifiers);
        let mut external_memory = vk::ExternalMemoryImageCreateInfo::default().handle_types(HANDLE);
        out.image = unsafe {
            d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(FORMAT)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                    .usage(USAGE)
                    .push_next(&mut modifier_list)
                    .push_next(&mut external_memory),
                None,
            )?
        };
        let req = unsafe { d.get_image_memory_requirements(out.image) };
        let memory_type =
            gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(out.image);
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(HANDLE);
        out.memory = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(memory_type)
                    .push_next(&mut dedicated)
                    .push_next(&mut export),
                None,
            )?
        };
        unsafe { d.bind_image_memory(out.image, out.memory, 0)? };
        for index in 0..format.memory_planes {
            let aspect = vk::ImageAspectFlags::from_raw(
                vk::ImageAspectFlags::MEMORY_PLANE_0_EXT.as_raw() << index,
            );
            let plane = unsafe {
                d.get_image_subresource_layout(
                    out.image,
                    vk::ImageSubresource::default().aspect_mask(aspect),
                )
            };
            out.planes
                .push((plane.row_pitch.try_into()?, plane.offset.try_into()?));
        }

        out.view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(out.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(FORMAT)
                    .subresource_range(color()),
                None,
            )?
        };
        let attachments = [vk::AttachmentDescription::default()
            .format(FORMAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&refs)];
        out.pass = unsafe {
            d.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpass),
                None,
            )?
        };
        out.framebuffer = unsafe {
            d.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(out.pass)
                    .attachments(&[out.view])
                    .width(extent.width)
                    .height(extent.height)
                    .layers(1),
                None,
            )?
        };
        Ok(out)
    }

    pub fn dmabuf(&self) -> Result<DmabufImage> {
        let fd = unsafe {
            self.external.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(self.memory)
                    .handle_type(HANDLE),
            )?
        };
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        Ok(DmabufImage {
            width: self.extent.width,
            height: self.extent.height,
            fourcc: self.format.fourcc,
            modifier: self.format.modifier,
            planes: self
                .planes
                .iter()
                .enumerate()
                .map(|(index, &(stride, offset))| DmabufPlane {
                    index: index as u32,
                    fd_index: 0,
                    stride,
                    offset,
                })
                .collect(),
            fds: vec![fd],
        })
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        unsafe {
            let d = &self.gpu.device;
            d.destroy_framebuffer(self.framebuffer, None);
            d.destroy_render_pass(self.pass, None);
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
        }
    }
}

pub(crate) fn color() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

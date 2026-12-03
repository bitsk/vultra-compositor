// SPDX-License-Identifier: GPL-3.0-or-later
use super::drm;
use super::*;
use std::{
    fs::{File, OpenOptions},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::fs::MetadataExt,
    },
};
use xr_component_ipc::{DmabufFeedback, DmabufFormat, DmabufFrame, DmabufImage, DmabufPlane};

const ARGB: u32 = u32::from_le_bytes(*b"AR24");
const ABGR: u32 = u32::from_le_bytes(*b"AB24");
const XRGB: u32 = u32::from_le_bytes(*b"XR24");
const XBGR: u32 = u32::from_le_bytes(*b"XB24");
const NV12: u32 = u32::from_le_bytes(*b"NV12");
const PLANE_FORMATS: [vk::Format; 2] = [vk::Format::R8_UNORM, vk::Format::R8G8_UNORM];
const QCOM_COMPRESSED: u64 = (5u64 << 56) | 1;
const DMA: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
/// Select the transparent image view consumed by the graphics pipeline.
/// An sRGB sampler decodes before filtering; UNORM preserves Wayland's
/// encoded, premultiplied channels through that filter.
#[derive(Clone, Copy)]
pub enum AlphaView {
    Srgb,
    Unorm,
}
impl AlphaView {
    fn format(self, fourcc: u32) -> vk::Format {
        match (fourcc, self) {
            (NV12, _) => vk::Format::G8_B8R8_2PLANE_420_UNORM,
            (ARGB, Self::Unorm) => vk::Format::B8G8R8A8_UNORM,
            (ABGR, Self::Unorm) => vk::Format::R8G8B8A8_UNORM,
            (ARGB | XRGB, _) => vk::Format::B8G8R8A8_SRGB,
            (ABGR | XBGR, _) => vk::Format::R8G8B8A8_SRGB,
            _ => unreachable!("format negotiated against renderer feedback"),
        }
    }
}
fn info(width: u32, height: u32, format: vk::Format) -> vk::ImageCreateInfo<'static> {
    vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
}
fn aspect(i: usize) -> vk::ImageAspectFlags {
    [
        vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
        vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
        vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
        vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
    ][i]
}
pub(super) struct Image {
    gpu: Rc<Gpu>,
    pub(super) handle: vk::Image,
    memories: Vec<vk::DeviceMemory>,
    pub(super) view: vk::ImageView,
    chroma: vk::ImageView,
    opaque: bool,
    pub(super) size: vk::Extent2D,
    descriptor_pool: vk::DescriptorPool,
    pub(super) descriptor: vk::DescriptorSet,
}
impl Drop for Image {
    fn drop(&mut self) {
        unsafe {
            let d = &self.gpu.device;
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            d.destroy_image_view(self.chroma, None);
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.handle, None);
            for memory in self.memories.drain(..) {
                d.free_memory(memory, None);
            }
        }
    }
}
impl Image {
    pub(super) fn is_nv12(&self) -> bool {
        self.chroma != vk::ImageView::null()
    }

    fn new(gpu: &Rc<Gpu>, info: &vk::ImageCreateInfo, fourcc: u32) -> Result<Self> {
        Ok(Self {
            handle: unsafe { gpu.device.create_image(info, None) }
                .context("create external DRM modifier image")?,
            gpu: Rc::clone(gpu),
            memories: Vec::new(),
            view: vk::ImageView::null(),
            chroma: vk::ImageView::null(),
            opaque: matches!(fourcc, NV12 | XRGB | XBGR),
            size: vk::Extent2D {
                width: info.extent.width,
                height: info.extent.height,
            },
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor: vk::DescriptorSet::null(),
        })
    }
    pub(super) fn import(
        gpu: &Rc<Gpu>,
        image: &DmabufImage,
        alpha_view: AlphaView,
    ) -> Result<Self> {
        unsafe {
            let format = alpha_view.format(image.fourcc);
            let layouts: Vec<_> = image
                .planes
                .iter()
                .map(|p| {
                    vk::SubresourceLayout::default()
                        .offset(p.offset.into())
                        .row_pitch(p.stride.into())
                })
                .collect();
            let disjoint = image
                .planes
                .iter()
                .any(|p| p.fd_index != image.planes[0].fd_index);
            let nv12 = image.fourcc == NV12;
            if nv12 {
                ensure!(!disjoint && image.modifier == 0 && image.planes.len() == 2
                    && image.width % 2 == 0 && image.height % 2 == 0,
                    "NV12 requires even dimensions and one linear two-plane allocation");
            }
            let mut modifier = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
                .drm_format_modifier(image.modifier)
                .plane_layouts(&layouts);
            let mut ext = vk::ExternalMemoryImageCreateInfo::default().handle_types(DMA);
            let flags = if disjoint {
                vk::ImageCreateFlags::DISJOINT
            } else {
                vk::ImageCreateFlags::empty()
            };
            if disjoint && !supports(&gpu, format, image.modifier, flags)? {
                anyhow::bail!("Vulkan cannot bind this DRM modifier to separate plane allocations");
            }
            let mut views = vk::ImageFormatListCreateInfo::default().view_formats(&PLANE_FORMATS);
            let mut create = info(image.width, image.height, format).flags(flags)
                .push_next(&mut modifier).push_next(&mut ext);
            if nv12 {
                create = create.flags(vk::ImageCreateFlags::MUTABLE_FORMAT).push_next(&mut views);
            }
            let mut imported = Self::new(gpu, &create, image.fourcc)?;
            let loader = ash::khr::external_memory_fd::Device::new(&gpu.instance, &gpu.device);
            let count = if disjoint { image.planes.len() } else { 1 };
            let mut bind_planes: Vec<_> = (0..count)
                .map(|i| vk::BindImagePlaneMemoryInfo::default().plane_aspect(aspect(i)))
                .collect();
            for (i, p) in image.planes[..count].iter().enumerate() {
                let mut plane_req =
                    vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect(aspect(i));
                let mut query = vk::ImageMemoryRequirementsInfo2::default().image(imported.handle);
                if disjoint {
                    query = query.push_next(&mut plane_req);
                }
                let mut memory_req = vk::MemoryRequirements2::default();
                gpu.device
                    .get_image_memory_requirements2(&query, &mut memory_req);
                let req = memory_req.memory_requirements;
                let fd = image.fds[p.fd_index]
                    .try_clone()
                    .context("duplicate DMA-BUF for Vulkan ownership")?;
                let mut props = vk::MemoryFdPropertiesKHR::default();
                loader
                    .get_memory_fd_properties(DMA, fd.as_raw_fd(), &mut props)
                    .with_context(|| format!("query imported DMA-BUF plane {i} memory types"))?;
                let mut external = vk::ImportMemoryFdInfoKHR::default()
                    .handle_type(DMA)
                    .fd(fd.as_raw_fd());
                let mut dedicated =
                    vk::MemoryDedicatedAllocateInfo::default().image(imported.handle);
                let mut alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(gpu.memory_type(
                        req.memory_type_bits & props.memory_type_bits,
                        vk::MemoryPropertyFlags::empty(),
                    )?)
                    .push_next(&mut external);
                if !disjoint {
                    alloc = alloc.push_next(&mut dedicated);
                }
                imported.memories.push(
                    gpu.device
                        .allocate_memory(&alloc, None)
                        .context("import DMA-BUF allocation")?,
                );
                std::mem::forget(fd);
            }
            let binds: Vec<_> = imported
                .memories
                .iter()
                .zip(&mut bind_planes)
                .map(|(&m, p)| {
                    let b = vk::BindImageMemoryInfo::default()
                        .image(imported.handle)
                        .memory(m);
                    if disjoint { b.push_next(p) } else { b }
                })
                .collect();
            gpu.device
                .bind_image_memory2(&binds)
                .context("bind imported DMA-BUF planes")?;
            if nv12 {
                let plane_view = |aspect, format| gpu.device.create_image_view(
                    &vk::ImageViewCreateInfo::default().image(imported.handle)
                        .view_type(vk::ImageViewType::TYPE_2D).format(format)
                        .subresource_range(colour_range().aspect_mask(aspect)), None);
                imported.view = plane_view(vk::ImageAspectFlags::PLANE_0, PLANE_FORMATS[0])
                    .context("create NV12 luma view")?;
                imported.chroma = plane_view(vk::ImageAspectFlags::PLANE_1, PLANE_FORMATS[1])
                    .context("create NV12 chroma view")?;
                return Ok(imported);
            }
            imported.view = gpu
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(imported.handle)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .components(vk::ComponentMapping::default().a(if imported.opaque {
                            vk::ComponentSwizzle::ONE
                        } else {
                            vk::ComponentSwizzle::IDENTITY
                        }))
                        .subresource_range(colour_range()),
                    None,
                )
                .context("create sampled view of imported DMA-BUF")?;
            Ok(imported)
        }
    }
    pub(super) fn bind(&mut self, r: &Renderer) -> Result<()> {
        unsafe {
            let d = &self.gpu.device;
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
                    .set_layouts(&[r.descriptor_layout]),
            )?[0];
            r.bind_panel_image(self.descriptor, self.view);
            let chroma = [vk::DescriptorImageInfo::default()
                .sampler(r.atlas_sampler)
                .image_view(if self.is_nv12() {
                    self.chroma
                } else {
                    self.view
                })
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.descriptor)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&chroma)],
                &[],
            );
            Ok(())
        }
    }
}
fn supports(
    gpu: &Gpu,
    format: vk::Format,
    modifier: u64,
    flags: vk::ImageCreateFlags,
) -> Result<bool> {
    unsafe {
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(DMA);
        let mut tiling = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .flags(flags)
            .push_next(&mut tiling)
            .push_next(&mut external);
        let mut views = vk::ImageFormatListCreateInfo::default().view_formats(&PLANE_FORMATS);
        if flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT) {
            query = query.push_next(&mut views);
        }
        let mut props = vk::ExternalImageFormatProperties::default();
        let mut output = vk::ImageFormatProperties2::default().push_next(&mut props);
        match gpu.instance.get_physical_device_image_format_properties2(
            gpu.physical,
            &query,
            &mut output,
        ) {
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Ok(false),
            Err(e) => Err(e.into()),
            Ok(()) => {
                let mut need = vk::ExternalMemoryFeatureFlags::IMPORTABLE;
                if !flags.contains(vk::ImageCreateFlags::DISJOINT) {
                    need |= vk::ExternalMemoryFeatureFlags::EXPORTABLE;
                }
                Ok(props
                    .external_memory_properties
                    .external_memory_features
                    .contains(need))
            }
        }
    }
}
fn probe(gpu: &Rc<Gpu>, f: DmabufFormat, alpha_view: AlphaView) -> Result<()> {
    unsafe {
        let mods = [f.modifier];
        let mut modifier =
            vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&mods);
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(DMA);
        let mut views = vk::ImageFormatListCreateInfo::default().view_formats(&PLANE_FORMATS);
        let mut create = info(64, 64, alpha_view.format(f.fourcc))
            .push_next(&mut external).push_next(&mut modifier);
        if f.fourcc == NV12 {
            create = create.flags(vk::ImageCreateFlags::MUTABLE_FORMAT).push_next(&mut views);
        }
        let mut source = Image::new(gpu, &create, f.fourcc)?;
        let req = gpu.device.get_image_memory_requirements(source.handle);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(source.handle);
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(DMA);
        let memory = gpu.device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(
                    gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty())?,
                )
                .push_next(&mut dedicated)
                .push_next(&mut export),
            None,
        )?;
        source.memories.push(memory);
        gpu.device.bind_image_memory(source.handle, memory, 0)?;
        let loader = ash::khr::external_memory_fd::Device::new(&gpu.instance, &gpu.device);
        let fd = OwnedFd::from_raw_fd(
            loader.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .handle_type(DMA)
                    .memory(memory),
            )?,
        );
        let planes = (0..f.memory_planes)
            .map(|index| -> Result<_> {
                let layout = gpu.device.get_image_subresource_layout(
                    source.handle,
                    vk::ImageSubresource::default().aspect_mask(aspect(index as usize)),
                );
                Ok(DmabufPlane {
                    index,
                    fd_index: 0,
                    stride: layout.row_pitch.try_into()?,
                    offset: layout.offset.try_into()?,
                })
            })
            .collect::<Result<_>>()?;
        let sample = DmabufImage {
            width: 64,
            height: 64,
            fourcc: f.fourcc,
            modifier: f.modifier,
            planes,
            fds: vec![fd],
        };
        Image::import(gpu, &sample, alpha_view)?;
        Ok(())
    }
}
pub(super) fn discover(
    gpu: &Rc<Gpu>,
    alpha_view: AlphaView,
    nv12: bool,
) -> Result<Option<(DmabufFeedback, Rc<File>)>> {
    unsafe {
        if !gpu.external_images {
            return Ok(None);
        }
        let mut drm_props = vk::PhysicalDeviceDrmPropertiesEXT::default();
        gpu.instance.get_physical_device_properties2(
            gpu.physical,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drm_props),
        );
        if drm_props.has_render == 0 {
            return Ok(None);
        }
        let dev = libc::makedev(
            drm_props.render_major.try_into()?,
            drm_props.render_minor.try_into()?,
        );
        let node = OpenOptions::new()
            .read(true)
            .write(true)
            .open(format!("/dev/dri/renderD{}", drm_props.render_minor))
            .context("open Vulkan physical device DRM render node")?;
        ensure!(
            node.metadata()?.rdev() == dev,
            "opened render node differs from Vulkan physical device"
        );
        if !drm::timelines(&node)? {
            return Ok(None);
        }
        let mut sem = vk::ExternalSemaphoreProperties::default();
        gpu.instance
            .get_physical_device_external_semaphore_properties(
                gpu.physical,
                &vk::PhysicalDeviceExternalSemaphoreInfo::default()
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD),
                &mut sem,
            );
        if !sem.external_semaphore_features.contains(
            vk::ExternalSemaphoreFeatureFlags::IMPORTABLE
                | vk::ExternalSemaphoreFeatureFlags::EXPORTABLE,
        ) {
            return Ok(None);
        }
        let mut formats = Vec::new();
        for fourcc in [ARGB, ABGR, XRGB, XBGR].into_iter().chain(nv12.then_some(NV12)) {
            let format = alpha_view.format(fourcc);
            let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
            gpu.instance.get_physical_device_format_properties2(
                gpu.physical,
                format,
                &mut vk::FormatProperties2::default().push_next(&mut list),
            );
            let mut mods = vec![
                vk::DrmFormatModifierPropertiesEXT::default();
                list.drm_format_modifier_count as usize
            ];
            list.p_drm_format_modifier_properties = mods.as_mut_ptr();
            gpu.instance.get_physical_device_format_properties2(
                gpu.physical,
                format,
                &mut vk::FormatProperties2::default().push_next(&mut list),
            );
            for m in mods {
                let flags = if fourcc == NV12 {
                    if m.drm_format_modifier != 0 || m.drm_format_modifier_plane_count != 2 { continue; }
                    vk::ImageCreateFlags::MUTABLE_FORMAT
                } else {
                    vk::ImageCreateFlags::empty()
                };
                if ![0, QCOM_COMPRESSED].contains(&m.drm_format_modifier)
                    || !m.drm_format_modifier_tiling_features.contains(
                        vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
                            | vk::FormatFeatureFlags::SAMPLED_IMAGE,
                    )
                    || !supports(
                        gpu,
                        format,
                        m.drm_format_modifier,
                        flags,
                    )?
                {
                    continue;
                }
                let f = DmabufFormat {
                    fourcc,
                    modifier: m.drm_format_modifier,
                    memory_planes: m.drm_format_modifier_plane_count,
                };
                probe(gpu, f, alpha_view)
                    .with_context(|| format!("verify Vulkan DMA-BUF import for {f:?}"))?;
                formats.push(f);
            }
        }
        if formats.is_empty() {
            return Ok(None);
        }
        Ok(Some((
            DmabufFeedback {
                render_device: dev,
                formats,
            },
            Rc::new(node),
        )))
    }
}

pub(super) struct Surface {
    pub image: Rc<Image>,
    release: drm::Point,
    frame: DmabufFrame,
}
/// Buffer ownership while a foreground XR application owns the presentation session.
/// The old Vulkan device remains available for real wl_buffer import checks.
pub struct SuspendedBuffers {
    alpha_view: AlphaView,
    gpu: Rc<Gpu>,
    node: Rc<File>,
    frames: std::collections::BTreeMap<String, DmabufFrame>,
}
impl SuspendedBuffers {
    pub fn test_import(&self, image: &DmabufImage) -> Result<()> {
        Image::import(&self.gpu, image, self.alpha_view)?;
        Ok(())
    }
    fn return_unused(&self, frame: &DmabufFrame) -> Result<()> {
        let acquire = drm::Point::import(
            &self.node,
            &frame.image.fds[frame.acquire.fd_index],
            frame.acquire.point,
        )?;
        let release = drm::Point::import(
            &self.node,
            &frame.image.fds[frame.release.fd_index],
            frame.release.point,
        )?;
        release.publish(Some(acquire.sync_file()?))
    }
    pub fn update(&mut self, id: String, frame: Option<DmabufFrame>) -> Result<()> {
        if let Some(old) = self.frames.remove(&id) {
            self.return_unused(&old)?;
        }
        if let Some(frame) = frame {
            self.frames.insert(id, frame);
        }
        Ok(())
    }
    pub fn take_frames(&mut self) -> Vec<(String, DmabufFrame)> {
        std::mem::take(&mut self.frames).into_iter().collect()
    }
    pub fn finish(&mut self) -> Result<()> {
        while let Some((_, frame)) = self.frames.pop_first() {
            self.return_unused(&frame)?;
        }
        Ok(())
    }
}
impl Drop for SuspendedBuffers {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            eprintln!("error returning suspended DMA-BUFs: {e:#}");
        }
    }
}
pub(super) struct OwnershipBatch {
    gpu: Rc<Gpu>,
    pool: vk::CommandPool,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    // The command buffer references the image until the queue fence signals.
    _image: Rc<Image>,
}
impl Drop for OwnershipBatch {
    fn drop(&mut self) {
        unsafe {
            let d = &self.gpu.device;
            d.destroy_fence(self.fence, None);
            d.destroy_semaphore(self.semaphore, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}
/// A descriptor user retains this view until its submission fence has retired.
pub struct SampledDmabuf(Rc<Image>, [u32; 2], f32);
impl SampledDmabuf {
    pub fn opaque_cells(&self) -> [u32; 2] { self.1 }
    pub fn texel_uv(&self) -> f32 { self.2 }
    pub fn opaque(&self) -> bool {
        self.0.opaque
    }
    pub fn chroma(&self) -> Option<vk::ImageView> {
        (self.0.chroma != vk::ImageView::null()).then_some(self.0.chroma)
    }
    pub fn view(&self) -> vk::ImageView {
        self.0.view
    }
}

pub struct DmabufStream {
    nv12: bool,
    alpha_view: AlphaView,
    gpu: Rc<Gpu>,
    drm_node: Option<Rc<File>>,
    pub(super) external: std::collections::BTreeMap<String, Surface>,
    pub(super) ownership_batches: std::collections::VecDeque<OwnershipBatch>,
}

impl DmabufStream {
    pub fn new(gpu: Rc<Gpu>, alpha_view: AlphaView, nv12: bool) -> Self {
        Self {
            nv12,
            alpha_view,
            gpu,
            drm_node: None,
            external: Default::default(),
            ownership_batches: Default::default(),
        }
    }

    pub fn sample(&self, id: &str) -> Result<SampledDmabuf> {
        self.external
            .get(id)
            .map(|s| SampledDmabuf(Rc::clone(&s.image), s.frame.opaque_cells, 1. / s.frame.image.width.min(s.frame.image.height) as f32))
            .context("window has no acquired DMA-BUF")
    }

    pub fn discover_dmabuf(&mut self) -> Result<Option<DmabufFeedback>> {
        let Some((feedback, node)) = discover(&self.gpu, self.alpha_view, self.nv12)? else {
            return Ok(None);
        };
        self.drm_node = Some(node);
        Ok(Some(feedback))
    }
    pub fn test_dmabuf(&self, image: &DmabufImage) -> Result<()> {
        Image::import(&self.gpu, image, self.alpha_view)?;
        Ok(())
    }
    fn ownership(&mut self, image: Rc<Image>, acquire: Option<OwnedFd>) -> Result<Option<OwnedFd>> {
        unsafe {
            let entering = acquire.is_some();
            let gpu = &self.gpu;
            let d = &gpu.device;
            let mut batch = OwnershipBatch {
                gpu: Rc::clone(gpu),
                pool: vk::CommandPool::null(),
                semaphore: vk::Semaphore::null(),
                fence: vk::Fence::null(),
                _image: Rc::clone(&image),
            };
            batch.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                    .queue_family_index(gpu.family),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(batch.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let barrier = vk::ImageMemoryBarrier::default()
                .image(image.handle)
                .subresource_range(colour_range());
            let (src, dst, barrier) = if entering {
                (
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    barrier
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                        .dst_queue_family_index(gpu.family)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                )
            } else {
                (
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    barrier
                        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(gpu.family)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                        .src_access_mask(vk::AccessFlags::SHADER_READ),
                )
            };
            d.cmd_pipeline_barrier(
                cmd,
                src,
                dst,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            d.end_command_buffer(cmd)?;
            let sem_type = vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD;
            let loader = ash::khr::external_semaphore_fd::Device::new(&gpu.instance, d);
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(sem_type);
            let mut info = vk::SemaphoreCreateInfo::default();
            if !entering {
                info = info.push_next(&mut export);
            }
            batch.semaphore = d.create_semaphore(&info, None)?;
            if let Some(fd) = acquire {
                loader.import_semaphore_fd(
                    &vk::ImportSemaphoreFdInfoKHR::default()
                        .semaphore(batch.semaphore)
                        .flags(vk::SemaphoreImportFlags::TEMPORARY)
                        .handle_type(sem_type)
                        .fd(fd.as_raw_fd()),
                )?;
                std::mem::forget(fd);
            }
            let sems = [batch.semaphore];
            let cmds = [cmd];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let submit = if entering {
                submit.wait_semaphores(&sems).wait_dst_stage_mask(&stages)
            } else {
                submit.signal_semaphores(&sems)
            };
            batch.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.queue_submit(gpu.queue, &[submit], batch.fence)
                .context("submit DMA-BUF queue ownership transfer")?;
            self.ownership_batches.push_back(batch);
            if entering {
                return Ok(None);
            }
            let fd = loader.get_semaphore_fd(
                &vk::SemaphoreGetFdInfoKHR::default()
                    .semaphore(sems[0])
                    .handle_type(sem_type),
            )?;
            Ok((fd >= 0).then(|| OwnedFd::from_raw_fd(fd)))
        }
    }
    /// Wait only for submitted ownership transfers during shutdown.
    pub fn drain(&mut self) -> Result<()> {
        if let Some(last) = self.ownership_batches.back() {
            unsafe {
                self.gpu
                    .device
                    .wait_for_fences(&[last.fence], true, u64::MAX)?;
            }
        }
        self.ownership_batches.clear();
        Ok(())
    }
    pub fn poll_dmabuf(&mut self) -> Result<()> {
        while let Some(batch) = self.ownership_batches.front() {
            if !unsafe { self.gpu.device.get_fence_status(batch.fence) }? {
                break;
            }
            self.ownership_batches.pop_front();
        }
        Ok(())
    }
    pub fn update_dmabuf(&mut self, id: String, frame: Option<DmabufFrame>) -> Result<()> {
        let image = frame
            .map(|f| {
                Ok::<_, anyhow::Error>((Image::import(&self.gpu, &f.image, self.alpha_view)?, f))
            })
            .transpose()?;
        self.replace(id, image)
    }
    fn replace(&mut self, id: String, frame: Option<(Image, DmabufFrame)>) -> Result<()> {
        if let Some(old) = self.external.remove(&id) {
            let completion = self.ownership(old.image, None)?;
            old.release.publish(completion)?;
        }
        if let Some((image, frame)) = frame {
            let node = self
                .drm_node
                .as_ref()
                .context("DMA-BUF submitted without negotiated render device")?;
            let acquire = drm::Point::import(
                node,
                &frame.image.fds[frame.acquire.fd_index],
                frame.acquire.point,
            )?
            .sync_file()?;
            let release = drm::Point::import(
                node,
                &frame.image.fds[frame.release.fd_index],
                frame.release.point,
            )?;
            eprintln!(
                "XR_DMABUF_IMPORT panel={id} fd={} fourcc={:#x} modifier={:#x} planes={} acquire={} release={}",
                frame.image.fds[0].as_raw_fd(),
                frame.image.fourcc,
                frame.image.modifier,
                frame.image.planes.len(),
                frame.acquire.point,
                frame.release.point
            );
            let image = Rc::new(image);
            self.ownership(Rc::clone(&image), Some(acquire))?;
            self.external.insert(
                id,
                Surface {
                    image,
                    release,
                    frame,
                },
            );
        }
        Ok(())
    }
    pub fn suspend_dmabufs(&mut self) -> Result<Option<SuspendedBuffers>> {
        let Some(node) = self.drm_node.as_ref().map(Rc::clone) else {
            return Ok(None);
        };
        let mut suspended = SuspendedBuffers {
            alpha_view: self.alpha_view,
            gpu: Rc::clone(&self.gpu),
            node,
            frames: Default::default(),
        };
        for (id, s) in std::mem::take(&mut self.external) {
            // The session teardown waits for all these ownership transfers before
            // publishing the foreground handoff marker. The client cannot overwrite
            // retained content until its original release point is signalled.
            self.ownership(s.image, None)?;
            suspended.frames.insert(id, s.frame);
        }
        Ok(Some(suspended))
    }
    pub fn release_dmabufs(&mut self) -> Result<()> {
        for (_, s) in std::mem::take(&mut self.external) {
            let completion = self.ownership(s.image, None)?;
            s.release.publish(completion)?;
        }
        Ok(())
    }
}

impl Renderer {
    pub fn update_dmabuf(&mut self, id: String, frame: Option<DmabufFrame>) -> Result<()> {
        self.uniform_offset = None;
        let bound = frame
            .map(|frame| -> Result<_> {
                let mut image = Image::import(&self.gpu, &frame.image, self.dmabufs.alpha_view)?;
                image.bind(self)?;
                Ok((image, frame))
            })
            .transpose()?;
        self.dmabufs.replace(id, bound)
    }
}

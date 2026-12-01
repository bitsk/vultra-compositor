// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Context, Result, ensure};
use ash::{vk, vk::Handle};
use openxr as xr;
use std::{
    ffi::{CStr, c_void},
    ops::Deref,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Default)]
pub struct ValidationStats {
    pub errors: AtomicU64,
    pub warnings: AtomicU64,
}

pub unsafe extern "system" fn validation_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    unsafe {
        let stats = &*(user as *const ValidationStats);
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            stats.errors.fetch_add(1, Ordering::Relaxed);
        } else {
            stats.warnings.fetch_add(1, Ordering::Relaxed);
        }
        if !data.is_null() && !(*data).p_message.is_null() {
            eprintln!(
                "VULKAN_VALIDATION: {}",
                CStr::from_ptr((*data).p_message).to_string_lossy()
            );
        }
    }
    vk::FALSE
}

pub struct DeviceOwner(ash::Device, bool);
impl Deref for DeviceOwner {
    type Target = ash::Device;
    fn deref(&self) -> &ash::Device {
        &self.0
    }
}
impl Drop for DeviceOwner {
    fn drop(&mut self) {
        if !self.1 {
            return;
        }
        unsafe {
            let _ = self.0.device_wait_idle();
            self.0.destroy_device(None);
        }
    }
}
pub struct InstanceOwner {
    handle: ash::Instance,
    owned: bool,
    debug: Option<ash::ext::debug_utils::Instance>,
    messenger: vk::DebugUtilsMessengerEXT,
    pub validation: Arc<ValidationStats>,
}
impl Deref for InstanceOwner {
    type Target = ash::Instance;
    fn deref(&self) -> &ash::Instance {
        &self.handle
    }
}
impl Drop for InstanceOwner {
    fn drop(&mut self) {
        unsafe {
            if let Some(debug) = &self.debug {
                debug.destroy_debug_utils_messenger(self.messenger, None);
            }
            if self.owned {
                self.handle.destroy_instance(None);
            }
        }
    }
}

// Drop order is intentional: device before instance, loader last. Child GPU
// objects hold Rc<Gpu> so an early return cannot unload their Vulkan functions.
pub struct Gpu {
    pub device: DeviceOwner,
    pub instance: InstanceOwner,
    pub physical: vk::PhysicalDevice,
    pub family: u32,
    pub queue: vk::Queue,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    pub anisotropy: f32,
    pub external_images: bool,
    _loader: ash::Entry,
    _native: Option<Rc<dyn std::any::Any>>,
}

impl Gpu {
    pub fn instance_proc_addr(&self) -> vk::PFN_vkGetInstanceProcAddr {
        self._loader.static_fn().get_instance_proc_addr
    }

    pub fn new(xr: &xr::Instance, system: xr::SystemId, validation: bool) -> Result<Rc<Self>> {
        let requirements = xr.graphics_requirements::<xr::Vulkan>(system)?;
        ensure!(
            requirements.min_api_version_supported <= xr::Version::new(1, 1, 0)
                && requirements.max_api_version_supported.major() >= 1,
            "runtime does not accept Vulkan 1.1"
        );
        unsafe {
            let entry = ash::Entry::load()?;
            let mut layers = Vec::new();
            let mut extensions = Vec::new();
            if validation {
                ensure!(
                    entry
                        .enumerate_instance_layer_properties()?
                        .iter()
                        .any(|p| CStr::from_ptr(p.layer_name.as_ptr())
                            == c"VK_LAYER_KHRONOS_validation"),
                    "requested Khronos validation layer is unavailable"
                );
                layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
                extensions.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            let app = vk::ApplicationInfo::default()
                .application_name(c"UKUI XR Shell")
                .application_version(1)
                .engine_name(c"xr-shell")
                .api_version(vk::API_VERSION_1_1);
            let create = vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_layer_names(&layers)
                .enabled_extension_names(&extensions);
            let raw = xr
                .create_vulkan_instance(
                    system,
                    std::mem::transmute(entry.static_fn().get_instance_proc_addr),
                    &create as *const _ as *const _,
                )?
                .map_err(vk::Result::from_raw)?;
            let mut instance = InstanceOwner {
                owned: true,
                handle: ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(raw as _)),
                debug: None,
                messenger: vk::DebugUtilsMessengerEXT::null(),
                validation: Arc::new(ValidationStats::default()),
            };
            if validation {
                let debug = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(
                        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                    )
                    .message_type(
                        vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                            | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                            | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                    )
                    .pfn_user_callback(Some(validation_message))
                    .user_data(Arc::as_ptr(&instance.validation) as *mut c_void);
                instance.messenger = debug.create_debug_utils_messenger(&info, None)?;
                instance.debug = Some(debug);
                println!("XR_VALIDATION_LAYER=VK_LAYER_KHRONOS_validation");
            }
            let physical = vk::PhysicalDevice::from_raw(
                xr.vulkan_graphics_device(system, instance.handle().as_raw() as _)? as _,
            );
            let properties = instance.get_physical_device_properties(physical);
            ensure!(
                properties.api_version >= vk::API_VERSION_1_1,
                "Vulkan 1.1 required"
            );
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|p| p.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .context("no graphics queue")? as u32;
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let features = instance.get_physical_device_features(physical);
            let enabled = vk::PhysicalDeviceFeatures::default()
                .sampler_anisotropy(features.sampler_anisotropy != 0);
            let anisotropy = if features.sampler_anisotropy != 0 {
                properties.limits.max_sampler_anisotropy.min(2.)
            } else {
                1.
            };
            let dmabuf_extensions = [
                ash::khr::external_memory_fd::NAME,
                ash::ext::external_memory_dma_buf::NAME,
                ash::ext::image_drm_format_modifier::NAME,
                ash::ext::queue_family_foreign::NAME,
                ash::khr::external_semaphore_fd::NAME,
                ash::ext::physical_device_drm::NAME,
                ash::khr::image_format_list::NAME,
            ];
            let advertised = instance.enumerate_device_extension_properties(physical)?;
            let external_images = dmabuf_extensions.iter().all(|name| {
                advertised
                    .iter()
                    .any(|p| CStr::from_ptr(p.extension_name.as_ptr()) == *name)
            });
            let names: Vec<_> = dmabuf_extensions.iter().map(|name| name.as_ptr()).collect();
            let create = vk::DeviceCreateInfo::default()
                .enabled_extension_names(if external_images { &names } else { &[] })
                .queue_create_infos(&queues)
                .enabled_features(&enabled);
            let raw = xr
                .create_vulkan_device(
                    system,
                    std::mem::transmute(entry.static_fn().get_instance_proc_addr),
                    physical.as_raw() as _,
                    &create as *const _ as *const _,
                )?
                .map_err(vk::Result::from_raw)?;
            let device = DeviceOwner(
                ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(raw as _)),
                true,
            );
            let queue = device.get_device_queue(family, 0);
            let memory = instance.get_physical_device_memory_properties(physical);
            let name = CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            println!("XR_VULKAN_DEVICE={name}");
            Ok(Rc::new(Self {
                device,
                instance,
                physical,
                family,
                queue,
                memory,
                name,
                anisotropy,
                external_images,
                _loader: entry,
                _native: None,
            }))
        }
    }

    /// Wrap the display owner's device. Child images and buffers retain the native
    /// owner until the last Vulkan resource has been destroyed.
    ///
    /// # Safety
    /// The handles must belong to the same live owner and the enabled features
    /// must describe that device. All queue operations run on its render thread.
    pub unsafe fn from_display(
        owner: Rc<dyn std::any::Any>,
        instance: vk::Instance,
        physical: vk::PhysicalDevice,
        device: vk::Device,
        family: u32,
        queue: vk::Queue,
        anisotropy: f32,
        external_images: bool,
    ) -> Result<Rc<Self>> {
        unsafe {
            let entry = ash::Entry::load()?;
            let instance = InstanceOwner {
                handle: ash::Instance::load(entry.static_fn(), instance),
                owned: false,
                debug: None,
                messenger: vk::DebugUtilsMessengerEXT::null(),
                validation: Arc::new(ValidationStats::default()),
            };
            let device = DeviceOwner(ash::Device::load(instance.fp_v1_0(), device), false);
            let memory = instance.get_physical_device_memory_properties(physical);
            let properties = instance.get_physical_device_properties(physical);
            let name = CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            Ok(Rc::new(Self {
                device,
                instance,
                physical,
                family,
                queue,
                memory,
                name,
                anisotropy,
                external_images,
                _loader: entry,
                _native: Some(owner),
            }))
        }
    }

    pub fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.memory.memory_type_count)
            .find(|&i| {
                bits & (1 << i) != 0
                    && self.memory.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .context("compatible Vulkan memory type not found")
    }

    pub fn session(
        &self,
        xr: &xr::Instance,
        system: xr::SystemId,
    ) -> Result<(
        xr::Session<xr::Vulkan>,
        xr::FrameWaiter,
        xr::FrameStream<xr::Vulkan>,
    )> {
        Ok(unsafe {
            xr.create_session::<xr::Vulkan>(
                system,
                &xr::vulkan::SessionCreateInfo {
                    instance: self.instance.handle().as_raw() as _,
                    physical_device: self.physical.as_raw() as _,
                    device: self.device.handle().as_raw() as _,
                    queue_family_index: self.family,
                    queue_index: 0,
                },
            )?
        })
    }
}

pub struct Buffer {
    gpu: Rc<Gpu>,
    pub handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut c_void,
    pub size: u64,
}
impl Buffer {
    pub fn host(gpu: Rc<Gpu>, size: u64, usage: vk::BufferUsageFlags) -> Result<Self> {
        let mut b = Self {
            gpu,
            handle: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: std::ptr::null_mut(),
            size,
        };
        unsafe {
            b.handle = b.gpu.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = b.gpu.device.get_buffer_memory_requirements(b.handle);
            let ty = b.gpu.memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            b.memory = b.gpu.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )?;
            b.gpu.device.bind_buffer_memory(b.handle, b.memory, 0)?;
            // HOST_COHERENT buffers are written/read only after the existing
            // submission fence. Keep one mapping for their entire lifetime:
            // Turnip otherwise mmap/munmaps the BO on every small UI update
            // and every full RAW upload, faulting the same pages repeatedly.
            b.mapped = b
                .gpu
                .device
                .map_memory(b.memory, 0, b.size, vk::MemoryMapFlags::empty())?;
        }
        Ok(b)
    }
    pub fn write(&self, data: &[u8]) -> Result<()> {
        self.write_at(0, data)
    }
    pub fn write_at(&self, offset: usize, data: &[u8]) -> Result<()> {
        ensure!(
            offset
                .checked_add(data.len())
                .is_some_and(|end| end as u64 <= self.size),
            "staging buffer overflow"
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                (self.mapped as *mut u8).add(offset),
                data.len(),
            );
        }
        Ok(())
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        unsafe {
            let result =
                std::slice::from_raw_parts(self.mapped as *const u8, self.size as usize).to_vec();
            Ok(result)
        }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() {
                self.gpu.device.unmap_memory(self.memory);
            }
            self.gpu.device.destroy_buffer(self.handle, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

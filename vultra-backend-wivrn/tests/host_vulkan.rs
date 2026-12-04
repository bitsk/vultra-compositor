// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Context, Result, ensure};
use ash::vk;
use hyperspace_scene::{
    Geometry, SurfaceSource,
    backend::{
        BlendMode, CompanionModel, CompanionScene, CompositorBackend, DeviceCapabilityProfile,
        FieldOfView, FormFactor, Scene, Sky, TrackingDof,
    },
    spatial::Frame,
};
use std::{ffi::CStr, os::fd::AsRawFd, rc::Rc, sync::Arc};
use vultra_backend_wivrn::{Backend, Encoder, EncoderRelease, StereoFrame, View};
use vultra_gpu::{Gpu, ValidationStats, validation_message};
use xr_component_ipc::DmabufFormat;

struct Device {
    instance: ash::Instance,
    debug: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    device: ash::Device,
    _entry: ash::Entry,
    _stats: Arc<ValidationStats>,
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.debug
                .destroy_debug_utils_messenger(self.messenger, None);
            self.instance.destroy_instance(None);
        }
    }
}

fn intel_device() -> Result<(Rc<Gpu>, Arc<ValidationStats>)> {
    unsafe {
        let entry = ash::Entry::load()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let extensions = [ash::ext::debug_utils::NAME.as_ptr()];
        let instance = entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_layer_names(&layers)
                .enabled_extension_names(&extensions),
            None,
        )?;
        let stats = Arc::new(ValidationStats::default());
        let debug = ash::ext::debug_utils::Instance::new(&entry, &instance);
        let messenger = debug.create_debug_utils_messenger(
            &vk::DebugUtilsMessengerCreateInfoEXT::default()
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
                .user_data(Arc::as_ptr(&stats).cast_mut().cast()),
            None,
        )?;
        let device_extensions = [
            ash::khr::external_memory_fd::NAME,
            ash::khr::external_semaphore_fd::NAME,
            ash::ext::external_memory_dma_buf::NAME,
            ash::ext::image_drm_format_modifier::NAME,
            ash::ext::queue_family_foreign::NAME,
        ];
        let mut selection = None;
        for physical in instance.enumerate_physical_devices()? {
            let supported = instance.enumerate_device_extension_properties(physical)?;
            if !device_extensions.iter().all(|x| {
                supported
                    .iter()
                    .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == *x)
            }) {
                continue;
            }
            let properties = instance.get_physical_device_properties(physical);
            if properties.vendor_id != 0x8086 {
                continue;
            }
            if let Some(family) = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|p| p.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            {
                selection = Some((physical, family as u32));
                break;
            }
        }
        let (physical, family) = selection
            .context("Intel device with DMA-BUF and sync_file extensions is unavailable")?;
        let extensions = device_extensions.map(CStr::as_ptr);
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.])];
        let features = vk::PhysicalDeviceFeatures::default().dual_src_blend(true);
        let device = instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default()
                .enabled_features(&features)
                .enabled_extension_names(&extensions)
                .queue_create_infos(&queues),
            None,
        )?;
        let queue = device.get_device_queue(family, 0);
        let (raw_instance, raw_device) = (instance.handle(), device.handle());
        let owner = Rc::new(Device {
            instance,
            debug,
            messenger,
            device,
            _entry: entry,
            _stats: Arc::clone(&stats),
        });
        let result = Gpu::from_display(
            owner,
            raw_instance,
            physical,
            raw_device,
            family,
            queue,
            1.,
            true,
        )?;
        Ok((result, stats))
    }
}

#[derive(Default)]
struct Readback {
    frames: usize,
    skins: Vec<[(usize, u64); 2]>,
}

impl Encoder for Readback {
    fn finish(&mut self) -> Result<()> {
        ensure!(self.frames > 0, "no readback frames");
        Ok(())
    }
    fn submit(&mut self, frame: StereoFrame) -> Result<EncoderRelease> {
        let image = frame.image;
        assert_eq!(frame.eye_rects, [[0, 0, 64, 64], [64, 0, 64, 64]]);
        assert_eq!((image.width, image.height, image.modifier), (128, 64, 0));
        assert_eq!(image.fds.len(), 1);
        assert_eq!(image.planes.len(), 1);
        assert_eq!((image.planes[0].index, image.planes[0].fd_index), (0, 0));
        if let Some(fence) = &frame.acquire {
            let mut event = libc::pollfd {
                fd: fence.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            assert_eq!(unsafe { libc::poll(&mut event, 1, 3000) }, 1);
            assert_ne!(event.revents & libc::POLLIN, 0);
        }
        let fd = image.fds[0].as_raw_fd();
        let plane = &image.planes[0];
        let length = plane.offset as usize + plane.stride as usize * image.height as usize;
        let (read, footprints) = unsafe {
            let start = libc::_IOW::<u64>(u32::from(b'b'), 0);
            assert_eq!(libc::ioctl(fd, start, &1u64), 0); // DMA_BUF_SYNC_START|READ
            let p = libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if p == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error()).context("map exported linear DMA-BUF");
            }
            let pixel = |x: usize, y: usize| {
                let pos = plane.offset as usize + plane.stride as usize * y + 4 * x;
                let a: [u8; 4] = std::slice::from_raw_parts(p.cast::<u8>().add(pos), 4)
                    .try_into()
                    .unwrap();
                a
            };
            let result = [
                pixel(0, 0),
                pixel(127, 63),
                pixel(32, 32),
                pixel(96, 32),
                pixel(23, 32),
                pixel(87, 32),
                pixel(43, 32),
                pixel(107, 32),
            ];
            let footprints = [0, 64].map(|start| {
                let mut count = 0;
                let mut sum = 0;
                for y in 0..64 {
                    for x in 0..64 {
                        let bgra = pixel(start + x, y);
                        if bgra[3] > 0 {
                            count += 1;
                            sum += (1 + x as u64 + 64 * y as u64)
                                * u64::from(u32::from_le_bytes(bgra));
                        }
                    }
                }
                (count, sum)
            });
            assert_eq!(libc::munmap(p, length), 0);
            assert_eq!(libc::ioctl(fd, start, &5u64), 0); // DMA_BUF_SYNC_END|READ
            (result, footprints)
        };
        assert_eq!(&read[..2], &[[0; 4]; 2]);
        if self.frames == 0 {
            assert_eq!(&read[2..], &[[0; 4]; 6]);
        } else if self.frames == 1 {
            assert_eq!(read[2], read[3]);
            assert!((85..90).contains(&read[2][3]));
            assert!(read[2][2] > read[2][0]);
            assert_eq!(&read[4..], &[[0; 4], read[2], read[2], [0; 4]]);
        } else {
            assert!(
                footprints
                    .iter()
                    .all(|(count, _)| *count > 0 && *count <= 100)
            );
            assert!(self.skins.iter().all(|previous| *previous != footprints));
            self.skins.push(footprints);
            eprintln!(
                "WIVRN_COMPANION_PIXELS {:?} {:?}",
                footprints[0], footprints[1]
            );
        }
        self.frames += 1;
        eprintln!(
            "WIVRN_ENCODER_READBACK frame={} rgba_centers_bgra={:?}",
            self.frames,
            &read[2..4]
        );
        Ok(frame
            .acquire
            .map_or(EncoderRelease::Complete, EncoderRelease::Pending))
    }
}

#[test]
#[ignore = "requires an Intel Vulkan render node and VK_LAYER_KHRONOS_validation"]
fn export_rectilinear_stereo_with_alpha_and_explicit_reuse() -> Result<()> {
    let fd_before = std::fs::read_dir("/proc/self/fd")?.count();
    let (gpu, stats) = intel_device()?;
    let profile = DeviceCapabilityProfile {
        form_factor: FormFactor::WirelessStreamHmd,
        tracking_dof: TrackingDof::Six,
        horizontal: FieldOfView::degrees(90.).unwrap(),
        vertical: FieldOfView::degrees(90.).unwrap(),
        supported_blend_modes: vec![BlendMode::AlphaBlend],
        input_capabilities: Vec::new(),
    };
    let views = [-0.032, 0.032].map(|x| View {
        rotation_xyzw: [0., 0., 0., 1.],
        position: [x, 0., 0.],
        fov: [-1., 1., 1., -1.],
    });
    let extent = [64, 64];
    let format = DmabufFormat {
        fourcc: u32::from_le_bytes(*b"AR24"),
        modifier: 0,
        memory_planes: 1,
    };
    let mut backend = Backend::new(
        gpu,
        extent,
        format,
        profile,
        views,
        None,
        Readback::default(),
    )?;
    let mut scene = Scene {
        surfaces: &[],
        updated_panels: None,
        theme: Sky::Clear,
        panorama_visible: false,
        companion: None,
    };
    backend.present(&scene)?;
    let glass = Geometry {
        footer_plane: None,
        source: SurfaceSource::AnalyticGlass,
        id: "visible-panel".into(),
        frame: Frame {
            position: [0., 0., -0.25],
            right: [1., 0., 0.],
            down: [0., -1., 0.],
            size: [0.175, 0.175],
            logical: [60., 60.],
            curve: 0.,
        },
        radius: 0.,
        rim: 0.,
        border: 0.,
        material: 0.,
        anchor: [0.; 3],
        group: "test".into(),
        layer: 0.,
        tint: [1., 0.4, 0.2, 0.5],
        controls: [0.; 4],
    };
    scene.surfaces = std::slice::from_ref(&glass);
    backend.present(&scene)?;
    scene.surfaces = &[];
    let dock = Frame::new([0., -0.25, -0.85], [0.2, 0.05], [200., 50.], [0.; 3]);
    let mut companion = CompanionScene {
        model: CompanionModel::Crystal,
        dock,
        focus: None,
        target: None,
        progress: None,
        fullscreen: false,
    };
    for model in [
        CompanionModel::Crystal,
        CompanionModel::Bird,
        CompanionModel::Porcelain,
    ] {
        companion.model = model;
        scene.companion = Some(companion);
        backend.present(&scene)?;
    }
    companion.progress = Some(0.65);
    scene.companion = Some(companion);
    backend.present(&scene)?;
    backend.set_views(views.map(|mut view| {
        view.fov = [-0.40, 0.40, 0.50, -0.50];
        view
    }));
    backend.present(&scene)?;
    backend.set_views(views);
    companion.fullscreen = true;
    scene.companion = Some(companion);
    backend.present(&scene)?;
    companion.fullscreen = false;
    companion.model = CompanionModel::Dot;
    companion.dock.position[1] = -0.2232;
    scene.companion = Some(companion);
    backend.present(&scene)?;
    backend.finish()?;
    drop(backend);
    use std::sync::atomic::Ordering::Relaxed;
    let counts = (stats.errors.load(Relaxed), stats.warnings.load(Relaxed));
    eprintln!(
        "WIVRN_ENCODER_VALIDATION errors={} warnings={}",
        counts.0, counts.1
    );
    let fd_after = std::fs::read_dir("/proc/self/fd")?.count();
    assert_eq!(fd_before, fd_after);
    eprintln!("WIVRN_ENCODER_FD_DELTA {}", fd_after - fd_before);
    ensure!(counts == (0, 0), "Vulkan validation reported {counts:?}");
    Ok(())
}

#[cfg(feature = "vaapi")]
#[test]
#[ignore = "requires Intel Vulkan, GStreamer VA encoders and libav decoders"]
fn continuous_va_stereo() -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    use std::{fs, path::PathBuf, process::Command};
    use vultra_backend_wivrn::vaapi::{Codec, VaEncoder};
    let frames = 64;
    let root =
        PathBuf::from(std::env::var_os("LUMEN_BUILD_ROOT").context("missing shared build root")?)
            .join("host");
    let fd_count = || -> Result<usize> { Ok(fs::read_dir("/proc/self/fd")?.count()) };
    for (codec, extension) in [(Codec::H264, "h264"), (Codec::H265, "hevc")] {
        let before = fd_count()?;
        let (gpu, stats) = intel_device()?;
        let profile = DeviceCapabilityProfile {
            form_factor: FormFactor::WirelessStreamHmd,
            tracking_dof: TrackingDof::Six,
            horizontal: FieldOfView::degrees(90.).unwrap(),
            vertical: FieldOfView::degrees(90.).unwrap(),
            supported_blend_modes: vec![BlendMode::AlphaBlend],
            input_capabilities: Vec::new(),
        };
        let views = [-0.032, 0.032].map(|x| View {
            rotation_xyzw: [0., 0., 0., 1.],
            position: [x, 0., 0.],
            fov: [-1., 1., 1., -1.],
        });
        let format = DmabufFormat {
            fourcc: u32::from_le_bytes(*b"AR24"),
            modifier: 0x0100_0000_0000_0002,
            memory_planes: 1,
        };
        let stream = root.join(format!("va-stereo-{}.{extension}", std::process::id()));
        let encoder = VaEncoder::new(
            codec,
            [320, 240],
            60,
            format.modifier,
            fs::File::create_new(&stream)?,
        )?;
        let mut backend = Backend::new(gpu, [160, 240], format, profile, views, None, encoder)?;
        let mut panel = Geometry {
            footer_plane: None,
            source: SurfaceSource::AnalyticGlass,
            id: "glass".into(),
            frame: Frame::new([0., 0., -0.85], [0.3, 0.3], [60., 60.], [0.; 3]),
            radius: 0.,
            rim: 0.,
            border: 0.,
            material: 0.,
            anchor: [0.; 3],
            group: "glass".into(),
            layer: 0.,
            tint: [1., 0.4, 0.2, 0.5],
            controls: [0.; 4],
        };
        let dock = Frame::new([0., -0.25, -0.85], [0.2, 0.05], [200., 50.], [0.; 3]);
        for i in 0..frames {
            panel.frame.position[0] = (i as f32 * 0.12).sin() * 0.12;
            backend.present(&Scene {
                surfaces: std::slice::from_ref(&panel),
                updated_panels: None,
                theme: Sky::Clear,
                panorama_visible: false,
                companion: Some(CompanionScene {
                    model: CompanionModel::Crystal,
                    dock,
                    focus: None,
                    target: None,
                    progress: Some(i as f32 / frames as f32),
                    fullscreen: false,
                }),
            })?;
            ensure!(
                backend.last_companion().is_some(),
                "missing companion on frame {i}"
            );
        }
        backend.finish()?;
        drop(backend);
        let encoded_bytes = fs::metadata(&stream)?.len();
        let parse = if extension == "h264" {
            "h264parse"
        } else {
            "h265parse"
        };
        let decode = if extension == "h264" {
            "avdec_h264"
        } else {
            "avdec_h265"
        };
        let decoded = Command::new("gst-launch-1.0")
            .args(["-q", "filesrc"])
            .arg(format!("location={}", stream.display()))
            .args([
                "!",
                parse,
                "!",
                decode,
                "!",
                "videoconvert",
                "!",
                "video/x-raw,format=GRAY8",
                "!",
                "fdsink",
                "fd=1",
            ])
            .output()?;
        fs::remove_file(stream)?;
        ensure!(
            decoded.status.success(),
            "decode failed: {}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        ensure!(
            decoded.stdout.len() == 320 * 240 * frames,
            "unexpected decoded frame count"
        );
        let mut previous_frame: Option<&[u8]> = None;
        let mut changes = [0; 2];
        for eye_frame in decoded.stdout.chunks_exact(320 * 240) {
            for eye in 0..2 {
                let mut min = u8::MAX;
                let mut max = 0;
                for row in eye_frame.chunks_exact(320) {
                    for value in &row[160 * eye..160 * (eye + 1)] {
                        min = min.min(*value);
                        max = max.max(*value);
                    }
                }
                ensure!(max - min > 20, "decoded eye is blank");
                let span = 160 * eye..160 * (eye + 1);
                if previous_frame.is_some_and(|previous| {
                    previous
                        .chunks_exact(320)
                        .zip(eye_frame.chunks_exact(320))
                        .any(|(a, b)| a[span.clone()] != b[span.clone()])
                }) {
                    changes[eye] += 1;
                }
            }
            previous_frame = Some(eye_frame);
        }
        ensure!(
            changes.iter().all(|&n| n > 0),
            "moving stereo sequence is frozen"
        );
        let errors = stats.errors.load(Relaxed);
        let warnings = stats.warnings.load(Relaxed);
        let delta = fd_count()? as isize - before as isize;
        eprintln!(
            "VA_CONTINUOUS codec={extension} frames={frames} bytes={encoded_bytes} changed_eye_pairs={changes:?} errors={errors} warnings={warnings} FD_DELTA={delta}"
        );
        ensure!(
            errors == 0 && warnings == 0 && delta == 0,
            "continuous VA encoder regression"
        );
    }
    Ok(())
}

struct Vaapi;

impl Encoder for Vaapi {
    fn finish(&mut self) -> Result<()> {
        Ok(())
    } // Each probe waits for its encoder process.
    fn submit(&mut self, frame: StereoFrame) -> Result<EncoderRelease> {
        use std::os::unix::process::CommandExt;

        let image = frame.image;
        assert_eq!(image.modifier, 0x0100_0000_0000_0002);
        assert_eq!(image.fds.len(), 1);
        assert_eq!(image.planes.len(), 1);
        if let Some(fence) = &frame.acquire {
            let mut readable = libc::pollfd {
                fd: fence.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            assert_eq!(unsafe { libc::poll(&mut readable, 1, 3000) }, 1);
            assert_ne!(readable.revents & libc::POLLIN, 0);
        }

        let raw = image.fds[0].as_raw_fd();
        let plane = &image.planes[0];
        const INHERITED_DMABUF: i32 = 100;
        let mut command = std::process::Command::new("/usr/bin/python3");
        command
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/host_vaapi.py"))
            .args([
                INHERITED_DMABUF.to_string(),
                image.width.to_string(),
                image.height.to_string(),
                plane.offset.to_string(),
                plane.stride.to_string(),
            ]);
        unsafe {
            command.pre_exec(move || {
                if libc::dup2(raw, INHERITED_DMABUF) < 0
                    || libc::fcntl(INHERITED_DMABUF, libc::F_SETFD, 0) < 0
                {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        ensure!(
            command.status()?.success(),
            "VAAPI DMA-BUF encode probe failed"
        );
        Ok(EncoderRelease::Complete)
    }
}

#[test]
#[ignore = "requires Intel Vulkan, Khronos validation and GStreamer 1.28 VA/GI plugins"]
fn encode_tiled_vultra_dmabuf_with_intel_vaapi() -> Result<()> {
    let fd_before = std::fs::read_dir("/proc/self/fd")?.count();
    let (gpu, stats) = intel_device()?;
    let profile = DeviceCapabilityProfile {
        form_factor: FormFactor::WirelessStreamHmd,
        tracking_dof: TrackingDof::Six,
        horizontal: FieldOfView::degrees(90.).unwrap(),
        vertical: FieldOfView::degrees(90.).unwrap(),
        supported_blend_modes: vec![BlendMode::AlphaBlend],
        input_capabilities: Vec::new(),
    };
    let views = [-0.032, 0.032].map(|x| View {
        rotation_xyzw: [0., 0., 0., 1.],
        position: [x, 0., 0.],
        fov: [-1., 1., 1., -1.],
    });
    let format = DmabufFormat {
        fourcc: u32::from_le_bytes(*b"AR24"),
        modifier: 0x0100_0000_0000_0002,
        memory_planes: 1,
    };
    let mut backend = Backend::new(gpu, [160, 240], format, profile, views, None, Vaapi)?;
    let scene = Scene {
        surfaces: &[],
        updated_panels: None,
        theme: Sky::Qingkong,
        panorama_visible: false,
        companion: None,
    };
    backend.present(&scene)?;
    backend.finish()?;
    drop(backend);
    let fd_after = std::fs::read_dir("/proc/self/fd")?.count();
    assert_eq!(fd_before, fd_after);
    use std::sync::atomic::Ordering::Relaxed;
    let counts = (stats.errors.load(Relaxed), stats.warnings.load(Relaxed));
    eprintln!(
        "VAAPI_EXPORT_VALIDATION errors={} warnings={} fd_delta={}",
        counts.0,
        counts.1,
        fd_after - fd_before,
    );
    ensure!(counts == (0, 0), "Vulkan validation reported {counts:?}");
    Ok(())
}

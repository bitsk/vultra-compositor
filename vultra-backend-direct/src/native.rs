use crate::projection::{NativeProjection, ProjectionFrame};
use anyhow::{Context, Result, ensure};
use ash::vk;
use libloading::Library;
use std::{ffi::c_void, mem::MaybeUninit, ptr, rc::Rc, sync::Arc};
use vultra_gpu::{Gpu, ValidationStats};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Optics {
    pub viewport: [u32; 4],
    pub rotation: [f32; 4],
    pub tan_fov: [f32; 4],
    pub first_index: u32,
    pub index_count: u32,
}
#[repr(C)]
pub struct DisplayGpu {
    instance: vk::Instance,
    physical: vk::PhysicalDevice,
    device: vk::Device,
    queue: vk::Queue,
    family: u32,
    image_count: u32,
    slot_count: u32,
    pub(crate) format: vk::Format,
    pub extent: vk::Extent2D,
    pub render_pass: vk::RenderPass,
    vertices: *const [f32; 8],
    indices: *const u32,
    vertex_count: u32,
    index_count: u32,
    pub eyes: [Optics; 2],
    anisotropy: f32,
    external_images: u32,
    pub position_tracking_supported: u32,
}
#[repr(C)]
pub struct Scanout {
    pub image: vk::Image,
    pub completed_frame: i64,
    pub completed_ns: i64,
    pub completed_gpu_ns: u64,
    pub counter: u64,
    pub gpu_valid: u32,
    pub counter_valid: u32,
    pub sensor_sample_ns: i64,
    pub tracker_packets: u64,
    pub physical_period_ns: i64,
}
#[repr(C)]
pub struct Frame {
    pub cmd: vk::CommandBuffer,
    pub framebuffer: vk::Framebuffer,
    pub slot: u32,
    pub image_index: u32,
    pub id: i64,
    pub predicted_ns: i64,
    pub period_ns: i64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Pose {
    pub rotation: [f32; 4],
    pub position: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ControllerRay {
    pub received_ns: u64,
    pub expires_ns: u64,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub trigger: f32,
    pub grip: Pose,
    pub aim_orientation: [f32; 4],
    pub controls_valid: u32,
    pub squeeze: f32,
    pub stick: [f32; 2],
    pub secondary: u32,
    pub thumb_click: u32,
    pub back: u32,
    pub stick_valid: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct OpticalHand {
    pub ray: ControllerRay,
    pub producer_pid: u32,
    pub thumb_index: f32,
    pub thumb_middle: f32,
    pub index_tip: [f32; 3],
    pub index_axis: [f32; 3],
}

type ReadHands = unsafe extern "C" fn(Handle, u32, *mut OpticalHand) -> i32;
type Handle = *mut c_void;
type Open = unsafe extern "C" fn(
    u32,
    *const vk::DebugUtilsMessengerCreateInfoEXT<'static>,
    *mut Handle,
    *mut DisplayGpu,
) -> i32;
type Begin = unsafe extern "C" fn(Handle, *mut Frame) -> i32;
type Latch = unsafe extern "C" fn(Handle, *mut Pose, *mut u32) -> i32;
type ViewsAt = unsafe extern "C" fn(Handle, i64, *mut Pose, *mut u32) -> i32;
pub(crate) struct History {
    display: Rc<Display>,
    views_at: ViewsAt,
}
impl History {
    pub(crate) fn at(&self, time: i64) -> Result<Option<[Pose; 2]>> {
        let mut eyes = MaybeUninit::<[Pose; 2]>::uninit();
        let mut flags = 0;
        unsafe {
            check(
                (self.views_at)(
                    self.display.handle,
                    time,
                    eyes.as_mut_ptr().cast(),
                    &mut flags,
                ),
                "recorded stereo views",
            )?;
            Ok((flags & 17 == 17).then(|| eyes.assume_init()))
        }
    }
}
type Present =
    unsafe extern "C" fn(Handle, u32, *const vk::Semaphore, u32, *const vk::Semaphore) -> i32;
type Drain = unsafe extern "C" fn(Handle) -> i32;
type StartClients = unsafe extern "C" fn(Handle) -> i32;
type GetProjections = unsafe extern "C" fn(Handle, *mut *const NativeProjection, *mut u32) -> i32;
type Close = unsafe extern "C" fn(Handle);

pub struct Display {
    replay: std::cell::OnceCell<
        std::cell::RefCell<
            xr_component_ipc::debug_replay::Receiver<xr_component_ipc::debug_replay::Head>,
        >,
    >,
    handle: Handle,
    pub atw: bool,
    pub additive: bool,
    pub ffr_available: bool,
    pub ffr_enabled: bool,
    hold_inputs: Option<unsafe extern "C" fn(Handle, u32)>,
    scanout: Option<unsafe extern "C" fn(Handle, *mut Scanout) -> i32>,
    pub info: DisplayGpu,
    controller_target: unsafe extern "C" fn(Handle, u32) -> vk::Framebuffer,
    overwrite: unsafe extern "C" fn(Handle, u32, *mut vk::RenderPass, *mut vk::Framebuffer) -> i32,
    begin: Begin,
    prepare_latch: unsafe extern "C" fn(Handle) -> i32,
    latch: Latch,
    present: Present,
    drain: Drain,
    close: Close,
    projections: std::cell::OnceCell<(GetProjections, unsafe extern "C" fn(Handle) -> u64)>,
    replay_head: std::cell::OnceCell<unsafe extern "C" fn(Handle, &Pose, i64) -> i32>,
    _stats: Arc<ValidationStats>,
    haptic: unsafe extern "C" fn(Handle, u32, f32, u32) -> i32,
    read_home: unsafe extern "C" fn(Handle, u32, *mut u64, *mut u32) -> i32,
    recenter: unsafe extern "C" fn(Handle) -> i32,
    read_hands: Option<ReadHands>,
    read_controller: unsafe extern "C" fn(Handle, u32, u32, *mut ControllerRay) -> i32,
    _lib: Library,
}

fn check(code: i32, operation: &str) -> Result<()> {
    ensure!(code == 0, "direct display {operation} failed ({code})");
    Ok(())
}

impl Display {
    pub fn open(xcb: bool, validate: bool, stats: Arc<ValidationStats>) -> Result<Rc<Self>> {
        Self::open_with_atw(xcb, validate, stats, false, true, false, false)
    }
    pub fn open_with_atw(
        xcb: bool,
        validate: bool,
        stats: Arc<ValidationStats>,
        atw: bool,
        ffr: bool,
        realtime: bool,
        additive: bool,
    ) -> Result<Rc<Self>> {
        unsafe {
            let lib = Library::new("libvultra-direct.so")
                .context("load in-process direct display provider")?;
            let open: Open = *lib.get(b"vultra_direct_open\0")?;
            let read_ffr: unsafe extern "C" fn(Handle) -> u32 = *lib.get(b"vultra_direct_ffr_state\0")?;
            let controller_target = *lib.get(b"vultra_direct_controller_target\0")?;
            let overwrite = *lib.get(b"vultra_direct_overwrite_target\0")?;
            let begin = *lib.get(b"vultra_direct_begin\0")?;
            let prepare_latch = *lib.get(b"vultra_direct_prepare_latch\0")?;
            let latch = *lib.get(b"vultra_direct_latch\0")?;
            let present = *lib.get(b"vultra_direct_present\0")?;
            let drain = *lib.get(b"vultra_direct_drain\0")?;
            let close = *lib.get(b"vultra_direct_close\0")?;
            let read_home = *lib.get(b"vultra_direct_read_home\0")?;
            let recenter = *lib.get(b"vultra_direct_recenter\0")?;
            let haptic = *lib.get(b"vultra_direct_haptic\0")?;
            let read_controller = *lib.get(b"vultra_direct_read_controller_actions\0")?;
            let read_hands = if !xcb && !additive && std::env::var_os("XR_HAND_STATE_SOCKET").is_some() {
                Some(*lib.get(b"vultra_direct_read_hands\0").context("resolve configured optical hand source")?)
            } else {
                None
            };
            let debug = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(vultra_gpu::validation_message))
                .user_data(Arc::as_ptr(&stats) as *mut c_void);
            let mut handle = ptr::null_mut();
            let mut info = MaybeUninit::uninit();
            check(
                open(
                    u32::from(xcb) | (u32::from(atw) << 1) | (u32::from(!ffr) << 2) | (u32::from(realtime) << 3) | (u32::from(additive) << 4),
                    if validate { &debug } else { ptr::null() },
                    &mut handle,
                    info.as_mut_ptr(),
                ),
                "open",
            )?;
            let ffr_state = read_ffr(handle);
            let this = Rc::new(Self {
                replay: Default::default(),
                handle,
                atw,
                additive,
                ffr_available: ffr_state & 1 != 0,
                ffr_enabled: ffr_state & 2 != 0,
                hold_inputs: if atw {
                    Some(*lib.get(b"vultra_direct_hold_inputs\0")?)
                } else {
                    None
                },
                scanout: if atw {
                    Some(*lib.get(b"vultra_direct_scanout\0")?)
                } else {
                    None
                },
                info: info.assume_init(),
                controller_target,
                overwrite,
                begin,
                prepare_latch,
                latch,
                present,
                drain,
                close,
                projections: std::cell::OnceCell::new(),
                replay_head: std::cell::OnceCell::new(),
                _stats: stats,
                haptic,
                read_home,
                recenter,
                read_controller,
                read_hands,
                _lib: lib,
            });
            let i = &this.info;
            ensure!(
                i.slot_count == 2
                    && i.image_count >= i.slot_count
                    && i.vertex_count > 0
                    && i.index_count > 0
                    && !i.vertices.is_null()
                    && !i.indices.is_null(),
                "direct display returned invalid frame slots or distortion mesh"
            );
            ensure!(
                matches!(
                    i.format,
                    vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
                ),
                "direct display requires an sRGB target, received {:?}",
                i.format
            );
            eprintln!(
                "DIRECT_TARGET extent={}x{} slots={} images={} format={:?} anisotropy={} external_images={}",
                i.extent.width,
                i.extent.height,
                i.slot_count,
                i.image_count,
                i.format,
                i.anisotropy,
                i.external_images
            );
            Ok(this)
        }
    }
    pub fn ar_lease(&self) -> Result<(std::os::fd::OwnedFd, u32, u32)> {
        use std::os::fd::BorrowedFd;
        let mut connector = 0;
        let mut refresh = 0;
        unsafe {
            let lease = self._lib.get::<unsafe extern "C" fn(Handle, *mut u32, *mut u32) -> i32>(
                b"vultra_direct_ar_lease\0",
            )?;
            let fd = lease(self.handle, &mut connector, &mut refresh);
            ensure!(fd >= 0, "no active Wayland DRM lease");
            Ok((BorrowedFd::borrow_raw(fd).try_clone_to_owned()?, connector, refresh))
        }
    }

    pub fn mirrored(&self) -> bool {
        self.additive && self.info.eyes[0].viewport == self.info.eyes[1].viewport
    }

    pub fn haptic(&self, hand: usize, amplitude: f32, milliseconds: u32) -> bool {
        unsafe { (self.haptic)(self.handle, hand as u32, amplitude, milliseconds) != 0 }
    }
    pub fn home_button(&self, hand: usize) -> Option<(u64, bool)> {
        let mut observed = 0;
        let mut pressed = 0;
        let valid = unsafe { (self.read_home)(self.handle, hand as u32, &mut observed, &mut pressed) };
        (valid == 1).then_some((observed, pressed != 0))
    }

    pub fn exit_session(&self, session: u64) -> Result<()> {
        unsafe {
            let exit = self._lib.get::<unsafe extern "C" fn(Handle, u64) -> i32>(b"vultra_direct_exit_session\0")?;
            check(exit(self.handle, session), "exit immersive session")
        }
    }

    pub fn recenter(&self) -> bool {
        unsafe { (self.recenter)(self.handle) == 1 }
    }

    pub fn optical_hands(&self) -> Result<[Option<OpticalHand>; 2]> {
        let read = self.read_hands.context("optical tracking has no managed hand endpoint")?;
        let mut samples = [OpticalHand::default(); 2];
        let mask = unsafe { read(self.handle, size_of_val(&samples) as u32, samples.as_mut_ptr()) };
        ensure!((0..=3).contains(&mask), "read Direct optical hands failed ({mask})");
        Ok(std::array::from_fn(|i| (mask & (1 << i) != 0).then_some(samples[i])))
    }

    pub fn controller_ray(&self, side: u32) -> Option<ControllerRay> {
        let mut sample = ControllerRay::default();
        let valid = unsafe { (self.read_controller)(self.handle, side, size_of::<ControllerRay>() as u32, &mut sample) };
        (valid == 1).then_some(sample)
    }

    pub(crate) fn controller_pass(&self) -> Result<vk::RenderPass> {
        unsafe {
            let get = self._lib.get::<unsafe extern "C" fn(Handle) -> vk::RenderPass>(b"vultra_direct_controller_pass\0")?;
            Ok(get(self.handle))
        }
    }

    pub fn xcb_window(&self) -> Result<u32> {
        type Window = unsafe extern "C" fn(Handle, *mut u32) -> i32;
        unsafe {
            let window: Window = *self
                ._lib
                .get(b"vultra_direct_xcb_window\0")
                .context("load host window interface")?;
            let mut id = 0;
            check(window(self.handle, &mut id), "query XCB window")?;
            ensure!(id != 0, "direct display returned no XCB window");
            Ok(id)
        }
    }

    pub fn gpu(self: &Rc<Self>) -> Result<Rc<Gpu>> {
        let i = &self.info;
        unsafe {
            Gpu::from_display(
                Rc::clone(self) as Rc<dyn std::any::Any>,
                i.instance,
                i.physical,
                i.device,
                i.family,
                i.queue,
                i.anisotropy,
                i.external_images != 0,
            )
        }
    }
    pub fn start_openxr_clients(&self) -> Result<()> {
        ensure!(
            self.projections.get().is_none(),
            "OpenXR IPC already started"
        );
        unsafe {
            let symbol: &[u8] = if self.isolated_replay() {
                let sample = *self._lib.get(b"vultra_direct_replay_head\0")?;
                self.replay_head.set(sample).expect("initialize replay head once");
                b"vultra_direct_start_replay_clients\0"
            } else { b"vultra_direct_start_clients\0" };
            let start: StartClients = *self
                ._lib
                .get(symbol)
                .context("load direct OpenXR IPC service")?;
            let projections = *self
                ._lib
                .get(b"vultra_direct_projections\0")
                .context("load direct OpenXR projection source")?;
            let opaque_session = *self._lib.get(b"vultra_direct_opaque_session\0")?;
            check(start(self.handle), "start OpenXR IPC")?;
            self.projections
                .set((projections, opaque_session))
                .expect("start OpenXR IPC once");
        }
        Ok(())
    }

    pub(crate) fn opaque_session(&self) -> Option<u64> {
        let (_, query) = self.projections.get()?;
        let session = unsafe { query(self.handle) };
        (session != 0).then_some(session)
    }

    pub(crate) fn projections(&self) -> Result<Option<ProjectionFrame>> {
        let Some(&(provide, _)) = self.projections.get() else {
            return Ok(None);
        };
        let mut ptr = ptr::null();
        let mut count = 0;
        unsafe {
            check(
                provide(self.handle, &mut ptr, &mut count),
                "collect OpenXR projection layers",
            )?;
            if count == 0 {
                return Ok(None);
            }
            ensure!(
                !ptr.is_null() && count as usize <= crate::projection::MAX_PROJECTIONS,
                "OpenXR projection array exceeds the configured capacity"
            );
            ProjectionFrame::from_native(std::slice::from_raw_parts(ptr, count as usize)).map(Some)
        }
    }

    pub(crate) fn history(self: &Rc<Self>) -> Result<History> {
        let views_at = unsafe {
            *self
                ._lib
                .get(b"vultra_direct_views_at\0")
                .context("load recorded QSP1 view poses")?
        };
        Ok(History {
            display: Rc::clone(self),
            views_at,
        })
    }
    pub fn openxr_enabled(&self) -> bool {
        self.projections.get().is_some()
    }

    pub fn mesh(&self) -> (&[[f32; 8]], &[u32]) {
        unsafe {
            (
                std::slice::from_raw_parts(self.info.vertices, self.info.vertex_count as usize),
                std::slice::from_raw_parts(self.info.indices, self.info.index_count as usize),
            )
        }
    }
    pub fn controller_target(&self, image: u32) -> Result<vk::Framebuffer> {
        let fb = unsafe { (self.controller_target)(self.handle, image) };
        ensure!(fb != vk::Framebuffer::null(), "missing controller framebuffer");
        Ok(fb)
    }
    pub fn overwrite_target(&self, image: u32) -> Result<(vk::RenderPass, vk::Framebuffer)> {
        let mut pass = vk::RenderPass::null();
        let mut fb = vk::Framebuffer::null();
        check(
            unsafe { (self.overwrite)(self.handle, image, &mut pass, &mut fb) },
            "overwrite target",
        )?;
        Ok((pass, fb))
    }

    pub(crate) fn hold_inputs(&self, hold: bool) {
        if let Some(set) = self.hold_inputs {
            unsafe { set(self.handle, u32::from(hold)) }
        }
    }
    pub(crate) fn scanout(&self) -> Result<Scanout> {
        let mut out = MaybeUninit::uninit();
        unsafe {
            check(
                (self.scanout.context("ATW target not enabled")?)(self.handle, out.as_mut_ptr()),
                "ATW scanout",
            )?;
            let mut status = out.assume_init();
            if let Some(rx) = self.replay.get() {
                let mut rx = rx.borrow_mut();
                let sample = rx.latest(vultra_compositor::timeline::now() as u64, |p| p.valid())?;
                status.sensor_sample_ns = sample.map_or(0, |s| s.mono_ns as i64);
                status.tracker_packets = sample.map_or(0, |s| s.seq);
            }
            Ok(status)
        }
    }
    pub fn begin(&self) -> Result<Frame> {
        let mut frame = MaybeUninit::uninit();
        unsafe {
            check((self.begin)(self.handle, frame.as_mut_ptr()), "acquire")?;
            Ok(frame.assume_init())
        }
    }
    pub(crate) fn isolated_replay(&self) -> bool {
        self.replay.get().is_some()
    }
    pub fn attach_replay(&self, dir: &std::path::Path) -> Result<()> {
        let head = xr_component_ipc::debug_replay::Receiver::open(dir, "tracking.sock")?;
        ensure!(
            self.replay.set(std::cell::RefCell::new(head)).is_ok(),
            "duplicate virtual head"
        );
        Ok(())
    }

    pub fn latch(&self) -> Result<(u32, Option<[Pose; 2]>)> {
        if let Some(rx) = self.replay.get() {
            unsafe { check((self.prepare_latch)(self.handle), "late replay pose latch")? };
            let mut rx = rx.borrow_mut();
            let now = vultra_compositor::timeline::now() as u64;
            let Some(s) = rx.latest(now, |p| p.valid())? else {
                return Ok((0, None));
            };
            let rotation = s.value.rotation();
            if let Some(publish) = self.replay_head.get() {
                let pose = Pose { rotation, position: s.value.position };
                unsafe { check(publish(self.handle, &pose, s.mono_ns as i64), "publish isolated OpenXR head")?; }
            }
            let [x, y, z, w] = rotation;
            let right = [
                1. - 2. * (y * y + z * z),
                2. * (x * y + w * z),
                2. * (x * z - w * y),
            ];
            // The virtual camera uses a 64 mm stereo baseline. The physical panel
            // viewport and each eye's calibrated RGB optics remain native.
            return Ok((
                17,
                Some([-0.032_f32, 0.032].map(|offset| Pose {
                    rotation,
                    position: std::array::from_fn(|i| s.value.position[i] + offset * right[i]),
                })),
            ));
        }
        let mut eyes = MaybeUninit::<[Pose; 2]>::uninit();
        let mut flags = 0;
        unsafe {
            check(
                (self.latch)(self.handle, eyes.as_mut_ptr().cast(), &mut flags),
                "late pose",
            )?;
            Ok((flags, (flags & 17 == 17).then(|| eyes.assume_init())))
        }
    }
    pub fn present(&self) -> Result<()> {
        unsafe {
            check(
                (self.present)(self.handle, 0, ptr::null(), 0, ptr::null()),
                "present",
            )
        }
    }
    pub fn drain(&self) -> Result<()> {
        unsafe { check((self.drain)(self.handle), "drain") }
    }
}
impl Drop for Display {
    fn drop(&mut self) {
        unsafe { (self.close)(self.handle) }
    }
}

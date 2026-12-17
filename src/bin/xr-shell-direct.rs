// SPDX-License-Identifier: GPL-3.0-or-later
#[path = "../controller_actions.rs"]
mod controller_actions;
mod direct_scan;
use vultra_runtime::host_input;
#[path = "physical_select/mod.rs"]
mod physical_select;

use host_input::HostInput;
use vultra_backend_direct::{Backend, Display};
use vultra_compositor::renderer::DmabufStream;

use anyhow::{Context, Result, bail, ensure};
use hyperspace_scene::backend::{CompositorBackend, Scene, Sky};
use hyperspace_wm::desktop::Desktop;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use xr_component_ipc::{AetherPreset, AetherTheme};

// Publish negotiated eye viewports and display timing, never a render-target
// size or application frame rate. Serialize only when the display mode changes.
struct DisplayProfile {
    data: serde_json::Value,
    period: i64,
}

impl DisplayProfile {
    fn new(backend: &Backend, display: &Display) -> Result<Self> {
        let mut data = serde_json::to_value(backend.capabilities())?;
        data["eye_viewports_px"] = serde_json::json!(display.info.eyes.map(|eye| {
            let [_, _, width, height] = eye.viewport;
            [width, height]
        }));
        Ok(Self { data, period: -1 })
    }

    fn publish(&mut self, desktop: &mut Desktop, period: i64) {
        if self.period == period {
            return;
        }
        self.period = period;
        self.data["refresh_rate_hz"] = if period > 0 {
            serde_json::json!(1_000_000_000.0 / period as f64)
        } else {
            serde_json::Value::Null
        };
        desktop.publish_device_profile(self.data.clone());
    }
}

fn update_clients(streams: &mut DmabufStream, d: &mut Desktop) -> Result<()> {
    streams.poll_dmabuf()?;
    for (id, image) in d.take_dmabuf_imports() {
        let result = streams.test_dmabuf(&image).map_err(|e| format!("{e:#}"));
        d.dmabuf_import_result(&id, result)?;
    }
    for (id, frame) in d.take_dmabuf_updates() {
        streams.update_dmabuf(id, frame)?;
    }
    Ok(())
}

struct Options {
    desktop: PathBuf,
    xcb: bool,
    ar: bool,
    atw: bool,
    ffr: bool,
    replay: Option<PathBuf>,
    replay_native_scenes: bool,
    validation: bool,
    openxr: bool,
    frames: Option<u64>,
    fifo: Option<i32>,
    single_window: bool,
    clear_background: bool,
    panorama: Option<PathBuf>,
    aether_environments: Option<PathBuf>,
    camera: Option<PathBuf>,
}
impl Options {
    fn parse() -> Result<Self> {
        let mut args = std::env::args().skip(1);
        let mut desktop = None;
        let mut xcb = false;
        let mut ar = false;
        let mut atw = false;
        let mut ffr = true;
        let mut replay = false;
        let mut replay_native_scenes = false;
        let mut validation = false;
        let mut openxr = false;
        let mut frames = None;
        let mut fifo = None;
        let mut single_window = false;
        let mut clear_background = false;
        let mut panorama = None;
        let mut aether_environments = None;
        let mut camera = None;
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .with_context(|| format!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--desktop-socket" => desktop = Some(value()?.into()),
                "--target" => {
                    (xcb, ar) = match value()?.as_str() {
                        "xcb" => (true, false),
                        "kms" => (false, false),
                        "ar-window" => (true, true),
                        "ar-dp" => (false, true),
                        other => bail!("unknown display target {other}"),
                    }
                }
                "--atw" => atw = true,
                "--ffr" => ffr = match value()?.as_str() {
                    "auto" => true,
                    "off" => false,
                    other => bail!("unknown fixed foveation mode {other}"),
                },
                "--debug-replay" => replay = true,
                "--replay-native-scenes" => replay_native_scenes = true,
                "--validation" => validation = true,
                "--openxr-clients" => openxr = true,
                "--frames" => {
                    let n = value()?.parse()?;
                    ensure!(n > 0, "frame limit must be positive");
                    frames = Some(n);
                }
                "--fifo" => fifo = Some(50),
                "--fifo-priority" => fifo = Some(value()?.parse()?),
                "--single-window" => single_window = true,
                "--clear-background" => clear_background = true,
                "--qsp1-config" => camera = Some(value()?.into()),
                "--panorama" => panorama = Some(value()?.into()),
                "--aether-environments" => aether_environments = Some(value()?.into()),
                _ => bail!("unknown argument {arg}"),
            }
        }
        ensure!(
            panorama.is_none() || aether_environments.is_none(),
            "--panorama and --aether-environments select different environment sources"
        );
        if ar {
            ensure!(!atw && !openxr && !replay && !clear_background && panorama.is_none()
                && camera.is_none() && aether_environments.is_none(),
                "AR requires physical tracking and the additive Jingtou desktop");
            ffr = false;
        }
        let desktop: PathBuf = desktop.context("--desktop-socket is required")?;
        ensure!(!replay_native_scenes || replay, "native replay measurement requires isolated inputs");
        let replay = if replay {
            ensure!(
                atw && camera.is_none(),
                "isolated replay requires ATW and virtual inputs"
            );
            let runtime = std::env::var_os("XDG_RUNTIME_DIR").context("missing session runtime")?;
            if openxr {
                let runtime = std::path::Path::new(&runtime);
                ensure!(runtime.ends_with("xr-isolated-runtime") &&
                    std::env::var_os("A081_CONTROLLER_POSE_SOCKET").is_none() &&
                    std::env::var_os("A081_QVR_TRACKING_SOCKET").as_deref() ==
                        Some(runtime.join("xr-debug-replay").join("app-head.sock").as_os_str()),
                    "isolated OpenXR requires a dedicated xr-isolated-runtime and head-only replay input");
            }
            Some(xr_component_ipc::debug_replay::session_dir(
                std::path::Path::new(&runtime),
                &desktop,
            )?)
        } else {
            None
        };
        Ok(Self {
            desktop,
            replay,
            replay_native_scenes,
            xcb,
            ar,
            atw,
            ffr,
            validation,
            openxr,
            frames,
            fifo,
            single_window,
            clear_background,
            panorama,
            aether_environments,
            camera,
        })
    }
}

fn desktop(
    o: &Options,
    feedback: Option<xr_component_ipc::DmabufFeedback>,
    supported: &[AetherPreset],
) -> Result<Desktop> {
    let mut d = Desktop::new(&o.desktop, o.replay.is_some())?;
    if !o.clear_background {
        d.configure_aether(
            AetherTheme::Official {
                id: if o.ar { AetherPreset::Jingtou } else { AetherPreset::Qingkong },
            },
            supported,
            !o.ar,
        )?;
    }
    d.single_window_trial = o.single_window;
    d.use_direct_shell_panels();
    d.synchronize_appearance_with_scan();
    d.set_dmabuf_feedback(feedback);
    Ok(d)
}

fn set_scheduler(fifo: Option<i32>) -> Result<()> {
    // Drivers and signal handling start on normal scheduling. Reset-on-fork also
    // keeps any workers created during rendering out of the real-time class.
    if let Some(priority) = fifo {
        // libc exposes the size-48 version of Linux sched_attr.
        #[repr(C)]
        struct ClampAttr {
            base: libc::sched_attr,
            min: u32,
            max: u32,
        }
        let mut attr: ClampAttr = unsafe { std::mem::zeroed() };
        attr.base.size = std::mem::size_of::<ClampAttr>() as u32;
        attr.base.sched_policy = libc::SCHED_FIFO as u32;
        attr.base.sched_flags = (libc::SCHED_FLAG_RESET_ON_FORK | libc::SCHED_FLAG_UTIL_CLAMP_MIN) as u64;
        attr.base.sched_priority = priority.try_into().context("negative FIFO priority")?;
        attr.min = 512;
        if unsafe {
            libc::syscall(libc::SYS_sched_setattr, 0, &attr, 0)
        } < 0
        {
            return Err(std::io::Error::last_os_error()).context("set compositor scheduling policy");
        }
        // Timer slack is per-thread. Configure it after the desktop workers
        // have started, on the thread which performs Direct's late pose read.
        if unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1_u64, 0_u64, 0_u64, 0_u64) } < 0 {
            return Err(std::io::Error::last_os_error()).context("set scan thread timer slack");
        }
        // The kernel clears timer slack on transition to FIFO. It can accept
        // PR_SET_TIMERSLACK while keeping this thread's effective slack at zero.
        let timer_slack_ns = unsafe {
            libc::prctl(libc::PR_GET_TIMERSLACK, 0_u64, 0_u64, 0_u64, 0_u64)
        };
        if timer_slack_ns < 0 {
            return Err(std::io::Error::last_os_error()).context("read scan thread timer slack");
        }
        eprintln!(
            "DIRECT_SCHED requested=FIFO granted=true priority={priority} timer_slack_requested_ns=1 timer_slack_ns={timer_slack_ns} tid={}",
            unsafe { libc::gettid() }
        );
    }
    Ok(())
}

fn run(o: Options, stats: Arc<vultra_gpu::ValidationStats>) -> Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&stop);
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
    if o.fifo.is_some() && unsafe { libc::prctl(libc::PR_CAP_AMBIENT, libc::PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) } < 0 {
        return Err(std::io::Error::last_os_error()).context("clear ambient capabilities before spawning workers");
    }
    let display = Display::open_with_atw(o.xcb, o.validation, stats, o.atw, o.ffr, o.fifo.is_some(), o.ar)?;
    let mut companion = vultra_backend_ar_dp::Companion::default();
    if o.ar {
        if !o.xcb {
            companion.attach(vultra_backend_ar_dp::ArDisplay::from_direct(&display)?)?;
        }
        eprintln!("AR_DISPLAY layout={} blend=additive theme=aether.jingtou",
            if display.mirrored() { "mirror" } else { "sbs" });
    }
    if let Some(dir) = &o.replay {
        display.attach_replay(dir)?;
    }
    if o.openxr {
        display.start_openxr_clients()?;
    }
    let mut host = if o.xcb && !o.atw {
        let window = display.xcb_window()?;
        let mut input = HostInput::attach(window)?;
        if o.ar {
            eprintln!("AR_WINDOW id={window} recenter=F12 back=Escape exit=F10");
            input.enable_glasses_keys();
        }
        Some(input)
    } else {
        None
    };
    let initial_sky = if o.clear_background || o.ar {
        Sky::Clear
    } else {
        Sky::Qingkong
    };
    let mut backend = Backend::new(
        display.clone(),
        o.panorama.as_deref(),
        o.camera.as_deref(),
        initial_sky,
        o.xcb || o.ar,
    )?;
    if o.replay_native_scenes && let Some(dir) = &o.replay {
        backend.measure_native_replay(dir.join("motion.trace"));
    }
    if let Some(root) = &o.aether_environments {
        for (sky, directory) in [
            (Sky::Qingkong, "qingkong"),
            (Sky::Liuxia, "liuxia"),
            (Sky::Xingye, "xingye"),
        ] {
            backend.load_panorama(sky, &root.join(directory).join("environment.json"))?;
        }
        if o.camera.is_some() {
            backend.load_passthrough_material(&root.join("lingtou/theme.json"))?;
        }
    }
    let feedback = backend.streams.discover_dmabuf()?;
    ensure!(
        o.xcb || feedback.is_some(),
        "direct KMS device has no verified DMA-BUF timeline formats"
    );
    let mut supported = vec![if o.ar { AetherPreset::Jingtou } else { AetherPreset::Qingkong }];
    for (sky, theme) in [
        (Sky::Liuxia, AetherPreset::Liuxia),
        (Sky::Xingye, AetherPreset::Xingye),
    ] {
        if backend.has_panorama(sky) {
            supported.push(theme);
        }
    }
    if o.camera.is_some() {
        supported.push(AetherPreset::Lingtou);
    }
    let capability = backend.capabilities();
    eprintln!(
        "DIRECT_CAPS tracking={:?} eye_fov={:.2}x{:.2}",
        capability.tracking_dof,
        capability.horizontal.as_degrees(),
        capability.vertical.as_degrees()
    );
    let host_fov = [
        capability.horizontal.as_degrees() as f32,
        capability.vertical.as_degrees() as f32,
    ];
    let half_fov = host_fov[0] * 0.5;
    if o.atw {
        return direct_scan::run(
            o,
            display,
            backend,
            feedback,
            supported,
            initial_sky,
            host_fov,
            stop,
        );
    }
    let mut d = desktop(&o, feedback, &supported)?;
    d.set_panel_field(host_fov)?;
    d.density = capability.desktop_density(display.info.eyes[0].viewport[2]);
    let mut profile = DisplayProfile::new(&backend, &display)?;
    profile.publish(&mut d, backend.display_period_ns);
    if let Some(output) = companion.display() {
        output.configure_layout(&mut d)?;
    } else {
        d.observe_view_bounds([-half_fov, half_fov])?;
    }
    if let Some(input) = &host {
        d.host_focus(input.captured())?;
    } else {
        d.set_xr_focus(true);
    }
    d.set_ui_anchor(Some([0.; 3]));
    let mut hid=(!o.xcb && o.replay.is_none()).then(host_input::bluetooth::Seat::open).transpose()?;
    let mut physical = physical_select::Seat::default();
    let mut devices = physical_select::Input::open(!o.xcb && o.replay.is_none() && !o.ar)?;
    let mut home = physical_select::Home::default();
    let mut last = Instant::now();
    let mut last_tracked = last;
    let mut geometry = Vec::new();
    let mut restore_serial = d.aether_restore_serial();
    set_scheduler(o.fifo)?;
    let result = (|| -> Result<()> {
        while !stop.load(Ordering::Relaxed) && o.frames.is_none_or(|end| backend.frames < end) {
            if o.ar && !o.xcb {
                ensure!(!companion.poll_disconnect()?, "AR display lease lost");
            }
            let now = Instant::now();
            let dt = now.duration_since(last).as_secs_f32();
            last = now;
            let recentered = !o.xcb && home.poll(&display, &mut backend)?;
            if recentered { physical.recenter(&mut d); }
            d.set_opaque_session(backend.opaque_session);
            if home.take_menu(backend.opaque_session) { d.toggle_immersive_menu()?; }
            d.tick()?;
            update_clients(&mut backend.streams, &mut d)?;
            let mut moved = d.animate(dt) || recentered;
            if let Some((pos, q)) = backend.last_head {
                last_tracked = now;
                d.observe_horizon_head(pos, q);
                d.observe_view_bounds([-half_fov, half_fov])?;
                moved |= d.update_head(pos, q, dt);
            } else {
                ensure!(!o.ar || now.duration_since(last_tracked).as_secs() < 2,
                    "AR orientation tracking unavailable for two seconds");
                d.invalidate_horizon_head();
            }
            if let Some(hid)=&mut hid {hid.poll(&mut d,backend.last_head)?;}
            let mut rays = [None; 2];
            if let Some(host) = &mut host {
                host.poll(&mut d, backend.last_head, host_fov)?;
                match host.take_shortcut() {
                    Some(host_input::GlassesKey::Exit) => break,
                    Some(host_input::GlassesKey::Recenter) => {
                        if display.recenter() {
                            backend.invalidate_scene()?;
                            backend.last_head = None;
                            physical.recenter(&mut d);
                            eprintln!("AR_RECENTER yaw");
                            moved = true;
                        } else {
                            eprintln!("AR recenter requires a recent tracked horizontal gaze");
                        }
                    }
                    None => {}
                }
            } else {
                let at = vultra_compositor::timeline::now() as u64;
                let samples = devices.poll(&display, &mut backend, at)?;
                rays = samples.rays();
                physical.poll_samples(&mut d, at, samples, |(hand, amplitude, ms)| {
                    display.haptic(hand, amplitude, ms);
                })?;
            }
            let changed = d
                .panels(xr_shell_raster::rasterize, false)?
                .map(|(_, layout)| layout);
            if moved || changed == Some(true) {
                geometry = d.panel_poses();
            }
            let scene_len = geometry.len();
            if let Some(reticle) = host
                .as_ref()
                .zip(backend.last_head)
                .and_then(|(input, pose)| input.reticle(&d, pose))
            {
                geometry.push(reticle);
            }
            if let Some(cursor)=hid.as_ref().zip(backend.last_head).and_then(|(s,p)|s.reticle(&d,p)){geometry.push(cursor);}
            let (sky, generated) = match d.aether_theme() {
                Some(AetherTheme::Generated { block, .. }) => (Sky::Clear, Some(*block)),
                Some(AetherTheme::Official { id }) => (
                    match id {
                        AetherPreset::Qingkong => Sky::Qingkong,
                        AetherPreset::Liuxia => Sky::Liuxia,
                        AetherPreset::Xingye => Sky::Xingye,
                        AetherPreset::Lingtou => Sky::Lingtou,
                        AetherPreset::Jingtou => Sky::Clear,
                    },
                    None,
                ),
                None => (initial_sky, None),
            };
            if let Some(session) = d.exit_session.take() { display.exit_session(session)?; }
            backend.overlay_session = d.overlay_session();
            let scene = Scene {
                surfaces: &geometry,
                updated_panels: changed.map(|_| d.prepared_panels()),
                theme: sky,
                panorama_visible: backend.has_panorama(sky),
                companion: d.companion_scene(),
            };
            let current_restore_serial = d.aether_restore_serial();
            if restore_serial != current_restore_serial {
                backend.restore_aether(&scene, generated);
                restore_serial = current_restore_serial;
            }
            backend.controller_visuals = d.controller_visuals;
            backend.controller_hits = std::array::from_fn(|i| {
                let ray = rays[i]?;
                d.ray_feedback(ray.origin, ray.direction, ["controller_ray:left","controller_ray:right"][i])
            });
            backend.prepare_scan(d.focus_quad_window(), true, backend.frames);
            if let Some(block) = generated {
                backend.present_with_aether(&scene, block)?;
            } else {
                backend.present(&scene)?;
            }
            profile.publish(&mut d, backend.display_period_ns);
            if let Some(dim) = backend.dim_environment { d.set_passthrough_dim(dim); }
            if backend.aether_settled() { d.finish_aether_transition(d.aether_revision()); }
            d.observe_cognitive_avatar(backend.last_companion());
            geometry.truncate(scene_len);
        }
        Ok(())
    })();
    drop(host);
    let focus = if o.xcb { d.host_focus(false) } else { Ok(()) };
    let drained = backend.finish();
    if let Err(e) = &drained {
        eprintln!("DIRECT_DRAIN_ERROR {e:#}");
    }
    result.and(focus).and(drained)
}
fn main() -> Result<()> {
    let options = Options::parse()?;
    let stats = Arc::new(vultra_gpu::ValidationStats::default());
    let validation = options.validation;
    let result = run(options, Arc::clone(&stats));
    let errors = stats.errors.load(Ordering::Relaxed);
    let warnings = stats.warnings.load(Ordering::Relaxed);
    if validation {
        eprintln!("DIRECT_VALIDATION errors={errors} warnings={warnings}");
    }
    result?;
    ensure!(
        errors == 0 && warnings == 0,
        "direct display validation failed"
    );
    Ok(())
}

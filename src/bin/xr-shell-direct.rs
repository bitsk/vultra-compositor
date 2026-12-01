// SPDX-License-Identifier: GPL-3.0-or-later
mod host_input;

use host_input::HostInput;
use vultra_backend_direct::{Backend, Display};
use vultra_compositor::renderer::DmabufStream;

use anyhow::{Context, Result, bail, ensure};
use hyperspace_scene::backend::{CompositorBackend, Scene, Sky};
use hyperspace_wm::desktop::Desktop;
use std::{
    fs,
    io::ErrorKind,
    os::unix::net::UnixDatagram,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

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
    validation: bool,
    openxr: bool,
    frames: Option<u64>,
    control: Option<PathBuf>,
    fifo: Option<i32>,
    single_window: bool,
    clear_background: bool,
    panorama: Option<PathBuf>,
    camera: Option<PathBuf>,
}
impl Options {
    fn parse() -> Result<Self> {
        let mut args = std::env::args().skip(1);
        let mut desktop = None;
        let mut xcb = false;
        let mut validation = false;
        let mut openxr = false;
        let mut frames = None;
        let mut control = None;
        let mut fifo = None;
        let mut single_window = false;
        let mut clear_background = false;
        let mut panorama = None;
        let mut camera = None;
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .with_context(|| format!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--desktop-socket" => desktop = Some(value()?.into()),
                "--target" => {
                    xcb = match value()?.as_str() {
                        "xcb" => true,
                        "kms" => false,
                        other => bail!("unknown display target {other}"),
                    }
                }
                "--validation" => validation = true,
                "--openxr-clients" => openxr = true,
                "--frames" => {
                    let n = value()?.parse()?;
                    ensure!(n > 0, "frame limit must be positive");
                    frames = Some(n);
                }
                "--theme-control" => control = Some(value()?.into()),
                "--fifo-priority" => fifo = Some(value()?.parse()?),
                "--single-window" => single_window = true,
                "--clear-background" => clear_background = true,
                "--qsp1-config" => camera = Some(value()?.into()),
                "--panorama" => panorama = Some(value()?.into()),
                _ => bail!("unknown argument {arg}"),
            }
        }
        Ok(Self {
            desktop: desktop.context("--desktop-socket is required")?,
            xcb,
            validation,
            openxr,
            frames,
            control,
            fifo,
            single_window,
            clear_background,
            panorama,
            camera,
        })
    }
}

struct Themes {
    socket: UnixDatagram,
    path: PathBuf,
}
impl Themes {
    fn bind(path: PathBuf) -> Result<Self> {
        let socket = UnixDatagram::bind(&path).context("bind theme control socket")?;
        let this = Self { socket, path };
        this.socket.set_nonblocking(true)?;
        Ok(this)
    }
    fn poll(
        &self,
        sky: &mut Sky,
        panorama_visible: &mut bool,
        panorama_loaded: bool,
        camera_loaded: bool,
    ) -> Result<()> {
        let mut buf = [0; 32];
        loop {
            match self.socket.recv(&mut buf) {
                Ok(n) => {
                    let message = std::str::from_utf8(&buf[..n])?.trim();
                    if message == "panorama" {
                        ensure!(
                            panorama_loaded,
                            "panorama requested without a loaded manifest"
                        );
                        *panorama_visible = true;
                        continue;
                    }
                    *panorama_visible = false;
                    *sky = match message {
                        "qingkong" => Sky::Qingkong,
                        "liuxia" => Sky::Liuxia,
                        "xingye" => Sky::Xingye,
                        "lingtou" => {
                            ensure!(camera_loaded, "lingtou requires a configured QSP1 camera");
                            Sky::Lingtou
                        }
                        name => bail!("unknown Aether theme {name}"),
                    };
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
                Err(e) => return Err(e.into()),
            }
        }
    }
}
impl Drop for Themes {
    fn drop(&mut self) {
        if let Err(e) = fs::remove_file(&self.path) {
            eprintln!("remove theme socket: {e}");
        }
    }
}

fn run(o: Options, stats: Arc<vultra_gpu::ValidationStats>) -> Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&stop);
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
    let display = Display::open(o.xcb, o.validation, stats)?;
    if o.openxr {
        display.start_openxr_clients()?;
    }
    let mut host = if o.xcb {
        Some(HostInput::attach(display.xcb_window()?)?)
    } else {
        None
    };
    let mut selected = if o.clear_background {
        Sky::Clear
    } else {
        Sky::Qingkong
    };
    let mut backend = Backend::new(
        display,
        o.panorama.as_deref(),
        o.camera.as_deref(),
        selected,
        host.is_some(),
    )?;
    let feedback = backend.streams.discover_dmabuf()?;
    ensure!(
        o.xcb || feedback.is_some(),
        "direct KMS device has no verified DMA-BUF timeline formats"
    );
    // Binding the component socket advertises that clients can handshake immediately.
    let mut d = Desktop::new(&o.desktop, false)?;
    d.single_window_trial = o.single_window;
    d.use_direct_shell_panels();
    d.set_dmabuf_feedback(feedback);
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
    if let Some(input) = &host {
        d.host_focus(input.captured())?;
    } else {
        d.set_xr_focus(true);
    }
    d.set_ui_anchor(Some([0.; 3]));
    let themes = o.control.map(Themes::bind).transpose()?;
    let mut panorama_visible = o.panorama.is_some();
    let mut last = Instant::now();
    let mut geometry = Vec::new();
    // Drivers and signal handling start on normal scheduling. Reset-on-fork also
    // keeps any workers created during rendering out of the real-time class.
    if let Some(priority) = o.fifo {
        let param = libc::sched_param {
            sched_priority: priority,
        };
        if unsafe {
            libc::sched_setscheduler(0, libc::SCHED_FIFO | libc::SCHED_RESET_ON_FORK, &param)
        } < 0
        {
            let e = std::io::Error::last_os_error();
            if e.kind() != ErrorKind::PermissionDenied {
                return Err(e).context("set compositor scheduling policy");
            }
            eprintln!("DIRECT_SCHED requested=FIFO granted=false reason={e}");
        } else {
            eprintln!(
                "DIRECT_SCHED requested=FIFO granted=true priority={priority} tid={}",
                unsafe { libc::gettid() }
            );
        }
    }
    let result = (|| -> Result<()> {
        while !stop.load(Ordering::Relaxed) && o.frames.is_none_or(|end| backend.frames < end) {
            let now = Instant::now();
            let dt = now.duration_since(last).as_secs_f32();
            last = now;
            d.tick()?;
            update_clients(&mut backend.streams, &mut d)?;
            if let Some(themes) = &themes {
                themes.poll(
                    &mut selected,
                    &mut panorama_visible,
                    o.panorama.is_some(),
                    o.camera.is_some(),
                )?;
            }
            let mut moved = d.animate(dt);
            if let Some((pos, q)) = backend.last_head {
                d.observe_horizon_head(pos, q);
                moved |= d.update_head(pos, q, dt);
            } else {
                d.invalidate_horizon_head();
            }
            if let Some(host) = &mut host {
                host.poll(&mut d, backend.last_head, host_fov)?;
            }
            let changed = d
                .panels(xr_shell_raster::rasterize, false)?
                .map(|(_, layout)| layout);
            if moved || changed == Some(true) {
                geometry = d.panel_poses();
            }
            let scene_len = geometry.len();
            if let Some(reticle) = host.as_ref().zip(backend.last_head)
                .and_then(|(input, pose)| input.reticle(&d, pose))
            {
                geometry.push(reticle);
            }
            backend.present(&Scene {
                surfaces: &geometry,
                updated_panels: changed.map(|_| d.prepared_panels()),
                theme: selected,
                panorama_visible,
            })?;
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

// SPDX-License-Identifier: GPL-3.0-or-later
//! Native KMS has no X seat to forward Bluetooth HID events. Only udev-tagged
//! keyboards and mice on BUS_BLUETOOTH enter the focused desktop input path.
use super::*;
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{self, ErrorKind},
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    time::{Duration, Instant},
};

enum Event {
    Input(PathBuf, u16, u16, i32),
    Removed(PathBuf),
}
struct Device {
    fd: File,
    dropped: bool,
}

fn endpoint(sys: &Path) -> io::Result<bool> {
    if fs::read_to_string(sys.join("device/id/bustype"))?.trim() != "0005" {
        return Ok(false);
    }
    let dev = fs::read_to_string(sys.join("dev"))?;
    let properties = fs::read_to_string(format!("/run/udev/data/c{}", dev.trim()))?;
    Ok(properties
        .lines()
        .any(|line| matches!(line, "E:ID_INPUT_MOUSE=1" | "E:ID_INPUT_KEYBOARD=1")))
}

fn discover(devices: &mut BTreeMap<PathBuf, Device>) -> io::Result<()> {
    for entry in fs::read_dir("/sys/class/input")? {
        let entry = entry?;
        if !entry.file_name().as_encoded_bytes().starts_with(b"event") {
            continue;
        }
        let path = Path::new("/dev/input").join(entry.file_name());
        if devices.contains_key(&path) {
            continue;
        }
        match endpoint(&entry.path()) {
            Ok(false) => continue,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
            Ok(true) => {}
        }
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(&path)
        {
            Ok(fd) => {
                devices.insert(path, Device { fd, dropped: false });
            }
            Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_events(tx: &SyncSender<Event>, path: &Path, device: &mut Device) -> io::Result<()> {
    let mut batch = [unsafe { std::mem::zeroed::<libc::input_event>() }; 32];
    let len = unsafe {
        libc::read(
            device.fd.as_raw_fd(),
            batch.as_mut_ptr().cast(),
            size_of_val(&batch),
        )
    };
    if len < 0 {
        return Err(io::Error::last_os_error());
    }
    if len == 0 || len as usize % size_of::<libc::input_event>() != 0 {
        return Err(io::Error::from(ErrorKind::UnexpectedEof));
    }
    for e in &batch[..len as usize / size_of::<libc::input_event>()] {
        let msg = match (e.type_, e.code) {
            (0, 3) => {
                device.dropped = true;
                Event::Removed(path.to_owned())
            }
            (0, 0) => {
                device.dropped = false;
                continue;
            }
            (1 | 2, _) if !device.dropped => {
                Event::Input(path.to_owned(), e.type_, e.code, e.value)
            }
            _ => continue,
        };
        tx.send(msg)
            .map_err(|_| io::Error::from(ErrorKind::BrokenPipe))?;
    }
    Ok(())
}

fn monitor(tx: SyncSender<Event>, stop: Arc<AtomicBool>) -> io::Result<()> {
    let mut devices = BTreeMap::new();
    let mut next = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        if Instant::now() >= next {
            discover(&mut devices)?;
            next = Instant::now() + Duration::from_secs(2);
        }
        let mut fds: Vec<_> = devices
            .values()
            .map(|d| libc::pollfd {
                fd: d.fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        let count = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as _, 500) };
        if count < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        let mut dead = Vec::new();
        for ((path, device), ready) in devices.iter_mut().zip(fds) {
            if ready.revents == 0 {
                continue;
            }
            if ready.revents & libc::POLLIN != 0 {
                match read_events(&tx, path, device) {
                    Ok(()) => continue,
                    Err(e)
                        if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) =>
                    {
                        continue;
                    }
                    Err(e)
                        if e.raw_os_error() != Some(libc::ENODEV)
                            && e.kind() != ErrorKind::UnexpectedEof =>
                    {
                        return Err(e);
                    }
                    _ => {}
                }
            }
            tx.send(Event::Removed(path.clone()))
                .map_err(|_| io::Error::from(ErrorKind::BrokenPipe))?;
            dead.push(path.clone());
        }
        for path in dead {
            devices.remove(&path);
        }
    }
    Ok(())
}

pub struct Seat {
    input: Receiver<Event>,
    stop: Arc<AtomicBool>,
    held: BTreeMap<PathBuf, BTreeSet<u16>>,
    angles: [f32; 2],
    button: Option<(PathBuf, u32)>,
    mouse: bool,
}
impl Seat {
    pub fn open() -> io::Result<Self> {
        let (tx, input) = mpsc::sync_channel(256);
        let stop = Arc::new(AtomicBool::new(false));
        let quit = stop.clone();
        std::thread::Builder::new()
            .name("xr-bluetooth-hid".into())
            .spawn(move || {
                if let Err(e) = monitor(tx, quit.clone())
                    && !quit.load(Ordering::Relaxed)
                {
                    eprintln!("Bluetooth HID monitor: {e}");
                }
            })?;
        Ok(Self {
            input,
            stop,
            held: BTreeMap::new(),
            angles: [0.; 2],
            button: None,
            mouse: false,
        })
    }
    pub fn poll(&mut self, d: &mut Desktop, pose: Option<([f32; 3], [f32; 4])>) -> Result<()> {
        for event in self.input.try_iter().take(256) {
            let (path, kind, code, v) = match event {
                Event::Input(p, k, c, v) => (p, k, c, v),
                Event::Removed(path) => {
                    for code in self.held.remove(&path).into_iter().flatten() {
                        if !self.held.values().any(|keys| keys.contains(&code)) {
                            d.host_key(u32::from(code), false)?;
                        }
                    }
                    if self.button.as_ref().is_some_and(|(p, _)| p == &path) {
                        d.cancel_pointer(SOURCE, "Bluetooth mouse removed");
                        self.button = None;
                    }
                    continue;
                }
            };
            if kind == 1 && (code < 256 || code >= 352) {
                if v == 2 {
                    continue;
                }
                let before = self.held.values().any(|keys| keys.contains(&code));
                let keys = self.held.entry(path).or_default();
                if v == 1 {
                    keys.insert(code);
                } else {
                    keys.remove(&code);
                }
                let after = self.held.values().any(|keys| keys.contains(&code));
                if before != after {
                    d.host_key(u32::from(code), after)?;
                }
                continue;
            }
            let Some((origin, q)) = pose else {
                continue;
            };
            if kind == 2 && code <= 1 {
                self.angles[usize::from(code)] -= v as f32 * 0.09;
                self.angles[0] = (self.angles[0] + 180.).rem_euclid(360.) - 180.;
                self.angles[1] = self.angles[1].clamp(-85., 85.);
            }
            let direction = sub(
                horizon_spawn(origin, q, self.angles[0], self.angles[1], 1.),
                origin,
            );
            match (kind, code) {
                (2, 0 | 1) => {
                    self.mouse = true;
                    if let Some((_, button)) = &self.button {
                        d.ray_button(origin, direction, "drag", SOURCE, *button)?;
                    } else {
                        d.ray(origin, direction, "hover", SOURCE)?;
                    }
                }
                (1, 272..=274) => {
                    let b = u32::from(code);
                    if v == 1 && self.button.is_none() {
                        d.ray_button(origin, direction, "press", SOURCE, b)?;
                        self.button = Some((path, b));
                    } else if v == 0 && self.button.as_ref() == Some(&(path, b)) {
                        d.ray_button(origin, direction, "release", SOURCE, b)?;
                        self.button = None;
                    }
                }
                (2, 6 | 8) => {
                    let delta = if code == 8 {
                        [0., -48. * v as f32]
                    } else {
                        [48. * v as f32, 0.]
                    };
                    d.controller_scroll_at(SOURCE, origin, direction, delta)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
    pub fn reticle(&self, d: &Desktop, (o, q): ([f32; 3], [f32; 4])) -> Option<Geometry> {
        (self.mouse && d.host_pointer_visible()).then(|| {
            pointer_geometry(
                d,
                o,
                sub(horizon_spawn(o, q, self.angles[0], self.angles[1], 1.), o),
            )
        })
    }
}
impl Drop for Seat {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
#[path = "bluetooth_test.rs"]
mod tests;

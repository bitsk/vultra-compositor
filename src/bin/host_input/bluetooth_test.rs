// SPDX-License-Identifier: GPL-3.0-or-later
use super::*;
use std::{
    io::Write,
    os::{fd::OwnedFd, unix::net::UnixStream},
};

/// The caller runs xr-window-server and a Wayland client in a private runtime.
/// The client creates the acknowledgement only after receiving both input types.
#[test]
#[ignore = "requires a private Wayland server and a focused input test client"]
fn bluetooth_seat_reaches_wayland_client() -> Result<()> {
    let runtime = PathBuf::from(std::env::var("XR_HID_TEST_RUNTIME")?);
    let mut desktop = Desktop::new(&runtime.join("scene.sock"), false)?;
    let eye = [0., 1.6, 0.];
    let orientation = [0., 0., 0., 1.];
    desktop.set_xr_focus(true);
    desktop.set_ui_anchor(Some([0.; 3]));
    desktop.observe_horizon_head(eye, orientation);
    desktop.observe_view_bounds([-50., 50.])?;
    let (tx, input) = mpsc::sync_channel(32);
    let mut seat = Seat {
        input,
        stop: Arc::new(AtomicBool::new(false)),
        held: BTreeMap::new(),
        angles: [0.; 2],
        button: None,
        mouse: false,
    };
    let (rx, mut writer) = UnixStream::pair()?;
    let mut reader = Device {
        fd: File::from(OwnedFd::from(rx)),
        dropped: false,
    };
    let mut emit = |kind, code, value| -> io::Result<()> {
        let mut event: libc::input_event = unsafe { std::mem::zeroed() };
        event.type_ = kind;
        event.code = code;
        event.value = value;
        let bytes =
            unsafe { std::slice::from_raw_parts((&raw const event).cast(), size_of_val(&event)) };
        writer.write_all(bytes)?;
        read_events(&tx, Path::new("fixture"), &mut reader)
    };
    let start = Instant::now();
    let mut mapped = None;
    let mut clicked = None;
    let mut typed = false;
    let dialog = std::env::var_os("XR_HID_TEST_DIALOG").is_some();
    let mut returned = false;
    let mut owner = None;
    while start.elapsed() < Duration::from_secs(20) {
        desktop.tick()?;
        desktop.observe_horizon_head(eye, orientation);
        desktop.animate(0.005);
        if let Some(t) = clicked {
            if !typed && Instant::now().duration_since(t) > Duration::from_millis(400) {
                emit(1, 30, 1)?;
                emit(1, 30, 0)?;
                typed = true;
            }
        } else {
            let snapshot = desktop.snapshot();
            let Some(target) = snapshot["windows"].as_array().unwrap().iter().find(|w| {
                w["mapped"] == true
                    && w["focused"] == true
                    && snapshot["focus_applied"] == true
                    && (!dialog || w["parent_surface_id"].is_string())
            }) else {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            };
            if dialog {
                ensure!(
                    target["window_controls"] == false,
                    "dialog has independent controls"
                );
                owner = target["parent_surface_id"].as_str().map(str::to_owned);
            }
            let pos = target["position_m"].as_array().unwrap();
            if mapped.get_or_insert_with(Instant::now).elapsed() < Duration::from_millis(800) {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            let v = [0, 1, 2].map(|i| pos[i].as_f64().unwrap() as f32 - eye[i]);
            let yaw = (-v[0]).atan2(-v[2]).to_degrees();
            let pitch = v[1].atan2(v[0].hypot(v[2])).to_degrees();
            for (axis, angle) in [(0, yaw), (1, pitch)] {
                emit(2, axis, (-angle / 0.09).round() as i32)?;
            }
            emit(1, 272, 1)?;
            emit(1, 272, 0)?;
            clicked = Some(Instant::now());
        }
        seat.poll(&mut desktop, Some((eye, orientation)))?;
        if dialog && !returned && runtime.join("dialog-input").is_file() {
            ensure!(typed, "unexpected dialog input");
            emit(1, 1, 1)?;
            emit(1, 1, 0)?;
            returned = true;
        }
        if runtime.join("input-received").is_file() {
            if dialog {
                let snapshot = desktop.snapshot();
                if !returned
                    || snapshot["focus_applied"] != true
                    || !snapshot["windows"].as_array().unwrap().iter().any(|w| {
                        w["focused"] == true && w["surface_id"].as_str() == owner.as_deref()
                    })
                {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
            }
            ensure!(
                clicked.is_some() && typed,
                "unexpected client acknowledgement"
            );
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    bail!(
        "Wayland client timed out (clicked={}, typed={typed}, returned={returned}, owner={owner:?})",
        clicked.is_some()
    )
}

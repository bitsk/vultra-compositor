// SPDX-License-Identifier: GPL-3.0-or-later
//! Input owned by the explicitly selected XCB compositor window.
pub mod bluetooth;
use anyhow::{Result, bail, ensure};
use hyperspace_scene::{
    Geometry, SurfaceSource,
    spatial::{Frame, add, horizon_spawn, scale, sub, user_facing},
};
use hyperspace_wm::desktop::{Desktop, HOST_POINTER_SOURCE as SOURCE};
use std::collections::BTreeMap;
use x11rb::{
    CURRENT_TIME,
    connection::Connection,
    protocol::{Event, xinput, xkb, xproto::*},
    rust_connection::RustConnection,
};

pub enum GlassesKey {
    Recenter,
    Exit,
}

pub struct HostInput {
    connection: RustConnection,
    window: Window,
    root: Window,
    cursor: Cursor,
    extent: [u16; 2],
    captured: bool,
    enabled: bool,
    relative_axes: BTreeMap<u16, [bool; 2]>,
    keys: [u8; 32],
    button: Option<u32>,
    angles: [f32; 2],
    glasses: bool,
    shortcut: Option<GlassesKey>,
}

impl HostInput {
    pub fn attach(window: Window) -> Result<Self> {
        let (connection, _) = x11rb::connect(None)?;
        Self::attach_on(connection, window)
    }

    pub fn companion() -> Result<Self> {
        use x11rb::wrapper::ConnectionExt as _;
        let (connection, screen) = x11rb::connect(None)?;
        let root = connection.setup().roots[screen].root;
        let window = connection.generate_id()?;
        connection
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                window,
                root,
                0,
                0,
                480,
                160,
                0,
                WindowClass::INPUT_OUTPUT,
                x11rb::COPY_FROM_PARENT,
                &CreateWindowAux::new(),
            )?
            .check()?;
        connection
            .change_property8(
                PropMode::REPLACE,
                window,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                b"Lumen - spatial keyboard and pointer",
            )?
            .check()?;
        let user_time = connection
            .intern_atom(false, b"_NET_WM_USER_TIME")?
            .reply()?
            .atom;
        connection
            .change_property32(
                PropMode::REPLACE,
                window,
                user_time,
                AtomEnum::CARDINAL,
                &[0],
            )?
            .check()?;
        let mut input = Self::attach_on(connection, window)?;
        input.enabled = false;
        Ok(input)
    }

    pub fn enable_companion(&mut self, enabled: bool, desktop: &mut Desktop) -> Result<()> {
        if enabled != self.enabled {
            self.enabled = enabled;
            if enabled {
                self.connection.map_window(self.window)?.check()?;
            } else {
                if self.captured {
                    self.release(desktop)?;
                }
                self.connection.unmap_window(self.window)?.check()?;
            }
        }
        Ok(())
    }

    fn attach_on(connection: RustConnection, window: Window) -> Result<Self> {
        let geometry = connection.get_geometry(window)?.reply()?;
        let input = xinput::xi_query_version(&connection, 2, 1)?.reply()?;
        ensure!(
            (input.major_version, input.minor_version) >= (2, 1),
            "host pointer requires XInput 2.1"
        );
        ensure!(
            xkb::use_extension(&connection, 1, 0)?.reply()?.supported,
            "host keyboard requires XKB"
        );
        let repeat = xkb::PerClientFlag::DETECTABLE_AUTO_REPEAT;
        let controls = xkb::BoolCtrl::default();
        let kbd = u16::from(xkb::ID::USE_CORE_KBD);
        let flags = xkb::per_client_flags(
            &connection,
            kbd,
            repeat,
            repeat,
            controls,
            controls,
            controls,
        )?
        .reply()?;
        ensure!(
            flags.value.contains(repeat),
            "host keyboard requires detectable auto-repeat"
        );

        let events = EventMask::FOCUS_CHANGE
            | EventMask::STRUCTURE_NOTIFY
            | EventMask::KEY_PRESS
            | EventMask::KEY_RELEASE;
        connection
            .change_window_attributes(window, &ChangeWindowAttributesAux::new().event_mask(events))?
            .check()?;
        let cursor = connection.generate_id()?;
        let bitmap = connection.generate_id()?;
        let gc = connection.generate_id()?;
        connection.create_pixmap(1, bitmap, window, 1, 1)?.check()?;
        connection
            .create_gc(gc, bitmap, &CreateGCAux::new().foreground(0))?
            .check()?;
        connection
            .poly_fill_rectangle(
                bitmap,
                gc,
                &[Rectangle {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                }],
            )?
            .check()?;
        connection
            .create_cursor(cursor, bitmap, bitmap, 0, 0, 0, 0, 0, 0, 0, 0)?
            .check()?;
        connection.free_gc(gc)?.check()?;
        connection.free_pixmap(bitmap)?.check()?;

        let mut input = Self {
            connection,
            window,
            root: geometry.root,
            cursor,
            extent: [geometry.width, geometry.height],
            captured: false,
            enabled: true,
            relative_axes: BTreeMap::new(),
            keys: [0; 32],
            button: None,
            angles: [0.; 2],
            glasses: false,
            shortcut: None,
        };
        if input.connection.get_input_focus()?.reply()?.focus == window {
            input.capture()?;
        }
        Ok(input)
    }

    pub fn captured(&self) -> bool {
        self.captured
    }

    pub fn enable_glasses_keys(&mut self) {
        self.glasses = true;
    }

    pub fn take_shortcut(&mut self) -> Option<GlassesKey> {
        self.shortcut.take()
    }

    fn select_relative_motion(&self, enabled: bool) -> Result<()> {
        let masks = [
            xinput::EventMask {
                deviceid: u16::from(xinput::Device::ALL_MASTER),
                mask: if enabled {
                    vec![xinput::XIEventMask::RAW_MOTION]
                } else {
                    Vec::new()
                },
            },
            xinput::EventMask {
                deviceid: u16::from(xinput::Device::ALL),
                mask: if enabled {
                    vec![xinput::XIEventMask::HIERARCHY]
                } else {
                    Vec::new()
                },
            },
        ];
        xinput::xi_select_events(&self.connection, self.root, &masks)?.check()?;
        Ok(())
    }

    fn refresh_devices(&mut self) -> Result<()> {
        self.relative_axes.clear();
        for device in xinput::xi_query_device(&self.connection, u16::from(xinput::Device::ALL))?
            .reply()?
            .infos
        {
            let mut axes = [false; 2];
            for class in device.classes {
                if let xinput::DeviceClassData::Valuator(axis) = class.data {
                    if axis.mode == xinput::ValuatorMode::RELATIVE && axis.number < 2 {
                        axes[axis.number as usize] = true;
                    }
                }
            }
            if axes[0] || axes[1] {
                self.relative_axes.insert(device.deviceid, axes);
            }
        }
        Ok(())
    }

    fn capture(&mut self) -> Result<()> {
        self.refresh_devices()?;
        let result = self
            .connection
            .grab_pointer(
                false,
                self.window,
                EventMask::BUTTON_PRESS | EventMask::BUTTON_RELEASE,
                GrabMode::ASYNC,
                GrabMode::ASYNC,
                self.window,
                self.cursor,
                CURRENT_TIME,
            )?
            .reply()?;
        ensure!(
            result.status == GrabStatus::SUCCESS,
            "host pointer grab failed: {:?}",
            result.status
        );
        self.select_relative_motion(true)?;
        self.keys = self.connection.query_keymap()?.reply()?.keys;
        self.angles = [0.; 2];
        self.captured = true;
        Ok(())
    }

    fn release(&mut self, desktop: &mut Desktop) -> Result<()> {
        self.connection.ungrab_pointer(CURRENT_TIME)?.check()?;
        self.select_relative_motion(false)?;
        self.button = None;
        self.keys = [0; 32];
        self.captured = false;
        desktop.host_focus(false)
    }

    fn ray(&self, origin: [f32; 3], orientation: [f32; 4]) -> [f32; 3] {
        sub(
            horizon_spawn(origin, orientation, self.angles[0], self.angles[1], 1.),
            origin,
        )
    }

    /// Host clicks and drag events reuse the same spatial pick and capture as controllers.
    pub fn poll(
        &mut self,
        desktop: &mut Desktop,
        pose: Option<([f32; 3], [f32; 4])>,
        fov: [f32; 2],
    ) -> Result<()> {
        while let Some(event) = self.connection.poll_for_event()? {
            match event {
                Event::FocusIn(e)
                    if e.event == self.window
                        && self.enabled
                        && !self.captured
                        && matches!(e.mode, NotifyMode::NORMAL | NotifyMode::WHILE_GRABBED) =>
                {
                    self.capture()?;
                    desktop.host_focus(true)?;
                }
                Event::FocusOut(e)
                    if e.event == self.window
                        && self.captured
                        && matches!(e.mode, NotifyMode::NORMAL | NotifyMode::WHILE_GRABBED) =>
                {
                    self.release(desktop)?;
                }
                Event::UnmapNotify(e) if e.window == self.window && self.captured => {
                    self.release(desktop)?;
                }
                Event::DestroyNotify(e) if e.window == self.window => {
                    bail!("host compositor window was destroyed");
                }
                Event::ConfigureNotify(e) if e.window == self.window => {
                    self.extent = [e.width, e.height];
                }
                Event::XinputHierarchy(_) if self.captured => {
                    self.refresh_devices()?;
                }
                Event::XinputRawMotion(e) if self.captured => {
                    let Some(axes) = self.relative_axes.get(&e.sourceid) else {
                        continue;
                    };
                    let Some((origin, orientation)) = pose else {
                        continue;
                    };
                    let Some(mask) = e.valuator_mask.first() else {
                        continue;
                    };
                    let mut values = e.axisvalues_raw.into_iter();
                    let mut moved = false;
                    for (axis, relative) in axes.iter().copied().enumerate() {
                        if mask & (1 << axis) == 0 {
                            continue;
                        }
                        let value = values.next().expect("decoded relative valuator");
                        if relative {
                            let delta =
                                value.integral as f32 + value.frac as f32 * (1. / 4294967296.);
                            self.angles[axis] -= delta * fov[axis] / f32::from(self.extent[axis]);
                            moved |= delta != 0.;
                        }
                    }
                    if moved {
                        self.angles[0] = (self.angles[0] + 180.).rem_euclid(360.) - 180.;
                        self.angles[1] = self.angles[1].clamp(-85., 85.);
                        let direction = self.ray(origin, orientation);
                        if let Some(button) = self.button {
                            desktop.ray_button(origin, direction, "drag", SOURCE, button)?;
                        } else {
                            desktop.ray(origin, direction, "hover", SOURCE)?;
                        }
                    }
                }
                Event::KeyPress(e) if e.event == self.window && self.captured => {
                    self.key(desktop, e.detail, true)?;
                }
                Event::KeyRelease(e) if e.event == self.window && self.captured => {
                    self.key(desktop, e.detail, false)?;
                }
                Event::ButtonPress(e) if e.event == self.window && self.captured => {
                    let Some((origin, orientation)) = pose else {
                        continue;
                    };
                    let direction = self.ray(origin, orientation);
                    if let Some(button) = linux_button(e.detail) {
                        if self.button.is_none() {
                            desktop.ray_button(origin, direction, "press", SOURCE, button)?;
                            self.button = Some(button);
                        }
                    } else {
                        let delta = match e.detail {
                            4 => [0., -48.],
                            5 => [0., 48.],
                            6 => [-48., 0.],
                            7 => [48., 0.],
                            _ => continue,
                        };
                        desktop.controller_scroll_at(SOURCE, origin, direction, delta)?;
                    }
                }
                Event::ButtonRelease(e) if e.event == self.window && self.captured => {
                    if let Some(button) = linux_button(e.detail) {
                        if self.button == Some(button) {
                            self.button = None;
                            if let Some((origin, orientation)) = pose {
                                desktop.ray_button(
                                    origin,
                                    self.ray(origin, orientation),
                                    "release",
                                    SOURCE,
                                    button,
                                )?;
                            } else {
                                desktop.cancel_pointer(
                                    SOURCE,
                                    "host pointer released without a tracked ray",
                                );
                            }
                        }
                    }
                }
                Event::Error(e) => bail!("host window X11 error: {e:?}"),
                _ => {}
            }
        }
        Ok(())
    }

    fn key(&mut self, desktop: &mut Desktop, code: u8, pressed: bool) -> Result<()> {
        let Some(evdev) = code.checked_sub(8) else {
            return Ok(());
        };
        let bits = &mut self.keys[usize::from(code / 8)];
        let mask = 1 << (code % 8);
        if (*bits & mask != 0) == pressed {
            return Ok(());
        }
        *bits ^= mask;
        if self.glasses && matches!(evdev, 68 | 88) {
            if pressed {
                if evdev == 68 {
                    self.shortcut = Some(GlassesKey::Exit);
                } else if self.shortcut.is_none() {
                    self.angles = [0.; 2];
                    desktop.cancel_pointer(SOURCE, "desktop recentered");
                    self.button = None;
                    self.shortcut = Some(GlassesKey::Recenter);
                }
            }
            return Ok(());
        }
        desktop.host_key(u32::from(evdev), pressed)
    }

    pub fn reticle(
        &self,
        desktop: &Desktop,
        (origin, orientation): ([f32; 3], [f32; 4]),
    ) -> Option<Geometry> {
        if !self.captured || !desktop.host_pointer_visible() {
            return None;
        }
        let direction = self.ray(origin, orientation);
        Some(pointer_geometry(desktop,origin,direction))
    }
}

fn pointer_geometry(desktop:&Desktop, origin:[f32;3], direction:[f32;3])->Geometry {
        let hit = desktop.ray_feedback(origin, direction, SOURCE);
        let (point, normal, distance) = hit.map_or_else(
            || {
                (
                    add(origin, scale(direction, 1.5)),
                    scale(direction, -1.),
                    1.5,
                )
            },
            |p| {
                (
                    add(p.point_m, scale(p.normal, 0.001)),
                    p.normal,
                    p.distance_m,
                )
            },
        );
        let rotation = user_facing(point, add(point, normal));
        let diameter = 0.005 * distance;
        Geometry {
            footer_plane: None,
            source: SurfaceSource::AnalyticGlass,
            id: SOURCE.into(),
            frame: Frame::new(point, [diameter; 2], [32.; 2], rotation),
            radius: 16.,
            rim: 1.,
            border: 0.,
            material: 0.,
            anchor: point,
            group: SOURCE.into(),
            layer: 0.,
            tint: [1.; 4],
            controls: [0.; 4],
        }
}

fn linux_button(button: u8) -> Option<u32> {
    match button {
        1 => Some(272),
        2 => Some(274),
        3 => Some(273),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use x11rb::{COPY_DEPTH_FROM_PARENT, NONE, protocol::xtest};

    #[test]
    #[ignore = "start an isolated X server with XInput2, XKB and XTEST"]
    fn captures_focused_window_and_returns_pointer_to_host() -> Result<()> {
        let (desktop_conn, screen) = x11rb::connect(None)?;
        let root = desktop_conn.setup().roots[screen].root;
        let window = desktop_conn.generate_id()?;
        let other = desktop_conn.generate_id()?;
        for (id, x) in [(window, 0), (other, 700)] {
            desktop_conn
                .create_window(
                    COPY_DEPTH_FROM_PARENT,
                    id,
                    root,
                    x,
                    0,
                    640,
                    480,
                    0,
                    WindowClass::INPUT_OUTPUT,
                    0,
                    &CreateWindowAux::new(),
                )?
                .check()?;
            desktop_conn.map_window(id)?.check()?;
        }
        let grab_elsewhere = || -> Result<GrabStatus> {
            Ok(desktop_conn
                .grab_pointer(
                    false,
                    other,
                    EventMask::BUTTON_PRESS,
                    GrabMode::ASYNC,
                    GrabMode::ASYNC,
                    NONE,
                    NONE,
                    CURRENT_TIME,
                )?
                .reply()?
                .status)
        };
        let runtime = std::env::temp_dir().join(format!("xr-host-input-{}", std::process::id()));
        let mut desktop = Desktop::new(&runtime.join("shell.sock"), false)?;
        desktop.set_ui_anchor(Some([0.; 3]));
        let mut input = HostInput::attach(window)?;
        assert!(!input.captured());
        let pose = Some(([0., 1.5, 0.], [0., 0., 0., 1.]));
        let fov = [80., 80.];
        desktop_conn
            .set_input_focus(InputFocus::PARENT, window, CURRENT_TIME)?
            .check()?;
        input.connection.get_input_focus()?.reply()?;
        input.poll(&mut desktop, pose, fov)?;
        assert!(input.captured());
        assert_eq!(grab_elsewhere()?, GrabStatus::ALREADY_GRABBED);

        let key = 38;
        xtest::fake_input(
            &desktop_conn,
            KEY_PRESS_EVENT,
            key,
            CURRENT_TIME,
            NONE,
            0,
            0,
            0,
        )?
        .check()?;
        xtest::fake_input(
            &desktop_conn,
            MOTION_NOTIFY_EVENT,
            1,
            CURRENT_TIME,
            NONE,
            32,
            8,
            0,
        )?
        .check()?;
        input.connection.get_input_focus()?.reply()?;
        input.poll(&mut desktop, pose, fov)?;
        assert_ne!(input.keys[usize::from(key / 8)] & (1 << (key % 8)), 0);
        assert!(input.angles[0] < 0.);
        assert!(input.angles[1] < 0.);
        assert!(desktop.host_pointer_visible());

        xtest::fake_input(
            &desktop_conn,
            BUTTON_PRESS_EVENT,
            1,
            CURRENT_TIME,
            NONE,
            0,
            0,
            0,
        )?
        .check()?;
        input.connection.get_input_focus()?.reply()?;
        input.poll(&mut desktop, pose, fov)?;
        assert_eq!(input.button, Some(272));

        desktop_conn
            .set_input_focus(InputFocus::PARENT, other, CURRENT_TIME)?
            .check()?;
        input.connection.get_input_focus()?.reply()?;
        input.poll(&mut desktop, pose, fov)?;
        assert!(!input.captured());
        assert_eq!(input.keys, [0; 32]);
        assert_eq!(input.button, None);
        assert!(!desktop.host_pointer_visible());
        assert_eq!(grab_elsewhere()?, GrabStatus::SUCCESS);
        desktop_conn.ungrab_pointer(CURRENT_TIME)?.check()?;

        desktop_conn
            .set_input_focus(InputFocus::PARENT, window, CURRENT_TIME)?
            .check()?;
        input.connection.get_input_focus()?.reply()?;
        input.poll(&mut desktop, pose, fov)?;
        assert!(input.captured());
        assert_ne!(input.keys[usize::from(key / 8)] & (1 << (key % 8)), 0);
        xtest::fake_input(
            &desktop_conn,
            KEY_RELEASE_EVENT,
            key,
            CURRENT_TIME,
            NONE,
            0,
            0,
            0,
        )?
        .check()?;
        input.connection.get_input_focus()?.reply()?;
        input.poll(&mut desktop, pose, fov)?;
        assert_eq!(input.keys, [0; 32]);
        input.enable_glasses_keys();
        for pressed in [true, false] {
            input.key(&mut desktop, 8 + 1, pressed)?;
        }
        assert!(input.take_shortcut().is_none());
        input.key(&mut desktop, 8 + 68, true)?;
        assert!(matches!(input.take_shortcut(), Some(GlassesKey::Exit)));
        drop(input);
        assert_eq!(grab_elsewhere()?, GrabStatus::SUCCESS);
        drop(desktop);
        std::fs::remove_dir(runtime)?;
        Ok(())
    }
}

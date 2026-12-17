// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Result, ensure};
use hyperspace_scene::spatial::{dot, sub};
use serde_json::{Value, json};
use std::{
    fs,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, SyncSender, TrySendError},
    thread,
    time::Duration,
};
use vultra_backend_direct::{Backend, ControllerRay, Display, OpticalHand};

type Rays = [Option<ControllerRay>; 2];
type Hands = [Option<OpticalHand>; 2];

#[derive(Clone, Copy)]
pub(crate) enum Samples {
    Controllers(Rays),
    Hands(Hands),
    Inactive,
}

impl Samples {
    pub(crate) fn rays(self) -> Rays {
        match self {
            Self::Controllers(rays) => rays,
            Self::Hands(hands) => hands.map(|h| h.map(|h| h.ray)),
            Self::Inactive => [None; 2],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Mode {
    #[default]
    Inactive,
    Controllers,
    Auto,
    Hands,
}

fn mode(path: &Path, optical: bool) -> Result<Mode> {
    let file = fs::File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.uid() == 0 && meta.mode() & 0o022 == 0 && meta.len() <= 16384,
        "untrusted Direct input preferences"
    );
    let state: Value = serde_json::from_reader(file)?;
    ensure!(state["schema"] == 1, "unknown input preferences schema");
    if state["session_active"] != true {
        return Ok(Mode::Inactive);
    }
    let prefs = &state["preferences"];
    let ready = optical
        && state["capabilities"]["hand_tracking"] == true
        && prefs["hand_tracking_enabled"] == true
        && state["hand_service_started"] == true;
    match prefs["input_mode"].as_str() {
        Some("controllers") => Ok(Mode::Controllers),
        Some("auto") => Ok(if ready { Mode::Auto } else { Mode::Controllers }),
        Some("hands") => Ok(if ready { Mode::Hands } else { Mode::Inactive }),
        _ => anyhow::bail!("unknown Direct input mode"),
    }
}

#[derive(Default)]
struct Switch {
    anchors: [Option<ControllerRay>; 2],
    activity: Option<u64>,
    visible_since: Option<u64>,
    optical: bool,
}

impl Switch {
    fn select(&mut self, mode: Mode, at: u64, controllers: Rays, hands: Hands) -> Samples {
        let available = controllers.iter().flatten().any(|r| r.controls_valid != 0);
        let tracked = hands.iter().any(Option::is_some);
        let mut moved = false;
        for (anchor, ray) in self.anchors.iter_mut().zip(controllers) {
            let Some(ray) = ray.filter(|r| r.controls_valid != 0) else {
                *anchor = None;
                continue;
            };
            let active = ray.trigger > 0.35
                || ray.squeeze > 0.35
                || ray.back != 0
                || ray.secondary != 0
                || ray.thumb_click != 0
                || (ray.stick_valid != 0 && ray.stick[0].hypot(ray.stick[1]) > 0.18);
            // Compare with the last significant pose, so a slow pickup also counts.
            if active
                || anchor.is_none_or(|old| {
                    let travel = sub(ray.grip.position, old.grip.position);
                    dot(travel, travel) > 0.025 * 0.025 || dot(ray.direction, old.direction) < 0.99
                })
            {
                moved = true;
                *anchor = Some(ray);
            }
        }
        if moved {
            self.activity = Some(at);
        }
        if !tracked {
            self.visible_since = None;
        }
        let stable =
            tracked && at.saturating_sub(*self.visible_since.get_or_insert(at)) >= 300_000_000;
        let idle = self
            .activity
            .is_none_or(|last| at.saturating_sub(last) >= 3_000_000_000);
        self.optical = match mode {
            Mode::Inactive | Mode::Controllers => false,
            Mode::Hands => true,
            Mode::Auto => tracked && !moved && (self.optical || (stable && (!available || idle))),
        };
        if self.optical {
            Samples::Hands(hands)
        } else if matches!(mode, Mode::Inactive | Mode::Hands) {
            Samples::Inactive
        } else {
            Samples::Controllers(controllers)
        }
    }
}

struct Status {
    at: u64,
    controllers: [bool; 2],
    hands: [bool; 2],
    source: &'static str,
}

impl Status {
    fn write(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("tmp");
        fs::write(
            &tmp,
            serde_json::to_vec(&json!({
                "schema": 1, "observed_monotonic_ns": self.at, "active_source": self.source,
                "controllers": self.controllers, "hands": self.hands, "middle_pinch_scroll": true,
            }))?,
        )?;
        fs::rename(tmp, path)?;
        Ok(())
    }
}

// File reads and status publication run outside the display owner, including
// single-threaded scanout. The bounded queues never wait for the other end.
struct Controls {
    modes: Receiver<Mode>,
    reports: SyncSender<Status>,
    next_report: u64,
}

pub(crate) struct Input {
    mode: Mode,
    controls: Option<Controls>,
    switch: Switch,
}

impl Input {
    pub(crate) fn open(live: bool) -> Result<Self> {
        let path = std::env::var_os("XR_SESSION_CONTROLS_FILE").map(PathBuf::from);
        let Some(path) = path.filter(|_| live) else {
            return Ok(Self {
                mode: Mode::Controllers,
                controls: None,
                switch: Switch::default(),
            });
        };
        let optical = std::env::var_os("XR_HAND_STATE_SOCKET").is_some();
        let status = std::env::var_os("XR_INPUT_STATUS_FILE").map(PathBuf::from);
        let (tx, modes) = mpsc::sync_channel(1);
        let (reports, rx) = mpsc::sync_channel::<Status>(1);
        thread::Builder::new()
            .name("XR input policy".into())
            .spawn(move || {
                let mut failed = false;
                loop {
                    let current = match mode(&path, optical) {
                        Ok(value) => {
                            failed = false;
                            value
                        }
                        Err(error) => {
                            if !failed {
                                eprintln!("DIRECT_INPUT_POLICY {error:#}");
                            }
                            failed = true;
                            Mode::Inactive
                        }
                    };
                    if let Err(TrySendError::Disconnected(_)) = tx.try_send(current) {
                        break;
                    }
                    if let Ok(report) = rx.try_recv()
                        && let Some(path) = &status
                        && let Err(error) = report.write(path)
                    {
                        eprintln!("DIRECT_INPUT_STATUS {error:#}");
                    }
                    thread::sleep(Duration::from_millis(50));
                }
            })?;
        Ok(Self {
            mode: Mode::Inactive,
            controls: Some(Controls {
                modes,
                reports,
                next_report: 0,
            }),
            switch: Switch::default(),
        })
    }

    pub(crate) fn poll(
        &mut self,
        display: &Display,
        backend: &mut Backend,
        at: u64,
    ) -> Result<Samples> {
        if let Some(controls) = &self.controls {
            match controls.modes.try_recv() {
                Ok(mode) => self.mode = mode,
                Err(mpsc::TryRecvError::Empty) => (),
                Err(mpsc::TryRecvError::Disconnected) => {
                    anyhow::bail!("input policy worker stopped")
                }
            }
        }
        let controllers = std::array::from_fn(|i| {
            backend
                .last_head
                .and_then(|_| display.controller_ray(i as u32))
        });
        if self.controls.is_none() {
            return Ok(Samples::Controllers(controllers));
        }
        let hands = if backend.last_head.is_some() && matches!(self.mode, Mode::Auto | Mode::Hands)
        {
            display.optical_hands()?
        } else {
            [None; 2]
        };
        let samples = self.switch.select(self.mode, at, controllers, hands);
        backend.optical_rays = match samples {
            Samples::Controllers(_) => None,
            _ => Some(samples.rays()),
        };
        if let Some(c) = &mut self.controls
            && at >= c.next_report
        {
            c.next_report = at + 250_000_000;
            let source = match samples {
                Samples::Hands(h) if h.iter().any(Option::is_some) => "hands",
                Samples::Controllers(r) if r.iter().flatten().any(|r| r.controls_valid != 0) => {
                    "controllers"
                }
                _ => "none",
            };
            let report = Status {
                at,
                source,
                hands: hands.map(|h| h.is_some()),
                controllers: controllers.map(|r| r.is_some_and(|r| r.controls_valid != 0)),
            };
            if let Err(TrySendError::Disconnected(_)) = c.reports.try_send(report) {
                anyhow::bail!("input status worker stopped");
            }
        }
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_controller_yields_but_pickup_and_deliberate_buttons_win() {
        let mut switch = Switch::default();
        let mut ray = ControllerRay {
            controls_valid: 1,
            direction: [0., 0., -1.],
            ..ControllerRay::default()
        };
        let hands = [Some(OpticalHand::default()), None];
        let mut sample = |mode, at, ray| {
            matches!(
                switch.select(mode, at, [Some(ray), None], hands),
                Samples::Hands(_)
            )
        };
        assert!(!sample(Mode::Auto, 0, ray));
        ray.grip.position[0] = 0.005;
        assert!(!sample(Mode::Auto, 2_999_999_999, ray));
        assert!(sample(Mode::Auto, 3_000_000_000, ray));
        ray.grip.position[0] = 0.026;
        assert!(!sample(Mode::Auto, 3_010_000_000, ray));
        assert!(sample(Mode::Auto, 6_010_000_000, ray));
        ray.trigger = 1.;
        assert!(!sample(Mode::Auto, 6_020_000_000, ray));
        assert!(sample(Mode::Hands, 6_030_000_000, ray));
        assert!(!sample(Mode::Controllers, 6_040_000_000, ray));
    }
}

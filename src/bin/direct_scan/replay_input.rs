// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::Result;
use hyperspace_wm::desktop::Desktop;
use std::path::Path;
use xr_component_ipc::debug_replay::{Hand, Receiver};
pub(super) struct Seat {
    reader: Receiver<[Hand; 2]>,
    previous: [Hand; 2],
}
impl Seat {
    pub fn open(dir: &Path) -> Result<Self> {
        Ok(Self {
            reader: Receiver::open(dir, "input.sock")?,
            previous: Default::default(),
        })
    }
    pub fn poll(&mut self, d: &mut Desktop, dt: f32) -> Result<()> {
        let hands = self
            .reader
            .latest(vultra_compositor::timeline::now() as u64, |hs| {
                hs.iter().all(Hand::valid)
            })?
            .map(|s| s.value);
        for (i, source) in ["virtual:left", "virtual:right"].iter().enumerate() {
            let old = self.previous[i];
            let Some(h) = hands.map(|v| v[i]) else {
                d.cancel_pointer(source, "virtual input expired");
                self.previous[i] = Hand::default();
                continue;
            };
            let phase = |prev, down| match (prev, down) {
                (false, false) => "hover",
                (false, true) => "press",
                (true, true) => "drag",
                (true, false) => "release",
            };
            if h.menu && !old.menu {
                d.rehearse_gate()?;
            }
            if h.grip || old.grip {
                d.ray_squeeze(h.origin, h.direction, phase(old.grip, h.grip), source)?;
            } else {
                d.replay_ray(h.origin, h.direction, phase(old.trigger, h.trigger), source)?;
            }
            if h.stick != [0.; 2] {
                if h.grip {
                    d.grab_depth(source, h.stick[1] * dt);
                } else {
                    d.controller_scroll_at(
                        source,
                        h.origin,
                        h.direction,
                        h.stick.map(|n| n * dt * 20.),
                    )?;
                }
            }
            self.previous[i] = h;
        }
        Ok(())
    }
}

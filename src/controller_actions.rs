// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::Result;
use hyperspace_wm::desktop::Desktop;

pub(crate) const SOURCES: [&str; 2] = ["controller_ray:left", "controller_ray:right"];

pub(crate) fn route_pointer(
    desktop: &mut Desktop,
    hand: usize,
    origin: [f32; 3],
    direction: [f32; 3],
    channel: usize,
    phase: &str,
) -> Result<()> {
    match channel {
        1 => desktop.ray_squeeze(origin, direction, phase, SOURCES[hand]),
        2 => desktop.ray_button(origin, direction, phase, SOURCES[hand], 273),
        3 => desktop.ray_button(origin, direction, phase, SOURCES[hand], 274),
        _ => desktop.ray_controller_select(origin, direction, phase, SOURCES[hand]),
    }
}
pub(crate) fn route_stick(
    desktop: &mut Desktop,
    hand: usize,
    origin: [f32; 3],
    direction: [f32; 3],
    raw: [f32; 2],
    scroll: [f32; 2],
) -> Result<()> {
    if !desktop.controller_page_at(SOURCES[hand], origin, direction, raw)? {
        desktop.controller_scroll_at(SOURCES[hand], origin, direction, scroll)?;
    }
    Ok(())
}

/// Each hand owns one interaction at a time. Consume other button edges even
/// when refused, so releasing the owner never replays a held secondary press.
pub(crate) struct ButtonGate {
    pub(crate) latched: [bool; 4],
    pub(crate) blocked: [bool; 4],
    pub(crate) owner: Option<usize>,
}
impl Default for ButtonGate {
    fn default() -> Self {
        Self {
            latched: [false; 4],
            blocked: [true; 4],
            owner: None,
        }
    }
}
impl ButtonGate {
    pub(crate) fn cancel(&mut self) {
        self.latched = [false; 4];
        self.blocked = [true; 4];
        self.owner = None;
    }
    pub(crate) fn sample(&mut self, values: [f32; 4]) -> (usize, &'static str) {
        let previous = self.latched;
        for (i, value) in values.into_iter().enumerate() {
            if !value.is_finite() {
                self.latched[i] = false;
                self.blocked[i] = true;
                continue;
            }
            if self.blocked[i] {
                if value.is_finite() && value <= 0.35 {
                    self.blocked[i] = false;
                }
                self.latched[i] = false;
            } else {
                let press = [0.65, 0.60, 0.5, 0.5][i];
                if !value.is_finite() || value <= 0.35 {
                    self.latched[i] = false;
                } else if value >= press {
                    self.latched[i] = true;
                }
            }
        }
        if let Some(i) = self.owner {
            if !self.latched[i] {
                self.owner = None;
                return (i, "release");
            }
            return (i, "drag");
        }
        for i in [1, 0, 2, 3] {
            if self.latched[i] && !previous[i] {
                self.owner = Some(i);
                return (i, "press");
            }
        }
        (0, "hover")
    }
}
pub(crate) fn stick_curve(v: [f32; 2]) -> [f32; 2] {
    if !v.iter().all(|v| v.is_finite()) {
        return [0.; 2];
    }
    let radius = v[0].hypot(v[1]);
    if radius <= 0.18 {
        return [0.; 2];
    }
    let n = (radius.min(1.) - 0.18) / 0.82;
    let gain = (0.35 * n + 0.65 * n * n) / radius;
    v.map(|x| x * gain)
}

#[cfg(test)]
mod interaction_tests {
    use super::*;
    #[test]
    fn chatter_squeeze_priority_and_held_buttons_never_replay() {
        let mut gate = ButtonGate::default();
        assert_eq!(gate.sample([1., 0., 0., 0.]).1, "hover"); // startup held
        gate.sample([0.; 4]);
        for v in [0.45, 0.55, 0.64, 0.50] {
            assert_eq!(gate.sample([v, 0., 0., 0.]).1, "hover");
        }
        assert_eq!(gate.sample([0.65, 0., 0., 0.]), (0, "press"));
        for v in [0.64, 0.50, 0.36] {
            assert_eq!(gate.sample([v, 0., 0., 0.]), (0, "drag"));
        }
        assert_eq!(gate.sample([0.35, 0., 1., 0.]), (0, "release"));
        assert_eq!(gate.sample([0., 0., 1., 0.]).1, "hover"); // refused secondary not replayed
        gate.sample([0.; 4]);
        assert_eq!(gate.sample([0.8, 0.6, 0., 0.]), (1, "press"));
        assert_eq!(gate.sample([0.8, 0.35, 0., 0.]), (1, "release"));
        assert_eq!(gate.sample([0.8, 0., 0., 0.]).1, "hover");
        gate.cancel();
        assert_eq!(gate.sample([0.5, 0., 1., 1.]).1, "hover");
        gate.sample([0.; 4]);
        assert_eq!(gate.sample([0., 0., 0., 1.]), (3, "press"));
        gate.cancel();
        assert_eq!(gate.sample([0., 0., 0., 1.]).1, "hover");
    }
    #[test]
    fn radial_stick_deadzone_finite_and_precision() {
        assert_eq!(stick_curve([0.1, 0.1]), [0.; 2]);
        assert_eq!(stick_curve([f32::NAN, 0.]), [0.; 2]);
        let diagonal = stick_curve([1., 1.]);
        assert!((diagonal[0].hypot(diagonal[1]) - 1.).abs() < 1e-6);
        assert!(stick_curve([0.5, 0.])[0] < 0.4);
        assert_eq!(stick_curve([1., 0.]), [1., 0.]);
    }
}

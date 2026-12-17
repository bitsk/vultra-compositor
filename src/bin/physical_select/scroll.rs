// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::Result;
use hyperspace_wm::desktop::{Desktop, ScrollTarget};
use vultra_backend_direct::OpticalHand;

#[derive(Default)]
pub(super) struct Scroll {
    armed: bool,
    closed: bool,
    motion: Option<Motion>,
}

struct Motion {
    target: ScrollTarget,
    origin: [f32; 3],
    direction: [f32; 3],
    y: f32,
    last: u64,
    velocity: f32,
    pixels: f32,
}

impl Motion {
    fn step(&mut self, y: f32, at: u64, closed: bool) -> f32 {
        let dt = at.saturating_sub(self.last) as f32 * 1e-9;
        if dt < 0.001 {
            return 0.;
        }
        self.last = at;
        if dt > 0.12 {
            self.velocity = 0.;
            self.y = y;
            return 0.;
        }
        if !closed {
            let decay = (-dt / 0.14).exp();
            let delta = self.velocity * 0.14 * (1. - decay);
            self.velocity *= decay;
            return delta;
        }
        // Ignore 3 mm of palm jitter, without discarding slow intentional motion.
        let dy = y - self.y;
        let travel = dy - dy.clamp(-0.003, 0.003);
        self.y += travel;
        let delta = (travel * 3000.).clamp(-120., 120.);
        self.velocity = (0.55 * self.velocity + 0.45 * delta / dt).clamp(-1200., 1200.);
        delta
    }
}

impl Scroll {
    /// A middle pinch has its own release gate. It cannot turn into a primary
    /// press, steal an existing drag or scroll through a newly raised panel.
    pub(super) fn sample(
        &mut self,
        d: &mut Desktop,
        source: &str,
        hand: OpticalHand,
        at: u64,
        busy: bool,
    ) -> Result<bool> {
        let ray = hand.ray;
        let was_closed = self.closed;
        if hand.thumb_middle >= 0.48 {
            self.armed = true;
            self.closed = false;
        } else if self.armed && hand.thumb_middle <= 0.28 {
            self.armed = false;
            if !busy && ray.trigger == 0. && ray.squeeze == 0. && hand.thumb_index >= 0.5 {
                self.closed = true;
                self.motion = d
                    .scroll_target(ray.origin, ray.direction)
                    .map(|target| Motion {
                        target,
                        origin: ray.origin,
                        direction: ray.direction,
                        y: ray.grip.position[1],
                        last: ray.received_ns,
                        velocity: 0.,
                        pixels: 0.,
                    });
            }
        }
        let suppress = was_closed || self.closed;
        if busy || ray.trigger != 0. || ray.squeeze != 0. {
            self.motion = None;
        }
        if let Some(m) = &mut self.motion {
            let time = if self.closed { ray.received_ns } else { at };
            let delta = m.step(ray.grip.position[1], time, self.closed);
            if !self.closed && m.velocity.abs() < 20. {
                self.motion = None;
            } else if delta != 0. {
                if d.scroll_target(m.origin, m.direction).as_ref() != Some(&m.target) {
                    self.motion = None;
                } else if matches!(m.target, ScrollTarget::Surface(_)) {
                    d.controller_scroll_at(source, m.origin, m.direction, [0., delta])?;
                } else {
                    // Native panels page by one deliberate stroke, never on inertia.
                    m.pixels += delta;
                    if self.closed && m.pixels.abs() >= 75. {
                        d.controller_page_at(
                            source,
                            m.origin,
                            m.direction,
                            [0., -m.pixels.signum()],
                        )?;
                        self.motion = None;
                    }
                }
            }
        }
        Ok(suppress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_observations_do_not_add_motion_and_release_coasts_to_rest() {
        let mut motion = Motion {
            target: ScrollTarget::Surface("app".into()),
            origin: [0.; 3],
            direction: [0., 0., -1.],
            y: 0.,
            last: 0,
            velocity: 0.,
            pixels: 0.,
        };
        assert_eq!(motion.step(0.002, 30_000_000, true), 0.);
        let delta = motion.step(0.024, 60_000_000, true);
        assert!((delta - 63.).abs() < 0.01);
        assert_eq!(motion.step(0.024, 60_000_000, true), 0.);
        let mut prev = delta;
        for i in 1..=48 {
            let delta = motion.step(-0.08, 60_000_000 + i * 16_000_000, false);
            assert!(delta > 0. && delta < prev);
            prev = delta;
        }
        assert!(motion.velocity < 20.);
        assert_eq!(motion.step(0.8, 1_500_000_000, true), 0.);
    }
}

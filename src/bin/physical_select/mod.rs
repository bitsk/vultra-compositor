// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::Result;
use hyperspace_wm::desktop::Desktop;
use vultra_backend_direct::{ControllerRay, Display};

#[derive(Default)]
struct Hand {
    expires_ns: u64,
    armed: bool,
    pressed: bool,
}

impl Hand {
    fn phase(&mut self, trigger: f32) -> &'static str {
        if !self.armed {
            self.armed = trigger <= 0.35;
            return "hover";
        }
        match (self.pressed, trigger) {
            (false, t) if t >= 0.65 => {
                self.pressed = true;
                "press"
            }
            (true, t) if t <= 0.35 => {
                self.pressed = false;
                "release"
            }
            (true, _) => "drag",
            _ => "hover",
        }
    }
}

#[derive(Default)]
pub struct Seat {
    hands: [Hand; 2],
    attached: bool,
}

impl Seat {
    pub fn poll(
        &mut self,
        display: &Display,
        desktop: &mut Desktop,
        head_valid: bool,
    ) -> Result<()> {
        let samples: [Option<ControllerRay>; 2] = std::array::from_fn(|i| {
            head_valid
                .then(|| display.controller_ray(i as u32))
                .flatten()
        });
        self.poll_samples(desktop, samples)
    }

    pub fn poll_samples(
        &mut self,
        desktop: &mut Desktop,
        samples: [Option<ControllerRay>; 2],
    ) -> Result<()> {
        let samples = samples.map(|sample| sample.filter(|ray| ray.controls_valid != 0));
        let available = samples.iter().any(Option::is_some);
        if available != self.attached {
            if available {
                desktop.attach_trusted_controller_seat();
            } else {
                desktop.detach_trusted_controller_seat()?;
            }
            self.attached = available;
            eprintln!("DIRECT_PHYSICAL_SEAT available={available}");
        }
        for (side, sample) in samples.into_iter().enumerate() {
            let source = ["controller_ray:left", "controller_ray:right"][side];
            let hand = &mut self.hands[side];
            if hand.expires_ns != 0 && sample.is_none_or(|ray| ray.received_ns >= hand.expires_ns) {
                desktop.cancel_pointer(source, "physical input expired");
                *hand = Hand::default();
            }
            if let Some(ray) = sample {
                hand.expires_ns = ray.expires_ns;
                let phase = hand.phase(ray.trigger);
                if desktop
                    .ray_controller_select(ray.origin, ray.direction, phase, source)
                    .is_err()
                {
                    desktop.cancel_pointer(source, "physical select route unavailable");
                    *hand = Hand::default();
                    continue;
                }
                if phase == "press" || phase == "release" {
                    eprintln!("DIRECT_PHYSICAL_SELECT hand={side} phase={phase}");
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Hand;

    #[test]
    fn held_trigger_at_takeover_requires_a_neutral_sample() {
        let mut hand = Hand::default();
        assert_eq!(hand.phase(1.), "hover");
        assert_eq!(hand.phase(0.48), "hover");
        assert_eq!(hand.phase(0.), "hover");
        assert_eq!(hand.phase(0.7), "press");
        assert_eq!(hand.phase(0.5), "drag");
        assert_eq!(hand.phase(0.3), "release");
        assert_eq!(hand.phase(0.), "hover");
    }
}

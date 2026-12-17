// SPDX-License-Identifier: GPL-3.0-or-later
use hyperspace_scene::spatial::{dot, sub};
use vultra_backend_direct::OpticalHand;

/// Open left palm, fingertips up. Require a real turn toward the wearer
/// before the dwell and another turn away before the next invocation.
#[derive(Default)]
pub(super) struct Palm {
    armed: bool,
    since: Option<(u64, [f32; 3])>,
}

impl Palm {
    pub(super) fn sample(&mut self, eye: Option<[f32; 3]>, hand: OpticalHand) -> bool {
        let ray = hand.ray;
        let Some(eye) = eye else {
            *self = Self::default();
            return false;
        };
        let p = ray.grip.position;
        let to_eye = sub(eye, p);
        let distance = dot(to_eye, to_eye).sqrt();
        // The grip basis is wrist to middle MCP (-Z), with the thumb side
        // determining handedness. The open palm faces local -Y.
        let [x, y, z, w] = ray.grip.rotation;
        let palm = [
            2. * (w * z - x * y),
            2. * (x * x + z * z) - 1.,
            -2. * (y * z + w * x),
        ];
        let facing = dot(palm, to_eye);
        if facing < 0.5 * distance {
            self.armed = true;
        }
        if !self.armed
            || !(0.18..=0.65).contains(&distance)
            || facing < 0.84 * distance
            || ray.direction[1] < 0.65
            || ray.trigger != 0.
            || ray.squeeze != 0.
            || hand.thumb_index < 0.65
            || hand.thumb_middle < 0.65
        {
            self.since = None;
            return false;
        }
        let (start, anchor) = *self.since.get_or_insert((ray.received_ns, p));
        let offset = sub(p, anchor);
        if dot(offset, offset) > 0.045 * 0.045 {
            self.since = None;
            return false;
        }
        if ray.received_ns.saturating_sub(start) < 600_000_000 {
            return false;
        }
        *self = Self::default();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facing_palm_needs_turn_dwell_and_rearm() {
        let mut gate = Palm::default();
        let mut hand = OpticalHand::default();
        hand.thumb_middle = 1.;
        hand.thumb_index = 1.;
        hand.ray.grip.position = [0., 1.5, -0.35];
        hand.ray.direction = [0., 1., 0.];
        let q = std::f32::consts::FRAC_1_SQRT_2;
        let mut sample = |ms, facing| {
            hand.ray.received_ns = ms * 1_000_000;
            hand.ray.grip.rotation = if facing {
                [0., q, -q, 0.]
            } else {
                [q, 0., 0., q]
            };
            gate.sample(Some([0., 1.5, 0.]), hand)
        };
        assert!(!sample(0u64, true));
        assert!(!sample(700, true));
        assert!(!sample(800, false));
        assert!(!sample(900, true));
        assert!(!sample(1499, true));
        assert!(sample(1500, true));
        assert!(!sample(2200, true));
    }
}

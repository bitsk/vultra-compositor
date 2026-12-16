// SPDX-License-Identifier: GPL-3.0-or-later
use super::controller_actions::{ButtonGate, SOURCES, route_pointer, route_stick, stick_curve};
use anyhow::Result;
use hyperspace_wm::desktop::Desktop;
use vultra_backend_direct::{ControllerRay, Display};

#[derive(Default)]
struct Hand {
    expires_ns: u64,
    buttons: ButtonGate,
    menu: MenuButton,
    last_hover: Option<(u64, String)>,
    modal: bool,
}

// Preserve short Back and ignore a button already held at attach/reconnect.
#[derive(Default)]
struct MenuButton {
    armed: bool,
    down_since: Option<u64>,
}
impl MenuButton {
    fn sample(&mut self, down: bool, now: u64) -> Option<bool> {
        if !down {
            self.armed = true;
            return self.down_since.take().map(|_| false);
        }
        if !self.armed { return None; }
        let since = self.down_since.get_or_insert(now);
        if now.saturating_sub(*since) < 500_000_000 { return None; }
        self.down_since = None;
        self.armed = false;
        Some(true)
    }
}

pub(super) type Pulse = (usize, f32, u32);

pub(super) type Samples = [Option<ControllerRay>; 2];

#[derive(Default)]
pub(super) struct Seat {
    hands: [Hand; 2],
    attached: bool,
    last_scan: Option<u64>,
}

/// Home is a system control. Process it on the display owner so missing
/// optical hand tracking or a busy scene worker cannot swallow the gesture.
#[derive(Default)]
pub(super) struct Home {
    holds: [vultra_compositor::home_hold::HomeHold; 2],
    pending: u8,
    short_menu: Option<u64>,
    pub(super) count: u64,
}

impl Home {
    fn observe(&mut self, samples: [Option<(u64, bool)>; 2]) {
        for (i, (hold, sample)) in self.holds.iter_mut().zip(samples).enumerate() {
            if hold.sample(sample, 100_000_000) {
                self.pending |= 1 << i;
            } else if !hold.held() {
                self.pending &= !(1 << i);
            }
        }
    }

    pub(super) fn take_menu(&mut self, session: Option<u64>) -> bool {
        self.short_menu.take().is_some_and(|id| Some(id) == session)
    }

    pub(super) fn poll(
        &mut self,
        display: &Display,
        backend: &mut vultra_backend_direct::Backend,
    ) -> Result<bool> {
        let samples = std::array::from_fn(|hand| display.home_button(hand));
        if self.holds.iter().zip(samples).any(|(h, sample)| h.short_release(sample, 100_000_000)) {
            self.short_menu = backend.opaque_session;
        }
        self.observe(samples);
        if self.pending == 0 || !display.recenter() {
            return Ok(false);
        }
        backend.invalidate_scene()?;
        backend.last_head = None;
        self.count += 1;
        eprintln!("DIRECT_HOME_RECENTER hands={} count={} scope=shell_xz_yaw floor=preserved", self.pending, self.count);
        self.pending = 0;
        Ok(true)
    }
}

impl Seat {
    pub(super) fn recenter(&mut self, desktop: &mut Desktop) {
        for (hand, source) in self.hands.iter_mut().zip(SOURCES) {
            desktop.cancel_pointer(source, "desktop recentered");
            *hand = Hand::default();
        }
        desktop.recenter_taskbar();
        desktop.set_ui_anchor(Some([0.; 3]));
    }

    pub(super) fn poll(
        &mut self,
        display: &Display,
        desktop: &mut Desktop,
        head_valid: bool,
    ) -> Result<()> {
        let now = vultra_compositor::timeline::now() as u64;
        let samples = std::array::from_fn(|i| {
            head_valid
                .then(|| display.controller_ray(i as u32))
                .flatten()
        });
        self.poll_samples(desktop, now, samples, |(hand, amplitude, ms)| {
            display.haptic(hand, amplitude, ms);
        })
    }

    pub(super) fn poll_samples(
        &mut self,
        desktop: &mut Desktop,
        at: u64,
        samples: Samples,
        mut pulse: impl FnMut(Pulse),
    ) -> Result<()> {
        let dt = self
            .last_scan
            .replace(at)
            .map_or(0., |t| (at.saturating_sub(t) as f32 * 1e-9).min(0.1));
        let now = vultra_compositor::timeline::now() as u64;
        let observed = samples.iter().flatten().count();
        let samples =
            samples.map(|sample| sample.filter(|r| desktop.focused && r.expires_ns > now));
        let available = samples.iter().flatten().any(|r| r.controls_valid != 0);
        if available != self.attached {
            if available {
                desktop.attach_trusted_controller_seat();
            } else {
                desktop.detach_trusted_controller_seat()?;
            }
            self.attached = available;
            eprintln!("DIRECT_PHYSICAL_SEAT available={available} observed={observed} fresh={} dispatch_us={}",
                samples.iter().flatten().count(), now.saturating_sub(at) / 1000);
        }
        let mut menu = None;
        for (i, sample) in samples.iter().enumerate() {
            let hand = &mut self.hands[i];
            if hand.expires_ns != 0
                && sample.is_none_or(|r| r.received_ns >= hand.expires_ns || r.controls_valid == 0)
            {
                desktop.cancel_pointer(SOURCES[i], "physical controls expired");
                *hand = Hand::default();
            }
            if let Some(ray) = sample.filter(|r| r.controls_valid != 0) {
                hand.expires_ns = ray.expires_ns;
                if let Some(long) = hand.menu.sample(ray.back != 0, at) {
                    menu = Some((i, long));
                }
            }
        }
        if let Some((side, summon)) = menu {
            for (i, hand) in self.hands.iter_mut().enumerate() {
                if summon || desktop.physical_approval_pending() {
                    desktop.cancel_pointer(SOURCES[i], "controller back");
                }
                hand.buttons.cancel();
            }
            if !desktop.physical_approval_pending() {
                let action = if summon {
                    pulse((side, 0.35, 20));
                    desktop.summon_agent()
                } else { desktop.controller_back() };
                if let Err(e) = action {
                    eprintln!("DIRECT_BACK_ERROR {e:#}");
                }
            }
            return Ok(());
        }
        for (i, sample) in samples.into_iter().enumerate() {
            let Some(ray) = sample else {
                continue;
            };
            let hand = &mut self.hands[i];
            let values = if ray.controls_valid != 0 {
                [
                    ray.trigger,
                    ray.squeeze,
                    f32::from(ray.secondary != 0),
                    f32::from(ray.thumb_click != 0),
                ]
            } else {
                [f32::NAN; 4]
            };
            let (channel, phase) = hand.buttons.sample(values);
            let modal = desktop.physical_approval_pending();
            let source = SOURCES[i];
            let stick = if ray.stick_valid != 0 && !modal {
                ray.stick
            } else {
                [0.; 2]
            };
            let v = stick_curve(stick);
            let grabbing = !modal && desktop.grab_depth(source, -v[1] * 1.2 * dt);
            if ray.controls_valid != 0 && (!modal || channel == 0) {
                let captured_before = desktop.has_pointer_capture(source);
                if let Err(e) = route_pointer(desktop, i, ray.origin, ray.direction, channel, phase)
                {
                    desktop.cancel_pointer(source, "physical controller route failed");
                    hand.buttons.cancel();
                    eprintln!(
                        "DIRECT_INPUT_ERROR hand={i} channel={channel} phase={phase} error={e:#}"
                    );
                    continue;
                }
                let captured = desktop.has_pointer_capture(source);
                let hover = desktop.hovered_control(source);
                let feedback = if modal && !hand.modal {
                    Some((0.35, 20))
                } else if channel == 1 && ((phase == "press" && captured) || (phase == "release" && captured_before)) {
                    Some((0.32, 15))
                } else if channel == 0 && phase == "press" && (captured || modal) {
                    Some((0.35, 20))
                } else if phase == "hover" && hover.is_some() && hover != hand.last_hover.as_ref() {
                    Some((0.16, 10))
                } else { None };
                let client = desktop.take_application_feedback(source);
                if let Some((amp, ms)) = feedback.or(client) {
                    pulse((i, amp, ms as u32));
                }
                if hand.last_hover.as_ref() != desktop.hovered_control(source) {
                    hand.last_hover = desktop.hovered_control(source).cloned();
                }
                hand.modal = modal;
                if matches!(phase, "press" | "release") {
                    eprintln!(
                        "DIRECT_INPUT hand={i} channel={channel} phase={phase} captured_before={} captured_after={}",
                        u8::from(captured_before),
                        u8::from(desktop.has_pointer_capture(source))
                    );
                }
            }
            if !grabbing && v != [0.; 2] && dt > 0. {
                if let Err(e) = route_stick(
                    desktop,
                    i,
                    ray.origin,
                    ray.direction,
                    stick,
                    [v[0] * 600. * dt, -v[1] * 600. * dt],
                ) {
                    eprintln!("DIRECT_STICK_ERROR hand={i} error={e:#}");
                }
            }
        }
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::{Home, MenuButton};

    #[test]
    fn either_home_key_is_independent_of_the_other_hand_and_ray() {
        for side in 0..2 {
            let mut home = Home::default();
            let mut hands = [None; 2];
            for i in 0..=22 {
                hands[side] = Some((i * 50_000_000, i != 0));
                home.observe(hands);
                assert_eq!(home.pending, if i >= 21 { 1 << side } else { 0 });
            }
            // A request waiting for a usable head pose expires with its button.
            home.observe([None; 2]);
            assert_eq!(home.pending, 0);
        }
    }

    #[test]
    fn back_and_long_summon_are_exclusive() {
        let mut key = MenuButton::default();
        assert_eq!(key.sample(true, 9), None);
        assert_eq!(key.sample(false, 10), None);
        assert_eq!(key.sample(true, 20), None);
        assert_eq!(key.sample(false, 300), Some(false));
        assert_eq!(key.sample(true, 500), None);
        assert_eq!(key.sample(true, 500_000_500), Some(true));
        assert_eq!(key.sample(true, 600_000_500), None);
        assert_eq!(key.sample(false, 800_000_500), None);
    }
}

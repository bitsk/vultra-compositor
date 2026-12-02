// SPDX-License-Identifier: GPL-3.0-or-later
use super::controller_actions::{ButtonGate, SOURCES, route_pointer, route_stick, stick_curve};
use anyhow::Result;
use hyperspace_wm::desktop::Desktop;
use vultra_backend_direct::{ControllerRay, Display};

#[derive(Default)]
struct Hand {
    expires_ns: u64,
    buttons: ButtonGate,
    back_released: bool,
}

pub(super) type Samples = [Option<ControllerRay>; 2];

#[derive(Default)]
pub(super) struct Seat {
    hands: [Hand; 2],
    attached: bool,
    last_scan: Option<u64>,
}

impl Seat {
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
        self.poll_samples(desktop, now, samples)
    }

    pub(super) fn poll_samples(
        &mut self,
        desktop: &mut Desktop,
        at: u64,
        samples: Samples,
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
        let mut back = false;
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
                back |= hand.back_released && ray.back != 0;
                hand.back_released = ray.back == 0;
            }
        }
        if back {
            for (i, hand) in self.hands.iter_mut().enumerate() {
                desktop.cancel_pointer(SOURCES[i], "controller back");
                hand.buttons.cancel();
            }
            if !desktop.physical_approval_pending() {
                if let Err(e) = desktop.controller_back() {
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

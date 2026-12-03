// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::Result;
use hyperspace_wm::desktop::Desktop;
use std::{
    collections::VecDeque,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};
use xr_component_ipc::debug_replay::{Hand, MAX_AGE_NS, Receiver};

type Hands = [Hand; 2];

#[derive(Default)]
struct Mailbox {
    edges: VecDeque<Hands>,
    latest: Option<(u64, Hands)>,
}

fn buttons(hands: Hands) -> [[bool; 3]; 2] {
    hands.map(|h| [h.menu, h.grip, h.trigger])
}

pub(super) struct Seat {
    mailbox: Arc<Mutex<Mailbox>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    previous: Hands,
}
impl Seat {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut reader = Receiver::<Hands>::open(dir, "input.sock")?;
        let mailbox = Arc::new(Mutex::new(Mailbox::default()));
        let output = Arc::clone(&mailbox);
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::clone(&stop);
        let worker = thread::Builder::new()
            .name("xr-replay-input".into())
            .spawn(move || {
                while !cancelled.load(Ordering::Relaxed) {
                    if !reader.wait(20).unwrap_or(false) {
                        continue;
                    }
                    let now = vultra_compositor::timeline::now() as u64;
                    let Ok(Some(sample)) = reader.latest(now, |hs| hs.iter().all(Hand::valid))
                    else {
                        continue;
                    };
                    let mut out = output.lock().unwrap();
                    if out
                        .latest
                        .is_none_or(|(_, old)| buttons(old) != buttons(sample.value))
                    {
                        if out.edges.len() == 64 {
                            out.edges.clear();
                        }
                        out.edges.push_back(sample.value);
                    }
                    out.latest = Some((sample.mono_ns, sample.value));
                }
            })?;
        Ok(Self {
            mailbox,
            stop,
            worker: Some(worker),
            previous: Default::default(),
        })
    }
    pub fn poll(&mut self, d: &mut Desktop, dt: f32) -> Result<Option<(u64, Hands)>> {
        let (mut edges, latest) = {
            let mut m = self.mailbox.lock().unwrap();
            (std::mem::take(&mut m.edges), m.latest)
        };
        let now = vultra_compositor::timeline::now() as u64;
        let current = latest
            .filter(|(t, _)| now.saturating_sub(*t) <= MAX_AGE_NS)
            .map(|(_, h)| h);
        if current.is_some() {
            if edges.back().copied() == current {
                edges.pop_back();
            }
            for h in edges {
                self.dispatch(d, Some(h), 0.)?;
            }
        }
        self.dispatch(d, current, dt)?;
        Ok(latest.filter(|(t, _)| now.saturating_sub(*t) <= MAX_AGE_NS))
    }

    fn dispatch(&mut self, d: &mut Desktop, hands: Option<Hands>, dt: f32) -> Result<()> {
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
            if h.menu && !old.menu && !d.toggle_immersive_menu()? {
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

impl Drop for Seat {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

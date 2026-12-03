// SPDX-License-Identifier: GPL-3.0-or-later
//! The desktop thread owns IPC, input and rasterization. The display owner
//! never waits for it after the first scene. Each request carries exactly one
//! set of DMA-BUF import acknowledgements and has at most one reply in flight.
use super::*;
mod replay_input;
use hyperspace_scene::{Geometry, Panel, PanelPixels, backend::CompanionScene, spatial::Frame};
use std::{
    collections::BTreeMap,
    rc::Rc,
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError},
};
use vultra_backend_direct::AetherUniformBlock;
use xr_component_ipc::{DmabufFeedback, DmabufFrame, DmabufImage};

struct PhysicalInput {
    at: u64,
    origin: u64,
    rays: physical_select::Samples,
}

struct Feedback {
    menu: bool,
    opaque_session: Option<u64>,
    origin: u64,
    settled_aether: Option<u64>,
    dim_environment: Option<bool>,
    head: Option<([f32; 3], [f32; 4])>,
    avatar: Option<xr_agent_avatar::Presentation>,
    imports: Vec<(String, Result<(), String>)>,
}
struct Pixels {
    id: String,
    width: u32,
    height: u32,
    bytes: Option<Vec<u8>>,
    damage: Option<Vec<[u32; 4]>>,
}
struct Snapshot {
    overlay_session: Option<u64>,
    exit_session: Option<u64>,
    origin: u64,
    aether_revision: u64,
    visuals: u8,
    replay_hands: Option<(u64, [xr_component_ipc::debug_replay::Hand; 2])>,
    controller_hits: [Option<hyperspace_scene::spatial::RayFeedback>; 2],
    geometry: Vec<Geometry>,
    pixels: Option<Vec<Pixels>>,
    focus: Option<String>,
    sky: Sky,
    generated: Option<AetherUniformBlock>,
    restore: u64,
    companion: Option<CompanionScene<'static>>,
    target: Option<(Frame, String)>,
    imports: Vec<(String, DmabufImage)>,
    updates: Vec<(String, Option<DmabufFrame>)>,
}
impl Snapshot {
    fn structure_changed(&self, previous: &Self) -> bool {
        self.focus != previous.focus
            || self.restore != previous.restore
            || self
                .geometry
                .iter()
                .map(|g| (&g.id, &g.source))
                .ne(previous.geometry.iter().map(|g| (&g.id, &g.source)))
            || self
                .companion
                .map(|s| (s.model, s.fullscreen, s.progress.is_some()))
                != previous
                    .companion
                    .map(|s| (s.model, s.fullscreen, s.progress.is_some()))
    }
    fn invalidates(&self, previous: &Self) -> bool {
        let avatar = |c: CompanionScene<'_>| (c.model, c.dock, c.focus, c.progress, c.fullscreen);
        self.geometry != previous.geometry
            || self.focus != previous.focus
            || self.sky != previous.sky
            || self.generated != previous.generated
            || self.restore != previous.restore
            || self.companion.map(avatar) != previous.companion.map(avatar)
            || self.target != previous.target
            || self
                .pixels
                .as_ref()
                .is_some_and(|ps| ps.iter().any(|p| p.bytes.is_some()))
            || !self.updates.is_empty()
    }

    fn companion(&self) -> Option<CompanionScene<'_>> {
        let mut c = self.companion?;
        c.target = self.target.as_ref().map(|(f, id)| (*f, id.as_str()));
        Some(c)
    }
}
#[allow(clippy::too_many_arguments)]
fn produce(
    o: &Options,
    feedback: Option<DmabufFeedback>,
    supported: &[AetherPreset],
    window: Option<u32>,
    initial: Sky,
    fov: [f32; 2],
    requests: Receiver<Feedback>,
    input: Receiver<Vec<PhysicalInput>>,
    replies: SyncSender<Snapshot>,
    pulses: SyncSender<physical_select::Pulse>,
) -> Result<()> {
    let mut d = desktop(o, feedback, supported)?;
    let mut host = window.map(HostInput::attach).transpose()?;
    if let Some(host) = &host {
        d.host_focus(host.captured())?;
    } else {
        d.set_xr_focus(true);
    }
    let half = fov[0] * 0.5;
    d.observe_view_bounds([-half, half])?;
    d.set_ui_anchor(Some([0.; 3]));
    let mut hid=(!o.xcb && o.replay.is_none()).then(host_input::bluetooth::Seat::open).transpose()?;
    let mut physical = physical_select::Seat::default();
    let mut replay = o
        .replay
        .as_deref()
        .map(replay_input::Seat::open)
        .transpose()?;

    let mut last = Instant::now();
    let mut geometry = Vec::new();
    let mut previous_pixels: BTreeMap<String, Arc<PanelPixels>> = BTreeMap::new();
    let mut rays = [None; 2];
    let mut origin = 0;
    let mut origin_changed = false;
    loop {
        let batch = input.try_recv().ok();
        let fb = match requests.try_recv() {
            Ok(fb) => Some(fb),
            Err(TryRecvError::Disconnected) => break,
            Err(TryRecvError::Empty) => None,
        };
        let has_batch = batch.is_some();
        if let Some(batch) = batch {
            // While ATW retains a scene, still consume focus acknowledgements,
            // press/release edges and drag motion on the desktop owner.
            d.tick()?;
            for sample in batch {
                if sample.origin != origin {
                    physical.recenter(&mut d);
                    origin = sample.origin;
                    origin_changed = true;
                }
                physical.poll_samples(&mut d, sample.at, sample.rays, |pulse| {
                    let _ = pulses.try_send(pulse);
                })?;
                rays = sample.rays;
            }
        } else if fb.is_none() {
            std::thread::park();
        }
        let Some(fb) = fb else { continue };
        let now = Instant::now();
        let dt = (now - last).as_secs_f32();
        last = now;
        for (id, result) in fb.imports {
            d.dmabuf_import_result(&id, result)?;
        }
        d.set_opaque_session(fb.opaque_session);
        if fb.menu { d.toggle_immersive_menu()?; }
        if let Some(dim) = fb.dim_environment { d.set_passthrough_dim(dim); }
        if let Some(revision) = fb.settled_aether { d.finish_aether_transition(revision); }
        d.observe_cognitive_avatar(fb.avatar);
        if !has_batch { d.tick()?; }
        let mut moved = d.animate(dt);
        if let Some((pos, q)) = fb.head.filter(|_| fb.origin == origin) {
            d.observe_horizon_head(pos, q);
            d.observe_view_bounds([-half, half])?;
            moved |= d.update_head(pos, q, dt);
        } else {
            d.invalidate_horizon_head();
        }
        if let Some(hid)=&mut hid {hid.poll(&mut d,fb.head)?;}
        let replay_hands = if let Some(seat) = &mut replay {
            seat.poll(&mut d, dt)?
        } else {
            if let Some(host) = &mut host {
                host.poll(&mut d, fb.head, fov)?;
            }
            None
        };
        let changed = d
            .panels(xr_shell_raster::rasterize, false)?
            .map(|(_, layout)| layout);
        if moved || changed == Some(true) || origin_changed {
            origin_changed = false;
            geometry = d.panel_poses();
        }
        let mut snapshot = geometry.clone();
        if let Some(reticle) = host
            .as_ref()
            .zip(fb.head)
            .and_then(|(h, pose)| h.reticle(&d, pose))
        {
            snapshot.push(reticle);
        }
        if let Some(cursor)=hid.as_ref().zip(fb.head).and_then(|(s,p)|s.reticle(&d,p)){snapshot.push(cursor);}
        let (sky, generated) = match d.aether_theme() {
            Some(AetherTheme::Generated { block, .. }) => (Sky::Clear, Some(*block)),
            Some(AetherTheme::Official { id }) => (
                match id {
                    AetherPreset::Qingkong => Sky::Qingkong,
                    AetherPreset::Liuxia => Sky::Liuxia,
                    AetherPreset::Xingye => Sky::Xingye,
                    AetherPreset::Lingtou => Sky::Lingtou,
                    AetherPreset::Jingtou => unreachable!("additive optics not advertised"),
                },
                None,
            ),
            None => (initial, None),
        };
        // A producer-managed SHM tile uses Rc<RefCell<_>> and can change at
        // the next commit. Snapshot it before handing the pixels to Vulkan.
        let pixels = changed.map(|_| {
            let mut live = BTreeMap::new();
            let panels = d
                .prepared_panels()
                .iter()
                .map(|p| {
                    let same = previous_pixels
                        .get(&p.id)
                        .is_some_and(|old| Arc::ptr_eq(old, &p.bgra));
                    live.insert(p.id.clone(), p.bgra.clone());
                    Pixels {
                        id: p.id.clone(),
                        width: p.width,
                        height: p.height,
                        bytes: (!same).then(|| p.bgra.read().to_vec()),
                        damage: p.damage.clone(),
                    }
                })
                .collect();
            previous_pixels = live;
            panels
        });
        let companion = d.companion_scene();
        let target = companion.and_then(|c| c.target.map(|(frame, id)| (frame, id.to_owned())));
        let companion = companion.map(|c| CompanionScene {
            model: c.model,
            dock: c.dock,
            focus: c.focus,
            target: None,
            progress: c.progress,
            fullscreen: c.fullscreen,
        });
        let scene = Snapshot {
            overlay_session: d.overlay_session(),
            exit_session: d.exit_session.take(),
            origin,
            aether_revision: d.aether_revision(),
            visuals: d.controller_visuals,
            replay_hands,
            controller_hits: std::array::from_fn(|i| {
                if let Some((_, hands)) = replay_hands {
                    return d.ray_feedback(hands[i].origin, hands[i].direction, ["virtual:left","virtual:right"][i]);
                }
                let ray = rays[i]?;
                d.ray_feedback(ray.origin, ray.direction, ["controller_ray:left","controller_ray:right"][i])
            }),
            geometry: snapshot,
            pixels,
            focus: d.focus_quad_window().map(str::to_owned),
            sky,
            generated,
            restore: d.aether_restore_serial(),
            companion,
            target,
            imports: d.take_dmabuf_imports(),
            updates: d.take_dmabuf_updates(),
        };
        if replies.send(scene).is_err() {
            break;
        }
    }
    if host.is_some() {
        d.host_focus(false)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    o: Options,
    display: Rc<Display>,
    mut backend: Backend,
    feedback: Option<DmabufFeedback>,
    supported: Vec<AetherPreset>,
    initial: Sky,
    fov: [f32; 2],
    stop: Arc<AtomicBool>,
) -> Result<()> {
    let window = o.xcb.then(|| display.xcb_window()).transpose()?;
    let (requests, reader) = mpsc::sync_channel(1);
    let (input, batches) = mpsc::sync_channel(1);
    let (pulses, pulse_reader) = mpsc::sync_channel(8);
    let (writer, replies) = mpsc::sync_channel(1);
    std::thread::scope(|scope| -> Result<()> {
        let worker = std::thread::Builder::new()
            .name("XR scene producer".into())
            .spawn_scoped(scope, || {
                produce(
                    &o, feedback, &supported, window, initial, fov, reader, batches, writer, pulses,
                )
            })?;
        // Start only the scan owner in FIFO. The producer inherits SCHED_OTHER.
        let tick = |backend: &Backend, origin, imports, settled_aether, menu| Feedback {
            menu,
            opaque_session: backend.opaque_session,
            origin,
            settled_aether,
            dim_environment: backend.dim_environment,
            head: backend.last_head,
            avatar: backend.last_companion(),
            imports,
        };
        let result = (|| -> Result<()> {
            set_scheduler(o.fifo)?;
            let mut previous_pixels: BTreeMap<String, Arc<PanelPixels>> = BTreeMap::new();
            let mut inputs = Vec::new();
            let mut home = physical_select::Home::default();
            requests.send(tick(&backend, home.count, Vec::new(), None, false))?;
            worker.thread().unpark();
            let mut scene = replies.recv()?;
            let mut revision = 1u64;
            let mut pending = None;
            let mut ready = true;
            let mut settled_aether = None;
            let mut restored = scene.restore;
            while !stop.load(Ordering::Relaxed) && o.frames.is_none_or(|n| backend.frames < n) {
                backend.streams.poll_dmabuf()?;
                let mut acks = Vec::new();
                for (id, img) in scene.imports.drain(..) {
                    acks.push((
                        id,
                        backend
                            .streams
                            .test_dmabuf(&img)
                            .map_err(|e| format!("{e:#}")),
                    ));
                }
                for (id, frame) in scene.updates.drain(..) {
                    backend.streams.update_dmabuf(id, frame)?;
                }
                if o.replay.is_none() && !o.xcb {
                    for (hand, amp, ms) in pulse_reader.try_iter() {
                        let submitted = display.haptic(hand, amp, ms);
                        eprintln!("DIRECT_HAPTIC hand={hand} duration_ms={ms} submitted={submitted}");
                    }
                    if home.poll(&display, &mut backend)? {
                        inputs.clear();
                    }
                    let at = vultra_compositor::timeline::now() as u64;
                    if inputs.len() >= 16 {
                        // A stalled WM must rearm on neutral before accepting another press.
                        inputs.clear();
                        inputs.push(PhysicalInput { at, origin: home.count, rays: [None; 2] });
                    }
                    let samples = std::array::from_fn(|i| backend.last_head.and_then(|_| display.controller_ray(i as u32)));
                    inputs.push(PhysicalInput { at, origin: home.count, rays: samples });
                    match input.try_send(std::mem::take(&mut inputs)) {
                        Ok(()) => worker.thread().unpark(),
                        Err(mpsc::TrySendError::Full(batch)) => inputs = batch,
                        Err(mpsc::TrySendError::Disconnected(_)) => break,
                    }
                }
                if ready {
                    requests.send(tick(&backend, home.count, acks, settled_aether, home.take_menu(backend.opaque_session)))?;
                    worker.thread().unpark();
                }
                let panels = scene
                    .pixels
                    .take()
                    .map(|ps| -> Result<Vec<Panel>> {
                        let mut live = BTreeMap::new();
                        let mut panels = Vec::with_capacity(ps.len());
                        for p in ps {
                            let pixels = match p.bytes {
                                Some(bytes) => Arc::new(PanelPixels::Owned(bytes)),
                                None => previous_pixels
                                    .remove(&p.id)
                                    .context("missing unchanged panel on the scan thread")?,
                            };
                            live.insert(p.id.clone(), pixels.clone());
                            panels.push(Panel {
                                id: p.id,
                                width: p.width,
                                height: p.height,
                                bgra: pixels,
                                damage: p.damage,
                            });
                        }
                        previous_pixels = live;
                        Ok(panels)
                    })
                    .transpose()?;
                backend.overlay_session = scene.overlay_session;
                if let Some(session) = scene.exit_session.take() {
                    display.exit_session(session)?;
                }
                let input = Scene {
                    surfaces: &scene.geometry,
                    updated_panels: panels.as_deref(),
                    theme: scene.sky,
                    panorama_visible: backend.has_panorama(scene.sky),
                    companion: scene.companion(),
                };
                if restored != scene.restore {
                    backend.restore_aether(&input, scene.generated);
                    restored = scene.restore;
                }
                if o.replay.is_some() {
                    backend.set_replay_visuals(scene.replay_hands)?;
                }
                backend.controller_visuals = scene.visuals;
                backend.controller_hits = if scene.origin == home.count {
                    scene.controller_hits
                } else {
                    [None; 2]
                };
                backend.prepare_scan(scene.focus.as_deref(), ready, revision);
                if let Some(block) = scene.generated {
                    backend.present_with_aether(&input, block)?;
                } else {
                    backend.present(&input)?;
                }
                settled_aether = backend.aether_settled().then_some(scene.aether_revision);
                let next = match pending.take() {
                    Some(new) => Some(new),
                    None => match replies.try_recv() {
                        Ok(new) => Some(new),
                        Err(TryRecvError::Empty) => None,
                        Err(TryRecvError::Disconnected) => break,
                    },
                };
                ready = false;
                if let Some(new) = next {
                    if new.structure_changed(&scene) {
                        // Removed UI and protected controls must replace the old
                        // scene before it can be sampled for another scan.
                        backend.invalidate_scene()?;
                    } else if backend.scene_locked() {
                        pending = Some(new);
                        continue;
                    }
                    if new.invalidates(&scene) {
                        revision = revision.wrapping_add(1);
                    }
                    scene = new;
                    ready = true;
                }
            }
            Ok(())
        })();
        drop(requests);
        worker.thread().unpark();
        drop(replies);
        let drained = backend.finish();
        let worker = worker
            .join()
            .map_err(|_| anyhow::anyhow!("scene producer panicked"))?;
        worker.and(result).and(drained)
    })
}

// SPDX-License-Identifier: GPL-3.0-or-later
use crate::{ControllerRay, Eye, Texture, native::Pose};
use anyhow::Result;
use ash::vk;
use hyperspace_scene::spatial::RayFeedback;
use openxr as xr;
use std::rc::Rc;
use vultra_gpu::Gpu;
use xr_input_avatars::{DirectOptics, Model, load_models_for_target};

pub(crate) struct Controllers {
    models: [Model; 2],
    pub pass: vk::RenderPass,
    gpu: Rc<Gpu>,
    query_pool: vk::QueryPool,
    pending: [Option<(i64, u8)>; 2],
}

fn pose(p: Pose) -> xr::Posef {
    let [x, y, z, w] = p.rotation;
    xr::Posef {
        orientation: xr::Quaternionf { x, y, z, w },
        position: xr::Vector3f {
            x: p.position[0],
            y: p.position[1],
            z: p.position[2],
        },
    }
}

impl Controllers {
    pub fn new(gpu: Rc<Gpu>, pass: vk::RenderPass, atlas: Texture) -> Result<Self> {
        let optics = DirectOptics {
            view: atlas.view,
            sampler: atlas.sampler,
        };
        let models =
            load_models_for_target(gpu.clone(), pass, &mut Default::default(), Some(optics))?;
        let query_pool = unsafe {
            gpu.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::OCCLUSION)
                    .query_count(16),
                None,
            )?
        };
        Ok(Self {
            models,
            pass,
            gpu,
            query_pool,
            pending: [None; 2],
        })
    }

    // Only instrument a requested capture. Slots are read after their GPU fence
    // and only queries actually issued for a visible hand may be read.
    pub fn prepare_queries(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        frame: i64,
        capture: bool,
    ) -> Result<Option<(vk::QueryPool, u32)>> {
        let base = slot as u32 * 8;
        let device = &self.gpu.device;
        if let Some((previous, mask)) = self.pending[slot].take() {
            let mut covered = [0u64; 8];
            for (i, value) in covered.iter_mut().enumerate() {
                if mask & (1 << i) != 0 {
                    unsafe {
                        device.get_query_pool_results(
                            self.query_pool,
                            base + i as u32,
                            std::slice::from_mut(value),
                            vk::QueryResultFlags::TYPE_64,
                        )?;
                    }
                }
            }
            eprintln!(
                "DIRECT_CONTROLLER_COVERAGE frame={previous} left_eye={:?} right_eye={:?}",
                &covered[..4],
                &covered[4..]
            );
        }
        if !capture {
            return Ok(None);
        }
        unsafe {
            device.cmd_reset_query_pool(cmd, self.query_pool, base, 8);
        }
        self.pending[slot] = Some((frame, 0));
        Ok(Some((self.query_pool, base)))
    }

    pub fn submitted_queries(&mut self, slot: usize, hands: u8, visuals: u8) {
        if let Some((_, mask)) = &mut self.pending[slot] {
            let eye = (if visuals & 1 != 0 { hands } else { 0 })
                | (if visuals & 2 != 0 { hands << 2 } else { 0 });
            *mask = eye | eye << 4;
        }
    }

    pub fn draw(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        eyes: &[Eye; 2],
        hands: &[Option<ControllerRay>; 2],
        queries: Option<(vk::QueryPool, u32)>,
        mask: u8,
        hits: &[Option<RayFeedback>; 2],
    ) {
        for (eye_index, eye) in eyes.iter().enumerate() {
            let [angle_left, angle_right, angle_up, angle_down] = eye.fov.map(f32::atan);
            let view = xr::View {
                pose: pose(Pose {
                    rotation: eye.rotation,
                    position: eye.origin,
                }),
                fov: xr::Fovf {
                    angle_left,
                    angle_right,
                    angle_up,
                    angle_down,
                },
            };
            let rect = eye.viewport;
            unsafe {
                device.cmd_set_scissor(cmd, 0, &[rect]);
            }
            for channel in 0..3 {
                // Colour masks have independent optical geometry. Disjoint, descending depth
                // ranges preserve model self-occlusion without sharing depths across colours.
                let min_depth = (2 - channel) as f32 / 3.;
                let viewport = vk::Viewport {
                    x: rect.offset.x as f32,
                    y: rect.offset.y as f32,
                    width: rect.extent.width as f32,
                    height: rect.extent.height as f32,
                    min_depth,
                    max_depth: (3 - channel) as f32 / 3.,
                };
                unsafe {
                    device.cmd_set_viewport(cmd, 0, &[viewport]);
                }
                for beams in [false, true] {
                    if mask & (if beams { 2 } else { 1 }) == 0 {
                        continue;
                    }
                    for (side, hand) in hands.iter().enumerate() {
                        let Some(hand) = hand else {
                            continue;
                        };
                        let grip = pose(hand.grip);
                        let aim = pose(Pose {
                            position: hand.origin,
                            rotation: hand.aim_orientation,
                        });
                        unsafe {
                            let query = queries.filter(|_| channel == 1).map(|(p, base)| {
                                (
                                    p,
                                    base + (eye_index * 4 + usize::from(beams) * 2 + side) as u32,
                                )
                            });
                            if let Some((p, i)) = query {
                                device.cmd_begin_query(cmd, p, i, vk::QueryControlFlags::empty());
                            }
                            self.models[side].draw_channel(
                                cmd,
                                &view,
                                Some(grip),
                                Some(aim),
                                hand.controls_valid != 0 && hand.trigger >= 0.65,
                                hits[side].as_ref(),
                                beams,
                                eye_index * 3 + channel,
                            );
                            if let Some((p, i)) = query {
                                device.cmd_end_query(cmd, p, i);
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Drop for Controllers {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            self.gpu.device.destroy_query_pool(self.query_pool, None);
        }
    }
}

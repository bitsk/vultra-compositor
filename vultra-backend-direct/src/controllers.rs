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
        let models = load_models_for_target(gpu, pass, &mut Default::default(), Some(optics))?;
        Ok(Self { models, pass })
    }

    pub fn draw(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        eyes: &[Eye; 2],
        hands: &[Option<ControllerRay>; 2],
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
                        }
                    }
                }
            }
        }
    }
}

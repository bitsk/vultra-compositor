// SPDX-License-Identifier: GPL-3.0-or-later
// Included in renderer: layer ownership and Vulkan targets stay with Renderer.
#[derive(Clone, Copy)]
enum DrawPass {
    All,
    Window,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Presentation {
    Desktop,
    WindowProjection,
    WindowQuad,
}

impl Presentation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Desktop => "desktop-projection",
            Self::WindowProjection => "single-window-projection",
            Self::WindowQuad => "single-window-quad",
        }
    }
}

pub struct FocusQuad {
    pub frame: crate::spatial::Frame,
}
impl FocusQuad {
    pub fn pose(&self) -> xr::Posef {
        let n = self.frame.normal();
        let (sy, cy) = (n[0].atan2(n[2]) * 0.5).sin_cos();
        let (sp, cp) = (n[1].clamp(-1., 1.).asin() * 0.5).sin_cos();
        xr::Posef {
            orientation: xr::Quaternionf {
                x: -sp * cy,
                y: cp * sy,
                z: sp * sy,
                w: cp * cy,
            },
            position: xr::Vector3f {
                x: self.frame.position[0],
                y: self.frame.position[1],
                z: self.frame.position[2],
            },
        }
    }
    // Front-on sampling at the window's pixel resolution. Existing shader keeps
    // rounded alpha and converts tile sRGB premultiplication to linear light.
    // This is a texture bake, never a predicted eye pose or tracking observation.
    fn view(&self) -> xr::View {
        let mut pose = self.pose();
        let n = self.frame.normal();
        pose.position.x += n[0];
        pose.position.y += n[1];
        pose.position.z += n[2];
        let x = (self.frame.size[0] * 0.5).atan();
        let y = (self.frame.size[1] * 0.5).atan();
        xr::View {
            pose,
            fov: xr::Fovf {
                angle_left: -x,
                angle_right: x,
                angle_up: y,
                angle_down: -y,
            },
        }
    }
}

impl Renderer {
    pub fn quad_status(&self) -> serde_json::Value {
        serde_json::json!({"layer_count":1,"presentation":self.presentation().name(),
            "quad_texture_updates":self.quad_updates})
    }
    pub fn presentation(&self) -> Presentation {
        if self.focus_quad.is_some() {
            Presentation::WindowQuad
        } else if self.window_projection {
            Presentation::WindowProjection
        } else {
            Presentation::Desktop
        }
    }
    pub fn targets_mut(&mut self) -> &mut [Eye] {
        if self.focus_quad.is_some() {
            if self.quad_dirty {
                self.quad.as_mut_slice()
            } else {
                &mut []
            }
        } else {
            self.eyes.as_mut_slice()
        }
    }
    pub fn prepare_window(
        &mut self,
        session: &xr::Session<xr::Vulkan>,
        mode: Presentation,
        focused: Option<&str>,
        limits: [u32; 3],
        capture: bool,
    ) -> Result<()> {
        self.focus_quad = None;
        self.window_projection = false;
        let Some(focused) = focused else {
            // The previous frame has retired. Release the single-window swapchain
            // when its surface closes or loses layer eligibility.
            self.quad = None;
            return Ok(());
        };
        if mode == Presentation::Desktop || !self.ui_anchor_ready {
            return Ok(());
        }
        let [panel] = self.geometry.as_slice() else {
            return Ok(());
        };
        if panel.id.strip_prefix("window:") != Some(focused)
            || panel.frame.curve != 0.
            || panel.frame.right[1].abs() > 1e-5
        {
            return Ok(());
        }
        if mode == Presentation::WindowProjection {
            self.window_projection = true;
            return Ok(());
        }
        let (extent, changed) = match &panel.source {
            SurfaceSource::ImportedBuffer(id) => {
                let image = &self.dmabufs.external[id].image;
                (
                    image.size,
                    self.quad_external.as_ptr() != std::rc::Rc::as_ptr(image),
                )
            }
            SurfaceSource::PanelRaster
            | SurfaceSource::AnalyticGlass
            | SurfaceSource::ShadowMask => {
                let entry = &self.atlas_entries[&panel.id];
                (
                    vk::Extent2D {
                        width: entry.size.0,
                        height: entry.size.1,
                    },
                    self.quad_pixels.as_ptr() != Arc::as_ptr(&entry.pixels),
                )
            }
        };
        ensure!(
            extent.width <= limits[1] && extent.height <= limits[2],
            "single-window texture {}x{} exceeds runtime limit {}x{}",
            extent.width,
            extent.height,
            limits[1],
            limits[2]
        );
        let resized = self.quad.as_ref().is_none_or(|eye| eye.extent != extent);
        if resized {
            self.quad = Some(
                self.create_target(session, extent)
                    .context("create single-window swapchain")?,
            );
        }
        // A weak identity survives retirement without retaining client buffers.
        // Cache only the last image actually rendered and released to OpenXR.
        self.quad_dirty = capture || resized || changed;
        let mut frame = panel.frame;
        frame.position = crate::spatial::add(frame.position, self.ui_offset);
        self.focus_quad = Some(FocusQuad { frame });
        Ok(())
    }
    pub fn window_released(&mut self) {
        if self.focus_quad.is_some() && self.quad_dirty {
            let panel = &self.geometry[0];
            match &panel.source {
                SurfaceSource::ImportedBuffer(id) => {
                    self.quad_external = std::rc::Rc::downgrade(&self.dmabufs.external[id].image);
                    self.quad_pixels = Default::default();
                }
                SurfaceSource::PanelRaster
                | SurfaceSource::AnalyticGlass
                | SurfaceSource::ShadowMask => {
                    self.quad_pixels = Arc::downgrade(&self.atlas_entries[&panel.id].pixels);
                    self.quad_external = Default::default();
                }
            }
            self.quad_updates += 1;
        }
    }
    pub fn cancel_targets(&mut self) {
        if self.focus_quad.is_some() && self.quad_dirty {
            self.quad_pixels = std::sync::Weak::new();
            self.quad_external = Default::default();
        }
    }
}

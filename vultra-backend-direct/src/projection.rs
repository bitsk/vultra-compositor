// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Result, ensure};
use ash::vk;

pub(crate) const MAX_PROJECTIONS: usize = 2;

#[repr(C)]
pub(crate) struct NativeEye {
    orientation: [f32; 4],
    origin: [f32; 3],
    fov: [f32; 4],
    color: vk::ImageView,
    depth: vk::ImageView,
    color_rect: [f32; 4],
    depth_rect: [f32; 4],
    min_depth: f32,
    max_depth: f32,
    near_z: f32,
    far_z: f32,
}

#[repr(C)]
pub(crate) struct NativeProjection {
    pub(crate) display_ns: i64,
    pub(crate) session_id: u64,
    flags: u32,
    eyes: [NativeEye; 2],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(crate) struct ProjectedEye {
    rotation: [f32; 4],
    camera_origin: [f32; 4],
    fov: [f32; 4],
    color_rect: [f32; 4],
    depth_rect: [f32; 4],
    depth_mapping: [f32; 4],
    flags: [u32; 4],
}

impl ProjectedEye {
    /// The single-window compositor interpolates optical UVs in the current
    /// eye's coordinates. Compose the rotation and baseline once per eye.
    pub(crate) fn relative_to(mut self, eye: &crate::Eye) -> Self {
        use hyperspace_scene::spatial::{add, cross, dot, scale, sub};
        let [x, y, z, w] = self.rotation;
        let [a, b, c, d] = eye.rotation;
        let (p, q) = ([x, y, z], [a, b, c]);
        let [i, j, k] = add(add(scale(p, d), scale(q, w)), cross(p, q));
        self.rotation = [i, j, k, w * d - dot(p, q)];
        let [x, y, z, _] = self.camera_origin;
        let [x, y, z] = crate::optical_tiles::eye_space(eye, sub([x, y, z], eye.origin));
        self.camera_origin = [x, y, z, 0.];
        self
    }
}

#[derive(Clone,Copy)]
pub(crate) struct ProjectionFrame {
    pub(crate) projections: [[ProjectedEye; MAX_PROJECTIONS]; 2],
    pub(crate) views: [[(vk::ImageView, vk::ImageView); MAX_PROJECTIONS]; 2],
    pub(crate) count: usize,
}

impl ProjectionFrame {
    /// Interpret the provider ABI once, before either eye's command recording.
    pub(crate) fn from_native(layers: &[NativeProjection]) -> Result<Self> {
        ensure!(
            layers.len() <= MAX_PROJECTIONS,
            "OpenXR provider supplied {} layers, direct limit is {MAX_PROJECTIONS}",
            layers.len()
        );
        let mut frame = Self {
            projections: [[ProjectedEye::default(); MAX_PROJECTIONS]; 2],
            views: [[(vk::ImageView::null(), vk::ImageView::null()); MAX_PROJECTIONS]; 2],
            count: layers.len(),
        };
        for (index, layer) in layers.iter().enumerate() {
            ensure!(
                layer.flags & !7 == 0 && layer.display_ns > 0 && layer.session_id > 0,
                "OpenXR provider supplied invalid projection identity or flags"
            );
            for (view, eye) in layer.eyes.iter().enumerate() {
                ensure!(
                    eye.color != vk::ImageView::null()
                        && eye.fov[0] < eye.fov[1]
                        && eye.fov[3] < eye.fov[2],
                    "invalid OpenXR color view or fov"
                );
                let has_depth = eye.depth != vk::ImageView::null();
                if has_depth {
                    ensure!(
                        eye.min_depth >= 0.
                            && eye.max_depth <= 1.
                            && eye.min_depth < eye.max_depth
                            && eye.near_z > 0.
                            && eye.far_z > 0.
                            && eye.near_z != eye.far_z,
                        "invalid OpenXR depth frustum"
                    );
                }
                let [x, y, z, w] = eye.orientation;
                let [a, b, c] = eye.origin;
                frame.projections[view][index] = ProjectedEye {
                    rotation: [-x, -y, -z, w],
                    camera_origin: [a, b, c, 0.],
                    fov: eye.fov,
                    color_rect: eye.color_rect,
                    depth_rect: eye.depth_rect,
                    depth_mapping: if has_depth {
                        [
                            eye.min_depth,
                            (eye.max_depth - eye.min_depth).recip(),
                            eye.near_z.recip(),
                            eye.far_z.recip(),
                        ]
                    } else {
                        [0.; 4]
                    },
                    flags: [layer.flags, u32::from(has_depth), 0, 0],
                };
                frame.views[view][index] = (eye.color, eye.depth);
            }
        }
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyperspace_scene::spatial::{add, cross, dot, scale, sub};

    #[test]
    fn relative_projection_preserves_submitted_ray_and_depth_baseline() {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let eye = crate::Eye {
            rotation: [0., h, 0., h],
            origin: [0.16, -0.24, 0.08],
            fov: [-1., 1., 1., -1.],
            panel_rotation: [1., 0., 0., 1.],
            viewport: Default::default(),
            first_index: 0,
            index_count: 0,
        };
        let p = ProjectedEye {
            rotation: [h, 0., 0., h],
            camera_origin: [0.12, 0.14, -0.31, 0.],
            ..Default::default()
        };
        let relative = p.relative_to(&eye);
        let rotate = |q: [f32; 4], r| {
            let [x, y, z, w] = q;
            let v = [x, y, z];
            add(r, scale(cross(v, add(cross(v, r), scale(r, w))), 2.))
        };
        let [x, y, z, _] = relative.camera_origin;
        for ray in [[0.8, -0.35, -1.], [-0.7, 0.42, -1.], [0., 0., -1.]] {
            let world = rotate(eye.rotation, ray);
            let delta = sub(rotate(p.rotation, world), rotate(relative.rotation, ray));
            assert!(dot(delta, delta) < 1e-12);
            let [a, b, c, _] = p.camera_origin;
            assert!((dot(sub([a, b, c], eye.origin), world) - dot([x, y, z], ray)).abs() < 1e-6);
        }
    }
}

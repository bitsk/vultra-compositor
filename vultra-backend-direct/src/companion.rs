// SPDX-License-Identifier: GPL-3.0-or-later
//! Optical intersections of the canonical skin facets, ellipsoids and halo.
use crate::scene::{Eye, Surface, SurfaceEffect};
use anyhow::{Context, Result};
use ash::vk;
use hyperspace_scene::backend::CompanionScene;
use hyperspace_scene::spatial::Frame;
use std::rc::Rc;
use vultra_gpu::{Buffer, Gpu};
use xr_agent_avatar::{Model, Presentation, mesh};

type Lane = [f32; 4];

pub(crate) struct Meshes {
    pub buffer: Buffer,
    size: u64,
    roots: [u32; 6],
    faces: [Vec<[[f32; 3]; 3]>; 6],
}

impl Meshes {
    pub fn new(gpu: Rc<Gpu>) -> Result<Self> {
        let mut lanes = Vec::new();
        let mut roots = [0; 6];
        let mut faces: [Vec<_>; 6] = Default::default();
        for model in Model::ALL {
            roots[model as usize] = lanes.len() as u32;
            if model == Model::Halo {
                pack_halo(&mut lanes);
            } else {
                pack_body(&mut lanes, model);
                faces[model as usize] = mesh::facets(model)
                    .chunks_exact(3)
                    .map(|tri| std::array::from_fn(|i| tri[i][..3].try_into().unwrap()))
                    .collect();
            }
        }
        let data = unsafe { crate::bytes(&lanes) };
        let size = data.len() as u64;
        let buffer = Buffer::host(gpu, size, vk::BufferUsageFlags::STORAGE_BUFFER)
            .context("allocate calibrated companion meshes")?;
        buffer
            .write(data)
            .context("upload calibrated companion meshes")?;
        Ok(Self {
            buffer,
            size,
            roots,
            faces,
        })
    }

    pub(super) fn project_faces(
        &self,
        scene: &mut crate::scene::Scene,
        eye: &Eye,
        surfaces: &[Surface],
        bounds: &[[f32; 4]; crate::MAX_SURFACES],
    ) {
        for (i, surface) in surfaces.iter().enumerate() {
            let SurfaceEffect::Mesh {
                radius,
                root,
                progress: None,
                ..
            } = surface.effect
            else {
                continue;
            };
            let Some(index) = self.roots.iter().position(|&r| r == root) else {
                continue;
            };
            let faces = &self.faces[index];
            if faces.is_empty() || faces.len() > 32 {
                continue;
            }
            scene.face_grid_owner[0] = i as i32;
            scene.face_cells = project_face_cells(eye, surface.frame, radius, bounds[i], faces);
            break;
        }
    }

    pub fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.buffer.handle)
            .range(self.size)
    }

    pub fn append(
        &self,
        view: CompanionScene<'_>,
        eyes: &[Eye; 2],
        surfaces: &mut Vec<Surface>,
    ) -> Option<Presentation> {
        let eyes = eyes.each_ref().map(|eye| xr_agent_avatar::Eye {
            position: eye.origin,
            orientation: eye.rotation,
            fov: eye.fov.map(f32::atan),
        });
        let obstacles = surfaces.iter().filter(|surface| surface.frame.size[0] >= 0.25 && surface.frame.size[1] >= 0.10).map(|s| s.frame);
        let pose = xr_agent_avatar::present_avoiding(view, eyes, obstacles)?;
        surfaces.push(self.surface(pose, pose.model, pose.radius_m, None));
        if let Some(progress) = pose.halo_progress {
            surfaces.push(self.surface(pose, Model::Halo, pose.radius_m * 1.28, Some(progress)));
        }
        Some(pose)
    }

    fn surface(
        &self,
        pose: Presentation,
        model: Model,
        radius: f32,
        progress: Option<f32>,
    ) -> Surface {
        let yaw = pose.yaw_rad
            + if pose.deictic && model == Model::Bird {
                -0.33
            } else {
                0.12
            };
        Surface {
            footer_plane: None,
            frame: Frame::new(
                pose.position,
                [2. * radius; 2],
                [1.; 2],
                [0., yaw.to_degrees(), 0.],
            ),
            corner_radius_px: 0.,
            island: None,
            coverage: Default::default(),
            glass_edge: false,
            tint: [1.; 4],
            texture: None,
            effect: SurfaceEffect::Mesh {
                radius,
                root: self.roots[model as usize],
                progress,
                opacity: mesh::opacity(model),
            },
        }
    }
}

// Store the original inner and outer points, including the distinct final
// seam vertices. The shader only needs the two triangles of the hit sector.
fn pack_halo(lanes: &mut Vec<Lane>) {
    let inner_apothem =
        mesh::HALO_INNER_RADIUS * (std::f32::consts::PI / mesh::HALO_SECTORS as f32).cos();
    lanes.push([
        mesh::HALO_PLANE_Z,
        inner_apothem,
        mesh::HALO_OUTER_RADIUS,
        mesh::HALO_SECTORS as f32,
    ]);
    let vertices = mesh::vertices(Model::Halo);
    for pair in vertices.chunks_exact(6) {
        lanes.push([pair[0][0], pair[0][1], pair[5][0], pair[5][1]]);
    }
    let end = &vertices[vertices.len() - 6..];
    lanes.push([end[1][0], end[1][1], end[2][0], end[2][1]]);
}

/// Each smooth component has an analytic quadric. Each flat face carries
/// its plane, two barycentric covectors, material and original facet normal.
fn pack_body(lanes: &mut Vec<Lane>, model: Model) {
    use hyperspace_scene::spatial::{dot, scale, sub};
    let root = lanes.len();
    lanes.push([0.; 4]);
    let ellipses = mesh::ellipsoids(model);
    for e in ellipses {
        lanes.push(crate::scene::lane(e.center, e.glaze));
        lanes.push(crate::scene::lane(e.axes.map(f32::recip), 0.));
    }
    let faces = mesh::facets(model);
    let start = lanes.len();
    for triangle in faces.chunks_exact(3) {
        let point = |i: usize| <[f32; 3]>::try_from(&triangle[i][0..3]).unwrap();
        let a = point(0);
        let e = sub(point(1), a);
        let f = sub(point(2), a);
        let ee = dot(e, e);
        let ff = dot(f, f);
        let ef = dot(e, f);
        let det = ee * ff - ef * ef;
        let u = scale(sub(scale(e, ff), scale(f, ef)), 1. / det);
        let v = scale(sub(scale(f, ee), scale(e, ef)), 1. / det);
        let normal = triangle[0][3..6].try_into().unwrap();
        lanes.push(crate::scene::lane(normal, dot(a, normal)));
        lanes.push(crate::scene::lane(u, -dot(u, a)));
        lanes.push(crate::scene::lane(v, -dot(v, a)));
        lanes.push([triangle[0][6], 0., 0., 0.]);
    }
    lanes[root] = [
        (root + 1) as f32,
        ellipses.len() as f32,
        start as f32,
        (faces.len() / 3) as f32,
    ];
}

/// The enclosing halo supplies the scissor and calibration mesh for both draws.
pub(super) fn enclosing_halo(surfaces: &[Surface]) -> Option<(usize, usize)> {
    let [a, b] = surfaces else { return None };
    if a.frame.position != b.frame.position {
        return None;
    }
    let mesh = |s: &Surface| match s.effect {
        SurfaceEffect::Mesh {
            radius, progress, ..
        } => Some((radius, progress.is_some())),
        _ => None,
    };
    match (mesh(a)?, mesh(b)?) {
        ((r, true), (s, false)) if r >= s => Some((0, 1)),
        ((r, false), (s, true)) if s >= r => Some((1, 0)),
        _ => None,
    }
}

/// Conservative 8×8 bins in this eye's optical UV, indexed independently by
/// each colour ray. A near-plane crossing retains the triangle in every bin.
fn project_face_cells(
    eye: &Eye,
    frame: Frame,
    radius: f32,
    bounds: [f32; 4],
    faces: &[[[f32; 3]; 3]],
) -> [[u32; 4]; 16] {
    use crate::optical_tiles::eye_space;
    use hyperspace_scene::spatial::{add, cross, dot, scale, sub};
    let center = eye_space(eye, sub(frame.position, eye.origin));
    let basis = [frame.right, scale(frame.down, -1.), frame.normal()]
        .map(|v| scale(eye_space(eye, v), radius));
    let [l, r, u, d] = eye.fov;
    let cell_scale = [8. / (bounds[2] - bounds[0]), 8. / (bounds[3] - bounds[1])];
    let mut cells = [[0; 4]; 16];
    for (i, tri) in faces.iter().enumerate() {
        let [a, b, c] = tri.map(|v| {
            add(
                center,
                add(
                    scale(basis[0], v[0]),
                    add(scale(basis[1], v[1]), scale(basis[2], v[2])),
                ),
            )
        });
        let n = cross(sub(b, a), sub(c, a));
        if dot(n, a) > 1e-6 * radius * radius {
            continue;
        }
        let mask = 1u32 << i;
        let mut lo = [8i32; 2];
        let mut hi = [-1i32; 2];
        for p in [a, b, c] {
            if p[2] >= -1e-4 {
                lo = [0; 2];
                hi = [7; 2];
                break;
            }
            let uv = [(p[0] / -p[2] - l) / (r - l), (p[1] / -p[2] - u) / (d - u)];
            for k in 0..2 {
                // Guard CPU vs shader association at a shared optical boundary.
                let q = (uv[k] - bounds[k]) * cell_scale[k];
                lo[k] = lo[k].min((q - 0.002).floor() as i32);
                hi[k] = hi[k].max((q + 0.002).floor() as i32);
            }
        }
        for y in lo[1].clamp(0, 7)..=hi[1].clamp(0, 7) {
            for x in lo[0].clamp(0, 7)..=hi[0].clamp(0, 7) {
                let j = (8 * y + x) as usize;
                cells[j / 4][j % 4] |= mask;
            }
        }
    }
    cells
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optical_tiles::eye_space;
    use hyperspace_scene::spatial::{add, cross, dot, scale, sub};

    #[test]
    fn both_eyes_keep_every_visible_canonical_face_inside_its_ray_bin() {
        for model in [Model::Bird, Model::Crystal] {
            let faces: Vec<_> = mesh::facets(model)
                .chunks_exact(3)
                .map(|tri| std::array::from_fn(|i| tri[i][..3].try_into().unwrap()))
                .collect();
            for yaw in [-53., 0., 47.] {
                let radius = 0.07;
                let frame =
                    Frame::new([0.4, -0.17, -1.7], [2. * radius; 2], [1.; 2], [0., yaw, 0.]);
                for x in [-0.032, 0.032] {
                    let eye = Eye {
                        rotation: [0., 0., 0., 1.],
                        origin: [x, 0., 0.],
                        fov: [-1., 1., 1., -1.],
                        panel_rotation: [0., 1., -1., 0.],
                        viewport: Default::default(),
                        first_index: 0,
                        index_count: 0,
                    };
                    let center = eye_space(&eye, sub(frame.position, eye.origin));
                    let uv = |p: [f32; 3]| [(p[0] / -p[2] + 1.) / 2., (1. - p[1] / -p[2]) / 2.];
                    let [u, v] = uv(center);
                    let bounds = [u - 0.03, v - 0.03, u + 0.03, v + 0.03];
                    let cells = project_face_cells(&eye, frame, radius, bounds, &faces);
                    let mut tested = 0;
                    for (i, tri) in faces.iter().enumerate() {
                        let [a, b, c] = tri.map(|v| {
                            add(
                                center,
                                scale(
                                    add(
                                        scale(frame.right, v[0]),
                                        add(scale(frame.down, -v[1]), scale(frame.normal(), v[2])),
                                    ),
                                    radius,
                                ),
                            )
                        });
                        if dot(cross(sub(b, a), sub(c, a)), a) >= 0. {
                            continue;
                        }
                        for k in 0..=8 {
                            for j in 0..=8 - k {
                                let p = add(
                                    a,
                                    add(
                                        scale(sub(b, a), k as f32 / 8.),
                                        scale(sub(c, a), j as f32 / 8.),
                                    ),
                                );
                                let g = uv(p);
                                let idx = |axis: usize| {
                                    (8. * (g[axis] - bounds[axis])
                                        / (bounds[axis + 2] - bounds[axis]))
                                        .clamp(0., 7.) as usize
                                };
                                let id = idx(1) * 8 + idx(0);
                                assert_ne!(cells[id / 4][id % 4] & (1u32 << i), 0);
                                tested += 1;
                            }
                        }
                    }
                    assert!(tested > 100);
                    assert!(cells.iter().flatten().all(|v| v.count_ones() < 24));
                }
            }
        }
    }
}

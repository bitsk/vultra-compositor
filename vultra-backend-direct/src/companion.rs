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
}

impl Meshes {
    pub fn new(gpu: Rc<Gpu>) -> Result<Self> {
        let mut lanes = Vec::new();
        let mut roots = [0; 6];
        for model in Model::ALL {
            roots[model as usize] = lanes.len() as u32;
            if model == Model::Halo {
                pack_halo(&mut lanes);
            } else {
                pack_body(&mut lanes, model);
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
        })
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
        let pose = xr_agent_avatar::present(view, eyes)?;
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

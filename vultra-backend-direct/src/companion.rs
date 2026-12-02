// SPDX-License-Identifier: GPL-3.0-or-later
//! Stackless BVH of the same static skin triangles used by the OpenXR renderer.
use crate::scene::{Eye, Surface, SurfaceEffect};
use anyhow::{Context, Result};
use ash::vk;
use hyperspace_scene::backend::CompanionScene;
use hyperspace_scene::spatial::Frame;
use std::rc::Rc;
use vultra_gpu::{Buffer, Gpu};
use xr_agent_avatar::{Model, Presentation, mesh};

type Vertex = [f32; 7];
type Triangle = [Vertex; 3];
type Lane = [f32; 4];

pub(crate) struct Meshes {
    pub buffer: Buffer,
    size: u64,
    roots: [u32; 6],
}

impl Meshes {
    pub fn new(gpu: Rc<Gpu>) -> Result<Self> {
        let mut triangles = Vec::new();
        let mut lanes = vec![[0.; 4]];
        let mut roots = [0; 6];
        for model in Model::ALL {
            roots[model as usize] = lanes.len() as u32;
            match model {
                Model::Halo => pack_halo(&mut lanes),
                Model::Porcelain => {
                    // Each original component is convex inside its analytic ellipsoid.
                    // A matching bound leads to the original triangles and materials.
                    let start = lanes.len();
                    lanes[0][1] = start as f32;
                    lanes[0][2] = mesh::PORCELAIN_PARTS.len() as f32;
                    lanes.resize(start + 2 * mesh::PORCELAIN_PARTS.len(), [0.; 4]);
                    for (i, part) in mesh::PORCELAIN_PARTS.iter().enumerate() {
                        lanes[start + i * 2] = crate::scene::lane(part.center, lanes.len() as f32);
                        lanes[start + i * 2 + 1] =
                            crate::scene::lane(part.axes.map(f32::recip), 0.);
                        pack_bvh(&mut lanes, &mut triangles, part.vertices());
                    }
                }
                _ => pack_bvh(&mut lanes, &mut triangles, mesh::vertices(model)),
            }
        }
        lanes[0][0] = lanes.len() as f32;
        for triangle in triangles {
            for [x, y, z, nx, ny, nz, material] in triangle {
                lanes.push([x, y, z, material]);
                lanes.push([nx, ny, nz, 0.]);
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

fn pack_bvh(lanes: &mut Vec<Lane>, triangles: &mut Vec<Triangle>, vertices: Vec<Vertex>) {
    let mut items: Vec<_> = vertices
        .chunks_exact(3)
        .map(|triangle| [triangle[0], triangle[1], triangle[2]])
        .collect();
    build(lanes, triangles, &mut items);
}

fn build(lanes: &mut Vec<Lane>, triangles: &mut Vec<Triangle>, items: &mut [Triangle]) {
    let index = lanes.len();
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for vertex in items.iter().flatten() {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(vertex[axis]);
            hi[axis] = hi[axis].max(vertex[axis]);
        }
    }
    lanes.extend([[0.; 4]; 2]);
    let leaf = if let [triangle] = items {
        triangles.push(*triangle);
        triangles.len() as f32
    } else {
        let axis = (0..3)
            .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
            .expect("mesh bounds have three dimensions");
        let centroid = |item: &Triangle| item[0][axis] + item[1][axis] + item[2][axis];
        let middle = items.len() / 2;
        items.select_nth_unstable_by(middle, |a, b| centroid(a).total_cmp(&centroid(b)));
        let (left, right) = items.split_at_mut(middle);
        build(lanes, triangles, left);
        build(lanes, triangles, right);
        0.
    };
    lanes[index] = crate::scene::lane(lo.map(|x| x - 1e-6), lanes.len() as f32);
    lanes[index + 1] = crate::scene::lane(hi.map(|x| x + 1e-6), leaf);
}

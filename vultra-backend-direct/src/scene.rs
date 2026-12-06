// SPDX-License-Identifier: GPL-3.0-or-later
use crate::AetherUniformBlock;
use crate::projection::{MAX_PROJECTIONS, ProjectedEye};
use anyhow::{Result, ensure};
use ash::vk;
use hyperspace_scene::coverage::{AlphaCoverage, SampleEncoding};
use hyperspace_scene::spatial::{Frame, cross, sub};

pub const MAX_SURFACES: usize = 12;
#[derive(Clone, Copy)]
pub struct Eye {
    pub rotation: [f32; 4],
    pub origin: [f32; 3],
    /// Tangents in optical space: left, right, up, down.
    pub fov: [f32; 4],
    pub panel_rotation: [f32; 4],
    pub viewport: vk::Rect2D,
    pub first_index: u32,
    pub index_count: u32,
}

pub(crate) fn lane([x, y, z]: [f32; 3], w: f32) -> [f32; 4] {
    [x, y, z, w]
}
impl Eye {
    pub(crate) fn push(&self) -> [[f32; 4]; 4] {
        [
            self.rotation,
            lane(self.origin, 0.),
            self.fov,
            self.panel_rotation,
        ]
    }

    pub(super) fn visible(&self, f: Frame) -> bool {
        // Arc length bounds chord distance for every cylindrical point, so this
        // sphere may retain extra geometry but can never cut a visible corner.
        let radius = f.size[0].hypot(f.size[1]) * 0.5;
        let v = sub(f.position, self.origin);
        let [x, y, z, w] = self.rotation;
        let inverse = [-x, -y, -z];
        let t = cross(inverse, v);
        let s = cross(inverse, t);
        let c: [f32; 3] = std::array::from_fn(|i| v[i] + 2. * (w * t[i] + s[i]));
        let [left, right, up, down] = self.fov;
        [
            -c[2] + radius,
            c[0] + left * c[2] + radius * left.hypot(1.),
            -c[0] - right * c[2] + radius * right.hypot(1.),
            c[1] + down * c[2] + radius * down.hypot(1.),
            -c[1] - up * c[2] + radius * up.hypot(1.),
        ]
        .into_iter()
        .all(|d| d >= 0.)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Texture {
    pub chroma: Option<vk::ImageView>,
    pub view: vk::ImageView,
    /// Anisotropic sampler prepared by the owner of this shader-readable source.
    pub sampler: vk::Sampler,
}
#[derive(Clone, Copy)]
pub struct Panorama {
    pub texture: Texture,
    pub blend: f32,
    pub yaw_radians: f32,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslandPatch {
    pub(crate) id: u64,
    pub(crate) stationary: bool,
    // Half-open UV rectangle relative to the batch's common optical frame.
    pub(crate) uv: [f32; 4],
}

impl IslandPatch {
    pub fn new(id: u64, stationary: bool) -> Self {
        Self {
            id,
            stationary,
            uv: [0., 0., 1., 1.],
        }
    }
}

#[derive(Clone, Copy)]
pub struct Surface {
    pub footer_plane: Option<usize>,
    pub frame: Frame,
    pub corner_radius_px: f32,
    /// Shared material coordinates for adjacent, undecorated analytical patches.
    pub island: Option<IslandPatch>,
    pub coverage: AlphaCoverage,
    pub glass_edge: bool,
    pub tint: [f32; 4],
    /// None denotes analytical glass, which consumes no texture slot.
    pub texture: Option<Texture>,
    pub effect: SurfaceEffect,
}

#[derive(Clone, Copy, Default)]
pub enum SurfaceEffect {
    #[default]
    None,
    DeicticRim(f32),
    Mesh {
        radius: f32,
        root: u32,
        progress: Option<f32>,
        opacity: f32,
    },
}

impl SurfaceEffect {
    pub fn deixis(surface: &str, target: Option<&str>, time_ns: i64) -> Self {
        if target.is_some() && surface.strip_prefix("window:") == target {
            let phase = time_ns.rem_euclid(4_000_000_000) as f32 * (std::f32::consts::TAU / 4e9);
            Self::DeicticRim(phase)
        } else {
            Self::None
        }
    }
}

impl Surface {
    pub(crate) fn volume_radius(self) -> Option<f32> {
        match self.effect {
            SurfaceEffect::Mesh { radius, .. } => Some(radius),
            _ => None,
        }
    }

    pub(crate) fn bounds_frame(&self) -> Frame {
        let Some(patch) = self.island else {
            return self.frame;
        };
        if patch.uv == [0., 0., 1., 1.] {
            return self.frame;
        }
        let [u, v, r, b] = patch.uv;
        let [w, h] = self.frame.logical;
        self.frame
            .curved_rect([u * w, v * h, (r - u) * w, (b - v) * h], 0.)
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(crate) struct Shape {
    center_radius: [f32; 4],
    right_width: [f32; 4],
    down_height: [f32; 4],
    pixels: [f32; 4],
    material: [f32; 4],
    tint: [f32; 4],
    effect: [f32; 4],
}
#[repr(C, align(16))]
pub(crate) struct Scene {
    theme: AetherUniformBlock,
    settings: [f32; 4],
    shapes: [Shape; MAX_SURFACES],
    projected_bounds: [[f32; 4]; MAX_SURFACES],
    projections: [ProjectedEye; MAX_PROJECTIONS],
    pub(crate) camera: crate::qsp1::CameraEye,
    pub(crate) face_grid_owner: [i32; 4],
    pub(crate) face_cells: [[u32; 4]; 16],
    colour_rects: [[[f32; 4]; 2]; MAX_SURFACES],
    constant_rgb: [[f32; 4]; MAX_SURFACES],
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibilityStats {
    pub outside_both_eyes: usize,
    pub depth_planes: usize,
    pub joined_static_patches: usize,
    pub occluded: [usize; 2],
    pub generic_windows: usize,
    pub planar_windows: usize,
    pub opaque_cores: usize,
    pub full_rgb_windows: usize,
    pub culled_scissor_pixels: u64,
    pub union_culled_pixels: u64,
    pub opaque_colour_pixels: u64,
    pub constant_field_pixels: u64,
    pub constant_triangle_pixels: u64,
    pub visible: usize,
    pub overwrites_panel: bool,
    pub optical_draws: usize,
    pub ordered_draws: usize,
    pub split_draws: usize,
    pub rank_draws: usize,
    pub submitted_indices: u64,
    pub busiest_region: usize,
    pub surface_pixels: [u64; 2],
    pub sky_pixels: [u64; 2],
}

impl Scene {
    /// Interior of a constant colour proof with room for a coarse fragment
    /// crossing its boundary. The shader stored this rectangle in panel pixels.
    pub(crate) fn constant_interiors(&self, surface: usize) -> impl Iterator<Item = vk::Rect2D> {
        self.colour_rects[surface].into_iter().filter_map(|r| {
            let [x, y, right, bottom] = r.map(|v| v as i32);
            let (x, y) = (x + 4, y + 4);
            let (width, height) = (right - 4 - x, bottom - 4 - y);
            (width > 0 && height > 0).then_some(vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D { width: width as u32, height: height as u32 },
            })
        })
    }

    pub(crate) fn set_constant_colour(
        &mut self,
        i: usize,
        s: &Surface,
        rects: [Option<vk::Rect2D>; 2],
    ) {
        if rects.iter().all(Option::is_none) {
            return;
        }
        self.shapes[i].effect[3] = 1.;
        for (out, r) in self.colour_rects[i].iter_mut().zip(rects) {
            if let Some(r) = r {
                let x = r.offset.x;
                let y = r.offset.y;
                *out = [
                    x as f32,
                    y as f32,
                    (x + r.extent.width as i32) as f32,
                    (y + r.extent.height as i32) as f32,
                ];
            }
        }
        for c in 0..3 {
            let v = f32::from(s.coverage.constant_rgb[c]) / 255.;
            let linear = if s.coverage.encoding
                == hyperspace_scene::coverage::SampleEncoding::SrgbPremultiplied
            {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            } else {
                v
            };
            self.constant_rgb[i][c] = linear * s.tint[c];
        }
        self.constant_rgb[i][3] = 1.;
    }

    pub(crate) fn set_projections(
        &mut self,
        values: [ProjectedEye; MAX_PROJECTIONS],
        count: usize,
    ) {
        self.projections = values;
        self.settings[2] = count as f32;
    }

    pub(crate) fn visible(
        eyes: &[Eye; 2],
        surfaces: &[Surface],
    ) -> (Vec<Surface>, VisibilityStats) {
        let mut stats = VisibilityStats::default();
        let mut visible = Vec::with_capacity(surfaces.len());
        let prepared = crate::static_islands::prepare(surfaces);
        let sources = prepared.as_deref().unwrap_or(surfaces);
        stats.joined_static_patches = surfaces.len() - sources.len();
        for &surface in sources {
            if eyes.iter().any(|eye| eye.visible(surface.bounds_frame())) {
                visible.push(surface);
            } else {
                stats.outside_both_eyes += 1;
            }
        }
        stats.visible = visible.len();
        let mut footer_ids = std::collections::BTreeSet::new();
        stats.depth_planes = visible.iter().filter(|s| s.footer_plane.is_none_or(|id| footer_ids.insert(id))).count();
        (visible, stats)
    }
    pub(crate) fn pack(
        surfaces: &[Surface],
        projected_bounds: [[f32; 4]; MAX_SURFACES],
        theme: &AetherUniformBlock,
        panorama: Option<Panorama>,
    ) -> Result<(Self, Vec<Texture>)> {
        ensure!(
            surfaces.len() <= MAX_SURFACES,
            "direct optical region exceeds {MAX_SURFACES} surfaces"
        );
        let mut scene = Scene {
            theme: *theme,
            settings: [0.; 4],
            shapes: [Shape::default(); MAX_SURFACES],
            projected_bounds,
            projections: [ProjectedEye::default(); MAX_PROJECTIONS],
            camera: Default::default(),
            face_grid_owner: [-1; 4],
            face_cells: [[0; 4]; 16],
            colour_rects: Default::default(),
            constant_rgb: Default::default(),
        };
        let mut sources = Vec::with_capacity(surfaces.len());
        for (i, s) in surfaces.iter().enumerate() {
            let index = if let Some(texture) = s.texture {
                sources.push(texture);
                (sources.len() - 1) as f32
            } else {
                -1.
            };
            scene.shapes[i] = Shape {
                center_radius: lane(s.frame.position, s.frame.curve),
                right_width: lane(s.frame.right, s.frame.size[0]),
                down_height: lane(s.frame.down, s.frame.size[1]),
                pixels: [
                    s.frame.logical[0],
                    s.frame.logical[1],
                    s.corner_radius_px
                        .clamp(0., s.frame.logical[0].min(s.frame.logical[1]) * 0.5),
                    s.coverage.texel_uv,
                ],
                material: [
                    index,
                    (u32::from(s.glass_edge)
                        | if s.texture.is_some_and(|t| t.chroma.is_some()) { 8 } else { 0 }
                        | match s.coverage.encoding {
                            SampleEncoding::LinearPremultiplied => 0,
                            SampleEncoding::Opaque => 2,
                            // Keep the encoded-space filtering contract, including
                            // for ARGB clients that declare the entire buffer opaque.
                            SampleEncoding::SrgbPremultiplied if s.coverage.solid == [u32::MAX; 2] => 6,
                            SampleEncoding::SrgbPremultiplied => 4,
                        }) as f32,
                    f32::from_bits(s.coverage.empty[0]),
                    f32::from_bits(s.coverage.empty[1]),
                ],
                tint: s.tint,
                effect: match s.effect {
                    SurfaceEffect::None => [0.; 4],
                    SurfaceEffect::DeicticRim(phase) => [-1., phase, 0., 0.],
                    SurfaceEffect::Mesh {
                        radius,
                        root,
                        progress,
                        opacity,
                    } => [radius, root as f32, progress.unwrap_or(-1.), opacity],
                },
            };
            if let Some(p) = s
                .island
                .filter(|_| s.texture.is_none() && !s.glass_edge && s.corner_radius_px == 0.)
            {
                let shape = &mut scene.shapes[i];
                shape.material[0] = -2.;
                shape.material[2..].copy_from_slice(&p.uv[..2]);
                shape.pixels[..2].copy_from_slice(&p.uv[2..]);
            }
        }
        if let Some(p) = panorama {
            ensure!(
                (0.0..=1.).contains(&p.blend),
                "panorama blend outside [0,1]"
            );
            if p.blend > 0. {
                scene.settings[1] = p.blend;
                scene.settings[3] = p.yaw_radians;
            }
        }
        scene.settings[0] = surfaces.len() as f32;
        Ok((scene, sources))
    }
}

#[cfg(test)]
mod colour_rectangle_tests {
    use super::*;

    #[test]
    fn constant_triangle_leaves_coarse_sample_guards_and_rounded_edges() {
        let theme = AetherUniformBlock {
            sky: [[0.; 4]; 3], glass: [0.; 4], foreground: [0.; 4],
            accent: [0.; 4], optics: [0.; 4],
        };
        let (mut scene, _) = Scene::pack(&[], [[0.; 4]; MAX_SURFACES], &theme, None).unwrap();
        scene.colour_rects[0] = [[19., 23., 744., 589.], [750., 20., 758., 35.]];
        let rects: Vec<_> = scene.constant_interiors(0).collect();
        assert_eq!(rects.len(), 1);
        assert_eq!(rects[0].offset, vk::Offset2D { x: 23, y: 27 });
        assert_eq!(rects[0].extent, vk::Extent2D { width: 717, height: 558 });
        assert_eq!(scene.constant_interiors(1).count(), 0);
    }
}

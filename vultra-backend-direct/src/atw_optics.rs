// SPDX-License-Identifier: GPL-3.0-or-later
//! Rasterize the inverse of each calibrated subpixel mesh once, in optical
//! coordinates. The table stores native panel coordinates, not scene colours.
use crate::native::Optics;
use anyhow::{Result, ensure};

pub(crate) const DIM: usize = 384;
pub(crate) fn inverse(
    vertices: &[[f32; 8]],
    indices: &[u32],
    optics: &[Optics; 2],
) -> Result<(Vec<[u16; 2]>, f32)> {
    // A one-texel border includes the nearest outside-lens vertices in the
    // local derivative. Identity reprojection cancels the table quantization.
    let side = DIM as f32;
    let mut table = vec![[0u16; 2]; DIM * DIM * 6];
    let mut max_slope = 0.;
    for (eye, o) in optics.iter().enumerate() {
        let strip = &indices[o.first_index as usize..(o.first_index + o.index_count) as usize];
        for c in 0..3 {
            let image = &mut table[(eye * 3 + c) * DIM * DIM..(eye * 3 + c + 1) * DIM * DIM];
            let mut count = 0;
            let mut known = vec![false; DIM * DIM];
            for t in strip.windows(3) {
                if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                    continue;
                }
                let v = [
                    &vertices[t[0] as usize],
                    &vertices[t[1] as usize],
                    &vertices[t[2] as usize],
                ];
                let uv = |i: usize| [v[i][2 + 2 * c] * side - 0.5, v[i][3 + 2 * c] * side - 0.5];
                let [a, b, d] = [uv(0), uv(1), uv(2)];
                let e = [b[0] - a[0], b[1] - a[1]];
                let f = [d[0] - a[0], d[1] - a[1]];
                let det = e[0] * f[1] - e[1] * f[0];
                if det.abs() < 1.0e-9 {
                    continue;
                }
                let lo = |j: usize| a[j].min(b[j]).min(d[j]).ceil().max(0.) as usize;
                let hi = |j: usize| a[j].max(b[j]).max(d[j]).floor().clamp(-1., side - 1.) as isize;
                for y in lo(1) as isize..=hi(1) {
                    for x in lo(0) as isize..=hi(0) {
                        let q = [x as f32 - a[0], y as f32 - a[1]];
                        let s = (q[0] * f[1] - q[1] * f[0]) / det;
                        let t = (e[0] * q[1] - e[1] * q[0]) / det;
                        if s < -1.0e-5 || t < -1.0e-5 || s + t > 1.00001 {
                            continue;
                        }
                        let pos =
                            |k: usize| v[0][k] + s * (v[1][k] - v[0][k]) + t * (v[2][k] - v[0][k]);
                        let p = [pos(0), pos(1)];
                        let [aa, bb, cc, dd] = o.rotation;
                        image[y as usize * DIM + x as usize] =
                            [aa * p[0] + cc * p[1], bb * p[0] + dd * p[1]]
                                .map(|n| ((n * 0.5 + 0.5).clamp(0., 1.) * 65535.).round() as u16);
                        known[y as usize * DIM + x as usize] = true;
                        count += 1;
                    }
                }
            }
            ensure!(count > 0, "empty inverse optical grid");
            // Extend the calibrated boundary to the unsampled edge of the LUT.
            // This avoids a discontinuity and gives a conservative global bound
            // on the displacement of a bilinearly interpolated history lookup.
            let mut queue: std::collections::VecDeque<_> = known
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| v.then_some(i))
                .collect();
            while let Some(i) = queue.pop_front() {
                let x = i % DIM;
                let y = i / DIM;
                for j in [
                    if x > 0 { i - 1 } else { i },
                    if x + 1 < DIM { i + 1 } else { i },
                    if y > 0 { i - DIM } else { i },
                    if y + 1 < DIM { i + DIM } else { i },
                ] {
                    if !known[j] {
                        known[j] = true;
                        image[j] = image[i];
                        queue.push_back(j);
                    }
                }
            }
            for i in 0..image.len() {
                for j in [
                    if i % DIM > 0 { i - 1 } else { i },
                    if i >= DIM { i - DIM } else { i },
                ] {
                    for c in 0..2 {
                        max_slope = f32::max(
                            max_slope,
                            f32::from(image[i][c].abs_diff(image[j][c])) * side / 65535.,
                        );
                    }
                }
            }
        }
    }
    Ok((table, max_slope))
}

// Enclose bilinear samples over all three slices of each eye's actual
// inverse optical map. Every trilinear-free display vertex inside a cell
// rectangle falls inside its stored extrema. Vertices outside the LUT use
// derivative extrapolation and conservatively retain the complete eye.
pub(crate) struct InverseCoverage(Vec<[u16; 4]>);

impl InverseCoverage {
    const BLOCK: usize = 16;
    const WIDTH: usize = DIM / Self::BLOCK;

    pub(crate) fn new(table: &[[u16; 2]]) -> Self {
        let mut cells = vec![[u16::MAX, u16::MAX, 0, 0]; 2 * Self::WIDTH * Self::WIDTH];
        for (i, &[x, y]) in table.iter().enumerate() {
            let eye = i / (3 * DIM * DIM);
            let by = i / DIM % DIM / Self::BLOCK;
            let bx = i % DIM / Self::BLOCK;
            let b = &mut cells[(eye * Self::WIDTH + by) * Self::WIDTH + bx];
            b[0] = b[0].min(x);
            b[1] = b[1].min(y);
            b[2] = b[2].max(x);
            b[3] = b[3].max(y);
        }
        Self(cells)
    }

    pub(crate) fn panel_bounds(
        &self,
        index: usize,
        view: ash::vk::Rect2D,
        uv: [f32; 4],
    ) -> ash::vk::Rect2D {
        let margin = 0.5 / DIM as f32;
        if uv
            .iter()
            .any(|u| !u.is_finite() || *u <= margin || *u >= 1. - margin)
        {
            return view;
        }
        let [x0, y0, x1, y1] = uv.map(|u| u * DIM as f32 - 0.5);
        let mut bounds = [u16::MAX, u16::MAX, 0, 0];
        for by in y0.floor() as usize / Self::BLOCK..=y1.ceil() as usize / Self::BLOCK {
            for bx in x0.floor() as usize / Self::BLOCK..=x1.ceil() as usize / Self::BLOCK {
                let v = self.0[(index * Self::WIDTH + by) * Self::WIDTH + bx];
                bounds[0] = bounds[0].min(v[0]);
                bounds[1] = bounds[1].min(v[1]);
                bounds[2] = bounds[2].max(v[2]);
                bounds[3] = bounds[3].max(v[3]);
            }
        }
        let extent = [view.extent.width, view.extent.height];
        let lo = std::array::from_fn::<_, 2, _>(|i| {
            (u64::from(bounds[i]) * u64::from(extent[i]) / 65535).saturating_sub(1) as u32
        });
        let hi = std::array::from_fn::<_, 2, _>(|i| {
            ((u64::from(bounds[2 + i]) * u64::from(extent[i])).div_ceil(65535) as u32 + 1)
                .min(extent[i])
        });
        ash::vk::Rect2D {
            offset: ash::vk::Offset2D {
                x: view.offset.x + lo[0] as i32,
                y: view.offset.y + lo[1] as i32,
            },
            extent: ash::vk::Extent2D {
                width: hi[0] - lo[0],
                height: hi[1] - lo[1],
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Optics, inverse};

    #[test]
    fn overlay_bounds_include_bilinear_neighbours_and_each_colour_slice() {
        use ash::vk::{Extent2D, Offset2D, Rect2D};
        use super::{DIM, InverseCoverage};
        let mut lut = vec![[32768, 32768]; 6 * DIM * DIM];
        // A sample just inside the central cell also reads across its edge.
        // Red's left and blue's lower values must survive the six-slice union.
        let i = (DIM / 2) * DIM + DIM / 2 - 1;
        lut[i] = [16384, 32768];
        lut[i + 2 * DIM * DIM] = [32768, 49152];
        let coverage = InverseCoverage::new(&lut);
        let view = Rect2D { offset: Offset2D {x: 1000, y: 0}, extent: Extent2D {width: 1000, height: 1000} };
        let pixel = [0.5; 4];
        let bounds = coverage.panel_bounds(0, view, pixel);
        assert!(bounds.offset.x <= 1250 && bounds.offset.y <= 500);
        assert!(bounds.offset.y + bounds.extent.height as i32 >= 750);
        assert!(bounds.extent.width < view.extent.width);
        let other = coverage.panel_bounds(1, view, pixel);
        assert!(other.extent.width < 8 && other.extent.height < 8);
        assert_eq!(coverage.panel_bounds(1, view, [0., 0., 0.5, 0.5]), view);
    }

    #[test]
    fn identity_grid_bounds_only_adjacent_optical_displacements() {
        let vertices = [[0., 0.], [0., 1.], [1., 0.], [1., 1.]]
            .map(|[u, v]| [2. * u - 1., 2. * v - 1., u, v, u, v, u, v]);
        let eye = Optics {
            viewport: [0, 0, 100, 100],
            rotation: [1., 0., 0., 1.],
            tan_fov: [-1., 1., 1., -1.],
            first_index: 0,
            index_count: 4,
        };
        let (_, slope) = inverse(&vertices, &[0, 1, 2, 3], &[eye; 2]).unwrap();
        assert!(
            (1.0..1.01).contains(&slope),
            "unexpected identity atlas slope {slope}"
        );
    }
}

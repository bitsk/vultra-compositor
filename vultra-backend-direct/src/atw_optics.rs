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

#[cfg(test)]
mod tests {
    use super::{Optics, inverse};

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

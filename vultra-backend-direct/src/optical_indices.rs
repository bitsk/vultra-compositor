// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Result, ensure};

/// Native indices that can reach calibrated rays. All selected vertex attributes
/// remain the driver's own. The depth pass clears unaddressed pixels to opaque black.
pub struct OpticalIndices {
    pub indices: Vec<u32>,
    pub ranges: [(u32, u32); 2],
    pub skipped_triangles: [u32; 2],
}
impl OpticalIndices {
    pub fn trim(vertices: &[[f32; 8]], source: &[u32], ranges: [(u32, u32); 2]) -> Result<Self> {
        ensure!(
            source.iter().all(|&v| (v as usize) < vertices.len()),
            "optical index outside driver vertex buffer"
        );
        let mut out = Self {
            indices: Vec::with_capacity(source.len()),
            ranges: [(0, 0); 2],
            skipped_triangles: [0; 2],
        };
        for (eye, (first, count)) in ranges.into_iter().enumerate() {
            ensure!(
                count >= 3 && u64::from(first) + u64::from(count) <= source.len() as u64,
                "invalid native eye strip range"
            );
            let strip = &source[first as usize..(u64::from(first) + u64::from(count)) as usize];
            let start = out.indices.len();
            let mut run = None;
            for k in 0..strip.len() - 2 {
                let [a, b, c] = [strip[k], strip[k + 1], strip[k + 2]];
                if a == b || b == c || a == c {
                    continue;
                }
                let va = &vertices[a as usize];
                let vb = &vertices[b as usize];
                let vc = &vertices[c as usize];
                // A linear varying over a triangle stays in its convex hull.
                let outside = [2, 4, 6].into_iter().all(|channel| {
                    (channel..channel + 2).any(|j| {
                        (va[j] < 0. && vb[j] < 0. && vc[j] < 0.)
                            || (va[j] > 1. && vb[j] > 1. && vc[j] > 1.)
                    })
                });
                if outside {
                    out.skipped_triangles[eye] += 1;
                    if let Some((from, last)) = run.take() {
                        append_run(&mut out.indices, start, strip, from, last);
                    }
                } else {
                    let r = run.get_or_insert((k, k));
                    r.1 = k;
                }
            }
            if let Some((from, last)) = run {
                append_run(&mut out.indices, start, strip, from, last);
            }
            let count = out.indices.len() - start;
            ensure!(
                count > 0,
                "eye has no triangles inside its calibrated RGB footprint"
            );
            out.ranges[eye] = (u32::try_from(start)?, u32::try_from(count)?);
        }
        Ok(out)
    }
}
/// A native row strip spanning the clip square can initialize the entire viewport,
/// including the black pixels outside the three calibrated optical footprints.
pub(crate) fn covers_viewport(vertices: &[[f32; 8]], strip: &[u32], rot: [f32; 4]) -> bool {
    let [a, b, c, d] = rot.map(f32::abs);
    if !((a == 1. && d == 1. && b == 0. && c == 0.) || (b == 1. && c == 1. && a == 0. && d == 0.))
        || strip.len() < 6
    {
        return false;
    }
    let start = strip[0] as usize;
    let Some(cols) = (strip[2] as usize).checked_sub(start) else {
        return false;
    };
    if cols < 2 || cols > strip.len() / 2 {
        return false;
    }
    let row_len = 2 * cols + 2;
    if !strip.len().is_multiple_of(row_len) {
        return false;
    }
    let rows = 1 + strip.len() / row_len;
    let Some(grid) = vertices.get(start..).and_then(|v| v.get(..rows * cols)) else {
        return false;
    };
    for (r, row) in grid.chunks_exact(cols).enumerate() {
        if row[0][0] != -1.
            || row[cols - 1][0] != 1.
            || row
                .iter()
                .enumerate()
                .any(|(i, v)| v[0] != grid[i][0] || v[1] != row[0][1])
            || row.windows(2).any(|v| v[0][0] >= v[1][0])
            || (r > 0 && row[0][1] <= grid[(r - 1) * cols][1])
        {
            return false;
        }
    }
    grid[0][1] == -1.
        && grid[(rows - 1) * cols][1] == 1.
        && strip.chunks_exact(row_len).enumerate().all(|(r, idx)| {
            let top = start + r * cols;
            idx[0] as usize == top
                && idx[row_len - 1] as usize == top + 2 * cols - 1
                && idx[1..row_len - 1]
                    .chunks_exact(2)
                    .enumerate()
                    .all(|(i, pair)| {
                        pair[0] as usize == top + i && pair[1] as usize == top + i + cols
                    })
        })
}

/// Cumulative packed indices at each native row boundary, ordered by native Y.
pub(crate) struct PanelRows(Vec<(f32, u32)>);

impl PanelRows {
    pub(crate) fn full(&self) -> (u32, u32) {
        let first = self.0[0].1;
        (first, self.0[self.0.len() - 1].1 - first)
    }

    pub(crate) fn scissor(&self, eye: &crate::Eye, rect: ash::vk::Rect2D) -> (u32, u32) {
        let v = eye.viewport;
        let (start, width, size, sign) = if eye.panel_rotation[2] != 0. {
            (
                rect.offset.x - v.offset.x,
                rect.extent.width,
                v.extent.width,
                eye.panel_rotation[2],
            )
        } else {
            (
                rect.offset.y - v.offset.y,
                rect.extent.height,
                v.extent.height,
                eye.panel_rotation[3],
            )
        };
        // One guarded raster pixel on either end also covers subpixel snapping.
        let ndc = |px: f32| sign * (2. * px / size as f32 - 1.);
        let a = ndc(start as f32 - 1.);
        let b = ndc(start as f32 + width as f32 + 1.);
        let lo = self.0.partition_point(|r| r.0 < a.min(b)).saturating_sub(1);
        let hi = self
            .0
            .partition_point(|r| r.0 <= a.max(b))
            .min(self.0.len() - 1);
        (self.0[lo].1, self.0[hi].1 - self.0[lo].1)
    }
}

/// Coalesce neighbouring lens-exterior cells along a native row. For each colour,
/// one UV coordinate at all four vertices must lie strictly beyond the same edge.
/// The resulting triangles therefore interpolate only black, including at the seam.
pub(crate) fn pack_panel_strip(
    vertices: &[[f32; 8]],
    strip: &[u32],
    out: &mut Vec<u32>,
) -> Result<PanelRows> {
    let mut rows = Vec::new();
    let cols = (strip[2] - strip[0]) as usize;
    for row in strip.chunks_exact(2 * cols + 2) {
        rows.push((vertices[row[0] as usize][1], u32::try_from(out.len())?));
        let columns = &row[1..row.len() - 1];
        let masks = |col: usize| {
            let top = vertices[columns[2 * col] as usize];
            let bottom = vertices[columns[2 * col + 1] as usize];
            [2, 4, 6].map(|j| {
                u8::from(top[j] < 0. && bottom[j] < 0.)
                    | (u8::from(top[j] > 1. && bottom[j] > 1.) << 1)
                    | (u8::from(top[j + 1] < 0. && bottom[j + 1] < 0.) << 2)
                    | (u8::from(top[j + 1] > 1. && bottom[j + 1] > 1.) << 3)
            })
        };
        out.push(row[0]);
        out.extend_from_slice(&columns[..2]);
        let mut common = masks(0);
        for c in 1..cols {
            let mask = masks(c);
            for i in 0..3 {
                common[i] &= mask[i];
            }
            if common.contains(&0) {
                // End the preceding exterior run, then preserve the next native cell.
                if out.last() != Some(&columns[2 * c - 1]) {
                    out.extend_from_slice(&columns[2 * c - 2..2 * c]);
                }
                out.extend_from_slice(&columns[2 * c..2 * c + 2]);
                common = mask;
            }
        }
        if out.last() != columns.last() {
            out.extend_from_slice(&columns[2 * cols - 2..]);
        }
        out.push(row[row.len() - 1]);
    }
    rows.push((1., u32::try_from(out.len())?));
    Ok(PanelRows(rows))
}

pub(crate) fn append_run(
    out: &mut Vec<u32>,
    base: usize,
    strip: &[u32],
    first: usize,
    last: usize,
) {
    if out.len() > base {
        out.push(out[out.len() - 1]);
        out.push(strip[first]);
    }
    // Triangle strips alternate winding; preserve the original strip parity
    // even when the first triangle in a run had an odd index.
    if (out.len() - base) % 2 != first % 2 {
        out.push(strip[first]);
    }
    out.extend_from_slice(&strip[first..last + 3]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_native_rectangle_is_required_to_skip_the_panel_clear() {
        let mut grid = [[-1.; 8]; 4];
        grid[1][0] = 1.;
        grid[2][1] = 1.;
        grid[3][0] = 1.;
        grid[3][1] = 1.;
        let idx = [0, 0, 2, 1, 3, 3];
        let rot = [0., -1., 1., 0.];
        assert!(covers_viewport(&grid, &idx, rot));
        assert!(!covers_viewport(&grid, &[0, 0, 2, 0, 3, 3], rot));
        grid[3][0] = 0.9;
        assert!(!covers_viewport(&grid, &idx, rot));
    }

    #[test]
    fn panel_strip_keeps_the_cell_where_only_the_red_ray_enters_the_lens() {
        let mut vertices = [[-1.; 8]; 14];
        for row in 0..2 {
            vertices[row * 7 + 3][2] = 0.5;
            vertices[row * 7 + 3][3] = 0.5;
        }
        let mut strip = vec![0];
        for i in 0..7 {
            strip.extend([i, i + 7]);
        }
        strip.push(13);
        let mut packed = Vec::new();
        pack_panel_strip(&vertices, &strip, &mut packed).unwrap();
        assert!(packed.len() < strip.len());
        let selected = |s: &[u32]| {
            oriented(s)
                .into_iter()
                .filter(|t| t.contains(&3) || t.contains(&10))
                .collect::<Vec<_>>()
        };
        assert_eq!(selected(&packed), selected(&strip));
        assert_eq!(packed.first(), strip.first());
        assert_eq!(packed.last(), strip.last());
    }

    fn oriented(strip: &[u32]) -> Vec<[u32; 3]> {
        strip
            .windows(3)
            .enumerate()
            .filter_map(|(i, t)| {
                let [a, b, c] = [t[0], t[1], t[2]];
                if a == b || b == c || a == c {
                    return None;
                }
                Some(if i % 2 == 0 { [a, b, c] } else { [b, a, c] })
            })
            .collect()
    }

    #[test]
    fn a_red_or_blue_only_triangle_survives_the_optical_trim() {
        for channel in [2, 6] {
            let mut vertices = [[-1.0; 8]; 3];
            for v in &mut vertices {
                v[channel] = 0.3;
                v[channel + 1] = 0.7;
            }
            let mesh = OpticalIndices::trim(&vertices, &[0, 1, 2], [(0, 3); 2]).unwrap();
            assert_eq!(mesh.skipped_triangles, [0; 2]);
            assert_eq!(mesh.indices, [0, 1, 2, 0, 1, 2]);
        }
    }

    #[test]
    fn crossings_and_strip_winding_survive_disconnected_runs() {
        let coordinates = [
            [-0.2, 0.],
            [-0.1, 1.],
            [-0.3, 0.5],
            [0., 0.3],
            [0.7, 0.1],
            [1.4, 0.2],
            [1.6, 0.8],
            [1.5, 0.9],
            [1.1, 0.4],
            [1., 0.],
            [0.5, 1.],
        ];
        let v: Vec<_> = coordinates
            .iter()
            .map(|&[x, y]| [x, y, x, y, x, y, x, y])
            .collect();
        let base = (0..11).collect::<Vec<u32>>();
        let mesh = OpticalIndices::trim(
            &v,
            &[base.as_slice(), base.as_slice()].concat(),
            [(0, 11), (11, 11)],
        )
        .unwrap();
        let expected: Vec<_> = oriented(&base)
            .into_iter()
            .filter(|tri| {
                !(0..2).any(|i| {
                    tri.iter().all(|&v| coordinates[v as usize][i] < 0.)
                        || tri.iter().all(|&v| coordinates[v as usize][i] > 1.)
                })
            })
            .collect();
        assert_eq!(mesh.skipped_triangles, [3, 3]);
        for (first, n) in mesh.ranges {
            assert_eq!(
                oriented(&mesh.indices[first as usize..(first + n) as usize]),
                expected
            );
        }
    }
}

// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::Result;
use ash::vk;

struct Run {
    first: u32,
    last: u32,
    offset: u32,
}

struct Band {
    low: f32,
    high: f32,
    runs: Vec<Run>,
}

/// Each range is a subsequence of the original triangle strip. Cuts insert
/// degenerates and retain winding. This works for rank partitions, native
/// rows, and optical quadtree spans without reconstructing any RGB ray.
pub(crate) struct Columns(Vec<Band>);

impl Columns {
    pub fn new(vertices: &[[f32; 8]], packed: &mut Vec<u32>) -> Result<Self> {
        let mut extra = Vec::new();
        let mut bands = Vec::new();
        for divisions in [8, 4, 2] {
            for step in 0..2 * divisions - 1 {
                let low = -1. + step as f32 / divisions as f32;
                let high = low + 2. / divisions as f32;
                let mut runs = Vec::new();
                let mut start = None;
                let mut append = |first: usize, end: usize| -> Result<()> {
                    // Discard runs with no real triangle. Keep degenerates
                    // inside useful runs so consecutive source windows map
                    // to consecutive packed windows.
                    if !packed[first..end + 2]
                        .windows(3)
                        .any(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0])
                    {
                        return Ok(());
                    }
                    if let Some(&v) = extra.last() {
                        extra.push(v);
                    }
                    let v = packed[first];
                    extra.push(v);
                    if (packed.len() + extra.len()) % 2 != first % 2 {
                        extra.push(v);
                    }
                    let offset = u32::try_from(packed.len() + extra.len())?;
                    extra.extend_from_slice(&packed[first..end + 2]);
                    runs.push(Run {
                        first: u32::try_from(first)?,
                        last: u32::try_from(end - 1)?,
                        offset,
                    });
                    Ok(())
                };
                for (i, tri) in packed.windows(3).enumerate() {
                    let x = |j: usize| vertices[tri[j] as usize][0];
                    if x(0).min(x(1)).min(x(2)) <= high && x(0).max(x(1)).max(x(2)) >= low {
                        start.get_or_insert(i);
                    } else if let Some(first) = start.take() {
                        append(first, i)?;
                    }
                }
                if let Some(first) = start {
                    append(first, packed.len() - 2)?;
                }
                bands.push(Band { low, high, runs });
            }
        }
        u32::try_from(packed.len() + extra.len())?;
        packed.extend(extra);
        Ok(Self(bands))
    }

    pub fn clip(&self, eye: &crate::Eye, rect: vk::Rect2D, source: (u32, u32)) -> (u32, u32) {
        let v = eye.viewport;
        let (start, width, size, sign) = if eye.panel_rotation[0] != 0. {
            (
                rect.offset.x - v.offset.x,
                rect.extent.width,
                v.extent.width,
                eye.panel_rotation[0],
            )
        } else {
            (
                rect.offset.y - v.offset.y,
                rect.extent.height,
                v.extent.height,
                eye.panel_rotation[1],
            )
        };
        if width >= size || source.1 < 3 {
            return source;
        }
        // Include the coarsest 4x4 shading footprint plus raster rounding on
        // both sides. Neither eye rotation can move a covered cell outside.
        let ndc = |px: f32| (sign * (2. * px / size as f32 - 1.)).clamp(-1., 1.);
        let a = ndc(start as f32 - 5.);
        let b = ndc(start as f32 + width as f32 + 5.);
        let Some(band) = self
            .0
            .iter()
            .find(|band| band.low <= a.min(b) && band.high >= a.max(b))
        else {
            return source;
        };
        band.range(source)
    }
}

impl Band {
    fn range(&self, (first, count): (u32, u32)) -> (u32, u32) {
        let last = first + count - 3;
        let begin = self.runs.partition_point(|r| r.last < first);
        let end = self.runs.partition_point(|r| r.first <= last);
        if begin == end {
            return (0, 0);
        }
        let (a, b) = (&self.runs[begin], &self.runs[end - 1]);
        let from = first.max(a.first);
        // If clipping removed an odd prefix, the preceding duplicate restores
        // the original draw's provoking vertex and oriented triangle order.
        let offset = a.offset + (from - a.first) - ((from - first) % 2);
        let length = b.offset + (last.min(b.last) - b.first) + 3 - offset;
        if length < count {
            (offset, length)
        } else {
            (first, count)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Check every possible original subdraw of a strip with two rows, odd
    // starts and a degenerate seam. Every surviving oriented triangle is
    // identical even when the two disjoint runs are joined by degenerates.
    #[test]
    fn scissoring_preserves_source_triangle_order_and_provoking_vertices() {
        let vertices: Vec<_> = (0..27)
            .map(|i| {
                let mut v = [0.; 8];
                v[0] = (i % 9) as f32 / 4. - 1.;
                v
            })
            .collect();
        let mut packed = Vec::new();
        for r in 0..2 {
            packed.push(r * 9);
            for c in 0..9 {
                packed.extend([r * 9 + c, r * 9 + c + 9]);
            }
            packed.push(r * 9 + 17);
        }
        let original = packed.len();
        let columns = Columns::new(&vertices, &mut packed).unwrap();
        for band in &columns.0 {
            let oriented = |start: u32, count: u32| {
                packed[start as usize..(start + count) as usize]
                    .windows(3)
                    .enumerate()
                    .filter_map(|(i, t)| {
                        let [a, b, c] = [t[0], t[1], t[2]];
                        if a == b || b == c || c == a {
                            return None;
                        }
                        let x = [a, b, c].map(|j| vertices[j as usize][0]);
                        if x.iter().all(|&v| v < band.low) || x.iter().all(|&v| v > band.high) {
                            return None;
                        }
                        Some(if i % 2 == 0 { [a, b, c] } else { [b, a, c] })
                    })
                    .collect::<Vec<_>>()
            };
            for start in 0..original as u32 - 2 {
                for count in 3..=original as u32 - start {
                    let cut = band.range((start, count));
                    assert_eq!(oriented(start, count), oriented(cut.0, cut.1));
                }
            }
        }
    }
}

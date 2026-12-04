// SPDX-License-Identifier: GPL-3.0-or-later
use super::{
    Eye, OpticalDraw, VisibilityStats, intersect_scissor, optical_indices::PanelRows,
    outside_window,
};
use ash::vk;

fn pixels(rect: vk::Rect2D) -> u64 {
    u64::from(rect.extent.width) * u64::from(rect.extent.height)
}

fn clipped_pixels(rect: vk::Rect2D, clip: Option<vk::Rect2D>) -> u64 {
    clip.map_or_else(
        || pixels(rect),
        |c| intersect_scissor(rect, c).map_or(0, pixels),
    )
}

// Slice at mask boundaries and coalesce equal open spans on consecutive
// rows. Every returned scissor is disjoint, including between offset windows.
fn uncovered(panel: vk::Rect2D, masks: &[vk::Rect2D], vertical: bool) -> Vec<vk::Rect2D> {
    let axes = |r: vk::Rect2D| {
        let [x, y] = [r.offset.x, r.offset.y];
        let [w, h] = [r.extent.width as i32, r.extent.height as i32];
        if vertical {
            [y, x, y + h, x + w]
        } else {
            [x, y, x + w, y + h]
        }
    };
    let [left, top, right, bottom] = axes(panel);
    let mut edges = vec![top, bottom];
    for &rect in masks {
        let [_, y0, _, y1] = axes(rect);
        edges.extend([y0, y1]);
    }
    edges.sort_unstable();
    edges.dedup();
    let mut boxes: Vec<[i32; 4]> = Vec::new();
    let mut intervals = Vec::with_capacity(masks.len() + 1);
    for row in edges.windows(2) {
        let (y0, y1) = (row[0], row[1]);
        intervals.clear();
        for &rect in masks {
            let [x, y, r, b] = axes(rect);
            if y <= y0 && y1 <= b {
                intervals.push((x, r));
            }
        }
        intervals.sort_unstable();
        intervals.push((right, right));
        let mut cursor = left;
        for &(x, r) in &intervals {
            if cursor < x {
                if let Some(previous) = boxes
                    .iter_mut()
                    .rev()
                    .find(|b| b[0] == cursor && b[2] == x && b[3] == y0)
                {
                    previous[3] = y1;
                } else {
                    boxes.push([cursor, y0, x, y1]);
                }
            }
            cursor = cursor.max(r);
        }
    }
    boxes
        .into_iter()
        .map(|b| {
            let [x, y, r, b] = if vertical {
                [b[1], b[0], b[3], b[2]]
            } else {
                b
            };
            vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: (r - x) as u32,
                    height: (b - y) as u32,
                },
            }
        })
        .collect()
}

fn visible_pieces(
    original: vk::Rect2D,
    largest: vk::Rect2D,
    covers: impl Iterator<Item = vk::Rect2D>,
    across_x: bool,
    sky: bool,
    own_proof: Option<vk::Rect2D>,
    clip: Option<vk::Rect2D>,
) -> (Vec<vk::Rect2D>, u64) {
    let mut pieces: Vec<_> = outside_window(original, largest, across_x).collect();
    let mut covers = covers
        .filter_map(|c| intersect_scissor(c, original))
        .filter(|&c| intersect_scissor(c, largest) != Some(c))
        .peekable();
    if covers.peek().is_none() {
        return (pieces, 0);
    }
    // Specialization can split a surviving opaque window again. Bound the
    // actual colour draws including that split, not just its outer scissors.
    let cost = |parts: &[vk::Rect2D]| -> usize {
        parts
            .iter()
            .map(|&p| {
                own_proof
                    .and_then(|r| intersect_scissor(p, r))
                    .filter(|&r| pixels(r) >= super::optical_opaque::MIN_COLOUR_PIXELS)
                    .map_or(1, |r| 1 + outside_window(p, r, across_x).count())
            })
            .sum()
    };
    let baseline = cost(&pieces);
    let mut chosen = vec![largest];
    let mut current = baseline;
    let mut extra_pixels = 0;
    for cover in covers {
        if pieces.is_empty() {
            break;
        }
        let saved: u64 = pieces
            .iter()
            .filter_map(|&p| intersect_scissor(p, cover))
            .map(|r| clipped_pixels(r, clip))
            .sum();
        if saved == 0 {
            continue;
        }
        chosen.push(cover);
        let mut candidate = uncovered(original, &chosen, across_x);
        let mut next = cost(&candidate);
        if next > current {
            let alternate = uncovered(original, &chosen, !across_x);
            let cost = cost(&alternate);
            if cost < next {
                candidate = alternate;
                next = cost;
            }
        }
        // A viewport has one sky draw. Spend at most two extra scissors per
        // eye on large sky patches. Surface cuts may only maintain or lower
        // their original post-specialization draw count.
        if next > baseline + if sky { 2 } else { 0 }
            || (next > current && saved < 98_304 * (next - current) as u64)
        {
            let _ = chosen.pop();
            continue;
        }
        pieces = candidate;
        current = next;
        extra_pixels += saved;
    }
    (pieces, extra_pixels)
}

/// Each cover comes from a later fully ordered draw. The later colour replaces
/// all three channels inside it. Keep original order, descriptors and gradients.
pub(super) fn trim(
    draws: &mut Vec<OpticalDraw>,
    covers: &[(usize, vk::Rect2D)],
    eye: &Eye,
    eye_index: usize,
    rows: Option<&PanelRows>,
    clip: Option<vk::Rect2D>,
    stats: &mut VisibilityStats,
) {
    let mut result = Vec::with_capacity(draws.len() + covers.len());
    let across_x = eye.panel_rotation[2] != 0.;
    for (i, d) in draws.drain(..).enumerate() {
        let best = covers
            .iter()
            .filter(|(j, _)| *j > i)
            .filter_map(|(_, rect)| intersect_scissor(d.scissor, *rect))
            .max_by_key(|rect| pixels(*rect));
        let Some(mask) = best else {
            result.push(d);
            continue;
        };
        let ordered = d.pipeline > 2 && !matches!(d.pipeline, 5..=8 | 13 | 29 | 30 | 38..=42);
        let saved = pixels(mask);
        if mask != d.scissor && (saved < 16384 || (saved * 10 < pixels(d.scissor) && saved < 98304))
        {
            result.push(d);
            continue;
        }
        let own_proof = covers
            .iter()
            .find(|(j, _)| *j == i && d.core.is_none() && matches!(d.pipeline, 10 | 22 | 38))
            .map(|(_, r)| *r);
        let later = covers.iter().filter(|(j, _)| *j > i).map(|(_, r)| *r);
        let (pieces, extra) = visible_pieces(
            d.scissor,
            mask,
            later,
            across_x,
            d.pipeline <= 2,
            own_proof,
            clip,
        );
        stats.culled_scissor_pixels += clipped_pixels(mask, clip) + extra;
        stats.union_culled_pixels += extra;
        let saved = pixels(d.scissor) - pieces.iter().copied().map(pixels).sum::<u64>();
        if d.pipeline <= 2 {
            stats.sky_pixels[eye_index] -= saved;
        } else {
            stats.surface_pixels[eye_index] -= saved;
            stats.ordered_draws -= usize::from(ordered);
        }
        stats.generic_windows -= usize::from(d.pipeline == 4);
        stats.planar_windows -= usize::from(matches!(d.pipeline, 10 | 22));
        stats.optical_draws -= 1;
        stats.submitted_indices -= u64::from(d.count);
        for scissor in pieces {
            let (first, count) = rows
                .map(|r| r.scissor(eye, scissor))
                .filter(|&(_, count)| count < d.count)
                .unwrap_or((d.first, d.count));
            let core = d.core.and_then(|(rect, start, len)| {
                Some((intersect_scissor(rect, scissor)?, start, len))
            });
            result.push(OpticalDraw {
                scissor,
                first,
                count,
                core,
                ..d
            });
            stats.ordered_draws += usize::from(ordered);
            stats.generic_windows += usize::from(d.pipeline == 4);
            stats.planar_windows += usize::from(matches!(d.pipeline, 10 | 22));
            stats.optical_draws += 1;
            stats.submitted_indices += u64::from(count);
        }
    }
    *draws = result;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: i32, y: i32, w: u32, h: u32) -> vk::Rect2D {
        vk::Rect2D {
            offset: vk::Offset2D { x, y },
            extent: vk::Extent2D {
                width: w,
                height: h,
            },
        }
    }

    fn contains(r: vk::Rect2D, x: i32, y: i32) -> bool {
        (r.offset.x..r.offset.x + r.extent.width as i32).contains(&x)
            && (r.offset.y..r.offset.y + r.extent.height as i32).contains(&y)
    }

    #[test]
    fn adjacent_rgb_certificates_keep_the_uncertified_edges_and_crossing_corner() {
        let draw = rect(0, 0, 40, 30);
        // A one-pixel channel fringe is deliberately left between these
        // two certified rectangles. The offset bottom corner is also visible.
        for across_x in [false, true] {
            for right in [20, 21] {
                let proofs = [
                    rect(4, 5, 16, 10),
                    rect(right, 5, 8, 10),
                    rect(4, 15, 16, 6),
                ];
                let (parts, extra) = visible_pieces(
                    draw,
                    proofs[0],
                    proofs.into_iter(),
                    across_x,
                    false,
                    None,
                    None,
                );
                assert!(extra > 0);
                assert!(parts.len() <= outside_window(draw, proofs[0], across_x).count());
                for y in 0..30 {
                    for x in 0..40 {
                        let writers = parts.iter().filter(|&&r| contains(r, x, y)).count();
                        assert!(writers <= 1);
                        if !proofs.iter().any(|&r| contains(r, x, y)) {
                            assert_eq!(writers, 1);
                        }
                    }
                }
                assert_eq!(
                    extra,
                    pixels(draw)
                        - pixels(proofs[0])
                        - parts.iter().copied().map(pixels).sum::<u64>()
                );
            }
        }
    }

    #[test]
    fn overlapping_three_window_proofs_do_not_cover_their_translucent_corner() {
        let panel = rect(0, 0, 1800, 1800);
        let covers = [
            rect(600, 200, 600, 840),
            rect(600, 680, 630, 920),
            rect(600, 1200, 630, 600),
        ];
        for across_x in [false, true] {
            let (parts, gain) = visible_pieces(
                panel,
                covers[1],
                covers.into_iter(),
                across_x,
                true,
                None,
                None,
            );
            assert!(gain > 300_000);
            for x in [0, 599, 600, 1199, 1200, 1229, 1230, 1799] {
                for y in [
                    0, 199, 200, 679, 680, 1039, 1040, 1199, 1200, 1599, 1600, 1799,
                ] {
                    let original = !covers.iter().any(|&r| contains(r, x, y));
                    assert_eq!(
                        parts.iter().filter(|&&r| contains(r, x, y)).count(),
                        usize::from(original)
                    );
                }
            }
        }
    }

    #[test]
    fn disjoint_sky_proofs_only_spend_scissors_on_visible_large_regions() {
        let panel = rect(0, 0, 1920, 1832);
        let a = rect(80, 145, 610, 820);
        let b = rect(970, 145, 480, 820);
        for across_x in [true, false] {
            let (parts, gain) =
                visible_pieces(panel, a, [b].into_iter(), across_x, true, None, None);
            assert_eq!(gain, pixels(b));
            assert!(parts.len() <= outside_window(panel, a, across_x).count() + 2);
            let band = rect(0, 0, 400, 1832);
            let (_, clipped_gain) =
                visible_pieces(panel, a, [b].into_iter(), across_x, true, None, Some(band));
            assert_eq!(clipped_gain, 0);
        }
    }
}

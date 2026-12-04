// SPDX-License-Identifier: GPL-3.0-or-later
use super::{
    Eye, OpticalDraw, VisibilityStats, intersect_scissor, optical_indices::PanelRows,
    outside_window,
};
use ash::vk;

fn pixels(rect: vk::Rect2D) -> u64 {
    u64::from(rect.extent.width) * u64::from(rect.extent.height)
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
        stats.culled_scissor_pixels += clip.map_or(saved, |r| intersect_scissor(mask, r).map_or(0, pixels));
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
        for scissor in outside_window(d.scissor, mask, across_x) {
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

// SPDX-License-Identifier: GPL-3.0-or-later
use super::{
    Eye, OpticalDraw, VisibilityStats, intersect_scissor, optical_indices::PanelRows,
    outside_window,
};
use ash::vk;

pub(super) const MIN_COLOUR_PIXELS: u64 = 65_536;

/// Replace at most one large opaque colour piece per eye. Every pixel
/// in the intersection already returns the uniform colour in the native
/// fragment shader, including alpha used by the clean focus history.
pub(super) fn constant_piece(
    draws: &[OpticalDraw],
    uniforms: &[super::Scene],
    clip: Option<vk::Rect2D>,
) -> Option<(usize, vk::Rect2D)> {
    let pixels = |r: vk::Rect2D| u64::from(r.extent.width) * u64::from(r.extent.height);
    draws.iter().enumerate()
        .filter(|(_, d)| matches!(d.pipeline, 27 | 28))
        .filter_map(|(i, d)| {
            let visible = clip.map_or(Some(d.scissor), |r| intersect_scissor(r, d.scissor))?;
            let inner = uniforms[d.uniform].constant_interiors(d.params[0] as usize)
                .filter_map(|r| intersect_scissor(r, visible))
                .max_by_key(|r| pixels(*r))?;
            (pixels(inner) >= MIN_COLOUR_PIXELS && pixels(inner) * 3 >= pixels(visible))
                .then_some((i, inner))
        })
        .max_by_key(|(_, r)| pixels(*r))
}

/// Descriptor indices are unique to each eye and surface of an optical region.
/// Keep its proof across splits of an underlying window or the sky.
pub(super) fn proofs(
    draws: &[OpticalDraw],
    covers: &[(usize, vk::Rect2D)],
) -> Vec<(usize, i32, vk::Rect2D)> {
    covers
        .iter()
        .filter_map(|&(i, rect)| {
            let d = draws[i];
            (matches!(d.pipeline, 10 | 22 | 38) && d.core.is_none()).then_some((d.set, d.params[1], rect))
        })
        .collect()
}

pub(super) fn specialize(
    draws: &mut Vec<OpticalDraw>,
    proofs: &[(usize, i32, vk::Rect2D)],
    eye: &Eye,
    rows: Option<&PanelRows>,
    clip: Option<vk::Rect2D>,
    stats: &mut VisibilityStats,
) {
    if proofs.is_empty() {
        return;
    }
    let mut result = Vec::with_capacity(draws.len() + proofs.len() * 4);
    for d in draws.drain(..) {
        if !matches!(d.pipeline, 10 | 22 | 38) || d.core.is_some() {
            result.push(d);
            continue;
        }
        let inner = proofs
            .iter()
            .find(|(set, part, _)| *set == d.set && *part == d.params[1])
            .and_then(|(_, _, rect)| intersect_scissor(d.scissor, *rect));
        let Some(inner) =
            inner.filter(|r| u64::from(r.extent.width) * u64::from(r.extent.height) >= MIN_COLOUR_PIXELS)
        else {
            result.push(d);
            continue;
        };
        let parts = outside_window(d.scissor, inner, eye.panel_rotation[2] != 0.)
            .map(|s| (s, d.pipeline))
            .chain(std::iter::once((
                inner,
                if d.pipeline == 10 { 28 } else { 27 },
            )));
        stats.submitted_indices -= u64::from(d.count);
        if let Some(r) = clip.map_or(Some(inner), |clip| intersect_scissor(inner, clip)) {
            stats.opaque_colour_pixels += u64::from(r.extent.width) * u64::from(r.extent.height);
        }
        let mut pieces = 0;
        for (scissor, pipeline) in parts {
            let (first, count) = rows
                .map(|r| r.scissor(eye, scissor))
                .filter(|&(_, n)| n < d.count)
                .unwrap_or((d.first, d.count));
            result.push(OpticalDraw {
                scissor,
                pipeline,
                first,
                count,
                ..d
            });
            stats.submitted_indices += u64::from(count);
            pieces += 1;
        }
        stats.optical_draws += pieces - 1;
        let added_ordered = if d.pipeline == 38 { 1 } else { pieces - 1 };
        stats.ordered_draws += added_ordered;
        stats.planar_windows += added_ordered;
    }
    *draws = result;
}

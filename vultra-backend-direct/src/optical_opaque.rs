// SPDX-License-Identifier: GPL-3.0-or-later
use super::{
    Eye, OpticalDraw, VisibilityStats, intersect_scissor, optical_indices::PanelRows,
    outside_window,
};
use ash::vk;

/// Descriptor sets are unique to each eye and surface of an optical region.
/// Keep its proof across splits of an underlying window or the sky.
pub(super) fn proofs(
    draws: &[OpticalDraw],
    covers: &[(usize, vk::Rect2D)],
) -> Vec<(vk::DescriptorSet, vk::Rect2D)> {
    covers
        .iter()
        .filter_map(|&(i, rect)| {
            let d = draws[i];
            (matches!(d.pipeline, 10 | 22) && d.core.is_none()).then_some((d.set, rect))
        })
        .collect()
}

pub(super) fn specialize(
    draws: &mut Vec<OpticalDraw>,
    proofs: &[(vk::DescriptorSet, vk::Rect2D)],
    eye: &Eye,
    rows: Option<&PanelRows>,
    stats: &mut VisibilityStats,
) {
    if proofs.is_empty() {
        return;
    }
    let mut result = Vec::with_capacity(draws.len() + proofs.len() * 4);
    for d in draws.drain(..) {
        let inner = proofs
            .iter()
            .find(|(set, _)| *set == d.set)
            .and_then(|(_, rect)| intersect_scissor(d.scissor, *rect));
        let Some(inner) =
            inner.filter(|r| u64::from(r.extent.width) * u64::from(r.extent.height) >= 65536)
        else {
            result.push(d);
            continue;
        };
        let parts = outside_window(d.scissor, inner, eye.panel_rotation[2] != 0.)
            .map(|s| (s, d.pipeline))
            .chain(std::iter::once((
                inner,
                if d.pipeline == 22 { 27 } else { 28 },
            )));
        stats.submitted_indices -= u64::from(d.count);
        stats.opaque_colour_pixels += u64::from(inner.extent.width) * u64::from(inner.extent.height);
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
        stats.ordered_draws += pieces - 1;
        stats.planar_windows += pieces - 1;
    }
    *draws = result;
}

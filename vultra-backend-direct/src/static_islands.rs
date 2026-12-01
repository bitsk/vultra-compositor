// SPDX-License-Identifier: GPL-3.0-or-later
use crate::Surface;
use hyperspace_scene::spatial::{Frame, dot, sub};

/// Join adjacent, equal-density raster rectangles on a common parametric surface.
/// The original draw order is preserved by the caller (only neighbouring entries
/// may combine). A sampled tile, rounded edge or decorative rim has a visible seam.
pub(crate) fn join(a: Surface, b: Surface) -> Option<Surface> {
    let (left, right) = (a.island?, b.island?);
    if left.id != right.id
        || a.texture.is_some()
        || b.texture.is_some()
        || a.glass_edge
        || b.glass_edge
        || a.corner_radius_px != 0.
        || b.corner_radius_px != 0.
        || a.tint != b.tint
    {
        return None;
    }
    let f = a.frame;
    let g = b.frame;
    if f.curve != g.curve
        || f.logical
            .into_iter()
            .chain(g.logical)
            .any(|v| v.fract() != 0.)
    {
        return None;
    }
    let [x, y] = offset(f, g);
    let [w, h] = g.logical;
    let horizontal = y == 0. && h == f.logical[1] && (x + w == 0. || x == f.logical[0]);
    let vertical = x == 0. && w == f.logical[0] && (y + h == 0. || y == f.logical[1]);
    if !(horizontal || vertical) {
        return None;
    }
    // Float world frames have undergone trigonometric transforms. Check the
    // reconstructed child at all four corners and its centre within 1/256 source
    // pixel in world units. Displaced, reversed and different-pitch tiles fail.
    let predicted = f.curved_rect([x, y, w, h], 0.);
    let epsilon = (f.size[0] / f.logical[0]).min(f.size[1] / f.logical[1]) / 256.;
    for xy in [[0., 0.], [w, 0.], [0., h], [w, h], [w / 2., h / 2.]] {
        let delta = sub(g.point(xy, 0.), predicted.point(xy, 0.));
        if dot(delta, delta) > epsilon * epsilon {
            return None;
        }
    }
    let united = [
        x.min(0.),
        y.min(0.),
        if horizontal { f.logical[0] + w } else { w },
        if vertical { f.logical[1] + h } else { h },
    ];
    let united = f.curved_rect(united, 0.);
    if united.curve > 0. && united.size[0] / united.curve > std::f32::consts::PI {
        return None;
    }
    Some(Surface {
        frame: united,
        island: Some(crate::IslandPatch::new(
            left.id,
            left.stationary && right.stationary,
        )),
        ..a
    })
}

fn offset(f: Frame, g: Frame) -> [f32; 2] {
    let delta = sub(g.position, f.position);
    let x_m = if f.curve == 0. {
        dot(delta, f.right)
    } else {
        // In the cylinder basis a child tangent at angle a is right*cos(a)+normal*sin(a).
        dot(g.right, f.normal()).atan2(dot(g.right, f.right)) * f.curve
    };
    let x = f.logical[0] / 2. + x_m * f.logical[0] / f.size[0] - g.logical[0] / 2.;
    let y = f.logical[1] / 2. + dot(delta, f.down) * f.logical[1] / f.size[1] - g.logical[1] / 2.;
    [x.round(), y.round()]
}

// Discover a single optical frame for each consecutive, rectangular group
// before deciding whether its stationary members can become one draw surface.
pub(crate) fn prepare(sources: &[Surface]) -> Option<Vec<Surface>> {
    if !sources
        .windows(2)
        .any(|s| s[0].island.is_some() && s[1].island.is_some())
    {
        return None;
    }
    let mut groups: Vec<(usize, Surface)> = Vec::new();
    for (i, &surface) in sources.iter().enumerate() {
        let (mut start, mut root) = (i, surface);
        while let Some(&(left, prior)) = groups.last() {
            let Some(union) = join(prior, root) else {
                break;
            };
            groups.pop();
            start = left;
            root = union;
        }
        groups.push((start, root));
    }
    if groups.len() == sources.len() {
        return None;
    }
    let mut out = Vec::with_capacity(sources.len());
    for (i, &(start, root)) in groups.iter().enumerate() {
        let end = groups.get(i + 1).map_or(sources.len(), |g| g.0);
        if end == start + 1 || root.island.is_some_and(|p| p.stationary) {
            out.push(root);
            continue;
        }
        let [width, height] = root.frame.logical;
        for original in &sources[start..end] {
            let [x, y] = offset(root.frame, original.frame);
            let [w, h] = original.frame.logical;
            let mut patch = original.island.expect("joined analytical island");
            patch.uv = [x / width, y / height, (x + w) / width, (y + h) / height];
            out.push(Surface {
                frame: root.frame,
                island: Some(patch),
                ..*original
            });
        }
    }
    Some(out)
}

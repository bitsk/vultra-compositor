// SPDX-License-Identifier: GPL-3.0-or-later
use super::{Eye, MAX_SURFACES, Surface, support};
use hyperspace_scene::spatial::{dot, scale, sub};

// Painter partition for actual intersections. Each split assigns every hit
// on each RGB ray to one half-space. An unsplit surface is submitted once.
// A cycle with no suitable plane keeps its original depth-rank path.
pub(super) fn plane_draws(
    eye: &Eye,
    surfaces: &[Surface],
    limit: usize,
) -> Option<Vec<(usize, i32)>> {
    const SPLIT: i32 = 1 << 28;
    const _: () = assert!(MAX_SURFACES <= 12);
    fn visit(
        eye: &Eye,
        surfaces: &[Surface],
        members: &[(usize, u32, u32)],
        draws: &mut Vec<(usize, i32)>,
        limit: usize,
    ) -> Option<()> {
        if draws.len() + members.len() > limit {
            return None;
        }
        let emit = |(i, near, far): (usize, u32, u32)| {
            (
                i,
                if near | far == 0 {
                    -1
                } else {
                    SPLIT | ((near << 12) | far) as i32
                },
            )
        };
        if members.len() <= 1 {
            draws.extend(members.iter().copied().map(emit));
            return Some(());
        }
        let mut best = None;
        for &(pivot, near, far) in members {
            let plane = surfaces[pivot].bounds_frame();
            if plane.curve != 0. || surfaces[pivot].volume_radius().is_some() {
                continue;
            }
            let axis = plane.normal();
            let side = dot(sub(eye.origin, plane.position), axis);
            let eps = 2e-5 * (1. + side.abs());
            if side.abs() <= eps {
                continue;
            }
            let n = scale(axis, side.signum());
            let mut back = Vec::new();
            let mut front = Vec::new();
            for &(i, include, exclude) in members {
                if i == pivot {
                    continue;
                }
                let face = surfaces[i].bounds_frame();
                let [lo, hi] = if let Some(r) = surfaces[i].volume_radius() {
                    let c = dot(sub(face.position, plane.position), n);
                    [c - r, c + r]
                } else {
                    support(face, plane.position, n)
                };
                if lo > eps {
                    front.push((i, include, exclude));
                } else if hi < -eps {
                    back.push((i, include, exclude));
                } else {
                    back.push((i, include, exclude | 1 << pivot));
                    front.push((i, include | 1 << pivot, exclude));
                }
            }
            let cost = (front.len() + back.len(), front.len().max(back.len()));
            if best.as_ref().is_none_or(|(k, _, _, _)| cost < *k) {
                best = Some((cost, back, (pivot, near, far), front));
            }
        }
        let (_, back, pivot, front) = best?;
        visit(eye, surfaces, &back, draws, limit)?;
        draws.push(emit(pivot));
        visit(eye, surfaces, &front, draws, limit)
    }
    // A plane through the other finite pane splits a true two-window
    // intersection into two pieces and an uncut pivot. Its two halves
    // have disjoint ray ownership even when rounded silhouettes differ.
    if surfaces.len() < 2 || (surfaces.len() == 2 && surfaces.iter().any(|s| {
        s.frame.curve != 0. || s.volume_radius().is_some() || s.texture.is_none()
    })) {
        return None;
    }
    let members = (0..surfaces.len()).map(|i| (i, 0, 0)).collect::<Vec<_>>();
    let mut draws = Vec::new();
    visit(eye, surfaces, &members, &mut draws, limit)?;
    Some(draws)
}

/// Half-spaces in calibrated optical UV for hits on this planar piece.
pub(crate) fn piece_halfspaces(
    eye: &Eye,
    faces: &[Surface],
    own: usize,
    code: i32,
) -> Vec<[f32; 3]> {
    let f = faces[own].frame;
    let n = f.normal();
    let k = dot(sub(f.position, eye.origin), n);
    let n = scale(n, k.signum());
    let [left, right, up, down] = eye.fov;
    let front = (code >> 12) & 4095;
    faces
        .iter()
        .enumerate()
        .filter_map(|(i, surface)| {
            let bit = 1 << i;
            if (front | code) & bit == 0 {
                return None;
            }
            let plane = surface.bounds_frame();
            let axis = plane.normal();
            let side = dot(sub(eye.origin, plane.position), axis);
            // Multiply the signed divider distance at the hit by the positive
            // own-plane denominator. The result is affine in the ray.
            let sign = if front & bit != 0 {
                side.signum()
            } else {
                -side.signum()
            };
            let axis = super::eye_space(
                eye,
                std::array::from_fn(|j| sign * (side * n[j] + k.abs() * axis[j])),
            );
            Some([
                axis[0] * (right - left),
                axis[1] * (down - up),
                axis[0] * left + axis[1] * up - axis[2],
            ])
        })
        .collect()
}

/// Tight local UV bounds for a clipped planar piece. The fragment shader
/// still tests the exact per-channel half-spaces at the optical seam.
pub(crate) fn piece_frame(
    eye: &Eye,
    faces: &[Surface],
    own: usize,
    code: i32,
) -> Option<hyperspace_scene::spatial::Frame> {
    let frame = faces[own].bounds_frame();
    debug_assert!(code >= 1 << 28 && frame.curve == 0.);
    let mut poly = vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    let front = (code >> 12) & 4095;
    for (i, s) in faces.iter().enumerate() {
        let bit = 1 << i;
        if (front | code) & bit == 0 {
            continue;
        }
        let plane = s.bounds_frame();
        let n = plane.normal();
        let eye_side = dot(sub(eye.origin, plane.position), n).signum();
        let keep = f64::from(if front & bit != 0 {
            eye_side
        } else {
            -eye_side
        });
        let c = f64::from(dot(sub(frame.position, plane.position), n));
        let dx = f64::from(frame.size[0] * dot(frame.right, n));
        let dy = f64::from(frame.size[1] * dot(frame.down, n));
        let guard = 2e-5 * (1. + c.abs() + dx.abs() + dy.abs());
        poly = super::ray_cone::clip_polygon(poly, |[x, y]| keep * (c + dx * x + dy * y) + guard);
        if poly.is_empty() {
            return None;
        }
    }
    let mut lo = [0.5f64; 2];
    let mut hi = [-0.5f64; 2];
    for point in poly {
        for k in 0..2 {
            lo[k] = lo[k].min(point[k]);
            hi[k] = hi[k].max(point[k]);
        }
    }
    let [w, h] = frame.logical;
    Some(frame.rect(
        [
            (lo[0] as f32 + 0.5) * w,
            (lo[1] as f32 + 0.5) * h,
            (hi[0] - lo[0]) as f32 * w,
            (hi[1] - lo[1]) as f32 * h,
        ],
        0.,
    ))
}

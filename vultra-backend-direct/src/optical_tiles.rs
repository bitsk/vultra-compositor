// SPDX-License-Identifier: GPL-3.0-or-later
//! Screen-space bins are built from the native mesh, including optical warp and rotation.
//! Each tile retains precisely the native triangles touching its guarded pixel bounds.
use crate::optical_indices::{OpticalIndices, append_run};
use crate::{Eye, MAX_SURFACES, Surface};
use anyhow::{Result, ensure};
use ash::vk;
use hyperspace_scene::spatial::{Frame, add, cross, dot, scale, sub};

mod ray_cone;
mod plane_draws;
use plane_draws::plane_draws;
pub(crate) use plane_draws::{piece_frame, piece_halfspaces};
use ray_cone::{arc_cone, clip_face, cone_witness, sphere_plane_order};

const CELLS: usize = 64;
const FOOTPRINT_LEVEL: usize = 4;
// Conservative coverage at bin boundaries, including raster subpixel snapping.
const BIN_GUARD: f32 = 1.0 / 16.0;
#[derive(Clone, Copy)]
pub(crate) struct Bounds {
    lo: [f32; 2],
    hi: [f32; 2],
}
impl Bounds {
    fn empty() -> Self {
        Self {
            lo: [f32::INFINITY; 2],
            hi: [f32::NEG_INFINITY; 2],
        }
    }
    fn point(&mut self, uv: [f32; 2]) {
        for i in 0..2 {
            self.lo[i] = self.lo[i].min(uv[i]);
            self.hi[i] = self.hi[i].max(uv[i]);
        }
    }
    fn shader_bounds(self) -> [f32; 4] {
        // The shader reconstructs a world-space ray independently of the CPU
        // projection. Use the same outward margin as the optical tile test.
        [
            self.lo[0] - 1e-5,
            self.lo[1] - 1e-5,
            self.hi[0] + 1e-5,
            self.hi[1] + 1e-5,
        ]
    }
    fn includes(&self, b: &Self) -> bool {
        (0..2).all(|i| self.lo[i] <= b.hi[i] + 1e-5 && self.hi[i] >= b.lo[i] - 1e-5)
    }
}
struct Projection {
    uv: Bounds,
    depth: [f32; 2],
    // Eye-relative plane constant and eye-space normal.
    plane: Option<(f32, [f32; 3])>,
}

pub(crate) fn eye_space(eye: &Eye, v: [f32; 3]) -> [f32; 3] {
    let q = eye.rotation;
    let inv = [-q[0], -q[1], -q[2]];
    let t = cross(inv, v);
    add(v, scale(add(cross(inv, t), scale(t, q[3])), 2.))
}

fn projected(eye: &Eye, f: Frame) -> Projection {
    // Enclose the complete arc (including its frontward bulge) in a local box.
    // Perspective extrema of a convex box in front of the eye occur at its corners.
    let (half_x, depth) = if f.curve == 0. {
        (f.size[0] / 2., 0.)
    } else {
        let arc = (f.size[0] / (2. * f.curve)).min(std::f32::consts::PI);
        (
            f.curve * arc.min(std::f32::consts::FRAC_PI_2).sin(),
            f.curve * (1. - arc.cos()),
        )
    };
    let mut depth_range = [f32::INFINITY, f32::NEG_INFINITY];
    let mut bounds = Bounds::empty();
    let mut front = false;
    let mut behind = false;
    for z in [0., depth] {
        for y in [-0.5, 0.5] {
            for x in [-half_x, half_x] {
                let v = add(
                    sub(f.position, eye.origin),
                    add(
                        scale(f.normal(), z),
                        add(scale(f.right, x), scale(f.down, y * f.size[1])),
                    ),
                );
                let local = eye_space(eye, v);
                depth_range[0] = depth_range[0].min(-local[2]);
                depth_range[1] = depth_range[1].max(-local[2]);
                if local[2] >= 0. {
                    behind = true;
                    continue;
                }
                front = true;
                let [l, r, u, d] = eye.fov;
                bounds.point([
                    (local[0] / -local[2] - l) / (r - l),
                    (local[1] / -local[2] - u) / (d - u),
                ]);
            }
        }
    }
    if behind && front {
        bounds = Bounds {
            lo: [0.; 2],
            hi: [1.; 2],
        };
    }
    let plane = (f.curve == 0.).then(|| {
        (
            dot(sub(f.position, eye.origin), f.normal()),
            eye_space(eye, f.normal()),
        )
    });
    Projection {
        uv: bounds,
        depth: depth_range,
        plane,
    }
}

fn projected_volume(eye: &Eye, frame: Frame, radius: Option<f32>) -> Projection {
    let Some(radius) = radius else {
        return projected(eye, frame);
    };
    // The two tangent lines to the sphere in each view-axis section
    // bound its perspective silhouette. Use f64 for near-plane tangencies.
    let [x, y, z] = eye_space(eye, sub(frame.position, eye.origin));
    let depth = [-z - radius, -z + radius];
    let mut uv = Bounds::empty();
    if depth[1] > 0. && depth[0] <= 0. {
        uv = Bounds { lo: [0.; 2], hi: [1.; 2] };
    } else if depth[0] > 0. {
        let d = f64::from(-z);
        let radius = f64::from(radius);
        let denominator = (d - radius) * (d + radius);
        for (axis, value) in [x, y].into_iter().enumerate() {
            let v = f64::from(value);
            let dv = radius * (v * v + denominator).sqrt();
            let [start, end] = [eye.fov[2*axis], eye.fov[2*axis+1]].map(f64::from);
            let to_uv = |t| ((t / denominator - start) / (end - start)) as f32;
            let a = to_uv(v * d - dv);
            let b = to_uv(v * d + dv);
            uv.lo[axis] = a.min(b) - 1e-5;
            uv.hi[axis] = a.max(b) + 1e-5;
        }
    }
    Projection {
        uv,
        depth,
        plane: None,
    }
}

/// Signed support of the finite arc (or rectangle) along a world-space axis.
fn support(f: Frame, origin: [f32; 3], axis: [f32; 3]) -> [f32; 2] {
    let mid = dot(sub(f.position, origin), axis);
    let vertical = 0.5 * f.size[1] * dot(f.down, axis).abs();
    let x = dot(f.right, axis);
    if f.curve == 0. {
        let extent = vertical + 0.5 * f.size[0] * x.abs();
        return [mid - extent, mid + extent];
    }
    let z = dot(f.normal(), axis);
    let half = (0.5 * f.size[0] / f.curve).min(std::f32::consts::FRAC_PI_2);
    let value = |a: f32| mid + f.curve * (x * a.sin() + z * (1. - a.cos()));
    let a = value(-half);
    let b = value(half);
    let mut lo = a.min(b);
    let mut hi = a.max(b);
    // Both stationary directions of x*sin(theta) - z*cos(theta).
    for angle in [x.atan2(-z), (-x).atan2(z)] {
        if angle.abs() < half {
            let v = value(angle);
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    [lo - vertical, hi + vertical]
}

/// Prove order by a separating plane, or by containment inside the convex
/// volume of a cylinder containing the eye. An ambiguous pair retains its
/// per-ray depth comparison, including a viewer outside concentric cylinders.
pub(crate) fn before_surface(eye: &Eye, first: Frame, second: Frame, eps: f32) -> bool {
    if second.curve == 0. {
        let n = second.normal();
        let side = dot(sub(eye.origin, second.position), n);
        let range = support(first, second.position, n);
        return (side > eps && range[0] > eps) || (side < -eps && range[1] < -eps);
    }
    if first.curve == 0. {
        let n = first.normal();
        let side = dot(sub(eye.origin, first.position), n);
        let range = support(second, first.position, n);
        if (side > eps && range[1] < -eps) || (side < -eps && range[0] > eps) {
            return true;
        }
    }
    let axis = second.down;
    let center = add(second.position, scale(second.normal(), second.curve));
    let radial = |v| {
        let p = cross(axis, v);
        dot(p, p).sqrt()
    };
    if radial(sub(eye.origin, center)) + eps >= second.curve {
        return false;
    }
    if first.curve > 0. {
        let c = add(first.position, scale(first.normal(), first.curve));
        let radius =
            radial(sub(c, center)) + first.curve + 0.5 * first.size[1] * radial(first.down);
        if radius + eps < second.curve {
            return true;
        }
    }
    // The radial support rectangle also proves containment for a planar
    // window or a short arc whose supporting infinite cylinders intersect.
    let radius_bound = |v| {
        let [lo, hi] = support(first, center, v);
        lo.abs().max(hi.abs())
    };
    radius_bound(second.right).hypot(radius_bound(second.normal())) + eps < second.curve
}

enum Overlap {
    Disjoint,
    Ordered { a_nearer: bool },
    Crossing,
}

// On a common positive ray the projection onto any separating axis is
// monotone from zero. If zero lies in the gap, no ray can hit both shapes.
fn separated_slabs(a: [f32;2], b: [f32;2], eps:f32) -> Option<Overlap> {
    let (near, far, a_low)=if a[1]+eps < b[0] { (a,b,true) }
        else if b[1]+eps < a[0] { (b,a,false) } else {return None};
    Some(if near[1] >= 0. {Overlap::Ordered{a_nearer:a_low}}
         else if far[0] <= 0. {Overlap::Ordered{a_nearer:!a_low}}
         else {Overlap::Disjoint})
}

fn overlap(eye: &Eye, uv: Bounds, a: &(Projection, Surface), b: &(Projection, Surface)) -> Overlap {
    let (a, sa) = a;
    let (b, sb) = b;
    if sa.island.zip(sb.island).is_some_and(|(a, b)| {
        a.id == b.id
            && (a.uv[2] <= b.uv[0]
                || b.uv[2] <= a.uv[0]
                || a.uv[3] <= b.uv[1]
                || b.uv[3] <= a.uv[1])
    }) {
        return Overlap::Disjoint;
    }
    let [al, at, ar, ab] = a.uv.shader_bounds();
    let [bl, bt, br, bb] = b.uv.shader_bounds();
    let left = al.max(bl).max(uv.lo[0]);
    let right = ar.min(br).min(uv.hi[0]);
    let top = at.max(bt).max(uv.lo[1]);
    let bottom = ab.min(bb).min(uv.hi[1]);
    // Only the conservative footprint where both surfaces can hit constrains order.
    if left > right || top > bottom {
        return Overlap::Disjoint;
    }
    let eps = 2e-5 * (1. + a.depth[1].abs() + b.depth[1].abs());
    let fa = sa.bounds_frame();
    let fb = sb.bounds_frame();
    let [l, r, u, d] = eye.fov;
    let ray_rect = || {
        [(left, top), (right, top), (right, bottom), (left, bottom)]
            .map(|(x, y)| [f64::from(l + (r - l) * x), f64::from(u + (d - u) * y)])
            .to_vec()
    };
    let planar = a.plane.is_some() && b.plane.is_some();
    let finite_order = if planar && before_surface(eye, fa, fb, eps) {
        Some(true)
    } else if planar && before_surface(eye, fb, fa, eps) {
        Some(false)
    } else {
        None
    };
    let polygon = planar.then(|| clip_face(eye, fb, clip_face(eye, fa, ray_rect())));
    if polygon.as_ref().is_some_and(Vec::is_empty) {
        return Overlap::Disjoint;
    }
    if let Some(a_nearer) = finite_order {
        return Overlap::Ordered { a_nearer };
    }
    if !planar
        && sa.volume_radius().is_none()
        && sb.volume_radius().is_none()
        && arc_cone(eye, fa, arc_cone(eye, fb, ray_rect())).is_empty()
    {
        return Overlap::Disjoint;
    }
    if a.depth[1] + eps < b.depth[0] || (a.plane.is_some() && a.plane == b.plane) {
        return Overlap::Ordered { a_nearer: true };
    }
    if b.depth[1] + eps < a.depth[0] {
        return Overlap::Ordered { a_nearer: false };
    }
    if let Some((sphere, radius, other, other_radius, first)) = sa
        .volume_radius()
        .map(|rad| (fa, rad, fb, sb.volume_radius(), true))
        .or_else(|| sb.volume_radius().map(|rad| (fb, rad, fa, None, false)))
    {
        let c = eye_space(eye, sub(sphere.position, eye.origin));
        let mut polygon = ray_rect();
        if other_radius.is_none() {
            polygon = arc_cone(eye, other, polygon);
        }
        let Some(ray) = cone_witness(c, radius + eps, &polygon) else {
            return Overlap::Disjoint;
        };
        if other_radius.is_none()
            && let Some(plane) = if first { b.plane } else { a.plane }
        {
            return match sphere_plane_order(plane, &polygon, ray, c, radius, eps) {
                Some(sphere_first) => Overlap::Ordered {
                    a_nearer: first == sphere_first,
                },
                None => Overlap::Crossing,
            };
        }
        if other_radius.is_none() && other.curve > 0. {
            let axis = other.down;
            let origin = add(other.position, scale(other.normal(), other.curve));
            let radial = |p| {
                let v = cross(axis, sub(p, origin));
                dot(v, v).sqrt()
            };
            if radial(eye.origin) < other.curve - eps {
                let dist = radial(sphere.position);
                if dist + radius < other.curve - eps {
                    return Overlap::Ordered { a_nearer: first };
                }
                if dist - radius > other.curve + eps {
                    return Overlap::Ordered { a_nearer: !first };
                }
            }
        }
        // A separating plane through the eye-facing hull supports either
        // shape. Sphere support on a unit axis is centre +/- radius.
        let dir = sub(sphere.position, eye.origin);
        let axes = [
            other.normal(),
            other.right,
            other.down,
            dir,
            sub(sphere.position, other.position),
        ];
        for axis in axes {
            let len = dot(axis, axis).sqrt();
            if len <= eps {
                continue;
            }
            let n = scale(axis, 1. / len);
            let center = dot(dir, n);
            let (lo, hi) = (center - radius, center + radius);
            let [ol, oh] = if let Some(rad) = other_radius {
                let k = dot(sub(other.position, eye.origin), n);
                [k - rad, k + rad]
            } else {
                support(other, eye.origin, n)
            };
            let (a,b) = if first { ([lo,hi],[ol,oh]) } else { ([ol,oh],[lo,hi]) };
            if let Some(order)=separated_slabs(a,b,eps) {return order;}
        }
        return Overlap::Crossing;
    }
    if before_surface(eye, fa, fb, eps) {
        return Overlap::Ordered { a_nearer: true };
    }
    if before_surface(eye, fb, fa, eps) {
        return Overlap::Ordered { a_nearer: false };
    }
    let (Some((pa, na)), Some((pb, nb))) = (a.plane, b.plane) else {
        let fa = sa.bounds_frame();
        let fb = sb.bounds_frame();
        if sa.frame == sb.frame || before_surface(eye, fa, fb, eps) {
            return Overlap::Ordered { a_nearer: true };
        }
        if before_surface(eye, fb, fa, eps) {
            return Overlap::Ordered { a_nearer: false };
        }
        if (fa.curve == 0.) != (fb.curve == 0.) {
            // Restrict the signed plane support to the arc strips whose
            // projections actually enter the common ray cone. A change of sign
            // in an unobservable end of the arc cannot reverse painter order.
            let (arc, plane) = if fa.curve > 0. { (fa, fb) } else { (fb, fa) };
            let cone = Bounds {
                lo: [left, top],
                hi: [right, bottom],
            };
            let mut relation = None;
            for i in 0..8 {
                let width = arc.logical[0] / 8.;
                let patch = arc.curved_rect([i as f32 * width, 0., width, arc.logical[1]], 0.);
                if !projected(eye, patch).uv.includes(&cone) {
                    continue;
                }
                let arc_first = if before_surface(eye, patch, plane, eps) {
                    true
                } else if before_surface(eye, plane, patch, eps) {
                    false
                } else {
                    return Overlap::Crossing;
                };
                if relation.is_some_and(|previous| previous != arc_first) {
                    return Overlap::Crossing;
                }
                relation = Some(arc_first);
            }
            return match relation {
                Some(first) => Overlap::Ordered {
                    a_nearer: first == (fa.curve > 0.),
                },
                None => Overlap::Disjoint,
            };
        }
        if fa.curve > 0. && fb.curve > 0. {
            for axis in [fa.normal(), fb.normal(), fa.down, fb.down, fa.right, fb.right] {
                if let Some(order)=separated_slabs(support(fa,eye.origin,axis),
                                                    support(fb,eye.origin,axis),eps) {
                    return order;
                }
            }
            let split = |frame: Frame| {
                let w = frame.logical[0] / 4.;
                std::array::from_fn::<_, 4, _>(|i| {
                    frame.curved_rect([i as f32 * w, 0., w, frame.logical[1]], 0.)
                })
            };
            let mut relation = None;
            let a_patches = split(fa);
            let b_patches = split(fb);
            for patch in a_patches {
                let poly = arc_cone(eye, patch, ray_rect());
                if poly.is_empty() {
                    continue;
                }
                for other in b_patches {
                    if arc_cone(eye, other, poly.clone()).is_empty() {
                        continue;
                    }
                    let near = if before_surface(eye, patch, other, eps) {
                        true
                    } else if before_surface(eye, other, patch, eps) {
                        false
                    } else {
                        return Overlap::Crossing;
                    };
                    if relation.is_some_and(|old| old != near) {
                        return Overlap::Crossing;
                    }
                    relation = Some(near);
                }
            }
            return relation.map_or(Overlap::Disjoint, |a_nearer| Overlap::Ordered { a_nearer });
        }
        return Overlap::Crossing;
    };
    // For positive hits the sign of (t_a - t_b) follows a linear function of
    // the ray. Its extrema are at the clipped common footprint's vertices.
    let delta = scale(sub(scale(nb, pa), scale(na, pb)), (pa * pb).signum());
    let polygon = polygon.expect("two finite planes");
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut largest_ray = 1.0f32;
    for [x, y] in polygon {
        let v = dot(delta, [x as f32, y as f32, -1.]);
        min = min.min(v);
        max = max.max(v);
        largest_ray = largest_ray.max(x.abs() as f32 + y.abs() as f32 + 1.);
    }
    let numerical_margin = eps * largest_ray;
    if max < -numerical_margin {
        Overlap::Ordered { a_nearer: true }
    } else if min > numerical_margin {
        Overlap::Ordered { a_nearer: false }
    } else {
        Overlap::Crossing
    }
}

/// Apply exactly the same depth and coplanar tie rules as scene composition.
pub(crate) fn can_occlude(
    eye: &Eye,
    selected: (usize, Surface),
    candidate: (usize, Surface),
) -> bool {
    let projection = |s: Surface| {
        (
            projected_volume(eye, s.bounds_frame(), s.volume_radius()),
            s,
        )
    };
    let selected_first = selected.0 < candidate.0;
    let focus = projection(selected.1);
    let other = projection(candidate.1);
    let (a, b) = if selected_first {
        (&focus, &other)
    } else {
        (&other, &focus)
    };
    match overlap(
        eye,
        Bounds {
            lo: [0.; 2],
            hi: [1.; 2],
        },
        a,
        b,
    ) {
        Overlap::Disjoint => false,
        Overlap::Ordered { a_nearer } => a_nearer != selected_first,
        Overlap::Crossing => true,
    }
}

fn depth_groups(eye: &Eye, uv: Bounds, candidates: &[&(Projection, Surface)]) -> Vec<Vec<usize>> {
    // Edges run from nearer to farther. Crossing pairs require both edges.
    // The two DFS passes yield strongly connected components in painter order
    // (near to far). Only a component with a cycle needs per-fragment ranks.
    if candidates
        .iter()
        .filter(|p| p.1.footer_plane.is_some())
        .nth(1)
        .is_none()
    {
        return primitive_depth_groups(eye, uv, candidates);
    }
    let mut members = Vec::<Vec<usize>>::new();
    let mut planes = std::collections::BTreeMap::new();
    for (i, (_, surface)) in candidates.iter().copied().enumerate() {
        let group = surface.footer_plane.map_or(members.len(), |key| {
            *planes.entry(key).or_insert(members.len())
        });
        if group == members.len() {
            members.push(Vec::new());
        }
        members[group].push(i);
    }
    if members.len() == candidates.len() {
        return primitive_depth_groups(eye, uv, candidates);
    }
    let bounds: Vec<_> = members
        .iter()
        .map(|group| {
            let mut b = Bounds::empty();
            for &i in group {
                b.point(candidates[i].0.uv.lo);
                b.point(candidates[i].0.uv.hi);
            }
            b
        })
        .collect();
    let mut forward = vec![Vec::new(); members.len()];
    let mut reverse = forward.clone();
    for (j, right) in members.iter().enumerate() {
        for (i, left) in members[..j].iter().enumerate() {
            if !bounds[i].includes(&bounds[j]) {
                continue;
            }
            let (mut near, mut far) = (false, false);
            for &a in left {
                for &b in right {
                    let (first, second) = (a.min(b), a.max(b));
                    match overlap(eye, uv, candidates[first], candidates[second]) {
                        Overlap::Disjoint => {}
                        Overlap::Ordered { a_nearer } if a_nearer == (a == first) => near = true,
                        Overlap::Ordered { .. } => far = true,
                        Overlap::Crossing => {
                            near = true;
                            far = true;
                        }
                    }
                }
            }
            if near {
                forward[i].push(j);
                reverse[j].push(i);
            }
            if far {
                forward[j].push(i);
                reverse[i].push(j);
            }
        }
    }
    let mut result = Vec::new();
    for component in components(&forward, &reverse) {
        if let [group] = component.as_slice() {
            let indices = &members[*group];
            if indices.len() == 1 {
                result.push(vec![indices[0]]);
            } else {
                // Preserve the primitive tie-break at shared antialiased edges.
                let leaves: Vec<_> = indices.iter().map(|&i| candidates[i]).collect();
                result.extend(
                    primitive_depth_groups(eye, uv, &leaves)
                        .into_iter()
                        .map(|group| group.into_iter().map(|i| indices[i]).collect()),
                );
            }
        } else {
            // Another surface spans this sheet. Refine its connected component
            // using the original primitive ordering and exact ray intersections.
            let mut indices: Vec<_> = component
                .iter()
                .flat_map(|&g| members[g].iter().copied())
                .collect();
            indices.sort_unstable();
            let subset: Vec<_> = indices.iter().map(|&i| candidates[i]).collect();
            result.extend(
                primitive_depth_groups(eye, uv, &subset)
                    .into_iter()
                    .map(|group| group.into_iter().map(|i| indices[i]).collect()),
            );
        }
    }
    result
}

fn primitive_depth_groups(
    eye: &Eye,
    uv: Bounds,
    candidates: &[&(Projection, Surface)],
) -> Vec<Vec<usize>> {
    let n = candidates.len();
    let mut forward = vec![Vec::new(); n];
    let mut reverse = vec![Vec::new(); n];
    let mut edge = |near: usize, far: usize| {
        forward[near].push(far);
        reverse[far].push(near);
    };
    for j in 0..n {
        for i in 0..j {
            match overlap(eye, uv, candidates[i], candidates[j]) {
                Overlap::Disjoint => {}
                Overlap::Ordered { a_nearer: true } => edge(i, j),
                Overlap::Ordered { a_nearer: false } => edge(j, i),
                Overlap::Crossing => {
                    edge(i, j);
                    edge(j, i);
                }
            }
        }
    }
    components(&forward, &reverse)
}

fn components(forward: &[Vec<usize>], reverse: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = forward.len();
    fn finish(i: usize, graph: &[Vec<usize>], seen: &mut [bool], order: &mut Vec<usize>) {
        if std::mem::replace(&mut seen[i], true) {
            return;
        }
        for &next in &graph[i] {
            finish(next, graph, seen, order);
        }
        order.push(i);
    }
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for i in 0..n {
        finish(i, forward, &mut seen, &mut order);
    }
    seen.fill(false);
    let mut groups = Vec::new();
    for i in order.into_iter().rev() {
        if !seen[i] {
            let mut group = Vec::new();
            finish(i, reverse, &mut seen, &mut group);
            // Input order remains the deterministic equal-depth tie breaker.
            group.sort_unstable();
            groups.push(group);
        }
    }
    groups
}

fn depth_order(eye: &Eye, uv: Bounds, candidates: &[&(Projection, Surface)]) -> Option<Vec<usize>> {
    depth_groups(eye, uv, candidates)
        .into_iter()
        .map(|group| match group.as_slice() {
            [i] => Some(*i),
            _ => None,
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Tile {
    uv: Bounds,
    // Max absolute optical du, dv per grid cell on either screen axis.
    gradient: [f32; 2],
    start: u32,
    end: u32,
}
impl Tile {
    fn empty() -> Self {
        Self {
            uv: Bounds::empty(),
            gradient: [0.; 2],
            start: u32::MAX,
            end: 0,
        }
    }
    fn extend(&mut self, b: Tile) {
        if b.end == 0 {
            return;
        }
        self.gradient = std::array::from_fn(|j| self.gradient[j].max(b.gradient[j]));
        self.start = self.start.min(b.start);
        self.end = self.end.max(b.end);
        self.uv.point(b.uv.lo);
        self.uv.point(b.uv.hi);
    }
}
pub struct OpticalGrid {
    levels: Vec<Vec<Tile>>,
    strip_spans: Vec<Vec<(u32, u32)>>,
}
#[derive(Clone)]
pub struct OpticalRegion {
    pub ordered: bool,
    pub plane_draws: Option<Vec<(usize, i32)>>,
    pub farther_masks: Vec<u32>,
    pub rank_bounds: Vec<(usize,usize)>,
    pub first: u32,
    pub count: u32,
    pub scissor: vk::Rect2D,
    pub surfaces: Vec<Surface>,
    pub(crate) bounds: [[f32; 4]; MAX_SURFACES],
}
type Vertex = [f32; 8]; // panel xy, followed by red, green and blue optical UV

fn clip(poly: &[Vertex], axis: usize, limit: f32, sign: f32, out: &mut Vec<Vertex>) {
    out.clear();
    if poly.is_empty() {
        return;
    }
    let mut prev = poly[poly.len() - 1];
    let mut pd = (prev[axis] - limit) * sign;
    for &next in poly {
        let nd = (next[axis] - limit) * sign;
        if (pd >= 0.) != (nd >= 0.) {
            let t = pd / (pd - nd);
            out.push(std::array::from_fn(|i| prev[i] + (next[i] - prev[i]) * t));
        }
        if nd >= 0. {
            out.push(next)
        }
        prev = next;
        pd = nd;
    }
}

impl OpticalGrid {
    pub fn calibrate(
        vertices: &[[f32; 8]],
        indices: &[u32],
        optics: [(u32, u32, [f32; 4]); 2],
    ) -> Result<([Self; 2], Vec<u32>)> {
        let mesh = OpticalIndices::trim(
            vertices,
            indices,
            optics.map(|(first, count, _)| (first, count)),
        )?;
        let ranges = mesh.ranges;
        let mut packed = Vec::new();
        let mut grid = |i: usize| {
            OpticalGrid::new(
                vertices,
                &mesh.indices,
                ranges[i].0,
                ranges[i].1,
                optics[i].2,
                &mut packed,
            )
        };
        let grids = [grid(0)?, grid(1)?];
        eprintln!(
            "DIRECT_OPTICAL_MESH skipped_triangles={:?} driver_indices={} draw_indices={}",
            mesh.skipped_triangles,
            indices.len(),
            mesh.indices.len()
        );
        Ok((grids, packed))
    }

    pub(crate) fn new(
        vertices: &[[f32; 8]],
        indices: &[u32],
        first: u32,
        count: u32,
        rotation: [f32; 4],
        packed: &mut Vec<u32>,
    ) -> Result<Self> {
        ensure!(
            count >= 3 && u64::from(first) + u64::from(count) <= indices.len() as u64,
            "invalid native eye strip range"
        );
        let strip = &indices[first as usize..first as usize + count as usize];
        let side = CELLS as f32;
        let mut leaves = vec![Tile::empty(); CELLS * CELLS];
        // For each quadtree node accumulate triangle runs in native strip order.
        // A triangle visiting multiple children is recorded only once per ancestor.
        let mut runs: Vec<Vec<Vec<std::ops::Range<usize>>>> = (0..CELLS.ilog2())
            .map(|level| vec![Vec::new(); (CELLS >> level).pow(2)])
            .collect();
        let (mut a, mut b) = (Vec::with_capacity(8), Vec::with_capacity(8));
        for (k, tri) in strip.windows(3).enumerate() {
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                continue;
            }
            let p: [Vertex; 3] = std::array::from_fn(|i| {
                let v = vertices[tri[i] as usize];
                [
                    (1. + rotation[0] * v[0] + rotation[2] * v[1]) * 0.5 * side,
                    (1. + rotation[1] * v[0] + rotation[3] * v[1]) * 0.5 * side,
                    v[2],
                    v[3],
                    v[4],
                    v[5],
                    v[6],
                    v[7],
                ]
            });
            // Native triangle interpolation is affine in panel pixels. Bound
            // each channel's x/y derivative before any polygon clipping.
            let ax = p[1][0] - p[0][0];
            let ay = p[1][1] - p[0][1];
            let bx = p[2][0] - p[0][0];
            let by = p[2][1] - p[0][1];
            let det = (ax * by - ay * bx).abs();
            let gradient = std::array::from_fn::<_, 2, _>(|j| {
                if det <= f32::EPSILON {
                    return f32::INFINITY;
                }
                [2 + j, 4 + j, 6 + j]
                    .into_iter()
                    .map(|k| {
                        let a = p[1][k] - p[0][k];
                        let b = p[2][k] - p[0][k];
                        (a * by - b * ay).abs().max((ax * b - bx * a).abs()) / det
                    })
                    .fold(0., f32::max)
            });
            let span = |i: usize| {
                let min = p.iter().map(|v| v[i]).fold(f32::INFINITY, f32::min);
                let max = p.iter().map(|v| v[i]).fold(f32::NEG_INFINITY, f32::max);
                ((min - BIN_GUARD).floor().max(0.) as usize)
                    ..((max + BIN_GUARD).ceil().min(side) as usize)
            };
            for y in span(1) {
                for x in span(0) {
                    a.clear();
                    a.extend(p);
                    clip(&a, 0, x as f32 - BIN_GUARD, 1., &mut b);
                    clip(&b, 0, (x + 1) as f32 + BIN_GUARD, -1., &mut a);
                    clip(&a, 1, y as f32 - BIN_GUARD, 1., &mut b);
                    clip(&b, 1, (y + 1) as f32 + BIN_GUARD, -1., &mut a);
                    if a.is_empty() {
                        continue;
                    }
                    let t = &mut leaves[y * CELLS + x];
                    t.start = t.start.min(first + k as u32);
                    t.end = t.end.max(first + k as u32 + 3);
                    for (level, nodes) in runs.iter_mut().enumerate() {
                        let node = &mut nodes[(y >> level) * (CELLS >> level) + (x >> level)];
                        match node.last_mut() {
                            Some(run) if k <= run.end => run.end = k + 1,
                            _ => node.push(k..k + 1),
                        }
                    }
                    t.gradient = std::array::from_fn(|j| t.gradient[j].max(gradient[j]));
                    for p in &a {
                        for channel in [2, 4, 6] {
                            t.uv.point([p[channel], p[channel + 1]]);
                        }
                    }
                }
            }
        }
        let mut levels = vec![leaves];
        let mut side = CELLS;
        while side > 1 {
            let n = side / 2;
            let mut parent = vec![Tile::empty(); n * n];
            let children = &levels[levels.len() - 1];
            for y in 0..side {
                for x in 0..side {
                    parent[(y / 2) * n + x / 2].extend(children[y * side + x]);
                }
            }
            levels.push(parent);
            side = n;
        }
        let strip_spans = levels
            .iter()
            .rev()
            .map(|level| {
                level
                    .iter()
                    .map(|t| {
                        if t.end == 0 {
                            (0, 0)
                        } else {
                            (t.start - first, t.end - first)
                        }
                    })
                    .collect()
            })
            .collect();
        for (tiles, runs) in levels.iter_mut().zip(runs) {
            for (tile, runs) in tiles.iter_mut().zip(runs) {
                if runs.is_empty() {
                    continue;
                }
                let base = packed.len();
                for run in runs {
                    append_run(packed, base, strip, run.start, run.end - 1);
                }
                tile.start = u32::try_from(base)?;
                tile.end = u32::try_from(packed.len())?;
            }
        }
        let root = &mut levels[CELLS.ilog2() as usize][0];
        root.start = u32::try_from(packed.len())?;
        packed.extend_from_slice(strip);
        root.end = u32::try_from(packed.len())?;
        levels.reverse();
        Ok(Self {
            levels,
            strip_spans,
        })
    }

    /// Conservative panel scissor and the shorter of its enclosing optical
    /// quadtree strip and contiguous native strip (including chromatic edges).
    pub fn surface_mesh(&self, eye: &Eye, frame: Frame) -> Option<(vk::Rect2D, u32, u32)> {
        self.surface_mesh_with_volume(eye, frame, None)
    }

    pub(crate) fn surface_mesh_with_volume(
        &self,
        eye: &Eye,
        frame: Frame,
        radius: Option<f32>,
    ) -> Option<(vk::Rect2D, u32, u32)> {
        const LEVEL: usize = CELLS.ilog2() as usize;
        const SIDE: usize = CELLS;
        let mut bounds = projected_volume(eye, frame, radius).uv;
        // Intersect oblique panes with the visible field before converting to
        // panel tiles. A corner behind the eye can give a full-eye AABB even
        // when only a narrow sliver of the finite pane is in front.
        if radius.is_none() {
            let [l, r, u, d] = eye.fov;
            let field = [[l,u],[r,u],[r,d],[l,d]].map(|p| p.map(f64::from));
            let mut tight = Bounds::empty();
            let pieces = if frame.curve > 0. {
                (frame.size[0] / frame.curve / 0.5).ceil().clamp(1., 16.) as usize
            } else { 1 };
            for i in 0..pieces {
                let patch = if pieces == 1 { frame } else {
                    let w = frame.logical[0] / pieces as f32;
                    frame.curved_rect([w * i as f32, 0., w, frame.logical[1]], 0.)
                };
                for [x,y] in arc_cone(eye, patch, field.to_vec()) {
                    tight.point([((x - f64::from(l)) / f64::from(r-l)) as f32,
                                 ((y - f64::from(u)) / f64::from(d-u)) as f32]);
                }
            }
            for i in 0..2 {
                bounds.lo[i] = bounds.lo[i].max(tight.lo[i] - 1e-5);
                bounds.hi[i] = bounds.hi[i].min(tight.hi[i] + 1e-5);
            }
        }
        let mut lo = [SIDE; 2];
        let mut hi = [0; 2];
        let mut span = (u32::MAX, 0);
        // DFS needs at most three pending siblings per quadtree level.
        let mut nodes = [(0usize, 0usize, 0usize); 1 + 3 * LEVEL];
        let mut used = 1;
        while used > 0 {
            used -= 1;
            let (level, x, y) = nodes[used];
            let i = (y << level) + x;
            let tile = self.levels[level][i];
            if tile.end == 0 || !tile.uv.includes(&bounds) {
                continue;
            }
            if level != LEVEL
                && !(0..2).all(|j| bounds.lo[j] <= tile.uv.lo[j] && tile.uv.hi[j] <= bounds.hi[j])
            {
                for dy in 0..2 {
                    for dx in 0..2 {
                        nodes[used] = (level + 1, 2 * x + dx, 2 * y + dy);
                        used += 1;
                    }
                }
                continue;
            }
            let native = self.strip_spans[level][i];
            span.0 = span.0.min(native.0);
            span.1 = span.1.max(native.1);
            let shift = LEVEL - level;
            lo = [lo[0].min(x << shift), lo[1].min(y << shift)];
            hi = [hi[0].max((x + 1) << shift), hi[1].max((y + 1) << shift)];
        }
        if hi[0] == 0 {
            return None;
        }
        let v = eye.viewport;
        let start = [
            lo[0] as u32 * v.extent.width / SIDE as u32,
            lo[1] as u32 * v.extent.height / SIDE as u32,
        ];
        let end = [
            (hi[0] as u32 * v.extent.width).div_ceil(SIDE as u32),
            (hi[1] as u32 * v.extent.height).div_ceil(SIDE as u32),
        ];
        let differing = (lo[0] ^ (hi[0] - 1)) | (lo[1] ^ (hi[1] - 1));
        let shift = differing.checked_ilog2().map_or(0, |bit| bit as usize + 1);
        let level = LEVEL - shift;
        let tile = self.levels[level][(lo[1] >> shift) * (1 << level) + (lo[0] >> shift)];
        let native = (self.levels[0][0].start + span.0, span.1 - span.0);
        let (first, count) = if native.1 < tile.end - tile.start {
            native
        } else {
            (tile.start, tile.end - tile.start)
        };
        Some((
            vk::Rect2D {
                offset: vk::Offset2D {
                    x: v.offset.x + start[0] as i32,
                    y: v.offset.y + start[1] as i32,
                },
                extent: vk::Extent2D {
                    width: end[0] - start[0],
                    height: end[1] - start[1],
                },
            },
            first,
            count,
        ))
    }

    pub fn full_range(&self) -> (u32, u32) {
        let root = self.levels[0][0];
        (root.start, root.end - root.start)
    }

    /// The tile bounds enclose all three calibrated rays. A homography over a
    /// forward-facing planar footprint attains its extrema at its four corners.
    fn proves_solid(eye: &Eye, surface: &Surface, tile: Tile, optimized: bool) -> bool {
        Self::proves_interior(eye, surface, tile, optimized, false)
    }

    pub(crate) fn covers_optical_field(&self, eye: &Eye, surface: &Surface) -> bool {
        Self::proves_interior(eye, surface, self.levels[0][0], true, true)
    }

    fn proves_interior(eye: &Eye, surface: &Surface, tile: Tile, optimized: bool, geometry_only: bool) -> bool {
        let f = surface.frame;
        if f.curve != 0.
            || surface.tint[3] != 1.
            || surface.texture.is_none()
            || !matches!(surface.effect, crate::SurfaceEffect::None)
            || (!geometry_only && !surface.coverage.has_solid())
        {
            return false;
        }
        let [mut u0, mut v0, mut u1, mut v1] = tile.uv.shader_bounds();
        if geometry_only {
            // Every channel rejects rays outside the optical mask in the shader.
            u0 = u0.max(0.);
            v0 = v0.max(0.);
            u1 = u1.min(1.);
            v1 = v1.min(1.);
            if u0 > u1 || v0 > v1 { return false; }
        } else if u0 < 0. || v0 < 0. || u1 > 1. || v1 > 1. {
            return false;
        }
        let q = [eye.rotation[0], eye.rotation[1], eye.rotation[2]];
        let [left, right, up, down] = eye.fov;
        let mut extent = Bounds::empty();
        let normal = f.normal();
        let mut max_travel = 0f32;
        let mut min_cos = f32::INFINITY;
        let mut max_ray = 0f32;
        for u in [u0, u1] {
            for v in [v0, v1] {
                let dir = [left + (right - left) * u, up + (down - up) * v, -1.];
                let ray = add(
                    dir,
                    scale(
                        cross(q, add(cross(q, dir), scale(dir, eye.rotation[3]))),
                        2.,
                    ),
                );
                let Some((xy, travel)) = f.project(eye.origin, ray) else {
                    return false;
                };
                // The corner denominators have one sign on a forward-facing plane.
                let incidence = dot(ray, normal).abs();
                min_cos = min_cos.min(incidence);
                max_travel = max_travel.max(travel);
                max_ray = max_ray.max(dot(ray, ray).sqrt());
                extent.point(xy);
            }
        }
        let span = std::array::from_fn::<_, 2, _>(|j| extent.hi[j] - extent.lo[j]);
        let pixels = eye.viewport.extent.width.min(eye.viewport.extent.height) as f32;
        let step = (tile.gradient[0] * (right - left)).hypot(tile.gradient[1] * (down - up))
            * CELLS as f32
            / pixels;
        // For P=origin+t*ray on n.P=d, dP=t*(dr-ray*(n.dr)/(n.ray)).
        // The closest denominator and longest ray occur at footprint corners.
        let world_step = max_travel * step * (1. + max_ray / min_cos);
        let tex_step = world_step / f.size[0].min(f.size[1]);
        let sdf_step = world_step * (f.logical[0] / f.size[0]).max(f.logical[1] / f.size[1]);
        // Offset of the rounded-rectangle signed distance. Its sublevel set
        // is convex, so all four corners enclose every projected sample.
        let margin = 1.
            + if optimized {
                2. * sdf_step
            } else {
                span[0].hypot(span[1])
            };
        if !margin.is_finite() {
            return false;
        }
        let radius = surface.corner_radius_px.max(0.);
        for x in [extent.lo[0], extent.hi[0]] {
            for y in [extent.lo[1], extent.hi[1]] {
                let qx = radius - x.min(f.logical[0] - x);
                let qy = radius - y.min(f.logical[1] - y);
                let signed = qx.max(qy).min(0.) + qx.max(0.).hypot(qy.max(0.)) - radius;
                if signed >= -margin {
                    return false;
                }
            }
        }
        if geometry_only || surface.coverage.fully_solid() {
            return true;
        }
        let guard = 4. * tex_step.max(surface.coverage.texel_uv) + tex_step;
        surface.coverage.solid_rect([
            extent.lo[0] / f.logical[0] - guard,
            extent.lo[1] / f.logical[1] - guard,
            extent.hi[0] / f.logical[0] + guard,
            extent.hi[1] / f.logical[1] + guard,
        ])
    }

    pub(crate) fn certify_colour(
        &self,
        scene: &mut crate::scene::Scene,
        i: usize,
        eye: &Eye,
        s: &Surface,
    ) -> u64 {
        let certs = s.coverage.constant_rects;
        if s.texture.is_none()
            || s.frame.curve != 0.
            || !matches!(s.effect, crate::SurfaceEffect::None)
            || !certs.iter().any(|r| r[2] > r[0] && r[3] > r[1])
        {
            return 0;
        }
        let Some((bounds, _, _)) = self.surface_mesh(eye, s.frame) else {
            return 0;
        };
        let areas = certs.map(|r| {
            if r[0] >= r[2] || r[1] >= r[3] {
                return None;
            }
            let mut covered = *s;
            covered.coverage = hyperspace_scene::coverage::AlphaCoverage {
                opaque_interior: r,
                texel_uv: s.coverage.texel_uv,
                ..Default::default()
            };
            self.solid_scissor(eye, &covered, bounds)
        });
        scene.set_constant_colour(i, s, areas);
        areas
            .iter()
            .flatten()
            .map(|r| u64::from(r.extent.width) * u64::from(r.extent.height))
            .sum()
    }

    /// Largest rectangular union of opaque physical cells in this draw's scissor.
    /// All three actual optical rays, including their filter footprint, must pass.
    pub(crate) fn solid_scissor(
        &self,
        eye: &Eye,
        surface: &Surface,
        draw: vk::Rect2D,
    ) -> Option<vk::Rect2D> {
        self.solid_piece(eye, surface, draw, &[])
    }

    pub(crate) fn solid_piece(
        &self,
        eye: &Eye,
        surface: &Surface,
        draw: vk::Rect2D,
        halfspaces: &[[f32; 3]],
    ) -> Option<vk::Rect2D> {
        const LEVEL: usize = CELLS.ilog2() as usize;
        const SIDE: usize = 1 << LEVEL;
        if !surface.coverage.has_solid()
            || surface.frame.curve != 0.
            || surface.texture.is_none()
            || !matches!(surface.effect, crate::SurfaceEffect::None)
            || surface.tint[3] != 1.
            || u64::from(draw.extent.width) * u64::from(draw.extent.height) < 32768
        {
            return None;
        }
        let view = eye.viewport;
        if view.extent.width == 0 || view.extent.height == 0 {
            return None;
        }
        let tile_range = |offset: i32, length: u32, size: u32| {
            let lo = offset.max(0) as u64;
            let hi = lo + u64::from(length);
            let scale = |n: u64| (n * SIDE as u64).min(u64::from(size) * SIDE as u64);
            ((scale(lo) / u64::from(size)) as usize)
                ..((scale(hi).div_ceil(u64::from(size))) as usize)
        };
        let xs = tile_range(
            draw.offset.x - view.offset.x,
            draw.extent.width,
            view.extent.width,
        );
        let ys = tile_range(
            draw.offset.y - view.offset.y,
            draw.extent.height,
            view.extent.height,
        );
        // A parent encloses all calibrated rays and maximum gradients of
        // its children. Reuse successful 4x4 proofs, retaining the per-leaf
        // check for partially covered cells and the original optical mask.
        let certify = |tile: Tile| {
            tile.end != 0 && halfspaces.iter().all(|&[a,b,c]| {
                        // Extremum of the linear divider over all RGB rays of
                        // this native cell, with an outward rounding guard.
                        let [l,t,r,d] = tile.uv.shader_bounds();
                        let lower = c + a * (if a < 0. { r } else { l })
                                      + b * (if b < 0. { d } else { t });
                        lower > 2e-5 * (1. + a.abs() + b.abs() + c.abs())
                    }) && Self::proves_solid(eye, surface, tile, true)
        };
        const BLOCK_SIDE: usize = SIDE / 4;
        let mut coarse = [None; BLOCK_SIDE * BLOCK_SIDE];
        let mut heights = [0usize; SIDE + 1];
        let mut best = [0usize; 4];
        let mut largest = 0;
        for y in ys {
            // Largest rectangle under the histogram of consecutive certified rows.
            let mut stack = [(0usize, 0usize); SIDE + 1];
            let mut len = 0;
            for x in xs.start..=xs.end {
                let solid = x < xs.end && {
                    let tile = self.levels[LEVEL][y * SIDE + x];
                    let block = (y / 4) * BLOCK_SIDE + x / 4;
                    tile.end != 0 && (*coarse[block].get_or_insert_with(||
                        certify(self.levels[LEVEL-2][block])) || certify(tile))
                };
                heights[x] = if solid { heights[x] + 1 } else { 0 };
                let mut left = x;
                while len > 0 && stack[len - 1].1 > heights[x] {
                    len -= 1;
                    let (start, height) = stack[len];
                    left = start;
                    let area = (x - start) * height;
                    if area > largest {
                        largest = area;
                        best = [start, y + 1 - height, x, y + 1];
                    }
                }
                if heights[x] > 0 && (len == 0 || stack[len - 1].1 < heights[x]) {
                    stack[len] = (left, heights[x]);
                    len += 1;
                }
            }
        }
        if largest == 0 {
            return None;
        }
        // Inset one physical pixel at the union's exterior; internal seams have
        // the same proof on both sides and need no additional raster draw.
        let edges = |lo: usize, hi: usize, size: u32| {
            let l = (lo as u32 * size).div_ceil(SIDE as u32) + 1;
            let r = (hi as u32 * size / SIDE as u32).saturating_sub(1);
            (l, r.saturating_sub(l))
        };
        let (x, width) = edges(best[0], best[2], view.extent.width);
        let (y, height) = edges(best[1], best[3], view.extent.height);
        crate::intersect_scissor(
            draw,
            vk::Rect2D {
                offset: vk::Offset2D {
                    x: view.offset.x + x as i32,
                    y: view.offset.y + y as i32,
                },
                extent: vk::Extent2D { width, height },
            },
        )
    }

    pub(crate) fn opaque_core(
        &self,
        eye: &Eye,
        surface: &Surface,
        optimized: bool,
    ) -> Option<(vk::Rect2D, u32, u32)> {
        for (level, tiles) in self.levels[..=FOOTPRINT_LEVEL].iter().enumerate() {
            let side = 1u32 << level;
            for (i, tile) in tiles.iter().enumerate() {
                if tile.end == 0 || !Self::proves_solid(eye, surface, *tile, optimized) {
                    continue;
                }
                // Keep derivative helper lanes inside the proven optical cell.
                let rect = eye.viewport;
                let edges = |size: u32, n: u32| {
                    (
                        (size * n).div_ceil(side) + 2,
                        (size * (n + 1) / side).saturating_sub(2),
                    )
                };
                let (x, r) = edges(rect.extent.width, i as u32 % side);
                let (y, b) = edges(rect.extent.height, i as u32 / side);
                if r > x && b > y {
                    return Some((
                        vk::Rect2D {
                            offset: vk::Offset2D {
                                x: rect.offset.x + x as i32,
                                y: rect.offset.y + y as i32,
                            },
                            extent: vk::Extent2D {
                                width: r - x,
                                height: b - y,
                            },
                        },
                        tile.start,
                        tile.end - tile.start,
                    ));
                }
            }
        }
        None
    }

    /// Cull a whole rear surface only when every calibrated optical tile it
    /// could touch lies inside one nearer, fully covered foreground layer.
    fn hides(
        &self,
        eye: &Eye,
        front: &(Projection, Surface),
        back: &(Projection, Surface),
    ) -> bool {
        let (f, b) = (&front.0, &back.0);
        if !front.1.coverage.has_solid()
            || front.1.texture.is_none()
            || !(0..2).all(|i| f.uv.lo[i] < b.uv.lo[i] && b.uv.hi[i] < f.uv.hi[i])
            || !(f.depth[1] + 2e-5 * (1. + f.depth[1].abs() + b.depth[0].abs()) < b.depth[0])
        {
            return false;
        }
        let mut hit = false;
        for tile in &self.levels[FOOTPRINT_LEVEL] {
            if tile.end != 0 && tile.uv.includes(&b.uv) {
                hit = true;
                if !Self::proves_solid(eye, &front.1, *tile, true) {
                    return false;
                }
            }
        }
        hit
    }

    pub fn regions(
        &self,
        eye: &Eye,
        surfaces: &[Surface],
        projections: bool,
        occluded: Option<&mut usize>,
    ) -> Result<Vec<OpticalRegion>> {
        let candidates: Vec<_> = surfaces
            .iter()
            .map(|s| {
                (
                    projected_volume(eye, s.bounds_frame(), s.volume_radius()),
                    *s,
                )
            })
            .collect();
        let root = self.levels[0][0];
        let mut visible: Vec<_> = candidates
            .iter()
            .filter(|(p, _)| root.uv.includes(&p.uv))
            .collect();
        if let Some(occluded) = occluded {
            let before = visible.len();
            visible.retain(|back| !candidates.iter().any(|front| self.hides(eye, front, back)));
            *occluded = before - visible.len();
        }
        if !projections {
            let groups = depth_groups(eye, root.uv, &visible);
            let mut regions = Vec::new();
            let mut ordered = Vec::with_capacity(MAX_SURFACES);
            for group in groups.iter().rev() {
                if let [i] = group.as_slice() {
                    ordered.push(*i);
                    if ordered.len() < MAX_SURFACES {
                        continue;
                    }
                }
                if !ordered.is_empty() {
                    ordered.reverse();
                    regions.push(region(eye, root, eye.viewport, &visible, Some(&ordered)));
                    ordered.clear();
                }
                if group.len() > 1 {
                    let members: Vec<_> = group.iter().map(|&i| visible[i]).collect();
                    // Large intersecting planes only change order along their seam.
                    // Prove painter order per optical tile away from that seam.
                    let large_pair = members.len() == 2 && members.iter().all(|(p, surface)| {
                        let [l, t, r, b] = p.uv.shader_bounds();
                        surface.frame.curve == 0. && surface.texture.is_some()
                            && matches!(surface.effect, crate::SurfaceEffect::None)
                            && (r.min(1.) - l.max(0.)).max(0.) * (b.min(1.) - t.max(0.)).max(0.) > 0.25
                    });
                    if group.len() <= MAX_SURFACES {
                        let root_region = region(eye, root, eye.viewport, &members, None);
                        if root_region.plane_draws.is_some() {
                            regions.push(root_region);
                            continue;
                        }
                    }
                    if group.len() == 2 && !large_pair {
                        regions.push(region(eye, root, eye.viewport, &members, None));
                    } else {
                        regions.extend(self.partition(eye, &members, false)?);
                    }
                }
            }
            if !ordered.is_empty() {
                ordered.reverse();
                regions.push(region(eye, root, eye.viewport, &visible, Some(&ordered)));
            }
            return Ok(regions);
        }
        if visible.len() <= MAX_SURFACES
            && let Some(order) = depth_order(eye, root.uv, &visible)
        {
            return Ok(vec![region(eye, root, eye.viewport, &visible, Some(&order))]);
        }
        self.partition(eye, &visible, true)
    }

    fn partition(
        &self,
        eye: &Eye,
        candidates: &[&(Projection, Surface)],
        projections: bool,
    ) -> Result<Vec<OpticalRegion>> {
        let mut regions = Vec::new();
        let mut queue = vec![(0usize, 0usize, 0usize)];
        while let Some((level, x, y)) = queue.pop() {
            let side = 1 << level;
            let t = self.levels[level][y * side + x];
            if t.end == 0 {
                continue;
            }
            let visible: Vec<_> = candidates
                .iter()
                .copied()
                .filter(|(p, _)| t.uv.includes(&p.uv))
                .collect();
            if visible.is_empty() && !projections {
                continue;
            }
            let certified = (visible.len() <= MAX_SURFACES)
                .then(|| depth_order(eye, t.uv, &visible))
                .flatten();
            // Splitting a cycle replicated in all four children multiplies
            // commands without removing a rank comparison. Subdivide a real
            // seam only where enough children become cheaper. An unsplit
            // component still evaluates exact per-channel depth in the shader.
            let seam_saves_work = certified.is_none()
                && level < 3
                && (projections || {
                    let parent_cost = visible.len() * visible.len();
                    let mut child_cost = 0;
                    let mut commands = 0;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let child =
                                self.levels[level + 1][(2 * y + dy) * (2 * side) + 2 * x + dx];
                            if child.end == 0 {
                                continue;
                            }
                            let faces: Vec<_> = visible
                                .iter()
                                .copied()
                                .filter(|(p, _)| child.uv.includes(&p.uv))
                                .collect();
                            let cost: usize = depth_groups(eye, child.uv, &faces)
                                .iter()
                                .map(|g| match g.len() {
                                    2 => 3,
                                    n => n * n,
                                })
                                .sum();
                            child_cost += cost * faces.len();
                            commands += cost;
                        }
                    }
                    commands <= parent_cost * 2 && child_cost < 3 * parent_cost * visible.len()
                });
            if visible.len() > MAX_SURFACES || seam_saves_work {
                ensure!(
                    level + 1 < self.levels.len(),
                    "direct optical tile ({x},{y}) covers {} surfaces; local limit {MAX_SURFACES}",
                    visible.len()
                );
                for j in 0..2 {
                    for i in 0..2 {
                        queue.push((level + 1, x * 2 + i, y * 2 + j));
                    }
                }
                continue;
            }
            // Half-open integer pixel ownership, split exactly at pixel centres.
            let edge = |width: u32, n: usize| {
                ((2 * u64::from(width) * n as u64 + side as u64 - 1) / (2 * side as u64)) as u32
            };
            let v = eye.viewport;
            let (x0, y0) = (edge(v.extent.width, x), edge(v.extent.height, y));
            let (w, h) = (
                edge(v.extent.width, x + 1) - x0,
                edge(v.extent.height, y + 1) - y0,
            );
            if w == 0 || h == 0 {
                continue;
            }
            let scissor = vk::Rect2D {
                offset: vk::Offset2D {
                    x: v.offset.x + x0 as i32,
                    y: v.offset.y + y0 as i32,
                },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            };
            if !projections && certified.is_none() {
                // Only surfaces in the same depth cycle need per-fragment rank
                // comparisons. Other groups blend in their certified order.
                for group in depth_groups(eye, t.uv, &visible).into_iter().rev() {
                    let members: Vec<_> = group.into_iter().map(|i| visible[i]).collect();
                    regions.push(region(
                        eye,
                        t,
                        scissor,
                        &members,
                        (members.len() == 1).then_some(&[0][..]),
                    ));
                }
            } else {
                regions.push(region(eye, t, scissor, &visible, certified.as_deref()));
            }
        }
        Ok(regions)
    }
}

fn region(
    eye: &Eye,
    t: Tile,
    scissor: vk::Rect2D,
    visible: &[&(Projection, Surface)],
    order: Option<&[usize]>,
) -> OpticalRegion {
    let mut bounds = [[0.; 4]; MAX_SURFACES];
    let n = order.map_or(visible.len(), <[usize]>::len);
    let surfaces: Vec<_> = (0..n)
        .map(|i| {
            let (projection, surface) = visible[order.map_or(i, |indices| indices[i])];
            bounds[i] = projection.uv.shader_bounds();
            *surface
        })
        .collect();
    // in_rank counts farther hits, not the index in a total sort. A
    // farther shape can miss; it raises the lower bound only if it covers
    // every ray. Mutually disjoint neighbours cannot both raise the rank.
    let mut rank_bounds = vec![(0, 0); n];
    let mut farther = vec![0u32; n];
    if order.is_none() {
        let mut adjacent = vec![0u32; n];
        let covers: Vec<_> = visible
            .iter()
            .map(|(_, s)| OpticalGrid::proves_interior(eye, s, t, true, true))
            .collect();
        for j in 0..n {
            for i in 0..j {
                match overlap(eye, t.uv, visible[i], visible[j]) {
                    Overlap::Disjoint => continue,
                    Overlap::Ordered { a_nearer } => {
                        let (near, far) = if a_nearer { (i, j) } else { (j, i) };
                        farther[near] |= 1 << far;
                        rank_bounds[near].0 += usize::from(covers[far]);
                    }
                    Overlap::Crossing => {
                        farther[i] |= 1 << j;
                        farther[j] |= 1 << i;
                    }
                }
                adjacent[i] |= 1 << j;
                adjacent[j] |= 1 << i;
            }
        }
        fn clique(mask: u32, adj: &[u32]) -> usize {
            if mask == 0 {
                return 0;
            }
            let i = mask.trailing_zeros() as usize;
            let rest = mask & (mask - 1);
            let with = 1 + clique(rest & adj[i], adj);
            if with >= rest.count_ones() as usize {
                with
            } else {
                with.max(clique(rest, adj))
            }
        }
        for (i, range) in rank_bounds.iter_mut().enumerate() {
            range.1 = clique(farther[i], &adjacent);
        }
    }
    let plane_draws = order
        .is_none()
        .then(|| {
            let limit = rank_bounds
                .iter()
                .map(|(min, max)| max - min + 1)
                .sum::<usize>();
            plane_draws(eye, &surfaces, limit)
        })
        .flatten();
    OpticalRegion {
        plane_draws,
        farther_masks: farther,
        rank_bounds,
        ordered: order.is_some(),
        first: t.start,
        count: t.end - t.start,
        scissor,
        surfaces,
        bounds,
    }
}

#[cfg(test)]
mod order_tests {
    use super::*;
    use hyperspace_scene::coverage::AlphaCoverage;

    fn surface(center: [f32; 3], yaw: f32, curve: f32) -> Surface {
        let mut frame = Frame::new(center, [1.2, 1.0], [1600., 900.], [0., yaw, 0.]);
        frame.curve = curve;
        Surface {
            footer_plane: None,
            frame,
            texture: None,
            coverage: AlphaCoverage::default(),
            island: None,
            corner_radius_px: 0.,
            glass_edge: true,
            effect: Default::default(),
            tint: [1.; 4],
        }
    }

    #[test]
    fn finite_surround_and_rgb_ranks_agree_with_ray_hits() {
        let eye = Eye {
            rotation: [0., 0., 0., 1.],
            origin: [0.032, 0., 0.],
            fov: [-1., 1., 1., -1.],
            panel_rotation: [1., 0., 0., 1.],
            viewport: vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: 1280, height: 1280 } },
            first_index: 0,
            index_count: 0,
        };
        let full = Bounds {
            lo: [0.; 2],
            hi: [1.; 2],
        };
        // Three independent windows each have two controls on their own sheet.
        // A tilted window crosses the middle sheet. On every non-disjoint pair
        // contraction must preserve the order (or true cycle) of the full graph.
        let mut sheets = Vec::new();
        for (owner, x) in [-0.65, 0., 0.65].into_iter().enumerate() {
            for dx in [-0.1, 0.1] {
                let mut leaf = surface([x + dx, 0., -1.2], 0., 0.);
                leaf.frame.size = [0.17, 0.12];
                leaf.footer_plane = Some(owner);
                sheets.push(leaf);
            }
        }
        sheets.push(surface([0., 0., -1.2], 32., 0.));
        let items: Vec<_> = sheets.iter().map(|&s| (projected(&eye, s.frame), s)).collect();
        let leaves: Vec<_> = items.iter().collect();
        let positions = |groups: Vec<Vec<usize>>| {
            let mut positions = vec![usize::MAX; leaves.len()];
            for (group, indices) in groups.into_iter().enumerate() {
                for index in indices { assert_eq!(positions[index], usize::MAX); positions[index] = group; }
            }
            assert!(!positions.contains(&usize::MAX));
            positions
        };
        let base = positions(primitive_depth_groups(&eye, full, &leaves));
        let grouped = positions(depth_groups(&eye, full, &leaves));
        for j in 0..leaves.len() {
            for i in 0..j {
                if !matches!(overlap(&eye, full, leaves[i], leaves[j]), Overlap::Disjoint) {
                    assert_eq!(base[i].cmp(&base[j]), grouped[i].cmp(&grouped[j]));
                }
            }
        }
        let mut surround = [
            surface([-0.8, 0., -1.6], -25., 0.),
            surface([0., 0., -1.8], 0., 0.),
            surface([0.8, 0., -1.6], 25., 0.),
        ];
        for s in &mut surround {
            s.frame.size[0] = 0.68;
        }
        let items = surround.map(|s| (projected(&eye, s.frame), s));
        let ordered = depth_order(&eye, full, &items.iter().collect::<Vec<_>>());
        assert!(ordered.is_some());
        let shapes = [
            surface([0., 0., -1.], -29., 0.),
            surface([0., 0., -1.], 28., 0.),
            surface([0.62, 0., -1.2], -15., 0.),
        ];
        let textured = shapes.map(|mut s| {
            s.texture = Some(crate::Texture {
                view: vk::ImageView::null(), sampler: vk::Sampler::null(), chroma: None,
            });
            s
        });
        for shapes in [&textured[..2], &textured[..]] {
            let items: Vec<_> = shapes.iter().map(|&s| (projected(&eye, s.frame), s)).collect();
            let faces = items.iter().collect::<Vec<_>>();
            assert!(matches!(
                overlap(&eye, full, faces[0], faces[1]),
                Overlap::Crossing
            ));
            let tile = Tile { uv: full, start: 0, end: 3, ..Tile::empty() };
            let r = region(&eye, tile, eye.viewport, &faces, None);
            if shapes.len() == 2 {
                let draws = r.plane_draws.as_ref().expect("true two-window split");
                assert_eq!(draws.len(), 3);
                assert_eq!(draws.iter().filter(|(_, code)| *code == -1).count(), 1);
            }
            for y in 0..27 {
                for x in 0..95 {
                    for (channel, shift) in [-0.018, 0., 0.021].into_iter().enumerate() {
                        let ray = [(x as f32 - 47.) / 60. + shift, (y as f32 - 13.) / 33., -1.];
                        let mut hits: Vec<_> = shapes
                            .iter()
                            .enumerate()
                            .filter_map(|(i, s)| {
                                let (uv, t) = s.frame.project(eye.origin, ray)?;
                                s.frame.inside(uv).then_some((i, t))
                            })
                            .collect();
                        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
                        // Independent dual-source transmittance at each physical
                        // subpixel, including clear and fully opaque layers.
                        let alpha = [[0., 0.75, 1.], [0.4, 1., 0.1], [0.9, 0.2, 0.55]];
                        let layer = |dst: f32, i: usize| {
                            let a = alpha[i][channel];
                            let source = (1 + i + channel) as f32 / 6.;
                            source * a + (1. - a) * dst
                        };
                        let mut original = 0.125;
                        let mut pruned = original;
                        for (rank, (i, _)) in hits.iter().enumerate() {
                            let (min, max) = r.rank_bounds[*i];
                            for &(far, _) in &hits[..rank] {
                                assert_ne!(r.farther_masks[*i] & (1 << far), 0);
                            }
                            original = layer(original, *i);
                            if (min..=max).contains(&rank) {
                                pruned = layer(pruned, *i);
                            }
                        }
                        assert_eq!(original, pruned);
                        let mut ordered = Vec::new();
                        let plan = r.plane_draws.as_ref().expect("finite divider schedule");
                        for &(i, code) in plan {
                            let Some((_, t)) = hits.iter().find(|(id, _)| *id == i) else {
                                continue;
                            };
                            let included = (0..shapes.len()).all(|j| {
                                if code < 0 {
                                    return true;
                                }
                                let mask = 1 << j;
                                let front = (code >> 12) & 4095;
                                if (code | front) & mask == 0 {
                                    return true;
                                }
                                let f = shapes[j].frame;
                                let n = f.normal();
                                let distance = dot(sub(f.position, eye.origin), n) / dot(ray, n);
                                let nearer = distance <= 0. || distance > *t || distance == *t && j > i;
                                nearer == (front & mask != 0)
                            });
                            if code >= 1 << 28 {
                                let uv = [(ray[0] + 1.) * 0.5, (1. - ray[1]) * 0.5];
                                let certified = piece_halfspaces(&eye, shapes, i, code).iter().all(|h|
                                    h[0]*uv[0] + h[1]*uv[1] + h[2] > 2e-5 * (1. + h[0].abs() + h[1].abs() + h[2].abs()));
                                assert!(!certified || included);
                            }
                            if included {
                                if code >= 1 << 28 {
                                    let frame=piece_frame(&eye,shapes,i,code).expect("conservative half-space bounds");
                                    let (uv, _)=frame.project(eye.origin,ray).expect("positive clipped-plane hit");
                                    assert!(frame.inside(uv));
                                }
                                ordered.push(i);
                            }
                        }
                        assert_eq!(ordered, hits.iter().map(|h| h.0).collect::<Vec<_>>());
                        assert_eq!(ordered.into_iter().fold(0.125, layer), original);
                    }
                }
            }
        }
    }

    #[test]
    fn sphere_uses_the_finite_cone_and_plane() {
        let eye = Eye {
            rotation: [0., 0., 0., 1.],
            origin: [0.; 3],
            fov: [-1., 1., 1., -1.],
            panel_rotation: [1., 0., 0., 1.],
            viewport: vk::Rect2D::default(),
            first_index: 0,
            index_count: 0,
        };
        let full = Bounds {
            lo: [0.; 2],
            hi: [1.; 2],
        };
        let mut orb = surface([0., 0., -1.], 0., 0.);
        orb.effect = crate::SurfaceEffect::Mesh {
            radius: 0.12,
            root: 0,
            progress: None,
            opacity: 1.,
        };
        let pair = |s: Surface| (projected_volume(&eye, s.frame, s.volume_radius()), s);
        let orb = pair(orb);
        let test = |f| overlap(&eye, full, &orb, &pair(f));
        assert!(matches!(
            test(surface([0., 0., -1.], 30., 0.)),
            Overlap::Crossing
        ));
        assert!(matches!(
            test(surface([0., 0., -1.7], 30., 0.)),
            Overlap::Ordered { a_nearer: true }
        ));
        assert!(matches!(
            test(surface([0., 0., -0.6], -10., 0.)),
            Overlap::Ordered { a_nearer: false }
        ));
        assert!(matches!(
            test(surface([0.9, 0.7, -1.], 35., 0.)),
            Overlap::Disjoint
        ));
    }

    #[test]
    fn opaque_core_contains_only_rounded_interior_for_all_calibrated_rays() {
        let mut levels: Vec<_> = (0..=FOOTPRINT_LEVEL)
            .map(|level| vec![Tile::empty(); 1 << (2 * level)])
            .collect();
        let i = 5;
        levels[2][i] = Tile {
            uv: Bounds {
                lo: [0.49, 0.49],
                hi: [0.51, 0.51],
            },
            gradient: [1. / 64.; 2],
            start: 17,
            end: 35,
        };
        let mut grid = OpticalGrid {
            levels,
            strip_spans: vec![],
        };
        let eye = Eye {
            rotation: [0., 0., 0., 1.],
            origin: [0.; 3],
            fov: [-1., 1., 1., -1.],
            panel_rotation: [1., 0., 0., 1.],
            viewport: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 100 },
                extent: vk::Extent2D {
                    width: 100,
                    height: 100,
                },
            },
            first_index: 0,
            index_count: 0,
        };
        let mut window = surface([0., 0., -1.], 0., 0.);
        window.texture = Some(crate::Texture {
            chroma: None,
            view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
        });
        window.coverage.solid = [u32::MAX; 2];
        window.corner_radius_px = 20.;
        let (rect, first, count) = grid.opaque_core(&eye, &window, true).unwrap();
        assert_eq!((first, count), (17, 18));
        assert_eq!(
            (
                rect.offset.x,
                rect.offset.y,
                rect.extent.width,
                rect.extent.height
            ),
            (27, 127, 21, 21)
        );
        for x in [0.49, 0.50, 0.51] {
            for y in [0.49, 0.50, 0.51] {
                let (xy, _) = window
                    .frame
                    .project(eye.origin, [2. * x - 1., 1. - 2. * y, -1.])
                    .unwrap();
                assert!(window.frame.inside_rounded(xy, window.corner_radius_px));
            }
        }
        grid.levels[2][i].uv.hi[0] = 1.01;
        assert!(grid.opaque_core(&eye, &window, true).is_none());
        grid.levels[2][i].uv.hi = [0.51, 0.51];
        window.frame.position[0] = 0.99 * window.frame.size[0] / 2.;
        assert!(grid.opaque_core(&eye, &window, true).is_none());

        // The full-field shader still samples alpha and masks invalid lens rays.
        grid.levels[0][0] = grid.levels[2][i];
        grid.levels[0][0].uv = Bounds { lo: [-0.1; 2], hi: [1.1; 2] };
        window.frame.position = [0., 0., -1.];
        window.frame.size = [6.; 2];
        window.coverage = Default::default();
        assert!(grid.covers_optical_field(&eye, &window));
        window.frame.position[0] = 3.;
        assert!(!grid.covers_optical_field(&eye, &window));
    }

    #[test]
    fn ordered_regions_preserve_depth_and_reject_crossing_surfaces() {
        let eye = Eye {
            rotation: [0., 0., 0., 1.],
            origin: [0.032, 0., 0.],
            fov: [-1., 1., 1., -1.],
            panel_rotation: [1., 0., 0., 1.],
            viewport: vk::Rect2D::default(),
            first_index: 0,
            index_count: 0,
        };
        let full = Bounds {
            lo: [0.; 2],
            hi: [1.; 2],
        };
        let cone = Bounds {
            lo: [0.55, 0.46],
            hi: [0.58, 0.54],
        };
        let ordered = |s: &[Surface], uv| {
            let items: Vec<_> = s.iter().map(|s| (projected(&eye, s.frame), *s)).collect();
            depth_order(&eye, uv, &items.iter().collect::<Vec<_>>())
                .map(|indices| indices[..s.len()].iter().map(|&i| s[i]).collect::<Vec<_>>())
        };
        let crossing = [
            surface([0., 0., -1.], -25., 0.),
            surface([0., 0., -1.], 25., 0.),
        ];
        assert!(ordered(&crossing, full).is_none());
        let surround = [
            surface([0., 0., -0.5], 0., 0.),
            crossing[0],
            crossing[1],
            surface([0., 0., -2.0], 0., 0.),
        ];
        let pairs: Vec<_> = surround
            .iter()
            .map(|s| (projected(&eye, s.frame), *s))
            .collect();
        let groups = depth_groups(&eye, full, &pairs.iter().collect::<Vec<_>>());
        assert_eq!(groups, [vec![0], vec![1, 2], vec![3]]);

        let mut cropped = crossing;
        for s in &mut cropped {
            s.frame = s.frame.rect([1024., 0., 576., 900.], 0.);
        }
        let order = ordered(&cropped, full).expect("crossing lies outside the cropped overlap");
        let ray = [0.4, 0., -1.];
        let hits: Vec<_> = order
            .iter()
            .map(|shape| shape.frame.project(eye.origin, ray).unwrap().1)
            .collect();
        assert!(hits[0] < hits[1]);
        let mixed = [
            surface([0., 0., -1.5], 8., 1.8),
            crossing[0],
            crossing[1],
            surface([0., 0., -2.], -10., 0.),
        ];
        let ordered = ordered(&mixed, cone).unwrap();
        for row in 0..45 {
            for col in 0..63 {
                let u = cone.lo[0] + (cone.hi[0] - cone.lo[0]) * (col as f32 + 0.5) / 63.;
                let v = cone.lo[1] + (cone.hi[1] - cone.lo[1]) * (row as f32 + 0.5) / 45.;
                let dir = [2. * u - 1., 1. - 2. * v, -1.];
                let distances: Vec<_> = ordered
                    .iter()
                    .filter_map(|s| {
                        s.frame
                            .project(eye.origin, dir)
                            .and_then(|(xy, t)| s.frame.inside(xy).then_some(t))
                    })
                    .collect();
                assert!(distances.len() >= 3);
                assert!(distances.windows(2).all(|w| w[0] < w[1]));
            }
        }
        let outer = surface([0., 0., -1.05], 0., 1.05);
        let inner = surface([0., 0., -1.], 0., 1.);
        let patch = surface([0., 0., -0.985], 0., 0.);
        let mut small = patch;
        small.frame.size = [0.12, 0.14];
        for (a, b) in [(inner, outer), (small, inner)] {
            let items = [(projected(&eye, b.frame), b), (projected(&eye, a.frame), a)];
            assert!(matches!(
                overlap(&eye, full, &items[0], &items[1]),
                Overlap::Ordered { a_nearer: false }
            ));
            for x in [-0.04, 0., 0.04] {
                let ray = [x, 0., -1.];
                assert!(
                    a.frame.project(eye.origin, ray).unwrap().1
                        < b.frame.project(eye.origin, ray).unwrap().1
                );
            }
        }
        let ambiguous_cylinder = [crossing[0], surface([0., 0., -1.], 0., 1.5)];
        let pairs: Vec<_> = ambiguous_cylinder
            .iter()
            .map(|s| (projected(&eye, s.frame), *s))
            .collect();
        assert!(depth_order(&eye, full, &pairs.iter().collect::<Vec<_>>()).is_none());
    }
}

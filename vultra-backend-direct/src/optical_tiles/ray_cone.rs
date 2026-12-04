// SPDX-License-Identifier: GPL-3.0-or-later
use super::{Eye, eye_space};
use hyperspace_scene::spatial::{Frame, add, cross, dot, scale, sub};

// Clip the common ray footprint in tangent space. Projecting edge half-spaces
// also handles rectangles crossing the eye plane without dividing by depth.
type RayPolygon = Vec<[f64; 2]>;

pub(super) fn clip_polygon(poly: RayPolygon, distance: impl Fn([f64; 2]) -> f64) -> RayPolygon {
    if poly.is_empty() {
        return poly;
    }
    let mut next = Vec::with_capacity(poly.len() + 1);
    let mut a = *poly.last().unwrap();
    for &b in &poly {
        let (da, db) = (distance(a), distance(b));
        if (da >= 0.) != (db >= 0.) {
            let u = da / (da - db);
            next.push([a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]);
        }
        if db >= 0. {
            next.push(b);
        }
        a = b;
    }
    next
}

pub(super) fn clip_face(eye: &Eye, frame: Frame, mut poly: RayPolygon) -> RayPolygon {
    let c = eye_space(eye, sub(frame.position, eye.origin));
    let x = eye_space(eye, scale(frame.right, frame.size[0] * 0.5));
    let y = eye_space(eye, scale(frame.down, frame.size[1] * 0.5));
    let corners = [
        sub(sub(c, x), y),
        sub(add(c, x), y),
        add(add(c, x), y),
        add(sub(c, x), y),
    ];
    for i in 0..4 {
        if poly.is_empty() {
            break;
        }
        let normal = cross(corners[i], corners[(i + 1) % 4]);
        let sign = dot(normal, c);
        let norm = normal.iter().map(|v| v.abs()).sum::<f32>();
        if sign.abs() <= norm * 1e-6 {
            continue;
        }
        let n = normal.map(|v| f64::from(v) * f64::from(sign.signum()));
        let distance = |q: [f64; 2]| n[0] * q[0] + n[1] * q[1] - n[2] + f64::from(norm) * 2e-6;
        poly = clip_polygon(poly, distance);
    }
    poly
}

// Project the supporting prism of a finite arc, including the two end
// tangents. Its convex hull contains the arc between them. Near the eye
// clipping planes through the origin stay finite as the projection diverges.
pub(super) fn arc_cone(eye: &Eye, frame: Frame, mut poly: RayPolygon) -> RayPolygon {
    if frame.curve == 0. {
        return clip_face(eye, frame, poly);
    }
    let half = frame.size[0] / (2. * frame.curve);
    if half >= 1.5 {
        return poly;
    }
    let n = frame.normal();
    let x = frame.curve * half.sin();
    let end = frame.curve * (1. - half.cos());
    let tip = frame.curve * (1. - 1. / half.cos());
    let mut points = Vec::with_capacity(6);
    for y in [-0.5, 0.5] {
        let centre = add(
            sub(frame.position, eye.origin),
            scale(frame.down, frame.size[1] * y),
        );
        for (dx, dz) in [(-x, end), (x, end), (0., tip)] {
            points.push(eye_space(
                eye,
                add(centre, add(scale(frame.right, dx), scale(n, dz))),
            ));
        }
    }
    let nearest = points.iter().map(|p| -p[2]).fold(f32::INFINITY, f32::min);
    if nearest <= 1e-3 {
        return poly;
    }
    let uv_bound = poly
        .iter()
        .map(|q| q[0].abs() + q[1].abs())
        .fold(0., f64::max);
    let guard = 1e-5 * (1. + uv_bound) + 2e-6 / f64::from(nearest);
    for j in 1..points.len() {
        for i in 0..j {
            let axis = cross(points[i], points[j]);
            let length = dot(axis, axis).sqrt();
            if length < 1e-8 {
                continue;
            }
            let axis = scale(axis, 1. / length);
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for point in &points {
                let support = dot(*point, axis);
                lo = lo.min(support);
                hi = hi.max(support);
            }
            let sign = if lo >= -1e-6 && hi > 1e-5 {
                1.
            } else if hi <= 1e-6 && lo < -1e-5 {
                -1.
            } else {
                continue;
            };
            // Permit roundoff even for near-eye hulls. Use only planes
            // containing the whole prism on their positive side.
            let distance = |q: [f64; 2]| {
                sign * (f64::from(axis[0]) * q[0] + f64::from(axis[1]) * q[1] - f64::from(axis[2]))
                    + guard
            };
            poly = clip_polygon(poly, distance);
            if poly.is_empty() {
                return poly;
            }
        }
    }
    poly
}

// Minimum distance to a convex cone: test the interior and the closest
// nonnegative combination of each adjacent pair of boundary rays.
pub(super) fn cone_witness(center: [f32; 3], radius: f32, poly: &RayPolygon) -> Option<[f32; 3]> {
    let c = center.map(f64::from);
    let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut best = f64::INFINITY;
    let mut witness = None;
    let mut positive = false;
    let mut negative = false;
    for i in 0..poly.len() {
        let a = [poly[i][0], poly[i][1], -1.];
        let q = poly[(i + 1) % poly.len()];
        let b = [q[0], q[1], -1.];
        let side = (a[1] * b[2] - a[2] * b[1]) * c[0]
            + (a[2] * b[0] - a[0] * b[2]) * c[1]
            + (a[0] * b[1] - a[1] * b[0]) * c[2];
        positive |= side > 0.;
        negative |= side < 0.;
        let (aa, ab, bb, ac, bc) = (dot(a, a), dot(a, b), dot(b, b), dot(a, c), dot(b, c));
        let mut ray = a;
        let mut dist = dot(c, c) - ac.max(0.).powi(2) / aa;
        let det = aa * bb - ab * ab;
        if det > 1e-16 {
            let (u, v) = ((ac * bb - bc * ab) / det, (bc * aa - ac * ab) / det);
            if u >= 0. && v >= 0. && u + v > 0. {
                ray = std::array::from_fn(|k| (u * a[k] + v * b[k]) / (u + v));
                dist = dot(c, c) - u * ac - v * bc;
            }
        }
        if dist < best {
            best = dist;
            witness = Some(ray.map(|v| v as f32));
        }
    }
    if !poly.is_empty() && c[2] < 0. && !(positive && negative) {
        return Some(center);
    }
    witness.filter(|_| best <= f64::from(radius).powi(2))
}

// Intersect the common ray cone with the finite plane. Its convex polygon
// cuts the sphere iff the projected centre is inside and close to the plane,
// or the sphere reaches one of the polygon segments.
pub(super) fn sphere_plane_order(
    plane: (f32, [f32; 3]),
    poly: &RayPolygon,
    ray: [f32; 3],
    center: [f32; 3],
    radius: f32,
    eps: f32,
) -> Option<bool> {
    let (offset, normal) = plane;
    let hit = |r: [f32; 3]| {
        let denom = dot(normal, r);
        let t = offset / denom;
        (denom.abs() > 1e-7 && t > 0.).then(|| scale(r, t))
    };
    let mut vertices = Vec::with_capacity(poly.len());
    for &[x, y] in poly {
        vertices.push(hit([x as f32, y as f32, -1.])?);
    }
    let mut positive = false;
    let mut negative = false;
    let mut distance2 = f32::INFINITY;
    for i in 0..vertices.len() {
        let a = vertices[i];
        let edge = sub(vertices[(i + 1) % vertices.len()], a);
        let delta = sub(center, a);
        let side = dot(cross(edge, delta), normal);
        positive |= side > eps;
        negative |= side < -eps;
        let fraction = (dot(delta, edge) / dot(edge, edge).max(1e-20)).clamp(0., 1.);
        let gap = sub(delta, scale(edge, fraction));
        distance2 = distance2.min(dot(gap, gap));
    }
    if !(positive && negative) {
        distance2 = distance2.min((dot(center, normal) - offset).powi(2));
    }
    if distance2 <= (radius + eps).powi(2) {
        return None;
    }
    Some(dot(sub(center, hit(ray)?), ray) < 0.)
}

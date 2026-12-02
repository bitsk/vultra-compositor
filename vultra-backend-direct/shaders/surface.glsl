// SPDX-License-Identifier: GPL-3.0-or-later
struct Shape {
    vec4 center_radius, right_width, down_height, pixels, material, tint, effect;
};
struct Hit {
    float t;
    vec2 uv;
    vec3 normal;
    vec3 across;
    float edge;
    float optical_material;
};

#ifdef COMPANION_FRAGMENT
bool hit_companion(Shape shape, vec3 origin, vec3 direction, out Hit hit);
#endif
bool cylinder_root(vec2 o, vec2 d, float t, float arc, out vec2 circle, out float angle) {
    circle = o + t * d;
    if (t <= 0.0 || circle.y > 0.0) return false;
    angle = atan(circle.x, -circle.y);
    return abs(angle) <= arc + 0.001;
}

// Frame midpoint is local z=-r in the shared L1 cylinder convention.
bool intersect_shape(Shape s, vec3 origin, vec3 dir, out Hit hit) {
#ifdef COMPANION_FRAGMENT
    if(s.effect.x>0.) return hit_companion(s,origin,dir,hit);
#endif
    vec3 right = s.right_width.xyz, down = s.down_height.xyz;
    vec3 normal = cross(down, right);
    vec3 rel = origin - s.center_radius.xyz;
    vec2 o = vec2(dot(rel, right), dot(rel, normal) - s.center_radius.w);
    vec2 d = vec2(dot(dir, right), dot(dir, normal));
    float width = s.right_width.w, height = s.down_height.w;
#ifdef FLAT_WINDOW
    // Use exactly the per-fragment ray/UV arithmetic of a generic flat hit.
    const float r = 0.;
#else
    float r = s.center_radius.w;
#endif
    float across;
    if (r == 0.0) {
        if (abs(d.y) < 1e-6) return false;
        hit.t = -o.y / d.y;
        if (hit.t <= 0.0) return false;
        across = o.x + hit.t * d.x;
        hit.across = right;
        hit.normal = normal;
    } else {
        float a = dot(d, d), b = dot(o, d);
        float disc = b*b - a*(dot(o, o)-r*r);
        if (a < 1e-8 || disc < 0.0) return false;
        float root = sqrt(disc), arc = width / (2.0*r), angle;
        vec2 circle;
        hit.t = (-b-root) / a;
        if (!cylinder_root(o, d, hit.t, arc, circle, angle)) {
            hit.t = (-b+root) / a;
            if (!cylinder_root(o, d, hit.t, arc, circle, angle)) return false;
        }
        across = angle * r;
        // The analytic root already lies on the circle. Its coordinates
        // supply the same tangent and normal without two trig evaluations.
        vec2 sc = normalize(vec2(circle.x,-circle.y));
        hit.across = sc.y*right + sc.x*normal;
        hit.normal = -sc.x*right + sc.y*normal;
    }
    hit.uv = vec2(across/width, dot(rel + hit.t*dir, down)/height) + 0.5;
    if (s.material.x == -2.0) {
        // All members use the same mother surface and disjoint half-open UVs.
        hit.edge=0.0;
        return all(greaterThanEqual(hit.uv,s.material.zw)) && all(lessThan(hit.uv,s.pixels.xy));
    }
    vec2 q = (abs(hit.uv - 0.5) - 0.5) * s.pixels.xy + s.pixels.z;
    hit.edge = min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - s.pixels.z;
    return hit.edge <= 0.0;
}

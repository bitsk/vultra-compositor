// SPDX-License-Identifier: GPL-3.0-or-later
struct Footprint { vec2 uv, dx, dy; };

// The Frobenius norm bounds the major axis of the footprint. Magnification
// needs only a base-level bilinear sample, including for the half-size UV plane.
vec4 sample_plane(sampler2D plane, Footprint f) {
    vec2 size = vec2(textureSize(plane, 0));
    vec2 x = f.dx * size, y = f.dy * size;
    if (dot(x,x) + dot(y,y) <= 1.) return textureLod(plane, f.uv, 0.);
    return textureGrad(plane, f.uv, f.dx, f.dy);
}

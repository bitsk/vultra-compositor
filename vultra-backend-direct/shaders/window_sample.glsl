// SPDX-License-Identifier: GPL-3.0-or-later
layout(set=0,binding=12) uniform sampler2D chroma_plane;

struct Footprint { vec2 uv, dx, dy; };

// The Frobenius norm bounds the major axis of the footprint. Magnification
// needs only a base-level bilinear sample, including for the half-size UV plane.
vec4 sample_plane(sampler2D plane, Footprint f) {
    vec2 size = vec2(textureSize(plane, 0));
    vec2 x = f.dx * size, y = f.dy * size;
    if (dot(x,x) + dot(y,y) <= 1.) return textureLod(plane, f.uv, 0.);
    return textureGrad(plane, f.uv, f.dx, f.dy);
}

// Negotiated SDR narrow-range BT.709 with MPEG-2 chroma siting.
vec3 video_codes(Footprint f) {
    float y = (255. * sample_plane(source, f).r - 16.) / 219.;
    f.uv.x += .5 / float(textureSize(source, 0).x);
    return vec3(y, (255. * sample_plane(chroma_plane, f).rg - 128.) / 224.);
}
float video_linear(float code) {
    float v = clamp(code, 0., 1.);
    return v < .081 ? v / 4.5 : pow((v + .099) / 1.099, 1. / .45);
}
const vec3 decode[3] = vec3[](vec3(1.,0.,1.5748),vec3(1.,-.187324,-.468124),vec3(1.,1.8556,0.));
vec2 window_channel(int c, Footprint f, int flags) {
#ifdef RGB_ONLY
    vec4 pixel = sample_plane(source, f);
#else
    if ((flags & 8) != 0) return vec2(video_linear(dot(video_codes(f), decode[c])), 1.);
    vec4 pixel = textureGrad(source, f.uv, f.dx, f.dy);
#endif
    return vec2(pixel[c], pixel.a);
}

vec3 opaque_window(Footprint r, Footprint g, Footprint b, int flags) {
    vec2 size = vec2(textureSize(source,0));
    vec2 separation = max(abs(r.uv-g.uv),abs(b.uv-g.uv))*size;
    // Share a bilinear result only during magnification. In minification
    // coincident centres can still have different anisotropic footprints.
    vec2 span = max(abs(r.dx)+abs(r.dy),max(abs(g.dx)+abs(g.dy),abs(b.dx)+abs(b.dy)))*size;
    if (max(separation.x,separation.y) <= 1./256. && dot(span,span) <= 1.) {
        if ((flags & 8) == 0) return textureLod(source,g.uv,0.).rgb;
        vec3 v = video_codes(g);
        return vec3(video_linear(dot(v,decode[0])),video_linear(dot(v,decode[1])),video_linear(dot(v,decode[2])));
    }
    return vec3(window_channel(0,r,flags).x,window_channel(1,g,flags).x,window_channel(2,b,flags).x);
}

// SPDX-License-Identifier: GPL-3.0-or-later
layout(set=0,binding=12) uniform sampler2D chroma_plane;

#include "sample_plane.glsl"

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
#ifndef DESKTOP_RGBA
    if ((flags & 8) != 0) return vec2(video_linear(dot(video_codes(f), decode[c])), 1.);
#endif
    vec4 pixel = textureGrad(source, f.uv, f.dx, f.dy);
#endif
    return vec2(pixel[c], pixel.a);
}

vec3 opaque_window(Footprint r, Footprint g, Footprint b, int flags) {
    // A certified opaque interior still has three calibrated sample centres
    // and three filter footprints, including at the optical axis.
    return vec3(window_channel(0,r,flags).x,window_channel(1,g,flags).x,window_channel(2,b,flags).x);
}

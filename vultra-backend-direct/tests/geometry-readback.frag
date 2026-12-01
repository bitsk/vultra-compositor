// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#include "../shaders/surface.glsl"
layout(location=0) in vec3 red_ray;
layout(location=1) in vec3 green_ray;
layout(location=2) in vec3 blue_ray;
layout(location=3) in vec2 green_uv;
layout(location=4) in vec3 sky_radiance;
layout(location=5) in vec4 red_blue_uv;
layout(set=0,binding=0,std140) uniform Scene {
    vec4 aether[7],settings;
    Shape shapes[12];
} scene;
layout(push_constant) uniform Eye {vec4 rotation,origin,fov,panel_rotation;} eye;
layout(location=0) out vec4 out_color;
vec3 linear_from_srgb(vec3 v) {
    return mix(pow((v+0.055)/1.055,vec3(2.4)),v/12.92,lessThanEqual(v,vec3(0.04045)));
}
#ifndef READBACK_CHANNEL
#define READBACK_CHANNEL 1
#endif
void main() {
    const int c = READBACK_CHANNEL;
    vec3 ray = c==0 ? red_ray : c==1 ? green_ray : blue_ray;
    vec2 uv_opt = c==0 ? red_blue_uv.xy : c==1 ? green_uv : red_blue_uv.zw;
    Hit hit;
    if(any(isnan(sky_radiance)) || any(lessThan(uv_opt,vec2(0))) || any(greaterThan(uv_opt,vec2(1))) ||
       !intersect_shape(scene.shapes[0],eye.origin.xyz,ray,hit)) {
        out_color=vec4(1);
        return;
    }
    // Preserve both 16-bit UV coordinates in the production sRGB attachment.
    uvec2 uv=uvec2(round(hit.uv*65534.0));
    vec4 bytes=vec4(uv.x&255u,uv.x>>8,uv.y&255u,uv.y>>8)/255.0;
    out_color=vec4(linear_from_srgb(bytes.rgb),bytes.a);
}

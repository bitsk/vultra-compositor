// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene_block.glsl"
#include "panorama.glsl"
#if defined(HAS_CAMERA) || defined(HAS_PANORAMA)
layout(location = 0) in vec3 red_ray;
layout(location = 1) in vec3 green_ray;
layout(location = 2) in vec3 blue_ray;
#endif
layout(location = 3) in vec2 green_uv;
#ifndef HAS_CAMERA
layout(location = 4) in vec3 sky_radiance;
#endif
layout(location = 5) in vec4 red_blue_uv;
layout(location = 0) out vec4 out_color;
layout(constant_id=0) const bool OUTPUT_COVERAGE = false;

bool inside_lens(vec2 optical) {
    return all(greaterThanEqual(optical,vec2(0))) && all(lessThanEqual(optical,vec2(1)));
}

layout(push_constant) uniform Eye { vec4 rotation, origin, fov, panel_rotation; ivec4 draw; } eye;
#ifdef HAS_PANORAMA
// Angular projection uses green and the interpolated chromatic offsets. Only
// the polar cap needs world rays reconstructed at the red and blue lens UVs.
vec3 calibrated_ray(vec2 uv) {
    vec3 v=vec3(mix(eye.fov.x,eye.fov.y,uv.x),mix(eye.fov.z,eye.fov.w,uv.y),-1.);
    return v+2.*cross(eye.rotation.xyz,cross(eye.rotation.xyz,v)+eye.rotation.w*v);
}
vec3 calibrated_red() { return calibrated_ray(red_blue_uv.xy); }
vec3 calibrated_blue() { return calibrated_ray(red_blue_uv.zw); }
#endif
void main() {
    float alpha = OUTPUT_COVERAGE && inside_lens(green_uv) ? scene.sky[0].a : float(!OUTPUT_COVERAGE);
    if (eye.draw.w >= 0) alpha=0.;
#ifdef HAS_CAMERA
    out_color=vec4(
        inside_lens(red_blue_uv.xy) ? camera_colour(0,red_ray) : 0.,
        inside_lens(green_uv) ? camera_colour(1,green_ray) : 0.,
        inside_lens(red_blue_uv.zw) ? camera_colour(2,blue_ray) : 0., alpha);
#elif defined(HAS_PANORAMA)
    bvec3 coverage=bvec3(inside_lens(red_blue_uv.xy),inside_lens(green_uv),inside_lens(red_blue_uv.zw));
    vec3 colour=vec3(0.);
    if (any(coverage)) {
        colour=panorama_rgb(vec3(0.),green_ray,vec3(0.));
        colour=mix(vec3(0.),mix(sky_radiance,colour,scene.settings.y),coverage);
    }
    out_color=vec4(colour,alpha);
#else
    out_color=vec4(
        inside_lens(red_blue_uv.xy) ? sky_radiance.r : 0.,
        inside_lens(green_uv) ? sky_radiance.g : 0.,
        inside_lens(red_blue_uv.zw) ? sky_radiance.b : 0., alpha);
#endif
}

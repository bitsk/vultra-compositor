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
        vec2 r=panorama_uv(0,red_ray), g=panorama_uv(1,green_ray), b=panorama_uv(2,blue_ray);
        // Coalesce identical fetches only. Distinct calibrated rays keep
        // separate subpixel texture coordinates, including at the seam.
        vec3 centre=textureLod(background_source,g,0.).rgb;
        colour=vec3(all(equal(r,g)) ? centre.r : textureLod(background_source,r,0.).r,
                    centre.g, all(equal(b,g)) ? centre.b : textureLod(background_source,b,0.).b);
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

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
layout(location=12) flat in int sky_chart;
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
    vec3 colour;
    if (sky_chart != 0) {
        // This chart is continuous across all four hardware derivative lanes.
        // U may extend outside [0,1]; repeat addressing resolves it after LOD.
        float lon=(sky_chart == 2 ? angular_g.y : angular_g.x)/radial_g.x;
        float h2=dot(green_ray.xz,green_ray.xz);
        float lat=angular_g.z/angular_g.w+(h2-radial_g.x*radial_g.x)*radial_g.y;
        vec2 g=vec2(lon,lat);
        vec2 offset=vec2(.5+scene.settings.w/6.28318530718,0.);
        colour=vec3(texture(background_source,g+chromatic_offset.xy+offset).r,
                    texture(background_source,g+offset).g,
                    texture(background_source,g+chromatic_offset.zw+offset).b);
    } else {
        // Singular cap or an unsupported coarse calibration. This path
        // retains its per-channel direction projection and short-arc slopes.
        PanoramaFootprint footprint=panorama_footprint(vec3(0.),green_ray,vec3(0.));
        colour=any(coverage) ? panorama_rgb(footprint) : vec3(0.);
    }
    out_color=vec4(mix(vec3(0.),mix(sky_radiance,colour,scene.settings.y),coverage),alpha);
#else
    out_color=vec4(
        inside_lens(red_blue_uv.xy) ? sky_radiance.r : 0.,
        inside_lens(green_uv) ? sky_radiance.g : 0.,
        inside_lens(red_blue_uv.zw) ? sky_radiance.b : 0., alpha);
#endif
}

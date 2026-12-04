// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene_block.glsl"
#include "atmosphere.glsl"
#ifdef HAS_CAMERA
#include "camera.glsl"
#endif
layout(location = 0) in vec4 position_red;
layout(location = 1) in vec4 green_blue;
layout(push_constant) uniform Eye { vec4 rotation, origin, fov, panel_rotation; ivec4 draw; } eye;
#ifndef SKY_ONLY
layout(location = 0) out vec3 red_ray;
layout(location = 1) out vec3 green_ray;
layout(location = 2) out vec3 blue_ray;
#endif
#ifndef OPAQUE_CORE
layout(location = 3) out vec2 green_uv;
#if (!defined(LAYER_DRAW) || defined(WINDOW_BACKDROP)) && !defined(HAS_CAMERA)
layout(location = 4) out vec3 sky_radiance;
#endif
layout(location = 5) out vec4 red_blue_uv;
#endif

#if defined(WINDOW_BACKDROP) && (defined(HAS_CAMERA) || defined(HAS_PANORAMA))
layout(location=6) out vec3 backdrop_r;
layout(location=7) out vec3 backdrop_g;
layout(location=8) out vec3 backdrop_b;
#endif

#ifdef HAS_PANORAMA
layout(location=9) out vec4 angular_g;
layout(location=10) out vec4 chromatic_offset;
layout(location=11) out vec2 radial_g;
#ifndef WINDOW_BACKDROP
layout(location=12) flat out int sky_chart;
#endif
// Interpolating angle times radius gives the angle of the interpolated
// direction through second order. Two longitude charts put each cut behind
// the other chart's selected hemisphere.
vec4 angular(vec3 r,out vec2 radius) {
    float h=length(r.xz);
    float len=length(r);
    float lon=atan(r.x,-r.z)/6.28318530718;
    // A vertex exactly on the equator must carry the one-sided residual
    // too. At 1e-4 the cubic term of asin is below float precision.
    float a=clamp(abs(r.y)/len,0.0001,1.);
    float lat=acos(a)/3.14159265359;
    // Some backends have a one-sided approximation error at the equator.
    // Interpolate its magnitude, then restore the physical side per ray.
    float latitude_residual=((lat-.5)+a/3.14159265359)*len;
    // The second term converts the horizontal squared-length residual
    // back to a latitude correction after raster interpolation.
    radius=vec2(h, r.y/(6.28318530718*max(h,1e-12)*dot(r,r)));
    float weighted_latitude=.5*len+sign(r.y)*latitude_residual-r.y/3.14159265359;
    return vec4(lon*h,(lon<0.?lon+1.:lon)*h,weighted_latitude,len);
}
// A calibrated red or blue ray differs only slightly from the green ray.
 // Measuring their angular difference in the local tangent frame is continuous
 // across the longitude cut. The polar cap is projected per ray in the fragment.
vec2 chromatic_arc(vec3 ray, vec3 green, float green_h) {
    vec2 cross_dot = vec2(green.x*ray.z - green.z*ray.x, dot(green.xz,ray.xz));
    float h = length(ray.xz);
    vec2 latitude = vec2(green.y*h - ray.y*green_h, green_h*h + green.y*ray.y);
    if (cross_dot.y<=0. || latitude.y<=0.) return vec2(0.);
    vec2 slope=vec2(cross_dot.x,latitude.x)/vec2(cross_dot.y,latitude.y);
    // atan(t) to fifth order is below float epsilon for |t| < 0.08.
    vec2 t=slope*slope;
    vec2 angle=slope*(1.+t*(-1./3.+t/5.));
    if (any(greaterThan(abs(slope),vec2(.08)))) angle=atan(slope);
    return angle*vec2(1./6.28318530718,1./3.14159265359);
}
#endif
#ifdef PROJECTION_DRAW
layout(location=6) out vec3 red_projected;
layout(location=7) out vec3 green_projected;
layout(location=8) out vec3 blue_projected;
vec3 project(vec4 q,vec3 r) { return r+2.*cross(q.xyz,cross(q.xyz,r)+q.w*r); }
#endif

#ifdef DEPTH_BAND
layout(location=6) out vec4 red_depth_ray;
layout(location=7) out vec4 green_depth_ray;
layout(location=8) out vec4 blue_depth_ray;
vec4 band_ray(Projection p, vec3 ray) {
    vec3 q = p.rotation.xyz;
    vec3 d = ray + 2.*cross(q, cross(q, ray) + p.rotation.w*ray);
    return vec4(d, dot(p.camera_origin.xyz-eye.origin.xyz,ray));
}
#endif


vec3 world_ray(vec2 uv) {
    vec3 v = vec3(mix(eye.fov.x, eye.fov.y, uv.x), mix(eye.fov.z, eye.fov.w, uv.y), -1);
    return v + 2.0 * cross(eye.rotation.xyz, cross(eye.rotation.xyz, v) + eye.rotation.w * v);
}

#ifdef PLANAR_DRAW
// Both terms are linear in the calibrated optical ray on each mesh triangle.
vec3 planar_hit(vec3 ray, Shape shape) {
    vec3 rel = eye.origin.xyz - shape.center_radius.xyz;
    vec3 normal = cross(shape.down_height.xyz, shape.right_width.xyz);
    float distance = -dot(rel, normal);
    float denominator = dot(ray, normal);
    vec3 du = shape.right_width.xyz / shape.right_width.w;
    vec3 dv = shape.down_height.xyz / shape.down_height.w;
    vec2 origin_uv = 0.5 + vec2(dot(rel, du), dot(rel, dv));
    vec2 ray_uv = vec2(dot(ray, du), dot(ray, dv));
    return sign(distance) * vec3(origin_uv * denominator + distance * ray_uv, denominator);
}
#endif

void main() {
    mat2 rot = mat2(eye.panel_rotation.xy, eye.panel_rotation.zw);
    gl_Position = vec4(rot * position_red.xy, intBitsToFloat(eye.draw.z), 1);
#ifdef OPAQUE_CORE
    if (eye.draw.y == CONSTANT_TRIANGLE) {
        const vec2 triangle[3] = vec2[](vec2(-1,-1),vec2(3,-1),vec2(-1,3));
        gl_Position.xy = triangle[gl_VertexIndex];
        red_ray = green_ray = blue_ray = vec3(0.);
        return;
    }
#endif
#ifdef SKY_ONLY
    vec3 red_ray, green_ray, blue_ray;
#endif
    red_ray = world_ray(position_red.zw);
    green_ray = world_ray(green_blue.xy);
    blue_ray = world_ray(green_blue.zw);
#ifdef HAS_PANORAMA
    angular_g=angular(green_ray,radial_g);
#ifndef WINDOW_BACKDROP
    // The whole triangle uses the provoking vertex's chart. With world-ray
    // diameter <= .1 and lengths >= 1, h0 >= .4*len0 proves that every
    // interpolated ray satisfies h >= .25*interpolated_length. The selected
    // half-plane's cut cannot intersect the triangle: near z=0, |x| > .38.
    sky_chart = eye.draw.y != 0 && radial_g.x >= .4*angular_g.w
              ? (green_ray.z > 0. ? 2 : 1) : 0;
#endif
    chromatic_offset=vec4(chromatic_arc(red_ray,green_ray,radial_g.x),
                          chromatic_arc(blue_ray,green_ray,radial_g.x));
#endif
#ifndef OPAQUE_CORE
    green_uv = green_blue.xy;
    red_blue_uv = vec4(position_red.zw,green_blue.zw);
#endif
#ifdef PROJECTION_DRAW
    vec4 q=scene.projections[eye.draw.x].rotation;
    red_projected=project(q,red_ray);
    green_projected=project(q,green_ray);
    blue_projected=project(q,blue_ray);
#endif
#if (!defined(LAYER_DRAW) || defined(WINDOW_BACKDROP)) && !defined(HAS_CAMERA)
    sky_radiance = vec3(atmosphere(normalize(red_ray),scene.sky,scene.optics.xy,scene.settings.y).r,
        atmosphere(normalize(green_ray),scene.sky,scene.optics.xy,scene.settings.y).g, atmosphere(normalize(blue_ray),scene.sky,scene.optics.xy,scene.settings.y).b);
#endif
#ifdef DEPTH_BAND
    Projection p = scene.projections[0];
    red_depth_ray = band_ray(p, red_ray);
    green_depth_ray = band_ray(p, green_ray);
    blue_depth_ray = band_ray(p, blue_ray);
#endif
#ifdef WINDOW_BACKDROP
#ifdef HAS_CAMERA
    backdrop_r=camera_projection(red_ray);
    backdrop_g=camera_projection(green_ray);
    backdrop_b=camera_projection(blue_ray);
#elif defined(HAS_PANORAMA)
    backdrop_r=red_ray;
    backdrop_g=green_ray;
    backdrop_b=blue_ray;
#endif
#endif
#ifdef PLANAR_DRAW
    Shape shape = scene.shapes[eye.draw.x];
    red_ray = planar_hit(red_ray, shape);
    green_ray = planar_hit(green_ray, shape);
    blue_ray = planar_hit(blue_ray, shape);
#endif
#if defined(HAS_CAMERA) && !defined(WINDOW_BACKDROP)
    red_ray=camera_projection(red_ray);
    green_ray=camera_projection(green_ray);
    blue_ray=camera_projection(blue_ray);
#endif
}

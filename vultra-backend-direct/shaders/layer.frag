// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
// A sampled window has no companion mesh. Ranked draws still query other
// surfaces, including their real mesh intersections, when ordering the ray.
#if !defined(FLAT_RANK) && (defined(CHECK_RANK) || (!defined(TEXTURE_INPUT) && !defined(PROJECTION_DRAW) && !defined(PLAIN_GLASS)))
#define COMPANION_FRAGMENT
#endif
#include "scene_block.glsl"
#ifdef COMPANION_FRAGMENT
#include "companion.glsl"
#endif
#include "source_color.glsl"
#ifdef CONSTANT_COLOUR
#include "constant_colour.glsl"
#endif
layout(push_constant) uniform Eye {
    vec4 rotation, origin, fov, panel_rotation;
    ivec4 draw; // surface index, depth rank, reserved
} eye;
layout(location=0) in vec3 red_ray;
layout(location=1) in vec3 green_ray;
layout(location=2) in vec3 blue_ray;
layout(location=3) in vec2 green_uv;
layout(location=5) in vec4 red_blue_uv;
layout(location=0,index=0) out vec4 colour;
#ifndef WINDOW_BACKDROP
layout(location=0,index=1) out vec4 opacity;
#endif
layout(constant_id=0) const bool OUTPUT_COVERAGE = false;
#ifdef TEXTURE_INPUT
layout(set=0,binding=1) uniform sampler2D source;
#include "window_sample.glsl"
#endif
#ifdef PROJECTION_DRAW
layout(location=6) in vec3 red_projected;
layout(location=7) in vec3 green_projected;
layout(location=8) in vec3 blue_projected;
#endif
#if defined(PLANAR_DRAW) && defined(DEPTH_BAND)
layout(location=6) in vec4 red_depth_ray;
layout(location=7) in vec4 green_depth_ray;
layout(location=8) in vec4 blue_depth_ray;
#endif
#include "layer_depth.glsl"

// Differentiate the local tangent plane at the analytic hit. Ray derivatives are
// computed before flow divergence, including at a foreground silhouette.
vec2 uv_gradient(Shape s, Hit hit, vec3 dir, vec3 dr) {
    float dt = -hit.t * dot(hit.normal, dr) / dot(hit.normal, dir);
    vec3 dp = hit.t * dr + dir * dt;
    return vec2(dot(dp, hit.across)/s.right_width.w, dot(dp, s.down_height.xyz)/s.down_height.w);
}

// Completely clear SHM regions are known before drawing. A single coefficient
// outside the empty mask keeps the normal window sampling path. The UV guard
// encloses the capped mip chain, bilinear neighbours and the projected footprint.
bool clear_footprint(Shape s,vec2 uv,vec2 dx,vec2 dy) {
    uvec2 empty=floatBitsToUint(s.material.zw);
    if (all(equal(empty,uvec2(0)))) return false;
    if (all(equal(empty,uvec2(0xffffffffu)))) return true;
    float scale=max(length(dx),length(dy));
    // Two adjacent mip levels cover at most four base footprints. Include
    // the anisotropic major axis independently (also when LOD is clamped).
    float guard=4.0*max(s.pixels.w,scale)+scale;
    ivec2 a=ivec2(clamp(floor((uv-guard)*8.0),vec2(0),vec2(7)));
    ivec2 b=ivec2(clamp(floor((uv+guard)*8.0),vec2(0),vec2(7)));
    uint columns=((1u << uint(b.x-a.x+1))-1u)<<uint(a.x);
    for (int y=a.y;y<=b.y;++y) {
        uint bits=columns<<uint((y%4)*8);
        if ((empty[y/4]&bits)!=bits) return false;
    }
    return true;
}

// Linear premultiplied colour and alpha for one physical subpixel's ray.
vec2 glass_channel(int channel, Shape s, vec3 normal, vec3 ray, float rim) {
    vec4 glass = scene.glass * s.tint;
    if (rim == 0.) return vec2(glass[channel]*glass.a,glass.a);
    float incidence = clamp(abs(dot(normalize(ray),normal)),0.0,1.0);
    float fresnel = pow(1.0-incidence, 5.0);
    float tint = mix(glass[channel], 1.0, rim*scene.optics.z*(0.35+0.65*fresnel));
    return vec2(tint*glass.a,glass.a);
}


#ifdef TEXTURE_INPUT
vec2 texture_channel(int c, Shape s, int flags, vec2 uv, vec2 du, vec2 dv) {
#if !defined(WINDOW_BACKDROP) && !defined(FUSED_PROJECTION) && !defined(DESKTOP_RGBA)
    if (clear_footprint(s, uv, du, dv)) return vec2(0.);
#endif
    vec2 texel = window_channel(c, Footprint(uv, du, dv), flags);
    float a = (flags & 2) != 0 ? 1. : texel.y;
    return vec2(premult_channel(texel.x, a, flags) * s.tint[c], a) * s.tint.a;
}
#endif

vec2 component(int c, vec3 ray, vec2 optical, vec3 dx, vec3 dy, vec4 submitted_ray_data) {
    if (!inside_optical(optical)) return vec2(0.);
#ifdef PROJECTION_DRAW
    vec3 submitted=submitted_ray_data.xyz;
    int i = eye.draw.x;
    Projection p = scene.projections[i];
    vec2 uv = projection_uv(p, submitted);
    if (submitted.z >= -1e-6 || !inside_optical(uv)) return vec2(0.);
#ifdef CHECK_RANK
    float t = projection_t(i, p, ray, submitted, uv);
    if (!in_rank(t, int(scene.settings.x)+i, optical, ray)) return vec2(0.);
#endif
    vec2 du = projection_gradient(p, submitted, dx);
    vec2 dv = projection_gradient(p, submitted, dy);
    ivec2 extent = textureSize(source, 0);
    vec4 s = textureGrad(source, subimage(uv, p.color_rect, extent),
                         du*p.color_rect.zw, dv*p.color_rect.zw);
    float a = (p.flags.x & 1u) != 0u ? s.a : 1.;
    return vec2((p.flags.x & 2u) != 0u ? s[c]*a : s[c],a);
#else
    int i = eye.draw.x;
    Shape s = scene.shapes[i];
    if (!inside_bounds(i,optical)) return vec2(0.);
#ifdef PLANAR_DRAW
    if (ray.z <= 1e-6 || any(lessThan(ray.xy, vec2(0.))) ||
        any(greaterThan(ray.xy, vec2(ray.z)))) return vec2(0.);
    vec2 uv = ray.xy / ray.z;
#ifdef DEPTH_BAND
    vec3 d = submitted_ray_data.xyz;
    Projection p = scene.projections[0];
    float other = sample_distance(0, p, d, projection_uv(p,d), submitted_ray_data.w/dot(d,d));
    float distance = abs(dot(eye.origin.xyz-s.center_radius.xyz,
                             cross(s.down_height.xyz,s.right_width.xyz)));
    if ((farther(other,int(scene.settings.x),distance/ray.z,i) ? 1 : 0)!=eye.draw.y)
        return vec2(0.);
#endif
    vec2 q = (abs(uv - 0.5) - 0.5) * s.pixels.xy + s.pixels.z;
    vec2 du = (dx.xy - uv * dx.z) / ray.z;
    vec2 dv = (dy.xy - uv * dy.z) / ray.z;
    vec2 dx_px=du*s.pixels.xy, dy_px=dv*s.pixels.xy;
    // The L1 norm bounds the footprint length. Inside this rectangle SDF
    // coverage is exactly one, independent of the rounded-corner radius.
    float footprint=max(dot(abs(dx_px),vec2(1.)),dot(abs(dy_px),vec2(1.)));
    if (max(q.x,q.y) < -.5*max(footprint,1e-4))
        return texture_channel(c,s,int(s.material.y),uv,du,dv);
    float edge=min(max(q.x,q.y),0.)+length(max(q,0.))-s.pixels.z;
    if (edge>0.) return vec2(0.);
    float px=max(max(length(dx_px),length(dy_px)),1e-4);
    return texture_channel(c,s,int(s.material.y),uv,du,dv)*clamp(.5-edge/px,0.,1.);
#else
    Hit h;
    if (!intersect_shape(s,eye.origin.xyz,ray,h) ||
        !in_rank(h.t,i,optical,ray)) return vec2(0.);
#if defined(COMPANION_FRAGMENT) && !defined(TEXTURE_INPUT)
    if (s.effect.x>0.) return shade_companion(c,s,h,ray);
#endif
    if (s.material.x == -2.) return glass_channel(c,s,h.normal,ray,0.);
    vec2 du=uv_gradient(s,h,ray,dx), dv=uv_gradient(s,h,ray,dy);
    float px=max(max(length(du*s.pixels.xy),length(dv*s.pixels.xy)),1e-4);
    float coverage=clamp(0.5-h.edge/px,0.,1.);
    int flags=int(s.material.y);
    float rim=(flags&1)!=0 ? 1.-smoothstep(.5,1.5,-h.edge/px) : 0.;
#ifdef TEXTURE_INPUT
    vec2 layer = texture_channel(c, s, flags, h.uv, du, dv);
    if (rim>0. && layer.y<1.) layer+=(1.-layer.y)*rim*glass_channel(c,s,h.normal,ray,rim);
#ifndef DESKTOP_RGBA
    if(s.effect.x<0.){
        float angle=6.2831853*dot(h.uv,vec2(.65,.35))-s.effect.y;
        float wave=.5+.5*cos(angle);
        float fresnel=pow(1.-clamp(abs(dot(normalize(ray),h.normal)),0.,1.),3.);
        float edge=1.-smoothstep(.25,1.75,-h.edge/px);
        float pulse=edge*(.09+(.10+.10*fresnel)*wave*wave);
        layer=(1.-pulse)*layer+pulse*vec2(mix(scene.accent[c],1.,.6),1.);
    }
#endif
    return layer*coverage;
#else
    return glass_channel(c,s,h.normal,ray,rim)*coverage;
#endif
#endif
#endif

}

#ifdef WINDOW_BACKDROP
#include "panorama.glsl"
#ifndef HAS_CAMERA
layout(location=4) in vec3 sky_radiance;
#endif
#if defined(HAS_CAMERA) || defined(HAS_PANORAMA)
layout(location=6) in vec3 backdrop_r;
layout(location=7) in vec3 backdrop_g;
layout(location=8) in vec3 backdrop_b;
#endif
#ifndef HAS_PANORAMA
float over_background(int c, vec2 optical, vec2 window, vec3 ray) {
    if (window.y == 1. || !inside_optical(optical)) return window.x;
#ifdef HAS_CAMERA
    float bg=camera_colour(c,ray);

#else
    float bg=sky_radiance[c];
#endif
    return window.x + (1.-window.y)*bg;
}
#endif
#endif

#ifdef FUSED_PROJECTION
layout(set=0,binding=3) uniform sampler2D projection_colour;

// One homogeneous plane hit and one independent optical UV per channel.
// Colour, depth and client ownership all use the same submitted subimage.
vec2 composite_channel(int c, vec3 plane, vec2 optical, vec3 dx, vec3 dy) {
    vec2 window = component(c, plane, optical, dx, dy, vec4(0.));
    if (!inside_optical(optical)) return vec2(0.);
    Projection p = scene.projections[0];
    vec3 eye_ray = vec3(mix(eye.fov.xz, eye.fov.yw, optical), -1.);
    vec3 d = submitted_ray(p, eye_ray);
    if (d.z >= -1e-6) return window;
    vec2 uv = projection_uv(p, d);
    if (!inside_optical(uv)) return window;
    bool in_front=false;
    if (window.y>0.) {
        Shape s=scene.shapes[0];
        float distance=abs(dot(eye.origin.xyz-s.center_radius.xyz,
                               cross(s.down_height.xyz,s.right_width.xyz)))/plane.z;
        float other=sample_distance(0,p,d,uv,dot(p.camera_origin.xyz,eye_ray)/dot(eye_ray,eye_ray));
        in_front=farther(other,1,distance,0);
        if (in_front && window.y==1.) return window;
    }
    vec4 texel = textureLod(projection_colour,
        subimage(uv,p.color_rect,textureSize(projection_colour,0)),0.);
    float a = (p.flags.x & 1u) != 0u ? texel.a : 1.;
    vec2 projected = vec2((p.flags.x & 2u) != 0u ? texel[c]*a : texel[c], a);
    if (window.y == 0.) return projected;
    if (in_front)
        return window + (1.-window.y)*projected;
    return projected + (1.-a)*window;
}
#endif

#if defined(WINDOW_BACKDROP) && !defined(FUSED_PROJECTION)
// All three physical rays must land fully inside the rounded window before
// using the opaque sampler. The ordinary path handles edges and optical masks.
bool interior(vec3 plane, vec3 dx, vec3 dy, Shape s, out Footprint f) {
    if (plane.z <= 1e-6) return false;
    vec2 uv = plane.xy / plane.z;
    f = Footprint(uv, (dx.xy-uv*dx.z)/plane.z, (dy.xy-uv*dy.z)/plane.z);
    vec2 margin = (0.5-abs(uv-0.5))*s.pixels.xy - s.pixels.z;
    float footprint = max(dot(abs(f.dx),s.pixels.xy),dot(abs(f.dy),s.pixels.xy));
    return min(margin.x, margin.y) > 0.5*max(footprint,1e-4);
}
#endif

#ifdef FULL_RGB
// Full-field draws have no geometric edge in the optical aperture. Keep
// implicit gradients uniform, including GPU helper lanes at the lens mask.
vec2 field_channel(int c, vec3 plane, vec2 optical) {
    Shape s = scene.shapes[0];
    int flags = int(s.material.y);
    vec4 texel = texture(source, plane.xy / max(plane.z, 1e-6));
    float a = (flags & 2) != 0 ? 1. : texel.a;
    vec2 channel = vec2(premult_channel(texel[c], a, flags) * s.tint[c], a);
    return inside_optical(optical) ? channel : vec2(0.);
}
#endif

void main() {
#if defined(WINDOW_BACKDROP) && defined(HAS_PANORAMA)
    PanoramaFootprint sky_footprint_rgb=panorama_footprint(backdrop_r,backdrop_g,backdrop_b);
#endif
#ifdef WINDOW_BACKDROP
#ifdef FULL_RGB
    vec2 r = field_channel(0,red_ray,red_blue_uv.xy);
    vec2 g = field_channel(1,green_ray,green_uv);
    vec2 b = field_channel(2,blue_ray,red_blue_uv.zw);
    if (!inside_optical(red_blue_uv.xy) && !inside_optical(green_uv) && !inside_optical(red_blue_uv.zw)) {
        colour = vec4(0.,0.,0.,eye.draw.w < 0 ? 1. : 0.);
        return;
    }
#else
    // Take the gradients before branches on per-pixel lens or window coverage.
    vec3 rx=dFdx(red_ray), ry=dFdy(red_ray);
    vec3 gx=dFdx(green_ray), gy=dFdy(green_ray);
    vec3 bx=dFdx(blue_ray), by=dFdy(blue_ray);
    if (!inside_optical(red_blue_uv.xy) && !inside_optical(green_uv) && !inside_optical(red_blue_uv.zw)) {
        colour=vec4(0.,0.,0.,eye.draw.w < 0 ? 1. : 0.);
        return;
    }
#ifdef HAS_CAMERA
    if (!inside_bounds(0,red_blue_uv.xy) && !inside_bounds(0,green_uv) && !inside_bounds(0,red_blue_uv.zw)) {
        colour=vec4(inside_optical(red_blue_uv.xy)?camera_colour(0,backdrop_r):0.,
                    inside_optical(green_uv)?camera_colour(1,backdrop_g):0.,
                    inside_optical(red_blue_uv.zw)?camera_colour(2,backdrop_b):0.,eye.draw.w < 0 ? 1. : 0.);
        return;
    }
#endif
#ifdef FUSED_PROJECTION
    vec2 r=composite_channel(0,red_ray,red_blue_uv.xy,rx,ry);
    vec2 g=composite_channel(1,green_ray,green_uv,gx,gy);
    vec2 b=composite_channel(2,blue_ray,red_blue_uv.zw,bx,by);
#else
#ifndef RGB_ONLY
    Shape window = scene.shapes[0];
    int flags = int(window.material.y);
    Footprint rf, gf, bf;
    if ((flags & 10) != 0 && window.tint.a == 1.
        && inside_optical(red_blue_uv.xy) && inside_optical(green_uv) && inside_optical(red_blue_uv.zw)
        && inside_bounds(0,red_blue_uv.xy) && inside_bounds(0,green_uv) && inside_bounds(0,red_blue_uv.zw)
        && interior(red_ray,rx,ry,window,rf) && interior(green_ray,gx,gy,window,gf)
        && interior(blue_ray,bx,by,window,bf)) {
        vec3 rgb = opaque_window(rf,gf,bf,flags);
        colour = vec4(vec3(premult_channel(rgb.r,1.,flags),premult_channel(rgb.g,1.,flags),
                           premult_channel(rgb.b,1.,flags))*window.tint.rgb,float(eye.draw.w != 0));
        return;
    }
#endif
    vec2 r=component(0,red_ray,red_blue_uv.xy,rx,ry,vec4(0.));
    vec2 g=component(1,green_ray,green_uv,gx,gy,vec4(0.));
    vec2 b=component(2,blue_ray,red_blue_uv.zw,bx,by,vec4(0.));
#endif
#endif
#elif defined(FUSED_PROJECTION)
    vec2 r=composite_channel(0,red_ray,red_blue_uv.xy,dFdx(red_ray),dFdy(red_ray));
    vec2 g=composite_channel(1,green_ray,green_uv,dFdx(green_ray),dFdy(green_ray));
    vec2 b=composite_channel(2,blue_ray,red_blue_uv.zw,dFdx(blue_ray),dFdy(blue_ray));
#elif defined(PROJECTION_DRAW)
    // Rotation to the submitted eye is linear in the optical ray, and is
    // evaluated at vertices. Differentiate the homogeneous interpolant.
    vec2 r=component(0,red_ray,red_blue_uv.xy,dFdx(red_projected),dFdy(red_projected),vec4(red_projected,0.));
    vec2 g=component(1,green_ray,green_uv,dFdx(green_projected),dFdy(green_projected),vec4(green_projected,0.));
    vec2 b=component(2,blue_ray,red_blue_uv.zw,dFdx(blue_projected),dFdy(blue_projected),vec4(blue_projected,0.));
#elif defined(PLANAR_DRAW) && defined(DEPTH_BAND)
    vec2 r=component(0,red_ray,red_blue_uv.xy,dFdx(red_ray),dFdy(red_ray),red_depth_ray);
    vec2 g=component(1,green_ray,green_uv,dFdx(green_ray),dFdy(green_ray),green_depth_ray);
    vec2 b=component(2,blue_ray,red_blue_uv.zw,dFdx(blue_ray),dFdy(blue_ray),blue_depth_ray);
#else
    vec3 rx=dFdx(red_ray), ry=dFdy(red_ray), gx=dFdx(green_ray), gy=dFdy(green_ray), bx=dFdx(blue_ray), by=dFdy(blue_ray);
#ifdef CONSTANT_COLOUR
    if (known_constant(eye.draw.x)) {
#if defined(CHECK_RANK) || defined(BSP_ONLY)
        // The proof covers geometry and filtered colour for all three rays.
        // A divider can still separate their depth ownership at the seam.
        Shape s=scene.shapes[eye.draw.x];
        vec3 n=cross(s.down_height.xyz,s.right_width.xyz);
        float z=-dot(eye.origin.xyz-s.center_radius.xyz,n);
        vec3 weight=vec3(
            in_rank(z/dot(n,red_ray),eye.draw.x,red_blue_uv.xy,red_ray),
            in_rank(z/dot(n,green_ray),eye.draw.x,green_uv,green_ray),
            in_rank(z/dot(n,blue_ray),eye.draw.x,red_blue_uv.zw,blue_ray));
        if (all(equal(weight,vec3(0.)))) discard;
        opacity=vec4(weight,OUTPUT_COVERAGE?weight.g:1.);
        colour=vec4(weight*scene.constant_rgb[eye.draw.x].rgb,opacity.a);
        if (eye.draw.w>=0) {
            opacity.a=max(weight.r,max(weight.g,weight.b));
            colour.a=float(eye.draw.w)*min(weight.r,min(weight.g,weight.b));
        }
#else
        opacity=vec4(1.);
        colour=vec4(scene.constant_rgb[eye.draw.x].rgb,float(eye.draw.w!=0));
#endif
        return;
    }
#endif
    vec2 r=component(0,red_ray,red_blue_uv.xy,rx,ry,vec4(0.));
    vec2 g=component(1,green_ray,green_uv,gx,gy,vec4(0.));
    vec2 b=component(2,blue_ray,red_blue_uv.zw,bx,by,vec4(0.));
#endif
#ifdef WINDOW_BACKDROP
#if !defined(HAS_CAMERA) && !defined(HAS_PANORAMA)
    const vec3 backdrop_r=vec3(0.), backdrop_g=vec3(0.), backdrop_b=vec3(0.);
#endif
    float alpha = OUTPUT_COVERAGE ? (g.y + (1. - g.y) * scene.sky[0].a) : 1.;
    if (eye.draw.w >= 0) alpha=float(eye.draw.w)*min(r.y,min(g.y,b.y));
#ifdef HAS_PANORAMA
    vec3 uncovered=mix(vec3(0.),1.-vec3(r.y,g.y,b.y),
        bvec3(inside_optical(red_blue_uv.xy),inside_optical(green_uv),inside_optical(red_blue_uv.zw)));
    vec3 result=vec3(r.x,g.x,b.x);
    if(any(greaterThan(uncovered,vec3(0.)))) {
        vec3 pano=panorama_rgb(sky_footprint_rgb);
        result+=uncovered*mix(sky_radiance,pano,scene.settings.y);
    }
    colour=vec4(result,alpha);
#else
    colour=vec4(over_background(0,red_blue_uv.xy,r,backdrop_r),
                over_background(1,green_uv,g,backdrop_g),
                over_background(2,red_blue_uv.zw,b,backdrop_b), alpha);
#endif
#else
    if (r.y == 0. && g.y == 0. && b.y == 0.) discard;
    opacity=vec4(r.y,g.y,b.y, OUTPUT_COVERAGE ? g.y : 1.);
    colour=vec4(r.x,g.x,b.x, OUTPUT_COVERAGE ? g.y : 1.);
    if (eye.draw.w >= 0) {
        // Only completely visible focus texels may bypass the history filter.
        opacity.a=max(r.y,max(g.y,b.y));
        colour.a=float(eye.draw.w)*min(r.y,min(g.y,b.y));
    }
#endif
}

// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#define COMPANION_FRAGMENT
#define COMPANION_FACE_GRID
#include "scene_block.glsl"
#include "companion.glsl"
layout(push_constant) uniform Eye {
    vec4 rotation, origin, fov, panel_rotation;
    ivec4 draw;
} eye;
layout(location=0) in vec3 red_ray;
layout(location=1) in vec3 green_ray;
layout(location=2) in vec3 blue_ray;
layout(location=3) in vec2 green_uv;
layout(location=5) in vec4 red_blue_uv;
layout(location=0,index=0) out vec4 colour;
layout(location=0,index=1) out vec4 opacity;
layout(constant_id=0) const bool OUTPUT_COVERAGE = false;
#include "layer_depth.glsl"

uint face_mask(int i,vec2 uv) {
    if (scene.face_grid_owner.x!=i) return 0xffffffffu;
    vec4 bounds=scene.projected_bounds[i];
    ivec2 cell=ivec2(clamp(8.*(uv-bounds.xy)/(bounds.zw-bounds.xy),vec2(0.),vec2(7.)));
    int index=8*cell.y+cell.x;
    return scene.face_cells[index/4][index%4];
}

// The optical mesh interpolates a separate world ray for each subpixel.
vec2 component(int c, vec3 ray, vec2 uv) {
    if (!inside_optical(uv)) return vec2(0.);
    int i=eye.draw.x;
    Shape s=scene.shapes[i];
    Hit h;
#ifdef BODY_HALO
    const bool halo=true;
#else
    bool halo=s.effect.z>=0.;
#endif
    bool first=inside_bounds(i,uv) && hit_volume(s,eye.origin.xyz,ray,halo,halo?0u:face_mask(i,uv),h);
#ifdef BSP_ONLY
    if (!first || !in_rank(h.t,i,uv,ray)) return vec2(0.);
#endif
    vec2 a=first?shade_volume(c,s,h,ray,halo):vec2(0.);
#ifdef BODY_HALO
    int j=eye.draw.y;
    Shape body=scene.shapes[j];
    Hit k;
    if (inside_bounds(j,uv) && hit_volume(body,eye.origin.xyz,ray,false,face_mask(j,uv),k)) {
        vec2 b=shade_volume(c,body,k,ray,false);
        if (!first) return b;
        return farther(k.t,j,h.t,i) ? a+(1.-a.y)*b : b+(1.-b.y)*a;
    }
#endif
    return a;
}

void main() {
    vec2 r=component(0,red_ray,red_blue_uv.xy);
    vec2 g=component(1,green_ray,green_uv);
    vec2 b=component(2,blue_ray,red_blue_uv.zw);
    if (r.y==0. && g.y==0. && b.y==0.) discard;
    opacity=vec4(r.y,g.y,b.y,OUTPUT_COVERAGE?g.y:1.);
    colour=vec4(r.x,g.x,b.x,OUTPUT_COVERAGE?g.y:1.);
    if (eye.draw.w>=0) {
        opacity.a=max(r.y,max(g.y,b.y));
        colour.a=float(eye.draw.w)*min(r.y,min(g.y,b.y));
    }
}

// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
layout(location=0) in vec4 position_red;
layout(location=1) in vec4 green_blue;
layout(set=0,binding=10) uniform sampler2D inverse_optics;
layout(set=0,binding=0,std140) uniform Warp {
    vec4 delta, rotation, fov, panel_rotation, eye_rect;
    vec4 focus_right, focus_down, focus_offset, origin;
    ivec4 grid; vec4 sky; vec4 sky_colours[3];
} warp;
layout(location=0) out vec2 history_uv[3];
#ifdef FOCUS_OVERLAY
layout(location=3) out vec3 focus_uv[3];
layout(location=6) out vec2 lens_uv[3];
#else
layout(location=3) out vec3 coverage;
layout(location=4) out vec2 lens_uv[3];
#endif
vec3 rotate_ray(vec4 q,vec3 v) { return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v); }
vec2 inverse_mesh(int channel,vec2 uv) {
    float width=float(textureSize(inverse_optics,0).x);
    vec2 clamped=clamp(uv,vec2(.5/width),vec2(1.-.5/width));
    return textureLod(inverse_optics,vec2(clamped.x,(clamped.y+float(warp.grid.x*3+channel))/6.),0.).rg;
}
void main() {
    vec2 clip=mat2(warp.panel_rotation.xy,warp.panel_rotation.zw)*position_red.xy;
    gl_Position=vec4(clip,0.,1.);
    vec2 optical_uv[3]=vec2[3](position_red.zw,green_blue.xy,green_blue.zw);
    for(int c=0;c<3;c++) {
        vec2 uv=optical_uv[c];
        lens_uv[c]=uv;
        vec3 ray=vec3(mix(warp.fov.xz,warp.fov.yw,uv),-1.);
#ifndef FOCUS_ONLY
        vec3 old=rotate_ray(warp.delta,ray);
        vec2 target=(old.xy/max(-old.z,1.e-6)-warp.fov.xz)/(warp.fov.yw-warp.fov.xz);
        // Unity rotation maps to the exact original scanout pixel.
        history_uv[c]=old.z>=0. ? vec2(-3.) :
            .5*(clip+1.) + inverse_mesh(c,target) - inverse_mesh(c,uv);
#endif
#ifndef FOCUS_OVERLAY
        vec2 old_uv=history_uv[c];
        vec2 edges=min(min(uv,1.-uv),min(old_uv,1.-old_uv));
        edges=min(edges,min(target,1.-target));
        coverage[c]=min(edges.x,edges.y);
        // Interpolate displacement only. Clamping a vertex to half a texel
        // would shift all fragments of its adjacent optical cells.
        history_uv[c]=(old_uv-.5*(clip+1.))*warp.eye_rect.zw;
#else
        vec3 world=rotate_ray(warp.rotation,ray);
        vec3 normal=cross(warp.focus_down.xyz,warp.focus_right.xyz);
        float den=dot(world,normal),dist=-dot(warp.focus_offset.xyz,normal);
        vec3 du=warp.focus_right.xyz/warp.focus_right.w;
        vec3 dv=warp.focus_down.xyz/warp.focus_down.w;
        vec2 base=.5+vec2(dot(warp.focus_offset.xyz,du),dot(warp.focus_offset.xyz,dv));
        focus_uv[c]=sign(dist)*vec3(base*den+dist*vec2(dot(world,du),dot(world,dv)),den);
#endif
    }
}

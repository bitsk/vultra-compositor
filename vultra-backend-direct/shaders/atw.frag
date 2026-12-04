// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#include "source_color.glsl"
#include "sample_plane.glsl"
#ifndef IDENTITY_HISTORY
layout(location=0) in vec2 history_uv[3];
layout(location=6) in vec2 lens_uv[3];
#endif
layout(location=3) in vec3 focus_uv[3];
layout(set=0,binding=0,std140) uniform Warp {
    vec4 delta, rotation, fov, panel_rotation, eye_rect;
    vec4 focus_right, focus_down, focus_offset, origin;
    ivec4 grid; vec4 sky; vec4 sky_colours[3];
} warp;
#ifndef IDENTITY_HISTORY
#include "atw_disocclusion.glsl"
#endif
layout(set=0,binding=1) uniform sampler2D history;
layout(set=0,binding=3) uniform sampler2D original_focus;
layout(location=0) out vec4 colour;
bool inside(vec2 uv) { return all(greaterThanEqual(uv,vec2(0))) && all(lessThanEqual(uv,vec2(1))); }
void main() {
    vec3 grad_x[3],grad_y[3];
    for (int c=0;c<3;c++){grad_x[c]=dFdx(focus_uv[c]);grad_y[c]=dFdy(focus_uv[c]);}
    if ((warp.grid.w&24)!=0) {
        ivec2 p=ivec2(gl_FragCoord.xy);
        ivec2 low=ivec2(warp.grid.y&65535,int(uint(warp.grid.y)>>16));
        ivec2 high=ivec2(warp.grid.z&65535,int(uint(warp.grid.z)>>16));
        if (all(greaterThanEqual(p,low)) && all(lessThan(p,high))) {
            if ((warp.grid.w&16)!=0) discard;
            vec3 direct;
            for(int c=0;c<3;c++) {
                vec3 h=focus_uv[c];vec2 uv=h.xy/h.z;
                float v=sample_plane(original_focus, Footprint(uv, (grad_x[c].xy-uv*grad_x[c].z)/h.z,
                                                             (grad_y[c].xy-uv*grad_y[c].z)/h.z))[c];
                direct[c]=premult_channel(v,1.,warp.grid.w);
            }
            colour=vec4(direct,1.);return;
        }
    }
#ifndef IDENTITY_HISTORY
#ifdef MOVING_PANORAMA
    const bool unity=false;
#else
    bool unity=dot(warp.delta.xyz,warp.delta.xyz)==0.;
#endif
    if (!unity && !inside(lens_uv[0]) && !inside(lens_uv[1]) && !inside(lens_uv[2])) {
        colour=vec4(0.,0.,0.,1.);
        return;
    }
    vec2 half_texel=.5/vec2(textureSize(history,0));
#else
    vec4 panel=texelFetch(history,ivec2(gl_FragCoord.xy),0);
#endif
    vec3 rgb;
    for (int c=0;c<3;c++) {
        vec3 h=focus_uv[c],dx=grad_x[c],dy=grad_y[c];
        vec2 uv=h.xy/max(h.z,1.e-8);
#ifndef IDENTITY_HISTORY
        vec2 old=history_uv[c];
        if (!unity && (!inside(old) || !inside(lens_uv[c]))) {
            rgb[c]=visible_sky(c,lens_uv[c]);
            continue;
        }
        vec2 sample_uv=clamp(warp.eye_rect.xy+old*warp.eye_rect.zw,
                             warp.eye_rect.xy+half_texel,warp.eye_rect.xy+warp.eye_rect.zw-half_texel);
        vec4 panel=unity
            ? texelFetch(history,ivec2(gl_FragCoord.xy),0)
            : textureLod(history,sample_uv,0.);
#endif
        rgb[c]=panel[c];
        if (warp.grid.w!=0 && panel.a>=1. && h.z>0. && inside(uv)) {
            vec2 du=(dx.xy-uv*dx.z)/h.z, dv=(dy.xy-uv*dy.z)/h.z;
            vec2 logical=warp.origin.zw;
            vec2 q=(abs(uv-.5)-.5)*logical+warp.focus_offset.w;
            float edge=min(max(q.x,q.y),0.)+length(max(q,0.))-warp.focus_offset.w;
            float footprint=max(length(du*logical),length(dv*logical));
            if (edge < -2.*max(footprint,1.e-4)) {
                vec4 t=sample_plane(original_focus, Footprint(uv,du,dv));
                if (t.a==1.) rgb[c]=premult_channel(t[c],1.,warp.grid.w);
            }
        }
    }
    colour=vec4(rgb,1.);
}

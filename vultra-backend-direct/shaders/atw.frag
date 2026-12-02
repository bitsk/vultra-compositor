// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#include "source_color.glsl"
layout(location=0) in vec2 history_uv[3];
layout(location=3) in vec3 focus_uv[3];
layout(location=6) in vec2 lens_uv[3];
layout(set=0,binding=0,std140) uniform Warp {
    vec4 delta, rotation, fov, panel_rotation, eye_rect;
    vec4 focus_right, focus_down, focus_offset, origin;
    ivec4 grid;
} warp;
layout(set=0,binding=1) uniform sampler2D history;
layout(set=0,binding=3) uniform sampler2D original_focus;
layout(location=0) out vec4 colour;
bool inside(vec2 uv) { return all(greaterThanEqual(uv,vec2(0))) && all(lessThanEqual(uv,vec2(1))); }
void main() {
    bool unity=dot(warp.delta.xyz,warp.delta.xyz)==0.;
    if (!unity && !inside(lens_uv[0]) && !inside(lens_uv[1]) && !inside(lens_uv[2])) {
        colour=vec4(0.,0.,0.,1.);
        return;
    }
    vec3 rgb;
    vec2 half_texel=.5/vec2(textureSize(history,0));
    for (int c=0;c<3;c++) {
        vec3 h=focus_uv[c],dx=dFdx(h),dy=dFdy(h);
        vec2 uv=h.xy/max(h.z,1.e-8);
        vec2 old=history_uv[c];
        vec2 sample_uv=clamp(warp.eye_rect.xy+old*warp.eye_rect.zw,
                             warp.eye_rect.xy+half_texel,warp.eye_rect.xy+warp.eye_rect.zw-half_texel);
        vec4 panel=unity
            ? texelFetch(history,ivec2(gl_FragCoord.xy),0)
            : textureLod(history,sample_uv,0.);
        rgb[c]=panel[c];
        if (warp.grid.w!=0 && panel.a>=1. && h.z>0. && inside(uv)) {
            vec2 du=(dx.xy-uv*dx.z)/h.z, dv=(dy.xy-uv*dy.z)/h.z;
            vec2 logical=warp.origin.zw;
            vec2 q=(abs(uv-.5)-.5)*logical+warp.focus_offset.w;
            float edge=min(max(q.x,q.y),0.)+length(max(q,0.))-warp.focus_offset.w;
            float footprint=max(length(du*logical),length(dv*logical));
            if (edge < -2.*max(footprint,1.e-4)) {
                vec4 t=textureGrad(original_focus,uv,du,dv);
                if (t.a==1.) rgb[c]=premult_channel(t[c],1.,warp.grid.w);
            }
        }
        if (!unity && (!inside(old) || !inside(lens_uv[c]))) rgb[c]=0.;
    }
    colour=vec4(rgb,1.);
}

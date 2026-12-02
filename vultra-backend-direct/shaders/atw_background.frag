// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
layout(location=0) in vec2 red_uv;
layout(location=1) in vec2 green_uv;
layout(location=2) in vec2 blue_uv;
layout(location=3) in vec3 coverage;
layout(set=0,binding=1) uniform sampler2D history;
layout(set=0,binding=0,std140) uniform Warp {
    vec4 delta, rotation, fov, panel_rotation, eye_rect;
    vec4 focus_right, focus_down, focus_offset, origin;
    ivec4 grid;
} warp;
layout(location=0) out vec4 colour;
void main() {
    if (dot(warp.delta.xyz,warp.delta.xyz)==0.) {
        colour=vec4(texelFetch(history,ivec2(gl_FragCoord.xy),0).rgb,1.);
        return;
    }
    vec2 step_uv=1./vec2(textureSize(history,0));
    vec2 base=gl_FragCoord.xy*step_uv;
    vec2 lo=warp.eye_rect.xy+.5*step_uv;
    vec2 hi=warp.eye_rect.xy+warp.eye_rect.zw-.5*step_uv;
    vec3 source=vec3(textureLod(history,clamp(base+red_uv,lo,hi),0.).r,
                     textureLod(history,clamp(base+green_uv,lo,hi),0.).g,
                     textureLod(history,clamp(base+blue_uv,lo,hi),0.).b);
    colour=vec4(source*step(vec3(0.),coverage),1.);
}

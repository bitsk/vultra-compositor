// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#include "source_color.glsl"
#include "sample_plane.glsl"
layout(location=3) in vec3 planes[3];
layout(set=0,binding=3) uniform sampler2D original_focus;
layout(set=0,binding=0,std140) uniform Warp {
    vec4 delta, rotation, fov, panel_rotation, eye_rect;
    vec4 focus_right, focus_down, focus_offset, origin;
    ivec4 grid; vec4 sky; vec4 sky_colours[3];
} warp;
layout(location=0) out vec4 colour;
float component(int c,vec3 p){
    vec2 uv=p.xy/p.z;
    vec3 dx=dFdx(p),dy=dFdy(p);
    vec4 v=sample_plane(original_focus, Footprint(uv,(dx.xy-uv*dx.z)/p.z,(dy.xy-uv*dy.z)/p.z));
    return premult_channel(v[c],1.,warp.grid.w);
}
void main(){colour=vec4(component(0,planes[0]),component(1,planes[1]),component(2,planes[2]),1.);}

// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
layout(location=0) in vec4 position_red;
layout(set=0,binding=0,std140) uniform Warp {
    vec4 delta, rotation, fov, panel_rotation;
} warp;
void main() {
    vec2 clip=mat2(warp.panel_rotation.xy,warp.panel_rotation.zw)*position_red.xy;
    gl_Position=vec4(clip,0.,1.);
}

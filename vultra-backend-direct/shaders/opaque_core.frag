// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene_block.glsl"
#include "source_color.glsl"
layout(push_constant) uniform Eye { vec4 rotation, origin, fov, panel_rotation; ivec4 draw; } eye;
layout(location=0) in vec3 red_plane;
layout(location=1) in vec3 green_plane;
layout(location=2) in vec3 blue_plane;
layout(set=0,binding=1) uniform sampler2D source;
layout(location=0) out vec4 colour;

float sample_core(int c,vec3 plane) {
    vec2 uv=plane.xy/plane.z;
    vec3 dx=dFdx(plane),dy=dFdy(plane);
    float value=textureGrad(source,uv,(dx.xy-uv*dx.z)/plane.z,(dy.xy-uv*dy.z)/plane.z)[c];
    return premult_channel(value,1.,int(scene.shapes[eye.draw.x].material.y));
}
void main() {
    colour=vec4(vec3(sample_core(0,red_plane),sample_core(1,green_plane),sample_core(2,blue_plane))
                *scene.shapes[eye.draw.x].tint.rgb,float(eye.draw.w != 0));
}

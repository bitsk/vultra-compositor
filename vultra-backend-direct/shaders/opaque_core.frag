// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene_block.glsl"
#include "source_color.glsl"
#ifdef CONSTANT_COLOUR
#include "constant_colour.glsl"
#endif
layout(push_constant) uniform Eye { vec4 rotation, origin, fov, panel_rotation; ivec4 draw; } eye;
layout(location=0) in vec3 red_plane;
layout(location=1) in vec3 green_plane;
layout(location=2) in vec3 blue_plane;
layout(set=0,binding=1) uniform sampler2D source;
#include "window_sample.glsl"
layout(location=0) out vec4 colour;

float sample_core(int c,vec3 plane,vec3 dx,vec3 dy) {
#ifdef GENERIC_UV
    // Preserve the generic flat hit's operation order and tangent-plane
    // derivatives to keep anisotropic GTK glyph samples in the same texels.
    Shape s=scene.shapes[eye.draw.x];
    vec3 rel=eye.origin.xyz-s.center_radius.xyz;
    vec3 right=s.right_width.xyz,down=s.down_height.xyz;
    vec3 normal=cross(down,right);
    float denom=dot(plane,normal);
    float t=-dot(rel,normal)/denom;
    vec2 uv=vec2((dot(rel,right)+t*dot(plane,right))/s.right_width.w,
                 dot(rel+t*plane,down)/s.down_height.w)+0.5;
    vec3 hx=t*dx+plane*(-t*dot(normal,dx)/denom);
    vec3 hy=t*dy+plane*(-t*dot(normal,dy)/denom);
    vec2 du=vec2(dot(hx,right)/s.right_width.w,dot(hx,down)/s.down_height.w);
    vec2 dv=vec2(dot(hy,right)/s.right_width.w,dot(hy,down)/s.down_height.w);
    float value=window_sample(uv,du,dv,int(s.material.y))[c];
#else
    vec2 uv=plane.xy/plane.z;
    float value=window_sample(uv,(dx.xy-uv*dx.z)/plane.z,(dy.xy-uv*dy.z)/plane.z,int(scene.shapes[eye.draw.x].material.y))[c];
#endif
    return premult_channel(value,1.,int(scene.shapes[eye.draw.x].material.y));
}
void main() {
    vec3 rx=dFdx(red_plane), ry=dFdy(red_plane), gx=dFdx(green_plane), gy=dFdy(green_plane), bx=dFdx(blue_plane), by=dFdy(blue_plane);
#ifdef CONSTANT_COLOUR
    if (known_constant(eye.draw.x)) {colour=vec4(scene.constant_rgb[eye.draw.x].rgb,float(eye.draw.w!=0));return;}
#endif
    colour=vec4(vec3(sample_core(0,red_plane,rx,ry),sample_core(1,green_plane,gx,gy),sample_core(2,blue_plane,bx,by))
                *scene.shapes[eye.draw.x].tint.rgb,float(eye.draw.w != 0));
}

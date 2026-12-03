// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
layout(location = 0) in vec3 panorama_ray;
layout(location = 0) out vec4 colour;
layout(set = 0, binding = 0) uniform sampler2D panorama;
layout(set = 0, binding = 3) uniform sampler2D liuxia;
layout(set = 0, binding = 4) uniform sampler2D xingye;
layout(push_constant) uniform Transition {
    layout(offset = 48) vec4 sky;
} state;
const float PI = 3.141592653589793;

void main() {
    vec3 d = normalize(panorama_ray);
    vec2 uv = vec2(atan(d.x, -d.z) / (2.0 * PI) + 0.5,
                   0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI);
    vec3 weights = vec3(max(0., 1. - state.sky.x - state.sky.y), state.sky.xy);
    vec3 light = vec3(0.);
    if (weights.x > 0.) light += weights.x * texture(panorama, uv).rgb;
    if (weights.y > 0.) light += weights.y * texture(liuxia, uv + vec2(state.sky.z, 0.)).rgb;
    if (weights.z > 0.) light += weights.z * texture(xingye, uv + vec2(state.sky.w, 0.)).rgb;
    colour = vec4(light, 1.);
}

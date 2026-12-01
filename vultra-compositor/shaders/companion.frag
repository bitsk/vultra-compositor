// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
layout(location=0) in vec3 normal;
layout(location=1) in vec3 toward_eye;
layout(location=2) in float material;
layout(location=0) out vec4 colour;
layout(push_constant) uniform Companion {
    vec4 fov;
    vec4 orientation;
    vec4 origin;
    vec4 placement;
    vec4 aether_yaw;
    vec4 style;
} companion;

void main() {
    vec3 aether = companion.aether_yaw.rgb;
    if (companion.style.x >= 0.0) {
        float lit_arc = 1.0 - smoothstep(companion.style.x, companion.style.x + 0.02, material);
        float alpha = mix(0.13, 0.60, lit_arc);
        colour = vec4(mix(aether, vec3(0.85, 0.91, 0.96), 0.49) * alpha, alpha);
        return;
    }
    vec3 n = normalize(normal);
    vec3 eye = normalize(toward_eye);
    vec3 key = normalize(vec3(-0.35, 0.76, 0.55));
    float light = max(dot(n, key), 0.0);
    float facing = dot(n, eye);
    if (facing <= 0.0) {
        discard;
    }
    float fresnel = pow(1.0 - facing, 3.0);
    vec3 porcelain = vec3(0.81, 0.87, 0.92);
    vec3 glaze = mix(aether, porcelain, clamp(material, 0.0, 1.0));
    vec3 body = glaze * (0.49 + 0.33 * light) + porcelain * fresnel * 0.09;
    if (material < 0.0) {
        body = vec3(0.040, 0.064, 0.083) + porcelain * pow(light, 8.0) * 0.13;
    }
    float alpha = companion.style.y;
    colour = vec4(body * alpha, alpha);
}

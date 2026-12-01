// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
layout(location=0) in vec3 local_position;
layout(location=1) in vec3 local_normal;
layout(location=2) in float attribute_value;
layout(location=0) out vec3 normal;
layout(location=1) out vec3 toward_eye;
layout(location=2) out float material;
layout(push_constant) uniform Companion {
    vec4 fov;
    vec4 orientation;
    vec4 origin;
    vec4 placement;
    vec4 aether_yaw;
    vec4 style;
} companion;

vec3 rotate_q(vec4 q, vec3 point) {
    return point + 2.0 * cross(q.xyz, cross(q.xyz, point) + q.w * point);
}

void main() {
    float c = cos(companion.aether_yaw.w), s = sin(companion.aether_yaw.w);
    mat3 yaw = mat3(vec3(c, 0.0, -s), vec3(0.0, 1.0, 0.0), vec3(s, 0.0, c));
    vec3 world = companion.placement.xyz + yaw * local_position * companion.placement.w;
    normal = yaw * local_normal;
    toward_eye = companion.origin.xyz - world;
    material = attribute_value;
    vec4 inverse = vec4(-companion.orientation.xyz, companion.orientation.w);
    vec3 eye = rotate_q(inverse, -toward_eye);
    float depth = -eye.z;
    vec4 fov = companion.fov;
    gl_Position = vec4(
        (2.0 * eye.x - depth * (fov.y + fov.x)) / (fov.y - fov.x),
        (-2.0 * eye.y + depth * (fov.z + fov.w)) / (fov.z - fov.w),
        (100.0 / 99.95) * depth - 5.0 / 99.95,
        depth
    );
}

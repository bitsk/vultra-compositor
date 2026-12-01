// SPDX-License-Identifier: GPL-3.0-or-later
const int MAX_PROJECTIONS = 2;
struct Projection {
    vec4 rotation;
    vec4 camera_origin;
    vec4 fov;
    vec4 color_rect, depth_rect;
    vec4 depth_mapping;
    uvec4 flags;
};

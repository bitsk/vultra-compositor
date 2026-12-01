#include "projection.glsl"
const int MAX_SURFACES = 12;
#include "surface.glsl"
layout(set = 0, binding = 0, std140) uniform Scene {
    vec4 sky[3], glass, foreground, accent, optics, settings;
    Shape shapes[MAX_SURFACES];
    vec4 projected_bounds[MAX_SURFACES];
    Projection projections[MAX_PROJECTIONS];
#ifdef HAS_CAMERA
    vec4 camera_intrinsics, camera_distortion, camera_axes[3], camera_extent_eye, camera_gains;
#endif
} scene;

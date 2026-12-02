#include "projection.glsl"
const int MAX_SURFACES = 12;
#include "surface.glsl"
layout(set = 0, binding = 0, std140) uniform Scene {
    vec4 sky[3], glass, foreground, accent, optics, settings;
    Shape shapes[MAX_SURFACES];
    vec4 projected_bounds[MAX_SURFACES];
    Projection projections[MAX_PROJECTIONS];
#if defined(HAS_CAMERA) || defined(COMPANION_FACE_GRID)
    vec4 camera_intrinsics, camera_distortion, camera_axes[3], camera_extent_eye, camera_gains;
#endif
#ifdef COMPANION_FACE_GRID
    ivec4 face_grid_owner;
    uvec4 face_cells[16];
#endif
} scene;

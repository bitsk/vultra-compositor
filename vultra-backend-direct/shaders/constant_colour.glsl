// SPDX-License-Identifier: GPL-3.0-or-later
// Native rectangles were certified with all three lens rays, all mip/filter
// neighbours and the original rounded-edge coverage.
bool known_constant(int surface) {
    if (scene.shapes[surface].effect.w!=1.) return false;
    vec2 p=gl_FragCoord.xy;
    vec4 a=scene.colour_rects[2*surface], b=scene.colour_rects[2*surface+1];
    return (all(greaterThanEqual(p,a.xy)) && all(lessThan(p,a.zw))) ||
           (all(greaterThanEqual(p,b.xy)) && all(lessThan(p,b.zw)));
}

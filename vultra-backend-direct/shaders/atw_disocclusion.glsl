// SPDX-License-Identifier: GPL-3.0-or-later
// Reconstruct newly visible virtual sky using the same transition as the native pass.
#include "atmosphere.glsl"
layout(set=0,binding=11) uniform sampler2D current_sky;
float visible_sky(int channel, vec2 uv) {
    if (warp.sky_colours[1].a == 0. || any(lessThan(uv,vec2(0.))) || any(greaterThan(uv,vec2(1.)))) return 0.;
    vec3 v=vec3(mix(warp.fov.xz,warp.fov.yw,uv),-1.);
    vec3 ray=normalize(v+2.*cross(warp.rotation.xyz,cross(warp.rotation.xyz,v)+warp.rotation.w*v));
#ifndef MOVING_PANORAMA
    if (warp.sky.x<=0.) return atmosphere(ray,warp.sky_colours,warp.sky.zw,warp.sky.x)[channel];
#endif
    const float pi=3.14159265359;
    vec2 sky_uv=vec2(.5+(atan(ray.x,-ray.z)+warp.sky.y)/(2.*pi),acos(clamp(ray.y,-1.,1.))/pi);
    float panorama=textureLod(current_sky,sky_uv,0.)[channel];
#ifdef MOVING_PANORAMA
    return panorama;
#else
    if (warp.sky.x==1.) return panorama;
    float base=atmosphere(ray,warp.sky_colours,warp.sky.zw,warp.sky.x)[channel];
    return mix(base,panorama,warp.sky.x);
#endif
}

// SPDX-License-Identifier: GPL-3.0-or-later
#if defined(HAS_PANORAMA) || defined(HAS_CAMERA)
layout(set=0,binding=3) uniform sampler2D background_source;
#endif

#ifdef HAS_CAMERA
float camera_colour(int channel,vec3 projected) {
    vec2 size=scene.camera_extent_eye.xy;
    if (projected.z<=0. || any(lessThan(projected.xy,vec2(.5))) ||
        any(greaterThanEqual(projected.xy,size-.5))) return 0.;
    vec2 uv=(projected.xy+vec2(scene.camera_extent_eye.z*size.x,0.))/vec2(2.*size.x,size.y);
    // RAW10 decode and white balance are linear. The swapchain performs sRGB encoding.
    float x = clamp(textureLod(background_source,uv,0.)[channel]*scene.camera_gains[channel],0.,1.);
    return 2.5*x/(1.+1.5*x);
}
#endif
#ifdef HAS_PANORAMA
layout(location=9) in vec4 angular_g;
layout(location=10) in vec4 chromatic_offset;
layout(location=11) in vec2 radial_g;
#ifndef WINDOW_BACKDROP
vec3 calibrated_red();
vec3 calibrated_blue();
#endif
// Odd minimax atan on a reduced octant; reflection handles both poles and
// the longitude cut without interpolating wrapped texture coordinates.
float longitude(float y,float x) {
    const float pi=3.14159265359;
    vec2 a=abs(vec2(x,y));
    float t=min(a.x,a.y)/max(max(a.x,a.y),1e-30);
    float u=t*t;
    float v=t*(0.9999793128+u*(-0.3326756418+u*(0.1938924977+
        u*(-0.1173503195+u*(0.0536813784-u*0.0121323213)))));
    if (a.y>a.x) v=pi/2.-v;
    if (x<0.) v=pi-v;
    return y<0. ? -v : v;
}
// Handbook of Mathematical Functions 4.4.45, with the same latitude
// convention used for the equirectangular source.
float colatitude(float y) {
    const float half_pi=1.57079632679;
    float a=min(abs(y),1.);
    float p=1.5707288+a*(-0.2121144+a*(0.0742610-a*0.0187293));
    return half_pi-sign(y)*(half_pi-sqrt(1.-a)*p);
}
vec2 polar_uv(vec3 ray) {
    vec3 n=normalize(ray);
    return vec2(longitude(n.x,-n.z)*(1./6.28318530718),colatitude(n.y)*(1./3.14159265359));
}
struct SkyFootprint {
    vec2 uv, dx, dy;
};
struct PanoramaFootprint {
    SkyFootprint r, g, b;
};
SkyFootprint sky_footprint(vec2 uv) {
    vec2 dx=dFdx(uv), dy=dFdy(uv);
    // Use the short signed angular arc across either longitude chart cut.
    dx.x-=round(dx.x);
    dy.x-=round(dy.x);
    return SkyFootprint(uv,dx,dy);
}
PanoramaFootprint panorama_footprint(vec3 red, vec3 green, vec3 blue) {
    const float pi=3.14159265359;
    float h2=dot(green.xz,green.xz);
    vec2 r,g,b;
    if (h2 < .0625*angular_g.w*angular_g.w) {
        // Longitude becomes singular close to a pole. A whole cap uses the
        // calibrated world-space rays, including the pole-crossing triangles.
#ifdef WINDOW_BACKDROP
        r=polar_uv(red); g=polar_uv(green); b=polar_uv(blue);
#else
        r=polar_uv(calibrated_red()); g=polar_uv(green); b=polar_uv(calibrated_blue());
#endif
    } else {
        float lon=(green.z>0.?angular_g.y:angular_g.x)/radial_g.x;
        // h-H = (h²-H²)/(h+H); the residual is already second order
        // on a calibrated triangle. Its smooth coefficient comes from vertices.
        float lat=angular_g.z/angular_g.w+(h2-radial_g.x*radial_g.x)*radial_g.y;
        g=vec2(lon,lat);
        r=g+chromatic_offset.xy;
        b=g+chromatic_offset.zw;
    }
    float yaw=.5+scene.settings.w/(2.*pi);
    vec2 offset=vec2(yaw,0.);
    return PanoramaFootprint(sky_footprint(r+offset),sky_footprint(g+offset),sky_footprint(b+offset));
}
vec3 panorama_rgb(PanoramaFootprint f) {
    return vec3(textureGrad(background_source,f.r.uv,f.r.dx,f.r.dy).r,
                textureGrad(background_source,f.g.uv,f.g.dx,f.g.dy).g,
                textureGrad(background_source,f.b.uv,f.b.dx,f.b.dy).b);
}
#endif

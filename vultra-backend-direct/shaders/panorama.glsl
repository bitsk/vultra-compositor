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
layout(location=9) in vec4 angular_r;
layout(location=10) in vec4 angular_g;
layout(location=11) in vec4 angular_b;
layout(location=12) in vec3 horizontal;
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
vec2 panorama_uv(int c,vec3 ray) {
    const float pi=3.14159265359;
    vec4 arc=c==0 ? angular_r : (c==1 ? angular_g : angular_b);
    float h=length(ray.xz), blend_h=horizontal[c];
    vec2 uv;
    if (h<.125*arc.w) {
        vec3 n=normalize(ray);
        uv=vec2(longitude(n.x,-n.z)/(2.*pi),colatitude(n.y)/pi);
    } else {
        float lon=(ray.z>0.?arc.y:arc.x)/blend_h;
        // Interpolation of horizontal radius exceeds the chord length.
        // Project their difference onto the latitude tangent before sampling.
        float lat=.5+(sign(ray.y)*arc.z-ray.y/pi)/arc.w
            +(h-blend_h)*ray.y/(pi*dot(ray,ray));
        uv=vec2(lon,lat);
    }
    uv.x+=.5+scene.settings.w/(2.*pi);
    return uv;
}
float panorama_colour(int c,float sky,vec3 ray) {
    float colour=textureLod(background_source,panorama_uv(c,ray),0.)[c];
    return mix(sky,colour,scene.settings.y);
}
#endif

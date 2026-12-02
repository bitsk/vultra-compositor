// Single scattering along a spherical air column. Aether supplies the
// incident-light colours in linear space, including the twilight transition.
vec3 atmosphere(vec3 n, vec4 sky[3], vec2 solar_angles, float panorama_mix) {
    if (sky[1].a == 0.0 || panorama_mix == 1.0) return vec3(0.0);
    vec2 solar = radians(solar_angles);
    vec3 sun = vec3(cos(solar.x)*sin(solar.y), sin(solar.x), -cos(solar.x)*cos(solar.y));
    float mu = clamp(dot(n, sun), -1.0, 1.0);
    float y = max(n.y, 0.0);
    const float height_ratio = 8.0 / 6371.0;
    float airmass = (2.0 + height_ratio) /
        (sqrt(y*y + height_ratio*(2.0 + height_ratio)) + y);
    // Vertical optical depths for molecular and aerosol scattering.
    const vec3 molecular = vec3(0.0464, 0.1080, 0.2648);
    const float aerosol = 0.025;
    const float g = 0.72;
    float lobe = 1.0 + g*g - 2.0*g*mu;
    float rayleigh = 0.75*(1.0 + mu*mu);
    float mie = (1.0-g*g) / (lobe*sqrt(lobe));
    vec3 depth = molecular + aerosol;
    vec3 scattered = (1.0-exp(-depth*airmass)) *
        ((molecular*rayleigh + aerosol*mie)/depth);
    float daylight = smoothstep(-0.18, 0.12, sun.y);
    float height = smoothstep(0.0, 1.0, sqrt(abs(n.y)));
    vec3 base = mix(sky[1].rgb, n.y >= 0.0 ? sky[0].rgb : sky[2].rgb, height);
    // Below the horizon only the near-horizon haze participates.
    float air = smoothstep(-0.28, 0.02, n.y);
    vec3 tint = sky[1].rgb * scattered / (1.0+scattered);
    vec3 haze = (vec3(1)-base) * tint * (0.28*air*daylight);
    float band = dot(n, normalize(vec3(0.35, 0.48, -0.8)));
    float nebula = (1.0-daylight)*air*exp(-18.0*band*band);
    return base + haze + 0.10*nebula*sky[0].rgb;
}

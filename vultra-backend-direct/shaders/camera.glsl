// SPDX-License-Identifier: GPL-3.0-or-later
// QSP1 records calibrated z-forward camera-space directions; each physical
// subpixel supplies its own world ray. Filter the packed stereo
// image only inside that eye's calibrated sensor half.
vec3 camera_projection(vec3 ray) {
    mat3 basis=transpose(mat3(scene.camera_axes[0].xyz,scene.camera_axes[1].xyz,scene.camera_axes[2].xyz));
    vec3 c=basis*ray;
    float radius=length(c.xy), theta=atan(radius,c.z), t2=theta*theta;
    vec4 k=scene.camera_distortion;
    float rho=theta*(1.+t2*(k.x+t2*(k.y+t2*(k.z+t2*k.w))));
    vec2 axis=radius>0. ? c.xy/radius : vec2(0.);
    vec2 focal=scene.camera_intrinsics.xy;
    vec2 pixel=scene.camera_intrinsics.zw+axis*rho*focal;
    return vec3(pixel,c.z-0.0001*length(c));
}

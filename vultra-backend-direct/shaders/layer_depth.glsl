// SPDX-License-Identifier: GPL-3.0-or-later
bool inside_optical(vec2 p) {
    return all(greaterThanEqual(p,vec2(0))) && all(lessThanEqual(p,vec2(1)));
}
bool inside_bounds(int i,vec2 p) {
    vec4 b=scene.projected_bounds[i];
    return all(greaterThanEqual(p,b.xy)) && all(lessThanEqual(p,b.zw));
}
#ifdef HAS_DEPTH
layout(set=0,binding=7) uniform sampler2D depth0;
layout(set=0,binding=8) uniform sampler2D depth1;
vec3 submitted_ray(Projection p,vec3 ray) {
    return ray+2.*cross(p.rotation.xyz,cross(p.rotation.xyz,ray)+p.rotation.w*ray);
}
#endif
#if defined(HAS_DEPTH) || defined(PROJECTION_DRAW)
vec2 projection_uv(Projection p,vec3 d) {
    return (d.xy/-d.z-p.fov.xz)/(p.fov.yw-p.fov.xz);
}
vec2 projection_gradient(Projection p,vec3 d,vec3 dd) {
    return (dd.xy+d.xy/-d.z*dd.z)/(-d.z*(p.fov.yw-p.fov.xz));
}
vec2 subimage(vec2 uv,vec4 rect,ivec2 size) {
    vec2 guard=min(vec2(.5),vec2(.5)/(abs(rect.zw)*vec2(size)));
    return rect.xy+clamp(uv,guard,1.-guard)*rect.zw;
}
#endif
#ifdef HAS_DEPTH
float depth_sample(sampler2D tex,vec2 uv,vec4 rect) {
    return textureLod(tex,subimage(uv,rect,textureSize(tex,0)),0.).r;
}
float sample_distance(int i, Projection p, vec3 d, vec2 uv, float offset) {
    if (d.z>=-1e-6 || !inside_optical(uv)) return -1.;
    if (p.flags.y==0u) return 1e25;
#ifdef DEPTH_BAND
    float z=depth_sample(depth0,uv,p.depth_rect);
#else
    float z=i==0?depth_sample(depth0,uv,p.depth_rect):depth_sample(depth1,uv,p.depth_rect);
#endif
    float u=clamp((z-p.depth_mapping.x)*p.depth_mapping.y,0.,1.);
    float inv_z=mix(p.depth_mapping.z,p.depth_mapping.w,u);
    return inv_z>0. ? 1./(inv_z*-d.z)+offset : 1e25;
}
float projection_t(int i, Projection p, vec3 ray, vec3 d, vec2 uv) {
    return sample_distance(i, p, d, uv, dot(p.camera_origin.xyz-eye.origin.xyz,ray)/dot(ray,ray));
}
#endif
bool farther(float other, int oi, float t, int i) {
    return other>t || (other==t && oi>i);
}
bool in_rank(float t,int own,vec2 optical,vec3 ray) {
#ifdef DEPTH_BAND
    Projection p=scene.projections[0];
    vec3 d=submitted_ray(p,ray);
    float other=projection_t(0,p,ray,d,projection_uv(p,d));
    return (farther(other,int(scene.settings.x),t,own) ? 1 : 0)==eye.draw.y;
#elif defined(CHECK_RANK)
    if (eye.draw.y<0) return true;
    int rank=0;
    int surfaces=int(scene.settings.x);
#ifdef FLAT_RANK
    // Two crossing panes draw the second pane once between the two ranks of
    // the first. No other primitives or projected layers participate.
    if (surfaces==2) {
        int other=1-own;
        Hit h;
        bool behind=inside_bounds(other,optical)
            && intersect_shape(scene.shapes[other],eye.origin.xyz,ray,h)
            && farther(h.t,other,t,own);
        return int(behind)==eye.draw.y;
    }
#endif
    for (int i=0;i<surfaces;i++) {
        if (i==own || !inside_bounds(i,optical)) continue;
        Hit h;
        if (intersect_shape(scene.shapes[i],eye.origin.xyz,ray,h) && farther(h.t,i,t,own)) ++rank;
    }
#ifdef HAS_DEPTH
    for (int i=0;i<int(scene.settings.z);i++) {
        if (surfaces+i==own) continue;
        Projection p=scene.projections[i];
        vec3 d=submitted_ray(p,ray);
        float other=projection_t(i,p,ray,d,projection_uv(p,d));
        if (farther(other,surfaces+i,t,own)) ++rank;
    }
#endif
    return rank==eye.draw.y;
#else
    return true;
#endif
}

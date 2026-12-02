// SPDX-License-Identifier: GPL-3.0-or-later
// Bodies use compact analytic components and planar facets. Halos store the
// two original coplanar faces of each angular sector.
layout(set=0,binding=9,std430) readonly buffer CompanionMeshes { vec4 lanes[]; } companion;

// Closest point on the forward ray segment. Computing the residual first
// avoids subtracting two large squared distances for tiny distant models.
bool within_sphere(vec3 o, vec3 d, float radius, float max_t) {
    float t = clamp(-dot(o,d)/dot(d,d),0.,max_t);
    vec3 nearest = fma(d,vec3(t),o);
    float slack = 2e-6 * max(max(abs(o.x),abs(o.y)),max(abs(o.z),radius));
    return dot(nearest,nearest) <= (radius+slack)*(radius+slack);
}

float det2(vec2 a, vec2 b) { return a.x*b.y - a.y*b.x; }

bool ring_triangle(vec2 p, vec2 a, vec2 b, vec2 c, out vec2 weights) {
    vec2 u = b-a, v = c-a, r = p-a;
    weights = vec2(det2(r,v),det2(u,r)) / det2(u,v);
    return min(weights.x,weights.y)>=0. && weights.x+weights.y<=1.;
}

bool halo_sector(int root, int sector, vec2 p, float count, out float progress) {
    vec4 left = companion.lanes[root+1+sector], right = companion.lanes[root+2+sector];
    vec2 w;
    if (ring_triangle(p,left.xy,right.xy,right.zw,w)) {
        progress = (float(sector)+w.x+w.y)/count;
        return true;
    }
    if (ring_triangle(p,left.xy,right.zw,left.zw,w)) {
        progress = (float(sector)+w.x)/count;
        return true;
    }
    return false;
}

bool hit_halo(int root, vec3 o, vec3 d, out Hit hit) {
    vec4 ring = companion.lanes[root];
    if (d.z==0.) return false;
    hit.t = (ring.x-o.z)/d.z;
    if (hit.t<=0.) return false;
    vec2 p = fma(d.xy,vec2(hit.t),o.xy);
    float r2 = dot(p,p);
    if (r2<(ring.y-1e-5)*(ring.y-1e-5) || r2>(ring.z+1e-5)*(ring.z+1e-5)) return false;
    float sector_coord = fract(atan(p.x,p.y)/6.283185307179586+1.)*ring.w;
    int count = int(ring.w), sector = min(int(sector_coord),count-1);
    if (halo_sector(root,sector,p,ring.w,hit.optical_material)) return true;
    // At a shared radial edge atan and the CPU-generated sector endpoints can
    // round in opposite directions. Check the other adjacent pair of faces.
    float offset = sector_coord-float(sector);
    if (offset<0.001) return halo_sector(root,(sector+count-1)%count,p,ring.w,hit.optical_material);
    if (offset>0.999) return halo_sector(root,(sector+1)%count,p,ring.w,hit.optical_material);
    return false;
}

// Use the closest point on the local-space line to avoid subtracting two
// large squared distances at the small eye and ear radii.
bool intersect_ellipsoid(vec3 o, vec3 d, vec3 center, vec3 inv_axes,
                         inout float nearest, out vec3 normal) {
    vec3 a=(o-center)*inv_axes, b=d*inv_axes;
    float bb=dot(b,b);
    float mid=-dot(a,b)/bb;
    vec3 offset=fma(b,vec3(mid),a);
    float h=1.-dot(offset,offset);
    if (h<0.) return false;
    float delta=sqrt(h/bb);
    float t=mid-delta;
    if (t<=0. || t>=nearest) return false;
    nearest=t;
    normal=(offset-b*delta)*inv_axes;
    return true;
}

bool hit_volume(Shape shape, vec3 origin, vec3 direction, bool halo, uint faces, out Hit hit) {
    float radius=shape.effect.x;
    vec3 rel=origin-shape.center_radius.xyz;
    if (!within_sphere(rel,direction,radius,1e25)) return false;
    mat3 basis=mat3(shape.right_width.xyz,-shape.down_height.xyz,
                    cross(shape.down_height.xyz,shape.right_width.xyz));
    mat3 local=transpose(basis)/radius;
    vec3 o=local*rel,d=local*direction;
    int root=int(shape.effect.y);
    if (halo) return hit_halo(root,o,d,hit);
    ivec4 header=ivec4(companion.lanes[root]);
    hit.t=1e25;
    vec3 closest=vec3(0.);
    for (int i=0;i<header.y;++i) {
        vec4 part=companion.lanes[header.x+i*2];
        vec3 normal;
        if(intersect_ellipsoid(o,d,part.xyz,companion.lanes[header.x+i*2+1].xyz,hit.t,normal)) {
            closest=normal;
            hit.optical_material=part.w;
        }
    }
    uint pending=faces&((1u<<header.w)-1u);
    while (pending!=0u) {
        int face=header.z+4*findLSB(pending);
        pending&=pending-1u;
        vec4 plane=companion.lanes[face];
        float denom=dot(plane.xyz,d);
        if(denom>=0.) continue;
        float t=(plane.w-dot(plane.xyz,o))/denom;
        if(t<=0. || t>=hit.t) continue;
        vec4 p=vec4(fma(d,vec3(t),o),1.);
        float u=dot(companion.lanes[face+1],p),v=dot(companion.lanes[face+2],p);
        if(u<0. || v<0. || u+v>1.) continue;
        hit.t=t;
        closest=plane.xyz;
        hit.optical_material=companion.lanes[face+3].x;
    }
    if(hit.t==1e25) return false;
    hit.normal=normalize(basis*closest);
    return true;
}

bool hit_companion(Shape shape, vec3 origin, vec3 direction, out Hit hit) {
    return hit_volume(shape,origin,direction,shape.effect.z>=0.,0xffffffffu,hit);
}

vec2 shade_volume(int channel,Shape shape,Hit hit,vec3 ray,bool halo) {
    vec3 porcelain=vec3(.81,.87,.92);
    vec3 aether=mix(scene.glass.rgb,scene.accent.rgb,.35)*.65+porcelain*.35;
    if(halo){
        float arc=1.-smoothstep(shape.effect.z,shape.effect.z+.02,hit.optical_material);
        float alpha=mix(.82,.95,arc);
        return vec2(mix(vec3(.026,.071,.14)[channel],vec3(.91,.59,.19)[channel],arc)*alpha,alpha);
    }
    vec3 key=normalize(vec3(-.35,.76,.55));
    float light=max(dot(hit.normal,key),0.);
    float fresnel=pow(1.-clamp(dot(hit.normal,-normalize(ray)),0.,1.),3.);
    float glaze=mix(aether[channel],porcelain[channel],clamp(hit.optical_material,0.,1.));
    float colour=glaze*(.34+.57*light)+porcelain[channel]*fresnel*.17;
    if(hit.optical_material<0.)
        colour=vec3(.040,.064,.083)[channel]+porcelain[channel]*pow(light,8.)*.13;
    return vec2(colour*shape.effect.w,shape.effect.w);
}

vec2 shade_companion(int channel,Shape shape,Hit hit,vec3 ray) {
    return shade_volume(channel,shape,hit,ray,shape.effect.z>=0.);
}

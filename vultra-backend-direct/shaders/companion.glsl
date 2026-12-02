// SPDX-License-Identifier: GPL-3.0-or-later
// Linear nodes store bounds, skip links, and one-based triangle indices.
// Each triangle has three positions/materials interleaved with its normals.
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

void trace_faces(int node, int triangles, vec3 o, vec3 d, vec3 inv, mat3 basis,
                 vec3 direction, inout Hit hit) {
    int end=int(companion.lanes[node].w);
    while(node<end){
        vec4 lower=companion.lanes[node],upper=companion.lanes[node+1];
        vec3 a=(lower.xyz-o)*inv,b=(upper.xyz-o)*inv;
        vec3 lo=min(a,b),hi=max(a,b);
        float enter=max(max(lo.x,lo.y),max(lo.z,0.));
        float exit=min(min(hi.x,hi.y),min(hi.z,hit.t));
        if(enter>exit){node=int(lower.w);continue;}
        node+=2;
        if(upper.w==0.)continue;
        int triangle=triangles+(int(upper.w)-1)*6;
        vec4 va=companion.lanes[triangle],vb=companion.lanes[triangle+2],vc=companion.lanes[triangle+4];
        vec3 e1=vb.xyz-va.xyz,e2=vc.xyz-va.xyz,p=cross(d,e2);
        float det=dot(e1,p);
        if(abs(det)<1e-9)continue;
        vec3 r=o-va.xyz,q=cross(r,e1);
        float u=dot(r,p)/det,v=dot(d,q)/det,t=dot(e2,q)/det;
        if(t<=0.||t>=hit.t||u<0.||v<0.||u+v>1.)continue;
        vec3 weights=vec3(1.-u-v,u,v);
        vec3 normal=basis*mat3(companion.lanes[triangle+1].xyz,
            companion.lanes[triangle+3].xyz,companion.lanes[triangle+5].xyz)*weights;
        if(dot(normal,direction)>=0.)continue;
        hit.t=t;
        hit.normal=normalize(normal);
        hit.optical_material=dot(vec3(va.w,vb.w,vc.w),weights);
    }
}

bool hit_companion(Shape shape, vec3 origin, vec3 direction, out Hit hit) {
    float radius = shape.effect.x;
    vec3 rel = origin-shape.center_radius.xyz;
    if (!within_sphere(rel,direction,radius,1e25)) return false;
    mat3 basis = mat3(shape.right_width.xyz,-shape.down_height.xyz,
                      cross(shape.down_height.xyz,shape.right_width.xyz));
    mat3 model_from_world = transpose(basis)/radius;
    vec3 o = model_from_world*rel, d = model_from_world*direction;
    int root = int(shape.effect.y);
    if (shape.effect.z>=0.) return hit_halo(root,o,d,hit);
    vec4 header = companion.lanes[0];
    vec3 inv = mix(vec3(-1),vec3(1),greaterThanEqual(d,vec3(0)))/max(abs(d),vec3(1e-6));
    hit.t = 1e25;
    if (root==int(header.y)) {
        for (int i=0; i<int(header.z); ++i) {
            vec4 part = companion.lanes[root+2*i];
            vec3 scale = companion.lanes[root+2*i+1].xyz;
            if (within_sphere((o-part.xyz)*scale,d*scale,1.,hit.t))
                trace_faces(int(part.w),int(header.x),o,d,inv,basis,direction,hit);
        }
    } else {
        trace_faces(root,int(header.x),o,d,inv,basis,direction,hit);
    }
    return hit.t<1e25;
}

vec2 shade_companion(int channel,Shape shape,Hit hit,vec3 ray) {
    vec3 porcelain=vec3(.81,.87,.92);
    vec3 aether=mix(scene.glass.rgb,scene.accent.rgb,.35)*.65+porcelain*.35;
    if(shape.effect.z>=0.){
        float arc=1.-smoothstep(shape.effect.z,shape.effect.z+.02,hit.optical_material);
        float alpha=mix(.13,.60,arc);
        return vec2(mix(aether[channel],porcelain[channel],.49)*alpha,alpha);
    }
    vec3 key=normalize(vec3(-.35,.76,.55));
    float light=max(dot(hit.normal,key),0.);
    float fresnel=pow(1.-clamp(dot(hit.normal,-normalize(ray)),0.,1.),3.);
    float glaze=mix(aether[channel],porcelain[channel],clamp(hit.optical_material,0.,1.));
    float colour=glaze*(.49+.33*light)+porcelain[channel]*fresnel*.09;
    if(hit.optical_material<0.)
        colour=vec3(.040,.064,.083)[channel]+porcelain[channel]*pow(light,8.)*.13;
    return vec2(colour*shape.effect.w,shape.effect.w);
}

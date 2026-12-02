// SPDX-License-Identifier: GPL-3.0-or-later
// Linear nodes store bounds, skip links, and one-based triangle indices.
// Each triangle has three positions/materials interleaved with its normals.
layout(set=0,binding=9,std430) readonly buffer CompanionMeshes { vec4 lanes[]; } companion;

bool hit_companion(Shape shape, vec3 origin, vec3 direction, out Hit hit) {
    mat3 basis=mat3(shape.right_width.xyz,-shape.down_height.xyz,
                    cross(shape.down_height.xyz,shape.right_width.xyz));
    mat3 model_from_world=transpose(basis)/shape.effect.x;
    vec3 o=model_from_world*(origin-shape.center_radius.xyz), d=model_from_world*direction;
    vec3 inv=mix(vec3(-1),vec3(1),greaterThanEqual(d,vec3(0)))/max(abs(d),vec3(1e-6));
    int node=int(shape.effect.y);
    int end=int(companion.lanes[node].w);
    int triangles=int(companion.lanes[0].x);
    hit.t=1e25;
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
        if(shape.effect.z<0.&&dot(normal,direction)>=0.)continue;
        hit.t=t;
        hit.normal=normalize(normal);
        hit.optical_material=dot(vec3(va.w,vb.w,vc.w),weights);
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

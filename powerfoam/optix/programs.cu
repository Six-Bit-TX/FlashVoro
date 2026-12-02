// FlashVoro modifications to Power Foam. See NOTICE for attribution.
#include "params.h"
#include <optix_device.h>
#include <cuda_fp16.h>
#include <math_constants.h>
extern "C" { __constant__ SeedParams params; }
static __device__ __forceinline__ float dot3(float3 a, float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static __device__ __forceinline__ double ray_projection(float4 center, float3 d){
    return (double(center.x)*d.x + double(center.y)*d.y) + double(center.z)*d.z;
}
static __device__ __forceinline__ float4 unpack4(unsigned long long bits){
    float2 xy=__half22float2(*reinterpret_cast<__half2*>(&bits));
    float2 zw=__half22float2(*(reinterpret_cast<__half2*>(&bits)+1));
    return make_float4(xy.x,xy.y,zw.x,zw.y);
}
static __device__ __forceinline__ float3 point(float3 o,float3 d,float t){
    return make_float3(o.x+t*d.x,o.y+t*d.y,o.z+t*d.z);
}
static __device__ __forceinline__ float weight(float3 p,float4 sh,float scale){
    float x=p.x-sh.x,y=p.y-sh.y,z=p.z-sh.z;
    return __expf(scale*(x*x+y*y+z*z));
}
template<int SITES>
static __device__ __forceinline__ void integrate(int cell,float3 d,float lo,float hi,float3& rgb,float& logt){
    float4 sphere=params.spheres[cell];
    float sigma=unpack4(params.normals[cell]).w;
    float delta=-sigma*(hi-lo);
    float blend=__expf(logt)*(1.f-__expf(delta));logt+=delta;
    float3 p=point(params.eye,d,lo),color=make_float3(0.f,0.f,0.f);
    float scale=-10.f/(sphere.w*sphere.w),sum=0.f;
    int count=SITES?SITES:params.nsites;
    int base=cell*count;
    #pragma unroll
    for(int j=0;j<count;j++){
        float w=weight(p,unpack4(params.sites[base+j]),scale);
        const __half* c=reinterpret_cast<const __half*>(params.colors)+3*(base+j);
        color.x+=w*__half2float(c[0]);color.y+=w*__half2float(c[1]);color.z+=w*__half2float(c[2]);sum+=w;
    }
    blend=__fdividef(blend,fmaxf(sum,1.e-20f));
    rgb.x+=blend*color.x;rgb.y+=blend*color.y;rgb.z+=blend*color.z;
}
template<int SITES, bool EXACT>
static __device__ __forceinline__ bool walk(int cell,float3 d,float3& result){
    float3 o=params.eye;
    float3 rgb=make_float3(0.f,0.f,0.f);
    float logt=0.f;
    int count=SITES?SITES:params.nsites;
    int cycle_anchor=-1;
    unsigned int visit=0;
    while(cell>=0 && logt>params.stop_logt){
        int current=cell;
        float near_t=0.f,far_t=1.e10f;
        int first=params.offsets[current],end=params.offsets[current+1];
        if(EXACT){
            float4 s=params.spheres[current];
            double projection=ray_projection(s,d);
            cell=-1;
            for(int edge=first;edge<end;++edge){
                int neighbor=params.neighbors[edge];
                float4 other=params.spheres[neighbor];
                // Every exit strictly increases the center's ray projection.
                float dp=float(ray_projection(other,d)-projection);
                if(dp==0.f)continue;
                float3 n=make_float3(other.x-s.x,other.y-s.y,other.z-s.z);
                float offset=unpack4(params.planes[edge]).w;
                float t=__fdividef(offset-dot3(o,n),dp);
                if(dp>0.f){if(t<far_t){far_t=t;cell=neighbor;}}
                else near_t=fmaxf(near_t,t);
            }
        }else{
            // For a fixed ray, a cell always has the same packed successor.
            // Brent's anchors at visits 0,1,3,7,... catch a cycle of any length.
            if(current==cycle_anchor)return false;
            if((visit&(visit+1u))==0u)cycle_anchor=current;
            ++visit;
            int winner=-1;
            bool ambiguous=false;
            for(int edge=first;edge<end;++edge){
                float4 plane=unpack4(params.planes[edge]);
                float3 n=make_float3(plane.x,plane.y,plane.z);
                float dp=dot3(d,n);
                // Rounded parallel or collapsed normals cannot classify the face.
                ambiguous |= dp==0.f;
                float t=__fdividef(plane.w-dot3(o,n),dp);
                if(dp>0.f){if(t<far_t){far_t=t;winner=edge;}}
                else near_t=fmaxf(near_t,t);
            }
            if(ambiguous)return false;
            cell=winner<0?-1:params.neighbors[winner];
        }
        float4 ns=unpack4(params.normals[current]);
        if(ns.w<1.e-3f)continue;
        float4 s=params.spheres[current];
        float3 v=make_float3(s.x-o.x,s.y-o.y,s.z-o.z);
        float r2=s.w*s.w,dist=dot3(v,v);
        if(dist<16.f*r2)continue;
        float along=dot3(v,d),det=along*along-(dist-r2);
        if(det<0.f)continue;
        float root=sqrtf(det);
        near_t=fmaxf(near_t,along-root);far_t=fminf(far_t,along+root);
        if(near_t>=far_t)continue;
        float3 norm=make_float3(ns.x,ns.y,ns.z);
        float dp=dot3(norm,d),off=dot3(norm,v);
        float sample=dp>=0.f?near_t:fmaxf(near_t,__fdividef(off,dp));
        float3 p=point(o,d,sample);
        float sumw=0.f,sumh=0.f,scale=-10.f/r2;
        int base=current*count;
        #pragma unroll
        for(int j=0;j<count;j++){
            float4 sh=unpack4(params.sites[base+j]);
            float w=weight(p,sh,scale);sumw+=w;sumh+=w*sh.w;
        }
        float surface=__fdividef(off+__fdividef(sumh,fmaxf(sumw,1.e-20f)),dp);
        if(dp>=0.f)far_t=fminf(far_t,surface);else near_t=fmaxf(near_t,surface);
        if(near_t>=far_t)continue;
        integrate<SITES>(current,d,near_t,far_t,rgb,logt);
    }
    result=rgb;
    return true;
}

// Keep the infrequent full-ray recovery out of the hot packed walk.
template<int SITES>
static __device__ __noinline__ float3 recover_exact(int seed, float3 direction){
    float3 rgb;
    walk<SITES,true>(seed,direction,rgb);
    return rgb;
}

template<int SITES>
static __device__ __forceinline__ float3 render_ray(int seed,float3 d){
    float3 rgb;
    if(!walk<SITES,false>(seed,d,rgb)){
        // Discard all provisional opacity and color, including any repeated visits.
        rgb=recover_exact<SITES>(seed,d);
    }
    return rgb;
}

extern "C" __global__ void __raygen__seed(){
    uint3 pix=optixGetLaunchIndex();
    float u=2.0f*pix.x/(params.width-1)-1.0f, v=1.0f-2.0f*pix.y/(params.height-1);
    float3 d=make_float3(u*params.right.x+v*params.up.x+params.forward.x,
                         u*params.right.y+v*params.up.y+params.forward.y,
                         u*params.right.z+v*params.up.z+params.forward.z);
    float inv=rsqrtf(dot3(d,d));
    d.x*=inv; d.y*=inv; d.z*=inv;
    int pixel=pix.y*params.width+pix.x;
    unsigned index=~0u;
    optixTrace(params.geometry,params.eye,d,0.f,1.e10f,0.f,255,OPTIX_RAY_FLAG_NONE,0,1,0,index);
    params.image[pixel]=params.nsites==8?render_ray<8>((int)index,d):render_ray<0>((int)index,d);
}
extern "C" __global__ void __miss__seed(){}
extern "C" __global__ void __anyhit__distance(){
    float4 s=params.spheres[params.ids[optixGetPrimitiveIndex()]];
    float3 o=optixGetObjectRayOrigin();
    float3 v=make_float3(s.x-o.x,s.y-o.y,s.z-o.z);
    if(dot3(v,v)<16.f*s.w*s.w)optixIgnoreIntersection();
}
extern "C" __global__ void __closesthit__seed(){
    optixSetPayload_0(params.ids[optixGetPrimitiveIndex()]);
}

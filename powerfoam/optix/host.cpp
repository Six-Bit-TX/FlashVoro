// FlashVoro modifications to Power Foam. See NOTICE for attribution.
#include "params.h"
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <cuda.h>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

static thread_local std::string last_error;
static void check(OptixResult result) {
    if(result!=OPTIX_SUCCESS) throw std::runtime_error(std::string(optixGetErrorName(result))+" "+optixGetErrorString(result));
}
static void check(CUresult result) {
    if(result!=CUDA_SUCCESS){const char* msg="CUDA error";cuGetErrorString(result,&msg);throw std::runtime_error(msg);}
}
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Header { char data[OPTIX_SBT_RECORD_HEADER_SIZE]; };
struct Scene {
    OptixDeviceContext context{};
    OptixModule module{};
    OptixModule sphere_module{};
    OptixPipeline pipeline{};
    std::array<OptixProgramGroup,3> groups{};
    OptixShaderBindingTable sbt{};
    CUdeviceptr gas{}, records{}, parameters{},scratch{};
    static constexpr unsigned slots=64;
    SeedParams* host_params{};
    std::array<CUevent,slots> copies{};
    unsigned long long sequence{};
    SeedParams params{};
    ~Scene(){
        if(context)cuCtxSynchronize();
        if(parameters)cuMemFree(parameters);
        if(host_params)cuMemFreeHost(host_params);
        for(auto event:copies)if(event)cuEventDestroy(event);
        if(records)cuMemFree(records);
        if(gas)cuMemFree(gas);
        if(scratch)cuMemFree(scratch);
        if(pipeline)optixPipelineDestroy(pipeline);
        for(auto g:groups)if(g)optixProgramGroupDestroy(g);
        if(module)optixModuleDestroy(module);
        if(sphere_module)optixModuleDestroy(sphere_module);
        if(context)optixDeviceContextDestroy(context);
    }
};
extern "C" const char* seed_error(){return last_error.c_str();}
extern "C" void seed_destroy(Scene* s){delete s;}
extern "C" Scene* seed_build(const char* ptx,size_t ptx_len,unsigned count,CUdeviceptr active_spheres,
                              const int* ids,const float4* spheres,const int* offsets,
                              const unsigned long long* planes,CUstream stream){
    try{
        auto s=std::make_unique<Scene>();
        check(optixInit());
        CUcontext current{};check(cuCtxGetCurrent(&current));
        OptixDeviceContextOptions opt{};check(optixDeviceContextCreate(current,&opt,&s->context));
        OptixModuleCompileOptions mco{};
        OptixPipelineCompileOptions pco{};
        pco.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pco.numPayloadValues=1;pco.numAttributeValues=2;
        pco.pipelineLaunchParamsVariableName="params";
        pco.usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE;
        char log[4096]{}; size_t log_size=sizeof(log);
        OptixResult cr=optixModuleCreate(s->context,&mco,&pco,ptx,ptx_len,log,&log_size,&s->module);
        if(cr!=OPTIX_SUCCESS)throw std::runtime_error(std::string(optixGetErrorName(cr))+": "+log);
        std::array<OptixProgramGroupDesc,3> desc{};
        desc[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;desc[0].raygen.module=s->module;desc[0].raygen.entryFunctionName="__raygen__seed";
        desc[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;desc[1].miss.module=s->module;desc[1].miss.entryFunctionName="__miss__seed";
        desc[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[2].hitgroup.moduleCH=s->module;desc[2].hitgroup.entryFunctionNameCH="__closesthit__seed";
        {
            OptixBuiltinISOptions bo{};bo.builtinISModuleType=OPTIX_PRIMITIVE_TYPE_SPHERE;bo.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
            check(optixBuiltinISModuleGet(s->context,&mco,&pco,&bo,&s->sphere_module));
            desc[2].hitgroup.moduleIS=s->sphere_module;desc[2].hitgroup.entryFunctionNameIS=nullptr;
            desc[2].hitgroup.moduleAH=s->module;desc[2].hitgroup.entryFunctionNameAH="__anyhit__distance";
        }
        OptixProgramGroupOptions pg_opts{};
        check(optixProgramGroupCreate(s->context,desc.data(),3,&pg_opts,nullptr,nullptr,s->groups.data()));
        OptixPipelineLinkOptions plo{};plo.maxTraceDepth=1;
        check(optixPipelineCreate(s->context,&pco,&plo,s->groups.data(),3,nullptr,nullptr,&s->pipeline));
        OptixStackSizes sizes{};
        for(auto g:s->groups)check(optixUtilAccumulateStackSizes(g,&sizes,s->pipeline));
        unsigned direct_traversal{},direct_state{},continuation{};
        check(optixUtilComputeStackSizes(&sizes,1,0,0,&direct_traversal,&direct_state,&continuation));
        check(optixPipelineSetStackSize(s->pipeline,direct_traversal,direct_state,continuation,1));
        std::array<Header,3> records{};
        for(int i=0;i<3;i++)check(optixSbtRecordPackHeader(s->groups[i],&records[i]));
        check(cuMemAlloc(&s->records,sizeof(records)));check(cuMemcpyHtoD(s->records,records.data(),sizeof(records)));
        s->sbt.raygenRecord=s->records;s->sbt.missRecordBase=s->records+sizeof(Header);s->sbt.missRecordStrideInBytes=sizeof(Header);s->sbt.missRecordCount=1;
        s->sbt.hitgroupRecordBase=s->records+2*sizeof(Header);s->sbt.hitgroupRecordStrideInBytes=sizeof(Header);s->sbt.hitgroupRecordCount=1;
        OptixBuildInput input{};input.type=OPTIX_BUILD_INPUT_TYPE_SPHERES;
        CUdeviceptr radii=active_spheres+3*sizeof(float);
        unsigned flags=OPTIX_GEOMETRY_FLAG_NONE;
        auto& sp=input.sphereArray;
        sp.vertexBuffers=&active_spheres;sp.vertexStrideInBytes=sizeof(float4);sp.numVertices=count;
        sp.radiusBuffers=&radii;sp.radiusStrideInBytes=sizeof(float4);sp.flags=&flags;sp.numSbtRecords=1;
        OptixAccelBuildOptions build{};build.operation=OPTIX_BUILD_OPERATION_BUILD;build.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        OptixAccelBufferSizes required{};
        check(optixAccelComputeMemoryUsage(s->context,&build,&input,1,&required));
        check(cuMemAlloc(&s->scratch,required.tempSizeInBytes));check(cuMemAlloc(&s->gas,required.outputSizeInBytes));
        check(optixAccelBuild(s->context,stream,&build,&input,1,s->scratch,required.tempSizeInBytes,s->gas,required.outputSizeInBytes,&s->params.geometry,nullptr,0));
        check(cuStreamSynchronize(stream));check(cuMemFree(s->scratch));s->scratch=0;
        check(cuMemAlloc(&s->parameters,sizeof(SeedParams)*Scene::slots));
        check(cuMemHostAlloc(reinterpret_cast<void**>(&s->host_params),sizeof(SeedParams)*Scene::slots,0));
        for(auto& event:s->copies)check(cuEventCreate(&event,CU_EVENT_DISABLE_TIMING));
        s->params.ids=ids;s->params.spheres=spheres;s->params.offsets=offsets;s->params.planes=planes;
        return s.release();
    }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" int seed_trace(Scene* s,const float* camera,unsigned w,unsigned h,CUstream stream,
                          int nsites,float stop,const unsigned long long* normals,const unsigned long long* sites,
                          const unsigned short* colors,const int* neighbors,float3* image){
    try{
        auto serial=s->sequence++;
        unsigned slot=serial%Scene::slots;
        if(serial>=Scene::slots)check(cuEventSynchronize(s->copies[slot]));
        auto& p=s->host_params[slot];
        p=s->params;
        std::memcpy(&p.eye,camera,3*sizeof(float));std::memcpy(&p.right,camera+3,3*sizeof(float));
        std::memcpy(&p.up,camera+6,3*sizeof(float));std::memcpy(&p.forward,camera+9,3*sizeof(float));
        p.width=w;p.height=h;
        p.nsites=nsites;p.stop_logt=stop;p.normals=normals;p.sites=sites;
        p.neighbors=neighbors;p.colors=colors;p.image=image;
        CUdeviceptr device=s->parameters+sizeof(SeedParams)*slot;
        check(cuMemcpyHtoDAsync(device,&p,sizeof(p),stream));
        check(optixLaunch(s->pipeline,stream,device,sizeof(p),&s->sbt,w,h,1));
        check(cuEventRecord(s->copies[slot],stream));
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
}

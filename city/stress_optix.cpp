#include "stress_optix.h"
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>

namespace stress_optix {
namespace {
void check(cudaError_t result) {
    if (result!=cudaSuccess)
        throw std::runtime_error(std::string("OptiX backend CUDA error: ")+cudaGetErrorString(result));
}
void check(OptixResult result, const char* log = "") {
    if (result!=OPTIX_SUCCESS)
        throw std::runtime_error(std::string(optixGetErrorName(result))+" "+optixGetErrorString(result)+" "+log);
}

// Buffers never preserve old contents on growth. Both the moving GAS and
// scratch are overwritten in stream order. Grow with slack so a few new
// fractures per frame do not force synchronous cudaFree/cudaMalloc pairs.
struct Buffer {
    void* p{};
    size_t capacity{};
    CUdeviceptr address() const { return reinterpret_cast<CUdeviceptr>(p); }
    void reserve(size_t n, bool grow = false) {
        if (n<=capacity) return;
        if (grow) n=std::max({n,capacity+capacity/4,size_t(1)<<20});
        if (p) check(cudaFree(p));
        p=nullptr;
        capacity=0;
        check(cudaMalloc(&p,n));
        capacity=n;
    }
    ~Buffer() { if (p) cudaFree(p); }
};

// The host is free to reuse its launch and instance structs immediately.
// An event retires each staging slot after its transfer, before ray tracing.
struct Staging {
    void* host{};
    size_t capacity{};
    cudaEvent_t copied{};
    void upload(Buffer& dest, const void* data, size_t n) {
        if (!copied) check(cudaEventCreateWithFlags(&copied,cudaEventDisableTiming));
        else check(cudaEventSynchronize(copied));
        if (n>capacity) {
            if (host) check(cudaFreeHost(host));
            host=nullptr;
            capacity=0;
            size_t need=std::max(size_t(4096),n);
            check(cudaMallocHost(&host,need));
            capacity=need;
        }
        dest.reserve(n);
        std::memcpy(host,data,n);
        check(cudaMemcpyAsync(dest.p,host,n,cudaMemcpyHostToDevice,0));
        check(cudaEventRecord(copied,0));
    }
    ~Staging() {
        if (copied) cudaEventDestroy(copied);
        if (host) cudaFreeHost(host);
    }
};
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
}

struct Scene {
    OptixDeviceContext context{};
    OptixModule module{};
    OptixProgramGroup groups[3]{};
    OptixPipeline pipeline{};
    OptixShaderBindingTable sbt{};
    OptixTraversableHandle stationary{}, settled{}, moving{}, root{};
    unsigned frozen{};
    unsigned maxPrimitives{};
    Buffer records, fixedGas, settledGas, movingGas, ias, instances, scratch, params;
    Staging staging[4];
    unsigned serial{};
    Staging& next() { return staging[serial++%4]; }

    ~Scene() {
        if (context) {
            cudaStreamSynchronize(0);
            if (pipeline) optixPipelineDestroy(pipeline);
            for (auto g : groups) if (g) optixProgramGroupDestroy(g);
            if (module) optixModuleDestroy(module);
            optixDeviceContextDestroy(context);
        }
    }

    void compile(const std::string& ptx) {
        check(cudaSetDevice(0));
        check(cudaFree(nullptr));
        static const OptixResult init=optixInit();
        check(init);
        OptixDeviceContextOptions options{};
        check(optixDeviceContextCreate(nullptr,&options,&context));
        check(optixDeviceContextGetProperty(context,OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS,
                                             &maxPrimitives,sizeof(maxPrimitives)));
        OptixPipelineCompileOptions pipelineConfig{};
        pipelineConfig.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
        pipelineConfig.numPayloadValues=2;
        pipelineConfig.numAttributeValues=2;
        pipelineConfig.pipelineLaunchParamsVariableName="params";
        pipelineConfig.usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
        OptixModuleCompileOptions moduleConfig{};
        char log[8192]{};
        size_t length=sizeof(log);
        check(optixModuleCreate(context,&moduleConfig,&pipelineConfig,ptx.data(),ptx.size(),
                                log,&length,&module),log);

        OptixProgramGroupDesc desc[3]{};
        desc[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc[0].raygen.module=module;
        desc[0].raygen.entryFunctionName="__raygen__view";
        desc[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[1].miss.module=module;
        desc[1].miss.entryFunctionName="__miss__view";
        desc[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[2].hitgroup.moduleIS=module;
        desc[2].hitgroup.entryFunctionNameIS="__intersection__bin";
        desc[2].hitgroup.moduleCH=module;
        desc[2].hitgroup.entryFunctionNameCH="__closesthit__view";
        OptixProgramGroupOptions groupOptions{};
        length=sizeof(log);
        check(optixProgramGroupCreate(context,desc,3,&groupOptions,log,&length,groups),log);
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth=1;
        length=sizeof(log);
        check(optixPipelineCreate(context,&pipelineConfig,&link,groups,3,log,&length,&pipeline),log);
        OptixStackSizes stack{};
        Record packed[3]{};
        for (unsigned i=0;i<3;++i) {
            check(optixUtilAccumulateStackSizes(groups[i],&stack,pipeline));
            check(optixSbtRecordPackHeader(groups[i],&packed[i]));
        }
        unsigned dt, ds, continuation;
        check(optixUtilComputeStackSizes(&stack,1,0,0,&dt,&ds,&continuation));
        check(optixPipelineSetStackSize(pipeline,dt,ds,continuation,2));
        records.reserve(sizeof(packed));
        check(cudaMemcpy(records.p,packed,sizeof(packed),cudaMemcpyHostToDevice));
        sbt.raygenRecord=records.address();
        sbt.missRecordBase=records.address()+sizeof(Record);
        sbt.hitgroupRecordBase=records.address()+2*sizeof(Record);
        sbt.missRecordStrideInBytes=sbt.hitgroupRecordStrideInBytes=sizeof(Record);
        sbt.missRecordCount=sbt.hitgroupRecordCount=1;
        params.reserve(4096);
    }

    // Static build workspace and uncompacted output only coexist during
    // create(). The steady-state scratch buffer is sized for moving pieces.
    OptixTraversableHandle build(const OptixBuildInput& input, Buffer& dest, bool fixed) {
        OptixAccelBuildOptions config{};
        config.operation=OPTIX_BUILD_OPERATION_BUILD;
        config.buildFlags=fixed ? (OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE)
                                : OPTIX_BUILD_FLAG_PREFER_FAST_BUILD;
        OptixAccelBufferSizes sizes{};
        check(optixAccelComputeMemoryUsage(context,&config,&input,1,&sizes));
        bool grow=(&dest==&movingGas);
        Buffer initial, compactedSize;
        OptixAccelEmitDesc emit{};
        if (fixed) {
            compactedSize.reserve(sizeof(uint64_t));
            emit.result=compactedSize.address();
            emit.type=OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
        }
        OptixTraversableHandle handle{};
        {
            Buffer temporary;
            Buffer& work=fixed ? temporary : scratch;
            Buffer& output=fixed ? initial : dest;
            work.reserve(sizes.tempSizeInBytes,grow);
            output.reserve(sizes.outputSizeInBytes,grow);
            check(optixAccelBuild(context,0,&config,&input,1,work.address(),sizes.tempSizeInBytes,
                                  output.address(),sizes.outputSizeInBytes,&handle,
                                  fixed ? &emit : nullptr,fixed ? 1 : 0));
            if (fixed) check(cudaStreamSynchronize(0));
        }
        if (fixed) {
            uint64_t need{};
            check(cudaMemcpy(&need,compactedSize.p,sizeof(need),cudaMemcpyDeviceToHost));
            if (need>0 && need<sizes.outputSizeInBytes) {
                dest.reserve(need);
                OptixTraversableHandle compact{};
                check(optixAccelCompact(context,0,handle,dest.address(),need,&compact));
                check(cudaStreamSynchronize(0));
                handle=compact;
            } else {
                std::swap(dest.p,initial.p);
                std::swap(dest.capacity,initial.capacity);
            }
        }
        return handle;
    }

    OptixTraversableHandle bins(const float* bounds, unsigned n, bool fixed, bool freeze=false) {
        CUdeviceptr ptr=reinterpret_cast<CUdeviceptr>(bounds);
        if (!ptr || ptr%OPTIX_AABB_BUFFER_BYTE_ALIGNMENT || !n || n>maxPrimitives)
            throw std::invalid_argument("Bad OptiX bin count or misaligned bounds");
        unsigned flags=OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
        OptixBuildInput input{};
        input.type=OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
        auto& bins=input.customPrimitiveArray;
        bins.aabbBuffers=&ptr;
        bins.numPrimitives=n;
        bins.flags=&flags;
        bins.numSbtRecords=1;
        return build(input,fixed ? fixedGas : (freeze ? settledGas : movingGas),fixed);
    }

    void updateRoot() {
        OptixInstance children[3]{};
        unsigned count=1+unsigned(bool(moving))+unsigned(bool(settled));
        for (unsigned i=0; i<count; ++i) {
            auto& child=children[i];
            child.instanceId=(!i ? 0 : (settled && i==1 ? 1 : 1+frozen));
            child.transform[0]=child.transform[5]=child.transform[10]=1.f;
            child.visibilityMask=255;
            child.traversableHandle=(!i ? stationary : (settled && i==1 ? settled : moving));
        }
        next().upload(instances,children,sizeof(children));
        OptixBuildInput input{};
        input.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        input.instanceArray.instances=instances.address();
        input.instanceArray.numInstances=count;
        root=build(input,ias,false);
    }
};

Scene* create(const char* ptxPath, const float* bounds, unsigned n) {
    if (!ptxPath) throw std::invalid_argument("Missing OptiX PTX path");
    std::ifstream f(ptxPath,std::ios::binary);
    std::string ptx{std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
    if (!f || ptx.empty()) throw std::runtime_error(std::string("Cannot read OptiX PTX: ")+ptxPath);
    auto s=std::make_unique<Scene>();
    s->compile(ptx);
    s->stationary=s->bins(bounds,n,true);
    s->updateRoot();
    check(cudaStreamSynchronize(0));
    return s.release();
}

void buildDynamic(Scene* s, const float* bounds, unsigned n,unsigned frozen) {
    if(frozen>n || frozen>0xfffffe)throw std::runtime_error("Invalid settled prefix");
    if(frozen==s->frozen && n==frozen && !s->moving)return;
    if(frozen!=s->frozen){
        s->settled=frozen ? s->bins(bounds,frozen,false,true) : 0;
        s->frozen=frozen;
    }
    s->moving=n>frozen ? s->bins(bounds+6*frozen,n-frozen,false) : 0;
    s->updateRoot();
}

void launch(Scene* s, void* hostParams, unsigned size, unsigned width, unsigned height) {
    if (!hostParams || size<sizeof(s->root) || !width || !height)
        throw std::invalid_argument("Invalid OptiX launch dimensions or parameters");
    std::memcpy(hostParams,&s->root,sizeof(s->root));
    s->next().upload(s->params,hostParams,size);
    check(optixLaunch(s->pipeline,0,s->params.address(),size,&s->sbt,width,height,1));
}

void destroy(Scene* s) { delete s; }
size_t staticBytes(const Scene* s) { return s->fixedGas.capacity; }
size_t dynamicBytes(const Scene* s) { return s->movingGas.capacity+s->settledGas.capacity; }
size_t scratchBytes(const Scene* s) { return s->scratch.capacity; }
size_t bytes(const Scene* s) {
    return staticBytes(s)+dynamicBytes(s)+scratchBytes(s)+s->instances.capacity+
           s->ias.capacity+s->records.capacity+s->params.capacity;
}
}

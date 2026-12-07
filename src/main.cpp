// Copyright (c) 2022 NVIDIA CORPORATION All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.


#include <nanobind/operators.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#define NOMINMAX 
#include <optix.h>
#include <optix_denoiser_tiling.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cuda_runtime.h>


namespace nb = nanobind;

#define PYOPTIX_CHECK( call )                                                  \
    do                                                                         \
    {                                                                          \
        OptixResult res = call;                                                \
        if( res != OPTIX_SUCCESS )                                             \
            throw std::runtime_error( optixGetErrorString( res )  );           \
    } while( 0 )

#define PYOPTIX_CHECK_LOG( call )                                              \
    do                                                                         \
    {                                                                          \
        OptixResult res = call;                                                \
        if( res != OPTIX_SUCCESS )                                             \
            throw std::runtime_error(                                          \
                    std::string( optixGetErrorString( res ) ) +                \
                    ": " + log_buf                                             \
                    );                                                         \
    } while( 0 )



#define COMMA ,

#if OPTIX_VERSION >= 70100
#    define IF_OPTIX71( code ) code
#    define IF_OPTIX71_ELSE( code0, code1 ) code0
#else
#    define IF_OPTIX71( code ) 
#    define IF_OPTIX71_ELSE( code0, code1 ) code1
#endif

#if OPTIX_VERSION >= 70200
#    define IF_OPTIX72( code ) code
#else
#    define IF_OPTIX72( code ) 
#endif

#if OPTIX_VERSION >= 70300
#    define IF_OPTIX73( code ) code
#else
#    define IF_OPTIX73( code ) 
#endif

#if OPTIX_VERSION >= 70400
#    define IF_OPTIX74( code ) code
#else
#    define IF_OPTIX74( code ) 
#endif

#if OPTIX_VERSION >= 70700
#    define IF_OPTIX77( code ) code
#else
#    define IF_OPTIX77( code ) 
#endif



namespace pyoptix
{

void context_log_cb(
    unsigned int level,
    const char* tag,
    const char* message,
    void* cbdata
    );

void convertBuildInputs(
    nb::list build_inputs_in,
    std::vector<OptixBuildInput>& build_inputs
    );

//------------------------------------------------------------------------------
//
// Access to the memory of any object that supports the Python buffer protocol
// (bytes, bytearray, array.array, numpy arrays, memoryview, ...).
//
// nanobind has no equivalent of pybind11's py::buffer. nb::ndarray is not used
// because it cannot describe numpy structured dtypes, which are how SBT records
// are built in Python, and it requires writable arrays by default.
// The flags are the ones pybind11's py::buffer::request() uses.
//
//------------------------------------------------------------------------------

class BufferView
{
public:
    explicit BufferView( nb::handle obj )
    {
        if( PyObject_GetBuffer( obj.ptr(), &m_view, PyBUF_STRIDES | PyBUF_FORMAT ) != 0 )
            throw nb::python_error();
    }

    ~BufferView() { PyBuffer_Release( &m_view ); }

    BufferView( const BufferView& )            = delete;
    BufferView& operator=( const BufferView& ) = delete;

    void*      ptr()      const { return m_view.buf; }
    int        ndim()     const { return m_view.ndim; }
    Py_ssize_t itemsize() const { return m_view.itemsize; }
    // Only valid when ndim() >= 1
    Py_ssize_t shape0()   const { return m_view.shape[0]; }

private:
    Py_buffer m_view;
};

// pybind11 converted ints such as 0 and 1, and None, to bool. nanobind's bool accepts
// only True and False. Parameters that took any of those values use this type, which
// converts to bool implicitly, see its type caster below.
struct LooseBool
{
    bool value = false;
    operator bool() const { return value; }
};

// pybind11 accepted both str and bytes for std::string and char* parameters. nanobind's
// string caster accepts only str. Text parameters that callers may pass as bytes, such
// as the PTX returned by NVRTC, use this type, see its type caster below.
struct StrOrBytes : std::string
{
    using std::string::string;
    using std::string::operator=;
    StrOrBytes() = default;
};

// nanobind's const char* caster accepts only str, and never None. Parameters that
// may be None are taken as std::optional<StrOrBytes> and converted back here.
inline const char* optionalCStr( const std::optional<StrOrBytes>& s )
{
    return s ? s->c_str() : nullptr;
}

//------------------------------------------------------------------------------
//
// Opaque type struct wrappers
//
//------------------------------------------------------------------------------

struct DeviceContext
{
    OptixDeviceContext deviceContext = 0;
    nb::object         logCallbackFunction;
};
bool operator==( const DeviceContext& a, const DeviceContext& b) { return a.deviceContext == b.deviceContext; }

struct Module
{

    OptixModule module = 0;
};
bool operator==( const Module& a, const Module& b) { return a.module == b.module; }

struct ProgramGroup
{
    OptixProgramGroup programGroup = 0;
};
bool operator==( const ProgramGroup& a, const ProgramGroup& b) { return a.programGroup== b.programGroup; }


struct Pipeline
{
    OptixPipeline pipeline = 0;
};
bool operator==( const Pipeline& a, const Pipeline& b) { return a.pipeline== b.pipeline; }

struct Denoiser
{
    OptixDenoiser denoiser = 0;
};

// Placeholder behind optix.TraversableHandle, see the binding in the module body.
struct TraversableHandle
{
    OptixTraversableHandle handle = 0;
};
bool operator==( const Denoiser& a, const Denoiser& b) { return a.denoiser== b.denoiser; }

//------------------------------------------------------------------------------
//
// Proxy objets to modify some functionality in the optix param structs
//
//------------------------------------------------------------------------------

struct DeviceContextOptions
{
    DeviceContextOptions(
       nb::object log_callback_function,
       int32_t    log_callback_level
       IF_OPTIX72( COMMA OptixDeviceContextValidationMode validation_mode )
       )
    {
        logCallbackFunction         = log_callback_function;
        if( !logCallbackFunction.is_none() )
        {
            options.logCallbackFunction = pyoptix::context_log_cb;
            options.logCallbackData     = logCallbackFunction.ptr();
        }

        options.logCallbackLevel    = log_callback_level;
        IF_OPTIX72( options.validationMode      = validation_mode; )
    }


    // Log callback needs additional backing
    nb::object logCallbackFunction;
    OptixDeviceContextOptions options{};
};


struct BuildInputTriangleArray
{
    BuildInputTriangleArray(
        const nb::list&        vertexBuffers_, // list of CUdeviceptr
        OptixVertexFormat      vertexFormat,
        unsigned int           vertexStrideInBytes,
        CUdeviceptr            indexBuffer,
        unsigned int           numIndexTriplets,
        OptixIndicesFormat     indexFormat,
        unsigned int           indexStrideInBytes,
        CUdeviceptr            preTransform,
        const nb::list&        flags_, // list of uint32_t
        unsigned int           numSbtRecords,
        CUdeviceptr            sbtIndexOffsetBuffer,
        unsigned int           sbtIndexOffsetSizeInBytes,
        unsigned int           sbtIndexOffsetStrideInBytes,
        unsigned int           primitiveIndexOffset
        IF_OPTIX71( COMMA OptixTransformFormat   transformFormat )
        )
    {
        memset(&build_input, 0, sizeof(OptixBuildInputTriangleArray));
        vertexBuffers                           = nb::cast<std::vector<CUdeviceptr> >(vertexBuffers_);
        build_input.vertexFormat                = vertexFormat;
        build_input.vertexStrideInBytes         = vertexStrideInBytes;
        build_input.indexBuffer                 = indexBuffer;
        build_input.numIndexTriplets            = numIndexTriplets;
        build_input.indexFormat                 = indexFormat;
        build_input.indexStrideInBytes          = indexStrideInBytes;
        build_input.preTransform                = preTransform;
        flags                                   = nb::cast<std::vector<unsigned int> >(flags_);
        build_input.numSbtRecords               = numSbtRecords;
        build_input.sbtIndexOffsetBuffer        = sbtIndexOffsetBuffer;
        build_input.sbtIndexOffsetSizeInBytes   = sbtIndexOffsetSizeInBytes;
        build_input.sbtIndexOffsetStrideInBytes = sbtIndexOffsetStrideInBytes;
        build_input.primitiveIndexOffset        = primitiveIndexOffset;
        build_input.numSbtRecords               = numSbtRecords;
        IF_OPTIX71( 
        build_input.transformFormat             = transformFormat;
        )
    }

    void sync()
    {
        build_input.vertexBuffers = vertexBuffers.data();
        build_input.flags         = flags.data();
    }


    std::vector<unsigned int> flags;
    std::vector<CUdeviceptr>  vertexBuffers;
    OptixBuildInputTriangleArray build_input{};
};


#if OPTIX_VERSION >= 70200
struct BuildInputCurveArray
{
    BuildInputCurveArray(
        OptixPrimitiveType  curveType,
        unsigned int        numPrimitives, 
        const nb::list&     vertexBuffers_,
        unsigned int        numVertices,
        unsigned int        vertexStrideInBytes,
        const nb::list&     widthBuffers_,
        unsigned int        widthStrideInBytes,
        const nb::list&     normalBuffers_,
        unsigned int        normalStrideInBytes,
        CUdeviceptr         indexBuffer,
        unsigned int        indexStrideInBytes,
        unsigned int        flag,
        unsigned int        primitiveIndexOffset
        )
    {
        memset(&build_input, 0, sizeof(OptixBuildInputCurveArray));
        build_input.curveType              = curveType;
        build_input.numPrimitives          = numPrimitives;
        vertexBuffers                      = nb::cast<std::vector<CUdeviceptr> >(vertexBuffers_);
        build_input.numVertices            = numVertices;
        build_input.vertexStrideInBytes    = vertexStrideInBytes;
        widthBuffers                       = nb::cast<std::vector<CUdeviceptr> >(widthBuffers_);
        build_input.widthStrideInBytes     = widthStrideInBytes;
        normalBuffers                      = nb::cast<std::vector<CUdeviceptr> >(normalBuffers_);
        build_input.normalStrideInBytes    = normalStrideInBytes;
        build_input.indexBuffer            = indexBuffer;
        build_input.indexStrideInBytes     = indexStrideInBytes;
        build_input.flag                   = flag;
        build_input.primitiveIndexOffset   = primitiveIndexOffset;
    }
    
    void sync()
    {
        build_input.vertexBuffers = vertexBuffers.data();
        build_input.widthBuffers  = widthBuffers.data();
        build_input.normalBuffers = normalBuffers.data();
    }


    std::vector<CUdeviceptr>  vertexBuffers;
    std::vector<CUdeviceptr>  widthBuffers;
    std::vector<CUdeviceptr>  normalBuffers;
    OptixBuildInputCurveArray build_input{};
};
#endif // OPTIX_VERSION >= 70200


struct BuildInputCustomPrimitiveArray
{
    BuildInputCustomPrimitiveArray(
        const nb::list&     aabbBuffers_,    // list of CUdeviceptr 
        unsigned int        numPrimitives,
        unsigned int        strideInBytes,
        const nb::list&     flags_,          // list of uint32_t
        unsigned int        numSbtRecords,
        CUdeviceptr         sbtIndexOffsetBuffer,
        unsigned int        sbtIndexOffsetSizeInBytes,
        unsigned int        sbtIndexOffsetStrideInBytes,
        unsigned int        primitiveIndexOffset
        )
    {
        aabbBuffers                             = nb::cast<std::vector<CUdeviceptr> >(aabbBuffers_);
        build_input.numPrimitives               = numPrimitives;
        build_input.strideInBytes               = strideInBytes;
        flags                                   = nb::cast<std::vector<unsigned int> >(flags_);
        build_input.numSbtRecords               = numSbtRecords;
        build_input.sbtIndexOffsetBuffer        = sbtIndexOffsetBuffer;
        build_input.sbtIndexOffsetSizeInBytes   = sbtIndexOffsetSizeInBytes;
        build_input.sbtIndexOffsetStrideInBytes = sbtIndexOffsetStrideInBytes;
        build_input.primitiveIndexOffset        = primitiveIndexOffset;
    }


    void sync()
    {
        build_input.aabbBuffers = aabbBuffers.data();
        build_input.flags       = flags.data();
    }


    std::vector<unsigned int> flags;
    std::vector<CUdeviceptr>  aabbBuffers;
    OptixBuildInputCustomPrimitiveArray build_input{};
};


struct BuildInputInstanceArray
{
    BuildInputInstanceArray(
        CUdeviceptr     instances,
        CUdeviceptr     instancePointers,
        unsigned int    numInstances
        )
    {
        if( instances && instancePointers )
            throw std::runtime_error( 
                "BuildInputInstanceArray created with both instances and instance pointers" 
            );
        build_input.instances = instances;
        if( instances )
            setInstances( instances );
        if( instancePointers )
            setInstancePointers( instancePointers );
            
        build_input.numInstances = numInstances;
    }


    void setInstances( CUdeviceptr instances )
    {
        build_type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        build_input.instances = instances;
    }
    
    void setInstancePointers( CUdeviceptr instances )
    {
        build_type = OPTIX_BUILD_INPUT_TYPE_INSTANCE_POINTERS;
        build_input.instances = instances;
    }

    OptixBuildInputType          build_type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    OptixBuildInputInstanceArray build_input{};
};


struct Instance
{
    Instance(
        const nb::list& transform, // 12 floats
        uint32_t        instanceId,
        uint32_t        sbtOffset,
        uint32_t        visibilityMask,
        uint32_t        flags,
        OptixTraversableHandle traversableHandle
    )
    {
        instance.instanceId        = instanceId;
        instance.sbtOffset         = sbtOffset;
        instance.visibilityMask    = visibilityMask;
        instance.flags             = flags;
        instance.traversableHandle = traversableHandle;
        setTransform( transform );
    }

    void setTransform( const nb::list& val )
    {
        auto transform = nb::cast<std::vector<float> >(val);
        if( transform.size() != 12 )
            throw std::runtime_error( "Instance ctor: transform array must be length 12" );
        for( int i = 0; i < transform.size(); ++i )
            instance.transform[i] = transform[i];
    }

    OptixInstance instance{};
};


struct MotionOptions
{
    MotionOptions() {}
    MotionOptions( const OptixMotionOptions& other ) 
    { options = other; }

    MotionOptions(
        uint32_t numKeys,
        uint32_t flags,
        float    timeBegin,
        float    timeEnd
    )
    {
        options.numKeys    = numKeys;
        options.flags      = flags;
        options.timeBegin  = timeBegin;
        options.timeEnd    = timeEnd;
    }

    OptixMotionOptions options{};
};


struct AccelEmitDesc
{
    AccelEmitDesc(
        CUdeviceptr            result,
        OptixAccelPropertyType type 
    )
    {
        desc.result = result;
        desc.type   = type;
    }

    OptixAccelEmitDesc desc{};
};


struct StaticTransform
{
    StaticTransform(
        OptixTraversableHandle child,
        const nb::list&        transform_,
        const nb::list&        invTransform
    )
    {
        transform.child = child;
        setTransform( transform_ );
        setInvTransform( invTransform );
    }

    void setTransform( const nb::list& val )
    {
        auto transform_ = nb::cast<std::vector<float> >(val);
        if( transform_.size() != 12 )
            throw std::runtime_error( "Instance ctor: transform array must be length 12" );
        for( int i = 0; i < transform_.size(); ++i )
            transform.transform[i] = transform_[i];
    }

    void setInvTransform( const nb::list& val )
    {
        auto invTransform = nb::cast<std::vector<float> >(val);
        if( invTransform.size() != 12 )
            throw std::runtime_error( "Instance ctor: invTransform array must be length 12" );
        for( int i = 0; i < invTransform.size(); ++i )
            transform.invTransform[i] = invTransform[i];
    }
    
    
    nb::bytes getBytes() const
    {
        const char* transform_chars = reinterpret_cast<const char*>( &transform );
        return nb::bytes( transform_chars, sizeof(OptixStaticTransform) );
    }

    OptixStaticTransform transform{};
};


struct MatrixMotionTransform
{
    MatrixMotionTransform(
        OptixTraversableHandle child,
        OptixMotionOptions motionOptions,
        const nb::list&        transform
        )
    {
        mtransform.child         = child;
        mtransform.motionOptions = motionOptions;
        if( transform.size() )
            setTransform( transform );
    }

    void setTransform( const nb::list& val )
    {
        auto transform = nb::cast<std::vector<float> >(val);
        if( transform.size() < 24 )
            throw std::runtime_error( "Transform array must be at least length 24" );
        if( transform.size() % 12 )
            throw std::runtime_error( "Transform array length must be multiple of 12" );
        memcpy( mtransform.transform, transform.data(), sizeof(float)*24 );
        extra_transform.assign( transform.begin()+24, transform.end() );
    }

    nb::bytes getBytes() const
    {
        // TODO: optimize this
        const char* mtransform_chars = reinterpret_cast<const char*>( &mtransform );
        const char* extra_transform_chars = reinterpret_cast<const char*>( extra_transform.data() );

        std::vector<char> data( 
            mtransform_chars, 
            mtransform_chars + sizeof( OptixMatrixMotionTransform ) 
            );
        data.insert( 
            data.end(), 
            extra_transform_chars, 
            extra_transform_chars + sizeof(float)*extra_transform.size()
            );
        return nb::bytes( data.data(), data.size() );
    }

    OptixMatrixMotionTransform mtransform{};
    std::vector<float>   extra_transform;
};


struct SRTData
{
    SRTData(
        float sx,
        float a,
        float b,
        float pvx,
        float sy,
        float c,
        float pvy,
        float sz,
        float pvz,
        float qx,
        float qy,
        float qz,
        float qw,
        float tx,
        float ty,
        float tz
        )
    {
        data.sx  = sx;
        data.a   = a;
        data.b   = b;
        data.pvx = pvx;
        data.sy  = sy;
        data.c   = c;
        data.pvy = pvy;
        data.sz  = sz;
        data.pvz = pvz;
        data.qx  = qx;
        data.qy  = qy;
        data.qz  = qz;
        data.qw  = qw;
        data.tx  = tx;
        data.ty  = ty;
        data.tz  = tz;
    }

    OptixSRTData data{};
};

struct PipelineCompileOptions
{
    PipelineCompileOptions(
        bool      usesMotionBlur,
        uint32_t  traversableGraphFlags,
        int32_t   numPayloadValues,
        int32_t   numAttributeValues,
        uint32_t  exceptionFlags,
        const std::optional<StrOrBytes>& pipelineLaunchParamsVariableName_
        IF_OPTIX71( COMMA int32_t  usesPrimitiveTypeFlags )
        )
    {
        options.usesMotionBlur         = usesMotionBlur;
        options.traversableGraphFlags  = traversableGraphFlags;
        options.numPayloadValues       = numPayloadValues;
        options.numAttributeValues     = numAttributeValues;
        options.exceptionFlags         = exceptionFlags;
        IF_OPTIX71(
        options.usesPrimitiveTypeFlags = usesPrimitiveTypeFlags;
        )
        if( pipelineLaunchParamsVariableName_ )
            pipelineLaunchParamsVariableName =
                *pipelineLaunchParamsVariableName_;
    }

    void sync()
    {
        options.pipelineLaunchParamsVariableName =
            pipelineLaunchParamsVariableName.c_str();
    }

    // Strings need extra backing
    std::string pipelineLaunchParamsVariableName;
    OptixPipelineCompileOptions options{};
};

struct PipelineLinkOptions
{
    PipelineLinkOptions(
        unsigned int maxTraceDepth
#if OPTIX_VERSION < 70700
        COMMA OptixCompileDebugLevel debugLevel
#endif
        )
    {
        options.maxTraceDepth = maxTraceDepth;
#if OPTIX_VERSION < 70700
        options.debugLevel    = debugLevel;
#endif
    }

    OptixPipelineLinkOptions options{};
};

struct ShaderBindingTable
{
    ShaderBindingTable(
        CUdeviceptr  raygenRecord,
        CUdeviceptr  exceptionRecord,
        CUdeviceptr  missRecordBase,
        unsigned int missRecordStrideInBytes,
        unsigned int missRecordCount,
        CUdeviceptr  hitgroupRecordBase,
        unsigned int hitgroupRecordStrideInBytes,
        unsigned int hitgroupRecordCount,
        CUdeviceptr  callablesRecordBase,
        unsigned int callablesRecordStrideInBytes,
        unsigned int callablesRecordCount
    )
    {
        sbt.raygenRecord                 = raygenRecord;
        sbt.exceptionRecord              = exceptionRecord;
        sbt.missRecordBase               = missRecordBase;
        sbt.missRecordStrideInBytes      = missRecordStrideInBytes;
        sbt.missRecordCount              = missRecordCount;
        sbt.hitgroupRecordBase           = hitgroupRecordBase;
        sbt.hitgroupRecordStrideInBytes  = hitgroupRecordStrideInBytes;
        sbt.hitgroupRecordCount          = hitgroupRecordCount;
        sbt.callablesRecordBase          = callablesRecordBase;
        sbt.callablesRecordStrideInBytes = callablesRecordStrideInBytes;
        sbt.callablesRecordCount         = callablesRecordCount;
    }



    OptixShaderBindingTable sbt{};
};


struct StackSizes
{
    StackSizes() {}

    StackSizes(
        unsigned int cssRG,
        unsigned int cssMS,
        unsigned int cssCH,
        unsigned int cssAH,
        unsigned int cssIS,
        unsigned int cssCC,
        unsigned int dssDC
        )
    {
        ss.cssRG = cssRG;
        ss.cssMS = cssMS;
        ss.cssCH = cssCH;
        ss.cssAH = cssAH;
        ss.cssIS = cssIS;
        ss.cssCC = cssCC;
        ss.dssDC = dssDC;
    }

    OptixStackSizes ss{}; 
};


#if OPTIX_VERSION >= 70200
struct ModuleCompileBoundValueEntry
{
    ModuleCompileBoundValueEntry(
        size_t pipelineParamOffsetInBytes,
        nb::handle boundValue,
        const std::string& annotation
        )
    {
        entry.pipelineParamOffsetInBytes = pipelineParamOffsetInBytes;
        setBoundValue( boundValue );
        setAnnotation( annotation );
    }


    ModuleCompileBoundValueEntry(const ModuleCompileBoundValueEntry& other)
    {
        value      = other.value;
        annotation = other.annotation;
        entry      = other.entry;
    }


    ModuleCompileBoundValueEntry( ModuleCompileBoundValueEntry&& other )
    {
        value      = std::move( other.value );
        annotation = std::move( other.annotation );
        entry      = other.entry;
    }


    void setBoundValue( nb::handle val )
    {
        BufferView binfo( val );
        if( binfo.ndim() != 1 )
            throw std::runtime_error(
                "Multi-dimensional array passed as value for "
                "optix.ModuleCompileBoundValueEntry.boundValue" );

        size_t byte_size = binfo.itemsize() * binfo.shape0();
        const std::byte* bytes = reinterpret_cast<const std::byte*>(binfo.ptr());
        value.clear();
        std::copy( bytes, bytes+byte_size, std::back_inserter( value ) );

    }


    void setAnnotation( const std::string& val )
    {
        annotation = val;
    }


    void sync()
    {
        entry.annotation    = annotation.c_str();
        entry.sizeInBytes   = value.size();
        entry.boundValuePtr = value.data();
    }


    OptixModuleCompileBoundValueEntry entry{};
    std::string            annotation;
    std::vector<std::byte> value;
};
#endif // OPTIX_VERSION >= 70200


#if OPTIX_VERSION >= 70400
struct PayloadType
{
    PayloadType() {}
    PayloadType( const nb::list&  payload_semantics )
    {
        setPayloadSemantics( payload_semantics );
    }


    void setPayloadSemantics( const nb::list& val )
    {
        payload_semantics = nb::cast<std::vector<uint32_t> >(val);
    }


    void sync()
    {
        payload_type.numPayloadValues = payload_semantics.size();
        if( !payload_semantics.empty() )
            payload_type.payloadSemantics = payload_semantics.data();
        else 
            payload_type.payloadSemantics = nullptr; 
    }


    OptixPayloadType  payload_type{};
    std::vector<uint32_t> payload_semantics;
};
#endif // OPTIX_VERSION >= 70400


struct ModuleCompileOptions
{
    ModuleCompileOptions(
        int32_t                       maxRegisterCount,
        OptixCompileOptimizationLevel optLevel,
        OptixCompileDebugLevel        debugLevel
        IF_OPTIX72( COMMA std::vector<pyoptix::ModuleCompileBoundValueEntry>&& bound_values )
        IF_OPTIX74( COMMA std::vector<pyoptix::PayloadType>&& payload_types )
        )
    {
        memset(&options, 0, sizeof(OptixModuleCompileOptions));
        options.maxRegisterCount = maxRegisterCount;
        options.optLevel         = optLevel;
        options.debugLevel       = debugLevel;

        IF_OPTIX72(
        pyboundValues = std::move( bound_values );
        )

        IF_OPTIX74(
        pypayloadTypes = std::move( payload_types );
        )
    }


    void sync()
    {
        return;
#if OPTIX_VERSION >= 70200
        boundValues.clear();
        for( auto& pybve : pyboundValues )
        {
            pybve.sync();
            boundValues.push_back( pybve.entry );
        }

        options.boundValues    = boundValues.empty() ?
                                 nullptr             :
                                 boundValues.data();
        options.numBoundValues = static_cast<uint32_t>( boundValues.size() );
#endif 

#if OPTIX_VERSION >= 70400
        payloadTypes.clear();
        for( auto& pypt : pypayloadTypes )
        {
            pypt.sync();
            payloadTypes.push_back( pypt.payload_type);
        }

        options.payloadTypes    = payloadTypes.empty() ?
                                 nullptr             :
                                 payloadTypes.data();
        options.numPayloadTypes= static_cast<uint32_t>( payloadTypes.size() );
#endif
    }

    OptixModuleCompileOptions options{};

#if OPTIX_VERSION >= 70200
    std::vector<pyoptix::ModuleCompileBoundValueEntry> pyboundValues;
    std::vector<OptixModuleCompileBoundValueEntry>     boundValues;
#endif
#if OPTIX_VERSION >= 70400
    std::vector<pyoptix::PayloadType> pypayloadTypes;
    std::vector<OptixPayloadType>     payloadTypes;
#endif
};


#if OPTIX_VERSION >= 70100
struct BuiltinISOptions
{
    BuiltinISOptions(
        OptixPrimitiveType              builtinISModuleType,
        int                             usesMotionBlur
        IF_OPTIX74( COMMA unsigned int  buildFlags )
        IF_OPTIX74( COMMA unsigned int  curveEndcapFlags )
        )
    {
        options.builtinISModuleType          = builtinISModuleType;
        options.usesMotionBlur               = usesMotionBlur;
        IF_OPTIX74( options.buildFlags       = buildFlags; )
        IF_OPTIX74( options.curveEndcapFlags = curveEndcapFlags; )
    }
    OptixBuiltinISOptions options{};
};
#endif


struct ProgramGroupDesc
{
    ProgramGroupDesc(
        uint32_t                  flags,

        const std::optional<StrOrBytes>&               raygenEntryFunctionName_,
        const pyoptix::Module     raygenModule,

        const std::optional<StrOrBytes>&               missEntryFunctionName_,
        const pyoptix::Module     missModule,

        const std::optional<StrOrBytes>&               exceptionEntryFunctionName_,
        const pyoptix::Module     exceptionModule,

        const std::optional<StrOrBytes>&               callablesEntryFunctionNameDC_,
        const pyoptix::Module     callablesModuleDC,

        const std::optional<StrOrBytes>&               callablesEntryFunctionNameCC_,
        const pyoptix::Module     callablesModuleCC,

        const std::optional<StrOrBytes>&               hitgroupEntryFunctionNameCH_,
        const pyoptix::Module     hitgroupModuleCH,
        const std::optional<StrOrBytes>&               hitgroupEntryFunctionNameAH_,
        const pyoptix::Module     hitgroupModuleAH,
        const std::optional<StrOrBytes>&               hitgroupEntryFunctionNameIS_,
        const pyoptix::Module     hitgroupModuleIS
        )
    {
        const char* raygenEntryFunctionName = optionalCStr( raygenEntryFunctionName_ );
        const char* missEntryFunctionName = optionalCStr( missEntryFunctionName_ );
        const char* exceptionEntryFunctionName = optionalCStr( exceptionEntryFunctionName_ );
        const char* callablesEntryFunctionNameDC = optionalCStr( callablesEntryFunctionNameDC_ );
        const char* callablesEntryFunctionNameCC = optionalCStr( callablesEntryFunctionNameCC_ );
        const char* hitgroupEntryFunctionNameCH = optionalCStr( hitgroupEntryFunctionNameCH_ );
        const char* hitgroupEntryFunctionNameAH = optionalCStr( hitgroupEntryFunctionNameAH_ );
        const char* hitgroupEntryFunctionNameIS = optionalCStr( hitgroupEntryFunctionNameIS_ );

        program_group_desc.flags = flags;

        if( raygenEntryFunctionName )
        {
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            entryFunctionName0 = raygenEntryFunctionName;
        }
        else if( missEntryFunctionName )
        {
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
            entryFunctionName0 = missEntryFunctionName;
        }
        else if( exceptionEntryFunctionName )
        {
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_EXCEPTION;
            entryFunctionName0 = exceptionEntryFunctionName;
        }
        else if( callablesEntryFunctionNameDC || callablesEntryFunctionNameCC )
        {
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
            entryFunctionName0 = callablesEntryFunctionNameDC ? callablesEntryFunctionNameDC : "";
            entryFunctionName1 = callablesEntryFunctionNameCC ? callablesEntryFunctionNameCC : "";
        }
        else if( hitgroupEntryFunctionNameCH || hitgroupEntryFunctionNameAH || hitgroupEntryFunctionNameIS )
        {
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            entryFunctionName0 = hitgroupEntryFunctionNameCH ? hitgroupEntryFunctionNameCH : "";
            entryFunctionName1 = hitgroupEntryFunctionNameAH ? hitgroupEntryFunctionNameAH : "";
            entryFunctionName2 = hitgroupEntryFunctionNameIS ? hitgroupEntryFunctionNameIS : "";
        }

        if( raygenModule.module )
        {
            program_group_desc.raygen.module = raygenModule.module;
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        }
        else if( missModule.module )
        {
            program_group_desc.miss.module = missModule.module;
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        }
        else if( exceptionModule.module )
        {
            program_group_desc.exception.module = exceptionModule.module;
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_EXCEPTION;
        }
        else if( callablesModuleDC.module || callablesModuleCC.module )
        {
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
            program_group_desc.callables.moduleDC = callablesModuleDC.module ? callablesModuleDC.module : nullptr;
            program_group_desc.callables.moduleCC = callablesModuleDC.module ? callablesModuleCC.module : nullptr;
        }
        else if( hitgroupModuleCH.module || hitgroupModuleAH.module || hitgroupModuleIS.module )
        {
            program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            program_group_desc.hitgroup.moduleCH = hitgroupModuleCH.module ? hitgroupModuleCH.module : nullptr;
            program_group_desc.hitgroup.moduleAH = hitgroupModuleAH.module ? hitgroupModuleAH.module : nullptr;
            program_group_desc.hitgroup.moduleIS = hitgroupModuleIS.module ? hitgroupModuleIS.module : nullptr;
        }
    }

    std::string entryFunctionName0;
    std::string entryFunctionName1;
    std::string entryFunctionName2;
    OptixProgramGroupDesc program_group_desc{};
};


#if OPTIX_VERSION >= 70400
struct ProgramGroupOptions
{
    ProgramGroupOptions() {}
    ProgramGroupOptions( const pyoptix::PayloadType& payload_type )
    {
         setPayloadType( payload_type );
    }

    void setPayloadType( const pyoptix::PayloadType& payload_type_ )
    {
        payload_type = payload_type_.payload_type;
        if( payload_type.numPayloadValues> 0 )
            options.payloadType = &payload_type;
        else
            options.payloadType = nullptr; 
    }

    OptixPayloadType         payload_type{};
    OptixProgramGroupOptions options{};
};
#endif // OPTIX_VERSION >= 70400


//------------------------------------------------------------------------------
//
// Helpers
//
//------------------------------------------------------------------------------

constexpr size_t LOG_BUFFER_MAX_SIZE = 2048u;

void context_log_cb( unsigned int level, const char* tag, const char* message, void* cbdata  )
{
    nb::object cb = nb::borrow<nb::object>(
        reinterpret_cast<PyObject*>( cbdata )
        );
    cb( level, tag, message );
}


void convertBuildInputs(
        nb::list build_inputs_in,
        std::vector<OptixBuildInput>& build_inputs
        )
{
    build_inputs.resize( build_inputs_in.size() );
    int32_t idx = 0;
    for( auto list_elem : build_inputs_in )
    {
        if( nb::isinstance<pyoptix::BuildInputTriangleArray>( list_elem ) )
        {
            pyoptix::BuildInputTriangleArray& tri_array= nb::cast<pyoptix::BuildInputTriangleArray&>(list_elem);
            tri_array.sync();
            build_inputs[idx].type          = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            build_inputs[idx].triangleArray = tri_array.build_input;
        }
#if OPTIX_VERSION >= 70100	
        else if( nb::isinstance<pyoptix::BuildInputCurveArray>( list_elem ) )
        {
            pyoptix::BuildInputCurveArray& curve_array= nb::cast<pyoptix::BuildInputCurveArray&>(list_elem);
            curve_array.sync();
            build_inputs[idx].type          = OPTIX_BUILD_INPUT_TYPE_CURVES;
            build_inputs[idx].curveArray    = curve_array.build_input;
        }
#endif
        else if( nb::isinstance<pyoptix::BuildInputCustomPrimitiveArray>( list_elem ) )
        {
            pyoptix::BuildInputCustomPrimitiveArray& cp_array = 
                nb::cast<pyoptix::BuildInputCustomPrimitiveArray&>(list_elem);

            cp_array.sync();
            build_inputs[idx].type                 = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
            build_inputs[idx].customPrimitiveArray = cp_array.build_input;
        }
        else if( nb::isinstance<pyoptix::BuildInputInstanceArray>( list_elem ) )
        {
            pyoptix::BuildInputInstanceArray& inst_array = 
                nb::cast<pyoptix::BuildInputInstanceArray&>(list_elem);
            build_inputs[idx].type          = inst_array.build_type; 
            build_inputs[idx].instanceArray = inst_array.build_input;
        }
        else
        {
            throw std::runtime_error(
                "Context.accelComputeMemoryUsage called with non-build input types"
                " in buildInputs param"
                );
        }

        ++idx;
    }
}

template <typename T>
nb::bytes makeBytes( const std::vector<T>& v )
{

    const char* c = reinterpret_cast<const char*>( v.data() );
    const size_t c_size = v.size()*sizeof(T);
    return nb::bytes( c, c_size );
}


//------------------------------------------------------------------------------
//
// OptiX API error checked wrappers
//
//------------------------------------------------------------------------------

void init()
{
    PYOPTIX_CHECK( optixInit() );
}

nb::tuple version()
{
    unsigned int major = OPTIX_VERSION / 10000;
    unsigned int minor = (OPTIX_VERSION % 10000) / 100;
    unsigned int micro = OPTIX_VERSION % 100;

    return nb::make_tuple( major, minor, micro);
}

const char* getErrorName(
       OptixResult result
    )
{
    return optixGetErrorName( result );
}

const char* getErrorString(
       OptixResult result
    )
{
    return optixGetErrorString( result );
}

pyoptix::DeviceContext deviceContextCreate(
       uintptr_t fromContext,
       const pyoptix::DeviceContextOptions& options
    )
{
    pyoptix::DeviceContext ctx{};
    ctx.logCallbackFunction = options.logCallbackFunction;

    PYOPTIX_CHECK(
        optixDeviceContextCreate(
            reinterpret_cast<CUcontext>( fromContext ),
            &options.options,
            &(ctx.deviceContext)
        )
    );
    return ctx;
}

void deviceContextDestroy(
       pyoptix::DeviceContext context
    )
{
    PYOPTIX_CHECK(
        optixDeviceContextDestroy(
            context.deviceContext
        )
    );
}

nb::object deviceContextGetProperty(
       pyoptix::DeviceContext context,
       OptixDeviceProperty property
    )
{
    switch( property )
    {
        // uint32_t
        case OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRACE_DEPTH:
        case OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRAVERSABLE_GRAPH_DEPTH:
        case OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS:
        case OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCES_PER_IAS:
        case OPTIX_DEVICE_PROPERTY_RTCORE_VERSION:
        case OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID:
        case OPTIX_DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK: case OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_RECORDS_PER_GAS:
        case OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_OFFSET:
        {
            uint32_t value = 0u;
            PYOPTIX_CHECK(
                optixDeviceContextGetProperty(
                    context.deviceContext,
                    property,
                    &value,
                    sizeof( uint32_t )
                )
            );
            return nb::int_( value );
        }
        default:
        {
            throw std::runtime_error(
                "Unrecognized optix.DeviceProperty passed to "
                "DeviceContext.getProperty()"
                );
        }
    }
}

void deviceContextSetLogCallback(
       pyoptix::DeviceContext context,
       nb::object             callbackFunction,
       uint32_t               callbackLevel
    )
{
    context.logCallbackFunction = callbackFunction;
    OptixLogCallback cb         = nullptr;
    void*            cb_data    = nullptr;
    if( !context.logCallbackFunction.is_none() )
    {
        cb      = context_log_cb;
        cb_data = context.logCallbackFunction.ptr();
    }

    PYOPTIX_CHECK(
        optixDeviceContextSetLogCallback(
            context.deviceContext,
            cb,
            cb_data,
            callbackLevel
        )
    );
}

void deviceContextSetCacheEnabled(
       pyoptix::DeviceContext context,
       int                enabled
    )
{
    PYOPTIX_CHECK(
        optixDeviceContextSetCacheEnabled(
            context.deviceContext,
            enabled
        )
    );
}

void deviceContextSetCacheLocation(
       pyoptix::DeviceContext context,
       const StrOrBytes& location
    )
{
    PYOPTIX_CHECK(
        optixDeviceContextSetCacheLocation(
            context.deviceContext,
            location.c_str()
        )
    );
}

void deviceContextSetCacheDatabaseSizes(
       pyoptix::DeviceContext context,
       size_t lowWaterMark,
       size_t highWaterMark
    )
{
    PYOPTIX_CHECK(
        optixDeviceContextSetCacheDatabaseSizes(
            context.deviceContext,
            lowWaterMark,
            highWaterMark
        )
    );
}

nb::bool_ deviceContextGetCacheEnabled(
       pyoptix::DeviceContext context
    )
{
    int32_t enabled = 0;
    PYOPTIX_CHECK(
        optixDeviceContextGetCacheEnabled(
            context.deviceContext,
            &enabled
        )
    );

    return nb::bool_( enabled );
}

nb::str deviceContextGetCacheLocation(
       pyoptix::DeviceContext context
    )
{
   constexpr size_t locationSize = 1024u;
   char location[ locationSize ];
    PYOPTIX_CHECK(
        optixDeviceContextGetCacheLocation(
            context.deviceContext,
            location,
            locationSize
        )
    );
    return nb::str( location );
}

nb::tuple deviceContextGetCacheDatabaseSizes(
       pyoptix::DeviceContext context
    )
{
    size_t lowWaterMark;
    size_t highWaterMark;
    PYOPTIX_CHECK(
        optixDeviceContextGetCacheDatabaseSizes(
            context.deviceContext,
            &lowWaterMark,
            &highWaterMark
        )
    );
    return nb::make_tuple( lowWaterMark, highWaterMark );
}


// TODO: return log like other funcs
pyoptix::Pipeline pipelineCreate(
       pyoptix::DeviceContext                 context,
       const pyoptix::PipelineCompileOptions& pipelineCompileOptions,
       const pyoptix::PipelineLinkOptions&    pipelineLinkOptions,
       const nb::list&                        programGroups,
       StrOrBytes&                            logString
    )
{
    std::vector<OptixProgramGroup> pgs;
    for( const auto list_elem : programGroups )
    {
        pyoptix::ProgramGroup pygroup = nb::cast<pyoptix::ProgramGroup>(list_elem);
        pgs.push_back( pygroup.programGroup );
    }

    size_t log_buf_size = LOG_BUFFER_MAX_SIZE;
    char   log_buf[ LOG_BUFFER_MAX_SIZE ];
    log_buf[0] = '\0';

    pyoptix::Pipeline pipeline{};
    PYOPTIX_CHECK_LOG(
        optixPipelineCreate(
            context.deviceContext,
            &pipelineCompileOptions.options,
            &pipelineLinkOptions.options,
            pgs.data(),
            static_cast<uint32_t>( pgs.size() ),
            log_buf,
            &log_buf_size,
            &pipeline.pipeline
        )
    );

    logString = log_buf;
    return pipeline;
}

void pipelineDestroy(
       pyoptix::Pipeline pipeline
    )
{
    PYOPTIX_CHECK(
        optixPipelineDestroy(
            pipeline.pipeline
        )
    );
}

void pipelineSetStackSize(
       pyoptix::Pipeline pipeline,
       unsigned int  directCallableStackSizeFromTraversal,
       unsigned int  directCallableStackSizeFromState,
       unsigned int  continuationStackSize,
       unsigned int  maxTraversableGraphDepth
    )
{
    PYOPTIX_CHECK(
        optixPipelineSetStackSize(
            pipeline.pipeline,
            directCallableStackSizeFromTraversal,
            directCallableStackSizeFromState,
            continuationStackSize,
            maxTraversableGraphDepth
        )
    );
}


nb::tuple moduleCreate(
   const pyoptix::DeviceContext&          context,
         pyoptix::ModuleCompileOptions&   moduleCompileOptions,
         pyoptix::PipelineCompileOptions& pipelineCompileOptions,
   const StrOrBytes&                       PTX
       )
{
    size_t log_buf_size = LOG_BUFFER_MAX_SIZE;
    char   log_buf[ LOG_BUFFER_MAX_SIZE ];
    log_buf[0] = '\0';

    moduleCompileOptions.sync();
    pipelineCompileOptions.sync();

    pyoptix::Module module;
#if OPTIX_VERSION < 70700
    PYOPTIX_CHECK_LOG(
        optixModuleCreateFromPTX(
            context.deviceContext,
            &moduleCompileOptions.options,
            &pipelineCompileOptions.options,
            PTX.c_str(),
            static_cast<size_t>( PTX.size()+1 ),
            log_buf,
            &log_buf_size,
            &module.module
        )
    );
#else
    PYOPTIX_CHECK_LOG(
        optixModuleCreate(
            context.deviceContext,
            &moduleCompileOptions.options,
            &pipelineCompileOptions.options,
            PTX.c_str(),
            static_cast<size_t>( PTX.size()+1 ),
            log_buf,
            &log_buf_size,
            &module.module
        )
    );
#endif
    return nb::make_tuple( module, nb::str(log_buf) );
}





void moduleDestroy(
       pyoptix::Module module
    )
{
    PYOPTIX_CHECK(
        optixModuleDestroy(
            module.module
        )
    );
}


#if OPTIX_VERSION >= 70100
pyoptix::Module builtinISModuleGet(
       const pyoptix::DeviceContext&          context,
             pyoptix::ModuleCompileOptions&   moduleCompileOptions,
             pyoptix::PipelineCompileOptions& pipelineCompileOptions,
       const pyoptix::BuiltinISOptions&       builtinISOptions
    )
{
    moduleCompileOptions.sync();
    pipelineCompileOptions.sync();

    pyoptix::Module module;
    PYOPTIX_CHECK(
        optixBuiltinISModuleGet(
            context.deviceContext,
            &moduleCompileOptions.options,
            &pipelineCompileOptions.options,
            &builtinISOptions.options,
            &module.module
        )
    );
    return module;
}
#endif // OPTIX_VERSION >= 70100

pyoptix::StackSizes programGroupGetStackSize(
       pyoptix::ProgramGroup programGroup
       IF_OPTIX77( COMMA pyoptix::Pipeline pipeline )
    )
{
    pyoptix::StackSizes sizes;
    PYOPTIX_CHECK(
        optixProgramGroupGetStackSize(
            programGroup.programGroup,
            &sizes.ss
            IF_OPTIX77( COMMA pipeline.pipeline )
        )
    );
    return sizes;
}

nb::tuple programGroupCreate(
       pyoptix::DeviceContext context,
       const nb::list&        programDescriptions
       IF_OPTIX74( COMMA std::optional<pyoptix::ProgramGroupOptions> options )
    )
{
    size_t log_buf_size = LOG_BUFFER_MAX_SIZE;
    char   log_buf[ LOG_BUFFER_MAX_SIZE ];
    log_buf[0] = '\0';

    std::vector<OptixProgramGroupDesc> program_groups_descs;
    for( auto list_elem : programDescriptions )
    {
        pyoptix::ProgramGroupDesc& pydesc = nb::cast<pyoptix::ProgramGroupDesc&>(list_elem);

        switch( pydesc.program_group_desc.kind )
        {
            case OPTIX_PROGRAM_GROUP_KIND_RAYGEN:
                pydesc.program_group_desc.raygen.entryFunctionName =
                    !pydesc.entryFunctionName0.empty() ?
                    pydesc.entryFunctionName0.c_str() :
                    nullptr;
                break;
            case OPTIX_PROGRAM_GROUP_KIND_MISS:
                pydesc.program_group_desc.miss.entryFunctionName =
                    !pydesc.entryFunctionName0.empty() ?
                    pydesc.entryFunctionName0.c_str() :
                    nullptr;
                break;
            case OPTIX_PROGRAM_GROUP_KIND_EXCEPTION:
                pydesc.program_group_desc.exception.entryFunctionName =
                    !pydesc.entryFunctionName0.empty() ?
                    pydesc.entryFunctionName0.c_str() :
                    nullptr;
                break;
            case OPTIX_PROGRAM_GROUP_KIND_HITGROUP:
                pydesc.program_group_desc.hitgroup.entryFunctionNameCH =
                    !pydesc.entryFunctionName0.empty() ?
                    pydesc.entryFunctionName0.c_str() :
                    nullptr;
                pydesc.program_group_desc.hitgroup.entryFunctionNameAH =
                    !pydesc.entryFunctionName1.empty() ?
                    pydesc.entryFunctionName1.c_str() :
                    nullptr;
                pydesc.program_group_desc.hitgroup.entryFunctionNameIS =
                    !pydesc.entryFunctionName2.empty() ?
                    pydesc.entryFunctionName2.c_str() :
                    nullptr;
                break;
            case OPTIX_PROGRAM_GROUP_KIND_CALLABLES:
                pydesc.program_group_desc.callables.entryFunctionNameDC =
                    !pydesc.entryFunctionName0.empty() ?
                    pydesc.entryFunctionName0.c_str() :
                    nullptr;
                pydesc.program_group_desc.callables.entryFunctionNameCC =
                    !pydesc.entryFunctionName1.empty() ?
                    pydesc.entryFunctionName1.c_str() :
                    nullptr;
                break;

        }

        program_groups_descs.push_back( pydesc.program_group_desc );
    }
    std::vector<OptixProgramGroup> program_groups( programDescriptions.size() );

#if OPTIX_VERSION < 70400
    const OptixProgramGroupOptions opts{};
#else
    const OptixProgramGroupOptions opts = 
        options.has_value()        ? 
        options.value().options    : 
        OptixProgramGroupOptions{} ;
#endif

    PYOPTIX_CHECK_LOG(
        optixProgramGroupCreate(
            context.deviceContext,
            program_groups_descs.data(),
            static_cast<uint32_t>( program_groups_descs.size() ),
            &opts,
            log_buf,
            &log_buf_size,
            program_groups.data()
        )
    );

    nb::list pygroups;
    for( auto& group : program_groups )
        pygroups.append( pyoptix::ProgramGroup{ group } );

    return nb::make_tuple( pygroups, nb::str(log_buf) );
}

void programGroupDestroy(
       pyoptix::ProgramGroup programGroup
    )
{
    PYOPTIX_CHECK(
        optixProgramGroupDestroy(
            programGroup.programGroup
        )
    );
}

void launch(
       pyoptix::Pipeline              pipeline,
       uintptr_t                      stream,
       CUdeviceptr                    pipelineParams,
       size_t                         pipelineParamsSize,
       const pyoptix::ShaderBindingTable& sbt,
       uint32_t                       width,
       uint32_t                       height,
       uint32_t                       depth
    )
{
    PYOPTIX_CHECK(
        optixLaunch(
            pipeline.pipeline,
            reinterpret_cast<CUstream>( stream ),
            pipelineParams,
            pipelineParamsSize,
            &sbt.sbt,
            width,
            height,
            depth
        )
    );
}

void sbtRecordPackHeader(
       pyoptix::ProgramGroup programGroup,
       nb::handle sbtRecord
    )
{
    BufferView binfo( sbtRecord );
    // TODO: sanity check buffer

    PYOPTIX_CHECK(
        optixSbtRecordPackHeader(
            programGroup.programGroup,
            binfo.ptr()
        )
    );
}

nb::bytes sbtRecordGetHeader(
       pyoptix::ProgramGroup programGroup
    )
{
    std::vector<char> bytes( OPTIX_SBT_RECORD_HEADER_SIZE, 0 );
    PYOPTIX_CHECK(
        optixSbtRecordPackHeader(
            programGroup.programGroup,
            bytes.data() 
        )
    );
    return makeBytes( bytes );
}

OptixAccelBufferSizes accelComputeMemoryUsage(
       pyoptix::DeviceContext   context,
       const nb::list&          accelOptions, 
       const nb::list&          buildInputs    
    )
{
    const uint32_t num_inputs = buildInputs.size();
    if( accelOptions.size() != num_inputs )
        throw std::runtime_error(
            "Context.accelComputeMemoryUsage called with mismatched number "
            "of accel options and build inputs"
            );
    auto accel_options = nb::cast<std::vector<OptixAccelBuildOptions> >(accelOptions);

    std::vector<OptixBuildInput> build_inputs;
    convertBuildInputs( buildInputs, build_inputs );

    OptixAccelBufferSizes bufferSizes{};
    PYOPTIX_CHECK(
        optixAccelComputeMemoryUsage(
            context.deviceContext,
            accel_options.data(),
            build_inputs.data(),
            num_inputs,
            &bufferSizes
        )
    );
    return bufferSizes;
}

OptixTraversableHandle accelBuild(
       pyoptix::DeviceContext        context,
       uintptr_t                     stream,
       const nb::list&               accelOptions, //AccelBuildOptions
       const nb::list&               buildInputs,  // 
       CUdeviceptr                   tempBuffer,
       size_t                        tempBufferSizeInBytes,
       CUdeviceptr                   outputBuffer,
       size_t                        outputBufferSizeInBytes,
       const nb::list&               emittedProperties // AccelEmitDesc
    )
{
    const uint32_t num_inputs = buildInputs.size();
    if( accelOptions.size() != num_inputs )
        throw std::runtime_error(
            "Context.accelComputeMemoryUsage called with mismatched number "
            "of accel options and build inputs"
            );
    auto accel_options = nb::cast<std::vector<OptixAccelBuildOptions> >(accelOptions);

    std::vector<OptixBuildInput> build_inputs;
    convertBuildInputs( buildInputs, build_inputs );

    const uint32_t num_properties           = emittedProperties.size();
    const auto     emitted_properties_temp  = nb::cast<std::vector<pyoptix::AccelEmitDesc> >(emittedProperties);
    std::vector<OptixAccelEmitDesc> emitted_properties;
    for( auto desc : emitted_properties_temp )
        emitted_properties.push_back( desc.desc );

    OptixTraversableHandle output_handle;
    PYOPTIX_CHECK(
        optixAccelBuild(
            context.deviceContext,
            reinterpret_cast<CUstream>( stream ),
            accel_options.data(),
            build_inputs.data(),
            num_inputs,
            tempBuffer,
            tempBufferSizeInBytes,
            outputBuffer,
            outputBufferSizeInBytes,
            &output_handle,
            emitted_properties.empty() ? nullptr : emitted_properties.data(),
            num_properties
        )
    );

    return output_handle;
}

#if OPTIX_VERSION < 70600
#    define RELOCATION_INFO OptixAccelRelocationInfo
#else 
#    define RELOCATION_INFO OptixRelocationInfo 
#endif

RELOCATION_INFO accelGetRelocationInfo(
       pyoptix::DeviceContext context,
       OptixTraversableHandle handle
    )
{
    RELOCATION_INFO info;
    PYOPTIX_CHECK(
        optixAccelGetRelocationInfo(
            context.deviceContext,
            handle,
            &info
        )
    );

    return info;
}

nb::bool_ accelCheckRelocationCompatibility(
        pyoptix::DeviceContext context,
        const RELOCATION_INFO* info
    )
{
    int compatible;
#if OPTIX_VERSION < 70600 
    PYOPTIX_CHECK(
        optixAccelCheckRelocationCompatibility(
            context.deviceContext,
            info,
            &compatible
        )
    );
#else
    PYOPTIX_CHECK(
        optixCheckRelocationCompatibility(
            context.deviceContext,
            info,
            &compatible
        )
    );
#endif
    return nb::bool_( compatible );
}

#if OPTIX_VERSION < 70600
OptixTraversableHandle accelRelocate(
        pyoptix::DeviceContext     context,
        uintptr_t                  stream,
        const RELOCATION_INFO*     info,
        CUdeviceptr                instanceTraversableHandles,
        size_t                     numInstanceTraversableHandles,
        CUdeviceptr                targetAccel,
        size_t                     targetAccelSizeInBytes

    )
#else
OptixTraversableHandle accelRelocate(
        pyoptix::DeviceContext     context,
        uintptr_t                  stream,
        const RELOCATION_INFO*     info,
        const OptixRelocateInput*  relocateInputs,
        size_t                     numRelocateInputs,
        CUdeviceptr                targetAccel,
        size_t                     targetAccelSizeInBytes

    )
#endif
{
    OptixTraversableHandle targetHandle;
#if OPTIX_VERSION < 70600
    PYOPTIX_CHECK(
        optixAccelRelocate(
            context.deviceContext,
            reinterpret_cast<CUstream>( stream ),
            info,
            instanceTraversableHandles,
            numInstanceTraversableHandles,
            targetAccel,
            targetAccelSizeInBytes,
            &targetHandle
        )
    );
#else
    PYOPTIX_CHECK(
        optixAccelRelocate(
            context.deviceContext,
            reinterpret_cast<CUstream>( stream ),
            info,
            relocateInputs,
            numRelocateInputs,
            targetAccel,
            targetAccelSizeInBytes,
            &targetHandle
        )
    );
#endif
    return targetHandle;
}

OptixTraversableHandle accelCompact(
       pyoptix::DeviceContext  context,
       uintptr_t   stream,
       OptixTraversableHandle  inputHandle,
       CUdeviceptr             outputBuffer,
       size_t                  outputBufferSizeInBytes
    )
{
    OptixTraversableHandle outputHandle;
    PYOPTIX_CHECK(
        optixAccelCompact(
            context.deviceContext,
            reinterpret_cast<CUstream>( stream ),
            inputHandle,
            outputBuffer,
            outputBufferSizeInBytes,
            &outputHandle
        )
    );

    return outputHandle;
}

OptixTraversableHandle convertPointerToTraversableHandle(
       pyoptix::DeviceContext  onDevice,
       CUdeviceptr             pointer,
       OptixTraversableType    traversableType
    )
{
    OptixTraversableHandle traversableHandle;
    PYOPTIX_CHECK(
        optixConvertPointerToTraversableHandle(
            onDevice.deviceContext,
            pointer,
            traversableType,
            &traversableHandle
        )
    );
    return traversableHandle;
}

#if OPTIX_VERSION >= 70300
pyoptix::Denoiser denoiserCreate( 
       pyoptix::DeviceContext context,
       OptixDenoiserModelKind modelKind,
       const OptixDenoiserOptions* options
    )
{
    pyoptix::Denoiser denoiser;
    PYOPTIX_CHECK(
        optixDenoiserCreate(
            context.deviceContext,
            modelKind,
            options,
            &denoiser.denoiser
        )
    );
    return denoiser;
}
#else
pyoptix::Denoiser denoiserCreate( 
       pyoptix::DeviceContext context,
       const OptixDenoiserOptions* options
    )
{
    pyoptix::Denoiser denoiser;
    PYOPTIX_CHECK( 
        optixDenoiserCreate(
            context.deviceContext,
            options,
            &denoiser.denoiser
        )
    );
    return denoiser;
}
#endif


#if OPTIX_VERSION < 70300
void denoiserSetModel(
       pyoptix::Denoiser denoiser,
       OptixDenoiserModelKind kind,
       void* data,
       size_t sizeInBytes
    )
{
    PYOPTIX_CHECK(
        optixDenoiserSetModel(
            denoiser.denoiser,
            kind,
            data,
            sizeInBytes
        )
    );
}
#endif


void denoiserDestroy(
       pyoptix::Denoiser denoiser
    )
{
    PYOPTIX_CHECK(
        optixDenoiserDestroy(
            denoiser.denoiser
        )
    );
}

OptixDenoiserSizes denoiserComputeMemoryResources(
       const pyoptix::Denoiser denoiser,
       unsigned int        outputWidth,
       unsigned int        outputHeight
    )
{
    OptixDenoiserSizes returnSizes;
    PYOPTIX_CHECK(
        optixDenoiserComputeMemoryResources(
            denoiser.denoiser,
            outputWidth,
            outputHeight,
            &returnSizes
        )
    );
    return returnSizes;
}

void denoiserSetup(
       pyoptix::Denoiser denoiser,
       uintptr_t stream,
       unsigned int  inputWidth,
       unsigned int  inputHeight,
       CUdeviceptr   denoiserState,
       size_t        denoiserStateSizeInBytes,
       CUdeviceptr   scratch,
       size_t        scratchSizeInBytes
    )
{
    PYOPTIX_CHECK(
        optixDenoiserSetup(
            denoiser.denoiser,
            reinterpret_cast<CUstream>( stream ),
            inputWidth,
            inputHeight,
            denoiserState,
            denoiserStateSizeInBytes,
            scratch,
            scratchSizeInBytes
        )
    );
}

#if OPTIX_VERSION >= 70300
void denoiserInvoke(
       pyoptix::Denoiser              denoiser,
       uintptr_t                      stream,
       const OptixDenoiserParams*     params,
       CUdeviceptr                    denoiserState,
       size_t                         denoiserStateSizeInBytes,
       const OptixDenoiserGuideLayer* guideLayer,
       const OptixDenoiserLayer*      layers,
       unsigned int                   numLayers,
       unsigned int                   inputOffsetX,
       unsigned int                   inputOffsetY,
       CUdeviceptr                    scratch,
       size_t                         scratchSizeInBytes
    )
{
    PYOPTIX_CHECK(
        optixDenoiserInvoke(
            denoiser.denoiser,
            reinterpret_cast<CUstream>( stream ),
            params,
            denoiserState,
            denoiserStateSizeInBytes,
            guideLayer,
            layers,
            numLayers,
            inputOffsetX,
            inputOffsetY,
            scratch,
            scratchSizeInBytes
        )
    );
}
#else
void denoiserInvoke(
       pyoptix::Denoiser          denoiser,
       uintptr_t                  stream,
       const OptixDenoiserParams* params,
       CUdeviceptr                denoiserState,
       size_t                     denoiserStateSizeInBytes,
       const OptixImage2D*        inputLayers,
       unsigned int               numInputLayers,
       unsigned int               inputOffsetX,
       unsigned int               inputOffsetY,
       const OptixImage2D*        outputLayer,
       CUdeviceptr                scratch,
       size_t                     scratchSizeInBytes
    )
{
    PYOPTIX_CHECK(
        optixDenoiserInvoke(
            denoiser.denoiser,
            reinterpret_cast<CUstream>( stream ),
            params,
            denoiserState,
            denoiserStateSizeInBytes,
            inputLayers,
            numInputLayers,
            inputOffsetX,
            inputOffsetY,
	    outputLayer,
            scratch,
            scratchSizeInBytes
        )
    );
}
#endif

void denoiserComputeIntensity(
       pyoptix::Denoiser   denoiser,
       uintptr_t stream,
       const OptixImage2D* inputImage,
       CUdeviceptr         outputIntensity,
       CUdeviceptr         scratch,
       size_t              scratchSizeInBytes
    )
{
    PYOPTIX_CHECK(
        optixDenoiserComputeIntensity(
            denoiser.denoiser,
            reinterpret_cast<CUstream>( stream ),
            inputImage,
            outputIntensity,
            scratch,
            scratchSizeInBytes
        )
    );
}

#if OPTIX_VERSION >= 70200
void denoiserComputeAverageColor(
       pyoptix::Denoiser   denoiser,
       uintptr_t stream,
       const OptixImage2D* inputImage,
       CUdeviceptr         outputAverageColor,
       CUdeviceptr         scratch,
       size_t              scratchSizeInBytes
    )
{
    PYOPTIX_CHECK(
        optixDenoiserComputeAverageColor(
            denoiser.denoiser,
            reinterpret_cast<CUstream>( stream ),
            inputImage,
            outputAverageColor,
            scratch,
            scratchSizeInBytes
        )
    );
}
#endif

void denoiserInvokeTiled(
    pyoptix::Denoiser              denoiser,
    uintptr_t                      stream,
    const OptixDenoiserParams*     params,
    CUdeviceptr                    denoiserState,
    size_t                         denoiserStateSizeInBytes,
    const OptixDenoiserGuideLayer* guideLayer,
    const nb::list&                layers,  
    CUdeviceptr                    scratch,
    size_t                         scratchSizeInBytes,
    unsigned int                   overlapWindowSizeInPixels,
    unsigned int                   tileWidth,
    unsigned int                   tileHeight 
    )
{
    auto layers_vec = nb::cast<std::vector<OptixDenoiserLayer> >(layers);
    PYOPTIX_CHECK(
        optixUtilDenoiserInvokeTiled(
            denoiser.denoiser,
            reinterpret_cast<CUstream>( stream ),
            params,
            denoiserState,
            denoiserStateSizeInBytes,
            guideLayer,
            layers_vec.data(),
            layers_vec.size(),
            scratch,
            scratchSizeInBytes,
            overlapWindowSizeInPixels,
            tileWidth,
            tileHeight 
        )
    );
}

//------------------------------------------------------------------------------
//
// optix util wrappers
//
//------------------------------------------------------------------------------
namespace util
{

void accumulateStackSizes(
        pyoptix::ProgramGroup programGroup,
        pyoptix::StackSizes&  stackSizes
        IF_OPTIX77( COMMA pyoptix::Pipeline pipeline )
        )
{
    PYOPTIX_CHECK(
        optixUtilAccumulateStackSizes( programGroup.programGroup, 
                                       &stackSizes.ss
                                       IF_OPTIX77( COMMA pipeline.pipeline )
          )
    );
    
}

nb::tuple computeStackSizes(
        const pyoptix::StackSizes& stackSizes,
        unsigned int           maxTraceDepth,
        unsigned int           maxCCDepth,
        unsigned int           maxDCDepth
        )
{
    uint32_t directCallableStackSizeFromTraversal;
    uint32_t directCallableStackSizeFromState;
    uint32_t continuationStackSize;

    PYOPTIX_CHECK(
        optixUtilComputeStackSizes(
            &stackSizes.ss,
            maxTraceDepth,
            maxCCDepth,
            maxDCDepth,
            &directCallableStackSizeFromTraversal,
            &directCallableStackSizeFromState,
            &continuationStackSize
            )
        );

    return nb::make_tuple(
        directCallableStackSizeFromTraversal,
        directCallableStackSizeFromState,
        continuationStackSize 
        );
}

nb::tuple computeStackSizesDCSplit(
        const pyoptix::StackSizes& stackSizes,
        unsigned int           dssDCFromTraversal,
        unsigned int           dssDCFromState,
        unsigned int           maxTraceDepth,
        unsigned int           maxCCDepth,
        unsigned int           maxDCDepthFromTraversal,
        unsigned int           maxDCDepthFromState
        )
{
    unsigned int directCallableStackSizeFromTraversal;
    unsigned int directCallableStackSizeFromState;
    unsigned int continuationStackSize;

    PYOPTIX_CHECK(
        optixUtilComputeStackSizesDCSplit(
            &stackSizes.ss,
            dssDCFromTraversal,
            dssDCFromState,
            maxTraceDepth,
            maxCCDepth,
            maxDCDepthFromTraversal,
            maxDCDepthFromState,
            &directCallableStackSizeFromTraversal,
            &directCallableStackSizeFromState,
            &continuationStackSize
            )
        );

    return nb::make_tuple(
        directCallableStackSizeFromTraversal,
        directCallableStackSizeFromState,
        continuationStackSize
        );
}


nb::tuple computeStackSizesCssCCTree(
        const pyoptix::StackSizes& stackSizes,
        unsigned int           cssCCTree,
        unsigned int           maxTraceDepth,
        unsigned int           maxDCDepth
        )
{
    unsigned int directCallableStackSizeFromTraversal;
    unsigned int directCallableStackSizeFromState;
    unsigned int continuationStackSize;

    PYOPTIX_CHECK(
        optixUtilComputeStackSizesCssCCTree(
            &stackSizes.ss,
            cssCCTree,
            maxTraceDepth,
            maxDCDepth,
            &directCallableStackSizeFromTraversal,
            &directCallableStackSizeFromState,
            &continuationStackSize
            )
        );

    return nb::make_tuple(
        directCallableStackSizeFromTraversal,
        directCallableStackSizeFromState,
        continuationStackSize
        );
}


nb::tuple computeStackSizesSimplePathTracer(
        pyoptix::ProgramGroup        programGroupRG,
        pyoptix::ProgramGroup        programGroupMS1,
        nb::list                     programGroupCH1,
        pyoptix::ProgramGroup        programGroupMS2,
        nb::list                     programGroupCH2 
        IF_OPTIX77( COMMA pyoptix::Pipeline pipeline )
        )
{
    unsigned int directCallableStackSizeFromTraversal;
    unsigned int directCallableStackSizeFromState;
    unsigned int continuationStackSize;

    auto ch1_py = nb::cast<std::vector<pyoptix::ProgramGroup> >(programGroupCH1);
    auto ch2_py = nb::cast<std::vector<pyoptix::ProgramGroup> >(programGroupCH2);
    std::vector<OptixProgramGroup> ch1;
    std::vector<OptixProgramGroup> ch2;
    for( auto& pypg : ch1_py )
        ch1.push_back( pypg.programGroup );
    for( auto pypg : ch2_py )
        ch2.push_back( pypg.programGroup );

    PYOPTIX_CHECK(
        optixUtilComputeStackSizesSimplePathTracer(
            programGroupRG.programGroup,
            programGroupMS1.programGroup,
            ch1.data(),
            ch1.size(),
            programGroupMS2.programGroup,
            ch2.data(),
            ch2.size(),
            &directCallableStackSizeFromTraversal,
            &directCallableStackSizeFromState,
            &continuationStackSize
            IF_OPTIX77( COMMA pipeline.pipeline )
            )
        );

    return nb::make_tuple(
        directCallableStackSizeFromTraversal,
        directCallableStackSizeFromState,
        continuationStackSize
        );
}


} // end namespace util


//------------------------------------------------------------------------------
//
// optix API additions for python bindings 
//
//------------------------------------------------------------------------------

nb::bytes getDeviceRepresentation( nb::object obj )
{
    if( nb::isinstance<pyoptix::MatrixMotionTransform>( obj ) )
    {
        const pyoptix::MatrixMotionTransform& xform = nb::cast<pyoptix::MatrixMotionTransform>(obj);
        return xform.getBytes(); 
    }
    /*
    else if( nb::isinstance<pyoptix::SRTMotionTransform>( obj ) )
    {
    }
    */
    else if( nb::isinstance<pyoptix::StaticTransform>( obj ) )
    {
    }
    else if( nb::isinstance<nb::list>( obj ) )
    {
        const nb::list& obj_list = nb::cast<nb::list>(obj);
        if( obj_list.size() == 0 )
            throw std::runtime_error( "Invalid input: Empty list" );

        auto first_elem = obj_list[0];
        if( nb::isinstance<pyoptix::Instance>( first_elem ) )
        {
            std::vector<OptixInstance> instances;
            instances.reserve( obj_list.size() );
            for( auto list_elem : obj_list )
            {
                if( !nb::isinstance<pyoptix::Instance>( list_elem ) )
                    throw std::runtime_error( "Input list contains mixed object types" );

                auto instance = nb::cast<pyoptix::Instance>(list_elem);
                instances.push_back( instance.instance );
            }
            return makeBytes( instances );
        }
        else
        {
            throw std::runtime_error( "Input list contains unsupported object type" );
        }
    }
    return nb::bytes( "" );

}


} // end namespace pyoptix


namespace nanobind { namespace detail {

// Accepts what pybind11's bool caster accepted: True and False, None (as False), and
// numbers.
template <> struct type_caster<pyoptix::LooseBool>
{
    NB_TYPE_CASTER( pyoptix::LooseBool, const_name( "bool" ) )

    bool from_python( handle src, uint32_t, cleanup_list* ) noexcept
    {
        if( src.is_none() )
        {
            value.value = false;
            return true;
        }
        if( !PyBool_Check( src.ptr() ) && !PyNumber_Check( src.ptr() ) )
            return false;

        const int truth = PyObject_IsTrue( src.ptr() );
        if( truth < 0 )
        {
            PyErr_Clear();
            return false;
        }
        value.value = truth != 0;
        return true;
    }

    static handle from_cpp( const pyoptix::LooseBool& src, rv_policy, cleanup_list* ) noexcept
    {
        return src.value ? true_ref() : false_ref();
    }
};

// Accepts str (as UTF-8) and bytes (the raw bytes), like pybind11's std::string caster.
template <> struct type_caster<pyoptix::StrOrBytes>
{
    NB_TYPE_CASTER( pyoptix::StrOrBytes, const_name( "str | bytes" ) )

    bool from_python( handle src, uint32_t, cleanup_list* ) noexcept
    {
        const char* data = nullptr;
        Py_ssize_t  size = 0;

        if( PyBytes_Check( src.ptr() ) )
        {
            char* bytes = nullptr;
            if( PyBytes_AsStringAndSize( src.ptr(), &bytes, &size ) != 0 )
            {
                PyErr_Clear();
                return false;
            }
            data = bytes;
        }
        else if( PyUnicode_Check( src.ptr() ) )
        {
            data = PyUnicode_AsUTF8AndSize( src.ptr(), &size );
            if( !data )
            {
                PyErr_Clear();
                return false;
            }
        }
        else
        {
            return false;
        }

        value.assign( data, static_cast<size_t>( size ) );
        return true;
    }

    static handle from_cpp( const pyoptix::StrOrBytes& src, rv_policy, cleanup_list* ) noexcept
    {
        return PyUnicode_FromStringAndSize( src.data(), static_cast<Py_ssize_t>( src.size() ) );
    }
};

} } // end namespace nanobind::detail


NB_MODULE( _optix, m )
{
    m.doc() = R"pbdoc(
        OptiX API
        -----------------------

        .. currentmodule:: optix

        .. autosummary::
           :toctree: _generate

    )pbdoc";

    cudaFree(0);  // Init CUDA runtime
    pyoptix::init();
    
    //---------------------------------------------------------------------------
    //
    // Module Methods
    //
    //---------------------------------------------------------------------------
    m.def( "version", &pyoptix::version);
    m.def( "deviceContextCreate", &pyoptix::deviceContextCreate);
    m.def( "getErrorName", &pyoptix::getErrorName );
    m.def( "getErrorString", &pyoptix::getErrorString );
    m.def( "launch", &pyoptix::launch );
    m.def( "sbtRecordPackHeader", &pyoptix::sbtRecordPackHeader );
    m.def( "sbtRecordGetHeader", &pyoptix::sbtRecordGetHeader );
    m.def( "convertPointerToTraversableHandle", &pyoptix::convertPointerToTraversableHandle );
    m.def( "getDeviceRepresentation", &pyoptix::getDeviceRepresentation );


    //--------------------------------------------------------------------------
    //
    // Structs for interfacing with CUDA
    //
    //--------------------------------------------------------------------------
    auto m_util = m.def_submodule( "util", nullptr /*TODO: docstring*/ );
    m_util.def( "accumulateStackSizes", &pyoptix::util::accumulateStackSizes );
    m_util.def( "computeStackSizes", &pyoptix::util::computeStackSizes );
    m_util.def( "computeStackSizesDCSplit", &pyoptix::util::computeStackSizesDCSplit );
    m_util.def( "computeStackSizesCssCCTree", &pyoptix::util::computeStackSizesCssCCTree );
    m_util.def( "computeStackSizesSimplePathTracer", &pyoptix::util::computeStackSizesSimplePathTracer );


    //--------------------------------------------------------------------------
    //
    // defines
    //
    //--------------------------------------------------------------------------

    m.attr( "SBT_RECORD_HEADER_SIZE"             ) = OPTIX_SBT_RECORD_HEADER_SIZE;
    m.attr( "SBT_RECORD_ALIGNMENT"               ) = OPTIX_SBT_RECORD_ALIGNMENT;
    m.attr( "ACCEL_BUFFER_BYTE_ALIGNMENT"        ) = OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT;
    m.attr( "INSTANCE_BYTE_ALIGNMENT"            ) = OPTIX_INSTANCE_BYTE_ALIGNMENT;
    m.attr( "AABB_BUFFER_BYTE_ALIGNMENT"         ) = OPTIX_AABB_BUFFER_BYTE_ALIGNMENT;
    m.attr( "GEOMETRY_TRANSFORM_BYTE_ALIGNMENT"  ) = OPTIX_GEOMETRY_TRANSFORM_BYTE_ALIGNMENT;
    m.attr( "TRANSFORM_BYTE_ALIGNMENT"           ) = OPTIX_TRANSFORM_BYTE_ALIGNMENT;
    m.attr( "COMPILE_DEFAULT_MAX_REGISTER_COUNT" ) = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;


    //--------------------------------------------------------------------------
    //
    // Enumerations
    //
    //--------------------------------------------------------------------------

    nb::enum_<OptixResult>(m, "Result", nb::is_arithmetic())
        .value( "SUCCESS", OPTIX_SUCCESS )
        .value( "ERROR_INVALID_VALUE", OPTIX_ERROR_INVALID_VALUE )
        .value( "ERROR_HOST_OUT_OF_MEMORY", OPTIX_ERROR_HOST_OUT_OF_MEMORY )
        .value( "ERROR_INVALID_OPERATION", OPTIX_ERROR_INVALID_OPERATION )
        .value( "ERROR_FILE_IO_ERROR", OPTIX_ERROR_FILE_IO_ERROR )
        .value( "ERROR_INVALID_FILE_FORMAT", OPTIX_ERROR_INVALID_FILE_FORMAT )
        .value( "ERROR_DISK_CACHE_INVALID_PATH", OPTIX_ERROR_DISK_CACHE_INVALID_PATH )
        .value( "ERROR_DISK_CACHE_PERMISSION_ERROR", OPTIX_ERROR_DISK_CACHE_PERMISSION_ERROR )
        .value( "ERROR_DISK_CACHE_DATABASE_ERROR", OPTIX_ERROR_DISK_CACHE_DATABASE_ERROR )
        .value( "ERROR_DISK_CACHE_INVALID_DATA", OPTIX_ERROR_DISK_CACHE_INVALID_DATA )
        .value( "ERROR_LAUNCH_FAILURE", OPTIX_ERROR_LAUNCH_FAILURE )
        .value( "ERROR_INVALID_DEVICE_CONTEXT", OPTIX_ERROR_INVALID_DEVICE_CONTEXT )
        .value( "ERROR_CUDA_NOT_INITIALIZED", OPTIX_ERROR_CUDA_NOT_INITIALIZED )
#if OPTIX_VERSION >= 70200
        .value( "ERROR_VALIDATION_FAILURE", OPTIX_ERROR_VALIDATION_FAILURE )
#endif
#if OPTIX_VERSION >= 70700
        .value( "ERROR_INVALID_INPUT", OPTIX_ERROR_INVALID_INPUT )
#else
        .value( "ERROR_INVALID_PTX", OPTIX_ERROR_INVALID_PTX )
#endif
        .value( "ERROR_INVALID_LAUNCH_PARAMETER", OPTIX_ERROR_INVALID_LAUNCH_PARAMETER )
        .value( "ERROR_INVALID_PAYLOAD_ACCESS", OPTIX_ERROR_INVALID_PAYLOAD_ACCESS )
        .value( "ERROR_INVALID_ATTRIBUTE_ACCESS", OPTIX_ERROR_INVALID_ATTRIBUTE_ACCESS )
        .value( "ERROR_INVALID_FUNCTION_USE", OPTIX_ERROR_INVALID_FUNCTION_USE )
        .value( "ERROR_INVALID_FUNCTION_ARGUMENTS", OPTIX_ERROR_INVALID_FUNCTION_ARGUMENTS )
        .value( "ERROR_PIPELINE_OUT_OF_CONSTANT_MEMORY", OPTIX_ERROR_PIPELINE_OUT_OF_CONSTANT_MEMORY )
        .value( "ERROR_PIPELINE_LINK_ERROR", OPTIX_ERROR_PIPELINE_LINK_ERROR )
        .value( "ERROR_INTERNAL_COMPILER_ERROR", OPTIX_ERROR_INTERNAL_COMPILER_ERROR )
        .value( "ERROR_DENOISER_MODEL_NOT_SET", OPTIX_ERROR_DENOISER_MODEL_NOT_SET )
        .value( "ERROR_DENOISER_NOT_INITIALIZED", OPTIX_ERROR_DENOISER_NOT_INITIALIZED )
#if OPTIX_VERSION >= 70600
        .value( "ERROR_NOT_COMPATIBLE", OPTIX_ERROR_NOT_COMPATIBLE )
#else
        .value( "ERROR_ACCEL_NOT_COMPATIBLE", OPTIX_ERROR_ACCEL_NOT_COMPATIBLE )
#endif
        .value( "ERROR_NOT_SUPPORTED", OPTIX_ERROR_NOT_SUPPORTED )
        .value( "ERROR_UNSUPPORTED_ABI_VERSION", OPTIX_ERROR_UNSUPPORTED_ABI_VERSION )
        .value( "ERROR_FUNCTION_TABLE_SIZE_MISMATCH", OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH )
        .value( "ERROR_INVALID_ENTRY_FUNCTION_OPTIONS", OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS )
        .value( "ERROR_LIBRARY_NOT_FOUND", OPTIX_ERROR_LIBRARY_NOT_FOUND )
        .value( "ERROR_ENTRY_SYMBOL_NOT_FOUND", OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND )
#if OPTIX_VERSION >= 70200
        .value( "ERROR_LIBRARY_UNLOAD_FAILURE", OPTIX_ERROR_LIBRARY_UNLOAD_FAILURE )
#endif
        .value( "ERROR_CUDA_ERROR", OPTIX_ERROR_CUDA_ERROR )
        .value( "ERROR_INTERNAL_ERROR", OPTIX_ERROR_INTERNAL_ERROR )
        .value( "ERROR_UNKNOWN", OPTIX_ERROR_UNKNOWN )
        .export_values();

    nb::enum_<OptixDeviceProperty>(m, "DeviceProperty", nb::is_arithmetic())
        .value( "DEVICE_PROPERTY_LIMIT_MAX_TRACE_DEPTH", OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRACE_DEPTH )
        .value( "DEVICE_PROPERTY_LIMIT_MAX_TRAVERSABLE_GRAPH_DEPTH", OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRAVERSABLE_GRAPH_DEPTH )
        .value( "DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS", OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS )
        .value( "DEVICE_PROPERTY_LIMIT_MAX_INSTANCES_PER_IAS", OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCES_PER_IAS )
        .value( "DEVICE_PROPERTY_RTCORE_VERSION", OPTIX_DEVICE_PROPERTY_RTCORE_VERSION )
        .value( "DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID", OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID )
        .value( "DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK", OPTIX_DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK )
        .value( "DEVICE_PROPERTY_LIMIT_MAX_SBT_RECORDS_PER_GAS", OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_RECORDS_PER_GAS )
        .value( "DEVICE_PROPERTY_LIMIT_MAX_SBT_OFFSET", OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_OFFSET )
        .export_values();

#if OPTIX_VERSION >= 70200
    nb::enum_<OptixDeviceContextValidationMode>(m, "DeviceContextValidationMode", nb::is_arithmetic())
        .value( "DEVICE_CONTEXT_VALIDATION_MODE_OFF", OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF )
        .value( "DEVICE_CONTEXT_VALIDATION_MODE_ALL", OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL )
        .export_values();
#endif

    nb::enum_<OptixGeometryFlags>(m, "GeometryFlags", nb::is_arithmetic())
        .value( "GEOMETRY_FLAG_NONE", OPTIX_GEOMETRY_FLAG_NONE )
        .value( "GEOMETRY_FLAG_DISABLE_ANYHIT", OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT )
        .value( "GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL", OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL )
        .export_values();

    nb::enum_<OptixHitKind>(m, "HitKind", nb::is_arithmetic())
        .value( "HIT_KIND_TRIANGLE_FRONT_FACE", OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE )
        .value( "HIT_KIND_TRIANGLE_BACK_FACE", OPTIX_HIT_KIND_TRIANGLE_BACK_FACE )
        .export_values();

    nb::enum_<OptixIndicesFormat>(m, "IndicesFormat", nb::is_arithmetic())
        IF_OPTIX71(
        .value( "INDICES_FORMAT_NONE", OPTIX_INDICES_FORMAT_NONE )
        )
        .value( "INDICES_FORMAT_UNSIGNED_SHORT3", OPTIX_INDICES_FORMAT_UNSIGNED_SHORT3 )
        .value( "INDICES_FORMAT_UNSIGNED_INT3", OPTIX_INDICES_FORMAT_UNSIGNED_INT3 )
        .export_values();

    nb::enum_<OptixVertexFormat>(m, "VertexFormat", nb::is_arithmetic())
        IF_OPTIX71(
        .value( "VERTEX_FORMAT_NONE", OPTIX_VERTEX_FORMAT_NONE )
        )
        .value( "VERTEX_FORMAT_FLOAT3", OPTIX_VERTEX_FORMAT_FLOAT3 )
        .value( "VERTEX_FORMAT_FLOAT2", OPTIX_VERTEX_FORMAT_FLOAT2 )
        .value( "VERTEX_FORMAT_HALF3", OPTIX_VERTEX_FORMAT_HALF3 )
        .value( "VERTEX_FORMAT_HALF2", OPTIX_VERTEX_FORMAT_HALF2 )
        .value( "VERTEX_FORMAT_SNORM16_3", OPTIX_VERTEX_FORMAT_SNORM16_3 )
        .value( "VERTEX_FORMAT_SNORM16_2", OPTIX_VERTEX_FORMAT_SNORM16_2 )
        .export_values();

#if OPTIX_VERSION >= 70100
    nb::enum_<OptixTransformFormat>(m, "TransformFormat", nb::is_arithmetic())
        .value( "TRANSFORM_FORMAT_NONE", OPTIX_TRANSFORM_FORMAT_NONE )
        .value( "TRANSFORM_FORMAT_MATRIX_FLOAT12", OPTIX_TRANSFORM_FORMAT_MATRIX_FLOAT12 )
        .export_values();

    nb::enum_<OptixPrimitiveType>(m, "PrimitiveType", nb::is_arithmetic())
        .value( "PRIMITIVE_TYPE_CUSTOM", OPTIX_PRIMITIVE_TYPE_CUSTOM )
        .value( "PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE", OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE )
        .value( "PRIMITIVE_TYPE_ROUND_CUBIC_BSPLINE", OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BSPLINE )
        .value( "PRIMITIVE_TYPE_ROUND_LINEAR", OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR )
        .value( "PRIMITIVE_TYPE_TRIANGLE", OPTIX_PRIMITIVE_TYPE_TRIANGLE )
        .export_values();

    nb::enum_<OptixPrimitiveTypeFlags>(m, "PrimitiveTypeFlags", nb::is_arithmetic() )
        .value( "PRIMITIVE_TYPE_FLAGS_CUSTOM", OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM )
        .value( "PRIMITIVE_TYPE_FLAGS_ROUND_QUADRATIC_BSPLINE", OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_QUADRATIC_BSPLINE )
        .value( "PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BSPLINE", OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BSPLINE )
        .value( "PRIMITIVE_TYPE_FLAGS_ROUND_LINEAR", OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_LINEAR )
        .value( "PRIMITIVE_TYPE_FLAGS_TRIANGLE", OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE )
        .export_values();
    // Earlier releases exposed this enum under a misspelled name; keep it working.
    m.attr( "PmitiveTypeFlags" ) = m.attr( "PrimitiveTypeFlags" );
#endif

    nb::enum_<OptixBuildInputType>(m, "BuildInputType", nb::is_arithmetic())
        .value( "BUILD_INPUT_TYPE_TRIANGLES", OPTIX_BUILD_INPUT_TYPE_TRIANGLES )
        .value( "BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES", OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES )
        .value( "BUILD_INPUT_TYPE_INSTANCES", OPTIX_BUILD_INPUT_TYPE_INSTANCES )
        .value( "BUILD_INPUT_TYPE_INSTANCE_POINTERS", OPTIX_BUILD_INPUT_TYPE_INSTANCE_POINTERS )
        IF_OPTIX71(
        .value( "BUILD_INPUT_TYPE_CURVES", OPTIX_BUILD_INPUT_TYPE_CURVES )
        )
        .export_values();

    nb::enum_<OptixInstanceFlags>(m, "InstanceFlags", nb::is_arithmetic())
        .value( "INSTANCE_FLAG_NONE", OPTIX_INSTANCE_FLAG_NONE )
        .value( "INSTANCE_FLAG_DISABLE_TRIANGLE_FACE_CULLING", OPTIX_INSTANCE_FLAG_DISABLE_TRIANGLE_FACE_CULLING )
        .value( "INSTANCE_FLAG_FLIP_TRIANGLE_FACING", OPTIX_INSTANCE_FLAG_FLIP_TRIANGLE_FACING )
        .value( "INSTANCE_FLAG_DISABLE_ANYHIT", OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT )
        .value( "INSTANCE_FLAG_ENFORCE_ANYHIT", OPTIX_INSTANCE_FLAG_ENFORCE_ANYHIT )
#if OPTIX_VERSION < 70400
        .value( "INSTANCE_FLAG_DISABLE_TRANSFORM", OPTIX_INSTANCE_FLAG_DISABLE_TRANSFORM )
#endif
        .export_values();

    nb::enum_<OptixBuildFlags>(m, "BuildFlags", nb::is_arithmetic())
        .value( "BUILD_FLAG_NONE", OPTIX_BUILD_FLAG_NONE )
        .value( "BUILD_FLAG_ALLOW_UPDATE", OPTIX_BUILD_FLAG_ALLOW_UPDATE )
        .value( "BUILD_FLAG_ALLOW_COMPACTION", OPTIX_BUILD_FLAG_ALLOW_COMPACTION )
        .value( "BUILD_FLAG_PREFER_FAST_TRACE", OPTIX_BUILD_FLAG_PREFER_FAST_TRACE )
        .value( "BUILD_FLAG_PREFER_FAST_BUILD", OPTIX_BUILD_FLAG_PREFER_FAST_BUILD )
        .value( "BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS", OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS )
        .export_values();

    nb::enum_<OptixBuildOperation>(m, "BuildOperation", nb::is_arithmetic())
        .value( "BUILD_OPERATION_BUILD", OPTIX_BUILD_OPERATION_BUILD )
        .value( "BUILD_OPERATION_UPDATE", OPTIX_BUILD_OPERATION_UPDATE )
        .export_values();

    nb::enum_<OptixMotionFlags>(m, "MotionFlags", nb::is_arithmetic())
        .value( "MOTION_FLAG_NONE", OPTIX_MOTION_FLAG_NONE )
        .value( "MOTION_FLAG_START_VANISH", OPTIX_MOTION_FLAG_START_VANISH )
        .value( "MOTION_FLAG_END_VANISH", OPTIX_MOTION_FLAG_END_VANISH )
        .export_values();

    nb::enum_<OptixAccelPropertyType>(m, "AccelPropertyType", nb::is_arithmetic())
        .value( "PROPERTY_TYPE_COMPACTED_SIZE", OPTIX_PROPERTY_TYPE_COMPACTED_SIZE )
        .value( "PROPERTY_TYPE_AABBS", OPTIX_PROPERTY_TYPE_AABBS )
        .export_values();

    nb::enum_<OptixTraversableType>(m, "TraversableType", nb::is_arithmetic())
        .value( "TRAVERSABLE_TYPE_STATIC_TRANSFORM", OPTIX_TRAVERSABLE_TYPE_STATIC_TRANSFORM )
        .value( "TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM", OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM )
        .value( "TRAVERSABLE_TYPE_SRT_MOTION_TRANSFORM", OPTIX_TRAVERSABLE_TYPE_SRT_MOTION_TRANSFORM )
        .export_values();

    nb::enum_<OptixPixelFormat>(m, "PixelFormat", nb::is_arithmetic())
        .value( "PIXEL_FORMAT_HALF3", OPTIX_PIXEL_FORMAT_HALF3 )
        .value( "PIXEL_FORMAT_HALF4", OPTIX_PIXEL_FORMAT_HALF4 )
        .value( "PIXEL_FORMAT_FLOAT3", OPTIX_PIXEL_FORMAT_FLOAT3 )
        .value( "PIXEL_FORMAT_FLOAT4", OPTIX_PIXEL_FORMAT_FLOAT4 )
        .value( "PIXEL_FORMAT_UCHAR3", OPTIX_PIXEL_FORMAT_UCHAR3 )
        .value( "PIXEL_FORMAT_UCHAR4", OPTIX_PIXEL_FORMAT_UCHAR4 )
        .export_values();

    nb::enum_<OptixDenoiserModelKind>(m, "DenoiserModelKind", nb::is_arithmetic())
#if OPTIX_VERSION < 70300
        .value( "DENOISER_MODEL_KIND_USER", OPTIX_DENOISER_MODEL_KIND_USER )
#endif
        .value( "DENOISER_MODEL_KIND_LDR", OPTIX_DENOISER_MODEL_KIND_LDR )
        .value( "DENOISER_MODEL_KIND_HDR", OPTIX_DENOISER_MODEL_KIND_HDR )
        .value( "DENOISER_MODEL_KIND_AOV", OPTIX_DENOISER_MODEL_KIND_AOV )
        IF_OPTIX73( .value( "DENOISER_MODEL_KIND_TEMPORAL", OPTIX_DENOISER_MODEL_KIND_AOV ) )
        IF_OPTIX74( .value( "DENOISER_MODEL_KIND_TEMPORAL_AOV", OPTIX_DENOISER_MODEL_KIND_AOV ) )
        .export_values();

    nb::enum_<OptixRayFlags>(m, "RayFlags", nb::is_arithmetic())
        .value( "RAY_FLAG_NONE", OPTIX_RAY_FLAG_NONE )
        .value( "RAY_FLAG_DISABLE_ANYHIT", OPTIX_RAY_FLAG_DISABLE_ANYHIT )
        .value( "RAY_FLAG_ENFORCE_ANYHIT", OPTIX_RAY_FLAG_ENFORCE_ANYHIT )
        .value( "RAY_FLAG_TERMINATE_ON_FIRST_HIT", OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT )
        .value( "RAY_FLAG_DISABLE_CLOSESTHIT", OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT )
        .value( "RAY_FLAG_CULL_BACK_FACING_TRIANGLES", OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES )
        .value( "RAY_FLAG_CULL_FRONT_FACING_TRIANGLES", OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES )
        .value( "RAY_FLAG_CULL_DISABLED_ANYHIT", OPTIX_RAY_FLAG_CULL_DISABLED_ANYHIT )
        .value( "RAY_FLAG_CULL_ENFORCED_ANYHIT", OPTIX_RAY_FLAG_CULL_ENFORCED_ANYHIT )
        .export_values();

    nb::enum_<OptixTransformType>(m, "TransformType", nb::is_arithmetic())
        .value( "TRANSFORM_TYPE_NONE", OPTIX_TRANSFORM_TYPE_NONE )
        .value( "TRANSFORM_TYPE_STATIC_TRANSFORM", OPTIX_TRANSFORM_TYPE_STATIC_TRANSFORM )
        .value( "TRANSFORM_TYPE_MATRIX_MOTION_TRANSFORM", OPTIX_TRANSFORM_TYPE_MATRIX_MOTION_TRANSFORM )
        .value( "TRANSFORM_TYPE_SRT_MOTION_TRANSFORM", OPTIX_TRANSFORM_TYPE_SRT_MOTION_TRANSFORM )
        .value( "TRANSFORM_TYPE_INSTANCE", OPTIX_TRANSFORM_TYPE_INSTANCE )
        .export_values();

    nb::enum_<OptixTraversableGraphFlags>(m, "TraversableGraphFlags", nb::is_arithmetic())
        .value( "TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY", OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY )
        .value( "TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS", OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS )
        .value( "TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING", OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING )
        .export_values();

    nb::enum_<OptixCompileOptimizationLevel>(m, "CompileOptimizationLevel", nb::is_arithmetic())
        .value( "COMPILE_OPTIMIZATION_DEFAULT", OPTIX_COMPILE_OPTIMIZATION_DEFAULT )
        .value( "COMPILE_OPTIMIZATION_LEVEL_0", OPTIX_COMPILE_OPTIMIZATION_LEVEL_0 )
        .value( "COMPILE_OPTIMIZATION_LEVEL_1", OPTIX_COMPILE_OPTIMIZATION_LEVEL_1 )
        .value( "COMPILE_OPTIMIZATION_LEVEL_2", OPTIX_COMPILE_OPTIMIZATION_LEVEL_2 )
        .value( "COMPILE_OPTIMIZATION_LEVEL_3", OPTIX_COMPILE_OPTIMIZATION_LEVEL_3 )
        .export_values();

    nb::enum_<OptixCompileDebugLevel>(m, "CompileDebugLevel", nb::is_arithmetic())
        IF_OPTIX71(
        .value( "COMPILE_DEBUG_LEVEL_DEFAULT",  OPTIX_COMPILE_DEBUG_LEVEL_DEFAULT  )
        )
        .value( "COMPILE_DEBUG_LEVEL_NONE",     OPTIX_COMPILE_DEBUG_LEVEL_NONE     )
#if OPTIX_VERSION < 70400
        .value( "COMPILE_DEBUG_LEVEL_LINEINFO", OPTIX_COMPILE_DEBUG_LEVEL_LINEINFO )
        .value( "COMPILE_DEBUG_LEVEL_FULL",     OPTIX_COMPILE_DEBUG_LEVEL_FULL     )
#else
        .value( "COMPILE_DEBUG_LEVEL_MINIMAL",  OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL  )
        .value( "COMPILE_DEBUG_LEVEL_MODERATE", OPTIX_COMPILE_DEBUG_LEVEL_MODERATE )
        .value( "COMPILE_DEBUG_LEVEL_FULL",     OPTIX_COMPILE_DEBUG_LEVEL_FULL     )
#endif
        .export_values();


#if OPTIX_VERSION >= 70400
    nb::enum_<OptixPayloadTypeID>(m, "PayloadTypeID", nb::is_arithmetic())
        .value( "PAYLOAD_TYPE_DEFAULT", OPTIX_PAYLOAD_TYPE_DEFAULT )
        .value( "PAYLOAD_TYPE_ID_0", OPTIX_PAYLOAD_TYPE_ID_0 )
        .value( "PAYLOAD_TYPE_ID_1", OPTIX_PAYLOAD_TYPE_ID_1 )
        .value( "PAYLOAD_TYPE_ID_2", OPTIX_PAYLOAD_TYPE_ID_2 )
        .value( "PAYLOAD_TYPE_ID_3", OPTIX_PAYLOAD_TYPE_ID_3 )
        .value( "PAYLOAD_TYPE_ID_4", OPTIX_PAYLOAD_TYPE_ID_4 )
        .value( "PAYLOAD_TYPE_ID_5", OPTIX_PAYLOAD_TYPE_ID_5 )
        .value( "PAYLOAD_TYPE_ID_6", OPTIX_PAYLOAD_TYPE_ID_6 )
        .value( "PAYLOAD_TYPE_ID_7", OPTIX_PAYLOAD_TYPE_ID_7 )
        .export_values();

    nb::enum_<OptixPayloadSemantics>(m, "PayloadSemantics", nb::is_arithmetic())
        .value( "PAYLOAD_SEMANTICS_TRACE_CALLER_NONE", OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_NONE )
        .value( "PAYLOAD_SEMANTICS_TRACE_CALLER_READ", OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ )
        .value( "PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE", OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE )
        .value( "PAYLOAD_SEMANTICS_TRACE_CALLER_READ_WRITE", OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ_WRITE )

        .value( "PAYLOAD_SEMANTICS_CH_NONE", OPTIX_PAYLOAD_SEMANTICS_CH_NONE )
        .value( "PAYLOAD_SEMANTICS_CH_READ", OPTIX_PAYLOAD_SEMANTICS_CH_READ )
        .value( "PAYLOAD_SEMANTICS_CH_WRITE", OPTIX_PAYLOAD_SEMANTICS_CH_WRITE )
        .value( "PAYLOAD_SEMANTICS_CH_READ_WRITE", OPTIX_PAYLOAD_SEMANTICS_CH_READ_WRITE )

        .value( "PAYLOAD_SEMANTICS_MS_NONE", OPTIX_PAYLOAD_SEMANTICS_MS_NONE )
        .value( "PAYLOAD_SEMANTICS_MS_READ", OPTIX_PAYLOAD_SEMANTICS_MS_READ )
        .value( "PAYLOAD_SEMANTICS_MS_WRITE", OPTIX_PAYLOAD_SEMANTICS_MS_WRITE )
        .value( "PAYLOAD_SEMANTICS_MS_READ_WRITE", OPTIX_PAYLOAD_SEMANTICS_MS_WRITE )

        .value( "PAYLOAD_SEMANTICS_AH_NONE", OPTIX_PAYLOAD_SEMANTICS_AH_NONE )
        .value( "PAYLOAD_SEMANTICS_AH_READ", OPTIX_PAYLOAD_SEMANTICS_AH_READ )
        .value( "PAYLOAD_SEMANTICS_AH_WRITE", OPTIX_PAYLOAD_SEMANTICS_AH_WRITE )
        .value( "PAYLOAD_SEMANTICS_AH_READ_WRITE", OPTIX_PAYLOAD_SEMANTICS_AH_READ_WRITE )

        .value( "PAYLOAD_SEMANTICS_IS_NONE", OPTIX_PAYLOAD_SEMANTICS_IS_NONE )
        .value( "PAYLOAD_SEMANTICS_IS_READ", OPTIX_PAYLOAD_SEMANTICS_IS_READ )
        .value( "PAYLOAD_SEMANTICS_IS_WRITE", OPTIX_PAYLOAD_SEMANTICS_IS_WRITE )
        .value( "PAYLOAD_SEMANTICS_IS_READ_WRITE", OPTIX_PAYLOAD_SEMANTICS_IS_READ_WRITE )
        .export_values();
#endif //OPTIX_VERSION >= 70400


    nb::enum_<OptixProgramGroupKind>(m, "ProgramGroupKind", nb::is_arithmetic())
        .value( "PROGRAM_GROUP_KIND_RAYGEN", OPTIX_PROGRAM_GROUP_KIND_RAYGEN )
        .value( "PROGRAM_GROUP_KIND_MISS", OPTIX_PROGRAM_GROUP_KIND_MISS )
        .value( "PROGRAM_GROUP_KIND_EXCEPTION", OPTIX_PROGRAM_GROUP_KIND_EXCEPTION )
        .value( "PROGRAM_GROUP_KIND_HITGROUP", OPTIX_PROGRAM_GROUP_KIND_HITGROUP )
        .value( "PROGRAM_GROUP_KIND_CALLABLES", OPTIX_PROGRAM_GROUP_KIND_CALLABLES )
        .export_values();

    nb::enum_<OptixProgramGroupFlags>(m, "ProgramGroupFlags", nb::is_arithmetic())
        .value( "PROGRAM_GROUP_FLAGS_NONE", OPTIX_PROGRAM_GROUP_FLAGS_NONE )
        .export_values();

nb::enum_<OptixExceptionCodes>(m, "ExceptionCodes", nb::is_arithmetic())
        .value( "EXCEPTION_CODE_STACK_OVERFLOW", OPTIX_EXCEPTION_CODE_STACK_OVERFLOW )
        .value( "EXCEPTION_CODE_TRACE_DEPTH_EXCEEDED", OPTIX_EXCEPTION_CODE_TRACE_DEPTH_EXCEEDED )
#if OPTIX_VERSION < 80000
        .value( "EXCEPTION_CODE_TRAVERSAL_DEPTH_EXCEEDED", OPTIX_EXCEPTION_CODE_TRAVERSAL_DEPTH_EXCEEDED )
        .value( "EXCEPTION_CODE_TRAVERSAL_INVALID_TRAVERSABLE", OPTIX_EXCEPTION_CODE_TRAVERSAL_INVALID_TRAVERSABLE )
        .value( "EXCEPTION_CODE_TRAVERSAL_INVALID_MISS_SBT", OPTIX_EXCEPTION_CODE_TRAVERSAL_INVALID_MISS_SBT )
        .value( "EXCEPTION_CODE_TRAVERSAL_INVALID_HIT_SBT", OPTIX_EXCEPTION_CODE_TRAVERSAL_INVALID_HIT_SBT )
#    if OPTIX_VERSION >= 70100
        .value( "EXCEPTION_CODE_UNSUPPORTED_PRIMITIVE_TYPE", OPTIX_EXCEPTION_CODE_UNSUPPORTED_PRIMITIVE_TYPE )
        .value( "EXCEPTION_CODE_INVALID_RAY", OPTIX_EXCEPTION_CODE_INVALID_RAY )
        .value( "EXCEPTION_CODE_CALLABLE_PARAMETER_MISMATCH", OPTIX_EXCEPTION_CODE_CALLABLE_PARAMETER_MISMATCH )
        .value( "EXCEPTION_CODE_BUILTIN_IS_MISMATCH", OPTIX_EXCEPTION_CODE_BUILTIN_IS_MISMATCH )
        .value( "EXCEPTION_CODE_UNSUPPORTED_SINGLE_LEVEL_GAS", OPTIX_EXCEPTION_CODE_UNSUPPORTED_SINGLE_LEVEL_GAS )
#    endif
#    if OPTIX_VERSION >= 70200
        .value( "EXCEPTION_CODE_CALLABLE_INVALID_SBT", OPTIX_EXCEPTION_CODE_CALLABLE_INVALID_SBT )
        .value( "EXCEPTION_CODE_CALLABLE_NO_DC_SBT_RECORD", OPTIX_EXCEPTION_CODE_CALLABLE_NO_DC_SBT_RECORD )
        .value( "EXCEPTION_CODE_CALLABLE_NO_CC_SBT_RECORD", OPTIX_EXCEPTION_CODE_CALLABLE_NO_CC_SBT_RECORD )
#    endif
#endif
        .export_values();

    nb::enum_<OptixExceptionFlags>(m, "ExceptionFlags", nb::is_arithmetic())
        .value( "EXCEPTION_FLAG_NONE", OPTIX_EXCEPTION_FLAG_NONE )
        .value( "EXCEPTION_FLAG_STACK_OVERFLOW", OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW )
        .value( "EXCEPTION_FLAG_TRACE_DEPTH", OPTIX_EXCEPTION_FLAG_TRACE_DEPTH )
        .value( "EXCEPTION_FLAG_USER", OPTIX_EXCEPTION_FLAG_USER )
#if OPTIX_VERSION < 80000
        .value( "EXCEPTION_FLAG_DEBUG", OPTIX_EXCEPTION_FLAG_DEBUG )
#endif
        .export_values();

    nb::enum_<OptixQueryFunctionTableOptions>(m, "QueryFunctionTableOptions", nb::is_arithmetic())
        .value( "QUERY_FUNCTION_TABLE_OPTION_DUMMY", OPTIX_QUERY_FUNCTION_TABLE_OPTION_DUMMY )
        .export_values();


    //---------------------------------------------------------------------------
    //
    // Opaque types
    //
    //---------------------------------------------------------------------------

    nb::class_<pyoptix::DeviceContext>( m, "DeviceContext" )
        .def( "destroy", &pyoptix::deviceContextDestroy )
        .def( "getProperty", &pyoptix::deviceContextGetProperty )
        .def( "setLogCallback", &pyoptix::deviceContextSetLogCallback,
               nb::arg( "callbackFunction" ).none(), nb::arg( "callbackLevel" ) )
        .def( "setCacheEnabled", &pyoptix::deviceContextSetCacheEnabled )
        .def( "setCacheLocation", &pyoptix::deviceContextSetCacheLocation )
        .def( "setCacheDatabaseSizes", &pyoptix::deviceContextSetCacheDatabaseSizes )
        .def( "getCacheEnabled", &pyoptix::deviceContextGetCacheEnabled )
        .def( "getCacheLocation", &pyoptix::deviceContextGetCacheLocation )
        .def( "getCacheDatabaseSizes", &pyoptix::deviceContextGetCacheDatabaseSizes )
        .def( "pipelineCreate", &pyoptix::pipelineCreate )
#if OPTIX_VERSION < 70700
        .def( "moduleCreateFromPTX", &pyoptix::moduleCreate )
#endif
        .def( "moduleCreate", &pyoptix::moduleCreate )
        IF_OPTIX71(
        .def( "builtinISModuleGet", &pyoptix::builtinISModuleGet )
        )
        .def( 
            "programGroupCreate", 
            &pyoptix::programGroupCreate,
            nb::arg( "programDescriptions" )=nb::list()
            IF_OPTIX74( COMMA nb::arg( "options" )=nb::none()  )
        )
        .def( "accelComputeMemoryUsage", &pyoptix::accelComputeMemoryUsage )
        .def( "accelBuild", &pyoptix::accelBuild )
        .def( "accelGetRelocationInfo", &pyoptix::accelGetRelocationInfo )
        .def( "accelCheckRelocationCompatibility", &pyoptix::accelCheckRelocationCompatibility )
        .def( "accelRelocate", &pyoptix::accelRelocate )
        .def( "accelCompact", &pyoptix::accelCompact )
        .def( "denoiserCreate", &pyoptix::denoiserCreate )
        .def(nb::self == nb::self)
        ;

    nb::class_<pyoptix::Module>( m, "Module" )
        .def( "destroy", &pyoptix::moduleDestroy )
        .def(nb::self == nb::self)
        ;

    nb::class_<pyoptix::ProgramGroup>( m, "ProgramGroup" )
        .def( "getStackSize", &pyoptix::programGroupGetStackSize )
        .def( "destroy", &pyoptix::programGroupDestroy )
        .def(nb::self == nb::self)
        ;

    nb::class_<pyoptix::Pipeline>( m, "Pipeline" )
        .def( "destroy", &pyoptix::pipelineDestroy )
        .def( "setStackSize", &pyoptix::pipelineSetStackSize )
        .def(nb::self == nb::self)
        ;

    nb::class_<pyoptix::Denoiser>( m, "Denoiser" )
#if OPTIX_VERSION < 70300
        .def( "setModel", &pyoptix::denoiserSetModel )
#endif
        .def( "destroy", &pyoptix::denoiserDestroy )
        .def( "computeMemoryResources", &pyoptix::denoiserComputeMemoryResources )
        .def( "setup", &pyoptix::denoiserSetup )
        .def( "invoke", &pyoptix::denoiserInvoke )
        .def( "computeIntensity", &pyoptix::denoiserComputeIntensity )
        .def( "invokeTiled", &pyoptix::denoiserInvokeTiled )
        IF_OPTIX73( .def( "computeAverageColor", &pyoptix::denoiserComputeAverageColor ) )
        .def(nb::self == nb::self)
        ;


    //---------------------------------------------------------------------------
    //
    // Param types
    //
    //---------------------------------------------------------------------------

    nb::class_<pyoptix::DeviceContextOptions>(m, "DeviceContextOptions")
        .def(
            nb::init< nb::object, int32_t, OptixDeviceContextValidationMode>(),
            nb::arg( "logCallbackFunction" )=nb::none(),
            nb::arg( "logCallbackLevel"    )=0,
            IF_OPTIX72( nb::arg( "validationMode" )=OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF )
        )
        .def_prop_rw( "logCallbackFunction",
            [](const pyoptix::DeviceContextOptions& self)
            { return self.logCallbackFunction; },
            [](pyoptix::DeviceContextOptions& self, nb::object val)
            {
                self.logCallbackFunction= val;
                self.options.logCallbackFunction = pyoptix::context_log_cb;
                self.options.logCallbackData = val.ptr();
            },
            nb::arg( "value" ).none()
        )
        .def_prop_rw("logCallbackLevel",
            [](const pyoptix::DeviceContextOptions& self)
            { return self.options.logCallbackLevel;},
            [](pyoptix::DeviceContextOptions& self, int32_t val)
            { self.options.logCallbackLevel = val; }
        )
#if OPTIX_VERSION >= 70200
        .def_prop_rw("validationMode",
            [](const pyoptix::DeviceContextOptions& self)
            { return self.options.validationMode; },
            [](pyoptix::DeviceContextOptions& self, OptixDeviceContextValidationMode val)
            { self.options.validationMode = val; }
        )
#endif
        ;


    nb::class_<pyoptix::BuildInputTriangleArray>(m, "BuildInputTriangleArray")
        .def(
            nb::init<
                const nb::list&,
                OptixVertexFormat,
                unsigned int,
                CUdeviceptr,
                unsigned int,
                OptixIndicesFormat,
                unsigned int,
                CUdeviceptr,
                const nb::list&,
                unsigned int,
                CUdeviceptr,
                unsigned int,
                unsigned int,
                unsigned int
                IF_OPTIX71( COMMA  OptixTransformFormat )
            >(),
            nb::arg( "vertexBuffers_"              ) = nb::list(), // list of CUdeviceptr
            nb::arg( "vertexFormat"                ) = 
                IF_OPTIX71_ELSE( OPTIX_VERTEX_FORMAT_NONE, static_cast<OptixVertexFormat>(0x0000u) 
            ),
            nb::arg( "vertexStrideInBytes"         ) = 0u,
            nb::arg( "indexBuffer"                 ) = 0u,
            nb::arg( "numIndexTriplets"            ) = 0u,
            nb::arg( "indexFormat"                 ) = 
                IF_OPTIX71_ELSE( OPTIX_INDICES_FORMAT_NONE, static_cast<OptixIndicesFormat>(0x0000u) 
            ),
            nb::arg( "indexStrideInBytes"          ) = 0u,
            nb::arg( "preTransform"                ) = 0u,
            nb::arg( "flags_"                      ) = nb::list(), // list of uint32_t
            nb::arg( "numSbtRecords"               ) = 0u,
            nb::arg( "sbtIndexOffsetBuffer"        ) = 0u,
            nb::arg( "sbtIndexOffsetSizeInBytes"   ) = 0u,
            nb::arg( "sbtIndexOffsetStrideInBytes" ) = 0u,
            nb::arg( "primitiveIndexOffset"        ) = 0u
            IF_OPTIX71( COMMA  
            nb::arg( "transformFormat"             ) = OPTIX_TRANSFORM_FORMAT_NONE
            )
        )
        .def_prop_rw( "vertexBuffers",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return nb::cast( self.vertexBuffers ); },
            [](pyoptix::BuildInputTriangleArray& self, nb::list& val)
            { self.vertexBuffers =  nb::cast<std::vector<CUdeviceptr> >(val); }
            )
        .def_prop_rw( "numVertices",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.numVertices; },
            [](pyoptix::BuildInputTriangleArray& self, unsigned int val)
            { self.build_input.numVertices = val; }
            )
        .def_prop_rw( "vertexFormat",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.vertexFormat; },
            [](pyoptix::BuildInputTriangleArray& self, OptixVertexFormat val)
            { self.build_input.vertexFormat = val; }
            )
        .def_prop_rw( "vertexStrideInBytes",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.vertexStrideInBytes; },
            [](pyoptix::BuildInputTriangleArray& self, unsigned int val)
            { self.build_input.vertexStrideInBytes = val; }
            )
        .def_prop_rw( "indexBuffer",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.indexBuffer; },
            [](pyoptix::BuildInputTriangleArray& self, CUdeviceptr val)
            { self.build_input.indexBuffer = val; }
            )
        .def_prop_rw( "numIndexTriplets",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.numIndexTriplets; },
            [](pyoptix::BuildInputTriangleArray& self, unsigned int val)
            { self.build_input.numIndexTriplets = val; }
            )
        .def_prop_rw( "indexFormat",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.indexFormat; },
            [](pyoptix::BuildInputTriangleArray& self, OptixIndicesFormat val)
            { self.build_input.indexFormat = val; }
            )
        .def_prop_rw( "indexStrideInBytes",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.indexStrideInBytes; },
            [](pyoptix::BuildInputTriangleArray& self, unsigned int val)
            { self.build_input.indexStrideInBytes = val; }
            )
        .def_prop_rw( "preTransform",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.preTransform; },
            [](pyoptix::BuildInputTriangleArray& self, CUdeviceptr val)
            { self.build_input.preTransform = val; }
            )
        .def_prop_rw( "flags",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return nb::cast( self.flags ); },
            [](pyoptix::BuildInputTriangleArray& self, nb::list& val)
            { self.flags =  nb::cast<std::vector<unsigned int> >(val); }
            )
        .def_prop_rw( "numSbtRecords",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.numSbtRecords; },
            [](pyoptix::BuildInputTriangleArray& self, unsigned int val)
            { self.build_input.numSbtRecords = val; }
            )
        .def_prop_rw( "sbtIndexOffsetBuffer",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.sbtIndexOffsetBuffer; },
            [](pyoptix::BuildInputTriangleArray& self, CUdeviceptr val)
            { self.build_input.sbtIndexOffsetBuffer = val; }
            )
        .def_prop_rw( "sbtIndexOffsetSizeInBytes",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.sbtIndexOffsetSizeInBytes; },
            [](pyoptix::BuildInputTriangleArray& self, unsigned int val)
            { self.build_input.sbtIndexOffsetSizeInBytes = val; }
            )
        .def_prop_rw( "sbtIndexOffsetStrideInBytes",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.sbtIndexOffsetStrideInBytes; },
            [](pyoptix::BuildInputTriangleArray& self, unsigned int val)
            { self.build_input.sbtIndexOffsetStrideInBytes = val; }
            )
        .def_prop_rw( "primitiveIndexOffset",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.primitiveIndexOffset; },
            [](pyoptix::BuildInputTriangleArray& self, unsigned int val)
            { self.build_input.primitiveIndexOffset = val; }
            )
#if OPTIX_VERSION >= 70100
        .def_prop_rw( "transformFormat",
            []( const pyoptix::BuildInputTriangleArray& self )
            { return self.build_input.transformFormat; },
            [](pyoptix::BuildInputTriangleArray& self, OptixTransformFormat val)
            { self.build_input.transformFormat = val; }
            )
#endif
        ;


#if OPTIX_VERSION > 70100
    nb::class_<pyoptix::BuildInputCurveArray>(m, "BuildInputCurveArray")
        .def( 
            nb::init< 
                OptixPrimitiveType,
                unsigned int, 
                const nb::list&,
                unsigned int,
                unsigned int,
                const nb::list&,
                unsigned int,
                const nb::list&,
                unsigned int,
                CUdeviceptr,
                unsigned int,
                unsigned int,
                unsigned int
            >(), 
            nb::arg( "curveType"                   ) = OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR,
            nb::arg( "numPrimitives"               ) = 0u,
            nb::arg( "vertexBuffers"               ) = nb::list(), // list of CUdeviceptr
            nb::arg( "numVertices"                 ) = 0u,
            nb::arg( "vertexStrideInBytes"         ) = 0u,
            nb::arg( "widthBuffers"                ) = nb::list(), // list of CUdeviceptr
            nb::arg( "widthStrideInBytes"          ) = 0u,
            nb::arg( "normalBuffers"               ) = nb::list(), // list of CUdeviceptr
            nb::arg( "normalStrideInBytes"         ) = 0u,
            nb::arg( "indexBuffer"                 ) = 0llu,
            nb::arg( "indexStrideInBytes"          ) = 0u,
            nb::arg( "flag"                        ) = 0u,
            nb::arg( "primitiveIndexOffset"        ) = 0u
        )
        .def_prop_rw( "curveType", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.curveType; }, 
            [](pyoptix::BuildInputCurveArray& self, OptixPrimitiveType val) 
            { self.build_input.curveType = val; }
            )
        .def_prop_rw( "numPrimitives", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.numPrimitives; }, 
            [](pyoptix::BuildInputCurveArray& self, unsigned int val) 
            { self.build_input.numPrimitives = val; }
            )
        .def_prop_rw( "vertexBuffers", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return nb::cast( self.vertexBuffers ); }, 
            [](pyoptix::BuildInputCurveArray& self, nb::list& val) 
            { self.vertexBuffers =  nb::cast<std::vector<CUdeviceptr> >(val); }
            )
        .def_prop_rw( "numVertices", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.numVertices; }, 
            [](pyoptix::BuildInputCurveArray& self, unsigned int val) 
            { self.build_input.numVertices = val; }
            )
        .def_prop_rw( "vertexStrideInBytes", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.vertexStrideInBytes; }, 
            [](pyoptix::BuildInputCurveArray& self, unsigned int val) 
            { self.build_input.vertexStrideInBytes = val; }
            )
        .def_prop_rw( "widthBuffers", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return nb::cast( self.widthBuffers ); }, 
            [](pyoptix::BuildInputCurveArray& self, nb::list& val) 
            { self.widthBuffers =  nb::cast<std::vector<CUdeviceptr> >(val); }
            )
        .def_prop_rw( "widthStrideInBytes", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.widthStrideInBytes; }, 
            [](pyoptix::BuildInputCurveArray& self, unsigned int val) 
            { self.build_input.widthStrideInBytes = val; }
            )
        .def_prop_rw( "normalBuffers", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return nb::cast( self.normalBuffers ); }, 
            [](pyoptix::BuildInputCurveArray& self, nb::list& val) 
            { self.normalBuffers =  nb::cast<std::vector<CUdeviceptr> >(val); }
            )
        .def_prop_rw( "normalStrideInBytes", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.normalStrideInBytes; }, 
            [](pyoptix::BuildInputCurveArray& self, unsigned int val) 
            { self.build_input.normalStrideInBytes = val; }
            )
        .def_prop_rw( "indexBuffer", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.indexBuffer; }, 
            [](pyoptix::BuildInputCurveArray& self, CUdeviceptr val) 
            { self.build_input.indexBuffer = val; }
            )
        .def_prop_rw( "indexStrideInBytes", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.indexStrideInBytes; }, 
            [](pyoptix::BuildInputCurveArray& self, unsigned int val) 
            { self.build_input.indexStrideInBytes = val; }
            )
        .def_prop_rw( "flag", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.flag; }, 
            [](pyoptix::BuildInputCurveArray& self, unsigned int val) 
            { self.build_input.flag = val; }
            )
        .def_prop_rw( "primitiveIndexOffset", 
            []( const pyoptix::BuildInputCurveArray& self ) 
            { return self.build_input.primitiveIndexOffset; }, 
            [](pyoptix::BuildInputCurveArray& self, unsigned int val) 
            { self.build_input.primitiveIndexOffset = val; }
            )
         ;
#endif // OPTIX_VERSION > 70100


    /* NOTE: Not very useful in python host-side
    nb::class_<OptixAabb>(m, "Aabb")
        .def( nb::new_([]() { return std::unique_ptr<OptixAabb>(new OptixAabb{} ); } ) )
        .def_rw( "minX", &OptixAabb::minX )
        .def_rw( "minY", &OptixAabb::minY )
        .def_rw( "minZ", &OptixAabb::minZ )
        .def_rw( "maxX", &OptixAabb::maxX )
        .def_rw( "maxY", &OptixAabb::maxY )
        .def_rw( "maxZ", &OptixAabb::maxZ )
        ;
    */


    nb::class_<pyoptix::BuildInputCustomPrimitiveArray>(m, "BuildInputCustomPrimitiveArray")
        .def( 
            nb::init< 
                const nb::list&,
                unsigned int,
                unsigned int,
                const nb::list&,
                unsigned int,
                CUdeviceptr,
                unsigned int,
                unsigned int,
                unsigned int
                >(), 
            nb::arg( "aabbBuffers"                 ) = nb::list(),
            nb::arg( "numPrimitives"               ) = 0u,
            nb::arg( "strideInBytes"               ) = 0u,
            nb::arg( "flags"                       ) = nb::list(),
            nb::arg( "numSbtRecords"               ) = 0u,
            nb::arg( "sbtIndexOffsetBuffer"        ) = 0u,
            nb::arg( "sbtIndexOffsetSizeInBytes"   ) = 0u,
            nb::arg( "sbtIndexOffsetStrideInBytes" ) = 0u,
            nb::arg( "primitiveIndexOffset"        ) = 0u
        )
        .def_prop_rw( "aabbBuffers", 
            []( const pyoptix::BuildInputCustomPrimitiveArray& self ) 
            { return nb::cast( self.aabbBuffers ); }, 
            [](pyoptix::BuildInputCustomPrimitiveArray& self, nb::list& val) 
            { self.aabbBuffers =  nb::cast<std::vector<CUdeviceptr> >(val); }
            )
        .def_prop_rw( "numPrimitives", 
            []( const pyoptix::BuildInputCustomPrimitiveArray& self ) 
            { return self.build_input.numPrimitives; }, 
            [](pyoptix::BuildInputCustomPrimitiveArray& self, unsigned int val) 
            { self.build_input.numPrimitives = val; }
            )
        .def_prop_rw( "strideInBytes", 
            []( const pyoptix::BuildInputCustomPrimitiveArray& self ) 
            { return self.build_input.strideInBytes; }, 
            [](pyoptix::BuildInputCustomPrimitiveArray& self, unsigned int val) 
            { self.build_input.strideInBytes = val; }
            )
        .def_prop_rw( "flags",
            []( const pyoptix::BuildInputCustomPrimitiveArray& self )
            { return nb::cast( self.flags ); },
            [](pyoptix::BuildInputCustomPrimitiveArray& self, nb::list& val)
            { self.flags =  nb::cast<std::vector<unsigned int> >(val); }
            )
        .def_prop_rw( "numSbtRecords",
            []( const pyoptix::BuildInputCustomPrimitiveArray& self )
            { return self.build_input.numSbtRecords; },
            [](pyoptix::BuildInputCustomPrimitiveArray& self, unsigned int val)
            { self.build_input.numSbtRecords = val; }
            )
        .def_prop_rw( "sbtIndexOffsetBuffer",
            []( const pyoptix::BuildInputCustomPrimitiveArray& self )
            { return self.build_input.sbtIndexOffsetBuffer; },
            [](pyoptix::BuildInputCustomPrimitiveArray& self, CUdeviceptr val)
            { self.build_input.sbtIndexOffsetBuffer = val; }
            )
        .def_prop_rw( "sbtIndexOffsetSizeInBytes",
            []( const pyoptix::BuildInputCustomPrimitiveArray& self )
            { return self.build_input.sbtIndexOffsetSizeInBytes; },
            [](pyoptix::BuildInputCustomPrimitiveArray& self, unsigned int val)
            { self.build_input.sbtIndexOffsetSizeInBytes = val; }
            )
        .def_prop_rw( "sbtIndexOffsetStrideInBytes",
            []( const pyoptix::BuildInputCustomPrimitiveArray& self )
            { return self.build_input.sbtIndexOffsetStrideInBytes; },
            [](pyoptix::BuildInputCustomPrimitiveArray& self, unsigned int val)
            { self.build_input.sbtIndexOffsetStrideInBytes = val; }
            )
        .def_prop_rw( "primitiveIndexOffset",
            []( const pyoptix::BuildInputCustomPrimitiveArray& self )
            { return self.build_input.primitiveIndexOffset; },
            [](pyoptix::BuildInputCustomPrimitiveArray& self, unsigned int val)
            { self.build_input.primitiveIndexOffset = val; }
            )
        ;


    nb::class_<pyoptix::BuildInputInstanceArray>(m, "BuildInputInstanceArray")
        .def( 
            nb::init< 
                CUdeviceptr,
                CUdeviceptr,
                unsigned int
                >(), 
            nb::arg( "instances"        ) = 0u,
            nb::arg( "instancePointers" ) = 0u,
            nb::arg( "numInstances"     ) = 0u
        )
        .def_prop_rw( "instances",
            []( const pyoptix::BuildInputInstanceArray& self )
            { return self.build_input.instances; },
            [](pyoptix::BuildInputInstanceArray& self, CUdeviceptr val)
            { self.setInstances( val ); }
            )
        .def_prop_rw( "instancePointers",
            []( const pyoptix::BuildInputInstanceArray& self )
            { return self.build_input.instances; },
            [](pyoptix::BuildInputInstanceArray& self, CUdeviceptr val)
            { self.setInstancePointers( val ); }
            )
        .def_prop_rw( "numInstances", 
            []( const pyoptix::BuildInputInstanceArray& self ) 
            { return self.build_input.numInstances; }, 
            [](pyoptix::BuildInputInstanceArray& self, unsigned int val) 
            { self.build_input.numInstances = val; }
            )
        ;


    /* NOTE: Wrapper type OptixBuildInput not used in python bindings
    nb::class_<OptixBuildInput>(m, "BuildInput")
        .def( nb::new_([]() { return std::unique_ptr<OptixBuildInput>(new OptixBuildInput{} ); } ) )
        .def_rw( "type", &OptixBuildInput::type )
        .def_rw( "triangleArray", &OptixBuildInput::triangleArray )
#if OPTIX_VERSION >= 70100
        .def_rw( "curveArray", &OptixBuildInput::curveArray )
        .def_rw( "customPrimitiveArray", &OptixBuildInput::customPrimitiveArray )
#else
        .def_rw( "aabbArray", &OptixBuildInput::aabbArray )
#endif
        .def_rw( "instanceArray", &OptixBuildInput::instanceArray )
        ;
    */


    nb::class_<pyoptix::Instance>(m, "Instance")
        .def( 
            nb::init< 
                const nb::list&, // 12 floats
                uint32_t,
                uint32_t,
                uint32_t,
                uint32_t,
                OptixTraversableHandle
                >(), 
            nb::arg( "transform"         ) = nb::list(),
            nb::arg( "instanceId"        ) = 0u,
            nb::arg( "sbtOffset"         ) = 0u,
            nb::arg( "visibilityMask"    ) = 0u,
            nb::arg( "flags"             ) = 0u,
            nb::arg( "traversableHandle" ) = 0u
        )
        .def_prop_rw( "transform", 
            []( const pyoptix::Instance& self ) 
            { return nb::cast( self.instance.transform ); }, 
            //nullptr,
            [](pyoptix::Instance& self, const nb::list& val) 
            { self.setTransform( val ); }
            )
        .def_prop_rw( "instanceId", 
            []( const pyoptix::Instance& self ) 
            { return self.instance.instanceId; }, 
            [](pyoptix::Instance& self, uint32_t val) 
            { self.instance.instanceId= val; }
            )
        .def_prop_rw( "sbtOffset", 
            []( const pyoptix::Instance& self ) 
            { return self.instance.sbtOffset; }, 
            [](pyoptix::Instance& self, uint32_t val) 
            { self.instance.sbtOffset = val; }
            )
        .def_prop_rw( "visibilityMask", 
            []( const pyoptix::Instance& self ) 
            { return self.instance.visibilityMask; }, 
            [](pyoptix::Instance& self, uint32_t val) 
            { self.instance.visibilityMask = val; }
            )
        .def_prop_rw( "flags", 
            []( const pyoptix::Instance& self ) 
            { return self.instance.flags; }, 
            [](pyoptix::Instance& self, uint32_t val) 
            { self.instance.flags = val; }
            )
        .def_prop_rw( "traversableHandle", 
            []( const pyoptix::Instance& self ) 
            { return self.instance.traversableHandle; }, 
            [](pyoptix::Instance& self, OptixTraversableHandle val) 
            { self.instance.traversableHandle = val; }
            )
        ;

    nb::class_<OptixMotionOptions>(m, "MotionOptions")
        .def( nb::new_(
                []( uint32_t numKeys,
                    uint32_t flags,
                    float timeBegin,
                    float timeEnd 
                    )
                {
                    auto opts = std::unique_ptr<OptixMotionOptions>(new OptixMotionOptions{} );
                    opts->numKeys   = numKeys;
                    opts->flags     = flags;
                    opts->timeBegin = timeBegin;
                    opts->timeEnd   = timeEnd;
                    return opts;
                }

            ),
            nb::arg( "numKeys"   ) = 0u,
            nb::arg( "flags"     ) = 0u,
            nb::arg( "timeBegin" ) = 0.0f,
            nb::arg( "timeEnd"   ) = 0.0f
        )
        .def_rw( "numKeys", &OptixMotionOptions::numKeys )
        .def_rw( "flags", &OptixMotionOptions::flags )
        .def_rw( "timeBegin", &OptixMotionOptions::timeBegin )
        .def_rw( "timeEnd", &OptixMotionOptions::timeEnd )
        ;

    nb::class_<OptixAccelBuildOptions>(m, "AccelBuildOptions")
        .def( nb::new_(
                []( unsigned int buildFlags,
                    OptixBuildOperation operation,
                    const OptixMotionOptions& motionOptions
                    )
                {
                    auto opts = std::unique_ptr<OptixAccelBuildOptions>(new OptixAccelBuildOptions{} );
                    opts->buildFlags = buildFlags;
                    opts->operation = operation;
                    opts->motionOptions = motionOptions;
                    return opts;
                }
            ),
            nb::arg( "buildFlags"    ) = 0,
            nb::arg( "operation"     ) = OPTIX_BUILD_OPERATION_BUILD,
            nb::arg( "motionOptions" ) = OptixMotionOptions{}
        )
        .def_rw( "buildFlags", &OptixAccelBuildOptions::buildFlags )
        .def_rw( "operation", &OptixAccelBuildOptions::operation )
        .def_rw( "motionOptions", &OptixAccelBuildOptions::motionOptions )
        ;


    nb::class_<OptixAccelBufferSizes>(m, "AccelBufferSizes")
        .def( nb::new_([]() { return std::unique_ptr<OptixAccelBufferSizes>(new OptixAccelBufferSizes{} ); } ) )
        .def_ro( "outputSizeInBytes", &OptixAccelBufferSizes::outputSizeInBytes )
        .def_ro( "tempSizeInBytes", &OptixAccelBufferSizes::tempSizeInBytes )
        .def_ro( "tempUpdateSizeInBytes", &OptixAccelBufferSizes::tempUpdateSizeInBytes )
        ;


    nb::class_<pyoptix::AccelEmitDesc>(m, "AccelEmitDesc")
        .def( 
            nb::init< 
                CUdeviceptr,
                OptixAccelPropertyType 
                >(), 
            nb::arg( "result" ) = 0u,
            nb::arg( "type"   ) = 0u
        )
        .def_prop_rw( "result",
            []( const pyoptix::AccelEmitDesc& self )
            { return self.desc.result; },
            [](pyoptix::AccelEmitDesc& self, CUdeviceptr val)
            { self.desc.result = val; }
            )
        .def_prop_rw( "type", 
            []( const pyoptix::AccelEmitDesc& self ) 
            { return self.desc.type; }, 
            [](pyoptix::AccelEmitDesc& self, OptixAccelPropertyType val) 
            { self.desc.type = val; }
            )
        ;

#if OPTIX_VERSION < 70600
    nb::class_<OptixAccelRelocationInfo>(m, "AccelRelocationInfo")
        .def( nb::new_([]() { return std::unique_ptr<OptixAccelRelocationInfo>(new OptixAccelRelocationInfo{} ); } ) )
        // NB: info field is internal only so not making accessible
        ;
#else
    nb::class_<OptixRelocationInfo>(m, "RelocationInfo")
        .def( nb::new_([]() { return std::unique_ptr<OptixRelocationInfo>(new OptixRelocationInfo{} ); } ) )
        // NB: info field is internal only so not making accessible
        ;
#endif

    nb::class_<pyoptix::StaticTransform>(m, "StaticTransform")
        .def( 
            nb::init< 
                OptixTraversableHandle,
                const nb::list&, // 12 floats
                const nb::list& // 12 floats
                >(), 
            nb::arg( "child"        ) = 0u,
            nb::arg( "transform"    ) = nb::list(),
            nb::arg( "invTransform" ) = nb::list()
        )
        .def_prop_rw( "child", 
            []( const pyoptix::StaticTransform& self ) 
            { return self.transform.child; }, 
            [](pyoptix::StaticTransform& self, OptixTraversableHandle val) 
            { self.transform.child= val; }
            )
        .def_prop_rw( "transform", 
            []( const pyoptix::StaticTransform& self ) 
            { return nb::cast( self.transform.transform ); }, 
            //nullptr,
            [](pyoptix::StaticTransform& self, const nb::list& val) 
            { self.setTransform( val ); }
            )
        .def_prop_rw( "invTransform", 
            []( const pyoptix::StaticTransform& self ) 
            { return nb::cast( self.transform.invTransform ); }, 
            //nullptr,
            [](pyoptix::StaticTransform& self, const nb::list& val) 
            { self.setInvTransform( val ); }
            )
        .def( "getBytes", &pyoptix::StaticTransform::getBytes )
        ;


    nb::class_<pyoptix::MatrixMotionTransform>(m, "MatrixMotionTransform")
        .def( 
            nb::init< 
                OptixTraversableHandle,
                //pyoptix::MotionOptions, 
                OptixMotionOptions, 
                const nb::list& // N*12 floats where N >= 2
                >(), 
            nb::arg( "child"         ) = 0u,
            nb::arg( "motionOptions" ) = OptixMotionOptions{},
            nb::arg( "transform"     ) = nb::list() 
        )
        .def_prop_rw( "child", 
            []( const pyoptix::MatrixMotionTransform& self ) 
            { return self.mtransform.child; }, 
            [](pyoptix::MatrixMotionTransform& self, OptixTraversableHandle val) 
            { self.mtransform.child= val; }
            )
        .def_prop_rw( "motionOptions", 
            []( const pyoptix::MatrixMotionTransform& self ) 
            { return OptixMotionOptions( self.mtransform.motionOptions ); }, 
            [](pyoptix::MatrixMotionTransform& self, const OptixMotionOptions& val) 
            { self.mtransform.motionOptions = val; }
            )
        .def_prop_rw( "transform", 
            nullptr,
            [](pyoptix::MatrixMotionTransform& self, const nb::list& val) 
            { self.setTransform( val ); }
            )
        .def( "getBytes", &pyoptix::MatrixMotionTransform::getBytes )
        ;

//KEITH
    nb::class_<OptixSRTData>(m, "SRTData")
        .def( nb::new_([]() { return std::unique_ptr<OptixSRTData>(new OptixSRTData{} ); } ) )
        .def_rw( "tz", &OptixSRTData::tz )
        ;

    nb::class_<OptixSRTMotionTransform>(m, "SRTMotionTransform")
        .def( nb::new_([]() { return std::unique_ptr<OptixSRTMotionTransform>(new OptixSRTMotionTransform{} ); } ) )
        .def_rw( "child", &OptixSRTMotionTransform::child )
        .def_rw( "motionOptions", &OptixSRTMotionTransform::motionOptions )
        ;

    nb::class_<OptixImage2D>(m, "Image2D")
        .def( nb::new_([]() { return std::unique_ptr<OptixImage2D>(new OptixImage2D{} ); } ) )
        .def_rw( "data", &OptixImage2D::data )
        .def_rw( "width", &OptixImage2D::width )
        .def_rw( "height", &OptixImage2D::height )
        .def_rw( "rowStrideInBytes", &OptixImage2D::rowStrideInBytes )
        .def_rw( "pixelStrideInBytes", &OptixImage2D::pixelStrideInBytes )
        .def_rw( "format", &OptixImage2D::format )
        ;

#if OPTIX_VERSION >= 70300
    nb::class_<OptixDenoiserOptions>(m, "DenoiserOptions")
        .def( nb::new_([]() { return std::unique_ptr<OptixDenoiserOptions>(new OptixDenoiserOptions{} ); } ) )
        .def_rw( "guideAlbedo", &OptixDenoiserOptions::guideAlbedo )
        .def_rw( "guideNormal", &OptixDenoiserOptions::guideNormal )
#    if OPTIX_VERSION >= 80000 
        .def_rw( "denoiseAlpha", &OptixDenoiserOptions::denoiseAlpha )
#    endif
        ;

    nb::class_<OptixDenoiserLayer>( m, "DenoiserLayer" )
        .def( nb::new_([]() { return std::unique_ptr<OptixDenoiserLayer>(new OptixDenoiserLayer{} ); } ) )
        .def_rw( "input",          &OptixDenoiserLayer::input)
        .def_rw( "previousOutput", &OptixDenoiserLayer::previousOutput)
        .def_rw( "output",         &OptixDenoiserLayer::output)
        ;
    
    nb::class_<OptixDenoiserGuideLayer>( m, "DenoiserGuideLayer" )
        .def( nb::new_([]() { return std::unique_ptr<OptixDenoiserGuideLayer>(new OptixDenoiserGuideLayer{} ); } ) )
        .def_rw( "albedo", &OptixDenoiserGuideLayer::albedo )
        .def_rw( "normal", &OptixDenoiserGuideLayer::normal )
        .def_rw( "flow",   &OptixDenoiserGuideLayer::flow )
        ;

#elif OPTIX_VERSION <= 70200
    nb::class_<OptixDenoiserOptions>(m, "DenoiserOptions")
        .def( nb::new_([]() { return std::unique_ptr<OptixDenoiserOptions>(new OptixDenoiserOptions{} ); } ) )
        .def_rw( "inputKind", &OptixDenoiserOptions::inputKind )
        ;
#endif

    nb::class_<OptixDenoiserParams>(m, "DenoiserParams")
        .def( nb::new_([]() { return std::unique_ptr<OptixDenoiserParams>(new OptixDenoiserParams{} ); } ) )
#if OPTIX_VERSION < 80000 
        .def_rw( "denoiseAlpha", &OptixDenoiserParams::denoiseAlpha )
#endif
        .def_rw( "hdrIntensity", &OptixDenoiserParams::hdrIntensity )
        .def_rw( "blendFactor", &OptixDenoiserParams::blendFactor )
        IF_OPTIX72(
        .def_rw( "hdrAverageColor", &OptixDenoiserParams::hdrAverageColor )
        )
        ;

    nb::class_<OptixDenoiserSizes>(m, "DenoiserSizes")
        .def( nb::new_([]() { return std::unique_ptr<OptixDenoiserSizes>(new OptixDenoiserSizes{} ); } ) )
        .def_rw( "stateSizeInBytes", &OptixDenoiserSizes::stateSizeInBytes )
#if OPTIX_VERSION > 70000
        .def_rw( "withOverlapScratchSizeInBytes", &OptixDenoiserSizes::withOverlapScratchSizeInBytes )
        .def_rw( "withoutOverlapScratchSizeInBytes", &OptixDenoiserSizes::withoutOverlapScratchSizeInBytes )
#else
        .def_rw( "minimumScratchSizeInBytes", &OptixDenoiserSizes::minimumScratchSizeInBytes )
        .def_rw( "recommendedScratchSizeInBytes", &OptixDenoiserSizes::recommendedScratchSizeInBytes )
#endif
        .def_rw( "overlapWindowSizeInPixels", &OptixDenoiserSizes::overlapWindowSizeInPixels )
        ;


#if OPTIX_VERSION >= 70200
    nb::class_<pyoptix::ModuleCompileBoundValueEntry>(
            m, "ModuleCompileBoundValueEntry"
            )
        .def(
            nb::init< size_t, nb::handle, const pyoptix::StrOrBytes& >(),
            nb::arg( "pipelineParamOffsetInBytes" ) = 0u,
            nb::arg( "boundValue"                 ) = nb::bytes(""),
            nb::arg( "annotation"                 ) = ""
            )
        .def_prop_rw( "pipelineParamOffsetInBytes",
            [](const pyoptix::ModuleCompileBoundValueEntry& self)
            { return self.entry.pipelineParamOffsetInBytes; },
            [](pyoptix::ModuleCompileBoundValueEntry& self, size_t val)
            { self.entry.pipelineParamOffsetInBytes = val;  }
            )
        .def_prop_ro( "sizeInBytes",
            [](const pyoptix::ModuleCompileBoundValueEntry& self)
            { return self.entry.sizeInBytes; }
            )
        .def_prop_rw( "boundValue",
            //[](const pyoptix::ModuleCompileBoundValueEntry& self)
            //{ return self.boundValue; },
            nullptr,
            [](pyoptix::ModuleCompileBoundValueEntry& self, nb::handle val)
            { self.setBoundValue( val );  }
            )
        .def_prop_rw( "annotation",
            [](const pyoptix::ModuleCompileBoundValueEntry& self)
            { return self.annotation; },
            [](pyoptix::ModuleCompileBoundValueEntry& self,
               const pyoptix::StrOrBytes& val)
            { self.setAnnotation( val );  }
            )
        ;
#endif // OPTIX_VERSION >= 70200


#if OPTIX_VERSION >= 70400
    nb::class_<pyoptix::PayloadType>(
            m, "PayloadType"
            )
        .def(
            nb::init<nb::list>(),
            nb::arg( "payloadSemantics" ) = nb::list()
            )
        .def_prop_rw( "pipelineParamOffsetInBytes",
            [](const pyoptix::ModuleCompileBoundValueEntry& self)
            { return self.entry.pipelineParamOffsetInBytes; },
            [](pyoptix::ModuleCompileBoundValueEntry& self, size_t val)
            { self.entry.pipelineParamOffsetInBytes = val;  }
            )
        .def_prop_rw( "payloadSemantics",
            //[](const pyoptix::PayloadType& self)
            //{ return self.payloadSemantics; },
            nullptr,
            [](pyoptix::PayloadType& self, nb::list val)
            { self.setPayloadSemantics( val );  }
            )
        ;
#endif // OPTIX_VERSION >= 70400


    nb::class_<pyoptix::ModuleCompileOptions>(m, "ModuleCompileOptions")
        .def(
            nb::init<
                int32_t,
                OptixCompileOptimizationLevel,
                OptixCompileDebugLevel
                IF_OPTIX72( COMMA std::vector<pyoptix::ModuleCompileBoundValueEntry>&& )
                IF_OPTIX74( COMMA std::vector<pyoptix::PayloadType>&&  )
                >(),
            nb::arg( "maxRegisterCount" ) = 0u,
            nb::arg( "optLevel"         ) = OPTIX_COMPILE_OPTIMIZATION_DEFAULT,
            nb::arg( "debugLevel"       ) = 
            IF_OPTIX71_ELSE( 
                OPTIX_COMPILE_DEBUG_LEVEL_DEFAULT, OPTIX_COMPILE_DEBUG_LEVEL_LINEINFO 
            )
            IF_OPTIX72( COMMA nb::arg( "boundValues"  ) = std::vector<pyoptix::ModuleCompileBoundValueEntry>() )
            IF_OPTIX74( COMMA nb::arg( "payloadTypes" ) = std::vector<pyoptix::PayloadType>() )
            )
        .def_prop_rw( "maxRegisterCount",
            [](const pyoptix::ModuleCompileOptions& self)
            { return self.options.maxRegisterCount; },
            [](pyoptix::ModuleCompileOptions& self, int32_t val)
            { self.options.maxRegisterCount = val;  }
            )
        .def_prop_rw( "optLevel",
            [](const pyoptix::ModuleCompileOptions& self)
            { return self.options.optLevel; },
            [](pyoptix::ModuleCompileOptions& self,
               OptixCompileOptimizationLevel val)
            { self.options.optLevel = val; }
            )
        .def_prop_rw( "debugLevel",
            [](const pyoptix::ModuleCompileOptions& self)
            { return self.options.debugLevel; },
            [](pyoptix::ModuleCompileOptions& self,
               OptixCompileDebugLevel val)
            { self.options.debugLevel = val; }
            )
#if OPTIX_VERSION >= 70200
        .def_prop_rw( "boundValues",
            // This doesnt do what you probably want it to so disable it
            //[](const pyoptix::ModuleCompileOptions& self)
            //{ return self.boundValues; },
            nullptr,
            [](pyoptix::ModuleCompileOptions& self,
               std::vector<pyoptix::ModuleCompileBoundValueEntry>&& val )
            { self.pyboundValues = std::move( val ); }
            )
#endif
#if OPTIX_VERSION >= 70400
        .def_prop_rw( "payloadTypes",
            // This doesnt do what you probably want it to so disable it
            //[](const pyoptix::PayloadType& self)
            //{ return self.payloadTypes; },
            nullptr,
            [](pyoptix::ModuleCompileOptions& self,
               std::vector<pyoptix::PayloadType>&& val )
            { self.pypayloadTypes = std::move( val ); }
            )
#endif
        ;


    nb::class_<pyoptix::ProgramGroupDesc>(m, "ProgramGroupDesc")
        .def(
            nb::init<
                uint32_t,

                const std::optional<pyoptix::StrOrBytes>&,             //  raygenEntryFunctionName
                const pyoptix::Module,   //  raygenModule

                const std::optional<pyoptix::StrOrBytes>&,             //  missEntryFunctionName
                const pyoptix::Module,   //  missModule

                const std::optional<pyoptix::StrOrBytes>&,             //  exceptionEntryFunctionName
                const pyoptix::Module,   //  exceptionModule

                const std::optional<pyoptix::StrOrBytes>&,             //  callablesEntryFunctionNameDC
                const pyoptix::Module,   //  callablesModuleDC

                const std::optional<pyoptix::StrOrBytes>&,             //  callablesEntryFunctionNameCC
                const pyoptix::Module,   //  callablesModuleCC

                const std::optional<pyoptix::StrOrBytes>&,             //  hitgroupEntryFunctionNameCH
                const pyoptix::Module,   //  hitgroupModuleCH
                const std::optional<pyoptix::StrOrBytes>&,             //  hitgroupEntryFunctionNameAH
                const pyoptix::Module,   //  hitgroupModuleAH
                const std::optional<pyoptix::StrOrBytes>&,             //  hitgroupEntryFunctionNameIS
                const pyoptix::Module    //  hitgroupModuleIS
                >(),
            nb::arg( "flags"                        ) = 0u,
            nb::arg( "raygenEntryFunctionName"      ) = nb::none(),
            nb::arg( "raygenModule"                 ) = pyoptix::Module{},
            nb::arg( "missEntryFunctionName"        ) = nb::none(),
            nb::arg( "missModule"                   ) = pyoptix::Module{},
            nb::arg( "exceptionEntryFunctionName"   ) = nb::none(),
            nb::arg( "exceptionModule"              ) = pyoptix::Module{},
            nb::arg( "callablesEntryFunctionNameDC" ) = nb::none(),
            nb::arg( "callablesModuleDC"            ) = pyoptix::Module{},
            nb::arg( "callablesEntryFunctionNameCC" ) = nb::none(),
            nb::arg( "callablesModuleCC"            ) = pyoptix::Module{},
            nb::arg( "hitgroupEntryFunctionNameCH"  ) = nb::none(),
            nb::arg( "hitgroupModuleCH"             ) = pyoptix::Module{},
            nb::arg( "hitgroupEntryFunctionNameAH"  ) = nb::none(),
            nb::arg( "hitgroupModuleAH"             ) = pyoptix::Module{},
            nb::arg( "hitgroupEntryFunctionNameIS"  ) = nb::none(),
            nb::arg( "hitgroupModuleIS"             ) = pyoptix::Module{}
            )
        .def_prop_rw( "flags",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.program_group_desc.flags; },
            []( pyoptix::ProgramGroupDesc& self, uint32_t flags )
            { self.program_group_desc.flags = flags; }
        )
        .def_prop_rw( "raygenModule",
            []( pyoptix::ProgramGroupDesc& self )
            { return pyoptix::Module{ self.program_group_desc.raygen.module }; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::Module& module )
            {
                self.program_group_desc.kind          = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
                self.program_group_desc.raygen.module = module.module;
            }
        )
        .def_prop_rw( "raygenEntryFunctionName",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.entryFunctionName0; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::StrOrBytes& name )
            {
                self.program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
                self.entryFunctionName0      = name;
            }
        )
        .def_prop_rw( "missModule",
            []( pyoptix::ProgramGroupDesc& self )
            { return pyoptix::Module{ self.program_group_desc.miss.module }; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::Module& module )
            {
                self.program_group_desc.kind        = OPTIX_PROGRAM_GROUP_KIND_MISS;
                self.program_group_desc.miss.module = module.module;
            }
        )
        .def_prop_rw( "missEntryFunctionName",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.entryFunctionName0; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::StrOrBytes& name )
            {
                self.program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
                self.entryFunctionName0      = name;
            }
        )
        .def_prop_rw( "exceptionModule",
            []( pyoptix::ProgramGroupDesc& self )
            { return pyoptix::Module{ self.program_group_desc.exception.module }; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::Module& module )
            {
                self.program_group_desc.kind             = OPTIX_PROGRAM_GROUP_KIND_EXCEPTION;
                self.program_group_desc.exception.module = module.module;
            }
        )
        .def_prop_rw( "exceptionEntryFunctionName",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.entryFunctionName0; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::StrOrBytes& name )
            {
                self.program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_EXCEPTION;
                self.entryFunctionName0      = name;
            }
        )
        .def_prop_rw( "callablesModuleDC",
            []( pyoptix::ProgramGroupDesc& self )
            { return pyoptix::Module{ self.program_group_desc.callables.moduleDC }; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::Module& module )
            {
                self.program_group_desc.kind               = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
                self.program_group_desc.callables.moduleDC = module.module;
            }
        )
        .def_prop_rw( "callablesEntryFunctionNameDC",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.entryFunctionName0; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::StrOrBytes& name )
            {
                self.program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
                self.entryFunctionName0      = name;
            }
        )
        .def_prop_rw( "callablesModuleCC",
            []( pyoptix::ProgramGroupDesc& self )
            { return pyoptix::Module{ self.program_group_desc.callables.moduleCC }; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::Module& module )
            {
                self.program_group_desc.kind               = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
                self.program_group_desc.callables.moduleCC = module.module;
            }
        )
        .def_prop_rw( "callablesEntryFunctionNameCC",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.entryFunctionName1; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::StrOrBytes& name )
            {
                self.program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
                self.entryFunctionName1      = name;
            }
        )
        .def_prop_rw( "hitgroupModuleCH",
            []( pyoptix::ProgramGroupDesc& self )
            { return pyoptix::Module{ self.program_group_desc.hitgroup.moduleCH }; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::Module& module )
            {
                self.program_group_desc.kind              = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
                self.program_group_desc.hitgroup.moduleCH = module.module;
            }
        )
        .def_prop_rw( "hitgroupEntryFunctionNameCH",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.entryFunctionName0; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::StrOrBytes& name )
            {
                self.program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
                self.entryFunctionName0      = name;
            }
        )
        .def_prop_rw( "hitgroupModuleAH",
            []( pyoptix::ProgramGroupDesc& self )
            { return pyoptix::Module{ self.program_group_desc.hitgroup.moduleAH }; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::Module& module )
            {
                self.program_group_desc.kind              = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
                self.program_group_desc.hitgroup.moduleAH = module.module;
            }
        )
        .def_prop_rw( "hitgroupEntryFunctionNameAH",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.entryFunctionName1; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::StrOrBytes& name )
            {
                self.program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
                self.entryFunctionName1      = name;
            }
        )
        .def_prop_rw( "hitgroupModuleIS",
            []( pyoptix::ProgramGroupDesc& self )
            { return pyoptix::Module{ self.program_group_desc.hitgroup.moduleIS }; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::Module& module )
            {
                self.program_group_desc.kind              = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
                self.program_group_desc.hitgroup.moduleIS = module.module;
            }
        )
        .def_prop_rw( "hitgroupEntryFunctionNameIS",
            []( pyoptix::ProgramGroupDesc& self )
            { return self.entryFunctionName2; },
            []( pyoptix::ProgramGroupDesc& self, const pyoptix::StrOrBytes& name )
            {
                self.program_group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
                self.entryFunctionName2      = name;
            }
        )
        ;


#if OPTIX_VERSION >= 70400
    nb::class_<pyoptix::ProgramGroupOptions>(m, "ProgramGroupOptions")
        .def(
            nb::init< 
                pyoptix::PayloadType
                >(),
            nb::arg( "payloadType" ) = pyoptix::PayloadType{}
        )
        .def_prop_rw( "payloadType",
            // This doesnt do what you probably want it to so disable it
            //[](const pyoptix::ProgramGroupOptions& self)
            //{ return self.payload_type; },
            nullptr,
            []( pyoptix::ProgramGroupOptions& self, const pyoptix::PayloadType& payload_type )
            {
                self.setPayloadType( payload_type );
            }
        )
        ;
#endif // OPTIX_VERSION >= 70400


    nb::class_<pyoptix::PipelineCompileOptions>(m, "PipelineCompileOptions")
        .def(
            nb::init<
                pyoptix::LooseBool,
                uint32_t,
                int32_t,
                int32_t,
                uint32_t,
                const std::optional<pyoptix::StrOrBytes>&
                IF_OPTIX71( COMMA int32_t )
	    >(),
            nb::arg( "usesMotionBlur" )=false,
            nb::arg( "traversableGraphFlags" )=0u,
            nb::arg( "numPayloadValues" )=0,
            nb::arg( "numAttributeValues" )=0,
            nb::arg( "exceptionFlags" )=0u,
            nb::arg( "pipelineLaunchParamsVariableName" ) = nb::none()
            IF_OPTIX71( COMMA nb::arg( "usesPrimitiveTypeFlags" )=0 )
            )
        .def_prop_rw( "usesMotionBlur",
            [](const pyoptix::PipelineCompileOptions& self)
            { return self.options.usesMotionBlur; },
            [](pyoptix::PipelineCompileOptions& self, pyoptix::LooseBool val)
            { self.options.usesMotionBlur = val; }
        )
        .def_prop_rw( "traversableGraphFlags",
            [](const pyoptix::PipelineCompileOptions& self)
            { return self.options.traversableGraphFlags; },
            [](pyoptix::PipelineCompileOptions& self, uint32_t val)
            { self.options.traversableGraphFlags = val; }
        )
        .def_prop_rw( "numPayloadValues",
            [](const pyoptix::PipelineCompileOptions& self)
            { return self.options.numPayloadValues; },
            [](pyoptix::PipelineCompileOptions& self, int val)
            { self.options.numPayloadValues = val; }
        )
        .def_prop_rw( "numAttributeValues",
            [](const pyoptix::PipelineCompileOptions& self)
            { return self.options.numAttributeValues; },
            [](pyoptix::PipelineCompileOptions& self, int val)
            { self.options.numAttributeValues = val; }
        )
        .def_prop_rw( "exceptionFlags",
            [](const pyoptix::PipelineCompileOptions& self)
            { return self.options.exceptionFlags; },
            [](pyoptix::PipelineCompileOptions& self, uint32_t val)
            { self.options.exceptionFlags = val; }
        )
        .def_rw(
            "pipelineLaunchParamsVariableName",
            &pyoptix::PipelineCompileOptions::pipelineLaunchParamsVariableName
        )
#if OPTIX_VERSION >= 70100
        .def_prop_rw( "usesPrimitiveTypeFlags",
            [](const pyoptix::PipelineCompileOptions& self)
            { return self.options.usesPrimitiveTypeFlags; },
            [](pyoptix::PipelineCompileOptions& self, uint32_t val)
            { self.options.usesPrimitiveTypeFlags = val; }
        )
#endif
        ;
    nb::class_<pyoptix::PipelineLinkOptions>(m, "PipelineLinkOptions")
        .def(
            nb::init<
                uint32_t
#if OPTIX_VERSION < 70700
                COMMA OptixCompileDebugLevel
#endif
        >(),
            nb::arg( "maxTraceDepth" ) = 0u
#if OPTIX_VERSION < 70700
            COMMA nb::arg( "debugLevel"       ) = 
            IF_OPTIX71_ELSE( 
                OPTIX_COMPILE_DEBUG_LEVEL_DEFAULT, OPTIX_COMPILE_DEBUG_LEVEL_LINEINFO 
                )
#endif
            )
        .def_prop_rw( "maxTraceDepth",
            [](const pyoptix::PipelineLinkOptions& self)
            { return self.options.maxTraceDepth; },
            [](pyoptix::PipelineLinkOptions& self, uint32_t val)
            { self.options.maxTraceDepth = val; }
            )
#if OPTIX_VERSION < 70700
        .def_prop_rw( "debugLevel",
            [](const pyoptix::PipelineLinkOptions& self)
            { return self.options.debugLevel; },
            [](pyoptix::PipelineLinkOptions& self, OptixCompileDebugLevel val)
            { self.options.debugLevel = val; }
            )
#endif
        ;

    nb::class_<pyoptix::ShaderBindingTable>(m, "ShaderBindingTable")
        .def(
            nb::init<
                CUdeviceptr,
                CUdeviceptr,
                CUdeviceptr,
                uint32_t,
                uint32_t,
                CUdeviceptr,
                uint32_t,
                uint32_t,
                CUdeviceptr,
                uint32_t,
                uint32_t
                >(),
            nb::arg( "raygenRecord"            ) = 0,
            nb::arg( "exceptionRecord"         ) = 0,
            nb::arg( "missRecordBase"          ) = 0,
            nb::arg( "missRecordStrideInBytes" ) = 0,
            nb::arg( "missRecordCount"         ) = 0,
            nb::arg( "hitgroupRecordBase"          ) = 0,
            nb::arg( "hitgroupRecordStrideInBytes" ) = 0,
            nb::arg( "hitgroupRecordCount"         ) = 0,
            nb::arg( "callablesRecordBase"          ) = 0,
            nb::arg( "callablesRecordStrideInBytes" ) = 0,
            nb::arg( "callablesRecordCount"         ) = 0
            )
        .def_prop_rw( "raygenRecord",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.raygenRecord; },
            [](pyoptix::ShaderBindingTable& self, CUdeviceptr val)
            { self.sbt.raygenRecord = val; }
            )
        .def_prop_rw( "exceptionRecord",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.exceptionRecord; },
            [](pyoptix::ShaderBindingTable& self, CUdeviceptr val)
            { self.sbt.exceptionRecord = val; }
            )
        .def_prop_rw( "missRecordBase",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.missRecordBase; },
            [](pyoptix::ShaderBindingTable& self, CUdeviceptr val)
            { self.sbt.missRecordBase = val; }
            )
        .def_prop_rw( "missRecordStrideInBytes",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.missRecordStrideInBytes; },
            [](pyoptix::ShaderBindingTable& self, uint32_t val)
            { self.sbt.missRecordStrideInBytes = val; }
            )
        .def_prop_rw( "missRecordCount",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.missRecordCount; },
            [](pyoptix::ShaderBindingTable& self, uint32_t val)
            { self.sbt.missRecordCount = val; }
            )
        .def_prop_rw( "hitgroupRecordBase",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.hitgroupRecordBase; },
            [](pyoptix::ShaderBindingTable& self, CUdeviceptr val)
            { self.sbt.hitgroupRecordBase = val; }
            )
        .def_prop_rw( "hitgroupRecordStrideInBytes",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.hitgroupRecordStrideInBytes; },
            [](pyoptix::ShaderBindingTable& self, uint32_t val)
            { self.sbt.hitgroupRecordStrideInBytes = val; }
            )
        .def_prop_rw( "hitgroupRecordCount",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.hitgroupRecordCount; },
            [](pyoptix::ShaderBindingTable& self, uint32_t val)
            { self.sbt.hitgroupRecordCount = val; }
            )
        .def_prop_rw( "callablesRecordBase",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.callablesRecordBase; },
            [](pyoptix::ShaderBindingTable& self, CUdeviceptr val)
            { self.sbt.callablesRecordBase = val; }
            )
        .def_prop_rw( "callablesRecordStrideInBytes",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.callablesRecordStrideInBytes; },
            [](pyoptix::ShaderBindingTable& self, uint32_t val)
            { self.sbt.callablesRecordStrideInBytes = val; }
            )
        .def_prop_rw( "callablesRecordCount",
            [](const pyoptix::ShaderBindingTable& self)
            { return self.sbt.callablesRecordCount; },
            [](pyoptix::ShaderBindingTable& self, uint32_t val)
            { self.sbt.callablesRecordCount = val; }
            )
        ;

    nb::class_<pyoptix::StackSizes>(m, "StackSizes")
        .def(
            nb::init<
                uint32_t,
                uint32_t,
                uint32_t,
                uint32_t,
                uint32_t,
                uint32_t,
                uint32_t
                >(),
            nb::arg( "cssRG" ) = 0,
            nb::arg( "cssMS" ) = 0,
            nb::arg( "cssCH" ) = 0,
            nb::arg( "cssAH" ) = 0,
            nb::arg( "cssIS" ) = 0,
            nb::arg( "cssCC" ) = 0,
            nb::arg( "dssDC" ) = 0
            )
        .def_prop_rw( "cssRG",
            [](const pyoptix::StackSizes& self)         { return self.ss.cssRG; },
            [](pyoptix::StackSizes& self, uint32_t val) { self.ss.cssRG = val;  }
            )
        .def_prop_rw( "cssMS",
            [](const pyoptix::StackSizes& self)         { return self.ss.cssMS; },
            [](pyoptix::StackSizes& self, uint32_t val) { self.ss.cssMS = val;  }
            )
        .def_prop_rw( "cssCH",
            [](const pyoptix::StackSizes& self)         { return self.ss.cssCH; },
            [](pyoptix::StackSizes& self, uint32_t val) { self.ss.cssCH = val;  }
            )
        .def_prop_rw( "cssAH",
            [](const pyoptix::StackSizes& self)         { return self.ss.cssAH; },
            [](pyoptix::StackSizes& self, uint32_t val) { self.ss.cssAH = val;  }
            )
        .def_prop_rw( "cssIS",
            [](const pyoptix::StackSizes& self)         { return self.ss.cssIS; },
            [](pyoptix::StackSizes& self, uint32_t val) { self.ss.cssIS = val;  }
            )
        .def_prop_rw( "cssCC",
            [](const pyoptix::StackSizes& self)         { return self.ss.cssCC; },
            [](pyoptix::StackSizes& self, uint32_t val) { self.ss.cssCC = val;  }
            )
        .def_prop_rw( "cssRG",
            [](const pyoptix::StackSizes& self)         { return self.ss.cssRG; },
            [](pyoptix::StackSizes& self, uint32_t val) { self.ss.cssRG = val;  }
            )
        ;

#if OPTIX_VERSION >= 70100
    nb::class_<pyoptix::BuiltinISOptions>(m, "BuiltinISOptions")
        .def(
            nb::init<
                OptixPrimitiveType, 
                pyoptix::LooseBool
                IF_OPTIX74( COMMA uint32_t )
                IF_OPTIX74( COMMA uint32_t )
            >(),
            nb::arg( "builtinISModuleType"                   ) = OPTIX_PRIMITIVE_TYPE_TRIANGLE,
            nb::arg( "usesMotionBlur"                        ) = false
            IF_OPTIX74( COMMA nb::arg( "buildFlags"          ) = 0 )
            IF_OPTIX74( COMMA nb::arg( "curveEndcapFlags"    ) = 0 )
            )
        .def_prop_rw( "builtinISModuleType",
            [](const pyoptix::BuiltinISOptions& self)
            { return self.options.builtinISModuleType; },
            [](pyoptix::BuiltinISOptions& self, OptixPrimitiveType val )
            { self.options.builtinISModuleType = val; }
        )
        .def_prop_rw( "usesMotionBlur",
            [](const pyoptix::BuiltinISOptions& self)
            { return self.options.usesMotionBlur; },
            [](pyoptix::BuiltinISOptions& self, pyoptix::LooseBool val )
            { self.options.usesMotionBlur = val; }
        )
#if OPTIX_VERSION >= 70400
        .def_prop_rw( "buildFlags",
            [](const pyoptix::BuiltinISOptions& self)
            { return self.options.buildFlags; },
            [](pyoptix::BuiltinISOptions& self, uint32_t val )
            { self.options.buildFlags = val; }
        )
        .def_prop_rw( "curveEndcapFlags",
            [](const pyoptix::BuiltinISOptions& self)
            { return self.options.curveEndcapFlags; },
            [](pyoptix::BuiltinISOptions& self, uint32_t val )
            { self.options.curveEndcapFlags = val; }
        )
#endif // OPTIX_VERSION >= 70400
        ;
#endif // OPTIX_VERSION >= 70100

    
    // OptixTraversableHandle is a typedef for an integer, and nanobind does not allow
    // a class to be bound to a type that its integer caster already handles.
    // Handles are plain Python ints everywhere in this API, so this class has no use
    // beyond keeping the optix.TraversableHandle name available.
    nb::class_<pyoptix::TraversableHandle>(m, "TraversableHandle")
        .def( nb::init<>() )
        ;


    //--------------------------------------------------------------------------
    //
    // Behavior that pybind11 provided and nanobind does not. This runs after all
    // classes and enums are registered.
    //
    //--------------------------------------------------------------------------
    {
        nb::object enum_base = nb::module_::import_( "enum" ).attr( "Enum" );
        // Copy the items, because the module namespace is modified in the loop
        nb::list   items     = nb::list( m.attr( "__dict__" ).attr( "items" )() );

        for( nb::handle item : items )
        {
            nb::object value = nb::borrow( item[1] );
            if( !PyType_Check( value.ptr() ) )
                continue;

            if( PyObject_IsSubclass( value.ptr(), enum_base.ptr() ) == 1 )
            {
                // pybind11's export_values() exported every enumerator. nanobind's skips
                // the ones that alias the value of an earlier enumerator, as Python's enum
                // module does, e.g. the several PAYLOAD_SEMANTICS_*_NONE that are all 0.
                // They are still members of the enum. Export them too.
                nb::list members = nb::list( value.attr( "__members__" ).attr( "items" )() );
                for( nb::handle member : members )
                {
                    nb::str name = nb::borrow<nb::str>( member[0] );
                    if( !nb::hasattr( m, name.c_str() ) )
                        m.attr( name.c_str() ) = member[1];
                }
            }
            else
            {
                // A class that defines __eq__ but not __hash__ is unhashable in Python.
                // Types created from C++ do not get that rule applied automatically, and
                // would be hashed by identity while being compared by value.
                nb::object type_dict = value.attr( "__dict__" );
                const bool has_eq    = nb::cast<bool>( type_dict.attr( "__contains__" )( "__eq__" ) );
                const bool has_hash  = nb::cast<bool>( type_dict.attr( "__contains__" )( "__hash__" ) );
                if( has_eq && !has_hash )
                    value.attr( "__hash__" ) = nb::none();
            }
        }
    }
}

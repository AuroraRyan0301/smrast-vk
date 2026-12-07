// test_bucket_a.cpp — Comprehensive Bucket A Conformance & GT Parity Test Suite
// Compares RTX PRO 5000 Native HW Vulkan GT vs RTX SmRast-VK vs H20 SmRast-VK.
//
// Usage:
//   ./build/test_bucket_a                      # self-check assertions only
//   ./build/test_bucket_a --dump-gt <dir>      # self-check + dump GT reference bins
//   ./build/test_bucket_a --verify-gt <dir>    # self-check + exact compare vs GT bins
//
// Wave A1 tests:
//   A1_01_barycentric             VK_KHR_fragment_shader_barycentric (BaryCoord, NoPersp, PerVertex, CW/CCW, Strip, LastPV)
//   A1_02_depth_bias_control      VK_EXT_depth_bias_control (FORMAT vs FORCE_UNORM vs FLOAT on D32F)
//   A1_03_color_write_enable      VK_EXT_color_write_enable (static + dynamic MRT write masks + depth preserved)
//   A1_04_multi_draw              VK_EXT_multi_draw (DrawMulti + DrawMultiIndexed custom stride + pVertexOffset)
//   A1_05_discard_rectangles      VK_EXT_discard_rectangles v2 (INCLUSIVE/EXCLUSIVE + dynamic toggle + depth-only)
//   A1_06_alpha_to_one            core alphaToOne (4x MSAA alpha forced to 1.0 before blend)
//   A1_07_variable_multisample    core variableMultisampleRate (attachmentless 4x MSAA sampleShading)
//   A1_08_queries_pstats_pgen     pipelineStatisticsQuery + inheritedQueries + VK_EXT_primitives_generated_query + CopyQueryPoolResults
//   A1_09_nested_cb               VK_EXT_nested_command_buffer (3-level nested secondary CBs + simultaneous reuse)
//   A1_10_vertex_input_dynamic    VK_EXT_vertex_input_dynamic_state (pVertexInputState=null, switching layouts + instancing)
// Wave A2 tests:
//   A2_01_conservative_rast       VK_EXT_conservative_rasterization (OVERESTIMATE + extra + UNDERESTIMATE + FullyCovered)
//   A2_02_sample_locations        VK_EXT_sample_locations (1x static+dynamic, 4x clustered vs split, MultisampleProps)
//   A2_03_fragment_interlock      VK_EXT_fragment_shader_interlock (16 overlapping tris strict ordered non-commutative RMW)
//   A2_04_post_depth_coverage     VK_EXT_post_depth_coverage (4x MSAA early-Z partial sample occlusion -> gl_SampleMaskIn[0])
//   A2_05_fragment_shading_rate   VK_KHR_fragment_shading_rate (Attachment R8_UINT + Dynamic + Primitive + Combiners + Fine Depth)
//   A2_06_blend_op_advanced       VK_EXT_blend_operation_advanced (16 ops: Porter-Duff, RGB, HSL, Disjoint/Conjoint, Coherent 2-tri)
//   A2_07_dyn_rendering_local_rd  VK_KHR_dynamic_rendering_local_read (AttachmentLocations swap + BY_REGION barrier + subpassLoad)
// Wave A3 tests:
//   A3_01_mesh_shader             VK_EXT_mesh_shader (Task+Mesh amplification, payload, perprimitiveEXT, CullPrimitive, Indirect/Count, VRS, Queries)
//   A3_02_rt_maintenance1         VK_KHR_ray_tracing_maintenance1 + RT Pipeline (TraceRays + Indirect + Indirect2 + AS Size/Ptr Queries)
//   A3_03_rt_position_fetch       VK_KHR_ray_tracing_position_fetch (RayQuery + RT Pipeline RCHIT exact triangle vertex positions)
//   A3_04_opacity_micromap        VK_EXT_opacity_micromap (subdiv 1 & 2 Bird-Curve 0xA659, 4-state + Force2State, special indices -1..-4, host+dev build)
//   A3_05_rt_invocation_reorder   VK_NV_ray_tracing_invocation_reorder (hitObjectNV TraceRay/IsHit/IsMiss/IsEmpty/Getters/reorderThreadNV/ExecuteShader)
// Wave A4 tests:
//   A4_01_compute_derivatives     VK_KHR_compute_shader_derivatives (genuine SPV_KHR Quads + Linear dFdx/dFdy/fwidth in Compute)
//   A4_02_quad_ctrl_reconv        VK_KHR_shader_quad_control + VK_KHR_shader_maximal_reconvergence (convergent + divergent QuadAll/QuadAny)
//   A4_03_rotate_expect_fc2       VK_KHR_shader_subgroup_rotate (unclustered+clustered+neg delta+vec4) + expect_assume + float_controls2
//   A4_04_cooperative_matrix      VK_KHR_cooperative_matrix (16x16x16 FP16*FP16+FP32->FP32 Row+ColMajor on Blackwell/Hopper Tensor Cores)
//   A4_05_af_partitioned_sm       VK_EXT_shader_atomic_float (f32/f64 atomicAdd) + VK_NV_shader_subgroup_partitioned + VK_NV_shader_sm_builtins

#include <vulkan/vulkan.h>
#ifndef VK_KHR_dynamic_rendering_local_read
#define VK_KHR_dynamic_rendering_local_read 1
#define VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME "VK_KHR_dynamic_rendering_local_read"
#define VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR ((VkImageLayout)1000232000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR ((VkStructureType)1000232000)
#define VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR ((VkStructureType)1000232001)
#define VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR ((VkStructureType)1000232002)
typedef struct VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 dynamicRenderingLocalRead;
} VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR;
typedef struct VkRenderingAttachmentLocationInfoKHR {
    VkStructureType sType; const void* pNext; uint32_t colorAttachmentCount; const uint32_t* pColorAttachmentLocations;
} VkRenderingAttachmentLocationInfoKHR;
typedef struct VkRenderingInputAttachmentIndexInfoKHR {
    VkStructureType sType; const void* pNext; uint32_t colorAttachmentCount;
    const uint32_t* pColorAttachmentInputIndices; const uint32_t* pDepthInputAttachmentIndex; const uint32_t* pStencilInputAttachmentIndex;
} VkRenderingInputAttachmentIndexInfoKHR;
typedef void (VKAPI_PTR *PFN_vkCmdSetRenderingAttachmentLocationsKHR)(VkCommandBuffer, const VkRenderingAttachmentLocationInfoKHR*);
typedef void (VKAPI_PTR *PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)(VkCommandBuffer, const VkRenderingInputAttachmentIndexInfoKHR*);
#endif
#ifndef VK_KHR_compute_shader_derivatives
#define VK_KHR_compute_shader_derivatives 1
#define VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME "VK_KHR_compute_shader_derivatives"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR   ((VkStructureType)1000201000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR ((VkStructureType)1000511000)
typedef VkPhysicalDeviceComputeShaderDerivativesFeaturesNV VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR;
typedef struct VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR {
    VkStructureType sType; void* pNext; VkBool32 meshAndTaskShaderDerivatives;
} VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR;
#endif
#ifndef VK_KHR_shader_quad_control
#define VK_KHR_shader_quad_control 1
#define VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME "VK_KHR_shader_quad_control"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR ((VkStructureType)1000235000)
typedef struct VkPhysicalDeviceShaderQuadControlFeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 shaderQuadControl;
} VkPhysicalDeviceShaderQuadControlFeaturesKHR;
#endif
#ifndef VK_KHR_shader_maximal_reconvergence
#define VK_KHR_shader_maximal_reconvergence 1
#define VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME "VK_KHR_shader_maximal_reconvergence"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR ((VkStructureType)1000434000)
typedef struct VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 shaderMaximalReconvergence;
} VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR;
#endif
#ifndef VK_KHR_shader_float_controls2
#define VK_KHR_shader_float_controls2 1
#define VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME "VK_KHR_shader_float_controls2"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR ((VkStructureType)1000528000)
typedef struct VkPhysicalDeviceShaderFloatControls2FeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 shaderFloatControls2;
} VkPhysicalDeviceShaderFloatControls2FeaturesKHR;
#endif
#ifndef VK_KHR_shader_subgroup_rotate
#define VK_KHR_shader_subgroup_rotate 1
#define VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME "VK_KHR_shader_subgroup_rotate"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR ((VkStructureType)1000416000)
#define VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR           ((VkSubgroupFeatureFlagBits)0x00000200)
#define VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR ((VkSubgroupFeatureFlagBits)0x00000400)
typedef struct VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 shaderSubgroupRotate; VkBool32 shaderSubgroupRotateClustered;
} VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR;
#endif
#ifndef VK_KHR_shader_expect_assume
#define VK_KHR_shader_expect_assume 1
#define VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME "VK_KHR_shader_expect_assume"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR ((VkStructureType)1000544000)
typedef struct VkPhysicalDeviceShaderExpectAssumeFeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 shaderExpectAssume;
} VkPhysicalDeviceShaderExpectAssumeFeaturesKHR;
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <atomic>
#include <algorithm>
#include <sys/stat.h>
#include <unistd.h>

#define VK_CHK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VK ERR %d at %s:%d\n", (int)_r, __FILE__, __LINE__); exit(1); } } while (0)

static std::string g_dump_dir;
static std::string g_verify_dir;
static int g_pass_cnt = 0;
static int g_fail_cnt = 0;
static std::atomic<int> g_tmp_id{0};

static void ensure_dir(const std::string& d) {
    if (!d.empty()) mkdir(d.c_str(), 0755);
}

static uint64_t fnv1a_str(const char* a, const char* b) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char* p = (const unsigned char*)a; *p; ++p) { h ^= *p; h *= 0x100000001b3ULL; }
    h ^= 0xFFu; h *= 0x100000001b3ULL;
    for (const unsigned char* p = (const unsigned char*)b; *p; ++p) { h ^= *p; h *= 0x100000001b3ULL; }
    return h;
}

static std::vector<uint32_t> compile_glsl(const char* src, const char* stage) {
    char hbuf[32];
    snprintf(hbuf, sizeof(hbuf), "spv_%016llx.spv", (unsigned long long)fnv1a_str(stage, src));
    if (!g_verify_dir.empty()) {
        std::string cached = g_verify_dir + "/" + hbuf;
        FILE* cf = fopen(cached.c_str(), "rb");
        if (cf) {
            fseek(cf, 0, SEEK_END);
            size_t sz = (size_t)ftell(cf);
            fseek(cf, 0, SEEK_SET);
            std::vector<uint32_t> spv(sz / 4);
            if (sz > 0 && fread(spv.data(), 1, sz, cf) == sz) { fclose(cf); return spv; }
            fclose(cf);
        }
    }
    int id = g_tmp_id.fetch_add(1);
    std::string in_p = "/tmp/sm_ba_tmp_" + std::to_string(getpid()) + "_" + std::to_string(id) + "." + stage;
    std::string out_p = "/tmp/sm_ba_tmp_" + std::to_string(getpid()) + "_" + std::to_string(id) + ".spv";
    FILE* f = fopen(in_p.c_str(), "wb");
    if (!f) { fprintf(stderr, "fopen failed %s\n", in_p.c_str()); exit(1); }
    fwrite(src, 1, strlen(src), f);
    fclose(f);
    const char* glslang = getenv("GLSLANG_BIN");
    if (!glslang || !glslang[0]) glslang = "glslangValidator";
    std::string cmd = std::string(glslang) + " --target-env vulkan1.3 -V " + in_p + " -o " + out_p + " >/dev/null";
    if (system(cmd.c_str()) != 0) {
        fprintf(stderr, "glslangValidator FAILED (%s):\n%s\n", stage, src);
        std::string cmd2 = std::string(glslang) + " --target-env vulkan1.3 -V " + in_p + " -o " + out_p;
        int ign = system(cmd2.c_str()); (void)ign;
        exit(1);
    }
    f = fopen(out_p.c_str(), "rb");
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv(sz / 4);
    if (fread(spv.data(), 1, sz, f) != sz) { fprintf(stderr, "fread spv failed\n"); exit(1); }
    fclose(f);
    remove(in_p.c_str());
    remove(out_p.c_str());
    if (!g_dump_dir.empty()) {
        std::string cached = g_dump_dir + "/" + hbuf;
        FILE* cf = fopen(cached.c_str(), "wb");
        if (cf) { fwrite(spv.data(), 1, sz, cf); fclose(cf); }
    }
    return spv;
}

static VkShaderModule make_mod(VkDevice dev, const char* src, const char* stage) {
    auto spv = compile_glsl(src, stage);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHK(vkCreateShaderModule(dev, &ci, nullptr, &m));
    return m;
}

static bool gt_compare_u8(const char* name, const uint8_t* data, size_t nbytes, int tol = 1) {
    if (!g_dump_dir.empty()) {
        std::string p = g_dump_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "wb");
        if (!f) { fprintf(stderr, "FAIL: cannot write GT %s\n", p.c_str()); return false; }
        fwrite(data, 1, nbytes, f);
        fclose(f);
        printf("  [GT-DUMP] %s (%zu bytes)\n", name, nbytes);
        return true;
    }
    if (!g_verify_dir.empty()) {
        std::string p = g_verify_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "  [GT-ERR] missing GT file %s\n", p.c_str()); return false; }
        std::vector<uint8_t> ref(nbytes);
        size_t got = fread(ref.data(), 1, nbytes, f);
        fclose(f);
        if (got != nbytes) { fprintf(stderr, "  [GT-ERR] size mismatch %s: got %zu vs %zu\n", name, got, nbytes); return false; }
        int max_d = 0;
        size_t mism = 0, exact_mism = 0;
        size_t first_idx = 0;
        for (size_t i = 0; i < nbytes; ++i) {
            int d = std::abs((int)data[i] - (int)ref[i]);
            if (d > 0) exact_mism++;
            if (d > max_d) max_d = d;
            if (d > tol) {
                if (mism == 0) first_idx = i;
                mism++;
            }
        }
        printf("  [GT-CMP] %-28s max_diff=%d exact_mism=%zu/%zu over_tol(%d)=%zu",
               name, max_d, exact_mism, nbytes, tol, mism);
        if (mism > 0) {
            printf(" FIRST@byte %zu: got=%u ref=%u\n", first_idx, data[first_idx], ref[first_idx]);
            return false;
        }
        printf(" OK\n");
    }
    return true;
}

static bool gt_compare_f32(const char* name, const float* data, size_t nfloats, float tol = 1e-5f) {
    size_t nbytes = nfloats * sizeof(float);
    if (!g_dump_dir.empty()) {
        std::string p = g_dump_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "wb");
        if (!f) { fprintf(stderr, "FAIL: cannot write GT %s\n", p.c_str()); return false; }
        fwrite(data, 1, nbytes, f);
        fclose(f);
        printf("  [GT-DUMP] %s (%zu floats)\n", name, nfloats);
        return true;
    }
    if (!g_verify_dir.empty()) {
        std::string p = g_verify_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "  [GT-ERR] missing GT file %s\n", p.c_str()); return false; }
        std::vector<float> ref(nfloats);
        size_t got = fread(ref.data(), 1, nbytes, f);
        fclose(f);
        if (got != nbytes) { fprintf(stderr, "  [GT-ERR] size mismatch %s\n", name); return false; }
        float max_d = 0.0f;
        size_t mism = 0, first_i = 0;
        for (size_t i = 0; i < nfloats; ++i) {
            float d = std::fabs(data[i] - ref[i]);
            if (std::isnan(d) || d > max_d) max_d = d;
            if (std::isnan(d) || d > tol) {
                if (mism == 0) first_i = i;
                mism++;
            }
        }
        printf("  [GT-CMP] %-28s max_diff=%.7g over_tol(%.1e)=%zu/%zu",
               name, max_d, tol, mism, nfloats);
        if (mism > 0) {
            printf(" FIRST@%zu: got=%.7g ref=%.7g\n", first_i, data[first_i], ref[first_i]);
            return false;
        }
        printf(" OK\n");
    }
    return true;
}

static bool gt_compare_u32(const char* name, const uint32_t* data, size_t n) {
    size_t nbytes = n * sizeof(uint32_t);
    if (!g_dump_dir.empty()) {
        std::string p = g_dump_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "wb");
        fwrite(data, 1, nbytes, f);
        fclose(f);
        printf("  [GT-DUMP] %s (%zu u32s)\n", name, n);
        return true;
    }
    if (!g_verify_dir.empty()) {
        std::string p = g_verify_dir + "/" + name + ".bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "  [GT-ERR] missing GT file %s\n", p.c_str()); return false; }
        std::vector<uint32_t> ref(n);
        size_t got = fread(ref.data(), 1, nbytes, f);
        fclose(f);
        if (got != nbytes) return false;
        size_t mism = 0, first_i = 0;
        for (size_t i = 0; i < n; ++i) {
            if (data[i] != ref[i]) {
                if (mism == 0) first_i = i;
                mism++;
            }
        }
        printf("  [GT-CMP] %-28s mism=%zu/%zu", name, mism, n);
        if (mism > 0) {
            printf(" FIRST@%zu: got=0x%x ref=0x%x\n", first_i, data[first_i], ref[first_i]);
            return false;
        }
        printf(" EXACT\n");
    }
    return true;
}

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    bool has_dbias_float = false;

    // Wave A1 function pointers
    PFN_vkCmdSetDepthBias2EXT pfnCmdSetDepthBias2EXT = nullptr;
    PFN_vkCmdSetColorWriteEnableEXT pfnCmdSetColorWriteEnableEXT = nullptr;
    PFN_vkCmdDrawMultiEXT pfnCmdDrawMultiEXT = nullptr;
    PFN_vkCmdDrawMultiIndexedEXT pfnCmdDrawMultiIndexedEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleEXT pfnCmdSetDiscardRectangleEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleEnableEXT pfnCmdSetDiscardRectangleEnableEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleModeEXT pfnCmdSetDiscardRectangleModeEXT = nullptr;
    PFN_vkCmdSetVertexInputEXT pfnCmdSetVertexInputEXT = nullptr;
    PFN_vkCmdBeginQueryIndexedEXT pfnCmdBeginQueryIndexedEXT = nullptr;
    PFN_vkCmdEndQueryIndexedEXT pfnCmdEndQueryIndexedEXT = nullptr;

    // Wave A2 function pointers & capability flags
    PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT pfnGetPhysicalDeviceMultisamplePropertiesEXT = nullptr;
    PFN_vkCmdSetSampleLocationsEXT pfnCmdSetSampleLocationsEXT = nullptr;
    PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR pfnGetPhysicalDeviceFragmentShadingRatesKHR = nullptr;
    PFN_vkCmdSetFragmentShadingRateKHR pfnCmdSetFragmentShadingRateKHR = nullptr;
    PFN_vkCmdSetRenderingAttachmentLocationsKHR pfnCmdSetRenderingAttachmentLocationsKHR = nullptr;
    PFN_vkCmdSetRenderingInputAttachmentIndicesKHR pfnCmdSetRenderingInputAttachmentIndicesKHR = nullptr;
    bool has_cons_under = false;
    bool has_cons_fully_cov = false;
    float max_cons_extra = 0.0f;

    // Wave A3 function pointers & RT properties
    PFN_vkCmdDrawMeshTasksEXT pfnCmdDrawMeshTasksEXT = nullptr;
    PFN_vkCmdDrawMeshTasksIndirectEXT pfnCmdDrawMeshTasksIndirectEXT = nullptr;
    PFN_vkCmdDrawMeshTasksIndirectCountEXT pfnCmdDrawMeshTasksIndirectCountEXT = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR pfnGetASBuildSizes = nullptr;
    PFN_vkCreateAccelerationStructureKHR pfnCreateAS = nullptr;
    PFN_vkDestroyAccelerationStructureKHR pfnDestroyAS = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR pfnGetASAddr = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR pfnCmdBuildAS = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR pfnCmdWriteASProps = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR pfnCreateRTPipes = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR pfnGetRTGroupHandles = nullptr;
    PFN_vkCmdTraceRaysKHR pfnCmdTraceRays = nullptr;
    PFN_vkCmdTraceRaysIndirectKHR pfnCmdTraceRaysInd = nullptr;
    PFN_vkCmdTraceRaysIndirect2KHR pfnCmdTraceRaysInd2 = nullptr;
    PFN_vkGetMicromapBuildSizesEXT pfnGetMMBuildSizes = nullptr;
    PFN_vkCreateMicromapEXT pfnCreateMM = nullptr;
    PFN_vkDestroyMicromapEXT pfnDestroyMM = nullptr;
    PFN_vkCmdBuildMicromapsEXT pfnCmdBuildMM = nullptr;
    PFN_vkBuildMicromapsEXT pfnBuildMM = nullptr;
    PFN_vkCmdWriteMicromapsPropertiesEXT pfnCmdWriteMMProps = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR pfnGetCoopMatPropsKHR = nullptr;
    uint32_t rt_handle_sz = 32u;
    uint32_t rt_handle_align = 32u;
    uint32_t rt_base_align = 64u;
    bool has_omm_host_cmds = false;
};

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    fprintf(stderr, "No memory type matching bits=0x%x req=0x%x\n", bits, req);
    exit(1);
}

struct ImgObj {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags asp = 0;
};

struct BufObj {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* ptr = nullptr;
    VkDeviceSize sz = 0;
    uint64_t bda = 0;
};

static ImgObj make_img(VkCtx& c, uint32_t w, uint32_t h, VkFormat fmt,
                       VkImageUsageFlags usage, VkImageAspectFlags asp,
                       VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT) {
    ImgObj o; o.w = w; o.h = h; o.fmt = fmt; o.asp = asp;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, {w, h, 1}, 1, 1,
                         samples, VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    VK_CHK(vkCreateImage(c.dev, &ci, nullptr, &o.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(c.dev, o.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem(c.pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VK_CHK(vkAllocateMemory(c.dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindImageMemory(c.dev, o.img, o.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                             o.img, VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {asp, 0, 1, 0, 1}};
    VK_CHK(vkCreateImageView(c.dev, &vi, nullptr, &o.view));
    return o;
}

static void destroy_img(VkCtx& c, ImgObj& o) {
    if (o.view) vkDestroyImageView(c.dev, o.view, nullptr);
    if (o.img)  vkDestroyImage(c.dev, o.img, nullptr);
    if (o.mem)  vkFreeMemory(c.dev, o.mem, nullptr);
    o = {};
}

static BufObj make_buf(VkCtx& c, VkDeviceSize sz, VkBufferUsageFlags usage, const void* init_data = nullptr) {
    BufObj o; o.sz = sz;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE};
    VK_CHK(vkCreateBuffer(c.dev, &ci, nullptr, &o.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(c.dev, o.buf, &mr);
    bool want_bda = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0;
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, want_bda ? &afi : nullptr, mr.size,
                            find_mem(c.pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    VK_CHK(vkAllocateMemory(c.dev, &ai, nullptr, &o.mem));
    VK_CHK(vkBindBufferMemory(c.dev, o.buf, o.mem, 0));
    VK_CHK(vkMapMemory(c.dev, o.mem, 0, sz, 0, &o.ptr));
    if (init_data) memcpy(o.ptr, init_data, (size_t)sz);
    else memset(o.ptr, 0, (size_t)sz);
    if (want_bda) {
        VkBufferDeviceAddressInfo bdi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, o.buf};
        o.bda = vkGetBufferDeviceAddress(c.dev, &bdi);
    }
    return o;
}

static void destroy_buf(VkCtx& c, BufObj& o) {
    if (o.ptr) vkUnmapMemory(c.dev, o.mem);
    if (o.buf) vkDestroyBuffer(c.dev, o.buf, nullptr);
    if (o.mem) vkFreeMemory(c.dev, o.mem, nullptr);
    o = {};
}

static VkCommandBuffer begin_one_time(VkCtx& c) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, c.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHK(vkAllocateCommandBuffers(c.dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_CHK(vkBeginCommandBuffer(cb, &bi));
    return cb;
}

static void end_and_wait(VkCtx& c, VkCommandBuffer cb) {
    VK_CHK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
    VK_CHK(vkQueueSubmit(c.q, 1, &si, VK_NULL_HANDLE));
    VK_CHK(vkQueueWaitIdle(c.q));
    vkFreeCommandBuffers(c.dev, c.cp, 1, &cb);
}

static void readback_img(VkCtx& c, const ImgObj& img, VkImageLayout cur_layout, void* dst, size_t nbytes) {
    BufObj staging = make_buf(c, nbytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkCommandBuffer cb = begin_one_time(c);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT, cur_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img.img, {img.asp, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    VkBufferImageCopy reg{};
    reg.imageSubresource = {img.asp, 0, 0, 1};
    reg.imageExtent = {img.w, img.h, 1};
    vkCmdCopyImageToBuffer(cb, img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buf, 1, &reg);
    end_and_wait(c, cb);
    memcpy(dst, staging.ptr, nbytes);
    destroy_buf(c, staging);
}

static VkRenderPass make_rp_color_depth(VkCtx& c, uint32_t num_color, VkFormat color_fmt,
                                        bool has_depth, VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT,
                                        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                                        bool resolve = false) {
    std::vector<VkAttachmentDescription> atts;
    std::vector<VkAttachmentReference> crefs, rrefs;
    for (uint32_t i = 0; i < num_color; ++i) {
        VkAttachmentDescription a{};
        a.format = color_fmt;
        a.samples = samples;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.storeOp = resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        crefs.push_back({(uint32_t)atts.size(), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
        atts.push_back(a);
    }
    if (resolve) {
        for (uint32_t i = 0; i < num_color; ++i) {
            VkAttachmentDescription a{};
            a.format = color_fmt;
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            rrefs.push_back({(uint32_t)atts.size(), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
            atts.push_back(a);
        }
    }
    VkAttachmentReference dref{};
    if (has_depth) {
        VkAttachmentDescription d{};
        d.format = depth_fmt;
        d.samples = samples;
        d.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        d.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        d.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        d.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        d.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        d.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dref = {(uint32_t)atts.size(), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        atts.push_back(d);
    }
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = (uint32_t)crefs.size();
    sp.pColorAttachments = crefs.empty() ? nullptr : crefs.data();
    sp.pResolveAttachments = rrefs.empty() ? nullptr : rrefs.data();
    sp.pDepthStencilAttachment = has_depth ? &dref : nullptr;

    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0,
        (uint32_t)atts.size(), atts.empty() ? nullptr : atts.data(), 1, &sp, 0, nullptr};
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass(c.dev, &rpci, nullptr, &rp));
    return rp;
}

static VkFramebuffer make_fb(VkCtx& c, VkRenderPass rp, const std::vector<VkImageView>& views, uint32_t w, uint32_t h) {
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp,
        (uint32_t)views.size(), views.empty() ? nullptr : views.data(), w, h, 1};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHK(vkCreateFramebuffer(c.dev, &ci, nullptr, &fb));
    return fb;
}

static void record_test(const char* name, bool ok) {
    if (ok) { printf("[PASS] %s\n", name); g_pass_cnt++; }
    else    { printf("[FAIL] %s\n", name); g_fail_cnt++; }
}

// ============================================================================
// A1_01: VK_KHR_fragment_shader_barycentric
// ============================================================================
static void test_a1_01_barycentric(VkCtx& c) {
    const uint32_t W = 128, H = 128;
    ImgObj color = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {color.view}, W, H);

    // 4 quadrants:
    //   Q0 (TL): TRIANGLE_LIST, CCW, perspective w=(1.0, 2.5, 0.7), output gl_BaryCoordEXT
    //   Q1 (TR): TRIANGLE_LIST, CW,  perspective w=(1.0, 2.5, 0.7), output gl_BaryCoordNoPerspEXT
    //   Q2 (BL): TRIANGLE_STRIP (4 verts = 2 tris), CCW, output PerVertexEXT non-symmetric mix
    //   Q3 (BR): TRIANGLE_LIST, LAST_VERTEX provoking mode, output v_pv[0] (provoking vertex!)
    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) out vec3 v_col;
void main() {
    if (pc.mode == 0u || pc.mode == 1u) {
        // Slanted perspective triangle (distinct w per vertex!)
        vec4 pts[3];
        if (pc.mode == 0u) {
            pts[0] = vec4(-0.8 * 1.0, -0.8 * 1.0, 0.2 * 1.0, 1.0);
            pts[1] = vec4( 0.8 * 2.5, -0.6 * 2.5, 0.5 * 2.5, 2.5);
            pts[2] = vec4(-0.1 * 0.7,  0.85 * 0.7, 0.8 * 0.7, 0.7);
        } else {
            // Reversed winding for CW frontFace test
            pts[0] = vec4(-0.8 * 1.0, -0.8 * 1.0, 0.2 * 1.0, 1.0);
            pts[1] = vec4(-0.1 * 0.7,  0.85 * 0.7, 0.8 * 0.7, 0.7);
            pts[2] = vec4( 0.8 * 2.5, -0.6 * 2.5, 0.5 * 2.5, 2.5);
        }
        gl_Position = pts[gl_VertexIndex];
        v_col = vec3(float(gl_VertexIndex == 0), float(gl_VertexIndex == 1), float(gl_VertexIndex == 2));
    } else if (pc.mode == 2u) {
        // TRIANGLE_STRIP: 4 verts -> tri 0 = (0,1,2), tri 1 = (1,3,2) in VK_FALSE provoking order
        vec2 p[4] = vec2[4](vec2(-0.85, -0.85), vec2(0.85, -0.85), vec2(-0.85, 0.85), vec2(0.85, 0.85));
        vec3 col[4] = vec3[4](vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(1.0, 1.0, 0.0));
        gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
        v_col = col[gl_VertexIndex];
    } else {
        // TRIANGLE_LIST with LAST_VERTEX provoking: v0=red, v1=green, v2=blue -> provoking is v2=blue!
        vec2 p[3] = vec2[3](vec2(-0.85, -0.85), vec2(0.85, -0.85), vec2(0.0, 0.85));
        vec3 col[3] = vec3[3](vec3(1.0, 0.1, 0.1), vec3(0.1, 1.0, 0.1), vec3(0.1, 0.2, 1.0));
        gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
        v_col = col[gl_VertexIndex];
    }
}
)";
    const char* fs_src = R"(#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) pervertexEXT in vec3 v_col[];
layout(location = 0) out vec4 out_c;
void main() {
    if (pc.mode == 0u) {
        out_c = vec4(gl_BaryCoordEXT, 1.0);
    } else if (pc.mode == 1u) {
        out_c = vec4(gl_BaryCoordNoPerspEXT, 1.0);
    } else if (pc.mode == 2u) {
        // Strictly non-symmetric weights on PerVertexEXT[0,1,2] + barycentric blend
        vec3 c = v_col[0] * 0.55 + v_col[1] * 0.30 + v_col[2] * 0.15;
        out_c = vec4(mix(c, gl_BaryCoordEXT, 0.25), 1.0);
    } else {
        // LAST_VERTEX provoking: v_col[0] must be vertex 2 (blue), v_col[1]=v0 (red), v_col[2]=v1 (green)
        out_c = vec4(v_col[0] * 0.7 + v_col[1] * 0.2 + v_col[2] * 0.1, 1.0);
    }
}
)";

    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkDynamicState dyns[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyns};

    auto make_pipe = [&](VkPrimitiveTopology topo, VkFrontFace ff, VkProvokingVertexModeEXT pvm) {
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, topo, VK_FALSE};
        VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT, nullptr, pvm};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, &pv, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, ff, VK_FALSE, 0, 0, 0, 1.0f};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages,
            &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &ds, pl, rp, 0};
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };

    VkPipeline p0 = make_pipe(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
    VkPipeline p1 = make_pipe(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FRONT_FACE_CLOCKWISE, VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
    VkPipeline p2 = make_pipe(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
    VkPipeline p3 = make_pipe(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    auto draw_quad = [&](VkPipeline p, uint32_t mode, uint32_t ox, uint32_t oy, uint32_t vc) {
        VkViewport v{(float)ox, (float)oy, 64.0f, 64.0f, 0.0f, 1.0f};
        VkRect2D sc{{(int32_t)ox, (int32_t)oy}, {64, 64}};
        vkCmdSetViewport(cmd, 0, 1, &v);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &mode);
        vkCmdDraw(cmd, vc, 1, 0, 0);
    };
    draw_quad(p0, 0, 0,  0,  3);
    draw_quad(p1, 1, 64, 0,  3);
    draw_quad(p2, 2, 0,  64, 4);
    draw_quad(p3, 3, 64, 64, 3);

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    // Self-check Q3 (TRIANGLE_LIST + LAST_VERTEX provoking): Vulkan spec keeps PerVertexEXT[0,1,2]=(v0,v1,v2)!
    // v0=(1.0,0.1,0.1)*0.7 + v1*(0.2) + v2*(0.1) = (0.73, 0.29, 0.19) = (186, 74, 48)
    const uint8_t* q3p = &pix[(96 * W + 96) * 4];
    bool ok = (q3p[0] > 160 && q3p[1] < 100 && q3p[2] < 100);
    if (!ok) printf("  [ERR] Q3 LAST_VERTEX center=(%u,%u,%u)\n", q3p[0], q3p[1], q3p[2]);
    // Self-check Q0 center pixel (32, 32): barycentric sum ~ 255
    const uint8_t* q0p = &pix[(32 * W + 32) * 4];
    int bsum = (int)q0p[0] + q0p[1] + q0p[2];
    if (std::abs(bsum - 255) > 3) { printf("  [ERR] Q0 bary sum=%d (%u,%u,%u)\n", bsum, q0p[0], q0p[1], q0p[2]); ok = false; }
    // Verify Q0 != Q1 (perspective vs nopersp distinct because w=(1.0,2.5,0.7))
    const uint8_t* q1p = &pix[(32 * W + 96) * 4];
    if (std::abs((int)q0p[1] - (int)q1p[2]) < 15) {
        printf("  [ERR] Q0 vs Q1 persp/nopersp too close: Q0=(%u,%u,%u) Q1=(%u,%u,%u)\n",
               q0p[0], q0p[1], q0p[2], q1p[0], q1p[1], q1p[2]);
        ok = false;
    }

    ok = gt_compare_u8("A1_01_barycentric", pix.data(), pix.size(), 1) && ok;
    record_test("A1_01_barycentric", ok);

    vkDestroyPipeline(c.dev, p0, nullptr); vkDestroyPipeline(c.dev, p1, nullptr);
    vkDestroyPipeline(c.dev, p2, nullptr); vkDestroyPipeline(c.dev, p3, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, color);
}

// ============================================================================
// A1_02: VK_EXT_depth_bias_control
// ============================================================================
static void test_a1_02_depth_bias_control(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj depth = make_img(c, W, H, VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 0, VK_FORMAT_UNDEFINED, true, VK_FORMAT_D32_SFLOAT);
    VkFramebuffer fb = make_fb(c, rp, {depth.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 rect; float zval; } pc;
void main() {
    vec2 u[3] = vec2[3](vec2(pc.rect.x, pc.rect.y), vec2(pc.rect.z, pc.rect.y), vec2(pc.rect.x, pc.rect.w));
    vec2 u2[3] = vec2[3](vec2(pc.rect.z, pc.rect.y), vec2(pc.rect.z, pc.rect.w), vec2(pc.rect.x, pc.rect.w));
    vec2 p = (gl_VertexIndex < 3) ? u[gl_VertexIndex] : u2[gl_VertexIndex - 3];
    gl_Position = vec4(p, pc.zval, 1.0);
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 20};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_TRUE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        VK_TRUE, VK_TRUE, VK_COMPARE_OP_ALWAYS};
    VkDynamicState dyn = VK_DYNAMIC_STATE_DEPTH_BIAS;
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 1, &st,
        &vi, &ia, nullptr, &vp, &rs, &ms, &ds, nullptr, &dyni, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

    struct PC { float x0, y0, x1, y1, z; };
    auto draw_strip = [&](float x0, float x1, float z, float cf, VkDepthBiasRepresentationEXT repr) {
        VkDepthBiasRepresentationInfoEXT ri{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, nullptr, repr, VK_FALSE};
        VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &ri, cf, 0.0f, 0.0f};
        c.pfnCmdSetDepthBias2EXT(cmd, &dbi);
        PC pc{x0, -1.0f, x1, 1.0f, z};
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(cmd, 6, 1, 0, 0);
    };
    // At z = 0.125:
    //   FORMAT (D32F):       r = 2^(exp(0.125)-23) = 2^(-3-23) = 2^-26 -> +100000*2^-26 ≈ +0.001490116 -> 0.1264901
    //   FORCE_UNORM (D24):   r = 2^-24                                 -> +100000*2^-24 ≈ +0.005960464 -> 0.1309605
    //   FLOAT:               r = 1.0                                   -> +0.05                        -> 0.1750000
    draw_strip(-1.0f, -0.34f, 0.125f, 100000.0f, VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT);
    draw_strip(-0.34f, 0.34f, 0.125f, 100000.0f, VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT);
    if (c.has_dbias_float) {
        draw_strip( 0.34f, 1.0f,  0.125f, 0.05f, VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT);
    }

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<float> dbuf(W * H);
    readback_img(c, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, dbuf.data(), dbuf.size() * sizeof(float));

    float d_fmt = dbuf[32 * W + 10];
    float d_unorm = dbuf[32 * W + 32];
    float d_flt = dbuf[32 * W + 54];
    printf("  depth_bias samples @z=0.125: FORMAT=%.7f FORCE_UNORM=%.7f FLOAT(%s)=%.7f\n",
           d_fmt, d_unorm, c.has_dbias_float ? "on" : "n/a", d_flt);
    bool ok = (std::fabs(d_fmt - (0.125f + 100000.0f * ldexpf(1.0f, -26))) < 1e-4f) &&
              (std::fabs(d_unorm - (0.125f + 100000.0f * ldexpf(1.0f, -24))) < 1e-4f);
    if (c.has_dbias_float) ok = ok && (std::fabs(d_flt - 0.175f) < 1e-5f);
    // Compare left + middle strips (x < 40) against GT (right strip only active when floatRepresentation=1)
    std::vector<float> cmp_buf;
    cmp_buf.reserve(H * 40);
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < 40; ++x) cmp_buf.push_back(dbuf[y * W + x]);
    ok = gt_compare_f32("A1_02_depth_bias_control", cmp_buf.data(), cmp_buf.size(), 1e-5f) && ok;
    record_test("A1_02_depth_bias_control", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, depth);
}

// ============================================================================
// A1_03: VK_EXT_color_write_enable
// ============================================================================
static void test_a1_03_color_write_enable(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj rt0 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj rt1 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj dep = make_img(c, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 2, VK_FORMAT_R8G8B8A8_UNORM, true, VK_FORMAT_D32_SFLOAT);
    VkFramebuffer fb = make_fb(c, rp, {rt0.view, rt1.view, dep.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 rect; float zval; } pc;
void main() {
    vec2 p[6] = vec2[6](vec2(pc.rect.x,pc.rect.y), vec2(pc.rect.z,pc.rect.y), vec2(pc.rect.x,pc.rect.w),
                        vec2(pc.rect.z,pc.rect.y), vec2(pc.rect.z,pc.rect.w), vec2(pc.rect.x,pc.rect.w));
    gl_Position = vec4(p[gl_VertexIndex], pc.zval, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    o0 = vec4(0.0, 1.0, 0.0, 1.0); // green
    o1 = vec4(1.0, 1.0, 0.0, 1.0); // yellow
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 20};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
    VkPipelineColorBlendAttachmentState cbas[2]{}; cbas[0].colorWriteMask = 0xF; cbas[1].colorWriteMask = 0xF;

    // Pipe 1: static ColorWriteEnable {TRUE, FALSE}
    VkBool32 st_en[2] = {VK_TRUE, VK_FALSE};
    VkPipelineColorWriteCreateInfoEXT cw_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT, nullptr, 2, st_en};
    VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, &cw_st, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cbas};
    VkGraphicsPipelineCreateInfo pci1{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb_st, nullptr, pl, rp, 0};
    VkPipeline p_static = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci1, nullptr, &p_static));

    // Pipe 2: dynamic VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT
    VkPipelineColorBlendStateCreateInfo cb_dyn{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cbas};
    VkDynamicState dyn_s = VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT;
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn_s};
    VkGraphicsPipelineCreateInfo pci2{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb_dyn, &dyni, pl, rp, 0};
    VkPipeline p_dyn = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci2, nullptr, &p_dyn));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cvs[3]{};
    cvs[0].color = {{1.0f, 0.0f, 0.0f, 1.0f}}; // RT0 clear red
    cvs[1].color = {{0.0f, 0.0f, 1.0f, 1.0f}}; // RT1 clear blue
    cvs[2].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 3, cvs};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    struct PC { float x0, y0, x1, y1, z; };
    // Left half: static {TRUE, FALSE} @ z=0.5
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_static);
    PC pc1{-1.0f, -1.0f, 0.0f, 1.0f, 0.5f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Top-right: dynamic {FALSE, TRUE} @ z=0.25
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    VkBool32 en_tr[2] = {VK_FALSE, VK_TRUE};
    c.pfnCmdSetColorWriteEnableEXT(cmd, 2, en_tr);
    PC pc2{0.0f, -1.0f, 1.0f, 0.0f, 0.25f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), &pc2);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Bottom-right: dynamic {FALSE, FALSE} @ z=0.1 -> colors untouched, depth STILL 0.1!
    VkBool32 en_br[2] = {VK_FALSE, VK_FALSE};
    c.pfnCmdSetColorWriteEnableEXT(cmd, 2, en_br);
    PC pc3{0.0f, 0.0f, 1.0f, 1.0f, 0.1f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc3), &pc3);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> b0(W * H * 4), b1(W * H * 4);
    std::vector<float> bd(W * H);
    readback_img(c, rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, b0.data(), b0.size());
    readback_img(c, rt1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, b1.data(), b1.size());
    readback_img(c, dep, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, bd.data(), bd.size() * sizeof(float));

    auto px_eq = [&](const std::vector<uint8_t>& b, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t bl) {
        const uint8_t* p = &b[(y * W + x) * 4];
        return p[0] == r && p[1] == g && p[2] == bl;
    };
    bool ok = px_eq(b0, 16, 32, 0, 255, 0) && px_eq(b1, 16, 32, 0, 0, 255) && std::fabs(bd[32*W+16] - 0.5f) < 1e-5f &&
              px_eq(b0, 48, 16, 255, 0, 0) && px_eq(b1, 48, 16, 255, 255, 0) && std::fabs(bd[16*W+48] - 0.25f) < 1e-5f &&
              px_eq(b0, 48, 48, 255, 0, 0) && px_eq(b1, 48, 48, 0, 0, 255) && std::fabs(bd[48*W+48] - 0.1f) < 1e-5f;
    ok = gt_compare_u8("A1_03_cwe_rt0", b0.data(), b0.size(), 0) && ok;
    ok = gt_compare_u8("A1_03_cwe_rt1", b1.data(), b1.size(), 0) && ok;
    ok = gt_compare_f32("A1_03_cwe_depth", bd.data(), bd.size(), 1e-6f) && ok;
    record_test("A1_03_color_write_enable", ok);

    vkDestroyPipeline(c.dev, p_static, nullptr); vkDestroyPipeline(c.dev, p_dyn, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, rt0); destroy_img(c, rt1); destroy_img(c, dep);
}

// ============================================================================
// A1_04: VK_EXT_multi_draw
// ============================================================================
static void test_a1_04_multi_draw(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj color = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {color.view}, W, H);

    struct Vtx { float x, y, r, g, b; };
    std::vector<Vtx> verts;
    auto push_quad = [&](float x0, float y0, float x1, float y1, float r, float g, float b) {
        verts.push_back({x0, y0, r, g, b});
        verts.push_back({x1, y0, r, g, b});
        verts.push_back({x0, y1, r, g, b});
        verts.push_back({x1, y0, r, g, b});
        verts.push_back({x1, y1, r, g, b});
        verts.push_back({x0, y1, r, g, b});
    };
    // 4 non-indexed quads in top half (each 6 verts)
    push_quad(-0.95f, -0.95f, -0.55f, -0.1f, 1.0f, 0.2f, 0.2f);
    push_quad(-0.45f, -0.95f, -0.05f, -0.1f, 0.2f, 1.0f, 0.2f);
    push_quad( 0.05f, -0.95f,  0.45f, -0.1f, 0.2f, 0.2f, 1.0f);
    push_quad( 0.55f, -0.95f,  0.95f, -0.1f, 1.0f, 1.0f, 0.2f);
    // 3 indexed quads in bottom half (each 4 verts starting at base 24, 28, 32)
    auto push_4v = [&](float x0, float y0, float x1, float y1, float r, float g, float b) {
        verts.push_back({x0, y0, r, g, b});
        verts.push_back({x1, y0, r, g, b});
        verts.push_back({x1, y1, r, g, b});
        verts.push_back({x0, y1, r, g, b});
    };
    push_4v(-0.95f, 0.1f, -0.38f, 0.95f, 1.0f, 0.0f, 1.0f);
    push_4v(-0.28f, 0.1f,  0.28f, 0.95f, 0.0f, 1.0f, 1.0f);
    push_4v( 0.38f, 0.1f,  0.95f, 0.95f, 1.0f, 0.5f, 0.0f);
    uint32_t indices[6] = {0, 1, 2, 0, 2, 3};

    BufObj vb = make_buf(c, verts.size() * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts.data());
    BufObj ib = make_buf(c, sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices);

    const char* vs_src = R"(#version 460
layout(location = 0) in vec2 pos;
layout(location = 1) in vec3 col;
layout(location = 0) out vec3 v_col;
void main() {
    gl_Position = vec4(pos, 0.5, 1.0);
    // Encode gl_DrawID slightly into blue/green to prove gl_DrawID works cleanly
    v_col = col * (0.6 + 0.1 * float(gl_DrawID));
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) in vec3 v_col;
layout(location = 0) out vec4 o;
void main() { o = vec4(clamp(v_col, 0.0, 1.0), 1.0); }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkVertexInputBindingDescription vbd{0, sizeof(Vtx), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vad[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbd, 2, vad};
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    struct PaddedMulti { VkMultiDrawInfoEXT info; uint32_t pad[3]; };
    PaddedMulti mdraws[4] = {
        {{0, 6}, {1,2,3}}, {{6, 6}, {4,5,6}}, {{12, 6}, {7,8,9}}, {{18, 6}, {10,11,12}}
    };
    struct PaddedMultiIdx { VkMultiDrawIndexedInfoEXT info; uint32_t pad[3]; };
    PaddedMultiIdx midraws[2] = {
        {{0, 6, 24}, {1,2,3}}, {{0, 6, 28}, {4,5,6}}
    };
    PaddedMultiIdx midraw_ovr[1] = {{{0, 6, 0}, {7,8,9}}};
    int32_t ovr_voff = 32;

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb.buf, &off);
    vkCmdBindIndexBuffer(cmd, ib.buf, 0, VK_INDEX_TYPE_UINT32);
    c.pfnCmdDrawMultiEXT(cmd, 4, &mdraws[0].info, 1, 0, sizeof(PaddedMulti));
    c.pfnCmdDrawMultiIndexedEXT(cmd, 2, &midraws[0].info, 1, 0, sizeof(PaddedMultiIdx), nullptr);
    c.pfnCmdDrawMultiIndexedEXT(cmd, 1, &midraw_ovr[0].info, 1, 0, sizeof(PaddedMultiIdx), &ovr_voff);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    // Check all 7 boxes are non-black!
    auto nonblk = [&](uint32_t x, uint32_t y) {
        const uint8_t* p = &pix[(y * W + x) * 4];
        return (p[0] + p[1] + p[2]) > 50;
    };
    bool ok = nonblk(8, 16) && nonblk(24, 16) && nonblk(40, 16) && nonblk(56, 16) &&
              nonblk(10, 48) && nonblk(32, 48) && nonblk(54, 48);
    ok = gt_compare_u8("A1_04_multi_draw", pix.data(), pix.size(), 1) && ok;
    record_test("A1_04_multi_draw", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, vb); destroy_buf(c, ib); destroy_img(c, color);
}

// ============================================================================
// A1_05: VK_EXT_discard_rectangles (v2: static, dynamic, INCLUSIVE/EXCLUSIVE, depth-only)
// ============================================================================
static void test_a1_05_discard_rectangles(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj dep = make_img(c, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, true, VK_FORMAT_D32_SFLOAT);
    VkFramebuffer fb = make_fb(c, rp, {col.view, dep.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 color; float zval; } pc;
void main() {
    vec2 p[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,-1), vec2(1,1), vec2(-1,1));
    gl_Position = vec4(p[gl_VertexIndex], pc.zval, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 color; float zval; } pc;
layout(location = 0) out vec4 o;
void main() { o = pc.color; }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 20};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0,
        VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};

    // Pipe 1: Static EXCLUSIVE 2 rects
    VkRect2D st_rects[2] = {{{8, 8}, {16, 16}}, {{40, 8}, {16, 16}}};
    VkPipelineDiscardRectangleStateCreateInfoEXT dr_st{
        VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT, nullptr, 0,
        VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT, 2, st_rects};
    VkGraphicsPipelineCreateInfo pci1{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &dr_st, 0, 2, stages,
        &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb, nullptr, pl, rp, 0};
    VkPipeline p_st = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci1, nullptr, &p_st));

    // Pipe 2: Dynamic discard rects + mode + enable
    VkPipelineDiscardRectangleStateCreateInfoEXT dr_dyn{
        VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT, nullptr, 0,
        VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT, 1, nullptr};
    VkDynamicState dyns[3] = {
        VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT,
        VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT,
        VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT
    };
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 3, dyns};
    VkGraphicsPipelineCreateInfo pci2{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &dr_dyn, 0, 2, stages,
        &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb, &dyni, pl, rp, 0};
    VkPipeline p_dyn = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci2, nullptr, &p_dyn));

    // Pipe 3: Null-FS depth-only with static EXCLUSIVE rect [24..40, 24..40]
    VkRect2D d_rect{{24, 24}, {16, 16}};
    VkPipelineDiscardRectangleStateCreateInfoEXT dr_dep{
        VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT, nullptr, 0,
        VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT, 1, &d_rect};
    VkGraphicsPipelineCreateInfo pci3{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &dr_dep, 0, 1, stages,
        &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb, nullptr, pl, rp, 0};
    VkPipeline p_deponly = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci3, nullptr, &p_deponly));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cvs[2]{};
    cvs[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    cvs[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 2, cvs};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    struct PC { float r, g, b, a, z; };
    // Pass 1: Static EXCLUSIVE -> cuts two 16x16 holes in red @ z=0.5
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_st);
    PC pc1{1.0f, 0.0f, 0.0f, 1.0f, 0.5f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Pass 2: Dynamic INCLUSIVE rect [16..48, 36..56] -> paints green @ z=0.25 ONLY inside rect
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    VkRect2D inc_r{{16, 36}, {32, 20}};
    c.pfnCmdSetDiscardRectangleEnableEXT(cmd, VK_TRUE);
    c.pfnCmdSetDiscardRectangleModeEXT(cmd, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
    c.pfnCmdSetDiscardRectangleEXT(cmd, 0, 1, &inc_r);
    PC pc2{0.0f, 1.0f, 0.0f, 1.0f, 0.25f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc2), &pc2);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Pass 3: Dynamic Enable=FALSE -> fills entire screen with blue ONLY where z=0.4 < existing depth (so fills the two static holes where z==1.0, leaves red z=0.5 covered, leaves green z=0.25 untouched!)
    c.pfnCmdSetDiscardRectangleEnableEXT(cmd, VK_FALSE);
    PC pc3{0.0f, 0.0f, 1.0f, 1.0f, 0.4f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc3), &pc3);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Pass 4: Depth-only (null FS) EXCLUSIVE [24..40, 24..40] @ z=0.1 -> depth becomes 0.1 OUTSIDE [24..40, 24..40], untouched INSIDE!
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_deponly);
    PC pc4{0,0,0,0, 0.1f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc4), &pc4);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> bc(W * H * 4);
    std::vector<float> bd(W * H);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, bc.data(), bc.size());
    readback_img(c, dep, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, bd.data(), bd.size() * sizeof(float));

    // Check inside static hole (16, 16): pass 1 discarded -> z remained 1.0 -> pass 3 drew blue -> pass 4 drew z=0.1
    // Check inside green+deponly hole (32, 38): pass 2 drew green @ z=0.25 -> pass 3 failed depth (0.4 > 0.25) -> pass 4 discarded [24..40,24..40] -> z stays 0.25!
    // Check inside deponly hole outside green (32, 30): pass 1 red @ 0.5 -> pass 3 blue @ 0.4 -> pass 4 discarded -> z stays 0.4!
    const uint8_t* p_green = &bc[(38 * W + 32) * 4];
    const uint8_t* p_blue  = &bc[(16 * W + 16) * 4];
    bool ok = (p_green[1] == 255 && p_green[0] == 0) && (p_blue[2] == 255 && p_blue[0] == 0) &&
              std::fabs(bd[38 * W + 32] - 0.25f) < 1e-5f &&
              std::fabs(bd[30 * W + 32] - 0.40f) < 1e-5f &&
              std::fabs(bd[16 * W + 16] - 0.10f) < 1e-5f;
    if (!ok) {
        printf("  [ERR] drect: g=(%u,%u,%u) b=(%u,%u,%u) z_g=%.3f z_h=%.3f z_o=%.3f\n",
               p_green[0], p_green[1], p_green[2], p_blue[0], p_blue[1], p_blue[2],
               bd[38*W+32], bd[30*W+32], bd[16*W+16]);
    }
    ok = gt_compare_u8("A1_05_drect_color", bc.data(), bc.size(), 0) && ok;
    ok = gt_compare_f32("A1_05_drect_depth", bd.data(), bd.size(), 1e-6f) && ok;
    record_test("A1_05_discard_rectangles", ok);

    vkDestroyPipeline(c.dev, p_st, nullptr); vkDestroyPipeline(c.dev, p_dyn, nullptr); vkDestroyPipeline(c.dev, p_deponly, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, col); destroy_img(c, dep);
}

// ============================================================================
// A1_06: core alphaToOne (4x MSAA)
// ============================================================================
static void test_a1_06_alpha_to_one(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj msaa = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_4_BIT);
    ImgObj res  = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_1_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_4_BIT, true);
    VkFramebuffer fb = make_fb(c, rp, {msaa.view, res.view}, W, H);

    const char* vs_src = R"(#version 450
void main() {
    vec2 p[3] = vec2[3](vec2(-0.8,-0.8), vec2(0.8,-0.8), vec2(0.0,0.8));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(0.8, 0.4, 0.2, 0.0); } // alpha=0 -> alphaToOne MUST force it to 1.0 BEFORE SRC_ALPHA blend!
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0,
        VK_SAMPLE_COUNT_4_BIT, VK_FALSE, 0.0f, nullptr, VK_FALSE, VK_TRUE /* alphaToOneEnable */};
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0.2f, 0.2f, 0.2f, 0.0f}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    const uint8_t* p = &pix[(32 * W + 32) * 4];
    bool ok = (std::abs((int)p[0] - 204) <= 2 && std::abs((int)p[1] - 102) <= 2 &&
               std::abs((int)p[2] - 51) <= 2 && p[3] == 255);
    if (!ok) printf("  [ERR] alphaToOne center=(%u,%u,%u,%u)\n", p[0], p[1], p[2], p[3]);
    ok = gt_compare_u8("A1_06_alpha_to_one", pix.data(), pix.size(), 1) && ok;
    record_test("A1_06_alpha_to_one", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, msaa); destroy_img(c, res);
}

// ============================================================================
// A1_07: core variableMultisampleRate (attachmentless 4x MSAA sampleShading)
// ============================================================================
static void test_a1_07_variable_multisample(VkCtx& c) {
    const uint32_t W = 16, H = 16;
    // Attachmentless render pass
    VkRenderPass rp = make_rp_color_depth(c, 0, VK_FORMAT_UNDEFINED, false);
    VkFramebuffer fb = make_fb(c, rp, {}, W, H);
    BufObj ssbo = make_buf(c, W * H * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds_set = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds_set));
    VkDescriptorBufferInfo dbi{ssbo.buf, 0, W * H * sizeof(uint32_t)};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi, nullptr};
    vkUpdateDescriptorSets(c.dev, 1, &wds, 0, nullptr);

    const char* vs_src = R"(#version 450
void main() {
    vec2 p[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,-1), vec2(1,1), vec2(-1,1));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(set = 0, binding = 0) buffer Out { uint mask[]; } out_b;
void main() {
    uvec2 xy = uvec2(gl_FragCoord.xy);
    if (xy.x < 16u && xy.y < 16u) {
        atomicOr(out_b.mask[xy.y * 16u + xy.x], 1u << uint(gl_SampleID));
    }
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0,
        VK_SAMPLE_COUNT_4_BIT, VK_TRUE, 1.0f};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 0, nullptr};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds_set, 0, nullptr);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    const uint32_t* masks = reinterpret_cast<const uint32_t*>(ssbo.ptr);
    uint32_t bad = 0;
    for (uint32_t i = 0; i < W * H; ++i) if (masks[i] != 0xFu) bad++;
    bool ok = (bad == 0);
    if (!ok) printf("  [ERR] variableMultisampleRate: %u/%u pixels != 0xF (px0=0x%x)\n", bad, W * H, masks[0]);
    ok = gt_compare_u32("A1_07_variable_msaa", masks, W * H) && ok;
    record_test("A1_07_variable_multisample", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, ssbo);
}

// ============================================================================
// A1_08: pipelineStatisticsQuery + inheritedQueries + VK_EXT_primitives_generated_query
// ============================================================================
static void test_a1_08_queries(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    const char* vs_src = R"(#version 450
void main() {
    // 2 triangles covering exact center 16x16 pixels ([-0.5, 0.5]^2 in 32x32)
    vec2 p[6] = vec2[6](vec2(-0.5,-0.5), vec2(0.5,-0.5), vec2(-0.5,0.5),
                        vec2( 0.5,-0.5), vec2(0.5, 0.5), vec2(-0.5,0.5));
    gl_Position = vec4(p[gl_VertexIndex % 6], 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(0.3, 0.6, 0.9, 1.0); }
)";
    const char* cs_src = R"(#version 450
layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;
void main() { }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkShaderModule cm = make_mod(c.dev, cs_src, "comp");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline gpipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &gpipe));

    // Rasterizer-discard pipeline for PRIMITIVES_GENERATED_EXT test
    VkPipelineRasterizationStateCreateInfo rs_disc = rs;
    rs_disc.rasterizerDiscardEnable = VK_TRUE;
    VkGraphicsPipelineCreateInfo pci_d = pci; pci_d.pRasterizationState = &rs_disc;
    VkPipeline gpipe_disc = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci_d, nullptr, &gpipe_disc));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cm, "main", nullptr}, pl};
    VkPipeline cpipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &cpipe));

    VkQueryPipelineStatisticFlags pflags =
        VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    VkQueryPoolCreateInfo qpci_ps{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_PIPELINE_STATISTICS, 3, pflags};
    VkQueryPool qp_ps = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qpci_ps, nullptr, &qp_ps));

    VkQueryPoolCreateInfo qpci_pg{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT, 2, 0};
    VkQueryPool qp_pg = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qpci_pg, nullptr, &qp_pg));

    VkQueryPoolCreateInfo qpci_occ{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_OCCLUSION, 1, 0};
    VkQueryPool qp_occ = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qpci_occ, nullptr, &qp_occ));

    // Secondary CB for inheritedQueries test
    VkCommandBufferAllocateInfo sai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, c.cp, VK_COMMAND_BUFFER_LEVEL_SECONDARY, 1};
    VkCommandBuffer sec = VK_NULL_HANDLE;
    VK_CHK(vkAllocateCommandBuffers(c.dev, &sai, &sec));
    VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, nullptr, rp, 0, fb, VK_TRUE, VK_QUERY_CONTROL_PRECISE_BIT, pflags};
    VkCommandBufferBeginInfo sbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT, &inh};
    VK_CHK(vkBeginCommandBuffer(sec, &sbi));
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
    vkCmdDraw(sec, 6, 1, 0, 0);
    VK_CHK(vkEndCommandBuffer(sec));

    BufObj copy_buf = make_buf(c, 512, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    VkCommandBuffer cmd = begin_one_time(c);
    vkCmdResetQueryPool(cmd, qp_ps, 0, 3);
    vkCmdResetQueryPool(cmd, qp_pg, 0, 2);
    vkCmdResetQueryPool(cmd, qp_occ, 0, 1);

    // Query 1 (compute): 8*4*1 * 3*5*2 = 960 invocations
    vkCmdBeginQuery(cmd, qp_ps, 1, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cpipe);
    vkCmdDispatch(cmd, 3, 5, 2);
    vkCmdEndQuery(cmd, qp_ps, 1);

    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    // Query 0 (direct draw 6 verts = 2 tris = 256 pixels) + PRIMITIVES_GENERATED_EXT[0]
    vkCmdBeginQuery(cmd, qp_ps, 0, 0);
    c.pfnCmdBeginQueryIndexedEXT(cmd, qp_pg, 0, 0, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    c.pfnCmdEndQueryIndexedEXT(cmd, qp_pg, 0, 0);
    vkCmdEndQuery(cmd, qp_ps, 0);

    // PRIMITIVES_GENERATED_EXT[1] with rasterizerDiscardEnable = VK_TRUE (15 verts = 5 tris)
    c.pfnCmdBeginQueryIndexedEXT(cmd, qp_pg, 1, 0, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe_disc);
    vkCmdDraw(cmd, 15, 1, 0, 0);
    c.pfnCmdEndQueryIndexedEXT(cmd, qp_pg, 1, 0);

    vkCmdEndRenderPass(cmd);

    // Second render pass with secondary CB inheriting active pstats[2] + occlusion[0]
    vkCmdBeginQuery(cmd, qp_ps, 2, 0);
    vkCmdBeginQuery(cmd, qp_occ, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    vkCmdExecuteCommands(cmd, 1, &sec);
    vkCmdEndRenderPass(cmd);
    vkCmdEndQuery(cmd, qp_occ, 0);
    vkCmdEndQuery(cmd, qp_ps, 2);

    // Copy qp_ps[0..2] (7 counters + availability = 8 uint64s = 64B per query) + qp_pg[0..1] (32-bit + avail = 8B each)
    vkCmdCopyQueryPoolResults(cmd, qp_ps, 0, 3, copy_buf.buf, 0, 64, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_WAIT_BIT);
    vkCmdCopyQueryPoolResults(cmd, qp_pg, 0, 2, copy_buf.buf, 256, 8, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_WAIT_BIT);

    end_and_wait(c, cmd);

    uint64_t ps_host[3][7]{};
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_ps, 0, 3, sizeof(ps_host), ps_host, sizeof(ps_host[0]), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    uint64_t pg_host[2]{};
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_pg, 0, 2, sizeof(pg_host), pg_host, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    uint64_t occ_host = 0;
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_occ, 0, 1, sizeof(occ_host), &occ_host, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

    const uint64_t* cp_ps = reinterpret_cast<const uint64_t*>(copy_buf.ptr);
    const uint32_t* cp_pg = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(copy_buf.ptr) + 256);

    printf("  pstats[0] (gfx): IA_V=%llu IA_P=%llu VS=%llu CLIP_I=%llu CLIP_P=%llu FS=%llu CS=%llu (avail=%llu)\n",
           (unsigned long long)ps_host[0][0], (unsigned long long)ps_host[0][1], (unsigned long long)ps_host[0][2],
           (unsigned long long)ps_host[0][3], (unsigned long long)ps_host[0][4], (unsigned long long)ps_host[0][5],
           (unsigned long long)ps_host[0][6], (unsigned long long)cp_ps[7]);
    printf("  pstats[1] (cs) : CS=%llu (copy=%llu avail=%llu)\n",
           (unsigned long long)ps_host[1][6], (unsigned long long)cp_ps[8 + 6], (unsigned long long)cp_ps[8 + 7]);
    printf("  pstats[2] (inh): IA_V=%llu IA_P=%llu FS=%llu | occ=%llu | pgen=(%llu, %llu) copy32=(%u/%u, %u/%u)\n",
           (unsigned long long)ps_host[2][0], (unsigned long long)ps_host[2][1], (unsigned long long)ps_host[2][5],
           (unsigned long long)occ_host, (unsigned long long)pg_host[0], (unsigned long long)pg_host[1],
           cp_pg[0], cp_pg[1], cp_pg[2], cp_pg[3]);

    bool ok = (ps_host[0][0] == 6 && ps_host[0][1] == 2 && ps_host[0][2] >= 6 &&
               ps_host[0][3] == 2 && ps_host[0][4] == 2 && ps_host[0][5] >= 256 && ps_host[0][6] == 0) &&
              (ps_host[1][6] == 960 && cp_ps[8 + 6] == 960 && cp_ps[8 + 7] == 1 && cp_ps[7] == 1) &&
              (ps_host[2][0] == 6 && ps_host[2][1] == 2 && ps_host[2][5] >= 256 && occ_host == 256) &&
              (pg_host[0] == 2 && pg_host[1] == 5) &&
              (cp_pg[0] == 2 && cp_pg[1] == 1 && cp_pg[2] == 5 && cp_pg[3] == 1);
    // Verify copy matches host for all 7 counters of q0 & q2
    for (int k = 0; k < 7; ++k) {
        if (cp_ps[k] != ps_host[0][k] || cp_ps[16 + k] != ps_host[2][k]) ok = false;
    }
    // Store deterministic query summary (excluding HW-dependent quad helper overcount on FS inv) for GT compare
    uint32_t qsum[10] = {
        (uint32_t)ps_host[0][0], (uint32_t)ps_host[0][1], (uint32_t)ps_host[0][3], (uint32_t)ps_host[0][4],
        (uint32_t)ps_host[1][6], (uint32_t)ps_host[2][0], (uint32_t)ps_host[2][1], (uint32_t)occ_host,
        (uint32_t)pg_host[0], (uint32_t)pg_host[1]
    };
    ok = gt_compare_u32("A1_08_queries", qsum, 10) && ok;
    record_test("A1_08_queries_pstats_pgen", ok);

    vkFreeCommandBuffers(c.dev, c.cp, 1, &sec);
    vkDestroyQueryPool(c.dev, qp_ps, nullptr); vkDestroyQueryPool(c.dev, qp_pg, nullptr); vkDestroyQueryPool(c.dev, qp_occ, nullptr);
    vkDestroyPipeline(c.dev, gpipe, nullptr); vkDestroyPipeline(c.dev, gpipe_disc, nullptr); vkDestroyPipeline(c.dev, cpipe, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr); vkDestroyShaderModule(c.dev, cm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, copy_buf); destroy_img(c, col);
}

// ============================================================================
// A1_09: VK_EXT_nested_command_buffer (3-level nested secondary CBs + reuse)
// ============================================================================
static void test_a1_09_nested_cb(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 rect; vec4 col; } pc;
void main() {
    vec2 p[6] = vec2[6](vec2(pc.rect.x,pc.rect.y), vec2(pc.rect.z,pc.rect.y), vec2(pc.rect.x,pc.rect.w),
                        vec2(pc.rect.z,pc.rect.y), vec2(pc.rect.z,pc.rect.w), vec2(pc.rect.x,pc.rect.w));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(push_constant) uniform PC { vec4 rect; vec4 col; } pc;
layout(location = 0) out vec4 o;
void main() { o = pc.col; }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkDynamicState dyns[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyns};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &dyni, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer secs[4]{};
    VkCommandBufferAllocateInfo sai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, c.cp, VK_COMMAND_BUFFER_LEVEL_SECONDARY, 4};
    VK_CHK(vkAllocateCommandBuffers(c.dev, &sai, secs));
    VkCommandBuffer sec3a = secs[0], sec3b = secs[1], sec2 = secs[2], sec1 = secs[3];

    struct PC { float x0, y0, x1, y1, r, g, b, a; };
    VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, nullptr, rp, 0, fb};
    VkCommandBufferBeginInfo sbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
        VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, &inh};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};

    auto rec_leaf = [&](VkCommandBuffer s, PC pc) {
        VK_CHK(vkBeginCommandBuffer(s, &sbi));
        vkCmdSetViewport(s, 0, 1, &vp0);
        vkCmdSetScissor(s, 0, 1, &sc0);
        vkCmdBindPipeline(s, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdPushConstants(s, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(s, 6, 1, 0, 0);
        VK_CHK(vkEndCommandBuffer(s));
    };
    // Level 3 leaves: TL red, TR green
    rec_leaf(sec3a, {-0.9f, -0.9f, -0.1f, -0.1f, 1, 0, 0, 1});
    rec_leaf(sec3b, { 0.1f, -0.9f,  0.9f, -0.1f, 0, 1, 0, 1});

    // Level 2: executes sec3a & sec3b, then draws BL blue
    VK_CHK(vkBeginCommandBuffer(sec2, &sbi));
    VkCommandBuffer l3[2] = {sec3a, sec3b};
    vkCmdExecuteCommands(sec2, 2, l3);
    vkCmdSetViewport(sec2, 0, 1, &vp0); vkCmdSetScissor(sec2, 0, 1, &sc0);
    vkCmdBindPipeline(sec2, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    PC pc_bl{-0.9f, 0.1f, -0.1f, 0.9f, 0, 0, 1, 1};
    vkCmdPushConstants(sec2, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc_bl), &pc_bl);
    vkCmdDraw(sec2, 6, 1, 0, 0);
    VK_CHK(vkEndCommandBuffer(sec2));

    // Level 1: executes sec2, AND draws BR yellow, AND re-executes sec3a (simultaneous reuse!)
    VK_CHK(vkBeginCommandBuffer(sec1, &sbi));
    vkCmdExecuteCommands(sec1, 1, &sec2);
    vkCmdSetViewport(sec1, 0, 1, &vp0); vkCmdSetScissor(sec1, 0, 1, &sc0);
    vkCmdBindPipeline(sec1, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    PC pc_br{0.1f, 0.1f, 0.9f, 0.9f, 1, 1, 0, 1};
    vkCmdPushConstants(sec1, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc_br), &pc_br);
    vkCmdDraw(sec1, 6, 1, 0, 0);
    vkCmdExecuteCommands(sec1, 1, &sec3a);
    VK_CHK(vkEndCommandBuffer(sec1));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    vkCmdExecuteCommands(cmd, 1, &sec1);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());
    auto eq = [&](uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) {
        const uint8_t* p = &pix[(y * W + x) * 4];
        return p[0] == r && p[1] == g && p[2] == b;
    };
    bool ok = eq(16, 16, 255, 0, 0) && eq(48, 16, 0, 255, 0) && eq(16, 48, 0, 0, 255) && eq(48, 48, 255, 255, 0);
    ok = gt_compare_u8("A1_09_nested_cb", pix.data(), pix.size(), 0) && ok;
    record_test("A1_09_nested_cb", ok);

    vkFreeCommandBuffers(c.dev, c.cp, 4, secs);
    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, col);
}

// ============================================================================
// A1_10: VK_EXT_vertex_input_dynamic_state
// ============================================================================
static void test_a1_10_vertex_input_dynamic(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    // Layout A: 2 separate streams: binding 0 = vec2 pos (per-vertex), binding 1 = R8G8B8A8_UNORM color (per-instance, 2 instances)
    float pos_a[12] = {-0.9f,-0.9f, -0.1f,-0.9f, -0.9f,-0.1f,  -0.1f,-0.9f, -0.1f,-0.1f, -0.9f,-0.1f};
    uint8_t col_a[8] = {255, 64, 32, 255,  32, 220, 255, 255};
    // Layout B: 1 interleaved stream: vec2 pos + vec4 color (stride 24)
    struct VtxB { float x, y, r, g, b, a; };
    VtxB vtx_b[6] = {
        {0.1f,-0.9f, 0.2f,1.0f,0.2f,1.0f}, {0.9f,-0.9f, 0.2f,0.2f,1.0f,1.0f}, {0.1f,0.9f, 1.0f,1.0f,0.2f,1.0f},
        {0.9f,-0.9f, 0.2f,0.2f,1.0f,1.0f}, {0.9f, 0.9f, 1.0f,0.2f,1.0f,1.0f}, {0.1f,0.9f, 1.0f,1.0f,0.2f,1.0f}
    };
    BufObj vb_a0 = make_buf(c, sizeof(pos_a), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, pos_a);
    BufObj vb_a1 = make_buf(c, sizeof(col_a), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, col_a);
    BufObj vb_b  = make_buf(c, sizeof(vtx_b), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vtx_b);

    const char* vs_src = R"(#version 450
layout(location = 0) in vec2 pos;
layout(location = 1) in vec4 col;
layout(location = 0) out vec4 v_col;
void main() {
    vec2 p = pos + vec2(0.0, float(gl_InstanceIndex) * 1.0);
    gl_Position = vec4(p, 0.5, 1.0);
    v_col = col;
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o;
void main() { o = v_col; }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkDynamicState dyn = VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn};
    // NOTE: pVertexInputState = nullptr per VK_EXT_vertex_input_dynamic_state spec!
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages,
        nullptr, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &dyni, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

    // Draw 1: Layout A (2 bindings, instanced R8G8B8A8_UNORM)
    VkVertexInputBindingDescription2EXT b_a[2] = {
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 0, 8, VK_VERTEX_INPUT_RATE_VERTEX, 1},
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 1, 4, VK_VERTEX_INPUT_RATE_INSTANCE, 1}
    };
    VkVertexInputAttributeDescription2EXT a_a[2] = {
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, 0}
    };
    c.pfnCmdSetVertexInputEXT(cmd, 2, b_a, 2, a_a);
    VkBuffer vbs_a[2] = {vb_a0.buf, vb_a1.buf};
    VkDeviceSize offs_a[2] = {0, 0};
    vkCmdBindVertexBuffers(cmd, 0, 2, vbs_a, offs_a);
    vkCmdDraw(cmd, 6, 2, 0, 0);

    // Draw 2: Layout B (1 interleaved binding, R32G32B32A32_SFLOAT) on SAME pipeline!
    VkVertexInputBindingDescription2EXT b_b[1] = {
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, 0, sizeof(VtxB), VK_VERTEX_INPUT_RATE_VERTEX, 1}
    };
    VkVertexInputAttributeDescription2EXT a_b[2] = {
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, 1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8}
    };
    c.pfnCmdSetVertexInputEXT(cmd, 1, b_b, 2, a_b);
    VkDeviceSize off0 = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb_b.buf, &off0);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    const uint8_t* tl = &pix[(16 * W + 16) * 4];
    const uint8_t* bl = &pix[(48 * W + 16) * 4];
    const uint8_t* rt = &pix[(32 * W + 48) * 4];
    bool ok = (tl[0] == 255 && tl[1] == 64 && tl[2] == 32) &&
              (bl[0] == 32 && bl[1] == 220 && bl[2] == 255) &&
              (rt[0] + rt[1] + rt[2] > 200);
    if (!ok) printf("  [ERR] dyn_vtx: tl=(%u,%u,%u) bl=(%u,%u,%u) rt=(%u,%u,%u)\n",
                    tl[0],tl[1],tl[2], bl[0],bl[1],bl[2], rt[0],rt[1],rt[2]);
    ok = gt_compare_u8("A1_10_vertex_input_dyn", pix.data(), pix.size(), 1) && ok;
    record_test("A1_10_vertex_input_dynamic", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, vb_a0); destroy_buf(c, vb_a1); destroy_buf(c, vb_b); destroy_img(c, col);
}

// ============================================================================
// A2_01: VK_EXT_conservative_rasterization
// ============================================================================
static void test_a2_01_conservative_rast(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { uint mode; } pc;
void main() {
    vec2 p = vec2(0.0);
    if (pc.mode == 0u) {
        // Thin diagonal sliver in left half (width < 0.6 px)
        vec2 tri[3] = vec2[3](vec2(-0.85, -0.80), vec2(-0.835, -0.80), vec2(-0.15, 0.75));
        p = tri[gl_VertexIndex];
    } else if (pc.mode == 1u) {
        // Sub-pixel triangle centered at pixel (48, 16) -> NDC (0.5 + 0.5/32, -0.5 + 0.5/32)
        // Pixel (48,16) spans x=[48,49], y=[16,17]; center=(48.5,16.5). Put tiny tri at (48.1..48.3, 16.1..16.3)
        // missing pixel center (48.5,16.5) so normal rasterizer skips it completely, OVERESTIMATE hits it!
        float x0 = 48.10 / 32.0 - 1.0, x1 = 48.35 / 32.0 - 1.0;
        float y0 = 16.10 / 32.0 - 1.0, y1 = 16.35 / 32.0 - 1.0;
        vec2 tri[3] = vec2[3](vec2(x0, y0), vec2(x1, y0), vec2(x0, y1));
        p = tri[gl_VertexIndex];
    } else {
        // Large triangle in bottom-right for UNDERESTIMATE + gl_FragFullyCoveredNV check
        vec2 tri[3] = vec2[3](vec2(0.10, 0.10), vec2(0.90, 0.10), vec2(0.50, 0.90));
        p = tri[gl_VertexIndex];
    }
    gl_Position = vec4(p, 0.5, 1.0);
}
)";
    const char* fs_src = R"(#version 450
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) out vec4 o;
void main() {
    if (pc.mode == 0u)      o = vec4(1.0, 0.25, 0.0, 1.0);
    else if (pc.mode == 1u) o = vec4(0.0, 1.0, 0.5, 1.0);
    else                    o = vec4(0.2, 0.6, 1.0, 1.0);
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    auto make_cons_pipe = [&](VkConservativeRasterizationModeEXT mode, float extra) -> VkPipeline {
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
        VkPipelineRasterizationConservativeStateCreateInfoEXT crci{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT, nullptr, 0, mode, extra};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, &crci, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };

    VkPipeline p_over_ex = make_cons_pipe(VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT, std::min(0.25f, c.max_cons_extra));
    VkPipeline p_over0   = make_cons_pipe(VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT, 0.0f);
    VkPipeline p_under   = make_cons_pipe(c.has_cons_under ? VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT
                                                           : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT, 0.0f);

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    uint32_t m = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_over_ex);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &m);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    m = 1u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_over0);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &m);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    m = 2u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_under);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &m);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    // Self-check: thin sliver hit many pixels (>40), subpixel tri hit (48,16), underestimate hit interior (48,44) and missed edge (35,35)
    int sliver_cnt = 0, under_cnt = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const uint8_t* p = &pix[(y * W + x) * 4];
            if (x < 32 && p[0] > 200) sliver_cnt++;
            if (x >= 32 && y >= 32 && p[2] > 200) under_cnt++;
        }
    }
    const uint8_t* subpx = &pix[(16 * W + 48) * 4];
    const uint8_t* u_in  = &pix[(44 * W + 48) * 4];
    const uint8_t* u_edg = &pix[(35 * W + 35) * 4];
    bool ok = (sliver_cnt >= 45) && (subpx[1] == 255) && (under_cnt >= 150) && (u_in[2] == 255) && (u_edg[2] == 0);
    printf("  cons: sliver_px=%d subpx_g=%u under_px=%d u_in_b=%u u_edg_b=%u\n",
           sliver_cnt, subpx[1], under_cnt, u_in[2], u_edg[2]);
    // Note: NVIDIA HW uses a fixed-point diamond/uncertainty snapping pad of 1/256 px on grazing edges; compare exact GT!
    ok = gt_compare_u8("A2_01_conservative_rast", pix.data(), pix.size(), 0) && ok;
    record_test("A2_01_conservative_rast", ok);

    vkDestroyPipeline(c.dev, p_over_ex, nullptr); vkDestroyPipeline(c.dev, p_over0, nullptr); vkDestroyPipeline(c.dev, p_under, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, col);
}

// ============================================================================
// A2_02: VK_EXT_sample_locations (1x static+dynamic, 4x clustered vs split)
// ============================================================================
static void test_a2_02_sample_locations(VkCtx& c) {
    VkMultisamplePropertiesEXT mp1{VK_STRUCTURE_TYPE_MULTISAMPLE_PROPERTIES_EXT};
    VkMultisamplePropertiesEXT mp4{VK_STRUCTURE_TYPE_MULTISAMPLE_PROPERTIES_EXT};
    c.pfnGetPhysicalDeviceMultisamplePropertiesEXT(c.pd, VK_SAMPLE_COUNT_1_BIT, &mp1);
    c.pfnGetPhysicalDeviceMultisamplePropertiesEXT(c.pd, VK_SAMPLE_COUNT_4_BIT, &mp4);
    bool prop_ok = (mp1.maxSampleLocationGridSize.width >= 1 && mp1.maxSampleLocationGridSize.height >= 1 &&
                    mp4.maxSampleLocationGridSize.width >= 1 && mp4.maxSampleLocationGridSize.height >= 1);

    const uint32_t W = 64, H = 64;
    // Subtest A: 1x MSAA with static (0.875,0.25) on top half & dynamic (0.125,0.75) on bottom half
    // Vertical edge at x = 32.5 -> NDC x = (32.5/32.0 - 1.0) = +0.015625
    ImgObj col1 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp1 = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb1 = make_fb(c, rp1, {col1.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { float y0, y1; } pc;
void main() {
    float x0 = 32.5 / 32.0 - 1.0;
    float x1 = 60.0 / 32.0 - 1.0;
    vec2 pts[6] = vec2[6](vec2(x0, pc.y0), vec2(x1, pc.y0), vec2(x0, pc.y1),
                          vec2(x1, pc.y0), vec2(x1, pc.y1), vec2(x0, pc.y1));
    gl_Position = vec4(pts[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs1_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(gl_SamplePosition.x, gl_SamplePosition.y, 1.0, 1.0); }
)";
    const char* fs4_src = R"(#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(1.0, 1.0, 1.0, 1.0); }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm1 = make_mod(c.dev, fs1_src, "frag");
    VkShaderModule fm4 = make_mod(c.dev, fs4_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 8};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    auto make_sl_pipe = [&](VkRenderPass rp, VkShaderModule fm, VkSampleCountFlagBits samples,
                            bool is_dyn, const VkSampleLocationEXT* locs, uint32_t loc_cnt) -> VkPipeline {
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
        VkPipelineSampleLocationsStateCreateInfoEXT slci{VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT, nullptr,
            VK_TRUE, {VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, samples, {1u, 1u}, loc_cnt, locs}};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, &slci, 0, samples};
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkDynamicState dyn_s = VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT;
        VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn_s};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb,
            is_dyn ? &dyni : nullptr, pl, rp, 0};
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
        return p;
    };

    VkSampleLocationEXT loc1_top = {0.875f, 0.25f};
    VkSampleLocationEXT loc1_bot = {0.125f, 0.75f};
    VkPipeline p1_static = make_sl_pipe(rp1, fm1, VK_SAMPLE_COUNT_1_BIT, false, &loc1_top, 1);
    VkPipeline p1_dyn    = make_sl_pipe(rp1, fm1, VK_SAMPLE_COUNT_1_BIT, true,  &loc1_top, 1);

    // Subtest B: 4x MSAA resolve with clustered (all x=0.875) vs split (2 at 0.125, 2 at 0.875)
    ImgObj ms4 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_4_BIT);
    ImgObj res4 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp4 = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT, true);
    VkFramebuffer fb4 = make_fb(c, rp4, {ms4.view, res4.view}, W, H);
    VkSampleLocationEXT loc4_right[4] = {{0.875f,0.125f},{0.875f,0.375f},{0.875f,0.625f},{0.875f,0.875f}};
    VkSampleLocationEXT loc4_split[4] = {{0.125f,0.25f},{0.875f,0.25f},{0.125f,0.75f},{0.875f,0.75f}};
    VkPipeline p4_dyn = make_sl_pipe(rp4, fm4, VK_SAMPLE_COUNT_4_BIT, true, loc4_right, 4);

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi1{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp1, fb1, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi1, VK_SUBPASS_CONTENTS_INLINE);
    float ytop[2] = {-0.9f, -0.05f}, ybot[2] = {0.05f, 0.9f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p1_static);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, ytop);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p1_dyn);
    VkSampleLocationsInfoEXT sli1{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, VK_SAMPLE_COUNT_1_BIT, {1,1}, 1, &loc1_bot};
    c.pfnCmdSetSampleLocationsEXT(cmd, &sli1);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, ybot);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(cmd);

    VkClearValue cv4[2]{}; cv4[0].color = {{0,0,0,1}}; cv4[1].color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbi4{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp4, fb4, {{0,0},{W,H}}, 2, cv4};
    vkCmdBeginRenderPass(cmd, &rpbi4, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p4_dyn);
    VkSampleLocationsInfoEXT sli4a{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, VK_SAMPLE_COUNT_4_BIT, {1,1}, 4, loc4_right};
    c.pfnCmdSetSampleLocationsEXT(cmd, &sli4a);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, ytop);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    VkSampleLocationsInfoEXT sli4b{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, VK_SAMPLE_COUNT_4_BIT, {1,1}, 4, loc4_split};
    c.pfnCmdSetSampleLocationsEXT(cmd, &sli4b);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, ybot);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> p1(W * H * 4), p4(W * H * 4);
    readback_img(c, col1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, p1.data(), p1.size());
    readback_img(c, res4, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, p4.data(), p4.size());

    const uint8_t* t32 = &p1[(16 * W + 32) * 4]; // covered (32.875 >= 32.5), samplePos=(0.875,0.25)->(223,64,255)
    const uint8_t* b32 = &p1[(48 * W + 32) * 4]; // NOT covered (32.125 < 32.5) -> (0,0,0)
    const uint8_t* b33 = &p1[(48 * W + 33) * 4]; // covered (33.125 >= 32.5), samplePos=(0.125,0.75)->(32,191,255)
    const uint8_t* m4t = &p4[(16 * W + 32) * 4]; // 4/4 samples -> 255
    const uint8_t* m4b = &p4[(48 * W + 32) * 4]; // 2/4 samples -> 128
    bool ok = prop_ok &&
              (std::abs((int)t32[0] - 223) <= 1 && std::abs((int)t32[1] - 64) <= 1 && t32[2] == 255) &&
              (b32[0] == 0 && b32[1] == 0 && b32[2] == 0) &&
              (std::abs((int)b33[0] - 32) <= 1 && std::abs((int)b33[1] - 191) <= 1 && b33[2] == 255) &&
              (m4t[0] == 255 && std::abs((int)m4b[0] - 128) <= 1);
    printf("  sloc: t32=(%u,%u,%u) b32=(%u,%u,%u) b33=(%u,%u,%u) ms4=(%u,%u)\n",
           t32[0],t32[1],t32[2], b32[0],b32[1],b32[2], b33[0],b33[1],b33[2], m4t[0], m4b[0]);
    ok = gt_compare_u8("A2_02_sample_locs_1x", p1.data(), p1.size(), 1) && ok;
    ok = gt_compare_u8("A2_02_sample_locs_4x", p4.data(), p4.size(), 1) && ok;
    record_test("A2_02_sample_locations", ok);

    vkDestroyPipeline(c.dev, p1_static, nullptr); vkDestroyPipeline(c.dev, p1_dyn, nullptr); vkDestroyPipeline(c.dev, p4_dyn, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm1, nullptr); vkDestroyShaderModule(c.dev, fm4, nullptr);
    vkDestroyFramebuffer(c.dev, fb1, nullptr); vkDestroyRenderPass(c.dev, rp1, nullptr);
    vkDestroyFramebuffer(c.dev, fb4, nullptr); vkDestroyRenderPass(c.dev, rp4, nullptr);
    destroy_img(c, col1); destroy_img(c, ms4); destroy_img(c, res4);
}

// ============================================================================
// A2_03: VK_EXT_fragment_shader_interlock (16 overlapping tris strict ordered RMW)
// ============================================================================
static void test_a2_03_fragment_interlock(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    ImgObj simg = make_img(c, W, H, VK_FORMAT_R32_UINT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 0, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {}, W, H);

    const char* vs_src = R"(#version 450
layout(location = 0) flat out uint v_tri_id;
void main() {
    uint tid = uint(gl_VertexIndex) / 3u;
    uint vid = uint(gl_VertexIndex) % 3u;
    vec2 p[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(p[vid], 0.5, 1.0);
    v_tri_id = tid + 1u;
}
)";
    const char* fs_src = R"(#version 450
#extension GL_ARB_fragment_shader_interlock : require
layout(pixel_interlock_ordered) in;
layout(location = 0) flat in uint v_tri_id;
layout(set = 0, binding = 0, r32ui) uniform coherent uimage2D uImg;
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    beginInvocationInterlockARB();
    uint v = imageLoad(uImg, xy).r;
    imageStore(uImg, xy, uvec4(v * 3u + v_tri_id, 0u, 0u, 0u));
    endInvocationInterlockARB();
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");

    VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkDescriptorImageInfo dii{VK_NULL_HANDLE, simg.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii};
    vkUpdateDescriptorSets(c.dev, 1, &wds, 0, nullptr);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));

    VkCommandBuffer cmd = begin_one_time(c);
    VkImageMemoryBarrier b_init{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        simg.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_init);
    VkClearColorValue zero{}; VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, simg.img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    VkImageMemoryBarrier b_fs{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, simg.img, rng};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_fs);

    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 0, nullptr};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
    vkCmdDraw(cmd, 16 * 3, 1, 0, 0); // 16 overlapping triangles in a single draw!
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint32_t> vals(W * H, 0u);
    readback_img(c, simg, VK_IMAGE_LAYOUT_GENERAL, vals.data(), vals.size() * 4);

    uint32_t expected = 0u;
    for (uint32_t i = 1u; i <= 16u; ++i) expected = expected * 3u + i;
    uint32_t bad = 0u;
    for (uint32_t v : vals) if (v != expected) bad++;
    printf("  interlock: expected=%u got[0]=%u bad=%u/%u\n", expected, vals[0], bad, W * H);
    bool ok = (bad == 0u);
    ok = gt_compare_u32("A2_03_interlock", vals.data(), vals.size()) && ok;
    record_test("A2_03_fragment_interlock", ok);

    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, simg);
}

// ============================================================================
// A2_04: VK_EXT_post_depth_coverage (4x MSAA partial depth occlusion -> gl_SampleMaskIn[0])
// ============================================================================
static void test_a2_04_post_depth_coverage(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    ImgObj dep = make_img(c, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_SAMPLE_COUNT_4_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 0, VK_FORMAT_R8G8B8A8_UNORM, true, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT);
    VkFramebuffer fb = make_fb(c, rp, {dep.view}, W, H);
    BufObj out_buf = make_buf(c, W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { float x0, z; } pc;
void main() {
    vec2 p[6] = vec2[6](vec2(pc.x0,-1.0), vec2(1.0,-1.0), vec2(pc.x0,1.0),
                        vec2(1.0,-1.0), vec2(1.0,1.0), vec2(pc.x0,1.0));
    gl_Position = vec4(p[gl_VertexIndex], pc.z, 1.0);
}
)";
    const char* fs_pdc = R"(#version 450
#extension GL_EXT_post_depth_coverage : require
layout(early_fragment_tests, post_depth_coverage) in;
layout(set = 0, binding = 0) buffer OutBuf { uint masks[]; };
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    if (xy.x >= 0 && xy.x < 32 && xy.y >= 0 && xy.y < 32) {
        atomicOr(masks[xy.y * 32 + xy.x], uint(gl_SampleMaskIn[0]));
    }
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_pdc, "frag");

    VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi{out_buf.buf, 0, out_buf.sz};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi};
    vkUpdateDescriptorSets(c.dev, 1, &wds, 0, nullptr);

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 8};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    // Use explicit 4x sample locations {(0.25,0.25),(0.75,0.25),(0.25,0.75),(0.75,0.75)} so samples 1 & 3 are strictly > 0.5!
    VkSampleLocationEXT sl4[4] = {{0.25f,0.25f},{0.75f,0.25f},{0.25f,0.75f},{0.75f,0.75f}};
    VkPipelineSampleLocationsStateCreateInfoEXT slci{VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT, nullptr,
        VK_TRUE, {VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, VK_SAMPLE_COUNT_4_BIT, {1,1}, 4, sl4}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, &slci, 0, VK_SAMPLE_COUNT_4_BIT};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};

    // Pass 1: depth-only occluder (with tiny dummy FS so custom sample locations run in Mode 4 too!)
    const char* fs_occ = R"(#version 450
void main() {}
)";
    VkShaderModule fm_occ = make_mod(c.dev, fs_occ, "frag");
    VkPipelineShaderStageCreateInfo st_occ[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm_occ, "main", nullptr}
    };
    VkPipelineDepthStencilStateCreateInfo ds_occ{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
    VkGraphicsPipelineCreateInfo pci_occ{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st_occ, &vi, &ia, nullptr, &vp, &rs, &ms, &ds_occ, &cb, nullptr, pl, rp, 0};
    VkPipeline p_occ = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci_occ, nullptr, &p_occ));

    // Pass 2: post_depth_coverage reader (depthTest=TRUE, depthWrite=FALSE, LESS)
    VkPipelineShaderStageCreateInfo st_pdc[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
    };
    VkPipelineDepthStencilStateCreateInfo ds_pdc{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, VK_FALSE, VK_COMPARE_OP_LESS};
    VkGraphicsPipelineCreateInfo pci_pdc{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st_pdc, &vi, &ia, nullptr, &vp, &rs, &ms, &ds_pdc, &cb, nullptr, pl, rp, 0};
    VkPipeline p_pdc = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci_pdc, nullptr, &p_pdc));

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    // Occluder edge at x = 16.5 -> NDC x = 16.5/16.0 - 1.0 = +0.03125, z = 0.2
    float pc1[2] = {16.5f / 16.0f - 1.0f, 0.2f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_occ);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc1);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    // Fullscreen quad at z = 0.5 -> column x=16 has ONLY samples 0 (0.25,0.25) and 2 (0.25,0.75) pass -> mask=0x5!
    float pc2[2] = {-1.0f, 0.5f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_pdc);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc2);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    const uint32_t* m = reinterpret_cast<const uint32_t*>(out_buf.ptr);
    uint32_t ml = m[16 * W + 8], me = m[16 * W + 16], mr = m[16 * W + 24];
    printf("  pdc: left=0x%x edge=0x%x right=0x%x (expect 0xf, 0x5, 0x0)\n", ml, me, mr);
    bool ok = (ml == 0xFu && me == 0x5u && mr == 0x0u);
    ok = gt_compare_u32("A2_04_post_depth_cov", m, W * H) && ok;
    record_test("A2_04_post_depth_coverage", ok);

    vkDestroyPipeline(c.dev, p_occ, nullptr); vkDestroyPipeline(c.dev, p_pdc, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr); vkDestroyShaderModule(c.dev, fm_occ, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_buf(c, out_buf); destroy_img(c, dep);
}

// ============================================================================
// A2_05: VK_KHR_fragment_shading_rate (Attachment + Dynamic + Primitive + Fine Depth)
// ============================================================================
static void test_a2_05_fragment_shading_rate(VkCtx& c) {
    uint32_t rcnt = 0;
    VK_CHK(c.pfnGetPhysicalDeviceFragmentShadingRatesKHR(c.pd, &rcnt, nullptr));
    std::vector<VkPhysicalDeviceFragmentShadingRateKHR> rates(rcnt, {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR});
    VK_CHK(c.pfnGetPhysicalDeviceFragmentShadingRatesKHR(c.pd, &rcnt, rates.data()));
    bool has_4x4 = false, has_2x2 = false, has_1x1 = false;
    for (const auto& r : rates) {
        if (r.fragmentSize.width == 4 && r.fragmentSize.height == 4) has_4x4 = true;
        if (r.fragmentSize.width == 2 && r.fragmentSize.height == 2) has_2x2 = true;
        if (r.fragmentSize.width == 1 && r.fragmentSize.height == 1) has_1x1 = true;
    }

    const uint32_t W = 64, H = 64, TW = 16, TH = 16;
    const uint32_t VW = W / TW, VH = H / TH; // 4x4 texels
    ImgObj colA = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj vrsImg = make_img(c, VW, VH, VK_FORMAT_R8_UINT,
        VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    uint8_t vrs_tex[16] = {
        0, 0, 5, 5,   // TL=1x1(0), TR=2x2(5)
        0, 0, 5, 5,
        9, 9, 10, 10, // BL=4x2(9), BR=4x4(10)
        9, 9, 10, 10
    };
    BufObj vrs_stg = make_buf(c, sizeof(vrs_tex), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, vrs_tex);
    BufObj cnt_buf = make_buf(c, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // RenderPass2 with VkFragmentShadingRateAttachmentInfoKHR
    VkAttachmentDescription2 atts[2]{};
    atts[0] = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, nullptr, 0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
               VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    atts[1] = {VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2, nullptr, 0, VK_FORMAT_R8_UINT, VK_SAMPLE_COUNT_1_BIT,
               VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
               VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR};
    VkAttachmentReference2 cref{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT};
    VkAttachmentReference2 vref{VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 1, VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, VK_IMAGE_ASPECT_COLOR_BIT};
    VkFragmentShadingRateAttachmentInfoKHR vrs_ai{VK_STRUCTURE_TYPE_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR, nullptr, &vref, {TW, TH}};
    VkSubpassDescription2 sp{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, &vrs_ai, 0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 0, nullptr, 1, &cref};
    VkRenderPassCreateInfo2 rpci2{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2, nullptr, 0, 2, atts, 1, &sp, 0, nullptr};
    VkRenderPass rpA = VK_NULL_HANDLE;
    VK_CHK(vkCreateRenderPass2(c.dev, &rpci2, nullptr, &rpA));
    VkFramebuffer fbA = make_fb(c, rpA, {colA.view, vrsImg.view}, W, H);

    const char* vsA = R"(#version 450
void main() {
    vec2 p[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fsA = R"(#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(set = 0, binding = 0) buffer CntBuf { uint cnt[4]; };
layout(location = 0) out vec4 o;
void main() {
    uint qx = (gl_FragCoord.x >= 32.0) ? 1u : 0u;
    uint qy = (gl_FragCoord.y >= 32.0) ? 1u : 0u;
    atomicAdd(cnt[qy * 2u + qx], 1u);
    int r = gl_ShadingRateEXT;
    o = vec4(float(r) / 15.0, float((r >> 2) & 3) / 3.0, float(r & 3) / 3.0, 1.0);
}
)";
    // Subtest B: Primitive VRS (4x2) + fine-pixel depth silhouette
    ImgObj colB = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj depB = make_img(c, W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    VkRenderPass rpB = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, true);
    VkFramebuffer fbB = make_fb(c, rpB, {colB.view, depB.view}, W, H);

    const char* vsB = R"(#version 450
#extension GL_EXT_fragment_shading_rate : require
void main() {
    vec2 p[3] = vec2[3](vec2(-0.8, -0.8), vec2(0.8, -0.4), vec2(-0.2, 0.85));
    float z[3] = float[3](0.2, 0.6, 0.8);
    gl_Position = vec4(p[gl_VertexIndex], z[gl_VertexIndex], 1.0);
    gl_PrimitiveShadingRateEXT = gl_ShadingRateFlag4HorizontalPixelsEXT | gl_ShadingRateFlag2VerticalPixelsEXT;
}
)";
    const char* fsB = R"(#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) out vec4 o;
void main() {
    o = vec4(float(gl_ShadingRateEXT) / 15.0, 0.5, 1.0, 1.0);
}
)";
    VkShaderModule vmA = make_mod(c.dev, vsA, "vert"), fmA = make_mod(c.dev, fsA, "frag");
    VkShaderModule vmB = make_mod(c.dev, vsB, "vert"), fmB = make_mod(c.dev, fsB, "frag");

    VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b0};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi{cnt_buf.buf, 0, cnt_buf.sz};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi};
    vkUpdateDescriptorSets(c.dev, 1, &wds, 0, nullptr);

    VkPipelineLayoutCreateInfo plciA{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout plA = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plciA, nullptr, &plA));
    VkPipelineLayoutCreateInfo plciB{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout plB = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plciB, nullptr, &plB));

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
    VkDynamicState dyn_vrs = VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR;
    VkPipelineDynamicStateCreateInfo dyni{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &dyn_vrs};

    VkPipelineShaderStageCreateInfo stA[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vmA, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fmA, "main", nullptr}
    };
    VkGraphicsPipelineCreateInfo pciA{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stA, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, &dyni, plA, rpA, 0};
    VkPipeline pA = VK_NULL_HANDLE; VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pciA, nullptr, &pA));

    VkPipelineShaderStageCreateInfo stB[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vmB, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fmB, "main", nullptr}
    };
    VkPipelineDepthStencilStateCreateInfo dsB{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS};
    VkPipelineFragmentShadingRateStateCreateInfoKHR vrs_stB{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR, nullptr,
        {1,1}, {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR}};
    VkGraphicsPipelineCreateInfo pciB{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &vrs_stB, 0, 2, stB, &vi, &ia, nullptr, &vp, &rs, &ms, &dsB, &cb, nullptr, plB, rpB, 0};
    VkPipeline pB = VK_NULL_HANDLE; VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pciB, nullptr, &pB));

    VkCommandBuffer cmd = begin_one_time(c);
    // Upload VRS attachment
    VkImageMemoryBarrier bv0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        vrsImg.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bv0);
    VkBufferImageCopy bic{}; bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; bic.imageExtent = {VW, VH, 1};
    vkCmdCopyBufferToImage(cmd, vrs_stg.buf, vrsImg.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    VkImageMemoryBarrier bv1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        vrsImg.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, 0, 0, nullptr, 0, nullptr, 1, &bv1);

    VkClearValue cvA{}; cvA.color = {{0,0,0,1}};
    VkRenderPassBeginInfo rpbiA{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rpA, fbA, {{0,0},{W,H}}, 1, &cvA};
    vkCmdBeginRenderPass(cmd, &rpbiA, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pA);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plA, 0, 1, &ds, 0, nullptr);
    VkExtent2D fsz{2, 2};
    VkFragmentShadingRateCombinerOpKHR cops[2] = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR};
    c.pfnCmdSetFragmentShadingRateKHR(cmd, &fsz, cops);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);

    VkClearValue cvB[2]{}; cvB[0].color = {{0,0,0,1}}; cvB[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbiB{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rpB, fbB, {{0,0},{W,H}}, 2, cvB};
    vkCmdBeginRenderPass(cmd, &rpbiB, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pB);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pixA(W * H * 4), pixB(W * H * 4);
    std::vector<float> dep_f(W * H);
    readback_img(c, colA, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixA.data(), pixA.size());
    readback_img(c, colB, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixB.data(), pixB.size());
    readback_img(c, depB, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, dep_f.data(), dep_f.size() * 4);
    const uint32_t* cnt = reinterpret_cast<const uint32_t*>(cnt_buf.ptr);
    printf("  vrs: rates=%u (4x4=%d,2x2=%d,1x1=%d) inv_cnt=(%u,%u,%u,%u) expect=(1024,256,128,64)\n",
           rcnt, (int)has_4x4, (int)has_2x2, (int)has_1x1, cnt[0], cnt[1], cnt[2], cnt[3]);
    bool ok = has_4x4 && has_2x2 && has_1x1 &&
              (cnt[0] == 1024 && cnt[1] == 256 && cnt[2] == 128 && cnt[3] == 64);
    ok = gt_compare_u8("A2_05_vrs_att", pixA.data(), pixA.size(), 1) && ok;
    ok = gt_compare_u8("A2_05_vrs_prim", pixB.data(), pixB.size(), 1) && ok;
    ok = gt_compare_f32("A2_05_vrs_depth", dep_f.data(), dep_f.size(), 1e-5f) && ok;
    record_test("A2_05_fragment_shading_rate", ok);

    vkDestroyPipeline(c.dev, pA, nullptr); vkDestroyPipeline(c.dev, pB, nullptr);
    vkDestroyPipelineLayout(c.dev, plA, nullptr); vkDestroyPipelineLayout(c.dev, plB, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vmA, nullptr); vkDestroyShaderModule(c.dev, fmA, nullptr);
    vkDestroyShaderModule(c.dev, vmB, nullptr); vkDestroyShaderModule(c.dev, fmB, nullptr);
    vkDestroyFramebuffer(c.dev, fbA, nullptr); vkDestroyRenderPass(c.dev, rpA, nullptr);
    vkDestroyFramebuffer(c.dev, fbB, nullptr); vkDestroyRenderPass(c.dev, rpB, nullptr);
    destroy_buf(c, vrs_stg); destroy_buf(c, cnt_buf);
    destroy_img(c, colA); destroy_img(c, vrsImg); destroy_img(c, colB); destroy_img(c, depB);
}

// ============================================================================
// A2_06: VK_EXT_blend_operation_advanced (16 ops + overlap + coherent 2-tri)
// ============================================================================
static void test_a2_06_blend_op_advanced(VkCtx& c) {
    const uint32_t W = 128, H = 32;
    ImgObj col = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fb = make_fb(c, rp, {col.view}, W, H);

    const char* vs_src = R"(#version 450
layout(push_constant) uniform PC { float x0, x1; } pc;
layout(location = 0) out vec4 v_col;
void main() {
    // 2 quads (12 verts): first covers full height y=[-1,1], second overlaps bottom half y=[0,1] (coherent test!)
    uint q = uint(gl_VertexIndex) / 6u;
    uint v = uint(gl_VertexIndex) % 6u;
    float y0 = (q == 0u) ? -1.0 : 0.0;
    vec2 pts[6] = vec2[6](vec2(pc.x0, y0), vec2(pc.x1, y0), vec2(pc.x0, 1.0),
                          vec2(pc.x1, y0), vec2(pc.x1, 1.0), vec2(pc.x0, 1.0));
    gl_Position = vec4(pts[v], 0.5, 1.0);
    // Premultiplied colors (rgb <= a) for exact spec behavior
    v_col = (q == 0u) ? vec4(0.54, 0.24, 0.12, 0.60) : vec4(0.10, 0.42, 0.24, 0.50);
}
)";
    const char* fs_src = R"(#version 450
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o;
void main() { o = v_col; }
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm = make_mod(c.dev, fs_src, "frag");
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 8};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    struct Case { VkBlendOp op; VkBlendOverlapEXT ov; };
    const Case cases[16] = {
        {VK_BLEND_OP_SRC_OVER_EXT,       VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_XOR_EXT,            VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_MULTIPLY_EXT,       VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_SCREEN_EXT,         VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_OVERLAY_EXT,        VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_COLORDODGE_EXT,     VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_COLORBURN_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_HARDLIGHT_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_SOFTLIGHT_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_DIFFERENCE_EXT,     VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_EXCLUSION_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_HSL_HUE_EXT,        VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_HSL_SATURATION_EXT, VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_HSL_COLOR_EXT,      VK_BLEND_OVERLAP_UNCORRELATED_EXT},
        {VK_BLEND_OP_SRC_OVER_EXT,       VK_BLEND_OVERLAP_DISJOINT_EXT},
        {VK_BLEND_OP_SRC_OVER_EXT,       VK_BLEND_OVERLAP_CONJOINT_EXT},
    };
    VkPipeline pipes[16]{};
    for (int i = 0; i < 16; ++i) {
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", nullptr}
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
            VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = VK_TRUE;
        cba.colorBlendOp = cases[i].op;
        cba.alphaBlendOp = cases[i].op;
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendAdvancedStateCreateInfoEXT adv{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_ADVANCED_STATE_CREATE_INFO_EXT, nullptr, VK_TRUE, VK_TRUE, cases[i].ov};
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, &adv, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, st, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
        VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipes[i]));
    }

    VkCommandBuffer cmd = begin_one_time(c);
    VkClearValue cv{}; cv.color = {{0.21f, 0.42f, 0.56f, 0.70f}}; // premultiplied dst (rgb <= a)
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    for (int i = 0; i < 16; ++i) {
        float xs[2] = {-1.0f + (float)i * (2.0f / 16.0f), -1.0f + (float)(i + 1) * (2.0f / 16.0f)};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[i]);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, xs);
        vkCmdDraw(cmd, 12, 1, 0, 0);
    }
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> pix(W * H * 4);
    readback_img(c, col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pix.data(), pix.size());

    // Sanity check SRC_OVER (strip 0) vs XOR (strip 1) vs MULTIPLY (strip 2) vs HSL_HUE (strip 11)
    const uint8_t* p_over = &pix[(8 * W + 4) * 4];
    const uint8_t* p_xor  = &pix[(8 * W + 12) * 4];
    const uint8_t* p_mul  = &pix[(8 * W + 20) * 4];
    bool ok = (p_over[3] > 215 && p_xor[3] < 130 && p_mul[0] < p_over[0]);
    printf("  adv_blend: over=(%u,%u,%u,%u) xor=(%u,%u,%u,%u) mul=(%u,%u,%u,%u)\n",
           p_over[0],p_over[1],p_over[2],p_over[3], p_xor[0],p_xor[1],p_xor[2],p_xor[3], p_mul[0],p_mul[1],p_mul[2],p_mul[3]);
    ok = gt_compare_u8("A2_06_adv_blend", pix.data(), pix.size(), 1) && ok;
    record_test("A2_06_blend_op_advanced", ok);

    for (int i = 0; i < 16; ++i) vkDestroyPipeline(c.dev, pipes[i], nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm, nullptr);
    vkDestroyFramebuffer(c.dev, fb, nullptr); vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, col);
}

// ============================================================================
// A2_07: VK_KHR_dynamic_rendering_local_read (Location swap + BY_REGION barrier + subpassLoad)
// ============================================================================
static void test_a2_07_dyn_rendering_local_read(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj img0 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj img1 = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);

    const char* vs_src = R"(#version 450
void main() {
    vec2 p[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,-1), vec2(1,1), vec2(-1,1));
    gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
)";
    const char* fs_p1 = R"(#version 450
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    float t = gl_FragCoord.x / 64.0;
    o0 = vec4(1.0, 0.25, t * 0.5, 1.0);   // remapped to img1!
    o1 = vec4(0.0, 0.5, 1.0 - t * 0.5, 1.0); // remapped to img0!
}
)";
    const char* fs_p2 = R"(#version 450
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput in0;
layout(input_attachment_index = 1, set = 0, binding = 1) uniform subpassInput in1;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    vec4 a = subpassLoad(in0); // img0 (sky blue)
    vec4 b = subpassLoad(in1); // img1 (orange)
    o0 = 0.5 * a + 0.5 * b;
    o1 = abs(b - a);
}
)";
    VkShaderModule vm = make_mod(c.dev, vs_src, "vert");
    VkShaderModule fm1 = make_mod(c.dev, fs_p1, "frag");
    VkShaderModule fm2 = make_mod(c.dev, fs_p2, "frag");

    VkDescriptorSetLayoutBinding bs[2] = {
        {0, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bs};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 2};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE; VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkDescriptorImageInfo dii[2] = {
        {VK_NULL_HANDLE, img0.view, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR},
        {VK_NULL_HANDLE, img1.view, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR}
    };
    VkWriteDescriptorSet wds[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, &dii[0]},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, &dii[1]}
    };
    vkUpdateDescriptorSets(c.dev, 2, wds, 0, nullptr);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkFormat fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 2, fmts, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp0{0,0,(float)W,(float)H,0,1}; VkRect2D sc0{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba[2]{}; cba[0].colorWriteMask = 0xF; cba[1].colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cba};

    uint32_t loc_swap[2] = {1u, 0u};
    VkRenderingAttachmentLocationInfoKHR p1_loc{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, &prci, 2, loc_swap};
    VkPipelineShaderStageCreateInfo st1[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm1, "main", nullptr}
    };
    VkGraphicsPipelineCreateInfo pci1{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &p1_loc, 0, 2, st1, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, VK_NULL_HANDLE, 0};
    VkPipeline p1 = VK_NULL_HANDLE; VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci1, nullptr, &p1));

    uint32_t loc_id[2] = {0u, 1u};
    VkRenderingInputAttachmentIndexInfoKHR p2_in{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, &prci, 2, loc_id, nullptr, nullptr};
    VkRenderingAttachmentLocationInfoKHR p2_loc{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, &p2_in, 2, loc_id};
    VkPipelineShaderStageCreateInfo st2[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm2, "main", nullptr}
    };
    VkGraphicsPipelineCreateInfo pci2{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &p2_loc, 0, 2, st2, &vi, &ia, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, VK_NULL_HANDLE, 0};
    VkPipeline p2 = VK_NULL_HANDLE; VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pci2, nullptr, &p2));

    VkCommandBuffer cmd = begin_one_time(c);
    VkImageMemoryBarrier2 b_in[2]{};
    for (int i = 0; i < 2; ++i) {
        b_in[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            (i == 0 ? img0.img : img1.img), {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    }
    VkDependencyInfo dep_in{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 2, b_in};
    vkCmdPipelineBarrier2(cmd, &dep_in);

    VkRenderingAttachmentInfo r_atts[2]{};
    for (int i = 0; i < 2; ++i) {
        r_atts[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, nullptr, (i == 0 ? img0.view : img1.view),
            VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR, VK_RESOLVE_MODE_NONE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0,0,0,1}}}};
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, {{0,0},{W,H}}, 1, 0, 2, r_atts};
    vkCmdBeginRendering(cmd, &ri);

    // Pass 1: swapped attachment locations {1, 0}
    VkRenderingAttachmentLocationInfoKHR dyn_swap{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, nullptr, 2, loc_swap};
    c.pfnCmdSetRenderingAttachmentLocationsKHR(cmd, &dyn_swap);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p1);
    vkCmdDraw(cmd, 6, 1, 0, 0);

    // Local-read BY_REGION memory barrier inside dynamic rendering!
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT};
    VkDependencyInfo dep_lr{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, VK_DEPENDENCY_BY_REGION_BIT, 1, &mb};
    vkCmdPipelineBarrier2(cmd, &dep_lr);

    // Pass 2: identity locations {0, 1} + input attachment indices {0, 1} + subpassLoad
    VkRenderingAttachmentLocationInfoKHR dyn_id{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, nullptr, 2, loc_id};
    VkRenderingInputAttachmentIndexInfoKHR dyn_in{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, nullptr, 2, loc_id, nullptr, nullptr};
    c.pfnCmdSetRenderingAttachmentLocationsKHR(cmd, &dyn_id);
    c.pfnCmdSetRenderingInputAttachmentIndicesKHR(cmd, &dyn_in);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p2);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    vkCmdEndRendering(cmd);
    end_and_wait(c, cmd);

    std::vector<uint8_t> d0(W * H * 4), d1(W * H * 4);
    readback_img(c, img0, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR, d0.data(), d0.size());
    readback_img(c, img1, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR, d1.data(), d1.size());
    // At x=0 (t≈0): a=(0, 0.5, 1.0, 1), b=(1, 0.25, 0, 1) -> o0=(0.5, 0.375, 0.5, 1)≈(128,96,128), o1=(1, 0.25, 1, 0)≈(255,64,255)
    const uint8_t* p0 = &d0[(32 * W + 0) * 4];
    const uint8_t* q1 = &d1[(32 * W + 0) * 4];
    bool ok = (std::abs((int)p0[0] - 128) <= 2 && std::abs((int)p0[1] - 96) <= 2 && std::abs((int)p0[2] - 128) <= 2) &&
              (q1[0] >= 253 && std::abs((int)q1[1] - 64) <= 2 && q1[2] >= 250);
    printf("  local_read: img0=(%u,%u,%u,%u) img1=(%u,%u,%u,%u)\n", p0[0],p0[1],p0[2],p0[3], q1[0],q1[1],q1[2],q1[3]);
    ok = gt_compare_u8("A2_07_local_read_img0", d0.data(), d0.size(), 1) && ok;
    ok = gt_compare_u8("A2_07_local_read_img1", d1.data(), d1.size(), 1) && ok;
    record_test("A2_07_dyn_rendering_local_read", ok);

    vkDestroyPipeline(c.dev, p1, nullptr); vkDestroyPipeline(c.dev, p2, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, vm, nullptr); vkDestroyShaderModule(c.dev, fm1, nullptr); vkDestroyShaderModule(c.dev, fm2, nullptr);
    destroy_img(c, img0); destroy_img(c, img1);
}

// ============================================================================
// Wave A3 Helpers (AS Build + SBT Alignment)
// ============================================================================
static uint32_t align_u32(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

struct AsObj {
    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
    BufObj buf;
    uint64_t bda = 0;
};

static void destroy_as(VkCtx& c, AsObj& o) {
    if (o.as) c.pfnDestroyAS(c.dev, o.as, nullptr);
    destroy_buf(c, o.buf);
    o = {};
}

static AsObj build_blas_tris(VkCtx& c, const std::vector<float>& verts_xyz,
                             VkBuildAccelerationStructureFlagsKHR build_flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                             VkGeometryFlagsKHR geom_flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
                             const VkAccelerationStructureTrianglesOpacityMicromapEXT* omm_ext = nullptr) {
    uint32_t nverts = (uint32_t)(verts_xyz.size() / 3);
    uint32_t ntris = nverts / 3;
    BufObj vbuf = make_buf(c, verts_xyz.size() * sizeof(float),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        verts_xyz.data());
    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = geom_flags;
    geom.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    geom.geometry.triangles.pNext = omm_ext;
    geom.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    geom.geometry.triangles.vertexData.deviceAddress = vbuf.bda;
    geom.geometry.triangles.vertexStride = 12;
    geom.geometry.triangles.maxVertex = nverts - 1u;
    geom.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = build_flags;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    c.pfnGetASBuildSizes(c.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &ntris, &sz);

    AsObj out{};
    out.buf = make_buf(c, std::max<VkDeviceSize>(sz.accelerationStructureSize, 256),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    asci.buffer = out.buf.buf;
    asci.size = sz.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    VK_CHK(c.pfnCreateAS(c.dev, &asci, nullptr, &out.as));

    BufObj scratch = make_buf(c, std::max<VkDeviceSize>(sz.buildScratchSize, 4096) + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    uint64_t scr_addr = (scratch.bda + 255ull) & ~255ull;
    bgi.dstAccelerationStructure = out.as;
    bgi.scratchData.deviceAddress = scr_addr;

    VkAccelerationStructureBuildRangeInfoKHR rng{ntris, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* prng = &rng;
    VkCommandBuffer cmd = begin_one_time(c);
    c.pfnCmdBuildAS(cmd, 1, &bgi, &prng);
    end_and_wait(c, cmd);

    VkAccelerationStructureDeviceAddressInfoKHR dai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, out.as};
    out.bda = c.pfnGetASAddr(c.dev, &dai);
    destroy_buf(c, scratch);
    destroy_buf(c, vbuf);
    return out;
}

static AsObj build_tlas_insts(VkCtx& c, const std::vector<VkAccelerationStructureInstanceKHR>& insts) {
    uint32_t ninst = (uint32_t)insts.size();
    BufObj ibuf = make_buf(c, insts.size() * sizeof(VkAccelerationStructureInstanceKHR),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        insts.data());
    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geom.geometry.instances.arrayOfPointers = VK_FALSE;
    geom.geometry.instances.data.deviceAddress = ibuf.bda;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    c.pfnGetASBuildSizes(c.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &ninst, &sz);

    AsObj out{};
    out.buf = make_buf(c, std::max<VkDeviceSize>(sz.accelerationStructureSize, 256),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    asci.buffer = out.buf.buf;
    asci.size = sz.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    VK_CHK(c.pfnCreateAS(c.dev, &asci, nullptr, &out.as));

    BufObj scratch = make_buf(c, std::max<VkDeviceSize>(sz.buildScratchSize, 4096) + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    uint64_t scr_addr = (scratch.bda + 255ull) & ~255ull;
    bgi.dstAccelerationStructure = out.as;
    bgi.scratchData.deviceAddress = scr_addr;

    VkAccelerationStructureBuildRangeInfoKHR rng{ninst, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* prng = &rng;
    VkCommandBuffer cmd = begin_one_time(c);
    c.pfnCmdBuildAS(cmd, 1, &bgi, &prng);
    end_and_wait(c, cmd);

    VkAccelerationStructureDeviceAddressInfoKHR dai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, out.as};
    out.bda = c.pfnGetASAddr(c.dev, &dai);
    destroy_buf(c, scratch);
    destroy_buf(c, ibuf);
    return out;
}

// ============================================================================
// A3_01: VK_EXT_mesh_shader (Task+Mesh, Payload, PerPrim, CullPrim, Indirect/Count, VRS, Queries)
// ============================================================================
static void test_a3_01_mesh_shader(VkCtx& c) {
    const uint32_t W = 64, H = 64;
    ImgObj imgA = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    ImgObj imgB = make_img(c, W, H, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkRenderPass rp = make_rp_color_depth(c, 1, VK_FORMAT_R8G8B8A8_UNORM, false);
    VkFramebuffer fbA = make_fb(c, rp, {imgA.view}, W, H);
    VkFramebuffer fbB = make_fb(c, rp, {imgB.view}, W, H);

    const char* taskA = R"(#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
struct TaskPay {
    uint tile_x;
    vec2 bias;
};
taskPayloadSharedEXT TaskPay pay;
void main() {
    pay.tile_x = gl_WorkGroupID.x;
    pay.bias = vec2(float(gl_WorkGroupID.x) * 0.4 + 0.1, 0.25);
    EmitMeshTasksEXT(2u, 1u, 1u);
}
)";
    const char* meshA = R"(#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
layout(triangles, max_vertices = 9, max_primitives = 3) out;
struct TaskPay {
    uint tile_x;
    vec2 bias;
};
taskPayloadSharedEXT TaskPay pay;
layout(location = 0) out vec2 v_uv[];
layout(location = 1) perprimitiveEXT out vec4 p_col[];
void main() {
    SetMeshOutputsEXT(9u, 3u);
    if (gl_LocalInvocationIndex == 0u) {
        uint tx = pay.tile_x;
        uint ty = gl_WorkGroupID.x;
        float x0 = -1.0 + float(tx);
        float x1 = x0 + 1.0;
        float y0 = -1.0 + float(ty);
        float y1 = y0 + 1.0;
        gl_MeshVerticesEXT[0].gl_Position = vec4(x0, y0, 0.5, 1.0); v_uv[0] = vec2(0.0, 0.0);
        gl_MeshVerticesEXT[1].gl_Position = vec4(x1, y0, 0.5, 1.0); v_uv[1] = vec2(1.0, 0.0);
        gl_MeshVerticesEXT[2].gl_Position = vec4(x0, y1, 0.5, 1.0); v_uv[2] = vec2(0.0, 1.0);
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0u, 1u, 2u);
        gl_MeshPrimitivesEXT[0].gl_PrimitiveID = int(tx * 10u + ty * 2u + 0u);
        gl_MeshPrimitivesEXT[0].gl_CullPrimitiveEXT = false;
        p_col[0] = vec4(pay.bias.x, 0.2 + 0.5 * float(ty), 0.75, 1.0);
        gl_MeshVerticesEXT[3].gl_Position = vec4(x1, y0, 0.5, 1.0); v_uv[3] = vec2(1.0, 0.0);
        gl_MeshVerticesEXT[4].gl_Position = vec4(x1, y1, 0.5, 1.0); v_uv[4] = vec2(1.0, 1.0);
        gl_MeshVerticesEXT[5].gl_Position = vec4(x0, y1, 0.5, 1.0); v_uv[5] = vec2(0.0, 1.0);
        gl_PrimitiveTriangleIndicesEXT[1] = uvec3(3u, 4u, 5u);
        gl_MeshPrimitivesEXT[1].gl_PrimitiveID = int(tx * 10u + ty * 2u + 1u);
        gl_MeshPrimitivesEXT[1].gl_CullPrimitiveEXT = false;
        p_col[1] = vec4(0.85, pay.bias.y + 0.3 * float(ty), 0.15 + 0.4 * float(tx), 1.0);
        gl_MeshVerticesEXT[6].gl_Position = vec4(x0, y0, 0.2, 1.0); v_uv[6] = vec2(0.0, 0.0);
        gl_MeshVerticesEXT[7].gl_Position = vec4(x1, y0, 0.2, 1.0); v_uv[7] = vec2(1.0, 0.0);
        gl_MeshVerticesEXT[8].gl_Position = vec4(x1, y1, 0.2, 1.0); v_uv[8] = vec2(1.0, 1.0);
        gl_PrimitiveTriangleIndicesEXT[2] = uvec3(6u, 7u, 8u);
        gl_MeshPrimitivesEXT[2].gl_PrimitiveID = 99;
        gl_MeshPrimitivesEXT[2].gl_CullPrimitiveEXT = true;
        p_col[2] = vec4(0.0, 1.0, 0.0, 1.0);
    }
}
)";
    const char* fragA = R"(#version 460
#extension GL_EXT_mesh_shader : require
layout(location = 0) in vec2 v_uv;
layout(location = 1) perprimitiveEXT in vec4 p_col;
layout(location = 0) out vec4 o;
void main() {
    float pid_f = float(gl_PrimitiveID & 31) / 31.0;
    o = vec4(p_col.r * 0.7 + v_uv.x * 0.25, p_col.g * 0.7 + v_uv.y * 0.25, p_col.b * 0.6 + pid_f * 0.35, 1.0);
}
)";

    const char* meshB = R"(#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_fragment_shading_rate : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(triangles, max_vertices = 4, max_primitives = 2) out;
layout(location = 0) perprimitiveEXT out uint p_drawid[];
void main() {
    SetMeshOutputsEXT(4u, 2u);
    float x0 = (gl_DrawID == 0) ? -1.0 : ((gl_DrawID == 1) ? 0.0 : -1.0);
    float x1 = (gl_DrawID == 0) ?  0.0 : 1.0;
    gl_MeshVerticesEXT[0].gl_Position = vec4(x0, -1.0, 0.5, 1.0);
    gl_MeshVerticesEXT[1].gl_Position = vec4(x1, -1.0, 0.5, 1.0);
    gl_MeshVerticesEXT[2].gl_Position = vec4(x1,  1.0, 0.5, 1.0);
    gl_MeshVerticesEXT[3].gl_Position = vec4(x0,  1.0, 0.5, 1.0);
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0u, 1u, 2u);
    gl_PrimitiveTriangleIndicesEXT[1] = uvec3(0u, 2u, 3u);
    int rate = (gl_DrawID == 0) ? 0 : (gl_ShadingRateFlag2HorizontalPixelsEXT | gl_ShadingRateFlag2VerticalPixelsEXT);
    gl_MeshPrimitivesEXT[0].gl_PrimitiveShadingRateEXT = rate;
    gl_MeshPrimitivesEXT[1].gl_PrimitiveShadingRateEXT = rate;
    p_drawid[0] = uint(gl_DrawID);
    p_drawid[1] = uint(gl_DrawID);
}
)";
    const char* fragB = R"(#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) flat in uint p_drawid;
layout(location = 0) out vec4 o;
void main() {
    if (p_drawid >= 2u) { o = vec4(1.0, 0.0, 0.0, 1.0); return; }
    o = vec4(float(p_drawid) * 0.5 + 0.25, float(gl_ShadingRateEXT) / 15.0, 0.8, 1.0);
}
)";

    VkShaderModule tmA = make_mod(c.dev, taskA, "task"), mmA = make_mod(c.dev, meshA, "mesh"), fmA = make_mod(c.dev, fragA, "frag");
    VkShaderModule mmB = make_mod(c.dev, meshB, "mesh"), fmB = make_mod(c.dev, fragB, "frag");

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkViewport vp0{0, 0, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc0{{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp0, 1, &sc0};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0,
        VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};

    VkPipelineShaderStageCreateInfo stA[3] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TASK_BIT_EXT, tmA, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT, mmA, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fmA, "main", nullptr},
    };
    VkGraphicsPipelineCreateInfo pciA{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 3, stA, nullptr, nullptr, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pA = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pciA, nullptr, &pA));

    VkPipelineShaderStageCreateInfo stB[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT, mmB, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fmB, "main", nullptr},
    };
    VkPipelineFragmentShadingRateStateCreateInfoKHR vrsB{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR, nullptr,
        {1, 1}, {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR}};
    VkGraphicsPipelineCreateInfo pciB{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &vrsB, 0, 2, stB, nullptr, nullptr, nullptr, &vp, &rs, &ms, nullptr, &cb, nullptr, pl, rp, 0};
    VkPipeline pB = VK_NULL_HANDLE;
    VK_CHK(vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &pciB, nullptr, &pB));

    VkQueryPoolCreateInfo qp_mp_ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT, 1, 0};
    VkQueryPool qp_mp = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qp_mp_ci, nullptr, &qp_mp));

    VkQueryPoolCreateInfo qp_ps_ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_PIPELINE_STATISTICS, 1,
        VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT | VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT};
    VkQueryPool qp_ps = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qp_ps_ci, nullptr, &qp_ps));

    struct MeshIndCmd { uint32_t x, y, z, pad; } cmds[3] = {{1,1,1,0}, {1,1,1,0}, {1,1,1,0}};
    uint32_t draw_cnt = 2u;
    BufObj ind_buf = make_buf(c, sizeof(cmds), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, cmds);
    BufObj cnt_buf = make_buf(c, 4, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, &draw_cnt);

    VkCommandBuffer cmd = begin_one_time(c);
    vkCmdResetQueryPool(cmd, qp_mp, 0, 1);
    vkCmdResetQueryPool(cmd, qp_ps, 0, 1);
    VkClearValue cv{}; cv.color = {{0, 0, 0, 1}};
    VkRenderPassBeginInfo rpbiA{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fbA, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbiA, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pA);
    vkCmdBeginQuery(cmd, qp_mp, 0, 0);
    vkCmdBeginQuery(cmd, qp_ps, 0, 0);
    c.pfnCmdDrawMeshTasksEXT(cmd, 2, 1, 1);
    vkCmdEndQuery(cmd, qp_ps, 0);
    vkCmdEndQuery(cmd, qp_mp, 0);
    vkCmdEndRenderPass(cmd);

    VkRenderPassBeginInfo rpbiB{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fbB, {{0,0},{W,H}}, 1, &cv};
    vkCmdBeginRenderPass(cmd, &rpbiB, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pB);
    c.pfnCmdDrawMeshTasksIndirectCountEXT(cmd, ind_buf.buf, 0, cnt_buf.buf, 0, 3, sizeof(MeshIndCmd));
    vkCmdEndRenderPass(cmd);
    end_and_wait(c, cmd);

    uint64_t mp_val = 0, ps_vals[2] = {0, 0};
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_mp, 0, 1, sizeof(mp_val), &mp_val, sizeof(mp_val), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_ps, 0, 1, sizeof(ps_vals), ps_vals, sizeof(ps_vals), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

    std::vector<uint8_t> pixA(W * H * 4), pixB(W * H * 4);
    readback_img(c, imgA, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixA.data(), pixA.size());
    readback_img(c, imgB, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixB.data(), pixB.size());

    bool no_green_leak = true;
    for (size_t i = 0; i < W * H; ++i) {
        if (pixA[i*4+0] < 10 && pixA[i*4+1] > 230 && pixA[i*4+2] < 10) no_green_leak = false;
    }
    uint8_t* pL = &pixB[(32 * W + 16) * 4];
    uint8_t* pR = &pixB[(32 * W + 48) * 4];
    printf("  mesh: mp_gen=%llu task_inv=%llu mesh_inv=%llu no_cull_leak=%d indB_L=(%u,%u,%u) indB_R=(%u,%u,%u)\n",
           (unsigned long long)mp_val, (unsigned long long)ps_vals[0], (unsigned long long)ps_vals[1], (int)no_green_leak,
           pL[0], pL[1], pL[2], pR[0], pR[1], pR[2]);
    uint32_t qdump[3] = {(uint32_t)mp_val, (uint32_t)ps_vals[0], (uint32_t)ps_vals[1]};
    bool ok = no_green_leak && (mp_val >= 8u) && (pL[0] > 50 && pL[0] < 80 && pL[1] == 0) && (pR[0] > 180 && pR[1] > 70);
    ok = gt_compare_u8("A3_01_mesh_task", pixA.data(), pixA.size(), 1) && ok;
    ok = gt_compare_u8("A3_01_mesh_ind_vrs", pixB.data(), pixB.size(), 1) && ok;
    ok = gt_compare_u32("A3_01_mesh_queries", qdump, 3) && ok;
    record_test("A3_01_mesh_shader", ok);

    vkDestroyQueryPool(c.dev, qp_mp, nullptr); vkDestroyQueryPool(c.dev, qp_ps, nullptr);
    destroy_buf(c, ind_buf); destroy_buf(c, cnt_buf);
    vkDestroyPipeline(c.dev, pA, nullptr); vkDestroyPipeline(c.dev, pB, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyShaderModule(c.dev, tmA, nullptr); vkDestroyShaderModule(c.dev, mmA, nullptr); vkDestroyShaderModule(c.dev, fmA, nullptr);
    vkDestroyShaderModule(c.dev, mmB, nullptr); vkDestroyShaderModule(c.dev, fmB, nullptr);
    vkDestroyFramebuffer(c.dev, fbA, nullptr); vkDestroyFramebuffer(c.dev, fbB, nullptr);
    vkDestroyRenderPass(c.dev, rp, nullptr);
    destroy_img(c, imgA); destroy_img(c, imgB);
}

// ============================================================================
// A3_02: VK_KHR_ray_tracing_maintenance1 + RT Pipeline (TraceRays/Indirect/Indirect2 + AS Queries)
// ============================================================================
static void test_a3_02_rt_maintenance1(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    std::vector<float> tris = {
        -0.8f, -0.8f, 1.5f,   0.0f, -0.8f, 1.5f,  -0.4f,  0.8f, 1.5f,
        -0.1f, -0.5f, 2.0f,   0.8f, -0.5f, 2.0f,   0.35f, 0.7f, 2.0f,
    };
    AsObj blas = build_blas_tris(c, tris);
    VkAccelerationStructureInstanceKHR insts[2]{};
    for (int i = 0; i < 2; ++i) {
        insts[i].transform.matrix[0][0] = 1.0f;
        insts[i].transform.matrix[1][1] = 1.0f;
        insts[i].transform.matrix[2][2] = 1.0f;
        insts[i].transform.matrix[0][3] = (i == 0) ? -0.15f : 0.15f;
        insts[i].transform.matrix[2][3] = (i == 0) ? 0.0f : 0.4f;
        insts[i].instanceCustomIndex = (i == 0) ? 10u : 20u;
        insts[i].mask = 0xFF;
        insts[i].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        insts[i].accelerationStructureReference = blas.bda;
    }
    AsObj tlas = build_tlas_insts(c, {insts[0], insts[1]});

    VkQueryPoolCreateInfo qci_sz{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR, 2, 0};
    VkQueryPoolCreateInfo qci_bp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR, 1, 0};
    VkQueryPool qp_sz = VK_NULL_HANDLE, qp_bp = VK_NULL_HANDLE;
    VK_CHK(vkCreateQueryPool(c.dev, &qci_sz, nullptr, &qp_sz));
    VK_CHK(vkCreateQueryPool(c.dev, &qci_bp, nullptr, &qp_bp));
    {
        VkCommandBuffer cmd = begin_one_time(c);
        vkCmdResetQueryPool(cmd, qp_sz, 0, 2);
        vkCmdResetQueryPool(cmd, qp_bp, 0, 1);
        VkAccelerationStructureKHR arr[2] = {blas.as, tlas.as};
        c.pfnCmdWriteASProps(cmd, 2, arr, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR, qp_sz, 0);
        c.pfnCmdWriteASProps(cmd, 1, &tlas.as, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR, qp_bp, 0);
        end_and_wait(c, cmd);
    }
    uint64_t as_sz[2] = {0, 0}, blas_ptrs = 0;
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_sz, 0, 2, sizeof(as_sz), as_sz, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    VK_CHK(vkGetQueryPoolResults(c.dev, qp_bp, 0, 1, sizeof(blas_ptrs), &blas_ptrs, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

    const char* rgen_src = R"(#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer OutBuf { vec4 px[]; };
layout(location = 0) rayPayloadEXT vec4 pay;
void main() {
    vec2 uv = (vec2(gl_LaunchIDEXT.xy) + 0.5) / vec2(gl_LaunchSizeEXT.xy);
    vec3 orig = vec3(uv * 2.0 - 1.0, 0.0);
    pay = vec4(0.0);
    traceRayEXT(tlas, gl_RayFlagsOpaqueEXT, 0xFF, 0, 0, 0, orig, 0.01, vec3(0.0, 0.0, 1.0), 10.0, 0);
    px[gl_LaunchIDEXT.y * gl_LaunchSizeEXT.x + gl_LaunchIDEXT.x] = pay;
}
)";
    const char* rchit_src = R"(#version 460
#extension GL_EXT_ray_tracing : require
layout(shaderRecordEXT, std430) buffer HitRec { vec4 tint; };
layout(location = 0) rayPayloadInEXT vec4 pay;
hitAttributeEXT vec2 attribs;
void main() {
    pay = vec4(float(gl_InstanceCustomIndexEXT) * 0.01 + tint.r,
               attribs.x + tint.g,
               attribs.y + float(gl_PrimitiveID) * 0.25,
               gl_HitTEXT);
}
)";
    const char* rmiss_src = R"(#version 460
#extension GL_EXT_ray_tracing : require
layout(shaderRecordEXT, std430) buffer MissRec { vec4 bg; };
layout(location = 0) rayPayloadInEXT vec4 pay;
void main() { pay = bg; }
)";
    VkShaderModule mrgen = make_mod(c.dev, rgen_src, "rgen");
    VkShaderModule mrchit = make_mod(c.dev, rchit_src, "rchit");
    VkShaderModule mrmiss = make_mod(c.dev, rmiss_src, "rmiss");

    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo st[3] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR, mrgen, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MISS_BIT_KHR, mrmiss, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, mrchit, "main", nullptr},
    };
    VkRayTracingShaderGroupCreateInfoKHR grps[3] = {
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
    };
    VkRayTracingPipelineCreateInfoKHR rtci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, nullptr, 0, 3, st, 3, grps, 1, nullptr, nullptr, nullptr, pl, VK_NULL_HANDLE, -1};
    VkPipeline rtp = VK_NULL_HANDLE;
    VK_CHK(c.pfnCreateRTPipes(c.dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &rtci, nullptr, &rtp));

    uint32_t hsz = c.rt_handle_sz;
    uint32_t rgen_st = align_u32(hsz, c.rt_handle_align);
    uint32_t miss_st = align_u32(hsz + 16u, c.rt_handle_align);
    uint32_t hit_st  = align_u32(hsz + 16u, c.rt_handle_align);
    uint32_t off_miss = align_u32(rgen_st, c.rt_base_align);
    uint32_t off_hit  = align_u32(off_miss + miss_st, c.rt_base_align);
    uint32_t sbt_tot  = off_hit + hit_st;
    std::vector<uint8_t> handles(3u * hsz);
    VK_CHK(c.pfnGetRTGroupHandles(c.dev, rtp, 0, 3, handles.size(), handles.data()));
    std::vector<uint8_t> sbt_data(sbt_tot, 0);
    memcpy(sbt_data.data() + 0, handles.data() + 0 * hsz, hsz);
    memcpy(sbt_data.data() + off_miss, handles.data() + 1 * hsz, hsz);
    float miss_bg[4] = {0.11f, 0.22f, 0.33f, 9.0f};
    memcpy(sbt_data.data() + off_miss + hsz, miss_bg, 16);
    memcpy(sbt_data.data() + off_hit, handles.data() + 2 * hsz, hsz);
    float hit_tint[4] = {0.05f, 0.15f, 0.0f, 0.0f};
    memcpy(sbt_data.data() + off_hit + hsz, hit_tint, 16);
    BufObj sbt_buf = make_buf(c, sbt_tot, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, sbt_data.data());

    VkStridedDeviceAddressRegionKHR r_rgen{sbt_buf.bda, rgen_st, rgen_st};
    VkStridedDeviceAddressRegionKHR r_miss{sbt_buf.bda + off_miss, miss_st, miss_st};
    VkStridedDeviceAddressRegionKHR r_hit {sbt_buf.bda + off_hit,  hit_st,  hit_st};
    VkStridedDeviceAddressRegionKHR r_call{0, 0, 0};

    VkTraceRaysIndirectCommandKHR ind1{W, H, 1};
    VkTraceRaysIndirectCommand2KHR ind2{
        r_rgen.deviceAddress, r_rgen.size,
        r_miss.deviceAddress, r_miss.size, r_miss.stride,
        r_hit.deviceAddress,  r_hit.size,  r_hit.stride,
        0, 0, 0, W, H, 1};
    BufObj ind1_buf = make_buf(c, sizeof(ind1), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, &ind1);
    BufObj ind2_buf = make_buf(c, sizeof(ind2), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, &ind2);

    BufObj out0 = make_buf(c, W * H * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufObj out1 = make_buf(c, W * H * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufObj out2 = make_buf(c, W * H * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    VkDescriptorPoolSize dps[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 3}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 3, 2, dps};
    VkDescriptorPool dp = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetLayout dsls[3] = {dsl, dsl, dsl};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 3, dsls};
    VkDescriptorSet dsets[3]{}; VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, dsets));
    BufObj* outs[3] = {&out0, &out1, &out2};
    for (int i = 0; i < 3; ++i) {
        VkWriteDescriptorSetAccelerationStructureKHR was{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, 1, &tlas.as};
        VkDescriptorBufferInfo dbi{outs[i]->buf, 0, outs[i]->sz};
        VkWriteDescriptorSet w[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &was, dsets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi},
        };
        vkUpdateDescriptorSets(c.dev, 2, w, 0, nullptr);
    }

    VkCommandBuffer cmd = begin_one_time(c);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtp);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl, 0, 1, &dsets[0], 0, nullptr);
    c.pfnCmdTraceRays(cmd, &r_rgen, &r_miss, &r_hit, &r_call, W, H, 1);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl, 0, 1, &dsets[1], 0, nullptr);
    c.pfnCmdTraceRaysInd(cmd, &r_rgen, &r_miss, &r_hit, &r_call, ind1_buf.bda);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl, 0, 1, &dsets[2], 0, nullptr);
    c.pfnCmdTraceRaysInd2(cmd, ind2_buf.bda);
    end_and_wait(c, cmd);

    const float* p0 = reinterpret_cast<const float*>(out0.ptr);
    const float* p1 = reinterpret_cast<const float*>(out1.ptr);
    const float* p2 = reinterpret_cast<const float*>(out2.ptr);
    bool match1 = (memcmp(p0, p1, W * H * 16) == 0);
    bool match2 = (memcmp(p0, p2, W * H * 16) == 0);
    int hits = 0, misses = 0;
    for (uint32_t i = 0; i < W * H; ++i) {
        if (p0[i * 4 + 3] < 5.0f) hits++; else misses++;
    }
    printf("  rt_m1: as_sz=(%llu,%llu) blas_ptrs=%llu hits=%d misses=%d ind1_eq=%d ind2_eq=%d\n",
           (unsigned long long)as_sz[0], (unsigned long long)as_sz[1], (unsigned long long)blas_ptrs,
           hits, misses, (int)match1, (int)match2);
    bool ok = (as_sz[0] > 0 && as_sz[1] > 0 && blas_ptrs == 2 && hits > 100 && misses > 100 && match1 && match2);
    ok = gt_compare_f32("A3_02_rt_m1_trace", p0, W * H * 4, 1e-4f) && ok;
    record_test("A3_02_rt_maintenance1", ok);

    vkDestroyQueryPool(c.dev, qp_sz, nullptr); vkDestroyQueryPool(c.dev, qp_bp, nullptr);
    vkDestroyPipeline(c.dev, rtp, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, mrgen, nullptr); vkDestroyShaderModule(c.dev, mrchit, nullptr); vkDestroyShaderModule(c.dev, mrmiss, nullptr);
    destroy_buf(c, sbt_buf); destroy_buf(c, ind1_buf); destroy_buf(c, ind2_buf);
    destroy_buf(c, out0); destroy_buf(c, out1); destroy_buf(c, out2);
    destroy_as(c, tlas); destroy_as(c, blas);
}

// ============================================================================
// A3_03: VK_KHR_ray_tracing_position_fetch (RayQuery + RT Pipeline RCHIT)
// ============================================================================
static void test_a3_03_rt_position_fetch(VkCtx& c) {
    const uint32_t W = 16, H = 16;
    std::vector<float> tris = {
        -0.9f, -0.7f, 1.5f,   0.1f, -0.4f, 2.0f,  -0.3f,  0.8f, 1.7f,
         0.15f,-0.8f, 1.8f,   0.95f,-0.2f, 1.4f,   0.4f,  0.9f, 2.2f,
    };
    AsObj blas = build_blas_tris(c, tris,
        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR);
    VkAccelerationStructureInstanceKHR inst{};
    inst.transform.matrix[0][0] = 1.0f; inst.transform.matrix[1][1] = 1.0f; inst.transform.matrix[2][2] = 1.0f;
    inst.mask = 0xFF;
    inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    inst.accelerationStructureReference = blas.bda;
    AsObj tlas = build_tlas_insts(c, {inst});

    const char* rq_comp = R"(#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_ray_tracing_position_fetch : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer OutBuf { vec4 res[]; };
void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= 16u || gid.y >= 16u) return;
    vec2 uv = (vec2(gid) + 0.5) / 16.0;
    vec3 orig = vec3(uv * 2.0 - 1.0, 0.0);
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT, 0xFF, orig, 0.01, vec3(0,0,1), 10.0);
    while (rayQueryProceedEXT(rq)) {}
    uint base = (gid.y * 16u + gid.x) * 3u;
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        vec3 pos[3];
        rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, pos);
        res[base + 0u] = vec4(pos[0], 1.0);
        res[base + 1u] = vec4(pos[1], 1.0);
        res[base + 2u] = vec4(pos[2], 1.0);
    } else {
        res[base + 0u] = vec4(0.0);
        res[base + 1u] = vec4(0.0);
        res[base + 2u] = vec4(0.0);
    }
}
)";
    const char* rgen_src = R"(#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer OutBuf { vec4 res[]; };
struct PosPay { vec4 p0, p1, p2; };
layout(location = 0) rayPayloadEXT PosPay pay;
void main() {
    vec2 uv = (vec2(gl_LaunchIDEXT.xy) + 0.5) / vec2(gl_LaunchSizeEXT.xy);
    vec3 orig = vec3(uv * 2.0 - 1.0, 0.0);
    pay.p0 = vec4(0.0); pay.p1 = vec4(0.0); pay.p2 = vec4(0.0);
    traceRayEXT(tlas, gl_RayFlagsOpaqueEXT, 0xFF, 0, 0, 0, orig, 0.01, vec3(0,0,1), 10.0, 0);
    uint base = (gl_LaunchIDEXT.y * gl_LaunchSizeEXT.x + gl_LaunchIDEXT.x) * 3u;
    res[base + 0u] = pay.p0;
    res[base + 1u] = pay.p1;
    res[base + 2u] = pay.p2;
}
)";
    const char* rchit_src = R"(#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_tracing_position_fetch : require
struct PosPay { vec4 p0, p1, p2; };
layout(location = 0) rayPayloadInEXT PosPay pay;
void main() {
    pay.p0 = vec4(gl_HitTriangleVertexPositionsEXT[0], 1.0);
    pay.p1 = vec4(gl_HitTriangleVertexPositionsEXT[1], 1.0);
    pay.p2 = vec4(gl_HitTriangleVertexPositionsEXT[2], 1.0);
}
)";
    const char* rmiss_src = R"(#version 460
#extension GL_EXT_ray_tracing : require
struct PosPay { vec4 p0, p1, p2; };
layout(location = 0) rayPayloadInEXT PosPay pay;
void main() { pay.p0 = vec4(0.0); pay.p1 = vec4(0.0); pay.p2 = vec4(0.0); }
)";
    VkShaderModule mcomp = make_mod(c.dev, rq_comp, "comp");
    VkShaderModule mrgen = make_mod(c.dev, rgen_src, "rgen");
    VkShaderModule mrchit = make_mod(c.dev, rchit_src, "rchit");
    VkShaderModule mrmiss = make_mod(c.dev, rmiss_src, "rmiss");

    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mcomp, "main", nullptr}, pl};
    VkPipeline cp_rq = VK_NULL_HANDLE; VK_CHK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &cp_rq));

    VkPipelineShaderStageCreateInfo st[3] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR, mrgen, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MISS_BIT_KHR, mrmiss, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, mrchit, "main", nullptr},
    };
    VkRayTracingShaderGroupCreateInfoKHR grps[3] = {
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
    };
    VkRayTracingPipelineCreateInfoKHR rtci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, nullptr, 0, 3, st, 3, grps, 1, nullptr, nullptr, nullptr, pl, VK_NULL_HANDLE, -1};
    VkPipeline rtp = VK_NULL_HANDLE; VK_CHK(c.pfnCreateRTPipes(c.dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &rtci, nullptr, &rtp));

    uint32_t hsz = c.rt_handle_sz, hst = align_u32(hsz, c.rt_handle_align);
    uint32_t off1 = align_u32(hst, c.rt_base_align), off2 = align_u32(off1 + hst, c.rt_base_align);
    std::vector<uint8_t> handles(3u * hsz), sbt_data(off2 + hst, 0);
    VK_CHK(c.pfnGetRTGroupHandles(c.dev, rtp, 0, 3, handles.size(), handles.data()));
    memcpy(sbt_data.data(), handles.data(), hsz);
    memcpy(sbt_data.data() + off1, handles.data() + hsz, hsz);
    memcpy(sbt_data.data() + off2, handles.data() + 2 * hsz, hsz);
    BufObj sbt_buf = make_buf(c, sbt_data.size(), VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, sbt_data.data());
    VkStridedDeviceAddressRegionKHR r_rgen{sbt_buf.bda, hst, hst}, r_miss{sbt_buf.bda + off1, hst, hst}, r_hit{sbt_buf.bda + off2, hst, hst}, r_call{};

    BufObj out_rq = make_buf(c, W * H * 3 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufObj out_rt = make_buf(c, W * H * 3 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorPoolSize dps[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 2, dps};
    VkDescriptorPool dp = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetLayout dsls[2] = {dsl, dsl};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 2, dsls};
    VkDescriptorSet dsets[2]{}; VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, dsets));
    BufObj* outs[2] = {&out_rq, &out_rt};
    for (int i = 0; i < 2; ++i) {
        VkWriteDescriptorSetAccelerationStructureKHR was{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, 1, &tlas.as};
        VkDescriptorBufferInfo dbi{outs[i]->buf, 0, outs[i]->sz};
        VkWriteDescriptorSet w[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &was, dsets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi},
        };
        vkUpdateDescriptorSets(c.dev, 2, w, 0, nullptr);
    }

    VkCommandBuffer cmd = begin_one_time(c);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp_rq);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsets[0], 0, nullptr);
    vkCmdDispatch(cmd, W / 8, H / 8, 1);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtp);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl, 0, 1, &dsets[1], 0, nullptr);
    c.pfnCmdTraceRays(cmd, &r_rgen, &r_miss, &r_hit, &r_call, W, H, 1);
    end_and_wait(c, cmd);

    const float* frq = reinterpret_cast<const float*>(out_rq.ptr);
    const float* frt = reinterpret_cast<const float*>(out_rt.ptr);
    bool rq_rt_eq = (memcmp(frq, frt, W * H * 3 * 16) == 0);
    int hit_cnt = 0;
    for (uint32_t i = 0; i < W * H; ++i) if (frq[i * 12 + 3] > 0.5f) hit_cnt++;
    printf("  pos_fetch: hits=%d/%u rq_eq_rt=%d\n", hit_cnt, W * H, (int)rq_rt_eq);
    bool ok = (hit_cnt > 40 && rq_rt_eq);
    ok = gt_compare_f32("A3_03_posfetch_rq", frq, W * H * 12, 1e-6f) && ok;
    ok = gt_compare_f32("A3_03_posfetch_rt", frt, W * H * 12, 1e-6f) && ok;
    record_test("A3_03_rt_position_fetch", ok);

    vkDestroyPipeline(c.dev, cp_rq, nullptr); vkDestroyPipeline(c.dev, rtp, nullptr);
    vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, mcomp, nullptr); vkDestroyShaderModule(c.dev, mrgen, nullptr);
    vkDestroyShaderModule(c.dev, mrchit, nullptr); vkDestroyShaderModule(c.dev, mrmiss, nullptr);
    destroy_buf(c, sbt_buf); destroy_buf(c, out_rq); destroy_buf(c, out_rt);
    destroy_as(c, tlas); destroy_as(c, blas);
}

// ============================================================================
// A3_04: VK_EXT_opacity_micromap (subdiv 1 & 2 Bird-Curve 0xA659, 4-state + Force2State, Special -1..-4)
// ============================================================================
static void test_a3_04_opacity_micromap(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    struct MmObj { VkMicromapEXT mm = VK_NULL_HANDLE; BufObj buf; };
    auto build_mm = [&](const std::vector<VkMicromapUsageEXT>& usages,
                        const std::vector<VkMicromapTriangleEXT>& tris_mm,
                        const std::vector<uint8_t>& raw_data, bool host_build) -> MmObj {
        VkMicromapBuildInfoEXT bi{VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT};
        bi.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
        bi.flags = VK_BUILD_MICROMAP_ALLOW_COMPACTION_BIT_EXT;
        bi.mode = VK_BUILD_MICROMAP_MODE_BUILD_EXT;
        bi.usageCountsCount = (uint32_t)usages.size();
        bi.pUsageCounts = usages.data();
        VkMicromapBuildSizesInfoEXT bsz{VK_STRUCTURE_TYPE_MICROMAP_BUILD_SIZES_INFO_EXT};
        c.pfnGetMMBuildSizes(c.dev, host_build ? VK_ACCELERATION_STRUCTURE_BUILD_TYPE_HOST_KHR : VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &bsz);

        MmObj out{};
        out.buf = make_buf(c, std::max<VkDeviceSize>(bsz.micromapSize, 256),
            VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        VkMicromapCreateInfoEXT mci{VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT};
        mci.buffer = out.buf.buf; mci.size = bsz.micromapSize; mci.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
        VK_CHK(c.pfnCreateMM(c.dev, &mci, nullptr, &out.mm));
        bi.dstMicromap = out.mm;
        bi.triangleArrayStride = sizeof(VkMicromapTriangleEXT);

        if (host_build) {
            std::vector<uint8_t> scr(std::max<size_t>((size_t)bsz.buildScratchSize, 4096) + 256, 0);
            bi.data.hostAddress = raw_data.data();
            bi.triangleArray.hostAddress = tris_mm.data();
            bi.scratchData.hostAddress = (void*)(((uintptr_t)scr.data() + 255u) & ~255ull);
            VK_CHK(c.pfnBuildMM(c.dev, VK_NULL_HANDLE, 1, &bi));
        } else {
            BufObj dbuf = make_buf(c, std::max<size_t>(raw_data.size(), 16),
                VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, raw_data.data());
            BufObj tbuf = make_buf(c, tris_mm.size() * sizeof(VkMicromapTriangleEXT),
                VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, tris_mm.data());
            BufObj scr = make_buf(c, std::max<VkDeviceSize>(bsz.buildScratchSize, 4096) + 256,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
            bi.data.deviceAddress = dbuf.bda;
            bi.triangleArray.deviceAddress = tbuf.bda;
            bi.scratchData.deviceAddress = (scr.bda + 255ull) & ~255ull;
            VkCommandBuffer cmd = begin_one_time(c);
            c.pfnCmdBuildMM(cmd, 1, &bi);
            end_and_wait(c, cmd);
            destroy_buf(c, scr); destroy_buf(c, tbuf); destroy_buf(c, dbuf);
        }
        return out;
    };

    std::vector<uint8_t> mm_bytes = {
        0x0Au, 0x00u, 0x00u, 0x00u,
        0x59u, 0xA6u, 0x00u, 0x00u,
        0xE4u, 0x00u, 0x00u, 0x00u,
    };
    std::vector<VkMicromapTriangleEXT> mm_tris = {
        {0u, 1u, VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT},
        {4u, 2u, VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT},
        {8u, 1u, VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT},
    };
    std::vector<VkMicromapUsageEXT> mm_usages = {
        {1u, 1u, VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT},
        {1u, 2u, VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT},
        {1u, 1u, VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT},
    };
    MmObj mm_dev  = build_mm(mm_usages, mm_tris, mm_bytes, false);
    MmObj mm_host = build_mm(mm_usages, mm_tris, mm_bytes, c.has_omm_host_cmds);

    VkQueryPoolCreateInfo mqci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_MICROMAP_COMPACTED_SIZE_EXT, 1, 0};
    VkQueryPool mqp = VK_NULL_HANDLE;
    uint64_t mm_ser_sz = 1;
    VkResult mqr = vkCreateQueryPool(c.dev, &mqci, nullptr, &mqp);
    if (mqr == VK_SUCCESS && mqp != VK_NULL_HANDLE) {
        VkCommandBuffer cmd = begin_one_time(c);
        vkCmdResetQueryPool(cmd, mqp, 0, 1);
        c.pfnCmdWriteMMProps(cmd, 1, &mm_dev.mm, VK_QUERY_TYPE_MICROMAP_COMPACTED_SIZE_EXT, mqp, 0);
        end_and_wait(c, cmd);
        mm_ser_sz = 0;
        VK_CHK(vkGetQueryPoolResults(c.dev, mqp, 0, 1, sizeof(mm_ser_sz), &mm_ser_sz, sizeof(mm_ser_sz), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    } else {
        printf("  [NOTE] vkCreateQueryPool(MICROMAP_COMPACTED_SIZE_EXT) returned %d on this ICD\n", (int)mqr);
    }

    std::vector<float> omm_verts = {
        -0.95f, -0.95f, 1.0f,  -0.05f, -0.95f, 1.0f,  -0.50f, -0.05f, 1.0f,
         0.05f, -0.95f, 1.0f,   0.95f, -0.95f, 1.0f,   0.50f, -0.05f, 1.0f,
        -0.95f,  0.05f, 1.0f,  -0.05f,  0.05f, 1.0f,  -0.50f,  0.95f, 1.0f,
         0.05f,  0.05f, 1.0f,   0.25f,  0.05f, 1.0f,   0.15f,  0.95f, 1.0f,
         0.27f,  0.05f, 1.0f,   0.47f,  0.05f, 1.0f,   0.37f,  0.95f, 1.0f,
         0.49f,  0.05f, 1.0f,   0.69f,  0.05f, 1.0f,   0.59f,  0.95f, 1.0f,
         0.71f,  0.05f, 1.0f,   0.95f,  0.05f, 1.0f,   0.83f,  0.95f, 1.0f,
    };
    int16_t idx_arr[7] = {
        0, 1, 2,
        (int16_t)VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_TRANSPARENT_EXT,
        (int16_t)VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT,
        (int16_t)VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_TRANSPARENT_EXT,
        (int16_t)VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT,
    };
    BufObj idx_buf = make_buf(c, sizeof(idx_arr),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, idx_arr);

    VkMicromapUsageEXT blas_usages[3] = {
        {1u, 1u, VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT},
        {1u, 2u, VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT},
        {1u, 1u, VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT},
    };
    VkAccelerationStructureTrianglesOpacityMicromapEXT omm_ext_dev{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT};
    omm_ext_dev.indexType = VK_INDEX_TYPE_UINT16;
    omm_ext_dev.indexBuffer.deviceAddress = idx_buf.bda;
    omm_ext_dev.indexStride = sizeof(int16_t);
    omm_ext_dev.baseTriangle = 0;
    omm_ext_dev.usageCountsCount = 3;
    omm_ext_dev.pUsageCounts = blas_usages;
    omm_ext_dev.micromap = mm_dev.mm;

    VkAccelerationStructureTrianglesOpacityMicromapEXT omm_ext_host = omm_ext_dev;
    omm_ext_host.micromap = mm_host.mm;

    AsObj blas_dev  = build_blas_tris(c, omm_verts, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR, 0, &omm_ext_dev);
    AsObj blas_host = build_blas_tris(c, omm_verts, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR, 0, &omm_ext_host);

    VkAccelerationStructureInstanceKHR inst_d{};
    inst_d.transform.matrix[0][0] = 1.0f; inst_d.transform.matrix[1][1] = 1.0f; inst_d.transform.matrix[2][2] = 1.0f;
    inst_d.mask = 0xFF; inst_d.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    inst_d.accelerationStructureReference = blas_dev.bda;
    VkAccelerationStructureInstanceKHR inst_h = inst_d;
    inst_h.accelerationStructureReference = blas_host.bda;
    AsObj tlas_dev  = build_tlas_insts(c, {inst_d});
    AsObj tlas_host = build_tlas_insts(c, {inst_h});

    const char* rq_omm = R"(#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_opacity_micromap : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer OutBuf { uint res[]; };
layout(push_constant) uniform PC { uint rflags; } pc;
void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= 32u || gid.y >= 32u) return;
    vec2 uv = (vec2(gid) + 0.5) / 32.0;
    vec3 orig = vec3(uv * 2.0 - 1.0, 0.0);
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, pc.rflags, 0xFF, orig, 0.01, vec3(0,0,1), 10.0);
    uint cand_hits = 0u;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            cand_hits++;
            rayQueryConfirmIntersectionEXT(rq);
        }
    }
    uint hit = (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) ? 1u : 0u;
    uint pid = hit != 0u ? uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true)) : 0xFu;
    res[gid.y * 32u + gid.x] = (hit << 8u) | (cand_hits << 4u) | (pid & 0xFu);
}
)";
    VkShaderModule mcomp = make_mod(c.dev, rq_omm, "comp");
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mcomp, "main", nullptr}, pl};
    VkPipeline pipe = VK_NULL_HANDLE; VK_CHK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    BufObj out_norm = make_buf(c, W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufObj out_f2s  = make_buf(c, W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufObj out_host = make_buf(c, W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    VkDescriptorPoolSize dps[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 3}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 3, 2, dps};
    VkDescriptorPool dp = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetLayout dsls[3] = {dsl, dsl, dsl};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 3, dsls};
    VkDescriptorSet dsets[3]{}; VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, dsets));
    VkAccelerationStructureKHR tlas_arr[3] = {tlas_dev.as, tlas_dev.as, tlas_host.as};
    BufObj* out_arr[3] = {&out_norm, &out_f2s, &out_host};
    for (int i = 0; i < 3; ++i) {
        VkWriteDescriptorSetAccelerationStructureKHR was{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, 1, &tlas_arr[i]};
        VkDescriptorBufferInfo dbi{out_arr[i]->buf, 0, out_arr[i]->sz};
        VkWriteDescriptorSet w[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &was, dsets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi},
        };
        vkUpdateDescriptorSets(c.dev, 2, w, 0, nullptr);
    }

    VkCommandBuffer cmd = begin_one_time(c);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    uint32_t fl0 = 0u, fl_f2s = 0x400u;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsets[0], 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &fl0);
    vkCmdDispatch(cmd, W / 8, H / 8, 1);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsets[1], 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &fl_f2s);
    vkCmdDispatch(cmd, W / 8, H / 8, 1);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsets[2], 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &fl0);
    vkCmdDispatch(cmd, W / 8, H / 8, 1);
    end_and_wait(c, cmd);

    const uint32_t* rn = reinterpret_cast<const uint32_t*>(out_norm.ptr);
    const uint32_t* rf = reinterpret_cast<const uint32_t*>(out_f2s.ptr);
    const uint32_t* rh = reinterpret_cast<const uint32_t*>(out_host.ptr);
    bool dev_eq_host = (memcmp(rn, rh, W * H * 4) == 0);
    int n_op = 0, n_cand = 0, f2s_cand = 0;
    for (uint32_t i = 0; i < W * H; ++i) {
        if ((rn[i] >> 8) & 1u) { if ((rn[i] >> 4) & 0xFu) n_cand++; else n_op++; }
        if ((rf[i] >> 4) & 0xFu) f2s_cand++;
    }
    printf("  omm: ser_sz=%llu dev_eq_host=%d norm=(op=%d,cand=%d) force2state_cand=%d (expect 0)\n",
           (unsigned long long)mm_ser_sz, (int)dev_eq_host, n_op, n_cand, f2s_cand);
    bool ok = (mm_ser_sz > 0 && dev_eq_host && n_op > 50 && n_cand > 20 && f2s_cand == 0);
    ok = gt_compare_u32("A3_04_omm_norm", rn, W * H) && ok;
    ok = gt_compare_u32("A3_04_omm_force2state", rf, W * H) && ok;
    record_test("A3_04_opacity_micromap", ok);

    if (mqp) vkDestroyQueryPool(c.dev, mqp, nullptr);
    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, mcomp, nullptr);
    destroy_buf(c, out_norm); destroy_buf(c, out_f2s); destroy_buf(c, out_host); destroy_buf(c, idx_buf);
    destroy_as(c, tlas_dev); destroy_as(c, tlas_host); destroy_as(c, blas_dev); destroy_as(c, blas_host);
    c.pfnDestroyMM(c.dev, mm_dev.mm, nullptr); destroy_buf(c, mm_dev.buf);
    c.pfnDestroyMM(c.dev, mm_host.mm, nullptr); destroy_buf(c, mm_host.buf);
}

// ============================================================================
// A3_05: VK_NV_ray_tracing_invocation_reorder (hitObjectNV + reorderThreadNV + ExecuteShader)
// ============================================================================
static void test_a3_05_rt_invocation_reorder(VkCtx& c) {
    const uint32_t W = 32, H = 32;
    std::vector<float> tris = {
        -0.85f, -0.85f, 1.5f,   0.15f, -0.85f, 1.5f,  -0.35f, 0.85f, 1.5f,
         0.05f, -0.60f, 2.0f,   0.90f, -0.60f, 2.0f,   0.45f, 0.80f, 2.0f,
    };
    AsObj blas = build_blas_tris(c, tris);
    VkAccelerationStructureInstanceKHR insts[2]{};
    for (int i = 0; i < 2; ++i) {
        insts[i].transform.matrix[0][0] = 1.0f;
        insts[i].transform.matrix[1][1] = 1.0f;
        insts[i].transform.matrix[2][2] = 1.0f;
        insts[i].transform.matrix[0][3] = (i == 0) ? -0.1f : 0.1f;
        insts[i].transform.matrix[2][3] = (i == 0) ? 0.0f : 0.35f;
        insts[i].instanceCustomIndex = (i == 0) ? 3u : 7u;
        insts[i].mask = 0xFF;
        insts[i].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        insts[i].accelerationStructureReference = blas.bda;
    }
    AsObj tlas = build_tlas_insts(c, {insts[0], insts[1]});

    const char* rgen_ser = R"(#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_NV_shader_invocation_reorder : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer OutBuf { vec4 px[]; };
layout(location = 0) rayPayloadEXT vec4 pay;
void main() {
    vec2 uv = (vec2(gl_LaunchIDEXT.xy) + 0.5) / vec2(gl_LaunchSizeEXT.xy);
    vec3 orig = vec3(uv * 2.0 - 1.0, 0.0);
    hitObjectNV hObj;
    hitObjectRecordEmptyNV(hObj);
    float was_empty = hitObjectIsEmptyNV(hObj) ? 1.0 : 0.0;
    hitObjectTraceRayNV(hObj, tlas, gl_RayFlagsOpaqueEXT, 0xFF, 0, 0, 0, orig, 0.01, vec3(0,0,1), 10.0, 0);
    uint hint = 0u;
    float meta = 0.0;
    if (hitObjectIsHitNV(hObj)) {
        uint ci = hitObjectGetInstanceCustomIndexNV(hObj);
        uint pi = hitObjectGetPrimitiveIndexNV(hObj);
        hint = ci + pi + 1u;
        meta = float(ci * 10u + pi) + was_empty * 0.5;
    } else if (hitObjectIsMissNV(hObj)) {
        meta = -1.0 * was_empty;
    }
    reorderThreadNV(hObj, hint, 4u);
    pay = vec4(0.0);
    hitObjectExecuteShaderNV(hObj, 0);
    px[gl_LaunchIDEXT.y * gl_LaunchSizeEXT.x + gl_LaunchIDEXT.x] = vec4(pay.rgb, meta);
}
)";
    const char* rchit_ser = R"(#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec4 pay;
hitAttributeEXT vec2 bary;
void main() {
    pay = vec4(bary.x, bary.y, float(gl_InstanceCustomIndexEXT) * 0.1 + gl_HitTEXT * 0.1, 1.0);
}
)";
    const char* rmiss_ser = R"(#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec4 pay;
void main() { pay = vec4(0.25, 0.5, 0.75, 0.0); }
)";
    VkShaderModule mrgen = make_mod(c.dev, rgen_ser, "rgen");
    VkShaderModule mrchit = make_mod(c.dev, rchit_ser, "rchit");
    VkShaderModule mrmiss = make_mod(c.dev, rmiss_ser, "rmiss");

    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkPipelineShaderStageCreateInfo st[3] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR, mrgen, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MISS_BIT_KHR, mrmiss, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, mrchit, "main", nullptr},
    };
    VkRayTracingShaderGroupCreateInfoKHR grps[3] = {
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
    };
    VkRayTracingPipelineCreateInfoKHR rtci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, nullptr, 0, 3, st, 3, grps, 1, nullptr, nullptr, nullptr, pl, VK_NULL_HANDLE, -1};
    VkPipeline rtp = VK_NULL_HANDLE; VK_CHK(c.pfnCreateRTPipes(c.dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &rtci, nullptr, &rtp));

    uint32_t hsz = c.rt_handle_sz, hst = align_u32(hsz, c.rt_handle_align);
    uint32_t off1 = align_u32(hst, c.rt_base_align), off2 = align_u32(off1 + hst, c.rt_base_align);
    std::vector<uint8_t> handles(3u * hsz), sbt_data(off2 + hst, 0);
    VK_CHK(c.pfnGetRTGroupHandles(c.dev, rtp, 0, 3, handles.size(), handles.data()));
    memcpy(sbt_data.data(), handles.data(), hsz);
    memcpy(sbt_data.data() + off1, handles.data() + hsz, hsz);
    memcpy(sbt_data.data() + off2, handles.data() + 2 * hsz, hsz);
    BufObj sbt_buf = make_buf(c, sbt_data.size(), VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, sbt_data.data());
    VkStridedDeviceAddressRegionKHR r_rgen{sbt_buf.bda, hst, hst}, r_miss{sbt_buf.bda + off1, hst, hst}, r_hit{sbt_buf.bda + off2, hst, hst}, r_call{};

    BufObj out_buf = make_buf(c, W * H * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkDescriptorPoolSize dps[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, dps};
    VkDescriptorPool dp = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE; VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    VkWriteDescriptorSetAccelerationStructureKHR was{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, 1, &tlas.as};
    VkDescriptorBufferInfo dbi{out_buf.buf, 0, out_buf.sz};
    VkWriteDescriptorSet w[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &was, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi},
    };
    vkUpdateDescriptorSets(c.dev, 2, w, 0, nullptr);

    VkCommandBuffer cmd = begin_one_time(c);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtp);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl, 0, 1, &ds, 0, nullptr);
    c.pfnCmdTraceRays(cmd, &r_rgen, &r_miss, &r_hit, &r_call, W, H, 1);
    end_and_wait(c, cmd);

    const float* pf = reinterpret_cast<const float*>(out_buf.ptr);
    int hits = 0, misses = 0;
    for (uint32_t i = 0; i < W * H; ++i) {
        if (pf[i * 4 + 3] > 0.0f) hits++; else if (pf[i * 4 + 3] == -1.0f) misses++;
    }
    printf("  ser: hits=%d misses=%d (total=%u)\n", hits, misses, W * H);
    bool ok = (hits > 100 && misses > 100 && (hits + misses == (int)(W * H)));
    ok = gt_compare_f32("A3_05_ser_hitobj", pf, W * H * 4, 1e-4f) && ok;
    record_test("A3_05_rt_invocation_reorder", ok);

    vkDestroyPipeline(c.dev, rtp, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, mrgen, nullptr); vkDestroyShaderModule(c.dev, mrchit, nullptr); vkDestroyShaderModule(c.dev, mrmiss, nullptr);
    destroy_buf(c, sbt_buf); destroy_buf(c, out_buf);
    destroy_as(c, tlas); destroy_as(c, blas);
}

// ============================================================================
// Wave A4 SPIR-V Patching Helpers (emit genuine SPV_KHR_* binaries for GT & H20!)
// ============================================================================
static std::vector<uint32_t> spv_replace_ext(const std::vector<uint32_t>& in, const char* from_ext, const char* to_ext) {
    auto push_str = [](std::vector<uint32_t>& o, const char* s) {
        size_t len = strlen(s) + 1u;
        uint32_t nw = (uint32_t)((len + 3u) / 4u);
        o.push_back(((nw + 1u) << 16) | 10u);
        for (uint32_t w = 0; w < nw; ++w) {
            uint32_t word = 0u;
            for (uint32_t b = 0; b < 4u; ++b) {
                size_t idx = (size_t)w * 4u + b;
                if (idx < len) word |= ((uint32_t)(uint8_t)s[idx]) << (b * 8u);
            }
            o.push_back(word);
        }
    };
    std::vector<uint32_t> out(in.begin(), in.begin() + 5);
    for (size_t p = 5; p < in.size(); ) {
        uint32_t wc = in[p] >> 16, op = in[p] & 0xFFFFu;
        if (op == 10u && wc >= 2u) {
            std::string s;
            for (uint32_t w = 1; w < wc; ++w) {
                uint32_t v = in[p + w];
                for (int b = 0; b < 4; ++b) {
                    char ch = (char)((v >> (b * 8)) & 0xFFu);
                    if (!ch) goto done_str;
                    s.push_back(ch);
                }
            }
        done_str:
            if (s == from_ext) { push_str(out, to_ext); p += wc; continue; }
        }
        out.insert(out.end(), in.begin() + p, in.begin() + p + wc);
        p += wc;
    }
    return out;
}

static std::vector<uint32_t> spv_add_ext_cap_emode(const std::vector<uint32_t>& in,
                                                   uint32_t add_cap, const char* add_ext,
                                                   uint32_t add_emode, bool decorate_fmul_strict = false) {
    auto push_str = [](std::vector<uint32_t>& o, const char* s) {
        size_t len = strlen(s) + 1u;
        uint32_t nw = (uint32_t)((len + 3u) / 4u);
        o.push_back(((nw + 1u) << 16) | 10u);
        for (uint32_t w = 0; w < nw; ++w) {
            uint32_t word = 0u;
            for (uint32_t b = 0; b < 4u; ++b) {
                size_t idx = (size_t)w * 4u + b;
                if (idx < len) word |= ((uint32_t)(uint8_t)s[idx]) << (b * 8u);
            }
            o.push_back(word);
        }
    };
    uint32_t entry_id = 0u, f32_ty = 0u;
    std::vector<uint32_t> fmul_ids;
    for (size_t p = 5; p < in.size(); ) {
        uint32_t wc = in[p] >> 16, op = in[p] & 0xFFFFu;
        if (op == 15u && wc >= 3u && entry_id == 0u) entry_id = in[p + 2];
        if (op == 22u && wc == 3u && in[p + 2] == 32u && f32_ty == 0u) f32_ty = in[p + 1];
        if (decorate_fmul_strict && (op == 133u || op == 131u) && wc >= 5u && f32_ty && in[p + 1] == f32_ty) {
            fmul_ids.push_back(in[p + 2]); // OpFMul / OpFSub
        }
        p += wc;
    }
    std::vector<uint32_t> out(in.begin(), in.begin() + 5);
    bool ins_cap = (add_cap == 0u), ins_ext = (add_ext == nullptr), ins_em = (add_emode == 0u);
    bool ins_dec = !decorate_fmul_strict || fmul_ids.empty();
    for (size_t p = 5; p < in.size(); ) {
        uint32_t wc = in[p] >> 16, op = in[p] & 0xFFFFu;
        if (!ins_cap && op != 17u) {
            out.push_back((2u << 16) | 17u); out.push_back(add_cap); ins_cap = true;
        }
        if (!ins_ext && op != 17u && op != 10u) {
            push_str(out, add_ext); ins_ext = true;
        }
        if (!ins_em && entry_id && op != 17u && op != 10u && op != 11u && op != 14u && op != 15u && op != 16u && op != 331u) {
            if (add_emode == 6028u && f32_ty) { // FPFastMathDefault %entry %f32 0 (strict)
                out.push_back((5u << 16) | 16u); out.push_back(entry_id); out.push_back(6028u); out.push_back(f32_ty); out.push_back(0u);
            } else if (add_emode != 6028u) {
                out.push_back((3u << 16) | 16u); out.push_back(entry_id); out.push_back(add_emode);
            }
            ins_em = true;
        }
        if (!ins_dec && op >= 19u && op <= 59u) {
            for (uint32_t fid : fmul_ids) {
                out.push_back((4u << 16) | 71u); out.push_back(fid); out.push_back(40u); out.push_back(0u); // FPFastMathMode None
            }
            ins_dec = true;
        }
        out.insert(out.end(), in.begin() + p, in.begin() + p + wc);
        p += wc;
    }
    return out;
}

static VkShaderModule make_mod_spv(VkDevice dev, const std::vector<uint32_t>& spv) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHK(vkCreateShaderModule(dev, &ci, nullptr, &m));
    return m;
}

static void run_simple_cs(VkCtx& c, const std::vector<uint32_t>& spv,
                          const std::vector<BufObj*>& bufs, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    VkShaderModule sm = make_mod_spv(c.dev, spv);
    std::vector<VkDescriptorSetLayoutBinding> b(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i)
        b[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, (uint32_t)b.size(), b.data()};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE; VK_CHK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr}, pl, VK_NULL_HANDLE, -1};
    VkPipeline pipe = VK_NULL_HANDLE; VK_CHK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp = VK_NULL_HANDLE; VK_CHK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE; VK_CHK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
    std::vector<VkDescriptorBufferInfo> dbis(bufs.size());
    std::vector<VkWriteDescriptorSet> ws(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
        dbis[i] = {bufs[i]->buf, 0, bufs[i]->sz};
        ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i]};
    }
    vkUpdateDescriptorSets(c.dev, (uint32_t)ws.size(), ws.data(), 0, nullptr);
    VkCommandBuffer cmd = begin_one_time(c);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdDispatch(cmd, gx, gy, gz);
    end_and_wait(c, cmd);
    vkDestroyPipeline(c.dev, pipe, nullptr); vkDestroyPipelineLayout(c.dev, pl, nullptr);
    vkDestroyDescriptorPool(c.dev, dp, nullptr); vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    vkDestroyShaderModule(c.dev, sm, nullptr);
}

// ============================================================================
// A4_01: VK_KHR_compute_shader_derivatives (Quads + Linear genuine SPV_KHR)
// ============================================================================
static void test_a4_01_compute_derivatives(VkCtx& c) {
    const char* cs_quads = R"(#version 460
#extension GL_NV_compute_shader_derivatives : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(derivative_group_quadsNV) in;
layout(set = 0, binding = 0, std430) buffer Out { vec4 o[]; };
void main() {
    float x = float(gl_LocalInvocationID.x);
    float y = float(gl_LocalInvocationID.y);
    float f = x * x * 0.5 + x * 3.0 + y * 7.0 + x * y * 0.25;
    o[gl_LocalInvocationIndex] = vec4(dFdx(f), dFdy(f), fwidth(f), dFdxFine(f) - dFdyFine(f));
}
)";
    const char* cs_lin = R"(#version 460
#extension GL_NV_compute_shader_derivatives : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(derivative_group_linearNV) in;
layout(set = 0, binding = 0, std430) buffer Out { vec4 o[]; };
void main() {
    float li = float(gl_LocalInvocationIndex);
    float f = li * 2.5 + float(gl_LocalInvocationID.y) * 1.25;
    o[gl_LocalInvocationIndex] = vec4(dFdx(f), dFdy(f), fwidth(f), dFdxCoarse(f));
}
)";
    // Convert compiled NV SPIR-V extension string -> genuine SPV_KHR_compute_shader_derivatives!
    auto spv_q = spv_replace_ext(compile_glsl(cs_quads, "comp"), "SPV_NV_compute_shader_derivatives", "SPV_KHR_compute_shader_derivatives");
    auto spv_l = spv_replace_ext(compile_glsl(cs_lin, "comp"),   "SPV_NV_compute_shader_derivatives", "SPV_KHR_compute_shader_derivatives");
    BufObj oq = make_buf(c, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufObj ol = make_buf(c, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    run_simple_cs(c, spv_q, {&oq}, 1);
    run_simple_cs(c, spv_l, {&ol}, 1);
    const float* pq = (const float*)oq.ptr;
    const float* pl = (const float*)ol.ptr;
    // At (0,0)-(1,0): f(0,0)=0, f(1,0)=3.5 -> dFdx=3.5; f(0,1)=7 -> dFdy=7.0
    // Linear group: quad0=(0,1,2,3) -> dFdx = f(1)-f(0) = 2.5, dFdy = f(2)-f(0) = 5.0
    printf("  cs_deriv: quads[0]=(%.2f,%.2f,%.2f) linear[0]=(%.2f,%.2f,%.2f)\n",
           pq[0], pq[1], pq[2], pl[0], pl[1], pl[2]);
    bool ok = (fabsf(pq[0] - 3.5f) < 1e-4f && fabsf(pq[1] - 7.0f) < 1e-4f &&
               fabsf(pl[0] - 2.5f) < 1e-4f && fabsf(pl[1] - 5.0f) < 1e-4f);
    ok = gt_compare_f32("A4_01_cs_deriv_quads",  pq, 64 * 4, 1e-5f) && ok;
    ok = gt_compare_f32("A4_01_cs_deriv_linear", pl, 64 * 4, 1e-5f) && ok;
    record_test("A4_01_compute_derivatives", ok);
    destroy_buf(c, oq); destroy_buf(c, ol);
}

// ============================================================================
// A4_02: VK_KHR_shader_quad_control + VK_KHR_shader_maximal_reconvergence
// ============================================================================
static void test_a4_02_quad_control(VkCtx& c) {
    const char* cs_src = R"(#version 460
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_quad : require
#extension GL_EXT_shader_quad_control : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) buffer Out { uint o[]; };
void main() {
    uint i = gl_LocalInvocationID.x;
    uint q = i >> 2u;
    uint l = i & 3u;
    // Quad 0: all true; Quad 1: 0,1,2 true, 3 false; Quad 2: all false; Quad 3: only 2 true; Quad 4..7: pattern
    bool p = (q == 0u) ? true :
             (q == 1u) ? (l < 3u) :
             (q == 2u) ? false :
             (q == 3u) ? (l == 2u) :
             ((q & 1u) != 0u ? (l != 0u) : true);
    uint full_all = subgroupQuadAll(p) ? 1u : 0u;
    uint full_any = subgroupQuadAny(p) ? 2u : 0u;
    // Divergent partially-active quad test: disable lane 3 of every quad!
    // In Quad 1 (l<3 is true for active lanes 0,1,2), QuadAll MUST become true!
    uint div_bits = 0u;
    if (l != 3u) {
        if (subgroupQuadAll(p)) div_bits |= 4u;
        if (subgroupQuadAny(p)) div_bits |= 8u;
    }
    o[i] = full_all | full_any | div_bits;
}
)";
    // Inject genuine SPV_KHR_maximal_reconvergence + OpExecutionMode MaximallyReconvergesKHR (6023)!
    auto spv = spv_add_ext_cap_emode(compile_glsl(cs_src, "comp"), 0u, "SPV_KHR_maximal_reconvergence", 6023u, false);
    BufObj out = make_buf(c, 32 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    run_simple_cs(c, spv, {&out}, 1);
    const uint32_t* pu = (const uint32_t*)out.ptr;
    // Quad 0 lane 0: full(1|2)=3, div(4|8)=12 -> 15
    // Quad 1 lane 0: full(0|2)=2, div(4|8)=12 -> 14 (lane 3 excluded -> active lanes 0,1,2 are ALL true!)
    // Quad 1 lane 3: full(0|2)=2, div=0 -> 2
    // Quad 2 lane 0: 0
    // Quad 3 lane 0: full(0|2)=2, div(0|8)=8 -> 10
    printf("  quad_ctrl: q0l0=0x%x q1l0=0x%x q1l3=0x%x q2l0=0x%x q3l0=0x%x\n",
           pu[0], pu[4], pu[7], pu[8], pu[12]);
    bool ok = (pu[0] == 0xFu && pu[4] == 0xEu && pu[7] == 0x2u && pu[8] == 0x0u && pu[12] == 0xAu);
    ok = gt_compare_u32("A4_02_quad_ctrl", pu, 32) && ok;
    record_test("A4_02_quad_ctrl_reconv", ok);
    destroy_buf(c, out);
}

// ============================================================================
// A4_03: VK_KHR_shader_subgroup_rotate + expect_assume + float_controls2
// ============================================================================
static void test_a4_03_rotate_expect_fc2(VkCtx& c) {
    const char* cs_src = R"(#version 460
#extension GL_KHR_shader_subgroup_rotate : require
#extension GL_EXT_expect_assume : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) buffer OutU { uint ou[]; };
layout(set = 0, binding = 1, std430) buffer OutF { vec4 of[]; };
void main() {
    uint i = gl_LocalInvocationID.x;
    assumeEXT(i < 32u);
    uint ei = expectEXT(i, 0u);
    uint r_pos = subgroupRotate(ei * 10u + 1u, 3);
    uint r_neg = subgroupRotate(ei * 10u + 1u, -2);
    uint c4    = subgroupClusteredRotate(ei, 1, 4);
    uint c8    = subgroupClusteredRotate(ei, -1, 8);
    ou[i] = r_pos + r_neg * 1000u + c4 * 1000000u + c8 * 100000000u;

    vec4 v = vec4(float(ei) + 0.25, float(ei) * 0.5, float(ei) * 1.5, 1.0);
    vec4 vr = subgroupClusteredRotate(v, 2, 4);
    // Strict no-contraction float test: (a*b) - (c*d) where a=c=1.000001, b=d=1.000001 -> exact 0.0
    float a = 1.0 + float(ei + 1u) * 1e-6;
    float prod1 = a * a;
    float prod2 = a * a;
    float diff = prod1 - prod2;
    of[i] = vec4(vr.xyz, diff);
}
)";
    // Inject genuine SPV_KHR_float_controls2 (Cap 6029 + FPFastMathDefault 6028 + FPFastMathMode None on fmul/fsub)!
    auto spv = spv_add_ext_cap_emode(compile_glsl(cs_src, "comp"), 6029u, "SPV_KHR_float_controls2", 6028u, true);
    BufObj ou = make_buf(c, 32 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufObj of = make_buf(c, 32 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    run_simple_cs(c, spv, {&ou, &of}, 1);
    const uint32_t* pu = (const uint32_t*)ou.ptr;
    const float* pf = (const float*)of.ptr;
    // Lane 0: r_pos = lane 3 -> 31, r_neg = lane 30 -> 301, c4 = lane 1 -> 1, c8 = lane 7 -> 7
    uint32_t exp0 = 31u + 301u * 1000u + 1u * 1000000u + 7u * 100000000u;
    printf("  rot_exp_fc2: lane0=0x%x (exp=0x%x) vr0=(%.2f,%.2f,%.2f) strict_diff=%.1g\n",
           pu[0], exp0, pf[0], pf[1], pf[2], pf[3]);
    bool ok = (pu[0] == exp0 && fabsf(pf[0] - 2.25f) < 1e-5f && pf[3] == 0.0f);
    ok = gt_compare_u32("A4_03_rot_u32", pu, 32) && ok;
    ok = gt_compare_f32("A4_03_rot_vec4_fc2", pf, 32 * 4, 1e-6f) && ok;
    record_test("A4_03_rotate_expect_fc2", ok);
    destroy_buf(c, ou); destroy_buf(c, of);
}

// ============================================================================
// A4_04: VK_KHR_cooperative_matrix (16x16x16 FP16*FP16+FP32->FP32 Tensor Cores!)
// ============================================================================
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static void test_a4_04_cooperative_matrix(VkCtx& c) {
    uint32_t prop_cnt = 0;
    VK_CHK(c.pfnGetCoopMatPropsKHR(c.pd, &prop_cnt, nullptr));
    std::vector<VkCooperativeMatrixPropertiesKHR> props(prop_cnt);
    for (auto& p : props) p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    if (prop_cnt > 0) VK_CHK(c.pfnGetCoopMatPropsKHR(c.pd, &prop_cnt, props.data()));
    bool has_16x16x16_f16_f32 = false;
    for (const auto& p : props) {
        if (p.MSize == 16 && p.NSize == 16 && p.KSize == 16 &&
            p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            p.scope == VK_SCOPE_SUBGROUP_KHR) {
            has_16x16x16_f16_f32 = true; break;
        }
    }

    const char* cs_coop = R"(#version 460
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) readonly buffer BufA { float16_t A[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufB { float16_t B_col[]; };
layout(set = 0, binding = 2, std430) buffer BufC { float C[]; };
layout(set = 0, binding = 3, std430) buffer BufMeta { uint meta[]; };
void main() {
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> mA;
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> mB;
    coopmat<float,     gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> mC;
    coopMatLoad(mA, A,     0, 16, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(mB, B_col, 0, 16, gl_CooperativeMatrixLayoutColumnMajor);
    coopMatLoad(mC, C,     0, 16, gl_CooperativeMatrixLayoutRowMajor);
    mC = coopMatMulAdd(mA, mB, mC);
    coopMatStore(mC, C, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
    if (gl_LocalInvocationID.x == 0u) meta[0] = uint(mC.length());
}
)";
    // Exact integer/half-integer values in FP16 -> ZERO rounding error across Blackwell & Hopper Tensor Cores!
    std::vector<uint16_t> hA(256), hB_col(256);
    std::vector<float> fA(256), fB(256), fC_init(256), fC_ref(256, 0.0f);
    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < 16; ++k) {
            float va = (float)(((r * 3 + k * 5) % 9) - 4) * 0.5f;
            float vb = (float)(((k * 7 + r * 2) % 7) - 3) * 0.5f;
            fA[r * 16 + k] = va;
            fB[r * 16 + k] = vb; // logical B[row=r][col=k]
            hA[r * 16 + k] = f32_to_f16(va);
            hB_col[k * 16 + r] = f32_to_f16(vb); // ColumnMajor storage: col k, row r!
            fC_init[r * 16 + k] = (float)(r - k) * 0.25f;
        }
    }
    for (int r = 0; r < 16; ++r) {
        for (int col = 0; col < 16; ++col) {
            float acc = fC_init[r * 16 + col];
            for (int k = 0; k < 16; ++k) acc += fA[r * 16 + k] * fB[k * 16 + col];
            fC_ref[r * 16 + col] = acc;
        }
    }
    BufObj bA = make_buf(c, 256 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hA.data());
    BufObj bB = make_buf(c, 256 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hB_col.data());
    BufObj bC = make_buf(c, 256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, fC_init.data());
    BufObj bM = make_buf(c, 16,      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    run_simple_cs(c, compile_glsl(cs_coop, "comp"), {&bA, &bB, &bC, &bM}, 1);
    const float* pC = (const float*)bC.ptr;
    uint32_t mlen = ((const uint32_t*)bM.ptr)[0];
    float max_cpu_err = 0.0f;
    for (int i = 0; i < 256; ++i) max_cpu_err = std::max(max_cpu_err, fabsf(pC[i] - fC_ref[i]));
    printf("  coop_mat: shapes=%u has_16x16x16=%d len=%u max_cpu_err=%.6g C[0]=%.2f(ref=%.2f)\n",
           prop_cnt, (int)has_16x16x16_f16_f32, mlen, max_cpu_err, pC[0], fC_ref[0]);
    bool ok = (prop_cnt > 0 && has_16x16x16_f16_f32 && mlen == 8u && max_cpu_err < 1e-4f);
    ok = gt_compare_f32("A4_04_coop_mat_16x16", pC, 256, 1e-4f) && ok;
    record_test("A4_04_cooperative_matrix", ok);
    destroy_buf(c, bA); destroy_buf(c, bB); destroy_buf(c, bC); destroy_buf(c, bM);
}

// ============================================================================
// A4_05: VK_EXT_shader_atomic_float + VK_NV_shader_subgroup_partitioned + VK_NV_shader_sm_builtins
// ============================================================================
static void test_a4_05_af2_partitioned_sm(VkCtx& c) {
    const char* cs_src = R"(#version 460
#extension GL_EXT_shader_atomic_float : require
#extension GL_NV_shader_subgroup_partitioned : require
#extension GL_NV_shader_sm_builtins : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) buffer BF { float f[]; };
layout(set = 0, binding = 1, std430) buffer BU { uint u[]; };
void main() {
    uint i = gl_LocalInvocationID.x;
    atomicAdd(f[0], float(i + 1u) * 0.5); // sum(1..32)*0.5 = 528*0.5 = 264.0 exact!
    atomicAdd(f[1], float((i & 3u) + 1u) * 0.25); // 8 * (1+2+3+4)*0.25 = 20.0 exact!
    uvec4 part = subgroupPartitionNV(i & 3u);
    uint psum = subgroupPartitionedAddNV(i + 1u, part);
    uint pmax = subgroupPartitionedMaxNV(i + 1u, part);
    bool sm_ok = (gl_SMCountNV > 0u) && (gl_WarpsPerSMNV > 0u) &&
                 (gl_SMIDNV < gl_SMCountNV) && (gl_WarpIDNV < gl_WarpsPerSMNV);
    u[i] = psum + pmax * 1000u + (sm_ok ? 1000000u : 0u);
    if (i == 0u) {
        u[32] = gl_SMCountNV;
        u[33] = gl_WarpsPerSMNV;
    }
}
)";
    float f_init[2] = {0.0f, 0.0f};
    BufObj bF = make_buf(c, 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, f_init);
    BufObj bU = make_buf(c, 34 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    run_simple_cs(c, compile_glsl(cs_src, "comp"), {&bF, &bU}, 1);
    const float* pf = (const float*)bF.ptr;
    const uint32_t* pu = (const uint32_t*)bU.ptr;
    // Group (i&3==0): lanes {0,4,8,12,16,20,24,28} -> values {1,5,9,13,17,21,25,29}: sum=120, max=29 -> 1029120
    printf("  af_part_sm: fsum0=%.1f fsum1=%.1f u[0]=%u sm_cnt=%u warps_per_sm=%u\n",
           pf[0], pf[1], pu[0], pu[32], pu[33]);
    bool ok = (fabsf(pf[0] - 264.0f) < 1e-4f && fabsf(pf[1] - 20.0f) < 1e-4f &&
               pu[0] == 1029120u && pu[32] > 0u && pu[33] > 0u);
    ok = gt_compare_f32("A4_05_af_floats", pf, 2, 1e-5f) && ok;
    ok = gt_compare_u32("A4_05_part_u32", pu, 32) && ok;
    record_test("A4_05_af_partitioned_sm", ok);
    destroy_buf(c, bF); destroy_buf(c, bU);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump-gt") == 0 && i + 1 < argc) { g_dump_dir = argv[++i]; ensure_dir(g_dump_dir); }
        else if (strcmp(argv[i], "--verify-gt") == 0 && i + 1 < argc) { g_verify_dir = argv[++i]; }
    }

    VkCtx c{};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_bucket_a", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    VK_CHK(vkCreateInstance(&ici, nullptr, &c.inst));

    uint32_t pd_cnt = 0;
    VK_CHK(vkEnumeratePhysicalDevices(c.inst, &pd_cnt, nullptr));
    std::vector<VkPhysicalDevice> pds(pd_cnt);
    VK_CHK(vkEnumeratePhysicalDevices(c.inst, &pd_cnt, pds.data()));
    c.pd = pds[0];
    vkGetPhysicalDeviceProperties(c.pd, &c.props);
    printf("=== test_bucket_a on [%s] (API %u.%u.%u) ===\n",
           c.props.deviceName, VK_VERSION_MAJOR(c.props.apiVersion),
           VK_VERSION_MINOR(c.props.apiVersion), VK_VERSION_PATCH(c.props.apiVersion));

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &qf_cnt, qfs.data());
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            c.qfam = i; break;
        }
    }

    // Check advertised Wave A1 + Wave A2 extensions & properties
    const char* req_exts[] = {
        VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
        VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME,
        VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME,
        VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME,
        VK_EXT_MULTI_DRAW_EXTENSION_NAME,
        VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME,
        VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
        VK_EXT_PRIMITIVES_GENERATED_QUERY_EXTENSION_NAME,
        VK_EXT_NESTED_COMMAND_BUFFER_EXTENSION_NAME,
        VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME,
        VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
        VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME,
        VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME,
        VK_EXT_POST_DEPTH_COVERAGE_EXTENSION_NAME,
        VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME,
        VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME,
        VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
        VK_EXT_MESH_SHADER_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME,
        VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME,
        VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME,
        VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
        VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME,
        VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME,
        VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME,
        VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME,
        VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME,
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
        VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
        VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME,
        VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME,
    };
    uint32_t ext_cnt = 0;
    VK_CHK(vkEnumerateDeviceExtensionProperties(c.pd, nullptr, &ext_cnt, nullptr));
    std::vector<VkExtensionProperties> exts(ext_cnt);
    VK_CHK(vkEnumerateDeviceExtensionProperties(c.pd, nullptr, &ext_cnt, exts.data()));
    for (const char* req : req_exts) {
        bool found = false;
        for (const auto& e : exts) if (strcmp(e.extensionName, req) == 0) { found = true; break; }
        if (!found) { fprintf(stderr, "MISSING REQUIRED EXTENSION: %s\n", req); return 2; }
    }

    // Query Wave A2 + Wave A3 + Wave A4 properties
    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV p_smb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV, nullptr};
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR p_cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR, &p_smb};
    VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR p_csd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR, &p_cm};
    VkPhysicalDeviceSubgroupProperties p_sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &p_csd};
    VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV p_ser{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV, &p_sg};
    VkPhysicalDeviceOpacityMicromapPropertiesEXT p_omm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_EXT, &p_ser};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR p_rtp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR, &p_omm};
    VkPhysicalDeviceMeshShaderPropertiesEXT p_ms{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT, &p_rtp};
    VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT p_adv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT, &p_ms};
    VkPhysicalDeviceFragmentShadingRatePropertiesKHR p_vrs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR, &p_adv};
    VkPhysicalDeviceSampleLocationsPropertiesEXT p_sl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT, &p_vrs};
    VkPhysicalDeviceConservativeRasterizationPropertiesEXT p_cr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT, &p_sl};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p_cr};
    vkGetPhysicalDeviceProperties2(c.pd, &p2);
    c.has_cons_under = (p_cr.primitiveUnderestimation == VK_TRUE);
    c.has_cons_fully_cov = (p_cr.fullyCoveredFragmentShaderInputVariable == VK_TRUE);
    c.max_cons_extra = p_cr.maxExtraPrimitiveOverestimationSize;
    c.rt_handle_sz = p_rtp.shaderGroupHandleSize ? p_rtp.shaderGroupHandleSize : 32u;
    c.rt_handle_align = p_rtp.shaderGroupHandleAlignment ? p_rtp.shaderGroupHandleAlignment : 32u;
    c.rt_base_align = p_rtp.shaderGroupBaseAlignment ? p_rtp.shaderGroupBaseAlignment : 64u;
    printf("  a2_props: cons=(over=%.4f maxEx=%.2f under=%u fullCov=%u) sloc=(cnt=0x%x var=%u) vrs=(max=%ux%u tex=%ux%u..%ux%u) adv=(all=%u corr=%u)\n",
           p_cr.primitiveOverestimationSize, p_cr.maxExtraPrimitiveOverestimationSize, p_cr.primitiveUnderestimation, p_cr.fullyCoveredFragmentShaderInputVariable,
           p_sl.sampleLocationSampleCounts, p_sl.variableSampleLocations,
           p_vrs.maxFragmentSize.width, p_vrs.maxFragmentSize.height,
           p_vrs.minFragmentShadingRateAttachmentTexelSize.width, p_vrs.minFragmentShadingRateAttachmentTexelSize.height,
           p_vrs.maxFragmentShadingRateAttachmentTexelSize.width, p_vrs.maxFragmentShadingRateAttachmentTexelSize.height,
           p_adv.advancedBlendAllOperations, p_adv.advancedBlendCorrelatedOverlap);
    printf("  a3_props: mesh=(maxV=%u maxP=%u pay=%u) rt=(hsz=%u halign=%u balign=%u) omm=(s2=%u s4=%u) ser_hint=%u\n",
           p_ms.maxMeshOutputVertices, p_ms.maxMeshOutputPrimitives, p_ms.maxTaskPayloadSize,
           c.rt_handle_sz, c.rt_handle_align, c.rt_base_align,
           p_omm.maxOpacity2StateSubdivisionLevel, p_omm.maxOpacity4StateSubdivisionLevel,
           (unsigned)p_ser.rayTracingInvocationReorderReorderingHint);
    printf("  a4_props: sg_ops=0x%x cs_deriv_mesh=%u coop_stages=0x%x sm=(cnt=%u warps=%u)\n",
           (unsigned)p_sg.supportedOperations, (unsigned)p_csd.meshAndTaskShaderDerivatives,
           (unsigned)p_cm.cooperativeMatrixSupportedStages, p_smb.shaderSMCount, p_smb.shaderWarpsPerSM);

    // Query & verify Wave A1 + Wave A2 + Wave A3 + Wave A4 feature structs
    VkPhysicalDeviceShaderSMBuiltinsFeaturesNV f_smb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV, nullptr};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT f_af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT, &f_smb};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f_af};
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR f_ea{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR, &f_cm};
    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR f_sr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR, &f_ea};
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR f_fc2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR, &f_sr};
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR f_mr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR, &f_fc2};
    VkPhysicalDeviceShaderQuadControlFeaturesKHR f_qc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR, &f_mr};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR f_csd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR, &f_qc};
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV f_ser{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV, &f_csd};
    VkPhysicalDeviceOpacityMicromapFeaturesEXT f_omm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT, &f_ser};
    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR f_rpf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR, &f_omm};
    VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR f_rm1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR, &f_rpf};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR f_rtp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, &f_rm1};
    VkPhysicalDeviceRayQueryFeaturesKHR f_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, &f_rtp};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR f_as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &f_rq};
    VkPhysicalDeviceMeshShaderFeaturesEXT f_ms{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT, &f_as};
    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR f_lr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR, &f_ms};
    VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT f_adv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT, &f_lr};
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR f_vrs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR, &f_adv};
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT f_int{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT, &f_vrs};
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT f_vid{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT, &f_int};
    VkPhysicalDeviceNestedCommandBufferFeaturesEXT f_ncb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT, &f_vid};
    VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT f_pgq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT, &f_ncb};
    VkPhysicalDeviceMultiDrawFeaturesEXT f_md{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT, &f_pgq};
    VkPhysicalDeviceColorWriteEnableFeaturesEXT f_cwe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT, &f_md};
    VkPhysicalDeviceDepthBiasControlFeaturesEXT f_dbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT, &f_cwe};
    VkPhysicalDeviceProvokingVertexFeaturesEXT f_pv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT, &f_dbc};
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR f_bary{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR, &f_pv};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f_bary};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(c.pd, &f2);
    printf("  feats: bary=%u pv=%u dbc=(%u,%u,%u,%u) cwe=%u md=%u pgq=(%u,%u) ncb=(%u,%u,%u) vid=%u | int=(%u,%u,%u) vrs=(%u,%u,%u) advC=%u lr=%u | ms=(%u,%u,%u,%u) rt=(%u,%u,%u,%u,%u,%u)\n",
           f_bary.fragmentShaderBarycentric, f_pv.provokingVertexLast,
           f_dbc.depthBiasControl, f_dbc.leastRepresentableValueForceUnormRepresentation, f_dbc.floatRepresentation, f_dbc.depthBiasExact,
           f_cwe.colorWriteEnable, f_md.multiDraw,
           f_pgq.primitivesGeneratedQuery, f_pgq.primitivesGeneratedQueryWithRasterizerDiscard,
           f_ncb.nestedCommandBuffer, f_ncb.nestedCommandBufferRendering, f_ncb.nestedCommandBufferSimultaneousUse,
           f_vid.vertexInputDynamicState,
           f_int.fragmentShaderPixelInterlock, f_int.fragmentShaderSampleInterlock, f_int.fragmentShaderShadingRateInterlock,
           f_vrs.pipelineFragmentShadingRate, f_vrs.primitiveFragmentShadingRate, f_vrs.attachmentFragmentShadingRate,
           f_adv.advancedBlendCoherentOperations, f_lr.dynamicRenderingLocalRead,
           f_ms.taskShader, f_ms.meshShader, f_ms.primitiveFragmentShadingRateMeshShader, f_ms.meshShaderQueries,
           f_as.accelerationStructure, f_rq.rayQuery, f_rtp.rayTracingPipeline,
           f_rm1.rayTracingPipelineTraceRaysIndirect2, f_rpf.rayTracingPositionFetch, f_omm.micromap);
    c.has_dbias_float = (f_dbc.floatRepresentation == VK_TRUE);
    c.has_omm_host_cmds = (f_omm.micromapHostCommands == VK_TRUE);
    if (!f_bary.fragmentShaderBarycentric || !f_pv.provokingVertexLast ||
        !f_dbc.depthBiasControl || !f_dbc.leastRepresentableValueForceUnormRepresentation ||
        !f_cwe.colorWriteEnable || !f_md.multiDraw ||
        !f_pgq.primitivesGeneratedQuery || !f_pgq.primitivesGeneratedQueryWithRasterizerDiscard ||
        !f_ncb.nestedCommandBuffer || !f_ncb.nestedCommandBufferRendering || !f_ncb.nestedCommandBufferSimultaneousUse ||
        !f_vid.vertexInputDynamicState ||
        !f2.features.alphaToOne || !f2.features.variableMultisampleRate || !f2.features.pipelineStatisticsQuery || !f2.features.inheritedQueries ||
        !f_int.fragmentShaderPixelInterlock || !f_vrs.pipelineFragmentShadingRate || !f_vrs.primitiveFragmentShadingRate || !f_vrs.attachmentFragmentShadingRate ||
        !f_adv.advancedBlendCoherentOperations || !f_lr.dynamicRenderingLocalRead ||
        !f_ms.taskShader || !f_ms.meshShader || !f_ms.meshShaderQueries ||
        !f_as.accelerationStructure || !f_rq.rayQuery || !f_rtp.rayTracingPipeline ||
        !f_rm1.rayTracingMaintenance1 || !f_rm1.rayTracingPipelineTraceRaysIndirect2 ||
        !f_rpf.rayTracingPositionFetch || !f_omm.micromap ||
        !f_ser.rayTracingInvocationReorder ||
        !f_csd.computeDerivativeGroupQuads || !f_csd.computeDerivativeGroupLinear ||
        !f_qc.shaderQuadControl || !f_mr.shaderMaximalReconvergence ||
        !f_fc2.shaderFloatControls2 || !f_sr.shaderSubgroupRotate || !f_sr.shaderSubgroupRotateClustered ||
        !f_ea.shaderExpectAssume || !f_cm.cooperativeMatrix ||
        !f_af.shaderBufferFloat32AtomicAdd ||
        !f_smb.shaderSMBuiltins) {
        fprintf(stderr, "REQUIRED WAVE A1/A2/A3/A4 FEATURE NOT SUPPORTED!\n");
        return 4;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, c.qfam, 1, &prio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, nullptr,
                           (uint32_t)(sizeof(req_exts)/sizeof(req_exts[0])), req_exts, nullptr};
    VK_CHK(vkCreateDevice(c.pd, &dci, nullptr, &c.dev));
    vkGetDeviceQueue(c.dev, c.qfam, 0, &c.q);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, c.qfam};
    VK_CHK(vkCreateCommandPool(c.dev, &cpci, nullptr, &c.cp));

    c.pfnCmdSetDepthBias2EXT = (PFN_vkCmdSetDepthBias2EXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetDepthBias2EXT");
    c.pfnCmdSetColorWriteEnableEXT = (PFN_vkCmdSetColorWriteEnableEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetColorWriteEnableEXT");
    c.pfnCmdDrawMultiEXT = (PFN_vkCmdDrawMultiEXT)vkGetDeviceProcAddr(c.dev, "vkCmdDrawMultiEXT");
    c.pfnCmdDrawMultiIndexedEXT = (PFN_vkCmdDrawMultiIndexedEXT)vkGetDeviceProcAddr(c.dev, "vkCmdDrawMultiIndexedEXT");
    c.pfnCmdSetDiscardRectangleEXT = (PFN_vkCmdSetDiscardRectangleEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetDiscardRectangleEXT");
    c.pfnCmdSetDiscardRectangleEnableEXT = (PFN_vkCmdSetDiscardRectangleEnableEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetDiscardRectangleEnableEXT");
    c.pfnCmdSetDiscardRectangleModeEXT = (PFN_vkCmdSetDiscardRectangleModeEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetDiscardRectangleModeEXT");
    c.pfnCmdSetVertexInputEXT = (PFN_vkCmdSetVertexInputEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetVertexInputEXT");
    c.pfnCmdBeginQueryIndexedEXT = (PFN_vkCmdBeginQueryIndexedEXT)vkGetDeviceProcAddr(c.dev, "vkCmdBeginQueryIndexedEXT");
    c.pfnCmdEndQueryIndexedEXT = (PFN_vkCmdEndQueryIndexedEXT)vkGetDeviceProcAddr(c.dev, "vkCmdEndQueryIndexedEXT");
    c.pfnGetPhysicalDeviceMultisamplePropertiesEXT = (PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT)vkGetInstanceProcAddr(c.inst, "vkGetPhysicalDeviceMultisamplePropertiesEXT");
    c.pfnCmdSetSampleLocationsEXT = (PFN_vkCmdSetSampleLocationsEXT)vkGetDeviceProcAddr(c.dev, "vkCmdSetSampleLocationsEXT");
    c.pfnGetPhysicalDeviceFragmentShadingRatesKHR = (PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR)vkGetInstanceProcAddr(c.inst, "vkGetPhysicalDeviceFragmentShadingRatesKHR");
    c.pfnCmdSetFragmentShadingRateKHR = (PFN_vkCmdSetFragmentShadingRateKHR)vkGetDeviceProcAddr(c.dev, "vkCmdSetFragmentShadingRateKHR");
    c.pfnCmdSetRenderingAttachmentLocationsKHR = (PFN_vkCmdSetRenderingAttachmentLocationsKHR)vkGetDeviceProcAddr(c.dev, "vkCmdSetRenderingAttachmentLocationsKHR");
    c.pfnCmdSetRenderingInputAttachmentIndicesKHR = (PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)vkGetDeviceProcAddr(c.dev, "vkCmdSetRenderingInputAttachmentIndicesKHR");
    c.pfnCmdDrawMeshTasksEXT = (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(c.dev, "vkCmdDrawMeshTasksEXT");
    c.pfnCmdDrawMeshTasksIndirectEXT = (PFN_vkCmdDrawMeshTasksIndirectEXT)vkGetDeviceProcAddr(c.dev, "vkCmdDrawMeshTasksIndirectEXT");
    c.pfnCmdDrawMeshTasksIndirectCountEXT = (PFN_vkCmdDrawMeshTasksIndirectCountEXT)vkGetDeviceProcAddr(c.dev, "vkCmdDrawMeshTasksIndirectCountEXT");
    c.pfnGetASBuildSizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(c.dev, "vkGetAccelerationStructureBuildSizesKHR");
    c.pfnCreateAS = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(c.dev, "vkCreateAccelerationStructureKHR");
    c.pfnDestroyAS = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(c.dev, "vkDestroyAccelerationStructureKHR");
    c.pfnGetASAddr = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(c.dev, "vkGetAccelerationStructureDeviceAddressKHR");
    c.pfnCmdBuildAS = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(c.dev, "vkCmdBuildAccelerationStructuresKHR");
    c.pfnCmdWriteASProps = (PFN_vkCmdWriteAccelerationStructuresPropertiesKHR)vkGetDeviceProcAddr(c.dev, "vkCmdWriteAccelerationStructuresPropertiesKHR");
    c.pfnCreateRTPipes = (PFN_vkCreateRayTracingPipelinesKHR)vkGetDeviceProcAddr(c.dev, "vkCreateRayTracingPipelinesKHR");
    c.pfnGetRTGroupHandles = (PFN_vkGetRayTracingShaderGroupHandlesKHR)vkGetDeviceProcAddr(c.dev, "vkGetRayTracingShaderGroupHandlesKHR");
    c.pfnCmdTraceRays = (PFN_vkCmdTraceRaysKHR)vkGetDeviceProcAddr(c.dev, "vkCmdTraceRaysKHR");
    c.pfnCmdTraceRaysInd = (PFN_vkCmdTraceRaysIndirectKHR)vkGetDeviceProcAddr(c.dev, "vkCmdTraceRaysIndirectKHR");
    c.pfnCmdTraceRaysInd2 = (PFN_vkCmdTraceRaysIndirect2KHR)vkGetDeviceProcAddr(c.dev, "vkCmdTraceRaysIndirect2KHR");
    c.pfnGetMMBuildSizes = (PFN_vkGetMicromapBuildSizesEXT)vkGetDeviceProcAddr(c.dev, "vkGetMicromapBuildSizesEXT");
    c.pfnCreateMM = (PFN_vkCreateMicromapEXT)vkGetDeviceProcAddr(c.dev, "vkCreateMicromapEXT");
    c.pfnDestroyMM = (PFN_vkDestroyMicromapEXT)vkGetDeviceProcAddr(c.dev, "vkDestroyMicromapEXT");
    c.pfnCmdBuildMM = (PFN_vkCmdBuildMicromapsEXT)vkGetDeviceProcAddr(c.dev, "vkCmdBuildMicromapsEXT");
    c.pfnBuildMM = (PFN_vkBuildMicromapsEXT)vkGetDeviceProcAddr(c.dev, "vkBuildMicromapsEXT");
    c.pfnCmdWriteMMProps = (PFN_vkCmdWriteMicromapsPropertiesEXT)vkGetDeviceProcAddr(c.dev, "vkCmdWriteMicromapsPropertiesEXT");
    c.pfnGetCoopMatPropsKHR = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(c.inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    if (!c.pfnCmdSetDepthBias2EXT || !c.pfnCmdSetColorWriteEnableEXT || !c.pfnCmdDrawMultiEXT ||
        !c.pfnCmdDrawMultiIndexedEXT || !c.pfnCmdSetDiscardRectangleEXT || !c.pfnCmdSetDiscardRectangleEnableEXT ||
        !c.pfnCmdSetDiscardRectangleModeEXT || !c.pfnCmdSetVertexInputEXT ||
        !c.pfnCmdBeginQueryIndexedEXT || !c.pfnCmdEndQueryIndexedEXT ||
        !c.pfnGetPhysicalDeviceMultisamplePropertiesEXT || !c.pfnCmdSetSampleLocationsEXT ||
        !c.pfnGetPhysicalDeviceFragmentShadingRatesKHR || !c.pfnCmdSetFragmentShadingRateKHR ||
        !c.pfnCmdSetRenderingAttachmentLocationsKHR || !c.pfnCmdSetRenderingInputAttachmentIndicesKHR ||
        !c.pfnCmdDrawMeshTasksEXT || !c.pfnCmdDrawMeshTasksIndirectEXT || !c.pfnCmdDrawMeshTasksIndirectCountEXT ||
        !c.pfnGetASBuildSizes || !c.pfnCreateAS || !c.pfnDestroyAS || !c.pfnGetASAddr || !c.pfnCmdBuildAS || !c.pfnCmdWriteASProps ||
        !c.pfnCreateRTPipes || !c.pfnGetRTGroupHandles || !c.pfnCmdTraceRays || !c.pfnCmdTraceRaysInd || !c.pfnCmdTraceRaysInd2 ||
        !c.pfnGetMMBuildSizes || !c.pfnCreateMM || !c.pfnDestroyMM || !c.pfnCmdBuildMM || !c.pfnBuildMM || !c.pfnCmdWriteMMProps ||
        !c.pfnGetCoopMatPropsKHR) {
        fprintf(stderr, "MISSING REQUIRED DEVICE/INSTANCE PROC ADDR!\n");
        return 3;
    }

    // Wave A1 (10 tests)
    test_a1_01_barycentric(c);
    test_a1_02_depth_bias_control(c);
    test_a1_03_color_write_enable(c);
    test_a1_04_multi_draw(c);
    test_a1_05_discard_rectangles(c);
    test_a1_06_alpha_to_one(c);
    test_a1_07_variable_multisample(c);
    test_a1_08_queries(c);
    test_a1_09_nested_cb(c);
    test_a1_10_vertex_input_dynamic(c);
    // Wave A2 (7 tests)
    test_a2_01_conservative_rast(c);
    test_a2_02_sample_locations(c);
    test_a2_03_fragment_interlock(c);
    test_a2_04_post_depth_coverage(c);
    test_a2_05_fragment_shading_rate(c);
    test_a2_06_blend_op_advanced(c);
    test_a2_07_dyn_rendering_local_read(c);
    // Wave A3 (5 tests)
    test_a3_01_mesh_shader(c);
    test_a3_02_rt_maintenance1(c);
    test_a3_03_rt_position_fetch(c);
    test_a3_04_opacity_micromap(c);
    test_a3_05_rt_invocation_reorder(c);
    // Wave A4 (5 tests)
    test_a4_01_compute_derivatives(c);
    test_a4_02_quad_control(c);
    test_a4_03_rotate_expect_fc2(c);
    test_a4_04_cooperative_matrix(c);
    test_a4_05_af2_partitioned_sm(c);

    vkDestroyCommandPool(c.dev, c.cp, nullptr);
    vkDestroyDevice(c.dev, nullptr);
    vkDestroyInstance(c.inst, nullptr);

    printf("=== Wave A1+A2+A3+A4 Summary: %d PASSED, %d FAILED ===\n", g_pass_cnt, g_fail_cnt);
    return g_fail_cnt ? 1 : 0;
}

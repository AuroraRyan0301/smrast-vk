// icd_instance.cpp — Vulkan Instance and PhysicalDevice ICD entrypoints
#include "icd_local.h"

// =============================================================================
// Instance & PhysicalDevice API
// =============================================================================
VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceExtensionProperties(
        const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    static const VkExtensionProperties exts[] = {
        { VK_KHR_SURFACE_EXTENSION_NAME, 25 },
        { VK_KHR_XCB_SURFACE_EXTENSION_NAME, 6 },
        { VK_KHR_XLIB_SURFACE_EXTENSION_NAME, 6 },
        { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, 2 },
        { VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME, 1 },
        { VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME, 4 },
        { VK_EXT_DEBUG_UTILS_EXTENSION_NAME, 2 },
    };
    const uint32_t n = sizeof(exts) / sizeof(exts[0]);
    if (!pProps) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    memcpy(pProps, exts, copy * sizeof(VkExtensionProperties));
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceVersion(uint32_t* pApiVersion) {
    *pApiVersion = VK_API_VERSION_1_3;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateInstance(
        const VkInstanceCreateInfo* pCreateInfo, const VkAllocationCallbacks*, VkInstance* pInstance) {
    if (sm_config().xray) {
        g_sm_xray_env = true;
        g_sm_xray_quiet = (sm_config().xray_quiet);
    }
    if (sm_config().prof) {
        g_sm_prof_en = true;
    }
    if (sm_config().diag) {
        g_sm_diag_en = true;
        g_sm_prof_en = true;
    }
    sm_tap_init_env();
    sm_calllog_init_env();
    const char* backend_path = sm_config().backend_icd.empty() ? nullptr : sm_config().backend_icd.c_str();
    void* dl = nullptr;
    if (backend_path && backend_path[0]) {
        dl = dlopen(backend_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    } else {
        static const char* kCandidates[] = {
            "libGLX_nvidia.so.0",
            "/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0",
            "/usr/lib64/libGLX_nvidia.so.0",
            "libvulkan_radeon.so",
            "/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so",
        };
        for (const char* cand : kCandidates) {
            dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
            if (dl) { backend_path = cand; break; }
        }
    }
    if (!dl) {
        fprintf(stderr, "[SmRast] ERROR: failed to load backend Vulkan ICD (set SMRAST_BACKEND_ICD=/path/to/backend_icd.so): %s\n", dlerror());
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto gipa = (PFN_vkGetInstanceProcAddr)dlsym(dl, "vk_icdGetInstanceProcAddr");
    if (!gipa) gipa = (PFN_vkGetInstanceProcAddr)dlsym(dl, "vkGetInstanceProcAddr");
    if (!gipa) return VK_ERROR_INITIALIZATION_FAILED;

    auto create_inst = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create_inst) return VK_ERROR_INITIALIZATION_FAILED;

    // Create headless compute-only backend instance (strip WSI surface extensions so backend never touches X11!)
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "SmRastBackend", 1, "SmRast", 1, VK_API_VERSION_1_3};
    if (pCreateInfo && pCreateInfo->pApplicationInfo) {
        ai = *pCreateInfo->pApplicationInfo;
        if (ai.apiVersion < VK_API_VERSION_1_3) ai.apiVersion = VK_API_VERSION_1_3;
    }
    VkInstanceCreateInfo bci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance real_inst = VK_NULL_HANDLE;
    VkResult r = create_inst(&bci, nullptr, &real_inst);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[SmRast] ERROR: backend vkCreateInstance failed: %d\n", r);
        return r;
    }

    auto* inst = new SmInstance();
    set_loader_magic_value(inst);
    inst->backend_dl = dl;
    inst->real_inst = real_inst;
    inst->fn.gipa = gipa;
#define LOAD_I(name) inst->fn.name = (PFN_vk##name)gipa(real_inst, "vk" #name)
    LOAD_I(DestroyInstance);
    LOAD_I(EnumeratePhysicalDevices);
    LOAD_I(GetPhysicalDeviceProperties);
    LOAD_I(GetPhysicalDeviceProperties2);
    LOAD_I(GetPhysicalDeviceFeatures);
    LOAD_I(GetPhysicalDeviceFeatures2);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties2);
    LOAD_I(GetPhysicalDeviceMemoryProperties);
    LOAD_I(GetPhysicalDeviceMemoryProperties2);
    LOAD_I(GetPhysicalDeviceFormatProperties);
    LOAD_I(GetPhysicalDeviceFormatProperties2);
    LOAD_I(GetPhysicalDeviceImageFormatProperties);
    LOAD_I(EnumerateDeviceExtensionProperties);
    LOAD_I(CreateDevice);
    LOAD_I(GetDeviceProcAddr);
    LOAD_I(GetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    LOAD_I(GetPhysicalDeviceCooperativeMatrixPropertiesNV);
#undef LOAD_I

    uint32_t nd = 0;
    inst->fn.EnumeratePhysicalDevices(real_inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> rpds(nd);
    inst->fn.EnumeratePhysicalDevices(real_inst, &nd, rpds.data());
    if (sm_config().gpu_index >= 0) {
        uint32_t want = (uint32_t)sm_config().gpu_index;
        if (want < rpds.size()) rpds = {rpds[want]};
    }
    for (VkPhysicalDevice rpd : rpds) {
        auto* spd = new SmPhysicalDevice();
        set_loader_magic_value(spd);
        spd->inst = inst;
        spd->real_pd = rpd;
        inst->fn.GetPhysicalDeviceProperties(rpd, &spd->props);
        // Clamp backend drivers advertising Vulkan 1.4+ (e.g. NVIDIA R595 1.4.329) to Vulkan 1.3.275.
        spd->props.apiVersion = sm_clamp_icd_api_version(spd->props.apiVersion);
        inst->fn.GetPhysicalDeviceMemoryProperties(rpd, &spd->mem_props);

        // Dynamic GPU capability probing & cross-vendor Backend Profile (removes H20 hardcoding!)
        spd->caps = sm_probe_device_capabilities(inst, rpd, spd->props);
        spd->profile = sm_build_backend_profile(spd->caps);
        spd->backend_compute_qf = spd->caps.compute_qf;
        spd->backend_compute_qcount = spd->caps.compute_qcount;
        spd->backend_has_sparse = spd->caps.has_sparse_binding;

        // Disable DEVICE_LOCAL|HOST_VISIBLE (BAR1/HVV) CPU mapping only on Hopper datacenter GPUs where BAR1 page-faults!
        if (spd->profile.disable_bar1_hvv && !sm_config().allow_bar1_hvv) {
            for (uint32_t mt = 0; mt < spd->mem_props.memoryTypeCount; ++mt) {
                VkMemoryPropertyFlags& pf = spd->mem_props.memoryTypes[mt].propertyFlags;
                if ((pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                    pf = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                }
            }
        }

        // When Nsight Systems traces Vulkan GPU workloads, NSYS_VK_vkCreateDevice treats vendorID 0x10DE
        // as a native libnvidia-eglcore VkDevice and hands our SmDevice* to NvEglDevtoolsQuery (SIGSEGV).
        // Nsight Systems 2025.6+ preloads libToolsInjectionProxy64.so and dlopens the Vulkan layer with
        // RTLD_LOCAL, so dlsym(RTLD_DEFAULT, ...) returns nullptr; also check the injection env variables.
        auto nsys_vk_active = []() -> bool {
            if (dlsym(RTLD_DEFAULT, "NSYS_VK_vkCreateDevice") != nullptr) return true;
            if (const char* layers = std::getenv("VK_INSTANCE_LAYERS")) {
                if (std::strstr(layers, "VK_LAYER_NV_nsight-sys") != nullptr) return true;
            }
            if (const char* proxy = std::getenv("QUADD_INJECTION_PROXY")) {
                if (std::strstr(proxy, "Vulkan") != nullptr) return true;
            }
            return false;
        };
        if (spd->props.vendorID == 0x10DEu && nsys_vk_active()) {
            spd->props.vendorID = 0x10006u;
        }
        char new_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
        snprintf(new_name, sizeof(new_name), "%.200s (SmRast-VK Compute Rasterizer)", spd->props.deviceName);
        strncpy(spd->props.deviceName, new_name, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1);
        spd->props.deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1] = 0;
        fprintf(stderr, "[SmRast] Initialized on %s (backend %s compute qf=%u queues=%u sparse=%d path=%s)\n",
                spd->props.deviceName,
                spd->caps.compute_qf_is_dedicated ? "pure" : "shared",
                spd->backend_compute_qf,
                std::min(spd->backend_compute_qcount, 8u),
                spd->backend_has_sparse ? 1 : 0,
                sm_raster_path_mode_name(sm_get_raster_path_mode()));
        sm_log_device_capabilities(spd->caps, spd->profile, sm_config().debug_caps);
        inst->phys_devs.push_back(spd);
    }

    *pInstance = reinterpret_cast<VkInstance>(inst);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_DestroyInstance(VkInstance instance, const VkAllocationCallbacks*) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    if (!inst) return;
    for (auto* pd : inst->phys_devs) delete pd;
    if (inst->fn.DestroyInstance && inst->real_inst) inst->fn.DestroyInstance(inst->real_inst, nullptr);
    delete inst;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_EnumeratePhysicalDevices(
        VkInstance instance, uint32_t* pCount, VkPhysicalDevice* pDevices) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    uint32_t n = (uint32_t)inst->phys_devs.size();
    if (!pDevices) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    for (uint32_t i = 0; i < copy; ++i) pDevices[i] = reinterpret_cast<VkPhysicalDevice>(inst->phys_devs[i]);
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceProperties(VkPhysicalDevice pd, VkPhysicalDeviceProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    *p = spd->props;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceProperties2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceProperties2(spd->real_pd, p);
    p->properties = spd->props;
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(p->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR) {
            auto* m5 = reinterpret_cast<VkPhysicalDeviceMaintenance5PropertiesKHR*>(next);
            m5->earlyFragmentMultisampleCoverageAfterSampleCounting = VK_FALSE;
            m5->earlyFragmentSampleMaskTestBeforeSampleCounting = VK_FALSE;
            m5->depthStencilSwizzleOneSupport = VK_TRUE;
            m5->polygonModePointSize = VK_TRUE;
            m5->nonStrictSinglePixelWideLinesUseParallelogram = VK_FALSE;
            m5->nonStrictWideLinesUseParallelogram = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR) {
            auto* m6 = reinterpret_cast<VkPhysicalDeviceMaintenance6PropertiesKHR*>(next);
            m6->blockTexelViewCompatibleMultipleLayers = VK_TRUE;
            m6->maxCombinedImageSamplerDescriptorCount = 1;
            m6->fragmentShadingRateClampCombinerInputs = VK_FALSE;
#ifdef VK_EXT_descriptor_buffer
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT) {
            auto* dbp = reinterpret_cast<VkPhysicalDeviceDescriptorBufferPropertiesEXT*>(next);
            dbp->maxDescriptorBufferBindings = sm_clamp_desc_buf_max_bindings(dbp->maxDescriptorBufferBindings);
            if (dbp->maxResourceDescriptorBufferBindings > 1u) dbp->maxResourceDescriptorBufferBindings -= 1u;
#endif
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR) {
            auto* pdp = reinterpret_cast<VkPhysicalDevicePushDescriptorPropertiesKHR*>(next);
            if (pdp->maxPushDescriptors == 0) pdp->maxPushDescriptors = 32;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT) {
            auto* tfp = reinterpret_cast<VkPhysicalDeviceTransformFeedbackPropertiesEXT*>(next);
            tfp->maxTransformFeedbackStreams = 4;
            tfp->maxTransformFeedbackBuffers = 4;
            tfp->maxTransformFeedbackBufferSize = (1ULL << 30);
            tfp->maxTransformFeedbackStreamDataSize = 512;
            tfp->maxTransformFeedbackBufferDataSize = 512;
            tfp->maxTransformFeedbackBufferDataStride = 512;
            tfp->transformFeedbackQueries = VK_TRUE;
            tfp->transformFeedbackStreamsLinesTriangles = VK_TRUE;
            tfp->transformFeedbackRasterizationStreamSelect = VK_TRUE;
            tfp->transformFeedbackDraw = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceLineRasterizationPropertiesEXT*>(next)->lineSubPixelPrecisionBits = 8u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_PROPERTIES_KHR) {
            reinterpret_cast<VkPhysicalDeviceFragmentShaderBarycentricPropertiesKHR*>(next)->triStripVertexOrderIndependentOfProvokingVertex = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceMultiDrawPropertiesEXT*>(next)->maxMultiDrawCount = 2048u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDiscardRectanglePropertiesEXT*>(next)->maxDiscardRectangles = 8u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_PROPERTIES_EXT) {
            reinterpret_cast<VkPhysicalDeviceNestedCommandBufferPropertiesEXT*>(next)->maxCommandBufferNestingLevel = 64u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT) {
            auto* crp = reinterpret_cast<VkPhysicalDeviceConservativeRasterizationPropertiesEXT*>(next);
            crp->primitiveOverestimationSize = 0.0f;
            crp->maxExtraPrimitiveOverestimationSize = 0.75f;
            crp->extraPrimitiveOverestimationSizeGranularity = 0.25f;
            crp->primitiveUnderestimation = VK_TRUE;
            crp->conservativePointAndLineRasterization = VK_FALSE;
            crp->degenerateTrianglesRasterized = VK_FALSE;
            crp->degenerateLinesRasterized = VK_FALSE;
            crp->fullyCoveredFragmentShaderInputVariable = VK_TRUE;
            crp->conservativeRasterizationPostDepthCoverage = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT) {
            auto* slp = reinterpret_cast<VkPhysicalDeviceSampleLocationsPropertiesEXT*>(next);
            slp->sampleLocationSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
            slp->maxSampleLocationGridSize = {1u, 1u};
            slp->sampleLocationCoordinateRange[0] = 0.0f;
            slp->sampleLocationCoordinateRange[1] = 0.9375f;
            slp->sampleLocationSubPixelBits = 4u;
            slp->variableSampleLocations = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR) {
            auto* fsrp = reinterpret_cast<VkPhysicalDeviceFragmentShadingRatePropertiesKHR*>(next);
            fsrp->minFragmentShadingRateAttachmentTexelSize = {8u, 8u};
            fsrp->maxFragmentShadingRateAttachmentTexelSize = {32u, 32u};
            fsrp->maxFragmentShadingRateAttachmentTexelSizeAspectRatio = 1u;
            fsrp->primitiveFragmentShadingRateWithMultipleViewports = VK_TRUE;
            fsrp->layeredShadingRateAttachments = VK_FALSE;
            fsrp->fragmentShadingRateNonTrivialCombinerOps = VK_TRUE;
            fsrp->maxFragmentSize = {4u, 4u};
            fsrp->maxFragmentSizeAspectRatio = 4u;
            fsrp->maxFragmentShadingRateCoverageSamples = 16u;
            fsrp->maxFragmentShadingRateRasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
            fsrp->fragmentShadingRateWithShaderDepthStencilWrites = VK_TRUE;
            fsrp->fragmentShadingRateWithSampleMask = VK_TRUE;
            fsrp->fragmentShadingRateWithShaderSampleMask = VK_TRUE;
            fsrp->fragmentShadingRateWithConservativeRasterization = VK_TRUE;
            fsrp->fragmentShadingRateWithFragmentShaderInterlock = VK_TRUE;
            fsrp->fragmentShadingRateWithCustomSampleLocations = VK_TRUE;
            fsrp->fragmentShadingRateStrictMultiplyCombiner = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT) {
            auto* bap = reinterpret_cast<VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT*>(next);
            bap->advancedBlendMaxColorAttachments = SM_MAX_MRT;
            bap->advancedBlendIndependentBlend = VK_TRUE;
            bap->advancedBlendNonPremultipliedSrcColor = VK_TRUE;
            bap->advancedBlendNonPremultipliedDstColor = VK_TRUE;
            bap->advancedBlendCorrelatedOverlap = VK_TRUE;
            bap->advancedBlendAllOperations = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR && sm_rt_enabled()) {
            auto* asp = reinterpret_cast<VkPhysicalDeviceAccelerationStructurePropertiesKHR*>(next);
            asp->maxGeometryCount = (1ULL << 24);
            asp->maxInstanceCount = (1ULL << 24);
            asp->maxPrimitiveCount = (1ULL << 29);
            asp->maxPerStageDescriptorAccelerationStructures = 16;
            asp->maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 500000;
            asp->maxDescriptorSetAccelerationStructures = 16;
            asp->maxDescriptorSetUpdateAfterBindAccelerationStructures = 500000;
            asp->minAccelerationStructureScratchOffsetAlignment = 256;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR && sm_rt_enabled()) {
            auto* rtp = reinterpret_cast<VkPhysicalDeviceRayTracingPipelinePropertiesKHR*>(next);
            rtp->shaderGroupHandleSize = 32;
            rtp->maxRayRecursionDepth = 4;
            rtp->maxShaderGroupStride = 4096;
            rtp->shaderGroupBaseAlignment = 64;
            rtp->shaderGroupHandleCaptureReplaySize = 32;
            rtp->maxRayDispatchInvocationCount = (1u << 30);
            rtp->shaderGroupHandleAlignment = 32;
            rtp->maxRayHitAttributeSize = 32;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT) {
            auto* msp = reinterpret_cast<VkPhysicalDeviceMeshShaderPropertiesEXT*>(next);
            msp->maxTaskWorkGroupTotalCount            = 4194304u;
            msp->maxTaskWorkGroupCount[0]              = 65535u;
            msp->maxTaskWorkGroupCount[1]              = 65535u;
            msp->maxTaskWorkGroupCount[2]              = 65535u;
            msp->maxTaskWorkGroupInvocations           = 128u;
            msp->maxTaskWorkGroupSize[0]               = 128u;
            msp->maxTaskWorkGroupSize[1]               = 128u;
            msp->maxTaskWorkGroupSize[2]               = 128u;
            msp->maxTaskPayloadSize                    = 16384u;
            msp->maxTaskSharedMemorySize               = 32768u;
            msp->maxTaskPayloadAndSharedMemorySize     = 32768u;
            msp->maxMeshWorkGroupTotalCount            = 4194304u;
            msp->maxMeshWorkGroupCount[0]              = 65535u;
            msp->maxMeshWorkGroupCount[1]              = 65535u;
            msp->maxMeshWorkGroupCount[2]              = 65535u;
            msp->maxMeshWorkGroupInvocations           = 128u;
            msp->maxMeshWorkGroupSize[0]               = 128u;
            msp->maxMeshWorkGroupSize[1]               = 128u;
            msp->maxMeshWorkGroupSize[2]               = 128u;
            msp->maxMeshSharedMemorySize               = 28672u;
            msp->maxMeshPayloadAndSharedMemorySize     = 28672u;
            msp->maxMeshOutputMemorySize               = 32768u;
            msp->maxMeshPayloadAndOutputMemorySize     = 48128u;
            msp->maxMeshOutputComponents               = 128u;
            msp->maxMeshOutputVertices                 = 256u;
            msp->maxMeshOutputPrimitives               = 256u;
            msp->maxMeshOutputLayers                   = 2048u;
            msp->maxMeshMultiviewViewCount             = 4u;
            msp->meshOutputPerVertexGranularity        = 32u;
            msp->meshOutputPerPrimitiveGranularity     = 32u;
            msp->maxPreferredTaskWorkGroupInvocations  = 32u;
            msp->maxPreferredMeshWorkGroupInvocations  = 32u;
            msp->prefersLocalInvocationVertexOutput    = VK_FALSE;
            msp->prefersLocalInvocationPrimitiveOutput = VK_FALSE;
            msp->prefersCompactVertexOutput            = VK_TRUE;
            msp->prefersCompactPrimitiveOutput         = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_EXT && sm_rt_enabled()) {
            auto* omp = reinterpret_cast<VkPhysicalDeviceOpacityMicromapPropertiesEXT*>(next);
            omp->maxOpacity2StateSubdivisionLevel = 12u;
            omp->maxOpacity4StateSubdivisionLevel = 12u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV && sm_rt_enabled()) {
            auto* srp = reinterpret_cast<VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV*>(next);
            srp->rayTracingInvocationReorderReorderingHint = VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_NV;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_EXT && sm_rt_enabled()) {
            auto* srp = reinterpret_cast<VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT*>(next);
            srp->rayTracingInvocationReorderReorderingHint = VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_EXT;
            srp->maxShaderBindingTableRecordIndex = 65535u;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) {
            auto* sgp = reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(next);
            sgp->supportedOperations |= (VkSubgroupFeatureFlags)(VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR);
            if (spd->caps.supports_extension(VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME))
                sgp->supportedOperations |= (VkSubgroupFeatureFlags)VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR) {
            reinterpret_cast<VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR*>(next)->meshAndTaskShaderDerivatives = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR) {
            auto* cmp = reinterpret_cast<VkPhysicalDeviceCooperativeMatrixPropertiesKHR*>(next);
            if (!spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
                spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
                VkPhysicalDeviceCooperativeMatrixPropertiesNV nv_cmp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_NV};
                VkPhysicalDeviceProperties2 q2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &nv_cmp};
                spd->inst->fn.GetPhysicalDeviceProperties2(spd->real_pd, &q2);
                cmp->cooperativeMatrixSupportedStages = nv_cmp.cooperativeMatrixSupportedStages ? nv_cmp.cooperativeMatrixSupportedStages : (VkShaderStageFlags)VK_SHADER_STAGE_COMPUTE_BIT;
            }
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        VkPhysicalDevice pd, uint32_t* pPropertyCount, VkCooperativeMatrixPropertiesKHR* pProperties) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    if (spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
        spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        return spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(spd->real_pd, pPropertyCount, pProperties);
    }
    if (spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
        spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV) {
        uint32_t nv_cnt = 0u;
        VkResult r = spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV(spd->real_pd, &nv_cnt, nullptr);
        if (r != VK_SUCCESS) return r;
        if (!pProperties) { *pPropertyCount = nv_cnt; return VK_SUCCESS; }
        std::vector<VkCooperativeMatrixPropertiesNV> nv_props(nv_cnt);
        for (auto& e : nv_props) e.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_NV;
        r = spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV(spd->real_pd, &nv_cnt, nv_props.data());
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;
        uint32_t copy = std::min(*pPropertyCount, nv_cnt);
        for (uint32_t i = 0; i < copy; ++i) {
            pProperties[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            pProperties[i].MSize = nv_props[i].MSize;
            pProperties[i].NSize = nv_props[i].NSize;
            pProperties[i].KSize = nv_props[i].KSize;
            pProperties[i].AType = nv_props[i].AType;
            pProperties[i].BType = nv_props[i].BType;
            pProperties[i].CType = nv_props[i].CType;
            pProperties[i].ResultType = nv_props[i].DType;
            pProperties[i].saturatingAccumulation = VK_FALSE;
            pProperties[i].scope = nv_props[i].scope;
        }
        *pPropertyCount = copy;
        return (copy < nv_cnt) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    *pPropertyCount = 0u;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceCooperativeMatrixPropertiesNV(
        VkPhysicalDevice pd, uint32_t* pPropertyCount, VkCooperativeMatrixPropertiesNV* pProperties) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    if (spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV) {
        return spd->inst->fn.GetPhysicalDeviceCooperativeMatrixPropertiesNV(spd->real_pd, pPropertyCount, pProperties);
    }
    *pPropertyCount = 0u;
    return VK_SUCCESS;
}

void sm_sanitize_sparse_features(const SmPhysicalDevice* spd, VkPhysicalDeviceFeatures* f) {
    if (!spd->backend_has_sparse) {
        f->sparseBinding = VK_FALSE;
        f->sparseResidencyBuffer = VK_FALSE;
        f->sparseResidencyImage2D = VK_FALSE;
        f->sparseResidencyImage3D = VK_FALSE;
        f->sparseResidency2Samples = VK_FALSE;
        f->sparseResidency4Samples = VK_FALSE;
        f->sparseResidency8Samples = VK_FALSE;
        f->sparseResidency16Samples = VK_FALSE;
        f->sparseResidencyAliased = VK_FALSE;
    }
}

static void sm_sanitize_features(const SmPhysicalDevice* spd, VkPhysicalDeviceFeatures* f) {
    sm_sanitize_sparse_features(spd, f);
    // Truthful advertisement of genuinely implemented SmRast-VK v1.2 Compute Rasterizer features:
    f->geometryShader                  = VK_TRUE;
    f->dualSrcBlend                    = VK_TRUE;
    f->independentBlend                = VK_TRUE;
    f->logicOp                         = VK_TRUE;
    f->depthClamp                      = VK_TRUE;
    f->depthBiasClamp                  = VK_TRUE;
    f->depthBounds                     = VK_TRUE;
    f->fillModeNonSolid                = VK_TRUE;
    f->wideLines                       = VK_TRUE;
    f->largePoints                     = VK_TRUE;
    f->multiDrawIndirect               = VK_TRUE;
    f->drawIndirectFirstInstance       = VK_TRUE;
    f->multiViewport                   = VK_TRUE;
    f->shaderClipDistance              = VK_TRUE;
    f->shaderCullDistance              = VK_TRUE;
    f->occlusionQueryPrecise           = VK_TRUE;
    f->fragmentStoresAndAtomics        = VK_TRUE;
    f->vertexPipelineStoresAndAtomics  = VK_TRUE;
    f->fullDrawIndexUint32             = VK_TRUE;
    f->imageCubeArray                  = VK_TRUE;
    f->sampleRateShading               = VK_TRUE;  // 100% exact at 1x sample count (gl_SampleID/Position/MaskIn lowered)
    f->tessellationShader              = VK_TRUE;  // v1.2 Compute-Emulated TCS + Fixed-Function GPU Patch Tessellator + TES!
    // Wave A1: Genuine 1:1 spec-compliant compute implementations
    f->alphaToOne                      = VK_TRUE;
    f->pipelineStatisticsQuery         = VK_TRUE;
    f->variableMultisampleRate         = VK_TRUE;
    f->inheritedQueries                = VK_TRUE;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFeatures(VkPhysicalDevice pd, VkPhysicalDeviceFeatures* f) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceFeatures(spd->real_pd, f);
    sm_sanitize_features(spd, f);
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFeatures2(VkPhysicalDevice pd, VkPhysicalDeviceFeatures2* f) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceFeatures2(spd->real_pd, f);
    sm_sanitize_features(spd, &f->features);
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(f->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) {
            auto* v11 = reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(next);
            v11->multiview = VK_TRUE;
            v11->multiviewGeometryShader = VK_TRUE;
            v11->multiviewTessellationShader = VK_TRUE;
            v11->storageInputOutput16 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES) {
            reinterpret_cast<VkPhysicalDevice16BitStorageFeatures*>(next)->storageInputOutput16 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES) {
            auto* mv = reinterpret_cast<VkPhysicalDeviceMultiviewFeatures*>(next);
            mv->multiview = VK_TRUE;
            mv->multiviewGeometryShader = VK_TRUE;
            mv->multiviewTessellationShader = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT) {
            auto* pv = reinterpret_cast<VkPhysicalDeviceProvokingVertexFeaturesEXT*>(next);
            pv->provokingVertexLast = VK_TRUE;
            pv->transformFeedbackPreservesProvokingVertex = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT) {
            auto* tf = reinterpret_cast<VkPhysicalDeviceTransformFeedbackFeaturesEXT*>(next);
            tf->transformFeedback = VK_TRUE;
            tf->geometryStreams = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT) {
            auto* cr = reinterpret_cast<VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(next);
            cr->conditionalRendering = VK_TRUE;
            cr->inheritedConditionalRendering = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDepthClipEnableFeaturesEXT*>(next)->depthClipEnable = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceMaintenance5FeaturesKHR*>(next)->maintenance5 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceMaintenance6FeaturesKHR*>(next)->maintenance6 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*>(next)->extendedDynamicState = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT) {
            auto* eds2 = reinterpret_cast<VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*>(next);
            eds2->extendedDynamicState2 = VK_TRUE;
            eds2->extendedDynamicState2LogicOp = VK_FALSE;
            eds2->extendedDynamicState2PatchControlPoints = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceIndexTypeUint8FeaturesEXT*>(next)->indexTypeUint8 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT*>(next)->dynamicRenderingUnusedAttachments = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT) {
            auto* lr = reinterpret_cast<VkPhysicalDeviceLineRasterizationFeaturesEXT*>(next);
            lr->rectangularLines         = VK_TRUE;
            lr->bresenhamLines           = VK_TRUE;
            lr->smoothLines              = VK_TRUE;
            lr->stippledRectangularLines = VK_TRUE;
            lr->stippledBresenhamLines   = VK_TRUE;
            lr->stippledSmoothLines      = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR*>(next)->fragmentShaderBarycentric = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT) {
            auto* dbc = reinterpret_cast<VkPhysicalDeviceDepthBiasControlFeaturesEXT*>(next);
            dbc->depthBiasControl = VK_TRUE;
            dbc->leastRepresentableValueForceUnormRepresentation = VK_TRUE;
            dbc->floatRepresentation = VK_TRUE;
            dbc->depthBiasExact = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceColorWriteEnableFeaturesEXT*>(next)->colorWriteEnable = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceMultiDrawFeaturesEXT*>(next)->multiDraw = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT) {
            auto* pgq = reinterpret_cast<VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT*>(next);
            pgq->primitivesGeneratedQuery = VK_TRUE;
            pgq->primitivesGeneratedQueryWithRasterizerDiscard = VK_TRUE;
            pgq->primitivesGeneratedQueryWithNonZeroStreams = VK_FALSE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT) {
            auto* ncb = reinterpret_cast<VkPhysicalDeviceNestedCommandBufferFeaturesEXT*>(next);
            ncb->nestedCommandBuffer = VK_TRUE;
            ncb->nestedCommandBufferRendering = VK_TRUE;
            ncb->nestedCommandBufferSimultaneousUse = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT*>(next)->vertexInputDynamicState = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT) {
            auto* fsi = reinterpret_cast<VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT*>(next);
            fsi->fragmentShaderSampleInterlock = VK_TRUE;
            fsi->fragmentShaderPixelInterlock = VK_TRUE;
            fsi->fragmentShaderShadingRateInterlock = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR) {
            auto* fsr = reinterpret_cast<VkPhysicalDeviceFragmentShadingRateFeaturesKHR*>(next);
            fsr->pipelineFragmentShadingRate = VK_TRUE;
            fsr->primitiveFragmentShadingRate = VK_TRUE;
            fsr->attachmentFragmentShadingRate = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT*>(next)->advancedBlendCoherentOperations = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR*>(next)->dynamicRenderingLocalRead = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR && sm_rt_enabled()) {
            auto* asf = reinterpret_cast<VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(next);
            asf->accelerationStructure = VK_TRUE;
            asf->accelerationStructureCaptureReplay = VK_FALSE;
            asf->accelerationStructureIndirectBuild = VK_TRUE;
            asf->accelerationStructureHostCommands = VK_FALSE;
            asf->descriptorBindingAccelerationStructureUpdateAfterBind = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR && sm_rt_enabled()) {
            reinterpret_cast<VkPhysicalDeviceRayQueryFeaturesKHR*>(next)->rayQuery = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR && sm_rt_enabled()) {
            auto* rtf = reinterpret_cast<VkPhysicalDeviceRayTracingPipelineFeaturesKHR*>(next);
            rtf->rayTracingPipeline = VK_TRUE;
            rtf->rayTracingPipelineShaderGroupHandleCaptureReplay = VK_FALSE;
            rtf->rayTracingPipelineShaderGroupHandleCaptureReplayMixed = VK_FALSE;
            rtf->rayTracingPipelineTraceRaysIndirect = VK_TRUE;
            rtf->rayTraversalPrimitiveCulling = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT) {
            auto* msf = reinterpret_cast<VkPhysicalDeviceMeshShaderFeaturesEXT*>(next);
            msf->taskShader = VK_TRUE;
            msf->meshShader = VK_TRUE;
            msf->multiviewMeshShader = VK_TRUE;
            msf->primitiveFragmentShadingRateMeshShader = VK_TRUE;
            msf->meshShaderQueries = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR && sm_rt_enabled()) {
            auto* rtm = reinterpret_cast<VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR*>(next);
            rtm->rayTracingMaintenance1 = VK_TRUE;
            rtm->rayTracingPipelineTraceRaysIndirect2 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR && sm_rt_enabled()) {
            reinterpret_cast<VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR*>(next)->rayTracingPositionFetch = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT && sm_rt_enabled()) {
            auto* omf = reinterpret_cast<VkPhysicalDeviceOpacityMicromapFeaturesEXT*>(next);
            omf->micromap = VK_TRUE;
            omf->micromapCaptureReplay = VK_FALSE;
            omf->micromapHostCommands = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV && sm_rt_enabled()) {
            reinterpret_cast<VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV*>(next)->rayTracingInvocationReorder = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT && sm_rt_enabled()) {
            reinterpret_cast<VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT*>(next)->rayTracingInvocationReorder = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceShaderQuadControlFeaturesKHR*>(next)->shaderQuadControl = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR*>(next)->shaderMaximalReconvergence = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceShaderFloatControls2FeaturesKHR*>(next)->shaderFloatControls2 = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR) {
            auto* srf = reinterpret_cast<VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR*>(next);
            srf->shaderSubgroupRotate = VK_TRUE;
            srf->shaderSubgroupRotateClustered = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR) {
            reinterpret_cast<VkPhysicalDeviceShaderExpectAssumeFeaturesKHR*>(next)->shaderExpectAssume = VK_TRUE;
        } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR) {
            auto* cmf = reinterpret_cast<VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(next);
            if (!spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
                spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
                VkPhysicalDeviceCooperativeMatrixFeaturesNV nv_cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV};
                VkPhysicalDeviceFeatures2 qf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &nv_cmf};
                spd->inst->fn.GetPhysicalDeviceFeatures2(spd->real_pd, &qf);
                cmf->cooperativeMatrix = nv_cmf.cooperativeMatrix;
                cmf->cooperativeMatrixRobustBufferAccess = nv_cmf.cooperativeMatrixRobustBufferAccess;
            }
        }
    }
}

bool is_depth_format(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
           f == VK_FORMAT_S8_UINT;
}
bool is_stencil_format(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_S8_UINT;
}

static inline uint32_t sm_virtual_qf_count(const SmPhysicalDevice* spd) {
    static const bool kSingleQueue = (sm_config().single_queue);
    if (kSingleQueue) return 1u;
    if (spd->backend_compute_qcount >= 3u) return 3u;
    return (spd->backend_compute_qcount >= 2u) ? 2u : 1u;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceQueueFamilyProperties(
        VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties* pProps) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    // Expose virtual queue families backed by independent hardware compute queues,
    // matching standard NVIDIA topology so RTX-recorded DX12/vkd3d traces replay with 0 dropped families:
    //   qf[0]: GRAPHICS | COMPUTE | TRANSFER [| SPARSE_BINDING]
    //   qf[1]: TRANSFER [| SPARSE_BINDING] (or COMPUTE | TRANSFER when nqf == 2)
    //   qf[2]: COMPUTE | TRANSFER [| SPARSE_BINDING] (when nqf == 3)
    static const bool kSingleQueue = (sm_config().single_queue);
    uint32_t nqf = sm_virtual_qf_count(spd);
    if (!pProps) { *pCount = nqf; return; }
    uint32_t total_q = kSingleQueue ? 1u : std::max(1u, std::min(spd->backend_compute_qcount, 8u));
    VkQueueFlags sp_bit = spd->backend_has_sparse ? (VkQueueFlags)VK_QUEUE_SPARSE_BINDING_BIT : (VkQueueFlags)0;
    uint32_t copy = std::min(*pCount, nqf);
    if (copy >= 1u) {
        pProps[0].queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | sp_bit;
        pProps[0].queueCount = (nqf >= 2u) ? std::max(4u, total_q / 2u) : total_q;
        pProps[0].timestampValidBits = 64;
        pProps[0].minImageTransferGranularity = {1, 1, 1};
    }
    if (copy >= 2u) {
        pProps[1].queueFlags = (nqf >= 3u) ? (VK_QUEUE_TRANSFER_BIT | sp_bit)
                                           : (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | sp_bit);
        pProps[1].queueCount = (nqf >= 3u) ? 2u : std::max(1u, total_q - std::max(1u, total_q / 2u));
        pProps[1].timestampValidBits = 64;
        pProps[1].minImageTransferGranularity = {1, 1, 1};
    }
    if (copy >= 3u) {
        pProps[2].queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | sp_bit;
        pProps[2].queueCount = std::max(4u, total_q / 2u);
        pProps[2].timestampValidBits = 64;
        pProps[2].minImageTransferGranularity = {1, 1, 1};
    }
    *pCount = copy;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceQueueFamilyProperties2(
        VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties2* pProps) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    uint32_t nqf = sm_virtual_qf_count(spd);
    if (!pProps) { *pCount = nqf; return; }
    VkQueueFamilyProperties tmp[3]{};
    uint32_t copy = std::min(*pCount, nqf);
    uint32_t tmp_n = copy;
    sm_GetPhysicalDeviceQueueFamilyProperties(pd, &tmp_n, tmp);
    for (uint32_t i = 0; i < tmp_n; ++i) {
        pProps[i].queueFamilyProperties = tmp[i];
    }
    *pCount = tmp_n;
}

static inline void sm_apply_vram_cap(VkPhysicalDeviceMemoryProperties& mp, VkPhysicalDeviceMemoryBudgetPropertiesEXT* mb = nullptr) {
    const uint64_t kVramCapBytes = sm_config().vram_cap_bytes;
    if (!kVramCapBytes) return;
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (mp.memoryHeaps[i].size > kVramCapBytes) mp.memoryHeaps[i].size = kVramCapBytes;
            if (mb && mb->heapBudget[i] > kVramCapBytes) mb->heapBudget[i] = kVramCapBytes;
        }
    }
}
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties* m) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    *m = spd->mem_props;
    sm_apply_vram_cap(*m);
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2* m) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    spd->inst->fn.GetPhysicalDeviceMemoryProperties2(spd->real_pd, m);
    m->memoryProperties = spd->mem_props;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT* mb = nullptr;
    for (auto* p = reinterpret_cast<VkBaseOutStructure*>(m->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
            mb = reinterpret_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(p);
            break;
        }
    }
    sm_apply_vram_cap(m->memoryProperties, mb);
}

static inline bool sm_format_is_srgb_vertex(VkFormat f) {
    return f == VK_FORMAT_R8_SRGB || f == VK_FORMAT_R8G8_SRGB ||
           f == VK_FORMAT_R8G8B8_SRGB || f == VK_FORMAT_B8G8R8_SRGB ||
           f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB ||
           f == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

bool sm_pd_supports_native_a8(SmPhysicalDevice* spd) {
    static std::mutex s_mtx;
    static std::unordered_map<VkPhysicalDevice, bool> s_cache;
    if (!spd || !spd->inst || !spd->inst->fn.GetPhysicalDeviceFormatProperties) return false;
    std::lock_guard<std::mutex> lk(s_mtx);
    auto it = s_cache.find(spd->real_pd);
    if (it != s_cache.end()) return it->second;
    VkFormatProperties fp{};
    spd->inst->fn.GetPhysicalDeviceFormatProperties(spd->real_pd, SM_VK_FORMAT_A8_UNORM, &fp);
    bool ok = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0u;
    s_cache[spd->real_pd] = ok;
    return ok;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFormatProperties(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkFormat qfmt = (fmt == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(spd)) ? VK_FORMAT_R8_UNORM : fmt;
    spd->inst->fn.GetPhysicalDeviceFormatProperties(spd->real_pd, qfmt, p);
    // Truthfully gate COLOR_ATTACHMENT_BIT on actually implemented RT formats (all 33!) and BLEND on non-integer formats!
    p->optimalTilingFeatures &= ~(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
    if (sm_format_is_supported_color_rt(fmt)) {
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        if (!sm_format_is_integer(fmt))
            p->optimalTilingFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
    }
    p->optimalTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D16_UNORM ||
        fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D16_UNORM_S8_UINT ||
        fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_S8_UINT)
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (fmt == VK_FORMAT_R8_UINT)
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    if (sm_format_is_srgb_vertex(fmt))
        p->bufferFeatures |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkFormat qfmt = (fmt == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(spd)) ? VK_FORMAT_R8_UNORM : fmt;
    if (spd->inst->fn.GetPhysicalDeviceFormatProperties2) {
        spd->inst->fn.GetPhysicalDeviceFormatProperties2(spd->real_pd, qfmt, p);
    } else {
        spd->inst->fn.GetPhysicalDeviceFormatProperties(spd->real_pd, qfmt, &p->formatProperties);
    }
    p->formatProperties.optimalTilingFeatures &= ~(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
    VkFormatFeatureFlags extra = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                 VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                 VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (sm_format_is_supported_color_rt(fmt)) {
        extra |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        if (!sm_format_is_integer(fmt))
            extra |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    }
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D16_UNORM ||
        fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D16_UNORM_S8_UINT ||
        fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_S8_UINT)
        extra |= VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (fmt == VK_FORMAT_R8_UINT)
        extra |= VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    p->formatProperties.optimalTilingFeatures |= extra;
    if (sm_format_is_srgb_vertex(fmt))
        p->formatProperties.bufferFeatures |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    for (auto* next = reinterpret_cast<VkBaseOutStructure*>(p->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
            auto* fp3 = reinterpret_cast<VkFormatProperties3*>(next);
            fp3->optimalTilingFeatures &= ~((VkFormatFeatureFlags2)VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
            fp3->optimalTilingFeatures |= (VkFormatFeatureFlags2)extra | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
            if (fmt == VK_FORMAT_R8_UINT)
                fp3->optimalTilingFeatures |= VK_FORMAT_FEATURE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
            if (sm_format_is_srgb_vertex(fmt))
                fp3->bufferFeatures |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceImageFormatProperties(
        VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkImageTiling tiling,
        VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkImageUsageFlags bu = (usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
                         | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
        bu |= VK_IMAGE_USAGE_SAMPLED_BIT;
    VkFormat bfmt = fmt;
    VkImageCreateFlags bflags = flags;
    if (is_depth_format(fmt)) {
        bfmt = (fmt == VK_FORMAT_S8_UINT) ? VK_FORMAT_R8_UINT : VK_FORMAT_R32_SFLOAT;
        bflags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    } else if (fmt == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(spd)) {
        bfmt = VK_FORMAT_R8_UNORM;
        bflags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    return spd->inst->fn.GetPhysicalDeviceImageFormatProperties(spd->real_pd, bfmt, type, tiling, bu, bflags, p);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceImageFormatProperties2(
        VkPhysicalDevice pd, const VkPhysicalDeviceImageFormatInfo2* info, VkImageFormatProperties2* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    VkPhysicalDeviceImageFormatInfo2 bi = *info;
    bi.usage = (bi.usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
             | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (info->usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
        bi.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (is_depth_format(bi.format)) {
        bi.format = (bi.format == VK_FORMAT_S8_UINT) ? VK_FORMAT_R8_UINT : VK_FORMAT_R32_SFLOAT;
        bi.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    } else if (bi.format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(spd)) {
        bi.format = VK_FORMAT_R8_UNORM;
        bi.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    auto fn = (PFN_vkGetPhysicalDeviceImageFormatProperties2)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceImageFormatProperties2");
    if (fn) return fn(spd->real_pd, &bi, p);
    return sm_GetPhysicalDeviceImageFormatProperties(pd, bi.format, bi.type, bi.tiling, bi.usage, bi.flags, &p->imageFormatProperties);
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceSparseImageFormatProperties(
        VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkSampleCountFlagBits samples,
        VkImageUsageFlags usage, VkImageTiling tiling, uint32_t* count, VkSparseImageFormatProperties* props) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceSparseImageFormatProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceSparseImageFormatProperties");
    if (fn) { fn(spd->real_pd, fmt, type, samples, usage, tiling, count, props); return; }
    *count = 0;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceSparseImageFormatProperties2(
        VkPhysicalDevice pd, const VkPhysicalDeviceSparseImageFormatInfo2* info, uint32_t* count, VkSparseImageFormatProperties2* props) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceSparseImageFormatProperties2)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceSparseImageFormatProperties2");
    if (fn) { fn(spd->real_pd, info, count, props); return; }
    *count = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_EnumeratePhysicalDeviceGroups(
        VkInstance instance, uint32_t* pCount, VkPhysicalDeviceGroupProperties* pProps) {
    auto* inst = reinterpret_cast<SmInstance*>(instance);
    uint32_t n = (uint32_t)inst->phys_devs.size();
    if (!pProps) { *pCount = n; return VK_SUCCESS; }
    uint32_t c = std::min(*pCount, n);
    for (uint32_t i = 0; i < c; ++i) {
        pProps[i].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
        pProps[i].physicalDeviceCount = 1;
        pProps[i].physicalDevices[0] = reinterpret_cast<VkPhysicalDevice>(inst->phys_devs[i]);
        pProps[i].subsetAllocation = VK_FALSE;
    }
    *pCount = c;
    return (c < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalBufferProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalBufferInfo* info, VkExternalBufferProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalBufferProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalBufferProperties");
    if (fn) fn(spd->real_pd, info, p);
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalFenceProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalFenceInfo* info, VkExternalFenceProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalFenceProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalFenceProperties");
    if (fn) fn(spd->real_pd, info, p);
}

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalSemaphoreProperties(
        VkPhysicalDevice pd, const VkPhysicalDeviceExternalSemaphoreInfo* info, VkExternalSemaphoreProperties* p) {
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    auto fn = (PFN_vkGetPhysicalDeviceExternalSemaphoreProperties)spd->inst->fn.gipa(spd->inst->real_inst, "vkGetPhysicalDeviceExternalSemaphoreProperties");
    if (fn) fn(spd->real_pd, info, p);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceToolProperties(
        VkPhysicalDevice, uint32_t* pCount, VkPhysicalDeviceToolProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceLayerProperties(uint32_t* pCount, VkLayerProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateDeviceLayerProperties(VkPhysicalDevice, uint32_t* pCount, VkLayerProperties*) {
    *pCount = 0;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateDeviceExtensionProperties(
        VkPhysicalDevice pd, const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    auto* spd = reinterpret_cast<SmPhysicalDevice*>(pd);
    uint32_t bn = 0;
    spd->inst->fn.EnumerateDeviceExtensionProperties(spd->real_pd, nullptr, &bn, nullptr);
    std::vector<VkExtensionProperties> raw_exts(bn);
    spd->inst->fn.EnumerateDeviceExtensionProperties(spd->real_pd, nullptr, &bn, raw_exts.data());
    // Strict allowlist of device extensions fully supported or emulated by SmRast-VK (prevents null fn ptr calls!)
    auto is_allowed = [](const char* n) {
        static const char* kAllow[] = {
            "VK_KHR_swapchain",
            "VK_KHR_swapchain_mutable_format",
            "VK_KHR_load_store_op_none",
            "VK_KHR_maintenance1", "VK_KHR_maintenance2", "VK_KHR_maintenance3", "VK_KHR_maintenance4",
            "VK_KHR_maintenance5", "VK_KHR_maintenance6",
            "VK_KHR_push_descriptor",
            "VK_KHR_shader_atomic_int64",
            "VK_KHR_shader_float16_int8",
            "VK_KHR_16bit_storage",
            "VK_KHR_8bit_storage",
            "VK_KHR_shader_subgroup_extended_types",
            "VK_KHR_shader_subgroup_uniform_control_flow",
            "VK_KHR_shader_integer_dot_product",
            "VK_KHR_shader_non_semantic_info",
            "VK_KHR_shader_terminate_invocation",
            "VK_KHR_shader_clock",
            "VK_KHR_workgroup_memory_explicit_layout",
            "VK_KHR_format_feature_flags2",
            "VK_KHR_dynamic_rendering",
            "VK_KHR_synchronization2",
            "VK_KHR_create_renderpass2",
            "VK_KHR_timeline_semaphore",
            "VK_KHR_buffer_device_address",
            "VK_KHR_descriptor_update_template",
            "VK_KHR_copy_commands2",
            "VK_KHR_draw_indirect_count",
            "VK_KHR_get_memory_requirements2",
            "VK_KHR_bind_memory2",
            "VK_KHR_dedicated_allocation",
            "VK_KHR_sampler_mirror_clamp_to_edge",
            "VK_KHR_image_format_list",
            "VK_KHR_driver_properties",
            "VK_KHR_shader_float_controls",
            "VK_KHR_spirv_1_4",
            "VK_KHR_shader_draw_parameters",
            "VK_KHR_storage_buffer_storage_class",
            "VK_KHR_uniform_buffer_standard_layout",
            "VK_KHR_vulkan_memory_model",
            "VK_KHR_separate_depth_stencil_layouts",
            "VK_KHR_imageless_framebuffer",
            "VK_KHR_depth_stencil_resolve",
            "VK_KHR_zero_initialize_workgroup_memory",
            "VK_EXT_descriptor_indexing",
            "VK_EXT_index_type_uint8",
            "VK_EXT_mutable_descriptor_type",
            "VK_EXT_descriptor_buffer",
            "VK_EXT_shader_subgroup_ballot",
            "VK_EXT_shader_subgroup_vote",
            "VK_EXT_conditional_rendering",
            "VK_EXT_transform_feedback",
            "VK_EXT_border_color_swizzle",
            "VK_EXT_image_2d_view_of_3d",
            "VK_EXT_image_view_min_lod",
            "VK_EXT_texel_buffer_alignment",
            "VK_EXT_robustness2",
            "VK_EXT_extended_dynamic_state",
            "VK_EXT_extended_dynamic_state2",
            "VK_EXT_vertex_attribute_divisor",
            "VK_EXT_custom_border_color",
            "VK_EXT_depth_clip_enable",
            "VK_EXT_memory_budget",
            "VK_EXT_scalar_block_layout",
            "VK_EXT_sampler_filter_minmax",
            "VK_EXT_shader_viewport_index_layer",
            "VK_EXT_host_query_reset",
            "VK_EXT_subgroup_size_control",
            "VK_EXT_inline_uniform_block",
            "VK_EXT_pipeline_creation_cache_control",
            "VK_EXT_shader_demote_to_helper_invocation",
            "VK_EXT_dynamic_rendering_unused_attachments",
            "VK_EXT_4444_formats",
            "VK_EXT_shader_image_atomic_int64",
            "VK_EXT_shader_atomic_float",
            "VK_EXT_shader_atomic_float2",
            "VK_NV_compute_shader_derivatives",
            "VK_KHR_compute_shader_derivatives",
            "VK_KHR_shader_quad_control",
            "VK_KHR_shader_maximal_reconvergence",
            "VK_KHR_shader_float_controls2",
            "VK_KHR_shader_subgroup_rotate",
            "VK_KHR_shader_expect_assume",
            "VK_KHR_cooperative_matrix",
            "VK_NV_cooperative_matrix",
            "VK_NV_shader_subgroup_partitioned",
            "VK_NV_shader_sm_builtins",
            "VK_EXT_image_robustness",
            "VK_EXT_image_sliced_view_of_3d",
            "VK_EXT_non_seamless_cube_map",
            "VK_EXT_load_store_op_none",
            "VK_EXT_separate_stencil_usage",
            "VK_EXT_primitive_topology_list_restart",
            "VK_EXT_depth_clip_control",
            "VK_EXT_depth_range_unrestricted",
            "VK_EXT_depth_clamp_zero_one",
            "VK_EXT_provoking_vertex",
            "VK_EXT_attachment_feedback_loop_layout",
            "VK_EXT_pipeline_creation_feedback",
            "VK_EXT_private_data",
            "VK_EXT_tooling_info",
            "VK_EXT_pci_bus_info",
            "VK_KHR_relaxed_block_layout",
            "VK_KHR_variable_pointers",
            "VK_KHR_multiview",
            "VK_KHR_device_group",
        };
        for (const char* a : kAllow) if (strcmp(n, a) == 0) return true;
        return false;
    };
    std::vector<VkExtensionProperties> exts;
    exts.reserve(64);
    bool has_sc = false, has_scm = false, has_lson = false, has_m5 = false, has_m6 = false, has_drua = false;
    bool has_lr_ext = false, has_lr_khr = false;
    for (const auto& e : raw_exts) {
        if (!is_allowed(e.extensionName)) continue;
        if (strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) has_sc = true;
        if (strcmp(e.extensionName, "VK_KHR_swapchain_mutable_format") == 0) has_scm = true;
        if (strcmp(e.extensionName, "VK_KHR_load_store_op_none") == 0) has_lson = true;
        if (strcmp(e.extensionName, VK_KHR_MAINTENANCE_5_EXTENSION_NAME) == 0) has_m5 = true;
        if (strcmp(e.extensionName, VK_KHR_MAINTENANCE_6_EXTENSION_NAME) == 0) has_m6 = true;
        if (strcmp(e.extensionName, "VK_EXT_dynamic_rendering_unused_attachments") == 0) has_drua = true;
        if (strcmp(e.extensionName, "VK_EXT_line_rasterization") == 0) has_lr_ext = true;
        if (strcmp(e.extensionName, "VK_KHR_line_rasterization") == 0) has_lr_khr = true;
        exts.push_back(e);
    }
    auto add_ext = [&](const char* name, uint32_t ver) {
        for (const auto& ex : exts) if (strcmp(ex.extensionName, name) == 0) return;
        VkExtensionProperties ep{};
        strncpy(ep.extensionName, name, VK_MAX_EXTENSION_NAME_SIZE - 1);
        ep.specVersion = ver;
        exts.push_back(ep);
    };
    if (!has_sc)     add_ext(VK_KHR_SWAPCHAIN_EXTENSION_NAME, 70);
    if (!has_scm)    add_ext("VK_KHR_swapchain_mutable_format", 1);
    if (!has_lson)   add_ext("VK_KHR_load_store_op_none", 1);
    if (!has_m5)     add_ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME, 1);
    if (!has_m6)     add_ext(VK_KHR_MAINTENANCE_6_EXTENSION_NAME, 1);
    if (!has_drua)   add_ext("VK_EXT_dynamic_rendering_unused_attachments", 1);
    if (!has_lr_ext) add_ext("VK_EXT_line_rasterization", 1);
    if (!has_lr_khr) add_ext("VK_KHR_line_rasterization", 1);
    // Wave A1: Compute-Emulated Raster / Query / Dynamic-State Extensions (work identically on RTX 595 & H20 535!)
    add_ext(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME, 1);
    add_ext(VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME, 1);
    add_ext(VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME, 1);
    add_ext(VK_EXT_MULTI_DRAW_EXTENSION_NAME, 1);
    add_ext(VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME, 2);
    add_ext(VK_EXT_PRIMITIVES_GENERATED_QUERY_EXTENSION_NAME, 1);
    add_ext(VK_EXT_NESTED_COMMAND_BUFFER_EXTENSION_NAME, 1);
    add_ext(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME, 1);
    // Wave A2: Compute-Emulated Conservative Rast / Sample Locations / ROV Interlock / Post-Depth Cov / VRS / Adv Blend / Local Read
    add_ext(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME, 1);
    add_ext(VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME, 1);
    add_ext(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, 1);
    add_ext(VK_EXT_POST_DEPTH_COVERAGE_EXTENSION_NAME, 1);
    add_ext(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME, 2);
    add_ext(VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME, 2);
    add_ext(VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME, 1);
    // Wave A3: Compute-Emulated Mesh Shaders + RT Maintenance1 / PositionFetch / OMM / Invocation Reorder
    add_ext(VK_EXT_MESH_SHADER_EXTENSION_NAME, 1);
    if (sm_rt_enabled()) {
        add_ext(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, 4);
        add_ext(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, 13);
        add_ext(VK_KHR_RAY_QUERY_EXTENSION_NAME, 1);
        add_ext(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, 1);
        add_ext(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME, 1);
        add_ext(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME, 1);
        add_ext(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME, 1);
        add_ext(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME, 2);
        add_ext(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME, 1);
        add_ext(VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME, 1);
    }
    // Wave A4: SM 6.6-6.8 / VK 1.4 Compute & SPIR-V Extensions (native on 595; 1:1 SPIR-V lowered on H20 535!)
    if (spd->caps.supports_extension(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) ||
        spd->caps.supports_extension(VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) {
        add_ext(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME, 1);
    }
    if (spd->caps.supports_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) ||
        spd->caps.supports_extension(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        add_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, 2);
    }
    add_ext(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME, 1);
    add_ext(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME, 1);
    add_ext(VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME, 1);
    add_ext(VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME, 2);
    add_ext(VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME, 1);
    if (!pProps) { *pCount = (uint32_t)exts.size(); return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, (uint32_t)exts.size());
    memcpy(pProps, exts.data(), copy * sizeof(VkExtensionProperties));
    *pCount = copy;
    return (copy < exts.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}



// Part of VkLayer_SMRAST_calllog (entry points & instance/device lifecycle)
#include "capture/layer_internal.h"

#pragma GCC visibility push(hidden)
namespace smrast::capture::layer {

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDevice(
    VkPhysicalDevice pd, const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* a, VkDevice* dev) {
    auto* ch = (VkLayerDeviceCreateInfo*)ci->pNext;
    while (ch && !(ch->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && ch->function == VK_LAYER_LINK_INFO))
        ch = (VkLayerDeviceCreateInfo*)ch->pNext;
    if (!ch) return VK_ERROR_INITIALIZATION_FAILED;
    auto gipa = ch->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    auto gdpa = ch->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    ch->u.pLayerInfo = ch->u.pLayerInfo->pNext;

    InstData* id = get_inst(pd);
    bool pd_has_bda_cr = false, pd_has_as_cr = false;
    if (id) {
        auto fn_f2 = id->GetPhysicalDeviceFeatures2 ? id->GetPhysicalDeviceFeatures2 : id->GetPhysicalDeviceFeatures2KHR;
        if (fn_f2) {
            VkPhysicalDeviceBufferDeviceAddressFeatures bdaf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, nullptr};
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            VkPhysicalDeviceAccelerationStructureFeaturesKHR asf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &bdaf};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &asf};
#else
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &bdaf};
#endif
            fn_f2(pd, &f2);
            pd_has_bda_cr = (bdaf.bufferDeviceAddressCaptureReplay == VK_TRUE);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            pd_has_as_cr = (asf.accelerationStructureCaptureReplay == VK_TRUE);
#endif
        }
    }

    // Enable bufferDeviceAddressCaptureReplay & accelerationStructureCaptureReplay when BDA/AS is already requested by app!
    bool enabled_bda = false, enabled_bda_cr = false, enabled_as_cr = false;
    VkDeviceCreateInfo mod_ci = *ci;
    bool patched_v12 = false, patched_bda = false, patched_as = false;
    VkBool32* v12_cr_ptr = nullptr;
    VkBool32* bda_cr_ptr = nullptr;
    VkBool32* as_cr_ptr = nullptr;
    for (auto* n = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(ci->pNext)); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
            auto* f = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(n);
            if (f->bufferDeviceAddress) {
                enabled_bda = true;
                if (f->bufferDeviceAddressCaptureReplay) enabled_bda_cr = true;
                else if (g_sm_calllog_enabled && pd_has_bda_cr) { f->bufferDeviceAddressCaptureReplay = VK_TRUE; v12_cr_ptr = &f->bufferDeviceAddressCaptureReplay; patched_v12 = true; enabled_bda_cr = true; }
            }
        } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
            auto* f = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(n);
            if (f->bufferDeviceAddress) {
                enabled_bda = true;
                if (f->bufferDeviceAddressCaptureReplay) enabled_bda_cr = true;
                else if (g_sm_calllog_enabled && pd_has_bda_cr) { f->bufferDeviceAddressCaptureReplay = VK_TRUE; bda_cr_ptr = &f->bufferDeviceAddressCaptureReplay; patched_bda = true; enabled_bda_cr = true; }
            }
        }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR) {
            auto* f = reinterpret_cast<VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(n);
            if (f->accelerationStructure) {
                if (f->accelerationStructureCaptureReplay) enabled_as_cr = true;
                else if (g_sm_calllog_enabled && pd_has_as_cr) { f->accelerationStructureCaptureReplay = VK_TRUE; as_cr_ptr = &f->accelerationStructureCaptureReplay; patched_as = true; enabled_as_cr = true; }
            }
        }
#endif
    }

    auto fn_CreateDevice = (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
    VkResult r = fn_CreateDevice(pd, &mod_ci, a, dev);
    // Restore caller's feature flags if we patched them in-place
    if (patched_v12 && v12_cr_ptr) *v12_cr_ptr = VK_FALSE;
    if (patched_bda && bda_cr_ptr) *bda_cr_ptr = VK_FALSE;
    if (patched_as && as_cr_ptr) *as_cr_ptr = VK_FALSE;
    if (r != VK_SUCCESS && (patched_v12 || patched_bda || patched_as)) {
        enabled_bda_cr = false; enabled_as_cr = false;
        r = fn_CreateDevice(pd, ci, a, dev);
    }
    if (r != VK_SUCCESS) return r;

    auto* dd = new DevData();
    dd->device = *dev;
    dd->pd = pd;
    dd->gdpa = gdpa;
    dd->has_bda = enabled_bda;
    dd->has_bda_cr = enabled_bda_cr;
    if (id && id->has_app_info) {
        dd->has_app_info = true;
        dd->app_name = id->app_name; dd->app_ver = id->app_ver;
        dd->engine_name = id->engine_name; dd->engine_ver = id->engine_ver;
        dd->api_ver = id->api_ver;
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
            dd->app_name.empty() ? nullptr : dd->app_name.c_str(), dd->app_ver,
            dd->engine_name.empty() ? nullptr : dd->engine_name.c_str(), dd->engine_ver, dd->api_ver};
        sm_calllog_on_app_info(&ai);
    }
    dd->has_as_cr = enabled_as_cr;
    const char* sq_env = getenv("SMRAST_CALLLOG_SINGLE_QUEUE");
    bool is_sq = (sq_env && atoi(sq_env) != 0);
    if (const char* mq_env = getenv("SMRAST_CALLLOG_MQ"); mq_env && *mq_env) {
        dd->mq_mode = (atoi(mq_env) != 0);
    } else {
        dd->mq_mode = !is_sq;
    }
    if (const char* ls = getenv("SMRAST_CALLLOG_LOCKSTEP"); ls && *ls) {
        int lv = atoi(ls);
        dd->lockstep = (lv != 0);
        dd->lockstep_submit = (lv >= 2);
    } else if (!dd->mq_mode) {
        if (const char* vf = getenv("SMRAST_VIRTUAL_FPS"); vf && atoi(vf) > 0) dd->lockstep = true;
    }
    if (const char* hw = getenv("SMRAST_CALLLOG_HOST_WAIT"); hw && *hw) dd->record_host_wait = (atoi(hw) != 0);
    if (const char* pf = getenv("SMRAST_CALLLOG_PROFILE"); pf && atoi(pf) != 0) dd->profile_cap = true;
    if (const char* hwsi = getenv("SMRAST_CALLLOG_HEADLESS_WSI"); hwsi && atoi(hwsi) != 0) dd->headless_wsi = true;
    if (const char* ld = getenv("SMRAST_CALLLOG_LIVE_DUMP"); ld && *ld) dd->want_live_dump = true;
    if (const char* lds = getenv("SMRAST_CALLLOG_LIVE_DUMP_SYNC"); lds && atoi(lds) != 0) dd->live_dump_sync = true;
    if (ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos) dd->graphics_qfam = ci->pQueueCreateInfos[0].queueFamilyIndex;

    if (id && id->GetPhysicalDeviceQueueFamilyProperties) {
        uint32_t qfc = 0;
        id->GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
        if (qfc > 0) {
            std::vector<VkQueueFamilyProperties> qfps(qfc);
            id->GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfps.data());
            for (uint32_t qi = 0; qi < qfc; ++qi) {
                VkQueueFlags fl = qfps[qi].queueFlags;
                uint8_t slot = 0u;
                if (fl & VK_QUEUE_GRAPHICS_BIT) slot = 0u;
                else if (fl & VK_QUEUE_COMPUTE_BIT) slot = 2u;
                else if (fl & VK_QUEUE_TRANSFER_BIT) slot = 1u;
                dd->qfam_to_slot[qi] = slot;
                dd->qfam_flags[qi] = fl;
            }
        }
    }
    if (id && id->GetPhysicalDeviceMemoryProperties) {
        id->GetPhysicalDeviceMemoryProperties(pd, &dd->mem_props);
    }
    if (ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos) {
        for (uint32_t i = 0; i < ci->queueCreateInfoCount; ++i) {
            uint32_t qf = ci->pQueueCreateInfos[i].queueFamilyIndex;
            auto qit = dd->qfam_flags.find(qf);
            if (qit != dd->qfam_flags.end() && (qit->second & VK_QUEUE_GRAPHICS_BIT)) {
                dd->graphics_qfam = qf;
                break;
            }
        }
    }
    if (id && id->GetPhysicalDeviceProperties) {
        VkPhysicalDeviceProperties props{};
        id->GetPhysicalDeviceProperties(pd, &props);
        dd->gpu_name = props.deviceName;
        dd->driver_version = props.driverVersion;
        dd->is_sw_icd = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) ||
                        (strstr(props.deviceName, "llvmpipe") != nullptr) ||
                        (strstr(props.deviceName, "SwiftShader") != nullptr) ||
                        (strstr(props.deviceName, "SmRast") != nullptr);
        uint8_t uuid_bytes[VK_UUID_SIZE]{};
        std::memcpy(uuid_bytes, props.pipelineCacheUUID, VK_UUID_SIZE);
        auto fn_p2 = id->GetPhysicalDeviceProperties2 ? id->GetPhysicalDeviceProperties2 : id->GetPhysicalDeviceProperties2KHR;
        if (fn_p2) {
            VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, nullptr};
            VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, &dp};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp};
            fn_p2(pd, &p2);
            bool any_nz = false;
            for (size_t bi = 0; bi < VK_UUID_SIZE; ++bi) if (idp.deviceUUID[bi] != 0) { any_nz = true; break; }
            if (any_nz) std::memcpy(uuid_bytes, idp.deviceUUID, VK_UUID_SIZE);
            bool drv_nz = false;
            for (size_t bi = 0; bi < VK_UUID_SIZE; ++bi) if (idp.driverUUID[bi] != 0) { drv_nz = true; break; }
            if (drv_nz) {
                std::memcpy(dd->driver_uuid, idp.driverUUID, VK_UUID_SIZE);
                dd->has_driver_uuid = true;
            }
            if (dp.driverInfo[0] != '\0') dd->driver_version_str = dp.driverInfo;
            else if (dp.driverName[0] != '\0') dd->driver_version_str = dp.driverName;
        }
        char uhex[VK_UUID_SIZE * 2 + 1]{};
        static const char kHex[] = "0123456789abcdef";
        for (size_t bi = 0; bi < VK_UUID_SIZE; ++bi) {
            uhex[bi * 2] = kHex[(uuid_bytes[bi] >> 4) & 0xF];
            uhex[bi * 2 + 1] = kHex[uuid_bytes[bi] & 0xF];
        }
        dd->device_uuid_hex = uhex;
        if (g_sm_calllog_enabled) {
            fprintf(stderr, "[SmCallLog-Layer] Attached device='%s' uuid=%s bda=%d bda_cr=%d as_cr=%d mq=%d sq=%d lockstep=%d/%d live_dump=%d headless_wsi=%d snap_mode=%d\n",
                    props.deviceName, dd->device_uuid_hex.c_str(), (int)dd->has_bda, (int)dd->has_bda_cr, (int)dd->has_as_cr,
                    (int)dd->mq_mode, (int)is_sq, (int)dd->lockstep, (int)dd->lockstep_submit,
                    (int)dd->want_live_dump, (int)dd->headless_wsi, (int)sm_calllog_is_snapshot_mode());
        }
    }

    #define LD(n) dd->n = (PFN_vk##n)gdpa(*dev, "vk" #n)
    LD(DestroyDevice); LD(GetDeviceQueue); LD(GetDeviceQueue2); LD(QueueWaitIdle); LD(DeviceWaitIdle);
    LD(AllocateMemory); LD(FreeMemory); LD(MapMemory); LD(UnmapMemory);
    LD(InvalidateMappedMemoryRanges); LD(FlushMappedMemoryRanges);
#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
    LD(MapMemory2KHR); LD(UnmapMemory2KHR);
#endif
    LD(GetDeviceMemoryOpaqueCaptureAddress); LD(GetDeviceMemoryOpaqueCaptureAddressKHR);
    LD(CreateBuffer); LD(DestroyBuffer); LD(GetBufferMemoryRequirements);
    LD(BindBufferMemory); LD(BindBufferMemory2); LD(BindBufferMemory2KHR);
    LD(GetBufferDeviceAddress); LD(GetBufferDeviceAddressKHR); LD(GetBufferDeviceAddressEXT);
    LD(GetBufferOpaqueCaptureAddress); LD(GetBufferOpaqueCaptureAddressKHR);
    LD(QueueBindSparse);
    LD(CreateImage); LD(DestroyImage); LD(GetImageMemoryRequirements); LD(BindImageMemory); LD(BindImageMemory2); LD(BindImageMemory2KHR);
    LD(CreateImageView); LD(DestroyImageView); LD(CreateBufferView); LD(DestroyBufferView);
    LD(CreateSampler); LD(DestroySampler); LD(CreateShaderModule); LD(DestroyShaderModule);
    LD(CreateDescriptorSetLayout); LD(DestroyDescriptorSetLayout);
    LD(CreatePipelineLayout); LD(DestroyPipelineLayout);
    LD(CreateRenderPass); LD(CreateRenderPass2); LD(CreateRenderPass2KHR); LD(DestroyRenderPass);
    LD(CreateFramebuffer); LD(DestroyFramebuffer);
    LD(CreateGraphicsPipelines); LD(CreateComputePipelines); LD(DestroyPipeline);
    LD(CreateDescriptorPool); LD(DestroyDescriptorPool); LD(ResetDescriptorPool);
    LD(AllocateDescriptorSets); LD(FreeDescriptorSets); LD(UpdateDescriptorSets);
    LD(CreateDescriptorUpdateTemplate); LD(CreateDescriptorUpdateTemplateKHR);
    LD(DestroyDescriptorUpdateTemplate); LD(DestroyDescriptorUpdateTemplateKHR);
    LD(UpdateDescriptorSetWithTemplate); LD(UpdateDescriptorSetWithTemplateKHR);
    LD(CreateQueryPool); LD(DestroyQueryPool); LD(ResetQueryPool); LD(ResetQueryPoolEXT); LD(GetQueryPoolResults);
    LD(CreateSwapchainKHR); LD(DestroySwapchainKHR); LD(GetSwapchainImagesKHR);
    LD(AcquireNextImageKHR); LD(AcquireNextImage2KHR); LD(QueuePresentKHR);
#ifdef VK_KHR_present_wait
    LD(WaitForPresentKHR);
    dd->WaitForPresent2KHR = gdpa(*dev, "vkWaitForPresent2KHR");
    dd->AcquireFullScreenExclusiveModeEXT = gdpa(*dev, "vkAcquireFullScreenExclusiveModeEXT");
    dd->ReleaseFullScreenExclusiveModeEXT = gdpa(*dev, "vkReleaseFullScreenExclusiveModeEXT");
#endif
#ifdef VK_EXT_swapchain_maintenance1
    LD(ReleaseSwapchainImagesEXT);
#endif
#ifdef VK_KHR_shared_presentable_image
    LD(GetSwapchainStatusKHR);
#endif
#ifdef VK_NV_low_latency2
    LD(SetLatencySleepModeNV); LD(LatencySleepNV); LD(SetLatencyMarkerNV); LD(GetLatencyTimingsNV);
#endif
#ifdef VK_EXT_hdr_metadata
    LD(SetHdrMetadataEXT);
#endif
#ifdef VK_GOOGLE_display_timing
    LD(GetRefreshCycleDurationGOOGLE); LD(GetPastPresentationTimingGOOGLE);
#endif
#ifdef VK_EXT_debug_utils
    LD(SetDebugUtilsObjectNameEXT); LD(SetDebugUtilsObjectTagEXT);
#endif
    LD(CreateCommandPool); LD(DestroyCommandPool); LD(ResetCommandPool);
    LD(AllocateCommandBuffers); LD(FreeCommandBuffers); LD(ResetCommandBuffer);
    LD(BeginCommandBuffer); LD(EndCommandBuffer);
    LD(CreateFence); LD(DestroyFence); LD(ResetFences); LD(WaitForFences);
    LD(QueueSubmit); LD(QueueSubmit2); LD(QueueSubmit2KHR);
    LD(SignalSemaphore); LD(SignalSemaphoreKHR); LD(WaitSemaphores); LD(WaitSemaphoresKHR);
    LD(GetSemaphoreCounterValue); LD(GetSemaphoreCounterValueKHR); LD(CreateSemaphore); LD(DestroySemaphore);

    LD(CmdBindPipeline); LD(CmdBindDescriptorSets); LD(CmdPushConstants);
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
    LD(CmdBindDescriptorSets2KHR); LD(CmdPushConstants2KHR);
    LD(CmdPushDescriptorSet2KHR); LD(CmdPushDescriptorSetWithTemplate2KHR);
#endif
    LD(CmdSetViewport); LD(CmdSetViewportWithCount); LD(CmdSetViewportWithCountEXT);
    LD(CmdSetScissor); LD(CmdSetScissorWithCount); LD(CmdSetScissorWithCountEXT);
    LD(CmdSetCullMode); LD(CmdSetCullModeEXT); LD(CmdSetFrontFace); LD(CmdSetFrontFaceEXT);
    LD(CmdSetPrimitiveTopology); LD(CmdSetPrimitiveTopologyEXT);
    LD(CmdSetDepthTestEnable); LD(CmdSetDepthTestEnableEXT);
    LD(CmdSetDepthWriteEnable); LD(CmdSetDepthWriteEnableEXT);
    LD(CmdSetDepthCompareOp); LD(CmdSetDepthCompareOpEXT);
    LD(CmdSetDepthBoundsTestEnable); LD(CmdSetDepthBoundsTestEnableEXT); LD(CmdSetDepthBounds);
    LD(CmdSetStencilTestEnable); LD(CmdSetStencilTestEnableEXT);
    LD(CmdSetStencilOp); LD(CmdSetStencilOpEXT);
    LD(CmdSetStencilReference); LD(CmdSetStencilCompareMask); LD(CmdSetStencilWriteMask);
    LD(CmdSetDepthBiasEnable); LD(CmdSetDepthBiasEnableEXT); LD(CmdSetDepthBias); LD(CmdSetDepthBias2EXT);
    LD(CmdSetRasterizerDiscardEnable); LD(CmdSetRasterizerDiscardEnableEXT);
    LD(CmdSetPrimitiveRestartEnable); LD(CmdSetPrimitiveRestartEnableEXT);
    LD(CmdSetLineWidth); LD(CmdSetLineStippleEXT); LD(CmdSetBlendConstants);
    LD(CmdSetColorWriteEnableEXT); LD(CmdSetDiscardRectangleEXT); LD(CmdSetDiscardRectangleEnableEXT); LD(CmdSetDiscardRectangleModeEXT);
    LD(CmdSetVertexInputEXT); LD(CmdSetSampleLocationsEXT); LD(CmdSetSampleLocationsEnableEXT);
    LD(CmdSetPatchControlPointsEXT);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    LD(CmdSetRasterizationSamplesEXT);
#endif
    LD(CmdSetFragmentShadingRateKHR);
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    LD(CmdSetRenderingAttachmentLocationsKHR); LD(CmdSetRenderingInputAttachmentIndicesKHR);
#endif
    LD(CmdBindVertexBuffers); LD(CmdBindVertexBuffers2); LD(CmdBindVertexBuffers2EXT);
    LD(CmdBindIndexBuffer);
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
    LD(CmdBindIndexBuffer2KHR);
#endif
    LD(CmdDraw); LD(CmdDrawIndexed); LD(CmdDrawIndirect); LD(CmdDrawIndexedIndirect);
    LD(CmdDrawIndirectCount); LD(CmdDrawIndirectCountKHR);
    LD(CmdDrawIndexedIndirectCount); LD(CmdDrawIndexedIndirectCountKHR);
    LD(CmdDrawMeshTasksEXT); LD(CmdDrawMeshTasksIndirectEXT); LD(CmdDrawMeshTasksIndirectCountEXT);
    LD(CmdBeginConditionalRenderingEXT); LD(CmdEndConditionalRenderingEXT);
    LD(CmdDispatch); LD(CmdDispatchIndirect);
    LD(CmdBeginRenderPass); LD(CmdBeginRenderPass2); LD(CmdBeginRenderPass2KHR);
    LD(CmdEndRenderPass); LD(CmdEndRenderPass2); LD(CmdEndRenderPass2KHR);
    LD(CmdNextSubpass); LD(CmdNextSubpass2); LD(CmdNextSubpass2KHR);
    LD(CmdBeginRendering); LD(CmdBeginRenderingKHR); LD(CmdEndRendering); LD(CmdEndRenderingKHR);
    LD(CmdCopyBuffer); LD(CmdCopyBuffer2); LD(CmdCopyBuffer2KHR);
    LD(CmdCopyBufferToImage); LD(CmdCopyBufferToImage2); LD(CmdCopyBufferToImage2KHR);
    LD(CmdCopyImageToBuffer); LD(CmdCopyImageToBuffer2); LD(CmdCopyImageToBuffer2KHR);
    LD(CmdFillBuffer); LD(CmdUpdateBuffer);
    LD(CmdClearAttachments); LD(CmdClearColorImage); LD(CmdClearDepthStencilImage);
    LD(CmdBlitImage); LD(CmdBlitImage2); LD(CmdBlitImage2KHR);
    LD(CmdCopyImage); LD(CmdCopyImage2); LD(CmdCopyImage2KHR);
    LD(CmdResolveImage); LD(CmdResolveImage2); LD(CmdResolveImage2KHR);
    LD(CmdPipelineBarrier); LD(CmdPipelineBarrier2); LD(CmdPipelineBarrier2KHR);
    LD(CmdWaitEvents); LD(CmdWaitEvents2); LD(CmdWaitEvents2KHR);
    LD(CmdPushDescriptorSetKHR); LD(CmdPushDescriptorSetWithTemplateKHR); LD(CmdExecuteCommands);

    LD(CmdResetQueryPool); LD(CmdBeginQuery); LD(CmdEndQuery);
    LD(CmdBeginQueryIndexedEXT); LD(CmdEndQueryIndexedEXT);
    LD(CmdCopyQueryPoolResults); LD(CmdWriteTimestamp); LD(CmdWriteTimestamp2); LD(CmdWriteTimestamp2KHR);

#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    LD(CreateAccelerationStructureKHR); LD(DestroyAccelerationStructureKHR);
    LD(GetAccelerationStructureDeviceAddressKHR);
    LD(CmdBuildAccelerationStructuresKHR); LD(CmdBuildAccelerationStructuresIndirectKHR);
    LD(CmdCopyAccelerationStructureKHR); LD(CmdCopyAccelerationStructureToMemoryKHR);
    LD(CmdWriteAccelerationStructuresPropertiesKHR); LD(GetDeviceAccelerationStructureCompatibilityKHR);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    LD(CreateRayTracingPipelinesKHR); LD(GetRayTracingShaderGroupHandlesKHR);
    LD(CmdTraceRaysKHR); LD(CmdTraceRaysIndirectKHR);
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    LD(CmdTraceRaysIndirect2KHR);
#endif
    LD(CmdSetRayTracingPipelineStackSizeKHR);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    LD(CreateMicromapEXT); LD(DestroyMicromapEXT); LD(CmdBuildMicromapsEXT);
#endif
    #undef LD

    {
        std::unique_lock<std::shared_mutex> lk(g_tbl_mtx);
        void* dk = dkey(*dev);
        g_dev_map[dk] = dd;
        if (g_dev_map.size() == 1u) {
            g_fast_dev_ptr.store(dd, std::memory_order_release);
            g_fast_dev_key.store(dk, std::memory_order_release);
        } else {
            g_fast_dev_key.store(nullptr, std::memory_order_release);
            g_fast_dev_ptr.store(nullptr, std::memory_order_release);
        }
    }
    if (sm_calllog_is_snapshot_mode()) {
        smrast::capture::MidSnapDeviceCtx ctx{};
        ctx.device = *dev;
        ctx.pd = pd;
        ctx.gfx_q = dd->default_gfx_q;
        ctx.gfx_qfam = dd->graphics_qfam;
        ctx.mem_props = dd->mem_props;
        ctx.has_bda = dd->has_bda;
        ctx.mq_mode = dd->mq_mode;
        ctx.is_sw_icd = dd->is_sw_icd;
        ctx.gpu_name = dd->gpu_name;
        ctx.device_uuid_hex = dd->device_uuid_hex;
        std::memcpy(ctx.driver_uuid, dd->driver_uuid, VK_UUID_SIZE);
        ctx.has_driver_uuid = dd->has_driver_uuid;
        ctx.driver_version_str = dd->driver_version_str;
        ctx.driver_version = dd->driver_version;
        ctx.headless_q_mtx = &dd->headless_q_mtx;
        ctx.DeviceWaitIdle = dd->DeviceWaitIdle;
        ctx.QueueSubmit = dd->QueueSubmit;
        ctx.CreateCommandPool = dd->CreateCommandPool;
        ctx.DestroyCommandPool = dd->DestroyCommandPool;
        ctx.AllocateCommandBuffers = dd->AllocateCommandBuffers;
        ctx.FreeCommandBuffers = dd->FreeCommandBuffers;
        ctx.ResetCommandBuffer = dd->ResetCommandBuffer;
        ctx.BeginCommandBuffer = dd->BeginCommandBuffer;
        ctx.EndCommandBuffer = dd->EndCommandBuffer;
        ctx.CreateFence = dd->CreateFence;
        ctx.DestroyFence = dd->DestroyFence;
        ctx.ResetFences = dd->ResetFences;
        ctx.WaitForFences = dd->WaitForFences;
        ctx.CreateBuffer = dd->CreateBuffer;
        ctx.DestroyBuffer = dd->DestroyBuffer;
        ctx.GetBufferMemoryRequirements = dd->GetBufferMemoryRequirements;
        ctx.BindBufferMemory = dd->BindBufferMemory;
        ctx.GetBufferDeviceAddress = dd->GetBufferDeviceAddress ? dd->GetBufferDeviceAddress
                                   : (dd->GetBufferDeviceAddressKHR ? dd->GetBufferDeviceAddressKHR : dd->GetBufferDeviceAddressEXT);
        ctx.AllocateMemory = dd->AllocateMemory;
        ctx.FreeMemory = dd->FreeMemory;
        ctx.MapMemory = dd->MapMemory;
        ctx.UnmapMemory = dd->UnmapMemory;
        ctx.InvalidateMappedMemoryRanges = dd->InvalidateMappedMemoryRanges;
        ctx.FlushMappedMemoryRanges = dd->FlushMappedMemoryRanges;
        ctx.CreateImage = dd->CreateImage;
        ctx.DestroyImage = dd->DestroyImage;
        ctx.GetImageMemoryRequirements = dd->GetImageMemoryRequirements;
        ctx.BindImageMemory = dd->BindImageMemory;
        ctx.CreateImageView = dd->CreateImageView;
        ctx.DestroyImageView = dd->DestroyImageView;
        ctx.CreateSampler = dd->CreateSampler;
        ctx.DestroySampler = dd->DestroySampler;
        ctx.CreateShaderModule = dd->CreateShaderModule;
        ctx.DestroyShaderModule = dd->DestroyShaderModule;
        ctx.CreateDescriptorSetLayout = dd->CreateDescriptorSetLayout;
        ctx.DestroyDescriptorSetLayout = dd->DestroyDescriptorSetLayout;
        ctx.CreatePipelineLayout = dd->CreatePipelineLayout;
        ctx.DestroyPipelineLayout = dd->DestroyPipelineLayout;
        ctx.CreateDescriptorPool = dd->CreateDescriptorPool;
        ctx.DestroyDescriptorPool = dd->DestroyDescriptorPool;
        ctx.AllocateDescriptorSets = dd->AllocateDescriptorSets;
        ctx.UpdateDescriptorSets = dd->UpdateDescriptorSets;
        ctx.CreateRenderPass = dd->CreateRenderPass;
        ctx.DestroyRenderPass = dd->DestroyRenderPass;
        ctx.CreateFramebuffer = dd->CreateFramebuffer;
        ctx.DestroyFramebuffer = dd->DestroyFramebuffer;
        ctx.CreateGraphicsPipelines = dd->CreateGraphicsPipelines;
        ctx.DestroyPipeline = dd->DestroyPipeline;
        ctx.CreateQueryPool = dd->CreateQueryPool;
        ctx.DestroyQueryPool = dd->DestroyQueryPool;
        ctx.GetQueryPoolResults = dd->GetQueryPoolResults;
        ctx.GetSemaphoreCounterValue = dd->GetSemaphoreCounterValue ? dd->GetSemaphoreCounterValue : dd->GetSemaphoreCounterValueKHR;
        ctx.CmdPipelineBarrier = dd->CmdPipelineBarrier;
        ctx.CmdCopyBuffer = dd->CmdCopyBuffer;
        ctx.CmdCopyImageToBuffer = dd->CmdCopyImageToBuffer;
        ctx.CmdBeginRenderPass = dd->CmdBeginRenderPass;
        ctx.CmdEndRenderPass = dd->CmdEndRenderPass;
        ctx.CmdBindPipeline = dd->CmdBindPipeline;
        ctx.CmdBindDescriptorSets = dd->CmdBindDescriptorSets;
        ctx.CmdPushConstants = dd->CmdPushConstants;
        ctx.CmdSetViewport = dd->CmdSetViewport;
        ctx.CmdSetScissor = dd->CmdSetScissor;
        ctx.CmdDraw = dd->CmdDraw;
        ctx.CmdResetQueryPool = dd->CmdResetQueryPool;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        ctx.CmdWriteAccelerationStructuresPropertiesKHR = dd->CmdWriteAccelerationStructuresPropertiesKHR;
        ctx.CmdCopyAccelerationStructureToMemoryKHR = dd->CmdCopyAccelerationStructureToMemoryKHR;
        ctx.GetDeviceAccelerationStructureCompatibilityKHR = dd->GetDeviceAccelerationStructureCompatibilityKHR;
#endif
        smrast::capture::mid_session_tracker().set_active_device(ctx);
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyDevice(VkDevice d, const VkAllocationCallbacks* a) {
    DevData* dd = nullptr;
    bool no_devs_left = false;
    {
        std::unique_lock<std::shared_mutex> lk(g_tbl_mtx);
        g_fast_dev_key.store(nullptr, std::memory_order_seq_cst);
        g_fast_dev_ptr.store(nullptr, std::memory_order_seq_cst);
        auto it = g_dev_map.find(dkey(d));
        if (it != g_dev_map.end()) { dd = it->second; g_dev_map.erase(it); }
        no_devs_left = g_dev_map.empty();
        if (g_dev_map.size() == 1u) {
            auto only = g_dev_map.begin();
            g_fast_dev_ptr.store(only->second, std::memory_order_release);
            g_fast_dev_key.store(only->first, std::memory_order_release);
        }
    }
    if (sm_calllog_is_snapshot_mode()) {
        smrast::capture::mid_session_tracker().on_device_destroyed(d, no_devs_left);
    }
    if (__builtin_expect(smrast::capture::skip_render().is_enabled(), 0)) {
        smrast::capture::skip_render().on_destroy_device(d);
    }
    if (dd) {
        dd->cb_epoch.fetch_add(1u, std::memory_order_seq_cst);
        // Do NOT call sm_calllog_shutdown() here: DX12/vkd3d-proton creates & destroys temporary probe VkDevices
        // before creating the real game VkDevice! CallLogState::~CallLogState() flushes cleanly at process exit.
        stop_and_destroy_live_dumps(dd, d);
        for (auto& kv : dd->swapchains) {
            if (kv.second.is_virtual) destroy_virtual_swapchain_resources(dd, d, kv.first, kv.second);
        }
        dd->swapchains.clear();
        for (auto& kv : dd->cb_map) delete kv.second;
        dd->cb_map.clear();
        dd->DestroyDevice(d, a);
        delete dd;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice pd, const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* pProperties) {
    InstData* id = get_inst(pd);
    if (!id || !id->EnumerateDeviceExtensionProperties) return VK_ERROR_INITIALIZATION_FAILED;
    if (pLayerName != nullptr || !g_sm_calllog_enabled) {
        return id->EnumerateDeviceExtensionProperties(pd, pLayerName, pPropertyCount, pProperties);
    }
    uint32_t raw_cnt = 0;
    VkResult r = id->EnumerateDeviceExtensionProperties(pd, nullptr, &raw_cnt, nullptr);
    if (r != VK_SUCCESS) return r;
    std::vector<VkExtensionProperties> raw(raw_cnt);
    if (raw_cnt > 0) {
        r = id->EnumerateDeviceExtensionProperties(pd, nullptr, &raw_cnt, raw.data());
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;
        raw.resize(raw_cnt);
    }
    std::vector<VkExtensionProperties> filtered;
    filtered.reserve(raw.size());
    for (const auto& ep : raw) {
        if (!is_opaque_nonportable_ext(ep.extensionName)) filtered.push_back(ep);
    }
    if (!pProperties) {
        *pPropertyCount = (uint32_t)filtered.size();
        return VK_SUCCESS;
    }
    uint32_t to_copy = std::min<uint32_t>(*pPropertyCount, (uint32_t)filtered.size());
    if (to_copy > 0) std::memcpy(pProperties, filtered.data(), to_copy * sizeof(VkExtensionProperties));
    *pPropertyCount = to_copy;
    return (to_copy < filtered.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateInstance(
    const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* a, VkInstance* inst) {
    // Signal downstream libvulkan_smrast.so NOT to double-record!
    setenv("SMRAST_CALLLOG_LAYER_ACTIVE", "1", 1);
    sm_calllog_set_standalone_layer(true);
    sm_calllog_init_env();

    auto* ch = (VkLayerInstanceCreateInfo*)ci->pNext;
    while (ch && !(ch->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && ch->function == VK_LAYER_LINK_INFO))
        ch = (VkLayerInstanceCreateInfo*)ch->pNext;
    if (!ch) return VK_ERROR_INITIALIZATION_FAILED;
    auto gipa = ch->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    ch->u.pLayerInfo = ch->u.pLayerInfo->pNext;
    VkResult r = ((PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance"))(ci, a, inst);
    if (r != VK_SUCCESS) return r;

    auto* id = new InstData();
    id->inst = *inst;
    id->gipa = gipa;
    id->DestroyInstance = (PFN_vkDestroyInstance)gipa(*inst, "vkDestroyInstance");
    id->GetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*inst, "vkGetPhysicalDeviceMemoryProperties");
    id->GetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*inst, "vkGetPhysicalDeviceFeatures2");
    id->GetPhysicalDeviceFeatures2KHR = (PFN_vkGetPhysicalDeviceFeatures2KHR)gipa(*inst, "vkGetPhysicalDeviceFeatures2KHR");
    id->EnumeratePhysicalDevices = (PFN_vkEnumeratePhysicalDevices)gipa(*inst, "vkEnumeratePhysicalDevices");
    id->EnumeratePhysicalDeviceGroups = (PFN_vkEnumeratePhysicalDeviceGroups)gipa(*inst, "vkEnumeratePhysicalDeviceGroups");
    id->EnumeratePhysicalDeviceGroupsKHR = (PFN_vkEnumeratePhysicalDeviceGroupsKHR)gipa(*inst, "vkEnumeratePhysicalDeviceGroupsKHR");
    id->GetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)gipa(*inst, "vkGetPhysicalDeviceProperties");
    id->GetPhysicalDeviceProperties2 = (PFN_vkGetPhysicalDeviceProperties2)gipa(*inst, "vkGetPhysicalDeviceProperties2");
    id->GetPhysicalDeviceProperties2KHR = (PFN_vkGetPhysicalDeviceProperties2KHR)gipa(*inst, "vkGetPhysicalDeviceProperties2KHR");
    id->GetPhysicalDeviceImageFormatProperties = (PFN_vkGetPhysicalDeviceImageFormatProperties)gipa(*inst, "vkGetPhysicalDeviceImageFormatProperties");
    smrast::capture::install_mid_session_hooks();
    id->GetPhysicalDeviceQueueFamilyProperties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    id->GetPhysicalDeviceQueueFamilyProperties2 = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties2");
    id->GetPhysicalDeviceQueueFamilyProperties2KHR = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2KHR)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties2KHR");
    id->EnumerateDeviceExtensionProperties = (PFN_vkEnumerateDeviceExtensionProperties)gipa(*inst, "vkEnumerateDeviceExtensionProperties");
    id->GetPhysicalDeviceSurfaceSupportKHR = (PFN_vkGetPhysicalDeviceSurfaceSupportKHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceSupportKHR");
    id->GetPhysicalDeviceSurfaceCapabilitiesKHR = (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    id->GetPhysicalDeviceSurfaceCapabilities2KHR = (PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceCapabilities2KHR");
    id->GetPhysicalDeviceSurfaceFormatsKHR = (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceFormatsKHR");
    id->GetPhysicalDeviceSurfaceFormats2KHR = (PFN_vkGetPhysicalDeviceSurfaceFormats2KHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceFormats2KHR");
    id->GetPhysicalDeviceSurfacePresentModesKHR = (PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)gipa(*inst, "vkGetPhysicalDeviceSurfacePresentModesKHR");
    if (const char* hwsi = getenv("SMRAST_CALLLOG_HEADLESS_WSI"); hwsi && atoi(hwsi) != 0) id->headless_wsi = true;
    if (const char* guuid = getenv("SMRAST_GPU_UUID"); guuid && *guuid) {
        const char* p = guuid;
        if ((p[0] == 'G' || p[0] == 'g') && (p[1] == 'P' || p[1] == 'p') && (p[2] == 'U' || p[2] == 'u') && p[3] == '-') p += 4;
        uint8_t parsed[VK_UUID_SIZE]{};
        uint32_t nibs = 0u;
        bool ok = true;
        for (; *p; ++p) {
            if (*p == '-' || *p == ' ' || *p == '\t') continue;
            int v = -1;
            if (*p >= '0' && *p <= '9') v = *p - '0';
            else if (*p >= 'a' && *p <= 'f') v = 10 + (*p - 'a');
            else if (*p >= 'A' && *p <= 'F') v = 10 + (*p - 'A');
            else { ok = false; break; }
            if (nibs >= (uint32_t)(VK_UUID_SIZE * 2u)) { ok = false; break; }
            if ((nibs & 1) == 0) parsed[nibs >> 1] = (uint8_t)(v << 4);
            else parsed[nibs >> 1] |= (uint8_t)v;
            ++nibs;
        }
        if (ok && nibs == (uint32_t)(VK_UUID_SIZE * 2u)) {
            id->gpu_filter_active = true;
            id->gpu_filter_by_uuid = true;
            id->gpu_filter_invalid = false;
            std::memcpy(id->gpu_filter_uuid, parsed, VK_UUID_SIZE);
            id->gpu_filter_raw = guuid;
        } else {
            id->gpu_filter_active = true;
            id->gpu_filter_by_uuid = true;
            id->gpu_filter_invalid = true;
            id->gpu_filter_raw = guuid;
            fprintf(stderr, "[SmCallLog-Layer] ERROR: Invalid SMRAST_GPU_UUID='%s' (expected 32 hex chars) — fail-closed (exposing 0 GPUs)\n", guuid);
        }
    } else if (const char* gidx = getenv("SMRAST_GPU_INDEX"); gidx && *gidx) {
        char* endp = nullptr;
        long v = strtol(gidx, &endp, 10);
        if (endp && endp != gidx && *endp == '\0' && v >= 0 && v < 256) {
            id->gpu_filter_active = true;
            id->gpu_filter_by_uuid = false;
            id->gpu_filter_invalid = false;
            id->gpu_filter_index = (int32_t)v;
            id->gpu_filter_raw = gidx;
        } else {
            id->gpu_filter_active = true;
            id->gpu_filter_by_uuid = false;
            id->gpu_filter_invalid = true;
            id->gpu_filter_raw = gidx;
            fprintf(stderr, "[SmCallLog-Layer] ERROR: Invalid SMRAST_GPU_INDEX='%s' — fail-closed (exposing 0 GPUs)\n", gidx);
        }
    }
    if (ci && ci->pApplicationInfo) {
        id->has_app_info = true;
        if (ci->pApplicationInfo->pApplicationName) id->app_name = ci->pApplicationInfo->pApplicationName;
        id->app_ver = ci->pApplicationInfo->applicationVersion;
        if (ci->pApplicationInfo->pEngineName) id->engine_name = ci->pApplicationInfo->pEngineName;
        id->engine_ver = ci->pApplicationInfo->engineVersion;
        id->api_ver = ci->pApplicationInfo->apiVersion;
    }
    {
        std::unique_lock<std::shared_mutex> lk(g_tbl_mtx);
        g_inst_map[dkey(*inst)] = id;
    }
    return r;
}

static VkResult filter_physical_devices(InstData* id, VkInstance inst, std::vector<VkPhysicalDevice>& out) {
    out.clear();
    if (!id || !id->EnumeratePhysicalDevices) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t total = 0u;
    VkResult r = id->EnumeratePhysicalDevices(inst, &total, nullptr);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;
    if (total == 0u) return VK_SUCCESS;
    std::vector<VkPhysicalDevice> all(total);
    r = id->EnumeratePhysicalDevices(inst, &total, all.data());
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;
    all.resize(total);
    if (!id->gpu_filter_active) {
        out = std::move(all);
        return VK_SUCCESS;
    }
    if (id->gpu_filter_invalid) {
        if (!id->gpu_filter_logged.exchange(true, std::memory_order_acq_rel)) {
            fprintf(stderr, "[SmCallLog-Layer] ERROR: Single-GPU filter (%s=%s) is malformed — fail-closed, exposing 0 of %zu GPUs\n",
                    id->gpu_filter_by_uuid ? "SMRAST_GPU_UUID" : "SMRAST_GPU_INDEX",
                    id->gpu_filter_raw.c_str(), all.size());
        }
        return VK_SUCCESS;
    }
    VkPhysicalDevice matched = VK_NULL_HANDLE;
    uint32_t matched_idx = 0u;
    if (id->gpu_filter_by_uuid) {
        auto fn_p2 = id->GetPhysicalDeviceProperties2 ? id->GetPhysicalDeviceProperties2 : id->GetPhysicalDeviceProperties2KHR;
        if (fn_p2) {
            for (uint32_t i = 0; i < all.size(); ++i) {
                VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, nullptr};
                VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp};
                fn_p2(all[i], &p2);
                if (std::memcmp(idp.deviceUUID, id->gpu_filter_uuid, VK_UUID_SIZE) == 0) {
                    matched = all[i];
                    matched_idx = i;
                    break;
                }
            }
        }
    } else if (id->gpu_filter_index >= 0 && (uint32_t)id->gpu_filter_index < all.size()) {
        matched_idx = (uint32_t)id->gpu_filter_index;
        matched = all[matched_idx];
    }
    if (matched != VK_NULL_HANDLE) {
        out.push_back(matched);
        if (!id->gpu_filter_logged.exchange(true, std::memory_order_acq_rel)) {
            VkPhysicalDeviceProperties props{};
            if (id->GetPhysicalDeviceProperties) id->GetPhysicalDeviceProperties(matched, &props);
            fprintf(stderr, "[SmCallLog-Layer] Single-GPU filter (%s=%s) -> matched idx=%u '%s' (exposing 1 of %zu GPUs)\n",
                    id->gpu_filter_by_uuid ? "SMRAST_GPU_UUID" : "SMRAST_GPU_INDEX",
                    id->gpu_filter_raw.c_str(), matched_idx, props.deviceName, all.size());
        }
    } else if (!id->gpu_filter_logged.exchange(true, std::memory_order_acq_rel)) {
        fprintf(stderr, "[SmCallLog-Layer] ERROR: Single-GPU filter (%s=%s) matched 0 of %zu physical devices (fail-closed)\n",
                id->gpu_filter_by_uuid ? "SMRAST_GPU_UUID" : "SMRAST_GPU_INDEX",
                id->gpu_filter_raw.c_str(), all.size());
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_EnumeratePhysicalDevices(
    VkInstance inst, uint32_t* pPhysicalDeviceCount, VkPhysicalDevice* pPhysicalDevices) {
    InstData* id = get_inst(inst);
    if (!id || !id->EnumeratePhysicalDevices) return VK_ERROR_INITIALIZATION_FAILED;
    if (!id->gpu_filter_active) {
        return id->EnumeratePhysicalDevices(inst, pPhysicalDeviceCount, pPhysicalDevices);
    }
    if (!pPhysicalDeviceCount) return VK_ERROR_INITIALIZATION_FAILED;
    std::vector<VkPhysicalDevice> filtered;
    VkResult r = filter_physical_devices(id, inst, filtered);
    if (r != VK_SUCCESS) return r;
    if (!pPhysicalDevices) {
        *pPhysicalDeviceCount = (uint32_t)filtered.size();
        return VK_SUCCESS;
    }
    uint32_t cap = *pPhysicalDeviceCount;
    uint32_t n = std::min<uint32_t>(cap, (uint32_t)filtered.size());
    for (uint32_t i = 0; i < n; ++i) pPhysicalDevices[i] = filtered[i];
    *pPhysicalDeviceCount = n;
    return (n < filtered.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VkResult do_EnumeratePhysicalDeviceGroups(
    PFN_vkEnumeratePhysicalDeviceGroups fn, VkInstance inst,
    uint32_t* pGroupCount, VkPhysicalDeviceGroupProperties* pGroupProps) {
    InstData* id = get_inst(inst);
    if (!id) return VK_ERROR_INITIALIZATION_FAILED;
    if (!id->gpu_filter_active) {
        return fn ? fn(inst, pGroupCount, pGroupProps) : VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pGroupCount) return VK_ERROR_INITIALIZATION_FAILED;
    std::vector<VkPhysicalDevice> filtered;
    VkResult r = filter_physical_devices(id, inst, filtered);
    if (r != VK_SUCCESS) return r;
    const uint32_t total = filtered.empty() ? 0u : 1u;
    if (!pGroupProps) {
        *pGroupCount = total;
        return VK_SUCCESS;
    }
    if (total == 0u || *pGroupCount == 0u) {
        *pGroupCount = 0u;
        return (total > 0u) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    VkPhysicalDeviceGroupProperties grp{};
    grp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
    grp.pNext = pGroupProps[0].pNext;
    grp.physicalDeviceCount = 1u;
    grp.physicalDevices[0] = filtered[0];
    grp.subsetAllocation = VK_FALSE;
    pGroupProps[0] = grp;
    *pGroupCount = 1u;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_EnumeratePhysicalDeviceGroups(
    VkInstance inst, uint32_t* pGroupCount, VkPhysicalDeviceGroupProperties* pGroupProps) {
    InstData* id = get_inst(inst);
    return do_EnumeratePhysicalDeviceGroups(id ? id->EnumeratePhysicalDeviceGroups : nullptr, inst, pGroupCount, pGroupProps);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_EnumeratePhysicalDeviceGroupsKHR(
    VkInstance inst, uint32_t* pGroupCount, VkPhysicalDeviceGroupProperties* pGroupProps) {
    InstData* id = get_inst(inst);
    return do_EnumeratePhysicalDeviceGroups(id ? id->EnumeratePhysicalDeviceGroupsKHR : nullptr, inst, pGroupCount, pGroupProps);
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyInstance(VkInstance inst, const VkAllocationCallbacks* a) {
    InstData* id = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_tbl_mtx);
        auto it = g_inst_map.find(dkey(inst));
        if (it != g_inst_map.end()) { id = it->second; g_inst_map.erase(it); }
    }
    if (id) {
        if (id->DestroyInstance) id->DestroyInstance(inst, a);
        delete id;
    }
}

static bool want_single_queue() {
    const char* sq = getenv("SMRAST_CALLLOG_SINGLE_QUEUE");
    return (sq && atoi(sq) != 0);
}
static bool want_headless_wsi_inst(InstData* id) {
    if (id && id->headless_wsi) return true;
    const char* hwsi = getenv("SMRAST_CALLLOG_HEADLESS_WSI");
    return (hwsi && atoi(hwsi) != 0);
}
static void fill_virtual_surface_caps(VkSurfaceCapabilitiesKHR* c) {
    memset(c, 0, sizeof(*c));
    c->minImageCount = 2u;
    c->maxImageCount = 8u;
    c->currentExtent = {0xFFFFFFFFu, 0xFFFFFFFFu};
    c->minImageExtent = {1u, 1u};
    c->maxImageExtent = {16384u, 16384u};
    c->maxImageArrayLayers = 1u;
    c->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    c->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    c->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    c->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceSupportKHR(
    VkPhysicalDevice pd, uint32_t qfi, VkSurfaceKHR surf, VkBool32* pSupported) {
    InstData* id = get_inst(pd);
    VkResult r = (id && id->GetPhysicalDeviceSurfaceSupportKHR)
        ? id->GetPhysicalDeviceSurfaceSupportKHR(pd, qfi, surf, pSupported) : VK_SUCCESS;
    if (want_headless_wsi_inst(id)) {
        if (pSupported) *pSupported = VK_TRUE;
        return VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice pd, VkSurfaceKHR surf, VkSurfaceCapabilitiesKHR* pCaps) {
    InstData* id = get_inst(pd);
    VkResult r = (id && id->GetPhysicalDeviceSurfaceCapabilitiesKHR)
        ? id->GetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, pCaps) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCaps && (r != VK_SUCCESS || pCaps->maxImageCount == 0u)) {
        fill_virtual_surface_caps(pCaps);
        return VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* pInfo, VkSurfaceCapabilities2KHR* pCaps) {
    InstData* id = get_inst(pd);
    VkResult r = (id && id->GetPhysicalDeviceSurfaceCapabilities2KHR)
        ? id->GetPhysicalDeviceSurfaceCapabilities2KHR(pd, pInfo, pCaps) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCaps && (r != VK_SUCCESS || pCaps->surfaceCapabilities.maxImageCount == 0u)) {
        fill_virtual_surface_caps(&pCaps->surfaceCapabilities);
        return VK_SUCCESS;
    }
    return r;
}
static const VkSurfaceFormatKHR kVirtualSurfFmts[] = {
    {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_B8G8R8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
};
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice pd, VkSurfaceKHR surf, uint32_t* pCnt, VkSurfaceFormatKHR* pFmts) {
    InstData* id = get_inst(pd);
    uint32_t in_cnt = pCnt ? *pCnt : 0u;
    VkResult r = (id && id->GetPhysicalDeviceSurfaceFormatsKHR)
        ? id->GetPhysicalDeviceSurfaceFormatsKHR(pd, surf, pCnt, pFmts) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCnt && (r != VK_SUCCESS || *pCnt == 0u)) {
        constexpr uint32_t kN = (uint32_t)(sizeof(kVirtualSurfFmts) / sizeof(kVirtualSurfFmts[0]));
        if (!pFmts) { *pCnt = kN; return VK_SUCCESS; }
        uint32_t n = std::min(in_cnt, kN);
        for (uint32_t i = 0; i < n; ++i) pFmts[i] = kVirtualSurfFmts[i];
        *pCnt = n;
        return (n < kN) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceFormats2KHR(
    VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* pInfo, uint32_t* pCnt, VkSurfaceFormat2KHR* pFmts) {
    InstData* id = get_inst(pd);
    uint32_t in_cnt = pCnt ? *pCnt : 0u;
    VkResult r = (id && id->GetPhysicalDeviceSurfaceFormats2KHR)
        ? id->GetPhysicalDeviceSurfaceFormats2KHR(pd, pInfo, pCnt, pFmts) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCnt && (r != VK_SUCCESS || *pCnt == 0u)) {
        constexpr uint32_t kN = (uint32_t)(sizeof(kVirtualSurfFmts) / sizeof(kVirtualSurfFmts[0]));
        if (!pFmts) { *pCnt = kN; return VK_SUCCESS; }
        uint32_t n = std::min(in_cnt, kN);
        for (uint32_t i = 0; i < n; ++i) {
            pFmts[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
            pFmts[i].surfaceFormat = kVirtualSurfFmts[i];
        }
        *pCnt = n;
        return (n < kN) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice pd, VkSurfaceKHR surf, uint32_t* pCnt, VkPresentModeKHR* pModes) {
    InstData* id = get_inst(pd);
    uint32_t in_cnt = pCnt ? *pCnt : 0u;
    VkResult r = (id && id->GetPhysicalDeviceSurfacePresentModesKHR)
        ? id->GetPhysicalDeviceSurfacePresentModesKHR(pd, surf, pCnt, pModes) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCnt && (r != VK_SUCCESS || *pCnt == 0u)) {
        static const VkPresentModeKHR kModes[] = {
            VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR
        };
        constexpr uint32_t kN = 3u;
        if (!pModes) { *pCnt = kN; return VK_SUCCESS; }
        uint32_t n = std::min(in_cnt, kN);
        for (uint32_t i = 0; i < n; ++i) pModes[i] = kModes[i];
        *pCnt = n;
        return (n < kN) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkBool32 VKAPI_CALL hk_GetPhysicalDevicePresentationSupportTrue(
    VkPhysicalDevice, uint32_t, void*, uint32_t) {
    return VK_TRUE;
}
static VKAPI_ATTR void VKAPI_CALL hk_GetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice pd, uint32_t* pCnt, VkQueueFamilyProperties* pProps) {
    InstData* id = get_inst(pd);
    if (!id || !id->GetPhysicalDeviceQueueFamilyProperties) return;
    if (!want_single_queue()) { id->GetPhysicalDeviceQueueFamilyProperties(pd, pCnt, pProps); return; }
    uint32_t real_cnt = 0;
    id->GetPhysicalDeviceQueueFamilyProperties(pd, &real_cnt, nullptr);
    if (!pProps) { if (pCnt) *pCnt = real_cnt ? 1u : 0u; return; }
    if (!pCnt || *pCnt == 0 || real_cnt == 0) { if (pCnt) *pCnt = 0; return; }
    std::vector<VkQueueFamilyProperties> all(real_cnt);
    id->GetPhysicalDeviceQueueFamilyProperties(pd, &real_cnt, all.data());
    pProps[0] = all[0];
    pProps[0].queueCount = 1u;
    *pCnt = 1u;
}
static void do_GetPDQFP2(PFN_vkGetPhysicalDeviceQueueFamilyProperties2 fn,
                         VkPhysicalDevice pd, uint32_t* pCnt, VkQueueFamilyProperties2* pProps) {
    if (!fn) return;
    if (!want_single_queue()) { fn(pd, pCnt, pProps); return; }
    uint32_t real_cnt = 0;
    fn(pd, &real_cnt, nullptr);
    if (!pProps) { if (pCnt) *pCnt = real_cnt ? 1u : 0u; return; }
    if (!pCnt || *pCnt == 0 || real_cnt == 0) { if (pCnt) *pCnt = 0; return; }
    uint32_t one = 1u;
    fn(pd, &one, pProps);
    pProps[0].queueFamilyProperties.queueCount = 1u;
    *pCnt = 1u;
}
static VKAPI_ATTR void VKAPI_CALL hk_GetPhysicalDeviceQueueFamilyProperties2(
    VkPhysicalDevice pd, uint32_t* pCnt, VkQueueFamilyProperties2* pProps) {
    InstData* id = get_inst(pd);
    do_GetPDQFP2(id ? id->GetPhysicalDeviceQueueFamilyProperties2 : nullptr, pd, pCnt, pProps);
}
static VKAPI_ATTR void VKAPI_CALL hk_GetPhysicalDeviceQueueFamilyProperties2KHR(
    VkPhysicalDevice pd, uint32_t* pCnt, VkQueueFamilyProperties2* pProps) {
    InstData* id = get_inst(pd);
    do_GetPDQFP2(id ? id->GetPhysicalDeviceQueueFamilyProperties2KHR : nullptr, pd, pCnt, pProps);
}

} // namespace smrast::capture::layer
#pragma GCC visibility pop

using namespace smrast::capture::layer;

// =============================================================================
// Vulkan Explicit Layer Exported Entry Points
// =============================================================================
extern "C" {

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL smcl_GetDeviceProcAddr(VkDevice d, const char* n) {
    if (!n) return nullptr;
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)smcl_GetDeviceProcAddr;
    DevData* dd = d ? get_dev(d) : nullptr;
    if (!dd) return nullptr;

    // Spec-compliant: ONLY return hook if the underlying device/ICD actually exposes the command!
    #define HK(fn) if (!strcmp(n, "vk" #fn)) return dd->fn ? (PFN_vkVoidFunction)hk_##fn : nullptr
    HK(DestroyDevice); HK(GetDeviceQueue); HK(GetDeviceQueue2);
    HK(AllocateMemory); HK(FreeMemory); HK(MapMemory); HK(UnmapMemory); HK(FlushMappedMemoryRanges);
#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
    HK(MapMemory2KHR); HK(UnmapMemory2KHR);
#endif
    HK(CreateBuffer); HK(DestroyBuffer);
    HK(BindBufferMemory); HK(BindBufferMemory2); HK(BindBufferMemory2KHR);
    HK(GetBufferDeviceAddress); HK(GetBufferDeviceAddressKHR); HK(GetBufferDeviceAddressEXT);
    HK(QueueBindSparse);
    HK(CreateImage); HK(DestroyImage); HK(BindImageMemory); HK(BindImageMemory2); HK(BindImageMemory2KHR);
    HK(CreateImageView); HK(DestroyImageView); HK(CreateBufferView); HK(DestroyBufferView);
    HK(CreateSampler); HK(DestroySampler); HK(CreateShaderModule); HK(DestroyShaderModule);
    HK(CreateDescriptorSetLayout); HK(DestroyDescriptorSetLayout);
    HK(CreatePipelineLayout); HK(DestroyPipelineLayout);
    HK(CreateRenderPass); HK(CreateRenderPass2); HK(CreateRenderPass2KHR); HK(DestroyRenderPass);
    HK(CreateFramebuffer); HK(DestroyFramebuffer);
    HK(CreateGraphicsPipelines); HK(CreateComputePipelines); HK(DestroyPipeline);
    HK(DestroyDescriptorPool); HK(ResetDescriptorPool);
    HK(AllocateDescriptorSets); HK(FreeDescriptorSets); HK(UpdateDescriptorSets);
    HK(CreateDescriptorUpdateTemplate); HK(CreateDescriptorUpdateTemplateKHR);
    HK(DestroyDescriptorUpdateTemplate); HK(DestroyDescriptorUpdateTemplateKHR);
    HK(UpdateDescriptorSetWithTemplate); HK(UpdateDescriptorSetWithTemplateKHR);
    HK(CreateQueryPool); HK(DestroyQueryPool); HK(ResetQueryPool); HK(ResetQueryPoolEXT); HK(GetQueryPoolResults);
    HK(CreateSwapchainKHR); HK(DestroySwapchainKHR); HK(GetSwapchainImagesKHR);
    HK(AcquireNextImageKHR); HK(AcquireNextImage2KHR); HK(QueuePresentKHR);
#ifdef VK_KHR_present_wait
    HK(WaitForPresentKHR);
    HK(WaitForPresent2KHR);
    HK(AcquireFullScreenExclusiveModeEXT);
    HK(ReleaseFullScreenExclusiveModeEXT);
#endif
#ifdef VK_EXT_swapchain_maintenance1
    HK(ReleaseSwapchainImagesEXT);
#endif
#ifdef VK_KHR_shared_presentable_image
    HK(GetSwapchainStatusKHR);
#endif
#ifdef VK_NV_low_latency2
    HK(SetLatencySleepModeNV); HK(LatencySleepNV); HK(SetLatencyMarkerNV); HK(GetLatencyTimingsNV);
#endif
#ifdef VK_EXT_hdr_metadata
    HK(SetHdrMetadataEXT);
#endif
#ifdef VK_GOOGLE_display_timing
    HK(GetRefreshCycleDurationGOOGLE); HK(GetPastPresentationTimingGOOGLE);
#endif
#ifdef VK_EXT_debug_utils
    HK(SetDebugUtilsObjectNameEXT); HK(SetDebugUtilsObjectTagEXT);
#endif
    HK(DestroyCommandPool); HK(ResetCommandPool);
    HK(AllocateCommandBuffers); HK(FreeCommandBuffers); HK(ResetCommandBuffer);
    HK(BeginCommandBuffer); HK(EndCommandBuffer);
    HK(QueueSubmit); HK(QueueSubmit2); HK(QueueSubmit2KHR);
    HK(QueueWaitIdle); HK(DeviceWaitIdle); HK(WaitForFences);
    HK(SignalSemaphore); HK(SignalSemaphoreKHR); HK(WaitSemaphores); HK(WaitSemaphoresKHR); HK(CreateSemaphore); HK(DestroySemaphore);

    HK(CmdBindPipeline); HK(CmdBindDescriptorSets); HK(CmdPushConstants);
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
    HK(CmdBindDescriptorSets2KHR); HK(CmdPushConstants2KHR);
    HK(CmdPushDescriptorSet2KHR); HK(CmdPushDescriptorSetWithTemplate2KHR);
#endif
    HK(CmdSetViewport); HK(CmdSetViewportWithCount); HK(CmdSetViewportWithCountEXT);
    HK(CmdSetScissor); HK(CmdSetScissorWithCount); HK(CmdSetScissorWithCountEXT);
    HK(CmdSetCullMode); HK(CmdSetCullModeEXT); HK(CmdSetFrontFace); HK(CmdSetFrontFaceEXT);
    HK(CmdSetPrimitiveTopology); HK(CmdSetPrimitiveTopologyEXT);
    HK(CmdSetDepthTestEnable); HK(CmdSetDepthTestEnableEXT);
    HK(CmdSetDepthWriteEnable); HK(CmdSetDepthWriteEnableEXT);
    HK(CmdSetDepthCompareOp); HK(CmdSetDepthCompareOpEXT);
    HK(CmdSetDepthBoundsTestEnable); HK(CmdSetDepthBoundsTestEnableEXT); HK(CmdSetDepthBounds);
    HK(CmdSetStencilTestEnable); HK(CmdSetStencilTestEnableEXT);
    HK(CmdSetStencilOp); HK(CmdSetStencilOpEXT);
    HK(CmdSetStencilReference); HK(CmdSetStencilCompareMask); HK(CmdSetStencilWriteMask);
    HK(CmdSetDepthBiasEnable); HK(CmdSetDepthBiasEnableEXT); HK(CmdSetDepthBias); HK(CmdSetDepthBias2EXT);
    HK(CmdSetRasterizerDiscardEnable); HK(CmdSetRasterizerDiscardEnableEXT);
    HK(CmdSetPrimitiveRestartEnable); HK(CmdSetPrimitiveRestartEnableEXT);
    HK(CmdSetLineWidth); HK(CmdSetLineStippleEXT); HK(CmdSetBlendConstants);
    HK(CmdSetColorWriteEnableEXT); HK(CmdSetDiscardRectangleEXT); HK(CmdSetDiscardRectangleEnableEXT); HK(CmdSetDiscardRectangleModeEXT);
    HK(CmdSetVertexInputEXT); HK(CmdSetSampleLocationsEXT); HK(CmdSetSampleLocationsEnableEXT);
    HK(CmdSetPatchControlPointsEXT);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    HK(CmdSetRasterizationSamplesEXT);
#endif
    HK(CmdSetFragmentShadingRateKHR);
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    HK(CmdSetRenderingAttachmentLocationsKHR); HK(CmdSetRenderingInputAttachmentIndicesKHR);
#endif
    HK(CmdBindVertexBuffers); HK(CmdBindVertexBuffers2); HK(CmdBindVertexBuffers2EXT);
    HK(CmdBindIndexBuffer);
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
    HK(CmdBindIndexBuffer2KHR);
#endif
    HK(CmdDraw); HK(CmdDrawIndexed); HK(CmdDrawIndirect); HK(CmdDrawIndexedIndirect);
    HK(CmdDrawIndirectCount); HK(CmdDrawIndirectCountKHR);
    HK(CmdDrawIndexedIndirectCount); HK(CmdDrawIndexedIndirectCountKHR);
    HK(CmdDrawMeshTasksEXT); HK(CmdDrawMeshTasksIndirectEXT); HK(CmdDrawMeshTasksIndirectCountEXT);
    HK(CmdBeginConditionalRenderingEXT); HK(CmdEndConditionalRenderingEXT);
    HK(CmdDispatch); HK(CmdDispatchIndirect);
    HK(CmdBeginRenderPass); HK(CmdBeginRenderPass2); HK(CmdBeginRenderPass2KHR);
    HK(CmdEndRenderPass); HK(CmdEndRenderPass2); HK(CmdEndRenderPass2KHR);
    HK(CmdNextSubpass); HK(CmdNextSubpass2); HK(CmdNextSubpass2KHR);
    HK(CmdBeginRendering); HK(CmdBeginRenderingKHR); HK(CmdEndRendering); HK(CmdEndRenderingKHR);
    HK(CmdCopyBuffer); HK(CmdCopyBuffer2); HK(CmdCopyBuffer2KHR);
    HK(CmdCopyBufferToImage); HK(CmdCopyBufferToImage2); HK(CmdCopyBufferToImage2KHR);
    HK(CmdCopyImageToBuffer); HK(CmdCopyImageToBuffer2); HK(CmdCopyImageToBuffer2KHR);
    HK(CmdFillBuffer); HK(CmdUpdateBuffer);
    HK(CmdClearAttachments); HK(CmdClearColorImage); HK(CmdClearDepthStencilImage);
    HK(CmdBlitImage); HK(CmdBlitImage2); HK(CmdBlitImage2KHR);
    HK(CmdCopyImage); HK(CmdCopyImage2); HK(CmdCopyImage2KHR);
    HK(CmdResolveImage); HK(CmdResolveImage2); HK(CmdResolveImage2KHR);
    HK(CmdPipelineBarrier); HK(CmdPipelineBarrier2); HK(CmdPipelineBarrier2KHR);
    HK(CmdWaitEvents); HK(CmdWaitEvents2); HK(CmdWaitEvents2KHR);
    HK(CmdPushDescriptorSetKHR); HK(CmdPushDescriptorSetWithTemplateKHR); HK(CmdExecuteCommands);

    HK(CmdResetQueryPool); HK(CmdBeginQuery); HK(CmdEndQuery);
    HK(CmdBeginQueryIndexedEXT); HK(CmdEndQueryIndexedEXT);
    HK(CmdCopyQueryPoolResults); HK(CmdWriteTimestamp); HK(CmdWriteTimestamp2); HK(CmdWriteTimestamp2KHR);

#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    HK(CreateAccelerationStructureKHR); HK(DestroyAccelerationStructureKHR);
    HK(GetAccelerationStructureDeviceAddressKHR);
    HK(CmdBuildAccelerationStructuresKHR); HK(CmdBuildAccelerationStructuresIndirectKHR);
    HK(CmdCopyAccelerationStructureKHR); HK(CmdWriteAccelerationStructuresPropertiesKHR);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    HK(CreateRayTracingPipelinesKHR); HK(GetRayTracingShaderGroupHandlesKHR);
    HK(CmdTraceRaysKHR); HK(CmdTraceRaysIndirectKHR);
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    HK(CmdTraceRaysIndirect2KHR);
#endif
    HK(CmdSetRayTracingPipelineStackSizeKHR);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    HK(CreateMicromapEXT); HK(DestroyMicromapEXT); HK(CmdBuildMicromapsEXT);
#endif
    #undef HK

    return dd->gdpa ? dd->gdpa(d, n) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL smcl_GetInstanceProcAddr(VkInstance i, const char* n) {
    if (!n) return nullptr;
    if (!strcmp(n, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)smcl_GetInstanceProcAddr;
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)smcl_GetDeviceProcAddr;
    if (!strcmp(n, "vkCreateInstance")) return (PFN_vkVoidFunction)hk_CreateInstance;
    if (!strcmp(n, "vkDestroyInstance")) return (PFN_vkVoidFunction)hk_DestroyInstance;
    if (!strcmp(n, "vkEnumeratePhysicalDevices")) return (PFN_vkVoidFunction)hk_EnumeratePhysicalDevices;
    if (!strcmp(n, "vkEnumeratePhysicalDeviceGroups")) return (PFN_vkVoidFunction)hk_EnumeratePhysicalDeviceGroups;
    if (!strcmp(n, "vkEnumeratePhysicalDeviceGroupsKHR")) return (PFN_vkVoidFunction)hk_EnumeratePhysicalDeviceGroupsKHR;
    if (!strcmp(n, "vkCreateDevice")) return (PFN_vkVoidFunction)hk_CreateDevice;
    if (!strcmp(n, "vkEnumerateDeviceExtensionProperties")) return (PFN_vkVoidFunction)hk_EnumerateDeviceExtensionProperties;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceQueueFamilyProperties;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties2")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceQueueFamilyProperties2;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties2KHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceQueueFamilyProperties2KHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceSupportKHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceSupportKHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceCapabilitiesKHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceCapabilities2KHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceCapabilities2KHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceFormatsKHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceFormatsKHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceFormats2KHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceFormats2KHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfacePresentModesKHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfacePresentModesKHR;
    if (want_headless_wsi_inst(nullptr)) {
        if (!strcmp(n, "vkGetPhysicalDeviceXlibPresentationSupportKHR") ||
            !strcmp(n, "vkGetPhysicalDeviceXcbPresentationSupportKHR"))
            return (PFN_vkVoidFunction)hk_GetPhysicalDevicePresentationSupportTrue;
    }
    if (!i) return nullptr;
    InstData* id = get_inst(i);
    return (id && id->gipa) ? id->gipa(i, n) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance i, const char* n) {
    return smcl_GetInstanceProcAddr(i, n);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d, const char* n) {
    return smcl_GetDeviceProcAddr(d, n);
}

VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVer) {
    if (!pVer || pVer->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
    if (pVer->loaderLayerInterfaceVersion >= 2) {
        pVer->loaderLayerInterfaceVersion = 2;
        pVer->pfnGetInstanceProcAddr = smcl_GetInstanceProcAddr;
        pVer->pfnGetDeviceProcAddr = smcl_GetDeviceProcAddr;
        pVer->pfnGetPhysicalDeviceProcAddr = nullptr;
    }
    return VK_SUCCESS;
}

} // extern "C"

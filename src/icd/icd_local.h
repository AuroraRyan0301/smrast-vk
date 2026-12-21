// icd_local.h — Internal declarations shared across split smrast_icd.cpp units
#pragma once

#include "smrast_icd_internal.h"
#include "smrast/backend_cb_filter.h"
#include "smrast/replay/alloc_policy.h"


#pragma GCC visibility push(hidden)

VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceProperties2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2* p);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceCooperativeMatrixPropertiesKHR( VkPhysicalDevice pd, uint32_t* pPropertyCount, VkCooperativeMatrixPropertiesKHR* pProperties);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceCooperativeMatrixPropertiesNV( VkPhysicalDevice pd, uint32_t* pPropertyCount, VkCooperativeMatrixPropertiesNV* pProperties);
void sm_sanitize_sparse_features(const SmPhysicalDevice* spd, VkPhysicalDeviceFeatures* f);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFeatures2(VkPhysicalDevice pd, VkPhysicalDeviceFeatures2* f);
bool is_stencil_format(VkFormat f);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceQueueFamilyProperties2( VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties2* pProps);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2* m);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties2* p);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceImageFormatProperties2( VkPhysicalDevice pd, const VkPhysicalDeviceImageFormatInfo2* info, VkImageFormatProperties2* p);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceSparseImageFormatProperties2( VkPhysicalDevice pd, const VkPhysicalDeviceSparseImageFormatInfo2* info, uint32_t* count, VkSparseImageFormatProperties2* props);
VKAPI_ATTR VkResult VKAPI_CALL sm_EnumeratePhysicalDeviceGroups( VkInstance instance, uint32_t* pCount, VkPhysicalDeviceGroupProperties* pProps);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalBufferProperties( VkPhysicalDevice pd, const VkPhysicalDeviceExternalBufferInfo* info, VkExternalBufferProperties* p);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalFenceProperties( VkPhysicalDevice pd, const VkPhysicalDeviceExternalFenceInfo* info, VkExternalFenceProperties* p);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceExternalSemaphoreProperties( VkPhysicalDevice pd, const VkPhysicalDeviceExternalSemaphoreInfo* info, VkExternalSemaphoreProperties* p);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceToolProperties( VkPhysicalDevice, uint32_t* pCount, VkPhysicalDeviceToolProperties*);
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue);
VKAPI_ATTR void VKAPI_CALL sm_GetBufferMemoryRequirements(VkDevice d, VkBuffer b, VkMemoryRequirements* mr);
VKAPI_ATTR VkResult VKAPI_CALL sm_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o);
VKAPI_ATTR void VKAPI_CALL sm_DestroyImage(VkDevice d, VkImage i, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL sm_GetImageMemoryRequirements(VkDevice d, VkImage i, VkMemoryRequirements* mr);
VKAPI_ATTR VkResult VKAPI_CALL sm_BindImageMemory(VkDevice d, VkImage i, VkDeviceMemory m, VkDeviceSize o);
VKAPI_ATTR void VKAPI_CALL sm_GetBufferMemoryRequirements2(VkDevice d, const VkBufferMemoryRequirementsInfo2* info, VkMemoryRequirements2* mr);
VKAPI_ATTR void VKAPI_CALL sm_GetImageMemoryRequirements2(VkDevice d, const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* mr);
VKAPI_ATTR VkResult VKAPI_CALL sm_BindBufferMemory2(VkDevice d, uint32_t count, const VkBindBufferMemoryInfo* infos);
VKAPI_ATTR VkResult VKAPI_CALL sm_BindImageMemory2(VkDevice d, uint32_t count, const VkBindImageMemoryInfo* infos);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetLineStippleEXT(VkCommandBuffer cb, uint32_t factor, uint16_t pattern);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBias2EXT(VkCommandBuffer cb, const VkDepthBiasInfoEXT* info);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetColorWriteEnableEXT(VkCommandBuffer cb, uint32_t count, const VkBool32* enables);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleEXT(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkRect2D* rects);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleEnableEXT(VkCommandBuffer cb, VkBool32 enable);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDiscardRectangleModeEXT(VkCommandBuffer cb, VkDiscardRectangleModeEXT mode);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetVertexInputEXT( VkCommandBuffer cb, uint32_t bindingCount, const VkVertexInputBindingDescription2EXT* pBindings, uint32_t attrCount, const VkVertexInputAttributeDescription2EXT* pAttrs);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMultisamplePropertiesEXT( VkPhysicalDevice, VkSampleCountFlagBits samples, VkMultisamplePropertiesEXT* props);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetSampleLocationsEXT( VkCommandBuffer cb, const VkSampleLocationsInfoEXT* info);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetSampleLocationsEnableEXT(VkCommandBuffer cb, VkBool32 enable);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceFragmentShadingRatesKHR( VkPhysicalDevice, uint32_t* pCount, VkPhysicalDeviceFragmentShadingRateKHR* pRates);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetFragmentShadingRateKHR( VkCommandBuffer cb, const VkExtent2D* pFragmentSize, const VkFragmentShadingRateCombinerOpKHR combinerOps[2]);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetRenderingAttachmentLocationsKHR( VkCommandBuffer cb, const VkRenderingAttachmentLocationInfoKHR* info);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetRenderingInputAttachmentIndicesKHR( VkCommandBuffer cb, const VkRenderingInputAttachmentIndexInfoKHR* info);
VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorSetLayoutSupport( VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, VkDescriptorSetLayoutSupport* sup);
VKAPI_ATTR void VKAPI_CALL sm_TrimCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolTrimFlags f);
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceGroupPeerMemoryFeatures( VkDevice, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags* f);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDeviceMask(VkCommandBuffer, uint32_t);
VKAPI_ATTR void VKAPI_CALL sm_CmdDispatchBase(VkCommandBuffer cb, uint32_t, uint32_t, uint32_t, uint32_t x, uint32_t y, uint32_t z);
VKAPI_ATTR uint64_t VKAPI_CALL sm_GetBufferOpaqueCaptureAddress(VkDevice d, const VkBufferDeviceAddressInfo* info);
VKAPI_ATTR uint64_t VKAPI_CALL sm_GetDeviceMemoryOpaqueCaptureAddress(VkDevice d, const VkDeviceMemoryOpaqueCaptureAddressInfo* info);
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageSparseMemoryRequirements( VkDevice d, const VkDeviceImageMemoryRequirements* info, uint32_t* count, VkSparseImageMemoryRequirements2* reqs);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePrivateDataSlot(VkDevice, const VkPrivateDataSlotCreateInfo*, const VkAllocationCallbacks*, VkPrivateDataSlot* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroyPrivateDataSlot(VkDevice, VkPrivateDataSlot s, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_SetPrivateData(VkDevice, VkObjectType, uint64_t obj, VkPrivateDataSlot s, uint64_t data);
VKAPI_ATTR void VKAPI_CALL sm_GetPrivateData(VkDevice, VkObjectType, uint64_t obj, VkPrivateDataSlot s, uint64_t* out);
VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSet2KHR(VkCommandBuffer cb, const VkPushDescriptorSetInfoKHR* info);
VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetWithTemplate2KHR(VkCommandBuffer cb, const VkPushDescriptorSetWithTemplateInfoKHR* info);


VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceExtensionProperties( const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps);
VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceVersion(uint32_t* pApiVersion);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateInstance( const VkInstanceCreateInfo* pCreateInfo, const VkAllocationCallbacks*, VkInstance* pInstance);
VKAPI_ATTR void VKAPI_CALL sm_DestroyInstance(VkInstance instance, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_EnumeratePhysicalDevices( VkInstance instance, uint32_t* pCount, VkPhysicalDevice* pDevices);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceProperties(VkPhysicalDevice pd, VkPhysicalDeviceProperties* p);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFeatures(VkPhysicalDevice pd, VkPhysicalDeviceFeatures* f);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceQueueFamilyProperties( VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties* pProps);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties* m);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceFormatProperties(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties* p);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceImageFormatProperties( VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* p);
VKAPI_ATTR void VKAPI_CALL sm_GetPhysicalDeviceSparseImageFormatProperties( VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkSampleCountFlagBits samples, VkImageUsageFlags usage, VkImageTiling tiling, uint32_t* count, VkSparseImageFormatProperties* props);
VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateInstanceLayerProperties(uint32_t* pCount, VkLayerProperties*);
VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateDeviceLayerProperties(VkPhysicalDevice, uint32_t* pCount, VkLayerProperties*);
VKAPI_ATTR VkResult VKAPI_CALL sm_EnumerateDeviceExtensionProperties( VkPhysicalDevice pd, const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps);
void sm_install_backend_cb_filter(SmDevice* dev);
void sm_uninstall_backend_cb_filter(SmDevice* dev);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDevice( VkPhysicalDevice pd, const VkDeviceCreateInfo* pCreateInfo, const VkAllocationCallbacks*, VkDevice* pDevice);
VKAPI_ATTR void VKAPI_CALL sm_DestroyDevice(VkDevice device, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_DeviceWaitIdle(VkDevice device);
VKAPI_ATTR VkResult VKAPI_CALL sm_QueueWaitIdle(VkQueue queue);
VKAPI_ATTR VkResult VKAPI_CALL sm_QueueSubmit( VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence);
VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks* c, VkDeviceMemory* m);
VKAPI_ATTR void VKAPI_CALL sm_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL sm_MapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize o, VkDeviceSize s, VkMemoryMapFlags f, void** p);
VKAPI_ATTR void VKAPI_CALL sm_UnmapMemory(VkDevice d, VkDeviceMemory m);
VKAPI_ATTR VkResult VKAPI_CALL sm_FlushMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange* r);
VKAPI_ATTR VkResult VKAPI_CALL sm_InvalidateMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange* r);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateBuffer(VkDevice d, const VkBufferCreateInfo* ci, const VkAllocationCallbacks*, VkBuffer* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateImage(VkDevice d, const VkImageCreateInfo* ci, const VkAllocationCallbacks*, VkImage* out);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateImageView(VkDevice d, const VkImageViewCreateInfo* ci, const VkAllocationCallbacks*, VkImageView* out);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateXcbSurfaceKHR(VkInstance, const VkXcbSurfaceCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSurfaceKHR* out);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateXlibSurfaceKHR(VkInstance, const VkXlibSurfaceCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSurfaceKHR* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroySurfaceKHR(VkInstance, VkSurfaceKHR s, const VkAllocationCallbacks*);
VKAPI_ATTR VkBool32 VKAPI_CALL sm_GetPhysicalDeviceXcbPresentationSupportKHR(VkPhysicalDevice, uint32_t, xcb_connection_t*, xcb_visualid_t);
VKAPI_ATTR VkBool32 VKAPI_CALL sm_GetPhysicalDeviceXlibPresentationSupportKHR(VkPhysicalDevice, uint32_t, Display*, VisualID);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32* sup);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR s, VkSurfaceCapabilitiesKHR* cap);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* fmts);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkPresentModeKHR* modes);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSwapchainKHR(VkDevice d, const VkSwapchainCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSwapchainKHR* out);
VKAPI_ATTR void VKAPI_CALL sm_DestroySwapchainKHR(VkDevice d, VkSwapchainKHR s, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetSwapchainImagesKHR(VkDevice, VkSwapchainKHR s, uint32_t* count, VkImage* imgs);
VKAPI_ATTR VkResult VKAPI_CALL sm_AcquireNextImageKHR( VkDevice d, VkSwapchainKHR s, uint64_t, VkSemaphore sem, VkFence fence, uint32_t* idx);
VKAPI_ATTR VkResult VKAPI_CALL sm_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pi);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceCapabilities2KHR( VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* info, VkSurfaceCapabilities2KHR* caps);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPhysicalDeviceSurfaceFormats2KHR( VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* info, uint32_t* count, VkSurfaceFormat2KHR* fmts);
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceQueue2(VkDevice d, const VkDeviceQueueInfo2* info, VkQueue* q);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetLineWidth(VkCommandBuffer cb, float w);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBias(VkCommandBuffer cb, float c, float cl, float sl);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetBlendConstants(VkCommandBuffer cb, const float c[4]);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBounds(VkCommandBuffer cb, float minB, float maxB);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilCompareMask(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t cmpMask);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilWriteMask(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t wMask);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilReference(VkCommandBuffer cb, VkStencilFaceFlags mask, uint32_t ref);
VKAPI_ATTR VkResult VKAPI_CALL sm_AcquireNextImage2KHR(VkDevice d, const VkAcquireNextImageInfoKHR* info, uint32_t* idx);

void sm_cb_filter_print_summary(bool force);
#pragma GCC visibility pop

#ifdef VK_EXT_descriptor_buffer
bool sm_init_desc_buf_engine(SmDevice* dev);
void sm_destroy_desc_buf_engine(SmDevice* dev);
bool sm_bind_gfx_db_stage(
    SmDevice* dev, SmCommandBuffer* scb, VkPipelineLayout layout, uint32_t sm_set_index,
    int stage_kind, const VkBuffer* bufs, uint32_t buf_count,
    int dyn_binding, uint32_t dyn_off, uint32_t dyn_range,
    VkImageView fs_sview, uint32_t eff_app_set_mask);
void sm_restore_comp_db_state(SmDevice* dev, SmCommandBuffer* scb);
VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorSetLayoutSizeEXT(VkDevice d, VkDescriptorSetLayout layout, VkDeviceSize* pLayoutSizeInBytes);
VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorSetLayoutBindingOffsetEXT(VkDevice d, VkDescriptorSetLayout layout, uint32_t binding, VkDeviceSize* pOffset);
VKAPI_ATTR void VKAPI_CALL sm_GetDescriptorEXT(VkDevice d, const VkDescriptorGetInfoEXT* pDescriptorInfo, size_t dataSize, void* pDescriptor);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorBuffersEXT(VkCommandBuffer cb, uint32_t bufferCount, const VkDescriptorBufferBindingInfoEXT* pBindingInfos);
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDescriptorBufferOffsetsEXT(VkCommandBuffer cb, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t firstSet, uint32_t setCount, const uint32_t* pBufferIndices, const VkDeviceSize* pOffsets);
VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorBufferEmbeddedSamplersEXT(VkCommandBuffer cb, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t set);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetBufferOpaqueCaptureDescriptorDataEXT(VkDevice d, const VkBufferCaptureDescriptorDataInfoEXT* pInfo, void* pData);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetImageOpaqueCaptureDescriptorDataEXT(VkDevice d, const VkImageCaptureDescriptorDataInfoEXT* pInfo, void* pData);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetImageViewOpaqueCaptureDescriptorDataEXT(VkDevice d, const VkImageViewCaptureDescriptorDataInfoEXT* pInfo, void* pData);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetSamplerOpaqueCaptureDescriptorDataEXT(VkDevice d, const VkSamplerCaptureDescriptorDataInfoEXT* pInfo, void* pData);
#endif

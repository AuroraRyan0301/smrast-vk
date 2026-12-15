// cmdbuf_local.h — Internal helpers shared across src/icd/cmdbuf_*.cpp
#pragma once

#include "smrast_cmdbuf_internal.h"

struct SmI2AJob {
    SmImage*      img = nullptr;
    VkImageLayout cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t      mip = 0u;
    uint32_t      layer = 0u;
};

bool sm_cross_rp_enabled(const SmCommandBuffer* scb);
void sm_flush_deferred_bar_end_cb(SmCommandBuffer* scb);
void sm_resolve_msaa4_buf(SmCommandBuffer* scb, SmImage* si, SmImage* di,
                          uint32_t smip, uint32_t dmip,
                          int32_t sx0, int32_t sy0, int32_t sx1, int32_t sy1,
                          int32_t dx0, int32_t dy0, int32_t dx1, int32_t dy1);
void sm_sync_images_to_attach_batch(SmCommandBuffer* scb, const SmI2AJob* jobs, uint32_t count);
bool sm_has_pending_sync(SmCommandBuffer* scb, SmImage* img, uint32_t mip, uint32_t lay, bool check_stencil = false);

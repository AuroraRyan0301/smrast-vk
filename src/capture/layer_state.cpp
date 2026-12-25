// Part of VkLayer_SMRAST_calllog (layer_state)
#include "layer_internal.h"

#pragma GCC visibility push(hidden)
namespace smrast::capture::layer {

std::shared_mutex g_tbl_mtx;
std::unordered_map<void*, InstData*> g_inst_map;
std::unordered_map<void*, DevData*> g_dev_map;
std::atomic<void*> g_fast_dev_key{nullptr};
std::atomic<DevData*> g_fast_dev_ptr{nullptr};
PfnVclockOnPresent g_vclock_on_present = nullptr;
std::once_flag g_vclock_resolve_once;

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if (bits & (1u << i)) return i;
    return 0u;
}

// =============================================================================
// Live Frame Verification Readback (writes <dir>/live_frames/live_fXXXXXX.ppm)
// =============================================================================
static void live_writer_thread_fn(DevData* dd) {
    std::vector<uint8_t> rgb_scratch;
    std::vector<float> depth_scratch;
    for (;;) {
        uint32_t sidx = 0u;
        VkFence fence = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        bool coherent = true;
        const uint8_t* ptr = nullptr;
        uint32_t w = 0u, h = 0u;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        std::string path;
        uint32_t depth_w = 0u, depth_h = 0u;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        VkDeviceSize depth_offset = 0ull;
        float depth_clear_z = 0.0f;
        bool depth_has_clear = false;
        std::string depth_path;
        {
            std::unique_lock<std::mutex> lk(dd->live_mtx);
            dd->live_cv.wait(lk, [&]() { return dd->live_writer_stop || !dd->live_write_q.empty(); });
            if (dd->live_write_q.empty() && dd->live_writer_stop) break;
            sidx = dd->live_write_q.front();
            dd->live_write_q.pop_front();
            auto& sl = dd->live_slots[sidx];
            fence = sl.fence;
            mem = sl.mem;
            coherent = sl.coherent;
            ptr = sl.ptr;
            w = sl.w;
            h = sl.h;
            fmt = sl.fmt;
            path = sl.path;
            depth_w = sl.depth_w;
            depth_h = sl.depth_h;
            depth_fmt = sl.depth_fmt;
            depth_offset = sl.depth_offset;
            depth_clear_z = sl.depth_clear_z;
            depth_has_clear = sl.depth_has_clear;
            depth_path = sl.depth_path;
        }
        VkResult wr = VK_SUCCESS;
        const bool has_rgb = (w > 0u && h > 0u && !path.empty());
        const bool has_depth = (depth_w > 0u && depth_h > 0u && !depth_path.empty());
        if (fence && ptr && (has_rgb || has_depth)) {
            wr = dd->WaitForFences(dd->device, 1u, &fence, VK_TRUE, 5000000000ULL);
            if (wr == VK_SUCCESS) {
                if (!coherent && mem && dd->InvalidateMappedMemoryRanges) {
                    VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, 0u, VK_WHOLE_SIZE};
                    (void)dd->InvalidateMappedMemoryRanges(dd->device, 1u, &mr);
                }
                if (has_rgb) {
                    smrast::capture::convert_live_pixels_to_rgb24(ptr, w, h, fmt, rgb_scratch);
                    smrast::capture::write_live_ppm_atomic(path, w, h, rgb_scratch.data());
                }
                if (!depth_path.empty()) {
                    smrast::capture::SmzHeader hdr{};
                    std::memcpy(hdr.magic, "SMZ1", 4);
                    if (has_depth) {
                        uint32_t out_w = 0u, out_h = 0u;
                        smrast::capture::convert_depth_to_f32_nearest(
                            ptr + depth_offset, depth_w, depth_h, depth_fmt,
                            depth_scratch, out_w, out_h);
                        hdr.width = out_w;
                        hdr.height = out_h;
                        hdr.src_width = depth_w;
                        hdr.src_height = depth_h;
                        hdr.vk_format = static_cast<uint32_t>(depth_fmt);
                        hdr.flags = smrast::capture::make_smz_flags(depth_has_clear, depth_clear_z);
                        hdr.clear_z = depth_clear_z;
                        smrast::capture::write_live_smz_atomic(depth_path, hdr, depth_scratch.data());
                    } else {
                        smrast::capture::write_live_smz_atomic(depth_path, hdr, nullptr);
                    }
                }
            } else {
                fprintf(stderr, "[SmCallLog-Layer] WARN: async live_dump WaitForFences failed/timed out (r=%d) for %s; poisoning slot %u\n",
                        (int)wr, !path.empty() ? path.c_str() : depth_path.c_str(), sidx);
            }
        }
        {
            std::lock_guard<std::mutex> lk(dd->live_mtx);
            smrast::capture::finish_live_dump_slot_wait(dd->live_slots[sidx].state, wr);
            dd->live_inflight_cnt.fetch_sub(1u, std::memory_order_release);
        }
        dd->live_cv.notify_all();
    }
}

void drain_live_dumps(DevData* dd) {
    if (!dd) return;
    std::unique_lock<std::mutex> lk(dd->live_mtx);
    dd->live_cv.wait(lk, [&]() {
        smrast::capture::LiveDumpSlotBookkeeping st[smrast::capture::kLiveDumpSlotCount];
        for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) st[i] = dd->live_slots[i].state;
        return smrast::capture::live_dump_ring_drained(st, dd->live_write_q.empty());
    });
}

void stop_and_destroy_live_dumps(DevData* dd, VkDevice d) {
    if (!dd) return;
    std::thread joiner;
    {
        std::lock_guard<std::mutex> lk(dd->live_mtx);
        dd->live_writer_stop = true;
        if (dd->live_writer_started && dd->live_writer_thread.joinable()) {
            joiner = std::move(dd->live_writer_thread);
            dd->live_writer_started = false;
        }
    }
    dd->live_cv.notify_all();
    if (joiner.joinable()) joiner.join();
    std::lock_guard<std::mutex> lk(dd->live_mtx);
    bool any_active_or_poisoned = false;
    for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) {
        if (dd->live_slots[i].state.in_flight || dd->live_slots[i].state.poisoned) {
            any_active_or_poisoned = true;
            break;
        }
    }
    dd->zsnap_mid_active.store(false, std::memory_order_release);
    bool has_zsnap_mid = false;
    {
        std::lock_guard<std::mutex> zlk(dd->zsnap_mid_mtx);
        has_zsnap_mid = (dd->zsnap_mid_buf != VK_NULL_HANDLE || dd->zsnap_mid_mem != VK_NULL_HANDLE);
    }
    if ((any_active_or_poisoned || has_zsnap_mid) && dd->DeviceWaitIdle) {
        dd->DeviceWaitIdle(d);
    }
    for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) {
        auto& sl = dd->live_slots[i];
        if (sl.ptr && sl.mem) { dd->UnmapMemory(d, sl.mem); sl.ptr = nullptr; }
        if (sl.buf) { dd->DestroyBuffer(d, sl.buf, nullptr); sl.buf = VK_NULL_HANDLE; }
        if (sl.mem) { dd->FreeMemory(d, sl.mem, nullptr); sl.mem = VK_NULL_HANDLE; }
        if (sl.fence) { dd->DestroyFence(d, sl.fence, nullptr); sl.fence = VK_NULL_HANDLE; }
        if (sl.done_sem) { dd->DestroySemaphore(d, sl.done_sem, nullptr); sl.done_sem = VK_NULL_HANDLE; }
        sl.cb = VK_NULL_HANDLE;
        sl.cap = 0;
        sl.state = {};
    }
    if (dd->live_pool) { dd->DestroyCommandPool(d, dd->live_pool, nullptr); dd->live_pool = VK_NULL_HANDLE; }
    dd->live_pool_qfam = UINT32_MAX;
    {
        std::lock_guard<std::mutex> zlk(dd->zsnap_mid_mtx);
        if (dd->zsnap_mid_buf) { dd->DestroyBuffer(d, dd->zsnap_mid_buf, nullptr); dd->zsnap_mid_buf = VK_NULL_HANDLE; }
        if (dd->zsnap_mid_mem) { dd->FreeMemory(d, dd->zsnap_mid_mem, nullptr); dd->zsnap_mid_mem = VK_NULL_HANDLE; }
        dd->zsnap_recent_target_cnt = 0u;
    }
}

bool ensure_zsnap_mid_buf(DevData* dd) {
    if (!dd || !dd->CreateBuffer || !dd->GetBufferMemoryRequirements ||
        !dd->AllocateMemory || !dd->BindBufferMemory) {
        return false;
    }
    std::lock_guard<std::mutex> zlk(dd->zsnap_mid_mtx);
    if (dd->zsnap_mid_buf != VK_NULL_HANDLE) return true;
    if (dd->zsnap_mid_alloc_failed) return false;
    VkBufferCreateInfo bci{
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0,
        DevData::kZsnapMidBufSize,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr
    };
    VkBuffer buf = VK_NULL_HANDLE;
    if (dd->CreateBuffer(dd->device, &bci, nullptr, &buf) != VK_SUCCESS || !buf) {
        dd->zsnap_mid_alloc_failed = true;
        return false;
    }
    VkMemoryRequirements mr{};
    dd->GetBufferMemoryRequirements(dd->device, buf, &mr);
    uint32_t mti = find_mem_type(dd->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (dd->AllocateMemory(dd->device, &mai, nullptr, &mem) != VK_SUCCESS || !mem) {
        dd->DestroyBuffer(dd->device, buf, nullptr);
        dd->zsnap_mid_alloc_failed = true;
        return false;
    }
    if (dd->BindBufferMemory(dd->device, buf, mem, 0) != VK_SUCCESS) {
        dd->FreeMemory(dd->device, mem, nullptr);
        dd->DestroyBuffer(dd->device, buf, nullptr);
        dd->zsnap_mid_alloc_failed = true;
        return false;
    }
    dd->zsnap_mid_buf = buf;
    dd->zsnap_mid_mem = mem;
    return true;
}

bool enqueue_live_frame_dump(DevData* dd, VkQueue q, VkImage img, uint32_t w, uint32_t h,
                                    VkFormat fmt, const std::string& path,
                                    uint32_t wait_cnt, const VkSemaphore* wait_sems,
                                    VkSemaphore* out_done_sem,
                                    const smrast::capture::MainDepthSnapInfo* depth_info,
                                    const std::string& depth_path,
                                    bool depth_from_mid_buf) {
    if (!dd || !out_done_sem) return false;
    *out_done_sem = VK_NULL_HANDLE;
    const bool copy_rgb = (img != VK_NULL_HANDLE && w > 0u && h > 0u && !path.empty());
    VkBuffer mid_src_buf = VK_NULL_HANDLE;
    if (depth_from_mid_buf) {
        std::lock_guard<std::mutex> zlk(dd->zsnap_mid_mtx);
        mid_src_buf = dd->zsnap_mid_buf;
    }
    const uint32_t depth_bpp = depth_info
        ? smrast::capture::depth_format_bytes_per_pixel(depth_info->fmt) : 0u;
    const VkDeviceSize depth_req_bytes = (depth_info && depth_bpp > 0u)
        ? (static_cast<VkDeviceSize>(depth_info->w) * static_cast<VkDeviceSize>(depth_info->h) * depth_bpp)
        : 0ull;
    const bool use_mid_copy = depth_from_mid_buf && mid_src_buf != VK_NULL_HANDLE &&
                              dd->CmdCopyBuffer != nullptr &&
                              depth_req_bytes > 0ull && depth_req_bytes <= DevData::kZsnapMidBufSize;
    const bool copy_depth = (depth_info != nullptr &&
                             depth_info->w > 0u && depth_info->h > 0u &&
                             depth_bpp > 0u && !depth_path.empty() &&
                             (use_mid_copy || depth_info->img != VK_NULL_HANDLE));
    if (!copy_rgb && !copy_depth) return false;

    uint32_t qf = dd->graphics_qfam;
    {
        std::lock_guard<std::mutex> rlk(dd->res_mtx);
        auto qit = dd->queue_fam.find(q);
        if (qit != dd->queue_fam.end()) qf = qit->second;
    }
    std::unique_lock<std::mutex> lk(dd->live_mtx);
    const uint32_t bpp = (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
    const VkDeviceSize rgb_bytes = copy_rgb ? (static_cast<VkDeviceSize>(w) * static_cast<VkDeviceSize>(h) * bpp) : 0ull;
    const VkDeviceSize depth_offset = (rgb_bytes + 15ull) & ~15ull;
    const VkDeviceSize depth_bytes = copy_depth
        ? (static_cast<VkDeviceSize>(depth_info->w) * static_cast<VkDeviceSize>(depth_info->h) * depth_bpp) : 0ull;
    const VkDeviceSize bytes = copy_depth ? (depth_offset + depth_bytes) : rgb_bytes;
    if (!dd->live_pool) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf};
        VkCommandPool pool = VK_NULL_HANDLE;
        if (dd->CreateCommandPool(dd->device, &cpci, nullptr, &pool) != VK_SUCCESS) return false;
        VkCommandBuffer cbs[smrast::capture::kLiveDumpSlotCount] = {};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, smrast::capture::kLiveDumpSlotCount};
        if (dd->AllocateCommandBuffers(dd->device, &cbai, cbs) != VK_SUCCESS) {
            dd->DestroyCommandPool(dd->device, pool, nullptr);
            return false;
        }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
        bool init_ok = true;
        for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) {
            dd->live_slots[i].cb = cbs[i];
            if (dd->CreateFence(dd->device, &fci, nullptr, &dd->live_slots[i].fence) != VK_SUCCESS ||
                dd->CreateSemaphore(dd->device, &sci, nullptr, &dd->live_slots[i].done_sem) != VK_SUCCESS) {
                init_ok = false;
                break;
            }
        }
        if (!init_ok) {
            for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) {
                if (dd->live_slots[i].fence) { dd->DestroyFence(dd->device, dd->live_slots[i].fence, nullptr); dd->live_slots[i].fence = VK_NULL_HANDLE; }
                if (dd->live_slots[i].done_sem) { dd->DestroySemaphore(dd->device, dd->live_slots[i].done_sem, nullptr); dd->live_slots[i].done_sem = VK_NULL_HANDLE; }
                dd->live_slots[i].cb = VK_NULL_HANDLE;
            }
            dd->DestroyCommandPool(dd->device, pool, nullptr);
            return false;
        }
        dd->live_pool = pool;
        dd->live_pool_qfam = qf;
        dd->live_writer_stop = false;
        dd->live_writer_thread = std::thread(live_writer_thread_fn, dd);
        dd->live_writer_started = true;
    } else if (dd->live_pool_qfam != qf) {
        return false;
    }

    uint32_t sidx = 0u;
    for (;;) {
        smrast::capture::LiveDumpSlotBookkeeping st[smrast::capture::kLiveDumpSlotCount];
        for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) st[i] = dd->live_slots[i].state;
        if (!smrast::capture::pick_live_dump_slot(st, dd->live_next_slot, sidx)) return false;
        if (!dd->live_slots[sidx].state.in_flight) break;
        dd->live_cv.wait(lk, [&]() {
            return !dd->live_slots[sidx].state.in_flight || dd->live_slots[sidx].state.poisoned;
        });
    }
    auto& sl = dd->live_slots[sidx];

    if (sl.cap < bytes) {
        if (sl.ptr && sl.mem) { dd->UnmapMemory(dd->device, sl.mem); sl.ptr = nullptr; }
        if (sl.buf) { dd->DestroyBuffer(dd->device, sl.buf, nullptr); sl.buf = VK_NULL_HANDLE; }
        if (sl.mem) { dd->FreeMemory(dd->device, sl.mem, nullptr); sl.mem = VK_NULL_HANDLE; }
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (dd->CreateBuffer(dd->device, &bci, nullptr, &sl.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        dd->GetBufferMemoryRequirements(dd->device, sl.buf, &mr);
        constexpr VkMemoryPropertyFlags kWantCachedCoh =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        constexpr VkMemoryPropertyFlags kWantCoh =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        constexpr VkMemoryPropertyFlags kWantCached =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        uint32_t mti = find_mem_type(dd->mem_props, mr.memoryTypeBits, kWantCachedCoh);
        if ((dd->mem_props.memoryTypes[mti].propertyFlags & kWantCoh) != kWantCoh) {
            mti = find_mem_type(dd->mem_props, mr.memoryTypeBits, kWantCoh);
        }
        if ((dd->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
            mti = find_mem_type(dd->mem_props, mr.memoryTypeBits, kWantCached);
        }
        if ((dd->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
            mti = find_mem_type(dd->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        }
        if ((dd->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
        if (dd->AllocateMemory(dd->device, &mai, nullptr, &sl.mem) != VK_SUCCESS) return false;
        if (dd->BindBufferMemory(dd->device, sl.buf, sl.mem, 0) != VK_SUCCESS) return false;
        void* mp = nullptr;
        if (dd->MapMemory(dd->device, sl.mem, 0, VK_WHOLE_SIZE, 0, &mp) != VK_SUCCESS || !mp) return false;
        sl.ptr = reinterpret_cast<uint8_t*>(mp);
        sl.coherent = (dd->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;
        sl.cap = bytes;
    }

    dd->ResetCommandBuffer(sl.cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    dd->BeginCommandBuffer(sl.cb, &bi);

    VkBufferMemoryBarrier pre_buf_bars[1]{};
    uint32_t pre_buf_cnt = 0u;
    VkImageMemoryBarrier pre_bars[2]{};
    uint32_t pre_cnt = 0u;
    if (copy_rgb) {
        pre_bars[pre_cnt++] = {
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img,
            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
        };
    }
    if (copy_depth) {
        if (use_mid_copy) {
            pre_buf_bars[pre_buf_cnt++] = {
                VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                mid_src_buf, 0u, depth_bytes
            };
        } else {
            pre_bars[pre_cnt++] = {
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                depth_info->depth_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, depth_info->img,
                {depth_info->barrier_aspect, 0, 1, 0, 1}
            };
        }
    }
    dd->CmdPipelineBarrier(sl.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, nullptr, pre_buf_cnt, pre_buf_cnt ? pre_buf_bars : nullptr,
                           pre_cnt, pre_cnt ? pre_bars : nullptr);

    if (copy_rgb) {
        VkBufferImageCopy reg{};
        reg.bufferOffset = 0u;
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {w, h, 1};
        dd->CmdCopyImageToBuffer(sl.cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sl.buf, 1, &reg);
    }
    if (copy_depth) {
        if (use_mid_copy) {
            VkBufferCopy bc{0u, depth_offset, depth_bytes};
            dd->CmdCopyBuffer(sl.cb, mid_src_buf, sl.buf, 1u, &bc);
        } else {
            VkBufferImageCopy dreg{};
            dreg.bufferOffset = depth_offset;
            dreg.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            dreg.imageExtent = {depth_info->w, depth_info->h, 1};
            dd->CmdCopyImageToBuffer(sl.cb, depth_info->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sl.buf, 1, &dreg);
        }
    }

    VkBufferMemoryBarrier post_buf_bars[2]{};
    uint32_t post_buf_cnt = 0u;
    post_buf_bars[post_buf_cnt++] = {
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, sl.buf, 0u, VK_WHOLE_SIZE
    };
    VkImageMemoryBarrier post_bars[2]{};
    uint32_t post_cnt = 0u;
    if (copy_rgb) {
        post_bars[post_cnt++] = {
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img,
            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
        };
    }
    if (copy_depth) {
        if (use_mid_copy) {
            post_buf_bars[post_buf_cnt++] = {
                VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                mid_src_buf, 0u, depth_bytes
            };
        } else {
            post_bars[post_cnt++] = {
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depth_info->depth_layout,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, depth_info->img,
                {depth_info->barrier_aspect, 0, 1, 0, 1}
            };
        }
    }
    dd->CmdPipelineBarrier(sl.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0, 0, nullptr, post_buf_cnt, post_buf_bars,
                           post_cnt, post_cnt ? post_bars : nullptr);
    dd->EndCommandBuffer(sl.cb);
    dd->ResetFences(dd->device, 1u, &sl.fence);

    VkPipelineStageFlags wstages_stack[8];
    std::vector<VkPipelineStageFlags> wstages_heap;
    const VkPipelineStageFlags* wstages_ptr = nullptr;
    if (wait_cnt > 0u && wait_sems) {
        if (wait_cnt <= 8u) {
            for (uint32_t i = 0; i < wait_cnt; ++i) wstages_stack[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            wstages_ptr = wstages_stack;
        } else {
            wstages_heap.assign(wait_cnt, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            wstages_ptr = wstages_heap.data();
        }
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                    (wait_sems ? wait_cnt : 0u), wait_sems, wstages_ptr,
                    1u, &sl.cb, 1u, &sl.done_sem};
    VkResult sub_r = VK_SUCCESS;
    {
        std::unique_lock<std::mutex> hlk(dd->headless_q_mtx, std::defer_lock);
        if (dd->headless_wsi) hlk.lock();
        sub_r = dd->QueueSubmit(q, 1u, &si, sl.fence);
    }
    if (sub_r != VK_SUCCESS) return false;

    sl.w = copy_rgb ? w : 0u;
    sl.h = copy_rgb ? h : 0u;
    sl.fmt = copy_rgb ? fmt : VK_FORMAT_UNDEFINED;
    sl.path = copy_rgb ? path : std::string{};
    sl.depth_w = copy_depth ? depth_info->w : 0u;
    sl.depth_h = copy_depth ? depth_info->h : 0u;
    sl.depth_fmt = copy_depth ? depth_info->fmt : VK_FORMAT_UNDEFINED;
    sl.depth_offset = copy_depth ? depth_offset : 0ull;
    sl.depth_clear_z = copy_depth ? depth_info->clear_z : 0.0f;
    sl.depth_has_clear = copy_depth ? depth_info->has_clear : false;
    sl.depth_path = depth_path;
    sl.state.in_flight = true;
    dd->live_inflight_cnt.fetch_add(1u, std::memory_order_release);
    dd->live_write_q.push_back(sidx);
    dd->live_next_slot = (sidx + 1u) % smrast::capture::kLiveDumpSlotCount;
    *out_done_sem = sl.done_sem;
    lk.unlock();
    dd->live_cv.notify_one();
    if (dd->live_dump_sync) {
        drain_live_dumps(dd);
    }
    return true;
}

} // namespace smrast::capture::layer
#pragma GCC visibility pop

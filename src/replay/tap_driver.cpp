// Part of libsmrast_replay (tap_driver)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

std::shared_ptr<void> VkReplayEngine::acquire_staging_slot_guard(uint32_t slot) {
    if (slot >= kTapStagingSlots) return {};
    {
        std::lock_guard<std::mutex> lk(tap_slot_mtx_);
        staging_refs[slot]++;
    }
    return std::shared_ptr<void>(static_cast<void*>(this), [this, slot](void*) {
        bool zero = false;
        {
            std::lock_guard<std::mutex> lk(tap_slot_mtx_);
            if (staging_refs[slot] > 0u) --staging_refs[slot];
            zero = (staging_refs[slot] == 0u);
        }
        if (zero) tap_slot_cv_.notify_all();
    });
}

void VkReplayEngine::wait_staging_slot_cpu_idle(uint32_t slot) {
    if (slot >= kTapStagingSlots) return;
    std::unique_lock<std::mutex> lk(tap_slot_mtx_);
    tap_slot_cv_.wait(lk, [&]() { return staging_refs[slot] == 0u; });
}

bool VkReplayEngine::rotate_tap_staging_slot() {
    poll_completed_tap_staging();
    const uint32_t nslots = std::clamp<uint32_t>(active_tap_staging_slots, 2u, kTapStagingSlots);
    uint32_t chosen = kTapStagingSlots;
    {
        std::lock_guard<std::mutex> lk(tap_slot_mtx_);
        const uint32_t k_start = tap_staging_gpu_unwaited ? 1u : 0u;
        const uint32_t k_end = tap_staging_gpu_unwaited ? nslots : (nslots - 1u);
        for (uint32_t k = k_start; k <= k_end; ++k) {
            const uint32_t cand = (tap_staging_idx + k) % nslots;
            if (tap_staging_ring[cand].buf != VK_NULL_HANDLE &&
                !tap_staging_pending[cand].faulted && !tap_staging_pending[cand].pending && staging_refs[cand] == 0u) {
                chosen = cand;
                break;
            }
        }
        if (chosen >= nslots) {
            for (uint32_t k = 1u; k <= nslots; ++k) {
                const uint32_t cand = (tap_staging_idx + k) % nslots;
                if (!tap_staging_pending[cand].faulted && !tap_staging_pending[cand].pending && staging_refs[cand] == 0u) {
                    chosen = cand;
                    break;
                }
            }
        }
        if (chosen >= nslots) {
            uint32_t best_refs = UINT32_MAX;
            for (uint32_t k = 1u; k <= nslots; ++k) {
                const uint32_t cand = (tap_staging_idx + k) % nslots;
                if (!tap_staging_pending[cand].faulted && !tap_staging_pending[cand].pending && staging_refs[cand] < best_refs) {
                    best_refs = staging_refs[cand];
                    chosen = cand;
                }
            }
        }
    }
    if (chosen >= nslots) {
        for (uint32_t k = 1u; k <= nslots; ++k) {
            const uint32_t cand = (tap_staging_idx + k) % nslots;
            if (tap_staging_pending[cand].faulted) continue;
            if (chosen >= nslots ||
                tap_staging_pending[cand].wait_sem_val < tap_staging_pending[chosen].wait_sem_val ||
                (tap_staging_pending[cand].wait_sem_val == tap_staging_pending[chosen].wait_sem_val &&
                 tap_staging_pending[cand].fid < tap_staging_pending[chosen].fid)) {
                chosen = cand;
            }
        }
    }
    if (chosen >= nslots) {
        tap_staging_buf = VK_NULL_HANDLE; tap_staging_mem = VK_NULL_HANDLE; tap_staging_ptr = nullptr; tap_staging_cap = 0;
        return false;
    }
    tap_staging_idx = chosen;
    if (tap_staging_pending[chosen].pending && !harvest_pending_tap_staging(chosen)) {
        tap_staging_buf = VK_NULL_HANDLE; tap_staging_mem = VK_NULL_HANDLE; tap_staging_ptr = nullptr; tap_staging_cap = 0;
        return false;
    }
    wait_staging_slot_cpu_idle(chosen);
    const ReadbackSlot& sl = tap_staging_ring[chosen];
    tap_staging_buf = sl.buf;
    tap_staging_mem = sl.mem;
    tap_staging_ptr = sl.ptr;
    tap_staging_cap = sl.cap;
    tap_staging_dirty = false;
    tap_staging_gpu_unwaited = false;
    return true;
}

bool VkReplayEngine::ensure_tap_dev_scratch(VkDeviceSize need) {
    static const bool kNoDevScratch = (getenv("SMRAST_NO_TAP_DEV_SCRATCH") != nullptr && atoi(getenv("SMRAST_NO_TAP_DEV_SCRATCH")) != 0);
    if (kNoDevScratch || !resource_plan.allow_dev_scratch || resource_plan.dev_scratch_slots < 2u || !CmdCopyBuffer) return false;
    if (need == 0ull || (resource_plan.dev_scratch_cap_bytes > 0ull && need > resource_plan.dev_scratch_cap_bytes)) return false;
    TapDevScratchSlot& sl = tap_dev_scratch[tap_dev_scratch_idx & 1u];
    if (sl.buf != VK_NULL_HANDLE) return sl.cap >= need;
    if (!CreateBuffer || !AllocateMemory || !BindBufferMemory || !GetBufferMemoryRequirements) return false;
    VkDeviceSize try_sz = std::max<VkDeviceSize>(need, 128ull << 20);
    if (resource_plan.dev_scratch_cap_bytes > 0ull) try_sz = std::min(try_sz, resource_plan.dev_scratch_cap_bytes);
    if (try_sz < need) return false;
    refresh_memory_budget();
    if (caps.has_memory_budget && caps.vram_budget_bytes > 0ull) {
        const uint64_t free_vram = (caps.vram_budget_bytes > caps.vram_usage_bytes)
            ? (caps.vram_budget_bytes - caps.vram_usage_bytes) : 0ull;
        constexpr uint64_t kHeadroom = 256ull << 20;
        if (free_vram < static_cast<uint64_t>(try_sz) + kHeadroom) {
            if (free_vram < static_cast<uint64_t>(need) + kHeadroom) return false;
            try_sz = (need + (16ull << 20) - 1ull) & ~((16ull << 20) - 1ull);
        }
    }
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, try_sz,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (CreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS || !buf) return false;
    VkMemoryRequirements mr{};
    GetBufferMemoryRequirements(dev, buf, &mr);
    uint32_t mti = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mti >= mem_props.memoryTypeCount) {
        if (DestroyBuffer) DestroyBuffer(dev, buf, nullptr);
        return false;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
    if (AllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS || !mem ||
        BindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) {
        if (DestroyBuffer && buf) DestroyBuffer(dev, buf, nullptr);
        if (FreeMemory && mem) FreeMemory(dev, mem, nullptr);
        return false;
    }
    sl.buf = buf;
    sl.mem = mem;
    sl.cap = try_sz;
    return true;
}

bool VkReplayEngine::ensure_tap_staging(VkDeviceSize need) {
    const uint32_t nslots = std::clamp<uint32_t>(active_tap_staging_slots, 1u, kTapStagingSlots);
    if (tap_staging_idx >= nslots) tap_staging_idx %= nslots;
    if (tap_staging_pending[tap_staging_idx].faulted) return false;
    ReadbackSlot& sl = tap_staging_ring[tap_staging_idx];
    if (sl.cap >= need && sl.ptr) {
        tap_staging_buf = sl.buf; tap_staging_mem = sl.mem; tap_staging_ptr = sl.ptr; tap_staging_cap = sl.cap;
        tap_staging_dirty = true;
        return true;
    }
    if (sl.buf) return false; // fixed per-slot cap to prevent mid-frame reallocation of recorded copy target
    wait_staging_slot_cpu_idle(tap_staging_idx);
    // Use a tiny 4 MiB staging slot when only indirect-IB metadata copies are active (Asset-MRT without GBuffer/PreUI/ROI).
    const bool need_img_staging = tap_cfg.gbuf_enabled || tap_cfg.preui_enabled || tap_cfg.auto_roi_enabled || (tap_cfg.id_pass_enabled && !tap_cfg.asset_mrt_enabled);
    const VkDeviceSize base_sz = need_img_staging ? ((nslots <= 4u) ? (128ull << 20) : (160ull << 20)) : (4ull << 20);
    VkDeviceSize sz = (need <= base_sz) ? base_sz : std::max<VkDeviceSize>(need, need_img_staging ? (512ull << 20) : (16ull << 20));
    auto try_alloc = [&](VkDeviceSize try_sz) -> bool {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, try_sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (CreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS || !buf) return false;
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            find_mem_type_readback(mr.memoryTypeBits)};
        void* p = nullptr;
        if (AllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS || !mem ||
            BindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS ||
            MapMemory(dev, mem, 0, try_sz, 0, &p) != VK_SUCCESS || !p) {
            if (DestroyBuffer && buf) DestroyBuffer(dev, buf, nullptr);
            if (FreeMemory && mem) FreeMemory(dev, mem, nullptr);
            return false;
        }
        sl.buf = buf; sl.mem = mem; sl.ptr = reinterpret_cast<uint8_t*>(p); sl.cap = try_sz;
        return true;
    };
    if (!try_alloc(sz)) {
        const VkDeviceSize fb_sz = std::max<VkDeviceSize>(need, (sz > (256ull << 20)) ? (256ull << 20) : (128ull << 20));
        if (fb_sz == sz || !try_alloc(fb_sz)) return false;
    }
    tap_staging_buf = sl.buf; tap_staging_mem = sl.mem; tap_staging_ptr = sl.ptr; tap_staging_cap = sl.cap;
    tap_staging_dirty = true;
    return true;
}

bool VkReplayEngine::ensure_tap_id_fs() {
    if (tap_id_fs_mod) return true;
    size_t wc = 0;
    const uint32_t* words = sm_replay_tap_id_fs_spirv(wc);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, wc * sizeof(uint32_t), words};
    return CreateShaderModule(dev, &smci, nullptr, &tap_id_fs_mod) == VK_SUCCESS && tap_id_fs_mod != VK_NULL_HANDLE;
}

bool VkReplayEngine::ensure_tap_id_targets(uint32_t w, uint32_t h, VkFormat depth_fmt, bool need_legacy_rp) {
    if (w == 0 || h == 0 || depth_fmt == VK_FORMAT_UNDEFINED) return false;
    if (tap_id_img && tap_id_depth_img && tap_id_w == w && tap_id_h == h && tap_id_depth_fmt == depth_fmt &&
        (!need_legacy_rp || (tap_id_rp && tap_id_fb))) {
        return true;
    }
    // Cache targets by (w, h, depth_fmt) and defer-destroy any evicted entry via DeferredDestroys.
    // Immediate DestroyImage/FreeMemory here causes a GPU UAF when a larger GBuffer RP replaces a
    // smaller candidate RP (e.g. 960x540 -> 1920x1080) inside the same unsubmitted command buffer,
    // and also avoids per-frame create/destroy thrashing on multi-resolution traces.
    auto ensure_legacy_rp_fb = [&](TapIdTarget& t) -> bool {
        if (!need_legacy_rp || (t.rp && t.fb)) return true;
        VkAttachmentDescription atts[2]{};
        atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        atts[1].format = depth_fmt;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference col_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dep_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &col_ref;
        sub.pDepthStencilAttachment = &dep_ref;
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sub, 0, nullptr};
        if (!t.rp && CreateRenderPass(dev, &rpci, nullptr, &t.rp) != VK_SUCCESS) {
            t.rp = VK_NULL_HANDLE;
            return false;
        }
        VkImageView fb_views[2] = {t.view, t.depth_view};
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, t.rp, 2, fb_views, w, h, 1};
        if (!t.fb && CreateFramebuffer(dev, &fbci, nullptr, &t.fb) != VK_SUCCESS) {
            t.fb = VK_NULL_HANDLE;
            return false;
        }
        return true;
    };
    auto select_target = [&](const TapIdTarget& t) {
        tap_id_img = t.img; tap_id_mem = t.mem; tap_id_view = t.view;
        tap_id_depth_img = t.depth_img; tap_id_depth_mem = t.depth_mem; tap_id_depth_view = t.depth_view;
        tap_id_rp = t.rp; tap_id_fb = t.fb;
        tap_id_w = t.w; tap_id_h = t.h; tap_id_depth_fmt = t.depth_fmt;
    };
    for (size_t i = 0; i < tap_id_target_cache.size(); ++i) {
        if (tap_id_target_cache[i].w == w && tap_id_target_cache[i].h == h &&
            tap_id_target_cache[i].depth_fmt == depth_fmt) {
            if (!ensure_legacy_rp_fb(tap_id_target_cache[i])) return false;
            if (i + 1u < tap_id_target_cache.size()) {
                TapIdTarget found = tap_id_target_cache[i];
                tap_id_target_cache.erase(tap_id_target_cache.begin() + (ptrdiff_t)i);
                tap_id_target_cache.push_back(found);
            }
            select_target(tap_id_target_cache.back());
            return true;
        }
    }

    TapIdTarget t{};
    t.w = w; t.h = h; t.depth_fmt = depth_fmt;
    auto destroy_unused = [&]() {
        if (t.fb && DestroyFramebuffer) DestroyFramebuffer(dev, t.fb, nullptr);
        if (t.rp && DestroyRenderPass) DestroyRenderPass(dev, t.rp, nullptr);
        if (t.view && DestroyImageView) DestroyImageView(dev, t.view, nullptr);
        if (t.img && DestroyImage) DestroyImage(dev, t.img, nullptr);
        if (t.mem && FreeMemory) FreeMemory(dev, t.mem, nullptr);
        if (t.depth_view && DestroyImageView) DestroyImageView(dev, t.depth_view, nullptr);
        if (t.depth_img && DestroyImage) DestroyImage(dev, t.depth_img, nullptr);
        if (t.depth_mem && FreeMemory) FreeMemory(dev, t.depth_mem, nullptr);
    };

    // Color ID target (R8G8B8A8_UNORM)
    VkImageCreateInfo cci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (CreateImage(dev, &cci, nullptr, &t.img) != VK_SUCCESS) { destroy_unused(); return false; }
    VkMemoryRequirements cmr{}; GetImageMemoryRequirements(dev, t.img, &cmr);
    VkMemoryAllocateInfo cmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cmr.size,
        find_mem_type(cmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (AllocateMemory(dev, &cmai, nullptr, &t.mem) != VK_SUCCESS ||
        BindImageMemory(dev, t.img, t.mem, 0) != VK_SUCCESS) { destroy_unused(); return false; }
    VkImageViewCreateInfo cvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, t.img,
        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (CreateImageView(dev, &cvci, nullptr, &t.view) != VK_SUCCESS) { destroy_unused(); return false; }

    // Depth snapshot target (exact GBuffer depth format)
    VkImageCreateInfo dci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, depth_fmt,
        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (CreateImage(dev, &dci, nullptr, &t.depth_img) != VK_SUCCESS) { destroy_unused(); return false; }
    VkMemoryRequirements dmr{}; GetImageMemoryRequirements(dev, t.depth_img, &dmr);
    VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dmr.size,
        find_mem_type(dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (AllocateMemory(dev, &dmai, nullptr, &t.depth_mem) != VK_SUCCESS ||
        BindImageMemory(dev, t.depth_img, t.depth_mem, 0) != VK_SUCCESS) { destroy_unused(); return false; }
    VkImageViewCreateInfo dvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, t.depth_img,
        VK_IMAGE_VIEW_TYPE_2D, depth_fmt, {}, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
    if (CreateImageView(dev, &dvci, nullptr, &t.depth_view) != VK_SUCCESS) { destroy_unused(); return false; }

    if (!ensure_legacy_rp_fb(t)) { destroy_unused(); return false; }

    constexpr size_t kMaxTapIdTargets = 16u;
    if (tap_id_target_cache.size() >= kMaxTapIdTargets) {
        const TapIdTarget evicted = tap_id_target_cache.front();
        tap_id_target_cache.erase(tap_id_target_cache.begin());
        auto& dd = slots[cur_slot].destroys;
        if (evicted.fb) dd.fbs.push_back(evicted.fb);
        if (evicted.rp) dd.rpasses.push_back(evicted.rp);
        if (evicted.view) dd.iviews.push_back(evicted.view);
        if (evicted.img) dd.imgs.push_back(evicted.img);
        if (evicted.mem) dd.mems.push_back({evicted.mem, false});
        if (evicted.depth_view) dd.iviews.push_back(evicted.depth_view);
        if (evicted.depth_img) dd.imgs.push_back(evicted.depth_img);
        if (evicted.depth_mem) dd.mems.push_back({evicted.depth_mem, false});
    }
    tap_id_target_cache.push_back(t);
    select_target(tap_id_target_cache.back());
    return true;
}

bool VkReplayEngine::ensure_tap_id_aux_depth(uint32_t w, uint32_t h, VkFormat depth_fmt, uint32_t slot,
                                             bool need_legacy_rp, TapIdDepthSnap& out) {
    out = TapIdDepthSnap{};
    if (w == 0 || h == 0 || depth_fmt == VK_FORMAT_UNDEFINED) return false;
    if (need_legacy_rp && !tap_id_view) return false;
    auto ensure_legacy = [&](TapIdAuxDepth& a) -> bool {
        if (!need_legacy_rp) return true;
        if (!a.rp) {
            VkAttachmentDescription atts[2]{};
            atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
            atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
            atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            atts[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            atts[1].format = depth_fmt;
            atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
            atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            VkAttachmentReference col_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference dep_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1;
            sub.pColorAttachments = &col_ref;
            sub.pDepthStencilAttachment = &dep_ref;
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sub, 0, nullptr};
            if (CreateRenderPass(dev, &rpci, nullptr, &a.rp) != VK_SUCCESS) { a.rp = VK_NULL_HANDLE; return false; }
        }
        if (a.fb && a.fb_color_view != tap_id_view) {
            slots[cur_slot].destroys.fbs.push_back(a.fb);
            a.fb = VK_NULL_HANDLE;
            a.fb_color_view = VK_NULL_HANDLE;
        }
        if (!a.fb) {
            VkImageView fb_views[2] = {tap_id_view, a.depth_view};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, a.rp, 2, fb_views, w, h, 1};
            if (CreateFramebuffer(dev, &fbci, nullptr, &a.fb) != VK_SUCCESS) { a.fb = VK_NULL_HANDLE; return false; }
            a.fb_color_view = tap_id_view;
        }
        return true;
    };
    auto fill_out = [&](const TapIdAuxDepth& a) {
        out = TapIdDepthSnap{a.depth_img, a.depth_view, a.rp, a.fb, a.depth_fmt, a.w, a.h};
    };
    for (size_t i = 0; i < tap_id_aux_depth_cache.size(); ++i) {
        auto& a = tap_id_aux_depth_cache[i];
        if (a.w == w && a.h == h && a.depth_fmt == depth_fmt && a.slot == slot) {
            if (!ensure_legacy(a)) return false;
            if (i + 1u < tap_id_aux_depth_cache.size()) {
                TapIdAuxDepth found = a;
                tap_id_aux_depth_cache.erase(tap_id_aux_depth_cache.begin() + (ptrdiff_t)i);
                tap_id_aux_depth_cache.push_back(found);
            }
            fill_out(tap_id_aux_depth_cache.back());
            return true;
        }
    }
    TapIdAuxDepth a{};
    a.w = w; a.h = h; a.slot = slot; a.depth_fmt = depth_fmt;
    auto destroy_unused = [&]() {
        if (a.fb && DestroyFramebuffer) DestroyFramebuffer(dev, a.fb, nullptr);
        if (a.rp && DestroyRenderPass) DestroyRenderPass(dev, a.rp, nullptr);
        if (a.depth_view && DestroyImageView) DestroyImageView(dev, a.depth_view, nullptr);
        if (a.depth_img && DestroyImage) DestroyImage(dev, a.depth_img, nullptr);
        if (a.depth_mem && FreeMemory) FreeMemory(dev, a.depth_mem, nullptr);
    };
    VkImageCreateInfo dci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, depth_fmt,
        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (CreateImage(dev, &dci, nullptr, &a.depth_img) != VK_SUCCESS) { destroy_unused(); return false; }
    VkMemoryRequirements dmr{}; GetImageMemoryRequirements(dev, a.depth_img, &dmr);
    VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dmr.size,
        find_mem_type(dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (AllocateMemory(dev, &dmai, nullptr, &a.depth_mem) != VK_SUCCESS ||
        BindImageMemory(dev, a.depth_img, a.depth_mem, 0) != VK_SUCCESS) { destroy_unused(); return false; }
    VkImageViewCreateInfo dvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, a.depth_img,
        VK_IMAGE_VIEW_TYPE_2D, depth_fmt, {}, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
    if (CreateImageView(dev, &dvci, nullptr, &a.depth_view) != VK_SUCCESS) { destroy_unused(); return false; }
    if (!ensure_legacy(a)) { destroy_unused(); return false; }
    constexpr size_t kMaxTapIdAuxDepths = 16u;
    if (tap_id_aux_depth_cache.size() >= kMaxTapIdAuxDepths) {
        const TapIdAuxDepth ev = tap_id_aux_depth_cache.front();
        tap_id_aux_depth_cache.erase(tap_id_aux_depth_cache.begin());
        auto& dd = slots[cur_slot].destroys;
        if (ev.fb) dd.fbs.push_back(ev.fb);
        if (ev.rp) dd.rpasses.push_back(ev.rp);
        if (ev.depth_view) dd.iviews.push_back(ev.depth_view);
        if (ev.depth_img) dd.imgs.push_back(ev.depth_img);
        if (ev.depth_mem) dd.mems.push_back({ev.depth_mem, false});
    }
    tap_id_aux_depth_cache.push_back(a);
    fill_out(tap_id_aux_depth_cache.back());
    return true;
}

VkPipeline VkReplayEngine::get_or_create_id_pipe(uint64_t pipe_id, VkFormat depth_fmt, bool is_dynamic) {
    if (!ensure_tap_id_fs()) return VK_NULL_HANDLE;
    uint64_t key = pipe_id ^ ((uint64_t)depth_fmt * 0x9E3779B97F4A7C15ull) ^ (is_dynamic ? 1ull : 0x5555ull);
    auto it = tap_id_pipes.find(key);
    if (it != tap_id_pipes.end()) return it->second;
    tap_id_pipe_keys_by_oid[pipe_id].push_back(key);
    auto sit = tap_saved_gfx_pipes.find(pipe_id);
    if (sit == tap_saved_gfx_pipes.end()) {
        (void)resolve_pipe(pipe_id);
        sit = tap_saved_gfx_pipes.find(pipe_id);
        if (sit == tap_saved_gfx_pipes.end()) { tap_id_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    }
    const LazyPipeRec& rec = sit->second;
    Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
    (void)c.u64(); (void)c.u64(); (void)c.u64();
    (void)c.u32(); // subpass
    uint32_t stc = c.u32();
    std::vector<std::string> names(stc + 1);
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    stages.reserve(stc + 1);
    std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
    std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
    std::vector<std::vector<uint8_t>> spec_data(stc);
    std::vector<VkSpecializationInfo> spec_infos(stc);
    bool is_mesh_pipe = false;
    for (uint32_t i = 0; i < stc; ++i) {
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = (VkShaderStageFlagBits)c.u32();
        (void)c.u64();
        st.module = (i < rec.stage_mods.size()) ? rec.stage_mods[i] : VK_NULL_HANDLE;
        names[i] = c.str();
        st.pName = names[i].empty() ? "main" : names[i].c_str();
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (!st.module && cur_zstd) st.module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
        }
        if (ext_mask & 2u) st.flags = (VkPipelineShaderStageCreateFlags)c.u32();
        if (ext_mask & 4u) {
            req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, c.u32()};
            st.pNext = &req_sgs[i];
        }
        uint8_t has_spec = c.u8();
        if (has_spec) {
            uint32_t ec = c.u32(); spec_entries[i].resize(ec);
            for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
            uint32_t dsz = c.u32();
            const uint8_t* dp_b = c.bytes(dsz);
            if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
            spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
            st.pSpecializationInfo = &spec_infos[i];
        }
        if (st.stage == VK_SHADER_STAGE_MESH_BIT_EXT) is_mesh_pipe = true;
        if (st.stage != VK_SHADER_STAGE_FRAGMENT_BIT) stages.push_back(st);
    }
    // Append our validated 83-word minimal ID-Pass FS (zero descriptors/push-constants/inputs)
    VkPipelineShaderStageCreateInfo id_fs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    id_fs.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    id_fs.module = tap_id_fs_mod;
    id_fs.pName = "main";
    stages.push_back(id_fs);

    uint32_t vbc = c.u32(); std::vector<VkVertexInputBindingDescription> vbs(vbc);
    for (uint32_t i = 0; i < vbc; ++i) c.pod(vbs[i]);
    uint32_t vac = c.u32(); std::vector<VkVertexInputAttributeDescription> vas(vac);
    for (uint32_t i = 0; i < vac; ++i) c.pod(vas[i]);
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, vbc, vbc ? vbs.data() : nullptr, vac, vac ? vas.data() : nullptr};
    VkPipelineInputAssemblyStateCreateInfo ia{}; c.pod(ia); ia.pNext = nullptr;
    VkPipelineRasterizationStateCreateInfo rs{}; c.pod(rs); rs.pNext = nullptr;
    rs.rasterizerDiscardEnable = VK_FALSE;
    uint32_t hds = c.u32(); VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    if (hds) { c.pod(ds); ds.pNext = nullptr; }
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.pNext = nullptr;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_EQUAL;
    ds.depthBoundsTestEnable = VK_FALSE;
    ds.stencilTestEnable = VK_FALSE;
    uint32_t cbc = c.u32(); c.bytes((size_t)cbc * sizeof(VkPipelineColorBlendAttachmentState));
    float bconst[4] = {0,0,0,0}; c.pod(bconst);
    (void)c.u32(); (void)c.u32();
    VkPipelineColorBlendAttachmentState cb_att{};
    cb_att.blendEnable = VK_TRUE;
    cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
    cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    cb_att.colorBlendOp = VK_BLEND_OP_ADD;
    cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
    cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    cb_att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cb_att, {0,0,0,0}};

    uint32_t has_svp = c.u32(); VkViewport svp{}; if (has_svp) c.pod(svp);
    uint32_t has_ssc = c.u32(); VkRect2D ssc{}; if (has_ssc) c.pod(ssc);
    uint32_t dsc = c.u32(); std::vector<VkDynamicState> dyns; dyns.reserve(dsc + 1);
    bool has_bconst_dyn = false;
    for (uint32_t i = 0; i < dsc; ++i) {
        VkDynamicState ds_e{}; c.pod(ds_e);
        if (ds_e == VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE || ds_e == VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE ||
            ds_e == VK_DYNAMIC_STATE_DEPTH_COMPARE_OP || ds_e == VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE ||
            ds_e == VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE || ds_e == VK_DYNAMIC_STATE_STENCIL_OP ||
            ds_e == VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK || ds_e == VK_DYNAMIC_STATE_STENCIL_WRITE_MASK ||
            ds_e == VK_DYNAMIC_STATE_STENCIL_REFERENCE || ds_e == VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE ||
            ds_e == VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT || ds_e == VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT ||
            ds_e == VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT) {
            continue;
        }
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
        if (ds_e == VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT) continue;
#endif
        if (ds_e == VK_DYNAMIC_STATE_BLEND_CONSTANTS) has_bconst_dyn = true;
        dyns.push_back(ds_e);
    }
    if (!has_bconst_dyn) dyns.push_back(VK_DYNAMIC_STATE_BLEND_CONSTANTS);
    VkPipelineDynamicStateCreateInfo dyn_st{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
        (uint32_t)dyns.size(), dyns.data()};
    VkPipelineViewportStateCreateInfo vp_st{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, has_svp ? &svp : nullptr, 1, has_ssc ? &ssc : nullptr};
    VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineTessellationStateCreateInfo tess_st{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    bool has_tess = false;
    std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
    VkPipelineVertexInputDivisorStateCreateInfoEXT vdiv_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvert_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
    VkPipelineViewportDepthClipControlCreateInfoEXT dcc_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
    VkPipelineRasterizationLineStateCreateInfoEXT lstate_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationConservativeStateCreateInfoEXT crast_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    VkDepthBiasRepresentationInfoEXT dbrep_ci{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};

    uint32_t has_dr = c.u32();
    if (has_dr) { uint32_t dc = c.u32(); c.bytes((size_t)dc * sizeof(VkFormat) + 8u); }
    if (rec.op == SMCL_OP_CREATE_GFX_PIPE_V2) {
        uint32_t em = c.u32();
        if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5u);
        if (em & (1u << 1)) { tess_st.patchControlPoints = c.u32(); has_tess = (tess_st.patchControlPoints > 0); }
        if (em & (1u << 2)) {
            uint32_t vc = c.u32(); vdivs.resize(vc);
            for (uint32_t k = 0; k < vc; ++k) c.pod(vdivs[k]);
            if (vc && has_vdiv) {
                vdiv_ci.vertexBindingDivisorCount = vc; vdiv_ci.pVertexBindingDivisors = vdivs.data();
                vi.pNext = &vdiv_ci;
            }
        }
        auto link_rs = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(rs.pNext));
            rs.pNext = s;
        };
        if (em & (1u << 3)) { dclip_ci.depthClipEnable = (VkBool32)c.u32(); if (has_dclip) link_rs(&dclip_ci); }
        if (em & (1u << 4)) { pvert_ci.provokingVertexMode = (VkProvokingVertexModeEXT)c.u32(); if (has_pvert) link_rs(&pvert_ci); }
        if (em & (1u << 5)) { dcc_ci.negativeOneToOne = (VkBool32)c.u32(); if (has_dcc) vp_st.pNext = &dcc_ci; }
        if (em & (1u << 6)) {
            (void)c.u32(); // viewMask
            uint32_t vpc = c.u32(), scc = c.u32();
            if (!has_svp) vp_st.viewportCount = vpc;
            if (!has_ssc) vp_st.scissorCount = scc;
        }
        if (em & (1u << 7)) {
            lstate_ci.lineRasterizationMode = (VkLineRasterizationModeEXT)c.u32();
            lstate_ci.stippledLineEnable = (VkBool32)c.u32();
            lstate_ci.lineStippleFactor = c.u32();
            lstate_ci.lineStipplePattern = (uint16_t)c.u32();
            if (has_line_rast) link_rs(&lstate_ci);
        }
        if (em & (1u << 8)) {
            crast_ci.conservativeRasterizationMode = (VkConservativeRasterizationModeEXT)c.u32();
            c.pod(crast_ci.extraPrimitiveOverestimationSize);
            if (has_cons_rast) link_rs(&crast_ci);
        }
        if (em & (1u << 9)) c.bytes(16); // skip FSR state for ID pass
        if (em & (1u << 10)) {
            dbrep_ci.depthBiasRepresentation = (VkDepthBiasRepresentationEXT)c.u32();
            dbrep_ci.depthBiasExact = (VkBool32)c.u32();
            if (has_dbias_ctrl) link_rs(&dbrep_ci);
        }
    }
    VkFormat id_col_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    bool has_stn = (depth_fmt == VK_FORMAT_D16_UNORM_S8_UINT || depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT || depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT);
    VkPipelineRenderingCreateInfo id_dr{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0,
        1, &id_col_fmt, depth_fmt, has_stn ? depth_fmt : VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.pNext = is_dynamic ? (const void*)&id_dr : nullptr;
    gpci.stageCount = (uint32_t)stages.size();
    gpci.pStages = stages.data();
    gpci.pVertexInputState = is_mesh_pipe ? nullptr : &vi;
    gpci.pInputAssemblyState = is_mesh_pipe ? nullptr : &ia;
    gpci.pTessellationState = has_tess ? &tess_st : nullptr;
    gpci.pViewportState = &vp_st;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms_st;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb_st;
    gpci.pDynamicState = &dyn_st;
    gpci.layout = rec.pl;
    gpci.renderPass = is_dynamic ? VK_NULL_HANDLE : tap_id_rp;
    gpci.subpass = 0;
    VkPipeline id_p = VK_NULL_HANDLE;
    VkResult id_r = gpci.layout ? CreateGraphicsPipelines(dev, pcache, 1, &gpci, nullptr, &id_p) : VK_ERROR_UNKNOWN;
    if (id_r == VK_SUCCESS && id_p) {
        tap_id_pipes[key] = id_p;
        tap_frame.id_pipes_ok++;
        return id_p;
    }
    tap_frame.id_pipes_fail++;
    if (tap_frame.id_pipes_fail <= 5) {
        fprintf(stderr, "[smrast_replay --tap] WARN: ID-Pass pipeline compile failed r=%d pipe=0x%llx stages=%zu mesh=%d dyn=%d\n",
                (int)id_r, (unsigned long long)pipe_id, stages.size(), (int)is_mesh_pipe, (int)is_dynamic);
    }
    tap_id_pipes[key] = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
}

bool VkReplayEngine::ensure_tap_inline_asset_targets(uint32_t w, uint32_t h) {
    if (w == 0 || h == 0) return false;
    if (tap_asset_img && tap_asset_draw_img && tap_asset_w == w && tap_asset_h == h) return true;
    const auto& other_as = tap_asset_ring[(tap_asset_idx + 1u) & 1u];
    const bool fresh_same_size = (tap_asset_img == VK_NULL_HANDLE && tap_asset_draw_img == VK_NULL_HANDLE &&
                                  (other_as.asset_img == VK_NULL_HANDLE || (other_as.w == w && other_as.h == h)));
    if (!fresh_same_size) {
        // N01: Never destroy tap_asset_img / tap_asset_draw_img while any TapEpoch is still in-flight or faulted!
        auto any_epoch_busy = [&]() {
            for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
                if (pending_tap_epochs[s].pending || smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[s].state)) {
                    return true;
                }
            }
            return false;
        };
        if (any_epoch_busy()) {
            if (!flush_all_pending_tap_epochs()) return false;
            if (any_epoch_busy()) return false;
        }
        auto defer_pair = [&](VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
            auto& dd = slots[cur_slot].destroys;
            if (view) { dd.iviews.push_back(view); view = VK_NULL_HANDLE; }
            if (img) { dd.imgs.push_back(img); img = VK_NULL_HANDLE; }
            if (mem) { dd.mems.push_back({mem, false}); mem = VK_NULL_HANDLE; }
        };
        for (uint32_t si = 0u; si < 2u; ++si) {
            defer_pair(tap_asset_ring[si].asset_img, tap_asset_ring[si].asset_mem, tap_asset_ring[si].asset_view);
            defer_pair(tap_asset_ring[si].draw_img, tap_asset_ring[si].draw_mem, tap_asset_ring[si].draw_view);
            tap_asset_ring[si].w = 0u; tap_asset_ring[si].h = 0u; tap_asset_ring[si].last_rb_ticket = 0ull;
        }
        tap_asset_img = VK_NULL_HANDLE; tap_asset_mem = VK_NULL_HANDLE; tap_asset_view = VK_NULL_HANDLE;
        tap_asset_draw_img = VK_NULL_HANDLE; tap_asset_draw_mem = VK_NULL_HANDLE; tap_asset_draw_view = VK_NULL_HANDLE;
        tap_asset_w = 0; tap_asset_h = 0;
    }
    auto make_target = [&](VkFormat fmt, VkImage& img, VkDeviceMemory& mem, VkImageView& view) -> bool {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1; ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (CreateImage(dev, &ici, nullptr, &img) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{}; GetImageMemoryRequirements(dev, img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (AllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        if (BindImageMemory(dev, img, mem, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img,
            VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        return CreateImageView(dev, &vci, nullptr, &view) == VK_SUCCESS;
    };
    if (!ensure_tap_id_fs()) return false;
    if (!make_target(VK_FORMAT_R32G32B32A32_UINT, tap_asset_img, tap_asset_mem, tap_asset_view)) return false;
    if (!make_target(VK_FORMAT_R8G8B8A8_UNORM, tap_asset_draw_img, tap_asset_draw_mem, tap_asset_draw_view)) return false;
    tap_asset_w = w; tap_asset_h = h;
    {
        auto& as = tap_asset_ring[tap_asset_idx & 1u];
        as.asset_img = tap_asset_img; as.asset_mem = tap_asset_mem; as.asset_view = tap_asset_view;
        as.draw_img = tap_asset_draw_img; as.draw_mem = tap_asset_draw_mem; as.draw_view = tap_asset_draw_view;
        as.w = w; as.h = h; as.last_rb_ticket = 0ull;
    }
    return true;
}

bool VkReplayEngine::ensure_tap_gpu_reducer(uint32_t slot) {
    if (slot >= active_tap_rb_slots) return false;
    if (tap_reduce_ready) {
        if (tap_reduce_bound_asset_view[slot] != tap_asset_view ||
            tap_reduce_bound_draw_view[slot] != tap_asset_draw_view) {
            VkDescriptorImageInfo ii0{VK_NULL_HANDLE, tap_asset_view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo ii1{VK_NULL_HANDLE, tap_asset_draw_view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet ws[2]{};
            ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tap_reduce_ds[slot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii0, nullptr, nullptr};
            ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tap_reduce_ds[slot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii1, nullptr, nullptr};
            UpdateDescriptorSets(dev, 2u, ws, 0u, nullptr);
            tap_reduce_bound_asset_view[slot] = tap_asset_view;
            tap_reduce_bound_draw_view[slot] = tap_asset_draw_view;
        }
        return tap_reduce_ptr[slot] != nullptr;
    }
    if (tap_reduce_tried) return false;
    tap_reduce_tried = true;
    if (!CreateComputePipelines || !CmdDispatch || !CmdPushConstants || !CmdBindDescriptorSets ||
        !CreateDescriptorSetLayout || !CreateDescriptorPool || !AllocateDescriptorSets || !UpdateDescriptorSets) {
        return false;
    }
    std::vector<uint8_t> spv_bytes;
    const char* spv_candidates[] = {
        "build/smrast_tap_reduce.comp.spv",
        "./smrast_tap_reduce.comp.spv",
        "/workspace/smrast_bucketA/build/smrast_tap_reduce.comp.spv"
    };
    for (const char* p : spv_candidates) {
        FILE* f = fopen(p, "rb");
        if (!f) continue;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz > 0 && (sz % 4L) == 0L) {
            spv_bytes.resize((size_t)sz);
            if (fread(spv_bytes.data(), 1, (size_t)sz, f) != (size_t)sz) spv_bytes.clear();
        }
        fclose(f);
        if (!spv_bytes.empty()) break;
    }
    if (spv_bytes.empty()) return false;

    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
        spv_bytes.size(), reinterpret_cast<const uint32_t*>(spv_bytes.data())};
    if (CreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS || !mod) return false;

    VkDescriptorSetLayoutBinding bds[3]{};
    bds[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bds[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bds[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, bds};
    if (CreateDescriptorSetLayout(dev, &dslci, nullptr, &tap_reduce_dsl) != VK_SUCCESS) {
        if (DestroyShaderModule) DestroyShaderModule(dev, mod, nullptr);
        return false;
    }
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8u};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &tap_reduce_dsl, 1, &pcr};
    if (CreatePipelineLayout(dev, &plci, nullptr, &tap_reduce_pl) != VK_SUCCESS) {
        if (DestroyShaderModule) DestroyShaderModule(dev, mod, nullptr);
        return false;
    }
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
    cpci.layout = tap_reduce_pl;
    VkResult pr = CreateComputePipelines(dev, pcache, 1u, &cpci, nullptr, &tap_reduce_pipe);
    if (DestroyShaderModule) DestroyShaderModule(dev, mod, nullptr);
    if (pr != VK_SUCCESS || !tap_reduce_pipe) return false;

    const VkDeviceSize buf_sz = kTapReduceBufBytes;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, buf_sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    const uint32_t nslots = std::clamp<uint32_t>(active_tap_rb_slots, 2u, kTapRbSlots);
    for (uint32_t s = 0u; s < nslots; ++s) {
        if (CreateBuffer(dev, &bci, nullptr, &tap_reduce_buf[s]) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, tap_reduce_buf[s], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        if (AllocateMemory(dev, &mai, nullptr, &tap_reduce_mem[s]) != VK_SUCCESS) return false;
        if (BindBufferMemory(dev, tap_reduce_buf[s], tap_reduce_mem[s], 0) != VK_SUCCESS) return false;
        void* mp = nullptr;
        if (MapMemory(dev, tap_reduce_mem[s], 0, buf_sz, 0, &mp) != VK_SUCCESS || !mp) return false;
        tap_reduce_ptr[s] = reinterpret_cast<uint8_t*>(mp);
    }

    VkDescriptorPoolSize psz[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nslots * 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nslots}
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, nslots, 2u, psz};
    if (CreateDescriptorPool(dev, &dpci, nullptr, &tap_reduce_dp) != VK_SUCCESS) return false;
    VkDescriptorSetLayout dsls[kTapRbSlots]{};
    for (uint32_t s = 0u; s < nslots; ++s) dsls[s] = tap_reduce_dsl;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, tap_reduce_dp, nslots, dsls};
    if (AllocateDescriptorSets(dev, &dsai, tap_reduce_ds) != VK_SUCCESS) return false;

    for (uint32_t s = 0u; s < nslots; ++s) {
        VkDescriptorImageInfo ii0{VK_NULL_HANDLE, tap_asset_view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo ii1{VK_NULL_HANDLE, tap_asset_draw_view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bi2{tap_reduce_buf[s], 0, buf_sz};
        VkWriteDescriptorSet ws[3]{};
        ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tap_reduce_ds[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii0, nullptr, nullptr};
        ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tap_reduce_ds[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii1, nullptr, nullptr};
        ws[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tap_reduce_ds[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi2, nullptr};
        UpdateDescriptorSets(dev, 3u, ws, 0u, nullptr);
        tap_reduce_bound_asset_view[s] = tap_asset_view;
        tap_reduce_bound_draw_view[s] = tap_asset_draw_view;
    }
    tap_reduce_ready = true;
    return true;
}

VkPipeline VkReplayEngine::get_or_create_inline_asset_pipe(uint64_t pipe_id, const VkFormat* col_fmts, uint32_t nc, VkFormat depth_fmt, VkFormat stencil_fmt, bool draw_only) {
    TapAssetPipeKey key{};
    key.pipe_id = pipe_id;
    key.nc = nc;
    key.draw_only = draw_only;
    key.depth_fmt = depth_fmt;
    key.stencil_fmt = stencil_fmt;
    for (uint32_t i = 0; i < nc && i < 8u; ++i) key.col_fmts[i] = col_fmts[i];
    auto it = tap_asset_pipes.find(key);
    if (it != tap_asset_pipes.end()) return it->second;
    auto sit = tap_saved_gfx_pipes.find(pipe_id);
    if (sit == tap_saved_gfx_pipes.end()) {
        (void)resolve_pipe(pipe_id);
        sit = tap_saved_gfx_pipes.find(pipe_id);
        if (sit == tap_saved_gfx_pipes.end()) { tap_asset_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    }

    const LazyPipeRec& rec = sit->second;
    Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
    (void)c.u64(); (void)c.u64(); (void)c.u64();
    (void)c.u32(); // subpass
    uint32_t stc = c.u32();
    std::vector<std::string> names(stc);
    std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
    std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
    std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
    std::vector<std::vector<uint8_t>> spec_data(stc);
    std::vector<VkSpecializationInfo> spec_infos(stc);
    std::vector<const std::vector<uint32_t>*> stage_spvs(stc, nullptr);
    std::vector<uint64_t> stage_skeys(stc, 0ull);
    int fs_idx = -1;
    bool is_mesh_pipe = false;
    for (uint32_t i = 0; i < stc; ++i) {
        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[i].stage = (VkShaderStageFlagBits)c.u32();
        uint64_t rec_mid = c.u64();
        stages[i].module = (i < rec.stage_mods.size()) ? rec.stage_mods[i] : VK_NULL_HANDLE;
        names[i] = c.str();
        stages[i].pName = names[i].empty() ? "main" : names[i].c_str();
        uint64_t skey = (i < rec.stage_spv_keys.size()) ? rec.stage_spv_keys[i] : 0ull;
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (!stages[i].module && cur_zstd) stages[i].module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
            skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        }
        stage_skeys[i] = skey;
        if (skey != 0ull) {
            auto wit = inline_mod_spv_words.find(skey);
            if (wit != inline_mod_spv_words.end()) stage_spvs[i] = &wit->second;
        }
        if (!stage_spvs[i] && rec_mid) {
            auto wit = mod_spv_words.find(rec_mid);
            if (wit != mod_spv_words.end()) stage_spvs[i] = &wit->second;
        }
        if (ext_mask & 2u) stages[i].flags = (VkPipelineShaderStageCreateFlags)c.u32();
        if (ext_mask & 4u) {
            req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, c.u32()};
            stages[i].pNext = &req_sgs[i];
        }
        uint8_t has_spec = c.u8();
        if (has_spec) {
            uint32_t ec = c.u32(); spec_entries[i].resize(ec);
            for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
            uint32_t dsz = c.u32();
            const uint8_t* dp_b = c.bytes(dsz);
            if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
            spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
            stages[i].pSpecializationInfo = &spec_infos[i];
        }
        if (stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) fs_idx = (int)i;
        if (stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT) is_mesh_pipe = true;
    }

    uint32_t vbc = c.u32(); std::vector<VkVertexInputBindingDescription> vbs(vbc);
    for (uint32_t i = 0; i < vbc; ++i) c.pod(vbs[i]);
    uint32_t vac = c.u32(); std::vector<VkVertexInputAttributeDescription> vas(vac);
    for (uint32_t i = 0; i < vac; ++i) c.pod(vas[i]);
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, vbc, vbc ? vbs.data() : nullptr, vac, vac ? vas.data() : nullptr};
    VkPipelineInputAssemblyStateCreateInfo ia{}; c.pod(ia); ia.pNext = nullptr;
    VkPipelineRasterizationStateCreateInfo rs{}; c.pod(rs); rs.pNext = nullptr;
    uint32_t hds = c.u32(); VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    if (hds) { c.pod(ds); ds.pNext = nullptr; }

    uint32_t cbc = c.u32();
    std::vector<VkPipelineColorBlendAttachmentState> cbs(cbc);
    for (uint32_t i = 0; i < cbc; ++i) c.pod(cbs[i]);
    float bconst[4] = {0,0,0,0}; c.pod(bconst);
    uint32_t logic_en = c.u32(), logic_op = c.u32();

    // Track B: Pure FS SPIR-V IR pass appending [nc] Asset-Texture MRT (+ [nc+1] DrawID MRT when nc <= 6).
    // When nc == 7 (e.g. UE5 7-MRT BasePass), maxColorAttachments == 8 allows 1 extra slot [7] for Asset-MRT!
    const bool has_draw_mrt = draw_only ? true : (nc <= 6u);
    const uint32_t extra_mrts = draw_only ? 1u : (has_draw_mrt ? 2u : 1u);
    bool fs_patched = false;
    bool fs_has_asset_tex = false;
    if (fs_idx >= 0 && stage_spvs[fs_idx]) {
        TapAssetFsKey fck{};
        fck.skey = stage_skeys[fs_idx];
        fck.nc = nc;
        fck.has_draw_mrt = has_draw_mrt;
        fck.draw_only = draw_only;
        uint32_t col_fmts_u32[8]{};
        if (!draw_only) {
            for (uint32_t fi = 0u; fi < nc && fi < 8u; ++fi) {
                col_fmts_u32[fi] = static_cast<uint32_t>(col_fmts[fi]);
                fck.col_fmts[fi] = col_fmts_u32[fi];
            }
        }
        auto fcit = (stage_skeys[fs_idx] != 0ull) ? tap_asset_fs_cache.find(fck) : tap_asset_fs_cache.end();
        if (fcit != tap_asset_fs_cache.end()) {
            if (fcit->second.mod) {
                stages[fs_idx].module = fcit->second.mod;
                fs_has_asset_tex = fcit->second.has_asset_tex;
                fs_patched = true;
            }
        } else {
            std::vector<uint32_t> pfs = *stage_spvs[fs_idx];
            VkShaderModule nm = VK_NULL_HANDLE;
            bool patched_ok = false;
            bool has_tex_ok = false;
            if (draw_only) {
                patched_ok = sm_spirv_patch_fs_append_draw_id_mrt(pfs, nc);
                has_tex_ok = true;
            } else {
                SmSpirvAssetTexPatchResult atr = sm_spirv_patch_fs_append_asset_mrt(
                    pfs, nc, has_draw_mrt ? (nc + 1u) : 0xFFFFFFFFu, col_fmts_u32, std::min(nc, 8u));
                patched_ok = atr.patched;
                has_tex_ok = atr.has_tex_sample;
            }
            if (patched_ok) {
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, pfs.size() * 4u, pfs.data()};
                if (CreateShaderModule(dev, &smci, nullptr, &nm) == VK_SUCCESS && nm) {
                    stages[fs_idx].module = nm;
                    tap_asset_patched_mods.push_back(nm);
                    fs_has_asset_tex = has_tex_ok;
                    fs_patched = true;
                }
            }
            if (stage_skeys[fs_idx] != 0ull) tap_asset_fs_cache[fck] = {nm, has_tex_ok};
        }
    }

    // Write to extra MRT(s) ONLY for opaque scene geometry (in draw_only mode, include untextured opaque too)
    uint32_t any_blend_mask = 0u;
    for (uint32_t i = 0; i < nc && i < cbs.size(); ++i) {
        if (cbs[i].blendEnable == VK_TRUE) any_blend_mask |= (1u << i);
    }
    uint32_t cwm0 = (!cbs.empty()) ? (uint32_t)cbs[0].colorWriteMask : 0xFu;
    const bool write_extra_mrts = fs_patched && (draw_only || fs_has_asset_tex) && (any_blend_mask == 0u) && (cwm0 != 0u) && (!draw_only || logic_en == 0u);
    std::vector<VkPipelineColorBlendAttachmentState> ext_cbs(nc + extra_mrts);
    for (uint32_t i = 0; i < nc; ++i) {
        if (i < cbs.size()) ext_cbs[i] = cbs[i];
        else { ext_cbs[i] = {}; ext_cbs[i].colorWriteMask = 0xFu; }
    }
    auto make_draw_blend = [&]() {
        VkPipelineColorBlendAttachmentState d{};
        d.blendEnable = VK_TRUE;
        d.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        d.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        d.colorBlendOp = VK_BLEND_OP_ADD;
        d.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        d.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        d.alphaBlendOp = VK_BLEND_OP_ADD;
        d.colorWriteMask = write_extra_mrts ? 0xFu : 0u;
        return d;
    };
    if (draw_only) {
        ext_cbs[nc] = make_draw_blend();
    } else {
        // [nc] = R32G32B32A32_UINT Track B pixel-level Asset-Texture descriptor capture
        ext_cbs[nc] = {};
        ext_cbs[nc].blendEnable = VK_FALSE;
        ext_cbs[nc].colorWriteMask = write_extra_mrts ? 0xFu : 0u;
        if (has_draw_mrt) ext_cbs[nc + 1u] = make_draw_blend();
    }
    VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0,
        (VkBool32)logic_en, (VkLogicOp)logic_op, nc + extra_mrts, ext_cbs.data(), {bconst[0], bconst[1], bconst[2], bconst[3]}};

    uint32_t has_svp = c.u32(); VkViewport svp{}; if (has_svp) c.pod(svp);
    uint32_t has_ssc = c.u32(); VkRect2D ssc{}; if (has_ssc) c.pod(ssc);
    uint32_t dsc = c.u32(); std::vector<VkDynamicState> dyns; dyns.reserve(dsc + 1);
    bool has_bconst_dyn = false;
    for (uint32_t i = 0; i < dsc; ++i) {
        VkDynamicState ds_e{}; c.pod(ds_e);
        if (ds_e == VK_DYNAMIC_STATE_BLEND_CONSTANTS) has_bconst_dyn = true;
        dyns.push_back(ds_e);
    }
    if (!has_bconst_dyn) dyns.push_back(VK_DYNAMIC_STATE_BLEND_CONSTANTS);
    VkPipelineDynamicStateCreateInfo dyn_st{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
        (uint32_t)dyns.size(), dyns.data()};
    VkPipelineViewportStateCreateInfo vp_st{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, has_svp ? &svp : nullptr, 1, has_ssc ? &ssc : nullptr};
    VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineTessellationStateCreateInfo tess_st{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    bool has_tess = false;
    std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
    VkPipelineVertexInputDivisorStateCreateInfoEXT vdiv_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvert_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
    VkPipelineViewportDepthClipControlCreateInfoEXT dcc_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
    VkPipelineRasterizationLineStateCreateInfoEXT lstate_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationConservativeStateCreateInfoEXT crast_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    VkDepthBiasRepresentationInfoEXT dbrep_ci{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};
    VkPipelineFragmentShadingRateStateCreateInfoKHR fsr_ci{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR};
    VkSampleMask ms_smask = 0xFFFFFFFFu;
    uint32_t dr_view_mask = 0u;

    uint32_t has_dr = c.u32();
    if (has_dr) { uint32_t dc = c.u32(); c.bytes((size_t)dc * sizeof(VkFormat) + 8u); }
    if (rec.op == SMCL_OP_CREATE_GFX_PIPE_V2) {
        uint32_t em = c.u32();
        if (em & (1u << 0)) {
            c.pod(ms_st); ms_st.pNext = nullptr;
            uint8_t has_sm = c.u8();
            ms_smask = c.u32();
            ms_st.pSampleMask = has_sm ? &ms_smask : nullptr;
        }
        if (em & (1u << 1)) { tess_st.patchControlPoints = c.u32(); has_tess = (tess_st.patchControlPoints > 0); }
        if (em & (1u << 2)) {
            uint32_t vc = c.u32(); vdivs.resize(vc);
            for (uint32_t k = 0; k < vc; ++k) c.pod(vdivs[k]);
            if (vc && has_vdiv) {
                vdiv_ci.vertexBindingDivisorCount = vc; vdiv_ci.pVertexBindingDivisors = vdivs.data();
                vi.pNext = &vdiv_ci;
            }
        }
        auto link_rs = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(rs.pNext));
            rs.pNext = s;
        };
        if (em & (1u << 3)) { dclip_ci.depthClipEnable = (VkBool32)c.u32(); if (has_dclip) link_rs(&dclip_ci); }
        if (em & (1u << 4)) { pvert_ci.provokingVertexMode = (VkProvokingVertexModeEXT)c.u32(); if (has_pvert) link_rs(&pvert_ci); }
        if (em & (1u << 5)) { dcc_ci.negativeOneToOne = (VkBool32)c.u32(); if (has_dcc) vp_st.pNext = &dcc_ci; }
        if (em & (1u << 6)) {
            dr_view_mask = c.u32();
            uint32_t vpc = c.u32(), scc = c.u32();
            if (!has_svp) vp_st.viewportCount = vpc;
            if (!has_ssc) vp_st.scissorCount = scc;
        }
        if (em & (1u << 7)) {
            lstate_ci.lineRasterizationMode = (VkLineRasterizationModeEXT)c.u32();
            lstate_ci.stippledLineEnable = (VkBool32)c.u32();
            lstate_ci.lineStippleFactor = c.u32();
            lstate_ci.lineStipplePattern = (uint16_t)c.u32();
            if (has_line_rast) link_rs(&lstate_ci);
        }
        if (em & (1u << 8)) {
            crast_ci.conservativeRasterizationMode = (VkConservativeRasterizationModeEXT)c.u32();
            c.pod(crast_ci.extraPrimitiveOverestimationSize);
            if (has_cons_rast) link_rs(&crast_ci);
        }
        if (em & (1u << 9)) {
            fsr_ci.fragmentSize.width = c.u32(); fsr_ci.fragmentSize.height = c.u32();
            fsr_ci.combinerOps[0] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
            fsr_ci.combinerOps[1] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
        }
        if (em & (1u << 10)) {
            dbrep_ci.depthBiasRepresentation = (VkDepthBiasRepresentationEXT)c.u32();
            dbrep_ci.depthBiasExact = (VkBool32)c.u32();
            if (has_dbias_ctrl) link_rs(&dbrep_ci);
        }
    }
    std::vector<VkFormat> ext_fmts(nc + extra_mrts);
    for (uint32_t i = 0; i < nc; ++i) ext_fmts[i] = col_fmts[i];
    if (draw_only) {
        ext_fmts[nc] = VK_FORMAT_R8G8B8A8_UNORM;
    } else {
        ext_fmts[nc] = VK_FORMAT_R32G32B32A32_UINT;
        if (has_draw_mrt) ext_fmts[nc + 1u] = VK_FORMAT_R8G8B8A8_UNORM;
    }
    VkPipelineRenderingCreateInfo dr_ci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, dr_view_mask,
        nc + extra_mrts, ext_fmts.data(), depth_fmt, stencil_fmt};
    if (has_fsr && fsr_ci.fragmentSize.width > 0u) dr_ci.pNext = &fsr_ci;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.pNext = &dr_ci;
    gpci.stageCount = (uint32_t)stages.size();
    gpci.pStages = stages.data();
    gpci.pVertexInputState = is_mesh_pipe ? nullptr : &vi;
    gpci.pInputAssemblyState = is_mesh_pipe ? nullptr : &ia;
    gpci.pTessellationState = has_tess ? &tess_st : nullptr;
    gpci.pViewportState = &vp_st;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms_st;
    gpci.pDepthStencilState = hds ? &ds : nullptr;
    gpci.pColorBlendState = &cb_st;
    gpci.pDynamicState = &dyn_st;
    gpci.layout = rec.pl;
    gpci.renderPass = VK_NULL_HANDLE;
    gpci.subpass = 0;
    VkPipeline ip = VK_NULL_HANDLE;
    VkResult ir = gpci.layout ? CreateGraphicsPipelines(dev, pcache, 1, &gpci, nullptr, &ip) : VK_ERROR_UNKNOWN;
    if (ir == VK_SUCCESS && ip) {
        tap_asset_pipes[key] = ip;
        tap_frame.id_pipes_ok++;
        return ip;
    }
    tap_frame.id_pipes_fail++;
    if (tap_frame.id_pipes_fail <= 5) {
        fprintf(stderr, "[smrast_replay --tap] WARN: Inline Asset-MRT pipeline compile failed r=%d pipe=0x%llx nc=%u fs_patched=%d\n",
                (int)ir, (unsigned long long)pipe_id, nc, (int)fs_patched);
    }
    tap_asset_pipes[key] = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
}


} // namespace smrast::replay

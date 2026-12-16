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
    VkResult pr = CreateComputePipelines(dev, VK_NULL_HANDLE, 1u, &cpci, nullptr, &tap_reduce_pipe);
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

void VkReplayEngine::tap_record_img_copies(VkCommandBuffer cb, const TapImgCopyReq* reqs, size_t count) {
    if (!reqs || count == 0u) return;
    constexpr size_t kMaxBatch = SM_REPLAY_TAP_MAX_MRT + 2u;
    struct Prepared {
        TapImgCopyReq req;
        VkImage im = VK_NULL_HANDLE;
        uint32_t base_mip = 0u, base_layer = 0u;
        uint32_t w = 0u, h = 0u, bpp = 4u;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint64_t bytes = 0ull, off = 0ull;
        VkImageAspectFlags bar_asp = 0u, cpy_asp = 0u;
        VkImageLayout eff_lay = VK_IMAGE_LAYOUT_UNDEFINED;
        size_t reuse_idx = SIZE_MAX;
        bool reuse_buf = false;
        bool use_dev = false;
    };
    Prepared items[kMaxBatch];
    size_t n = 0u;
    bool any_waw = false;
    for (size_t ri = 0u; ri < count && n < kMaxBatch; ++ri) {
        const TapImgCopyReq& r = reqs[ri];
        if (!r.view_id) continue;
        auto vit = view_metas.find(r.view_id);
        if (vit == view_metas.end()) continue;
        const ViewMeta& vm = vit->second;
        VkImage im = lookup(imgs, vm.img_id);
        auto imit = img_metas.find(vm.img_id);
        if (!im || imit == img_metas.end() || !imit->second.can_xfer_src || imit->second.samples > 1u) continue;
        const uint32_t w = std::max(1u, imit->second.w >> vm.base_mip);
        const uint32_t h = std::max(1u, imit->second.h >> vm.base_mip);
        const VkFormat fmt = (vm.fmt != VK_FORMAT_UNDEFINED) ? vm.fmt : imit->second.fmt;
        const uint32_t bpp = sm_replay_tap_format_bpp((uint32_t)fmt, r.is_depth);
        const uint64_t bytes = (uint64_t)w * (uint64_t)h * (uint64_t)bpp;
        size_t reuse_idx = SIZE_MAX;
        bool reuse_buf = false;
        uint64_t off = (tap_frame.staging_cursor + 255ull) & ~255ull;
        if (r.overwrite_gbuf_slot) {
            auto sit = tap_frame.gbuf_copy_slot.find(r.att_idx);
            if (sit != tap_frame.gbuf_copy_slot.end() && sit->second < tap_frame.copies.size()) {
                reuse_idx = sit->second;
                const auto& prev = tap_frame.copies[reuse_idx];
                if (prev.bytes >= bytes && prev.w == w && prev.h == h) {
                    reuse_buf = true;
                    off = prev.staging_off;
                }
            }
        }
        bool use_dev = false;
        if (reuse_buf) {
            any_waw = true;
            tap_frame.overwrite_count++;
            tap_frame.overwrite_bytes += bytes;
            use_dev = tap_frame.copies[reuse_idx].in_dev_scratch;
            if (use_dev && tap_dev_scratch[tap_dev_scratch_idx & 1u].buf == VK_NULL_HANDLE) continue;
        } else {
            if (r.overwrite_gbuf_slot && tap_dev_scratch_active && ensure_tap_dev_scratch(off + bytes)) {
                use_dev = true;
            } else {
                if (!ensure_tap_staging(off + bytes) || off + bytes > tap_staging_cap) continue;
            }
            tap_frame.staging_cursor = off + bytes;
        }
        if (use_dev) tap_frame.has_dev_scratch_copies = true;
        Prepared& p = items[n++];
        p.req = r; p.im = im; p.base_mip = vm.base_mip; p.base_layer = vm.base_layer;
        p.w = w; p.h = h; p.bpp = bpp; p.fmt = fmt; p.bytes = bytes; p.off = off;
        p.bar_asp = tap_full_aspect(fmt, r.is_depth);
        p.cpy_asp = r.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        p.eff_lay = (r.cur_lay != VK_IMAGE_LAYOUT_UNDEFINED) ? r.cur_lay
            : (r.is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        p.reuse_idx = reuse_idx; p.reuse_buf = reuse_buf; p.use_dev = use_dev;
    }
    if (n == 0u) return;

    auto layout_stages = [](VkImageLayout lay, bool is_depth, bool is_pre) -> VkPipelineStageFlags {
        if (lay == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            return VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        if (lay == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL) {
            return (is_pre ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                           : (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)) |
                   VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        if (lay == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL || lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            return VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        (void)is_depth;
        return VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    };

    VkImageMemoryBarrier pre[kMaxBatch]{};
    VkImageMemoryBarrier post[kMaxBatch]{};
    uint32_t nb = 0u;
    VkPipelineStageFlags pre_src = 0u, post_dst = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const Prepared& p = items[i];
        if (p.eff_lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < nb; ++j) {
            if (pre[j].image == p.im &&
                pre[j].subresourceRange.baseMipLevel == p.base_mip &&
                pre[j].subresourceRange.baseArrayLayer == p.base_layer) {
                dup = true; break;
            }
        }
        if (dup) continue;
        pre[nb] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            p.eff_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, p.im,
            {p.bar_asp, p.base_mip, 1u, p.base_layer, 1u}};
        post[nb] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p.eff_lay,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, p.im,
            {p.bar_asp, p.base_mip, 1u, p.base_layer, 1u}};
        pre_src |= layout_stages(p.eff_lay, p.req.is_depth, true);
        post_dst |= layout_stages(p.eff_lay, p.req.is_depth, false);
        nb++;
    }
    if (nb > 0u || any_waw) {
        VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        if (any_waw) pre_src |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        CmdPipelineBarrier(cb, pre_src, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, any_waw ? 1u : 0u, any_waw ? &waw : nullptr, 0, nullptr, nb, nb ? pre : nullptr);
    }
    for (size_t i = 0u; i < n; ++i) {
        const Prepared& p = items[i];
        VkBufferImageCopy reg{};
        reg.bufferOffset = p.off;
        reg.imageSubresource = {p.cpy_asp, p.base_mip, p.base_layer, 1u};
        reg.imageExtent = {p.w, p.h, 1u};
        VkBuffer dst_buf = p.use_dev ? tap_dev_scratch[tap_dev_scratch_idx & 1u].buf : tap_staging_buf;
        CmdCopyImageToBuffer(cb, p.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf, 1, &reg);
    }
    if (nb > 0u) {
        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, post_dst,
                           0, 0, nullptr, 0, nullptr, nb, post);
    }
    for (size_t i = 0u; i < n; ++i) {
        const Prepared& p = items[i];
        TapCopyRec cr{};
        cr.rp_idx = p.req.rp_idx;
        cr.att_idx = p.req.att_idx;
        cr.tag = p.req.tag;
        cr.w = p.w; cr.h = p.h;
        cr.fmt = p.fmt; cr.bpp = p.bpp;
        cr.staging_off = p.off; cr.bytes = p.bytes;
        cr.in_dev_scratch = p.use_dev;
        if (p.reuse_idx != SIZE_MAX) {
            tap_frame.copies[p.reuse_idx] = std::move(cr);
            if (p.req.is_depth) tap_frame.id_depth_copy_idx = p.reuse_idx;
        } else {
            const size_t new_idx = tap_frame.copies.size();
            if (p.req.is_depth) tap_frame.id_depth_copy_idx = new_idx;
            if (p.req.overwrite_gbuf_slot) tap_frame.gbuf_copy_slot[p.req.att_idx] = new_idx;
            tap_frame.copies.push_back(std::move(cr));
        }
    }
}

void VkReplayEngine::tap_record_img_copy(VkCommandBuffer cb, uint32_t rp_idx, uint32_t att_idx, const char* tag, uint64_t view_id, VkImageLayout cur_lay, bool is_depth, bool overwrite_gbuf_slot) {
    TapImgCopyReq r{rp_idx, att_idx, tag, view_id, cur_lay, is_depth, overwrite_gbuf_slot};
    tap_record_img_copies(cb, &r, 1u);
}

void VkReplayEngine::tap_flush_deferred_gbuf_mask(VkCommandBuffer cb, uint32_t mask, bool pause_cr, const VkConditionalRenderingBeginInfoEXT* cr) {
    if (tap_frame.deferred_gbuf_cnt == 0u || mask == 0u) return;
    TapImgCopyReq reqs[SM_REPLAY_TAP_MAX_MRT + 1u];
    std::string tags[SM_REPLAY_TAP_MAX_MRT + 1u];
    size_t n = 0u;
    for (uint32_t i = 0u; i <= SM_REPLAY_TAP_MAX_MRT; ++i) {
        if ((mask & (1u << i)) == 0u) continue;
        auto& dg = tap_frame.deferred_gbuf[i];
        if (!dg.active) continue;
        tags[n] = dg.tag;
        reqs[n] = dg.req;
        auto vit = view_metas.find(dg.req.view_id);
        if (vit != view_metas.end()) {
            VkImage im = lookup(imgs, vit->second.img_id);
            if (im) reqs[n].cur_lay = get_img_layout_subres(im, vit->second.base_mip, vit->second.base_layer, dg.req.cur_lay);
        }
        reqs[n].tag = tags[n].c_str();
        dg.active = false;
        dg.img_id = 0ull;
        tap_frame.deferred_gbuf_cnt--;
        n++;
    }
    if (n == 0u) return;
    if (pause_cr && cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
    tap_record_img_copies(cb, reqs, n);
    if (pause_cr && cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, cr);
}

void VkReplayEngine::tap_flush_deferred_gbuf_img(VkCommandBuffer cb, uint64_t img_id, bool pause_cr, const VkConditionalRenderingBeginInfoEXT* cr) {
    if (tap_frame.deferred_gbuf_cnt == 0u || img_id == 0ull) return;
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i <= SM_REPLAY_TAP_MAX_MRT; ++i) {
        if (tap_frame.deferred_gbuf[i].active && tap_frame.deferred_gbuf[i].img_id == img_id) mask |= (1u << i);
    }
    if (mask) tap_flush_deferred_gbuf_mask(cb, mask, pause_cr, cr);
}

void VkReplayEngine::flush_pending_ind_ib_for_buf(uint64_t buf_id) {
    if (pending_ind_ib_epochs == 0u || buf_id == 0ull) return;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        auto& ep = pending_tap_epochs[s];
        if (ep.pending && !ep.pending_ind_ib_bufs.empty() && ep.pending_ind_ib_bufs.count(buf_id) != 0u) {
            auto bsi = buf_sizes.find(buf_id);
            if (bsi != buf_sizes.end() && bsi->second > 0ull && bsi->second <= (16ull << 20)) tap_dyn_ind_ib_bufs.insert(buf_id);
            (void)harvest_pending_tap_epoch(s, /*async_offload=*/true, /*allow_defer=*/false);
        }
    }
}

void VkReplayEngine::flush_pending_ind_ib_for_mem(uint64_t mem_id) {
    if (pending_ind_ib_epochs == 0u || mem_id == 0ull) return;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        auto& ep = pending_tap_epochs[s];
        if (ep.pending && !ep.pending_ind_ib_mems.empty() && ep.pending_ind_ib_mems.count(mem_id) != 0u) {
            for (uint64_t bid : ep.pending_ind_ib_bufs) {
                if (res_versions.buf_mem_id(bid) == mem_id) {
                    auto bsi = buf_sizes.find(bid);
                    if (bsi != buf_sizes.end() && bsi->second > 0ull && bsi->second <= (16ull << 20)) tap_dyn_ind_ib_bufs.insert(bid);
                }
            }
            (void)harvest_pending_tap_epoch(s, /*async_offload=*/true, /*allow_defer=*/false);
        }
    }
}

void VkReplayEngine::tap_snapshot_ds_before_mutate(uint64_t dsid) {
    if (!tap_cfg.asset_mrt_enabled || !tap_frame.active || dsid == 0ull) return;
    auto rit = tap_frame.ds_ref_draws.find(dsid);
    if (rit == tap_frame.ds_ref_draws.end() || rit->second.empty()) return;
    const uint64_t snap_id = 0x8000000000000000ull | (++tap_frame.ds_snap_seq);
    if (const CowDsBindings* dit = ds_img_views.find(dsid)) tap_frame.ds_snaps[snap_id] = *dit;
    for (const auto& pr : rit->second) {
        if (pr.first < tap_frame.draws.size() && pr.second < 4u) {
            tap_frame.draws[pr.first].bound_ds[pr.second] = snap_id;
        }
    }
    tap_frame.ds_ref_draws.erase(rit);
}

void VkReplayEngine::tap_copy_depth_for_id(VkCommandBuffer cb, uint32_t rp_idx, uint32_t draw_count, uint32_t color_count, bool is_dynamic, uint64_t dep_view_id, VkImageLayout dep_lay, bool update_primary_meta, uint64_t col0_img_id) {
    if (!dep_view_id || !CmdCopyImage) return;
    auto vit = view_metas.find(dep_view_id);
    if (vit == view_metas.end()) return;
    const ViewMeta& vm = vit->second;
    VkImage src_im = lookup(imgs, vm.img_id);
    auto imit = img_metas.find(vm.img_id);
    if (!src_im || imit == img_metas.end() || !imit->second.can_xfer_src || imit->second.samples > 1u) return;
    uint32_t w = std::max(1u, imit->second.w >> vm.base_mip);
    uint32_t h = std::max(1u, imit->second.h >> vm.base_mip);
    VkFormat fmt = imit->second.fmt;
    const bool need_legacy = !is_dynamic;

    TapIdDepthSnap snap{};
    if (update_primary_meta) {
        if (!ensure_tap_id_targets(w, h, fmt, need_legacy)) return;
        snap = TapIdDepthSnap{tap_id_depth_img, tap_id_depth_view, tap_id_rp, tap_id_fb, fmt, w, h};
    } else {
        if (!tap_id_img || !tap_id_view || tap_id_w != w || tap_id_h != h) {
            if (tap_frame.id_target_w != 0u && (tap_frame.id_target_w != w || tap_frame.id_target_h != h)) return;
            if (!ensure_tap_id_targets(w, h, fmt, need_legacy)) return;
        }
        auto existing = tap_frame.id_depth_snaps.find(vm.img_id);
        if (existing != tap_frame.id_depth_snaps.end() &&
            existing->second.w == w && existing->second.h == h && existing->second.fmt == fmt &&
            (!need_legacy || (existing->second.legacy_rp && existing->second.legacy_fb))) {
            snap = existing->second;
        } else if (vm.img_id == tap_frame.id_target_dep_img_id && tap_id_depth_img &&
                   tap_id_depth_fmt == fmt && (!need_legacy || (tap_id_rp && tap_id_fb))) {
            snap = TapIdDepthSnap{tap_id_depth_img, tap_id_depth_view, tap_id_rp, tap_id_fb, fmt, w, h};
        } else {
            auto slit = tap_frame.id_aux_depth_slots.find(vm.img_id);
            uint32_t slot = (slit != tap_frame.id_aux_depth_slots.end()) ? slit->second : (++tap_frame.id_aux_depth_next_slot);
            if (!ensure_tap_id_aux_depth(w, h, fmt, slot, need_legacy, snap)) return;
            tap_frame.id_aux_depth_slots[vm.img_id] = slot;
        }
    }
    VkImage dst_im = snap.img;

    VkImageAspectFlags asp = tap_full_aspect(fmt, true);
    VkImageLayout eff_lay = (dep_lay != VK_IMAGE_LAYOUT_UNDEFINED) ? dep_lay : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkImageMemoryBarrier pre[2]{};
    uint32_t pre_cnt = 0;
    if (eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        pre[pre_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            eff_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, src_im,
            {asp, vm.base_mip, 1u, vm.base_layer, 1u}};
    }
    pre[pre_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dst_im,
        {asp, 0u, 1u, 0u, 1u}};
    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, 0, nullptr, 0, nullptr, pre_cnt, pre);

    VkImageCopy ic{};
    ic.srcSubresource = {asp, vm.base_mip, vm.base_layer, 1u};
    ic.dstSubresource = {asp, 0u, 0u, 1u};
    ic.extent = {w, h, 1u};
    CmdCopyImage(cb, src_im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

    VkImageMemoryBarrier post[2]{};
    uint32_t post_cnt = 0;
    if (eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        post[post_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, eff_lay,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, src_im,
            {asp, vm.base_mip, 1u, vm.base_layer, 1u}};
    }
    post[post_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dst_im,
        {asp, 0u, 1u, 0u, 1u}};
    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       0, 0, nullptr, 0, nullptr, post_cnt, post);

    tap_frame.id_depth_snaps[vm.img_id] = snap;
    if (update_primary_meta) {
        if (!tap_frame.id_target_gbuf_closed) tap_frame.id_target_rp = rp_idx;
        if (draw_count > tap_frame.id_target_draws) tap_frame.id_target_draws = draw_count;
        if (color_count > tap_frame.id_target_max_cc) tap_frame.id_target_max_cc = color_count;
        tap_frame.id_target_dep_img_id = vm.img_id;
        if (col0_img_id != 0ull) tap_frame.id_target_col0_img_id = col0_img_id;
        tap_frame.id_target_is_dynamic = is_dynamic;
        tap_frame.id_target_w = w;
        tap_frame.id_target_h = h;
        tap_frame.id_target_depth_fmt = fmt;
    } else if (tap_frame.id_target_rp == UINT32_MAX) {
        tap_frame.id_target_rp = rp_idx;
        tap_frame.id_target_is_dynamic = is_dynamic;
        tap_frame.id_target_w = w;
        tap_frame.id_target_h = h;
        tap_frame.id_target_depth_fmt = fmt;
    }
}

void VkReplayEngine::tap_on_rp_end(VkCommandBuffer cb) {
    if (!tap_frame.active || tap_frame.pass_mode != TapPassMode::NORMAL || !tap_frame.in_rp) return;
    if (tap_frame.cur_rp_idx >= tap_frame.rps.size()) return;
    const SmReplayTapRpLog& rp = tap_frame.rps[tap_frame.cur_rp_idx];
    const bool is_gbuf = sm_replay_tap_is_gbuf_candidate(rp, tap_cfg);
    const bool is_preui = (!tap_frame.preui_captured && sm_replay_tap_is_preui_candidate(rp, tap_cfg));

    // Track the primary GBuffer depth target (preferring higher resolution & MRT count) and update
    // tap_id_depth_img after EVERY opaque geometry bucket sharing that same depth image so ID-Pass
    // sees the complete final visible depth of all buckets (static world + characters + foliage + hair).
    // Close the auto GBuffer BasePass window once a single-RT blended HDR lighting pass writes to col0
    // (e.g. UE5 SceneColor deferred lighting before post-lighting SingleLayerWater), so post-lighting MRT
    // passes cannot hijack primary_gbuf_rp or overwrite unlit SceneColor.
    if (tap_cfg.gbuf_rp < 0 && !is_gbuf && !tap_frame.id_target_gbuf_closed &&
        tap_frame.id_target_col0_img_id != 0ull && rp.color_count == 1u && rp.any_blend &&
        rp.col0_img_id == tap_frame.id_target_col0_img_id &&
        (rp.color_fmts[0] == (uint32_t)VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
         rp.color_fmts[0] == (uint32_t)VK_FORMAT_R16G16B16A16_SFLOAT)) {
        tap_frame.id_target_gbuf_closed = true;
    }

    const bool same_primary_depth = (tap_frame.id_target_dep_img_id != 0 &&
                                     rp.dep_img_id == tap_frame.id_target_dep_img_id &&
                                     rp.width == tap_frame.id_target_w && rp.height == tap_frame.id_target_h);
    const bool same_primary_col0 = (tap_frame.id_target_col0_img_id != 0 &&
                                    rp.col0_img_id == tap_frame.id_target_col0_img_id &&
                                    rp.width == tap_frame.id_target_w && rp.height == tap_frame.id_target_h);
    // VisBuffer / Nanite / Micropolygon material-resolve RP writes the same GBuffer col0 while testing
    // against a separate MaterialDepth buffer; keep primary SceneDepth intact and snapshot aux depth for ID-Pass.
    const bool is_visbuf_resolve_gbuf = (is_gbuf && !same_primary_depth && same_primary_col0 &&
                                         rp.color_count >= 4u && tap_frame.id_target_max_cc >= 4u);
    const bool is_better_gbuf = (is_gbuf && !is_visbuf_resolve_gbuf && !tap_frame.id_target_gbuf_closed &&
                                 (tap_frame.id_target_rp == UINT32_MAX ||
                                  (tap_cfg.gbuf_rp < 0 &&
                                   ((uint64_t)rp.width * rp.height > (uint64_t)tap_frame.id_target_w * tap_frame.id_target_h ||
                                    ((uint64_t)rp.width * rp.height == (uint64_t)tap_frame.id_target_w * tap_frame.id_target_h &&
                                     rp.color_count > tap_frame.id_target_max_cc)))));
    if (is_better_gbuf) {
        tap_frame.id_depth_snaps.clear();
        tap_frame.id_aux_depth_slots.clear();
        tap_frame.id_aux_depth_next_slot = 0u;
    }
    const bool is_same_gbuf_bucket = (is_gbuf && same_primary_depth &&
                                      (rp.any_depth_write || rp.color_count >= tap_frame.id_target_max_cc));
    const bool need_7mrt_id_depth = (tap_cfg.asset_mrt_enabled && tap_frame.inline_7mrt_rps.count(rp.rp_idx) != 0);
    const bool need_id_pass_depth = ((!tap_cfg.asset_mrt_enabled && (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled)) || need_7mrt_id_depth);
    const bool is_primary_depth_update = (is_better_gbuf || (is_same_gbuf_bucket && !tap_frame.id_target_gbuf_closed));
    const bool want_depth_snap = is_primary_depth_update || is_same_gbuf_bucket || is_visbuf_resolve_gbuf || need_7mrt_id_depth;
    const bool skip_inline_id_depth = (!tap_cfg.asset_mrt_enabled && tap_cfg.id_pass_enabled &&
                                       !tap_cfg.auto_roi_enabled && !tap_cfg.dual_hide_enabled &&
                                       rp.is_dynamic && tap_frame.inline_draw_only_rps.count(rp.rp_idx) != 0);
    if (need_id_pass_depth && !skip_inline_id_depth && tap_frame.cur_dep_view != 0 && want_depth_snap) {
        const bool upd_primary = is_primary_depth_update && !need_7mrt_id_depth;
        const bool upd_col0 = is_better_gbuf || tap_frame.id_target_col0_img_id == 0ull;
        tap_copy_depth_for_id(cb, rp.rp_idx, rp.draw_count, rp.color_count, rp.is_dynamic,
                              tap_frame.cur_dep_view, tap_frame.cur_dep_layout,
                              upd_primary, upd_col0 ? rp.col0_img_id : 0ull);
    } else if (skip_inline_id_depth && is_primary_depth_update && rp.draw_count > tap_frame.id_target_draws) {
        tap_frame.id_target_draws = rp.draw_count;
    }
    if (is_better_gbuf && rp.dep_img_id != 0) {
        tap_frame.id_target_rp = rp.rp_idx;
        tap_frame.id_target_dep_img_id = rp.dep_img_id;
        if (rp.col0_img_id != 0ull) tap_frame.id_target_col0_img_id = rp.col0_img_id;
        tap_frame.id_target_is_dynamic = rp.is_dynamic;
        tap_frame.id_target_w = rp.width;
        tap_frame.id_target_h = rp.height;
        tap_frame.id_target_depth_fmt = (VkFormat)rp.depth_fmt;
        if (rp.color_count > tap_frame.id_target_max_cc) tap_frame.id_target_max_cc = rp.color_count;
    } else if ((is_visbuf_resolve_gbuf || (is_gbuf && same_primary_depth)) &&
               !tap_frame.id_target_gbuf_closed && rp.color_count >= tap_frame.id_target_max_cc) {
        tap_frame.id_target_rp = rp.rp_idx;
        if (rp.color_count > tap_frame.id_target_max_cc) tap_frame.id_target_max_cc = rp.color_count;
    }
    const bool primary_gbuf_mrt = (tap_cfg.gbuf_rp >= 0) ? is_gbuf
        : (is_gbuf && !tap_frame.id_target_gbuf_closed &&
           (tap_frame.id_target_dep_img_id == 0 ||
            ((same_primary_depth || is_visbuf_resolve_gbuf || is_better_gbuf) &&
             rp.color_count >= tap_frame.id_target_max_cc)));
    // Invalidate any premature auto Pre-UI lock captured before a later primary GBuffer bucket.
    if (tap_cfg.preui_enabled && tap_cfg.preui_rp < 0 && primary_gbuf_mrt) {
        tap_frame.preui_captured = false;
    }
    const bool need_gbuf_copy = (tap_cfg.gbuf_enabled && primary_gbuf_mrt);
    const bool need_roi_depth_only = (!need_gbuf_copy && tap_cfg.auto_roi_enabled && !tap_frame.id_target_gbuf_closed && (is_better_gbuf || is_same_gbuf_bucket));
    if (need_gbuf_copy) {
        if (tap_frame.id_target_dep_img_id == 0) {
            tap_frame.id_target_dep_img_id = rp.dep_img_id;
            if (rp.col0_img_id != 0ull) tap_frame.id_target_col0_img_id = rp.col0_img_id;
            tap_frame.id_target_w = rp.width;
            tap_frame.id_target_h = rp.height;
            tap_frame.id_target_max_cc = rp.color_count;
            tap_frame.id_target_rp = rp.rp_idx;
        }
        const bool reuse = (tap_cfg.gbuf_rp < 0);
        static const bool kNoDeferGbuf = (getenv("SMRAST_NO_DEFER_GBUF") != nullptr && atoi(getenv("SMRAST_NO_DEFER_GBUF")) != 0);
        const bool defer_ok = (reuse && !kNoDeferGbuf && rp.is_dynamic && !tap_frame.cur_rp_suspended);
        const bool has_dep_already = (tap_frame.id_depth_copy_idx != UINT64_MAX) || tap_frame.deferred_gbuf[SM_REPLAY_TAP_MAX_MRT].active;
        char tags[SM_REPLAY_TAP_MAX_MRT][32];
        TapImgCopyReq batch_reqs[SM_REPLAY_TAP_MAX_MRT + 1u];
        size_t nb_reqs = 0u;
        auto stage_or_queue = [&](uint32_t slot_idx, uint32_t att_idx, const char* tag_s, uint64_t vid, VkImageLayout lay, bool is_dep) {
            if (!vid) return;
            if (defer_ok && lay != VK_IMAGE_LAYOUT_GENERAL) {
                auto vit = view_metas.find(vid);
                if (vit != view_metas.end()) {
                    auto imit = img_metas.find(vit->second.img_id);
                    if (imit != img_metas.end() && imit->second.can_xfer_src && imit->second.samples <= 1u) {
                        auto& dg = tap_frame.deferred_gbuf[slot_idx];
                        if (!dg.active) tap_frame.deferred_gbuf_cnt++;
                        dg.active = true;
                        dg.img_id = vit->second.img_id;
                        dg.tag = tag_s;
                        dg.req = {rp.rp_idx, att_idx, dg.tag.c_str(), vid, lay, is_dep, true};
                        return;
                    }
                }
            }
            if (tap_frame.deferred_gbuf[slot_idx].active) {
                tap_frame.deferred_gbuf[slot_idx].active = false;
                tap_frame.deferred_gbuf[slot_idx].img_id = 0ull;
                tap_frame.deferred_gbuf_cnt--;
            }
            batch_reqs[nb_reqs++] = {rp.rp_idx, att_idx, tag_s, vid, lay, is_dep, reuse};
        };
        if (is_better_gbuf && tap_frame.deferred_gbuf_cnt > 0u) {
            for (uint32_t i = tap_frame.cur_col_cnt; i < SM_REPLAY_TAP_MAX_MRT; ++i) {
                if (tap_frame.deferred_gbuf[i].active) {
                    tap_frame.deferred_gbuf[i].active = false;
                    tap_frame.deferred_gbuf[i].img_id = 0ull;
                    tap_frame.deferred_gbuf_cnt--;
                }
            }
        }
        for (uint32_t i = 0; i < tap_frame.cur_col_cnt && i < SM_REPLAY_TAP_MAX_MRT; ++i) {
            snprintf(tags[i], sizeof(tags[i]), "gbuf_col%u", i);
            stage_or_queue(i, i, tags[i], tap_frame.cur_col_views[i], tap_frame.cur_col_layouts[i], false);
        }
        if (tap_frame.cur_dep_view && (!is_visbuf_resolve_gbuf || !has_dep_already)) {
            stage_or_queue(SM_REPLAY_TAP_MAX_MRT, SM_REPLAY_TAP_ATT_DEPTH, "gbuf_depth", tap_frame.cur_dep_view, tap_frame.cur_dep_layout, true);
        }
        if (tap_frame.deferred_gbuf_cnt > 0u) {
            tap_frame.deferred_gbuf_col_cnt = tap_frame.id_target_max_cc ? tap_frame.id_target_max_cc : tap_frame.cur_col_cnt;
            tap_frame.deferred_gbuf_w = tap_frame.id_target_w ? tap_frame.id_target_w : rp.width;
            tap_frame.deferred_gbuf_h = tap_frame.id_target_h ? tap_frame.id_target_h : rp.height;
            tap_frame.deferred_gbuf_dep_img_id = tap_frame.id_target_dep_img_id ? tap_frame.id_target_dep_img_id : rp.dep_img_id;
            tap_frame.deferred_gbuf_col0_img_id = tap_frame.id_target_col0_img_id ? tap_frame.id_target_col0_img_id : rp.col0_img_id;
        }
        if (nb_reqs > 0u) tap_record_img_copies(cb, batch_reqs, nb_reqs);
    } else if (need_roi_depth_only && tap_frame.cur_dep_view) {
        tap_record_img_copy(cb, rp.rp_idx, SM_REPLAY_TAP_ATT_DEPTH, "gbuf_depth", tap_frame.cur_dep_view, tap_frame.cur_dep_layout, true, true);
    }
    // In auto Pre-UI mode, only capture full-res post-GBuffer 2D passes (overwrite in-place until first blended UI pass)
    if (is_preui && !primary_gbuf_mrt && tap_frame.cur_col_cnt > 0 && tap_frame.cur_col_views[0]) {
        bool ok_preui = (tap_cfg.preui_rp >= 0) ||
                        (rp.width >= 1280u && rp.height >= 720u &&
                         (tap_frame.id_target_rp == UINT32_MAX || rp.rp_idx > tap_frame.id_target_rp));
        if (ok_preui) {
            tap_record_img_copy(cb, rp.rp_idx, SM_REPLAY_TAP_ATT_PREUI, "preui",
                                tap_frame.cur_col_views[0], tap_frame.cur_col_layouts[0], false, (tap_cfg.preui_rp < 0));
            if (tap_cfg.preui_rp >= 0 || rp.any_blend) tap_frame.preui_captured = true;
        }
    }
}

void VkReplayEngine::poll_completed_tap_epochs() {
    const uint64_t rns = prof_tap_resolve_ns.exchange(0ull, std::memory_order_relaxed);
    if (rns > 0ull) prof_tap_resolve_ms += static_cast<double>(rns) * 1e-6;
    VkSemaphore rsem = readback_sem();
    if (!GetSemaphoreCounterValue || !rsem || device_lost) return;
    bool any_pending = false;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        if (pending_tap_epochs[s].pending && !smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[s].state)) {
            any_pending = true;
            break;
        }
    }
    if (!any_pending) return;
    uint64_t cur = 0ull;
    if (GetSemaphoreCounterValue(dev, rsem, &cur) != VK_SUCCESS) return;
    if (cur > last_present_waited_val) last_present_waited_val = cur;
    uint32_t order[kTapRbSlots];
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        const auto& ep = pending_tap_epochs[s];
        if (ep.pending && !smrast::tap::tap_epoch_is_faulted(ep.state) && ep.wait_sem_val <= cur) {
            order[cnt++] = s;
        }
    }
    for (uint32_t i = 1u; i < cnt; ++i) {
        const uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u && (pending_tap_epochs[key].fid < pending_tap_epochs[order[j - 1u]].fid ||
                          (pending_tap_epochs[key].fid == pending_tap_epochs[order[j - 1u]].fid &&
                           pending_tap_epochs[key].wait_sem_val < pending_tap_epochs[order[j - 1u]].wait_sem_val))) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        (void)harvest_pending_tap_epoch(order[i], /*async_offload=*/true, /*allow_defer=*/true);
    }
}

bool VkReplayEngine::harvest_pending_tap_epoch(uint32_t slot, bool async_offload, bool allow_defer) {
    if (slot >= active_tap_rb_slots) return false;
    PendingTapAssetEpoch& ep = pending_tap_epochs[slot];
    if (smrast::tap::tap_epoch_is_faulted(ep.state)) return false;
    if (!ep.pending) return true;
    const uint8_t* slot_ptr = rb_ring[slot].ptr;
    for (int stage = 0; stage < 2; ++stage) {
        // Wait for GPU completion BEFORE clearing pending or touching slot memory (N01).
        if (VkSemaphore rsem = readback_sem(); ep.wait_sem_val > 0ull && WaitSemaphores && rsem && ep.wait_sem_val > last_present_waited_val) {
            if (device_lost) {
                if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) { ep.pending_ind_ib_bufs.clear(); ep.pending_ind_ib_mems.clear(); if (pending_ind_ib_epochs > 0u) pending_ind_ib_epochs--; }
                ep.state = smrast::tap::TapEpochState::FaultedLeaked;
                sync_faulted = true;
                return false;
            }
            const auto hwt0 = std::chrono::steady_clock::now();
            VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &rsem, &ep.wait_sem_val};
            VkResult wr = WaitSemaphores(dev, &swi, 30000000000ull);
            prof_tap_harvest_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hwt0).count();
            if (wr != VK_SUCCESS) {
                // Quarantine slot permanently: NEVER clear ep.pending or reuse/destroy rb_ring[slot]!
                ep.state = smrast::tap::TapEpochState::FaultedLeaked;
                sync_faulted = true;
                fprintf(stderr, "[replay] ERROR: harvest_pending_tap_epoch(slot=%u fid=%llu) WaitSemaphores r=%d (slot quarantined)\n",
                        slot, (unsigned long long)ep.fid, (int)wr);
                if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) { ep.pending_ind_ib_bufs.clear(); ep.pending_ind_ib_mems.clear(); if (pending_ind_ib_epochs > 0u) pending_ind_ib_epochs--; }
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                return false;
            }
            if (ep.wait_sem_val > last_present_waited_val) last_present_waited_val = ep.wait_sem_val;
        }
        ep.state = smrast::tap::TapEpochState::Complete;
        slot_ptr = rb_ring[slot].ptr;
        if (!slot_ptr || ep.w == 0u || ep.h == 0u) {
            if (ep.write_draws_jsonl && !ep.tap_dir.empty()) {
                char jpath[512];
                snprintf(jpath, sizeof(jpath), "%s/f%06llu_draws.jsonl", ep.tap_dir.c_str(), (unsigned long long)ep.fid);
                tap_writer.enqueue_atomic_text(
                    jpath, sm_replay_tap_format_draws_jsonl(ep.draws, asset_index.empty() ? nullptr : &asset_index));
            }
            if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) { ep.pending_ind_ib_bufs.clear(); ep.pending_ind_ib_mems.clear(); if (pending_ind_ib_epochs > 0u) pending_ind_ib_epochs--; }
            ep.pending = false;
            ep.state = smrast::tap::TapEpochState::Free;
            return true;
        }
        if (!ep.ib_miss_copies.empty()) {
            const uint8_t* ib_base = ep.ib_miss_from_aux ? tap_ib_miss_ring[slot].ptr : slot_ptr;
            if (ib_base) {
                for (const auto& mc : ep.ib_miss_copies) {
                    const uint8_t* ptr = ib_base + mc.rb_off;
                    IbSliceTag tag{};
                    if (mc.key.idx_type) {
                        const uint32_t* hd = reinterpret_cast<const uint32_t*>(ptr);
                        const uint32_t* tl = mc.tail_n ? (hd + mc.head_n) : nullptr;
                        tag.hash = sm_asset_hash_ib_head_tail_u32(hd, mc.head_n, tl, mc.tail_n, mc.key.idx_cnt);
                    } else {
                        const uint16_t* hd = reinterpret_cast<const uint16_t*>(ptr);
                        const uint16_t* tl = mc.tail_n ? (hd + mc.head_n) : nullptr;
                        tag.hash = sm_asset_hash_ib_head_tail_u16(hd, mc.head_n, tl, mc.tail_n, mc.key.idx_cnt);
                    }
                    if (tag.hash != 0ull) {
                        stat_asset_ib_hashed++;
                        if (mc.key.idx_cnt >= 48u) {
                            tag.lookup = lookup_ib_tag_o1(tag.hash);
                            tag.asset_id = tag.lookup.unique_asset_id;
                            if (tag.lookup.hit) stat_asset_ib_hits++;
                        }
                    }
                    ib_slice_cache[mc.key] = tag;
                    ib_slice_cached_bufs.insert(mc.key.ib_id);
                }
                ep.ib_miss_total += ep.ib_miss_copies.size();
            }
            ep.ib_miss_copies.clear();
            ep.ib_miss_from_aux = false;
        }
        if (stage == 0 && !ep.pending_ind_ib.empty()) {
            std::vector<IbMissCopyRec> new_misses;
            std::unordered_set<IbSliceKey, IbSliceKeyHash> seen_m;
            VkDeviceSize aux_off = 0ull;
            ep.pending_ib_draws.reserve(ep.pending_ib_draws.size() + ep.pending_ind_ib.size());
            for (const auto& pi : ep.pending_ind_ib) {
                if (pi.draw_vec_idx >= ep.draws.size() || pi.rb_off + 20ull > rb_ring[slot].cap) continue;
                uint32_t w[5]{};
                std::memcpy(w, slot_ptr + pi.rb_off, 20u);
                const uint32_t idx_cnt = w[0], inst_cnt = w[1], first_idx = w[2];
                if (idx_cnt < 3u || inst_cnt == 0u) continue;
                const uint32_t tbit = (pi.ib_type == 1u) ? 1u : 0u;
                const uint64_t boff = pi.ib_off + (uint64_t)first_idx * (tbit ? 4ull : 2ull);
                const IbSliceKey key{pi.ib_buf_id, boff, idx_cnt, tbit, pi.ib_buf_ver};
                auto cit = ib_slice_cache.find(key);
                if (cit != ib_slice_cache.end()) {
                    apply_ib_tag_to_draw(ep.draws[pi.draw_vec_idx], cit->second);
                    continue;
                }
                ep.pending_ib_draws.push_back({pi.draw_vec_idx, key});
                if (!seen_m.insert(key).second) continue;
                const uint64_t elem_sz = tbit ? 4ull : 2ull;
                const uint64_t need_ib = (uint64_t)idx_cnt * elem_sz;
                const uint32_t head_n = std::min<uint32_t>(idx_cnt, 256u);
                const uint32_t tail_start = (idx_cnt > 256u) ? std::max<uint32_t>(256u, idx_cnt - 64u) : idx_cnt;
                const uint32_t tail_n = idx_cnt - tail_start;
                auto snit = ep.ib_rb_snap_off.find(key.ib_id);
                if (snit != ep.ib_rb_snap_off.end()) {
                    const uint64_t base_off = snit->second;
                    if (boff <= rb_ring[slot].cap - base_off && need_ib <= rb_ring[slot].cap - base_off - boff) {
                        const uint8_t* ptr = slot_ptr + base_off + boff;
                        IbSliceTag tag{};
                        if (tbit) {
                            const uint32_t* hd = reinterpret_cast<const uint32_t*>(ptr);
                            const uint32_t* tl = tail_n ? (hd + tail_start) : nullptr;
                            tag.hash = sm_asset_hash_ib_head_tail_u32(hd, head_n, tl, tail_n, idx_cnt);
                        } else {
                            const uint16_t* hd = reinterpret_cast<const uint16_t*>(ptr);
                            const uint16_t* tl = tail_n ? (hd + tail_start) : nullptr;
                            tag.hash = sm_asset_hash_ib_head_tail_u16(hd, head_n, tl, tail_n, idx_cnt);
                        }
                        if (tag.hash != 0ull) {
                            stat_asset_ib_hashed++;
                            if (idx_cnt >= 48u) {
                                tag.lookup = lookup_ib_tag_o1(tag.hash);
                                tag.asset_id = tag.lookup.unique_asset_id;
                                if (tag.lookup.hit) stat_asset_ib_hits++;
                            }
                        }
                        ib_slice_cache[key] = tag;
                        ib_slice_cached_bufs.insert(key.ib_id);
                        ep.ib_miss_total++;
                    }
                    continue;
                }
                if (get_buf_content_ver(key.ib_id) != pi.ib_buf_ver) continue;
                VkBuffer vk_ib = lookup(bufs, key.ib_id);
                auto bsit = buf_sizes.find(key.ib_id);
                if (!vk_ib || bsit == buf_sizes.end() || boff > bsit->second || need_ib > bsit->second - boff) continue;
                const VkDeviceSize copy_bytes = (VkDeviceSize)(head_n + tail_n) * elem_sz;
                new_misses.push_back({key, vk_ib, head_n, tail_start, tail_n, aux_off});
                aux_off += (copy_bytes + 15ull) & ~15ull;
            }
            ep.pending_ind_ib.clear();
            if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) { ep.pending_ind_ib_bufs.clear(); ep.pending_ind_ib_mems.clear(); if (pending_ind_ib_epochs > 0u) pending_ind_ib_epochs--; }
            if (!new_misses.empty() && aux_off > 0ull && CmdCopyBuffer &&
                seen_mq && !schedule_single_queue && WaitSemaphores && readback_sem() &&
                ensure_slot_buf(tap_ib_miss_ring[slot], aux_off)) {
                VkBuffer aux_dst = tap_ib_miss_ring[slot].buf;
                auto ticket = submit_mq_readback_cmd([&](VkCommandBuffer cbuf) {
                    for (const auto& mc : new_misses) {
                        const VkDeviceSize esz = mc.key.idx_type ? 4ull : 2ull;
                        VkBufferCopy bcs[2]{};
                        uint32_t nbc = 1u;
                        bcs[0] = {mc.key.byte_off, mc.rb_off, (VkDeviceSize)mc.head_n * esz};
                        if (mc.tail_n > 0u) {
                            bcs[1] = {mc.key.byte_off + (VkDeviceSize)mc.tail_start * esz,
                                      mc.rb_off + (VkDeviceSize)mc.head_n * esz,
                                      (VkDeviceSize)mc.tail_n * esz};
                            nbc = 2u;
                        }
                        CmdCopyBuffer(cbuf, mc.vk_buf, aux_dst, nbc, bcs);
                    }
                }, /*wait_all_lanes=*/false);
                if (ticket) {
                    if (tap_rb_sem) {
                        require_upload_rb_wait(*ticket);
                        require_render_rb_wait(*ticket);
                    }
                    ep.ib_miss_copies = std::move(new_misses);
                    ep.ib_miss_from_aux = true;
                    ep.wait_sem_val = *ticket;
                    ep.state = smrast::tap::TapEpochState::Submitted;
                    if (allow_defer) return true;
                    continue;
                }
            }
        }
        break;
    }
    if (!ep.pending_ib_draws.empty()) {
        for (const auto& pd : ep.pending_ib_draws) {
            if (pd.draw_vec_idx >= ep.draws.size()) continue;
            auto& dm = ep.draws[pd.draw_vec_idx];
            if (dm.ib_slice_hash != 0ull) continue;
            auto cit = ib_slice_cache.find(pd.key);
            if (cit != ib_slice_cache.end()) {
                apply_ib_tag_to_draw(dm, cit->second);
            }
        }
    }
    const size_t px_cnt = static_cast<size_t>(ep.w) * static_cast<size_t>(ep.h);

    uint32_t gpu_red_cov = 0u, gpu_red_uniq = 0u, gpu_red_ovf = 0u, gpu_red_draw = 0u, gpu_red_prov = 0u;
    if (ep.run_gpu_reduce && tap_reduce_ptr[slot]) {
        TapReduceHeader rh{};
        std::memcpy(&rh, tap_reduce_ptr[slot], sizeof(rh));
        gpu_red_cov = rh.total_covered_px;
        gpu_red_uniq = rh.unique_entry_count;
        gpu_red_ovf = rh.table_overflow_px;
        gpu_red_draw = rh.draw_covered_px;
        gpu_red_prov = rh.prov_covered_px;
    }

    // Snapshot immutable bundle metadata on the main thread; worker only reads ep_ptr, slot_ptr (guarded), and read-only asset_index.
    smrast::tap::TapBundleEmitInput bin_tpl{};
    bin_tpl.out_dir = ep.tap_dir;
    bin_tpl.frame_id = ep.fid;
    bin_tpl.width = ep.w;
    bin_tpl.height = ep.h;
    bin_tpl.export_previews = tap_cfg.export_previews;
    bin_tpl.export_format = static_cast<smrast::tap::TapExportFormat>(tap_cfg.export_format);
    bin_tpl.backend = smrast::tap::detect_visibility_backend(active_icd_path, active_device_name);
    bin_tpl.icd_path = active_icd_path;
    bin_tpl.device_name = active_device_name;
    bin_tpl.trace_dir = active_trace_dir;
    if (smas02_index.is_open()) {
        const auto& sinfo = smas02_index.info();
        bin_tpl.snapshot.snapshot_format = "SMAS02";
        bin_tpl.snapshot.snapshot_digest = sinfo.sha256_hex;
        bin_tpl.snapshot.game_id = sinfo.game_id;
        bin_tpl.snapshot.build_id = sinfo.build_id;
        bin_tpl.snapshot.database_revision = sinfo.database_revision;
        bin_tpl.snapshot.asset_count = sinfo.asset_count;
        bin_tpl.snapshot.group_count = sinfo.group_count;
        bin_tpl.snapshot.snapshot_path = resolver_ctx.frozen ? resolver_ctx.cas_uri : tap_cfg.asset_index_path;
    } else {
        bin_tpl.snapshot.snapshot_format = asset_index.empty() ? "none" : "SMAS01_LEGACY";
        bin_tpl.snapshot.asset_count = asset_index.asset_count();
        bin_tpl.snapshot.snapshot_path = tap_cfg.asset_index_path;
    }
    const SmAssetIndex* asset_idx_ptr = asset_index.empty() ? nullptr : &asset_index;
    const SmAssetIndex* resolve_idx_ptr = asset_index.asset_count() > 0u ? &asset_index : nullptr;
    const uint64_t fid_val = ep.fid;
    char man_buf[128];
    std::snprintf(man_buf, sizeof(man_buf), "f%06llu_manifest.json", (unsigned long long)fid_val);
    const std::string man_key = ep.tap_dir + "/" + man_buf;

    auto ep_ptr = std::make_shared<PendingTapAssetEpoch>(std::move(ep));
    ep = PendingTapAssetEpoch{};
    ep.pending = false;
    ep.state = smrast::tap::TapEpochState::Free;
    ep.wait_sem_val = 0ull;

    std::shared_ptr<void> rb_guard = acquire_rb_slot_guard(slot);
    auto run_resolve_and_build = [this, slot, slot_ptr, px_cnt, ep_ptr, rb_guard,
                                  bin_tpl = std::move(bin_tpl), asset_idx_ptr, resolve_idx_ptr,
                                  gpu_red_cov, gpu_red_uniq, gpu_red_ovf, gpu_red_draw, gpu_red_prov,
                                  async_offload](
                                     uint32_t exr_threads, std::string& err_out,
                                     uint64_t& files_out, uint64_t& bytes_out) mutable -> bool {
        std::vector<smrast::tap::AsyncTapWriter::Job> tx_planes;
        smrast::tap::AsyncTapWriter::Job commit_job{};
        bool has_bundle = false;
        std::unique_ptr<TapResolveScratch> rscr;
        {
            std::lock_guard<std::mutex> lk(tap_resolve_pool_mu);
            if (!tap_resolve_pool.empty()) { rscr = std::move(tap_resolve_pool.back()); tap_resolve_pool.pop_back(); }
        }
        if (!rscr) rscr = std::make_unique<TapResolveScratch>();
        struct ScratchReturn {
            VkReplayEngine* e; std::unique_ptr<TapResolveScratch>& s;
            ~ScratchReturn() {
                if (!s) return;
                std::lock_guard<std::mutex> lk(e->tap_resolve_pool_mu);
                if (e->tap_resolve_pool.size() < 4u) e->tap_resolve_pool.push_back(std::move(s));
            }
        } _sr_guard{this, rscr};
        {
            const PendingTapAssetEpoch& cep = *ep_ptr;
            const uint32_t* asset_u32 = reinterpret_cast<const uint32_t*>(slot_ptr);
            auto& draw_ids = rscr->draw_ids;
            draw_ids.resize(px_cnt);
            sm_replay_tap_unpack_id_rgba8(slot_ptr + cep.draw_off, px_cnt, draw_ids.data());
            if (cep.draw_ids_7mrt.size() == px_cnt) {
                for (size_t i = 0; i < px_cnt; ++i) {
                    if (draw_ids[i] == SM_REPLAY_TAP_NO_DRAW && cep.draw_ids_7mrt[i] != SM_REPLAY_TAP_NO_DRAW) {
                        draw_ids[i] = cep.draw_ids_7mrt[i];
                    }
                }
            }
            std::unordered_map<uint64_t, const uint32_t*> rt_prov_pixels;
            for (const auto& kv : cep.rt_img_rb_off) {
                rt_prov_pixels[kv.first] = reinterpret_cast<const uint32_t*>(slot_ptr + kv.second);
            }

            // Section 5.2 (v2:309): Resolve pixels strictly against epoch-frozen snapshots captured at submit time!
            const auto rt0 = std::chrono::steady_clock::now();
            auto& pixel_asset_hashes = rscr->pixel_asset_hashes;
            auto& pixel_prov_u8 = rscr->pixel_prov_u8;
            auto& pixel_asset_ids = rscr->pixel_asset_ids;
            auto& pixel_group_ids = rscr->pixel_group_ids;
            auto& pixel_img_ids = rscr->pixel_img_ids;
            std::unordered_map<uint64_t, smrast::tap::ImageLegendMeta> used_legend_meta;
            used_legend_meta.reserve(512u);
            struct CowResolveCtx {
                const PendingTapAssetEpoch* ep;
                const smrast::asset::Smas02MmapIndex* smas02;
                std::unordered_map<uint64_t, smrast::tap::ImageLegendMeta>* legend;
                std::unordered_map<uint64_t, SmTapImgMetaInfo> img_cache;
                uint64_t last_dsid = 0ull;
                const CowDsBindings* last_ds = nullptr;
            } rctx{&cep, &smas02_index, &used_legend_meta, {}, 0ull, nullptr};
            rctx.img_cache.reserve(512u);
            auto cb_ds = [](void* vc, uint64_t dsid, uint32_t bind_i, uint32_t idx) -> uint64_t {
                auto* rc = static_cast<CowResolveCtx*>(vc);
                const CowDsBindings* b = nullptr;
                if (dsid == rc->last_dsid) {
                    b = rc->last_ds;
                } else {
                    if ((dsid & 0x8000000000000000ull) != 0ull) {
                        auto it = rc->ep->ds_snaps.find(dsid);
                        b = (it != rc->ep->ds_snaps.end()) ? &it->second : nullptr;
                    } else {
                        b = rc->ep->frozen_ds_snap.find(dsid);
                    }
                    rc->last_dsid = dsid;
                    rc->last_ds = b;
                }
                if (!b) return 0ull;
                const CowPagedU64* arr = b->find(bind_i);
                if (!arr) return 0ull;
                const uint64_t vid = arr->get(idx);
                if (vid == 0ull) return 0ull;
                const uint64_t* iid = rc->ep->frozen_view_to_img_snap.find(vid);
                return iid ? *iid : 0ull;
            };
            auto cb_img = [](void* vc, uint64_t img_id, SmTapImgMetaInfo& out) -> bool {
                auto* rc = static_cast<CowResolveCtx*>(vc);
                auto cit = rc->img_cache.find(img_id);
                if (cit != rc->img_cache.end()) { out = cit->second; return true; }
                constexpr uint32_t kGpuGenMask = (1u << 2u) | (1u << 3u) | (1u << 4u) | (1u << 5u);
                SmTapImgMetaInfo mi{};
                if (const FrozenImgRec* rec = rc->ep->frozen_img_rec_snap.find(img_id)) {
                    if (rec->has_meta) {
                        mi.is_gpu_gen = ((rec->write_ops & kGpuGenMask) != 0u);
                        (*rc->legend)[img_id] = {rec->fmt, rec->w, rec->h, rec->write_ops};
                    }
                    mi.content_hash = rec->content_hash;
                    mi.asset_id = rec->asset_id;
                    mi.asset_tag = rec->asset_tag;
                    if (rc->ep->use_manuka && rec->content_hash != 0ull) {
                        const auto r = rc->smas02->lookup(rec->content_hash, SmAssetFingerprintKind::TexMipV2);
                        if (r.found) {
                            SmAssetLookupTag t{};
                            t.hit = true;
                            t.unique_asset_id = r.unique_asset_id;
                            t.canonical_group_id = r.canonical_group_id;
                            t.canonical_group_hash = r.canonical_group_hash;
                            t.cand_count = r.cand_count;
                            t.asset_evidence = static_cast<uint8_t>(r.asset_evidence);
                            t.group_evidence = static_cast<uint8_t>(r.group_evidence);
                            mi.asset_tag = t;
                            if (t.unique_asset_id != 0u) mi.asset_id = t.unique_asset_id;
                        }
                    }
                }
                rc->img_cache.emplace(img_id, mi);
                out = mi;
                return true;
            };
            SmReplayTapAssetResolveStats astats = sm_replay_tap_resolve_pixel_assets_cb(
                cep.w, cep.h, asset_u32, draw_ids.data(), cep.draws,
                cb_ds, cb_img, &rctx,
                resolve_idx_ptr,
                pixel_asset_hashes, &pixel_prov_u8, &pixel_asset_ids, &pixel_img_ids,
                rt_prov_pixels.empty() ? nullptr : &rt_prov_pixels,
                &pixel_group_ids);
            // Release readback slot immediately so the GPU can reuse it while EXR/disk I/O completes.
            rb_guard.reset();
            const uint64_t dt_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - rt0).count());

            if (async_offload) {
                prof_tap_resolve_ns.fetch_add(dt_ns, std::memory_order_relaxed);
            } else {
                prof_tap_resolve_ms += static_cast<double>(dt_ns) * 1e-6;
            }

            bin_tpl.opt_asset_index = asset_idx_ptr;
            bin_tpl.opt_img_meta = &used_legend_meta;
            bin_tpl.draw_ids = draw_ids.data();
            bin_tpl.pixel_asset_hashes = pixel_asset_hashes.data();
            bin_tpl.pixel_prov_u8 = pixel_prov_u8.data();
            bin_tpl.pixel_asset_ids = pixel_asset_ids.data();
            bin_tpl.pixel_group_ids = pixel_group_ids.data();
            bin_tpl.pixel_img_ids = pixel_img_ids.data();
            bin_tpl.stats = astats;
            if (cep.write_draws_jsonl && !cep.tap_dir.empty()) {
                char jpath[512];
                snprintf(jpath, sizeof(jpath), "%s/f%06llu_draws.jsonl", cep.tap_dir.c_str(), (unsigned long long)cep.fid);
                tx_planes.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(
                    jpath, sm_replay_tap_format_draws_jsonl(cep.draws, asset_idx_ptr)));
            }
            std::vector<smrast::tap::AsyncTapWriter::Job> bundle_planes;
            has_bundle = smrast::tap::build_tap_asset_bundle_jobs(bin_tpl, bundle_planes, commit_job);
            if (has_bundle) {
                for (auto& bj : bundle_planes) tx_planes.push_back(std::move(bj));
            }

            const size_t total_static = astats.fingerprint_avail_px;
            printf("[smrast_replay --tap] Asset-MRT f%06llu (slot=%u): covered=%zu tex_res=%zu smas=%zu (geom=%zu rt_inh=%zu ver_asset=%zu ver_grp=%zu) static_hash=%zu gpu_rt=%zu ambig=%zu unaccounted=%zu (static_tot=%zu, uniq_assets=%zu, uniq_imgs=%zu, ib_miss=%zu, gpu_red=%u(draw=%u,prov=%u)/%u/ovf%u, rps=%u, draws=%llu, pipes=%llu/%llu)\n",
                   (unsigned long long)cep.fid, slot, astats.covered_px, astats.tex_resolved_px,
                   astats.smas_hit_px, astats.geom_hit_px, astats.rt_inherited_px,
                   astats.verified_asset_px, astats.verified_group_px, astats.static_hash_px,
                   astats.gpu_rt_px, astats.ambiguous_px, astats.unaccounted_px,
                   total_static, astats.unique_assets, astats.unique_imgs, cep.ib_miss_total,
                   gpu_red_cov, gpu_red_draw, gpu_red_prov, gpu_red_uniq, gpu_red_ovf,
                   cep.inline_id_rps, (unsigned long long)cep.inline_id_draws,
                   (unsigned long long)cep.id_pipes_ok, (unsigned long long)cep.id_pipes_fail);
            fflush(stdout);
        }
        ep_ptr.reset();
        if (!has_bundle) return true;
        if (!async_offload) {
            tap_writer.enqueue_frame_transaction(std::move(tx_planes), std::move(commit_job));
            return true;
        }
        (void)exr_threads;
        // 0u delegates EXR ZIPS encoding to the shared FIFO work-stealing pool in exr_writer.cpp.
        return tap_writer.run_frame_transaction_inline(
            std::move(tx_planes), std::move(commit_job), /*exr_threads=*/0u, err_out, files_out, bytes_out);
    };

    if (async_offload) {
        const size_t acct = px_cnt * ((bin_tpl.export_format == smrast::tap::TapExportFormat::BOTH) ? 32ull : 24ull);
        tap_writer.enqueue_custom_task(man_key, acct, std::move(run_resolve_and_build));
    } else {
        std::string err;
        uint64_t fw = 0u, bw = 0u;
        (void)run_resolve_and_build(0u, err, fw, bw);
    }
    return true;
}

bool VkReplayEngine::flush_all_pending_tap_epochs() {
    // Harvest in ascending frame order; returns false if any slot timed out / faulted (N01).
    bool ok = true;
    uint32_t order[kTapRbSlots];
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        if (smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[s].state)) { ok = false; continue; }
        if (pending_tap_epochs[s].pending) order[cnt++] = s;
    }
    for (uint32_t i = 1u; i < cnt; ++i) {
        const uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u && (pending_tap_epochs[key].fid < pending_tap_epochs[order[j - 1u]].fid ||
                          (pending_tap_epochs[key].fid == pending_tap_epochs[order[j - 1u]].fid &&
                           pending_tap_epochs[key].wait_sem_val < pending_tap_epochs[order[j - 1u]].wait_sem_val))) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (!harvest_pending_tap_epoch(order[i], /*async_offload=*/true)) ok = false;
    }
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        wait_rb_slot_cpu_idle(s);
    }
    uint32_t sorder[kTapStagingSlots];
    uint32_t scnt = 0u;
    const uint32_t nstg = std::clamp<uint32_t>(active_tap_staging_slots, 1u, kTapStagingSlots);
    for (uint32_t s = 0u; s < nstg; ++s) {
        if (tap_staging_pending[s].faulted) { ok = false; continue; }
        if (tap_staging_pending[s].pending) sorder[scnt++] = s;
    }
    for (uint32_t i = 1u; i < scnt; ++i) {
        const uint32_t key = sorder[i];
        uint32_t j = i;
        while (j > 0u && (tap_staging_pending[key].fid < tap_staging_pending[sorder[j - 1u]].fid ||
                          (tap_staging_pending[key].fid == tap_staging_pending[sorder[j - 1u]].fid &&
                           tap_staging_pending[key].wait_sem_val < tap_staging_pending[sorder[j - 1u]].wait_sem_val))) {
            sorder[j] = sorder[j - 1u];
            --j;
        }
        sorder[j] = key;
    }
    for (uint32_t i = 0u; i < scnt; ++i) {
        if (!harvest_pending_tap_staging(sorder[i])) ok = false;
    }
    for (uint32_t s = 0u; s < nstg; ++s) {
        wait_staging_slot_cpu_idle(s);
    }
    const uint64_t rns = prof_tap_resolve_ns.exchange(0ull, std::memory_order_relaxed);
    if (rns > 0ull) prof_tap_resolve_ms += static_cast<double>(rns) * 1e-6;
    if (!flush_all_pending_present_readbacks()) ok = false;
    return ok;
}

void VkReplayEngine::tap_begin_frame(uint64_t fid, bool want_tap) {
    if (!want_tap || !tap_cfg.enabled) {
        tap_frame.active = false;
        tap_frame.pass_mode = TapPassMode::OFF;
        return;
    }
    // Non-draining TapEpoch boundary (P0-07):
    // On multi-queue traces, NEVER call drain_all_gpu() (which blocks on cross-frame async-compute queues);
    // flush pending uploads and wait ONLY on already-resolved lanes if a previous Tap frame touched staging.
    if (coal_active) flush_coalesced_mq();
    poll_completed_tap_epochs();
    poll_completed_tap_staging();
    poll_completed_present_readbacks();
    bool rotated_staging = false;
    if (tap_staging_dirty || tap_staging_pending[tap_staging_idx].pending) {
        rotated_staging = rotate_tap_staging_slot();
    }
    if (seen_mq && !schedule_single_queue) {
        flush_mq_uploads();
        if (tap_frame.active && !rotated_staging) (void)wait_resolved_mq_lanes();
    } else {
        drain_all_gpu(DrainReason::TapBoundary);
    }
    if (tap_dev_scratch_active && resource_plan.dev_scratch_slots >= 2u) {
        tap_dev_scratch_idx = (tap_dev_scratch_idx + 1u) & 1u;
        const uint64_t ds_tkt = tap_dev_scratch[tap_dev_scratch_idx].last_rb_ticket;
        if (ds_tkt > 0ull) require_render_rb_wait(ds_tkt);
    }
    if (tap_cfg.asset_mrt_enabled) {
        if (resource_plan.allow_double_asset_rt && tap_asset_ring[0].asset_img != VK_NULL_HANDLE) {
            tap_asset_idx = (tap_asset_idx + 1u) & 1u;
            const auto& as = tap_asset_ring[tap_asset_idx];
            tap_asset_img = as.asset_img; tap_asset_mem = as.asset_mem; tap_asset_view = as.asset_view;
            tap_asset_draw_img = as.draw_img; tap_asset_draw_mem = as.draw_mem; tap_asset_draw_view = as.draw_view;
            tap_asset_w = as.w; tap_asset_h = as.h;
        }
        const uint64_t atkt = tap_asset_ring[tap_asset_idx & 1u].last_rb_ticket;
        if (atkt > 0ull) require_render_rb_wait(atkt);
        if (taint_rb_ticket > 0ull) {
            require_render_rb_wait(taint_rb_ticket);
            require_upload_rb_wait(taint_rb_ticket);
            taint_rb_ticket = 0ull;
        }
    }
    tap_frame.reset_frame(fid);
    if (tap_cfg.asset_mrt_enabled) taint_begin_frame();
}

static bool tap_convert_depth_roi_to_f32(const uint8_t* src, size_t bytes, VkFormat fmt,
                                         uint32_t w, uint32_t h,
                                         uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                                         float* out_f32) {
    const size_t n = (size_t)w * (size_t)h;
    if (!src || !out_f32 || n == 0) return false;
    const uint32_t rx0 = (x0 <= x1 && x0 < w) ? x0 : w;
    const uint32_t rx1_excl = (x0 <= x1 && x0 < w)
        ? (uint32_t)std::min<uint64_t>((uint64_t)x1 + 1ull, w) : rx0;
    const uint32_t ry0 = (y0 <= y1 && y0 < h) ? y0 : h;
    const uint32_t ry1_excl = (y0 <= y1 && y0 < h)
        ? (uint32_t)std::min<uint64_t>((uint64_t)y1 + 1ull, h) : ry0;
    const size_t rw = (size_t)(rx1_excl - rx0);
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        if (bytes < n * 4u) return false;
        if (rw == 0) return true;
        for (uint32_t y = ry0; y < ry1_excl; ++y) {
            const size_t off = (size_t)y * w + rx0;
            std::memcpy(out_f32 + off, src + off * 4u, rw * 4u);
        }
        return true;
    }
    if (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_D16_UNORM_S8_UINT) {
        if (bytes < n * 2u) return false;
        if (rw == 0) return true;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t y = ry0; y < ry1_excl; ++y) {
            const size_t row = (size_t)y * w;
            for (uint32_t x = rx0; x < rx1_excl; ++x) out_f32[row + x] = (float)p16[row + x] / 65535.0f;
        }
        return true;
    }
    if (fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        if (bytes < n * 4u) return false;
        if (rw == 0) return true;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src);
        for (uint32_t y = ry0; y < ry1_excl; ++y) {
            const size_t row = (size_t)y * w;
            for (uint32_t x = rx0; x < rx1_excl; ++x) out_f32[row + x] = (float)(p32[row + x] & 0x00FFFFFFu) / 16777215.0f;
        }
        return true;
    }
    return false;
}

static bool tap_convert_depth_to_f32_impl(const uint8_t* src, size_t bytes, VkFormat fmt, uint32_t w, uint32_t h, std::vector<float>& out_f32) {
    const size_t n = (size_t)w * (size_t)h;
    if (!src || n == 0) return false;
    out_f32.resize(n);
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        if (bytes < n * 4u) return false;
        std::memcpy(out_f32.data(), src, n * 4u);
        return true;
    }
    if (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_D16_UNORM_S8_UINT) {
        if (bytes < n * 2u) return false;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out_f32[i] = (float)p16[i] / 65535.0f;
        return true;
    }
    if (fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        if (bytes < n * 4u) return false;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src);
        for (size_t i = 0; i < n; ++i) out_f32[i] = (float)(p32[i] & 0x00FFFFFFu) / 16777215.0f;
        return true;
    }
    return false;
}

bool VkReplayEngine::tap_convert_depth_to_f32(const uint8_t* src, size_t bytes, VkFormat fmt, uint32_t w, uint32_t h, std::vector<float>& out_f32) {
    return tap_convert_depth_to_f32_impl(src, bytes, fmt, w, h, out_f32);
}

void VkReplayEngine::poll_completed_tap_staging() {
    VkSemaphore rsem = readback_sem();
    if (!GetSemaphoreCounterValue || !rsem || device_lost) return;
    const uint32_t nstg = std::clamp<uint32_t>(active_tap_staging_slots, 1u, kTapStagingSlots);
    bool any_pending = false;
    for (uint32_t s = 0u; s < nstg; ++s) {
        if (tap_staging_pending[s].pending && !tap_staging_pending[s].faulted) { any_pending = true; break; }
    }
    if (!any_pending) return;
    uint64_t cur = 0ull;
    if (GetSemaphoreCounterValue(dev, rsem, &cur) != VK_SUCCESS) return;
    if (cur > last_present_waited_val) last_present_waited_val = cur;
    uint32_t order[kTapStagingSlots];
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < nstg; ++s) {
        const auto& ps = tap_staging_pending[s];
        if (ps.pending && !ps.faulted && ps.wait_sem_val <= cur) order[cnt++] = s;
    }
    for (uint32_t i = 1u; i < cnt; ++i) {
        const uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u && (tap_staging_pending[key].fid < tap_staging_pending[order[j - 1u]].fid ||
                          (tap_staging_pending[key].fid == tap_staging_pending[order[j - 1u]].fid &&
                           tap_staging_pending[key].wait_sem_val < tap_staging_pending[order[j - 1u]].wait_sem_val))) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        (void)harvest_pending_tap_staging(order[i]);
    }
}

bool VkReplayEngine::harvest_pending_tap_staging(uint32_t slot) {
    if (slot >= kTapStagingSlots) return false;
    PendingTapStaging& ps = tap_staging_pending[slot];
    if (ps.faulted) return false;
    if (!ps.pending) return true;
    if (VkSemaphore rsem = readback_sem(); ps.wait_sem_val > 0ull && WaitSemaphores && rsem && ps.wait_sem_val > last_present_waited_val) {
        if (device_lost) {
            ps.faulted = true;
            sync_faulted = true;
            return false;
        }
        uint64_t tv = ps.wait_sem_val;
        VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &rsem, &tv};
        VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull);
        if (wr != VK_SUCCESS) {
            // Quarantine staging slot permanently: never reuse/destroy a buffer the GPU may still write (N01).
            ps.faulted = true;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: harvest_pending_tap_staging(slot=%u fid=%llu) WaitSemaphores r=%d (slot quarantined)\n",
                    slot, (unsigned long long)ps.fid, (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            return false;
        }
        if (tv > last_present_waited_val) last_present_waited_val = tv;
    }
    PendingTapStaging work = std::move(ps);
    ps = PendingTapStaging{};
    const uint8_t* base = tap_staging_ring[slot].ptr;
    if (!base || (work.copies.empty() && !work.has_inline_id)) return true;

    struct LazyDepth {
        uint32_t rp_idx = 0u, w = 0u, h = 0u;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        const uint8_t* src = nullptr;
        size_t bytes = 0u;
        std::shared_ptr<void> slot_guard;
        std::once_flag once;
        std::vector<float> data;
        bool ok = false;
        const float* get() {
            std::call_once(once, [&]() {
                ok = tap_convert_depth_to_f32_impl(src, bytes, fmt, w, h, data);
                slot_guard.reset();
            });
            return ok ? data.data() : nullptr;
        }
    };
    std::unordered_map<uint32_t, std::shared_ptr<LazyDepth>> rp_depths;
    if (work.export_previews) {
        for (const auto& cr : work.copies) {
            if (cr.att_idx == SM_REPLAY_TAP_ATT_DEPTH) {
                auto ld = std::make_shared<LazyDepth>();
                ld->rp_idx = cr.rp_idx; ld->w = cr.w; ld->h = cr.h; ld->fmt = cr.fmt;
                ld->src = base + cr.staging_off; ld->bytes = (size_t)cr.bytes;
                ld->slot_guard = acquire_staging_slot_guard(slot);
                rp_depths[cr.rp_idx] = std::move(ld);
            }
        }
    }
    auto find_lazy_depth = [&](uint32_t rp_idx, uint32_t cw, uint32_t ch) -> std::shared_ptr<LazyDepth> {
        auto dit = rp_depths.find(rp_idx);
        if (dit != rp_depths.end() && dit->second->w == cw && dit->second->h == ch) return dit->second;
        for (const auto& kv : rp_depths) {
            if (kv.second->w == cw && kv.second->h == ch) return kv.second;
        }
        return nullptr;
    };
    const uint64_t fid = work.fid;
    auto enqueue_direct_bin = [&](std::string bpath, const TapCopyRec& cr) {
        SmReplayTapFileHeader hdr{SM_REPLAY_TAP_MAGIC, fid, cr.rp_idx, cr.att_idx,
                                  cr.w, cr.h, (uint32_t)cr.fmt, cr.bpp};
        const uint8_t* ptr = base + cr.staging_off;
        const size_t nbytes = (size_t)cr.bytes;
        std::shared_ptr<void> guard = acquire_staging_slot_guard(slot);
        tap_writer.enqueue_custom(bpath, 4096u, [this, bpath, hdr, ptr, nbytes, guard = std::move(guard)](
                                      std::string& err, uint64_t& out_b) mutable -> bool {
            const bool ok = smrast::tap::write_file_atomic(
                bpath,
                reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr),
                ptr, nbytes,
                tap_writer.next_seq(), err);
            guard.reset();
            if (ok) out_b = sizeof(hdr) + nbytes;
            return ok;
        });
    };
    auto enqueue_direct_preview = [&](std::string ppath, const TapCopyRec& cr, std::shared_ptr<LazyDepth> ld) {
        if (!sm_replay_tap_preview_format_supported((uint32_t)cr.fmt, cr.att_idx)) return;
        const uint8_t* ptr = base + cr.staging_off;
        const size_t nbytes = (size_t)cr.bytes;
        const uint32_t cw = cr.w, ch = cr.h, cfmt = (uint32_t)cr.fmt, catt = cr.att_idx;
        std::shared_ptr<void> guard = acquire_staging_slot_guard(slot);
        const size_t acct = (size_t)cw * (size_t)ch * 3u;
        tap_writer.enqueue_custom(ppath, acct, [ppath, cw, ch, cfmt, catt, ptr, nbytes, ld, guard = std::move(guard)](
                                      std::string& err, uint64_t& out_b) mutable -> bool {
            const float* dm = ld ? ld->get() : nullptr;
            const bool ok = sm_replay_tap_write_preview_ppm(ppath, cw, ch, cfmt, catt, ptr, nbytes, dm);
            ld.reset();
            guard.reset();
            if (!ok) {
                err = "sm_replay_tap_write_preview_ppm(" + ppath + ") failed";
                return false;
            }
            out_b = (uint64_t)cw * (uint64_t)ch * 3ull + 16ull;
            return true;
        });
    };
    for (const auto& cr : work.copies) {
        char bpath[512];
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_rp%03u_%s_fmt%u.bin",
                 work.tap_dir.c_str(), (unsigned long long)fid, cr.rp_idx, cr.tag.c_str(), (unsigned)cr.fmt);
        enqueue_direct_bin(bpath, cr);
        if (work.export_previews) {
            char ppath[512];
            snprintf(ppath, sizeof(ppath), "%s/f%06llu_rp%03u_%s.ppm",
                     work.tap_dir.c_str(), (unsigned long long)fid, cr.rp_idx, cr.tag.c_str());
            auto ld = (cr.att_idx < SM_REPLAY_TAP_MAX_MRT) ? find_lazy_depth(cr.rp_idx, cr.w, cr.h) : nullptr;
            enqueue_direct_preview(ppath, cr, std::move(ld));
        }
    }
    if (work.has_inline_id && work.inline_id_w > 0u && work.inline_id_h > 0u) {
        char idpath[512];
        snprintf(idpath, sizeof(idpath), "%s/f%06llu_rp%03u_gbuf_drawid_fmt98.bin",
                 work.tap_dir.c_str(), (unsigned long long)fid, work.inline_id_rp);
        std::string drawid_path(idpath);
        const uint32_t id_rp = work.inline_id_rp, pw = work.inline_id_w, ph = work.inline_id_h;
        const size_t px_cnt = (size_t)pw * (size_t)ph;
        const uint8_t* id_rgba_ptr = base + work.inline_id_off;
        std::shared_ptr<void> guard = acquire_staging_slot_guard(slot);
        tap_writer.enqueue_custom_task(
            drawid_path, px_cnt * sizeof(uint32_t),
            [this, drawid_path, fid, id_rp, pw, ph, px_cnt, id_rgba_ptr, guard = std::move(guard)](
                uint32_t, std::string& err, uint64_t& files_out, uint64_t& bytes_out) mutable -> bool {
                std::vector<uint32_t> draw_ids(px_cnt);
                sm_replay_tap_unpack_id_rgba8(id_rgba_ptr, px_cnt, draw_ids.data());
                guard.reset();
                SmReplayTapFileHeader dhdr{SM_REPLAY_TAP_MAGIC, fid, id_rp,
                    SM_REPLAY_TAP_ATT_DRAWID, pw, ph, (uint32_t)VK_FORMAT_R32_UINT, 4u};
                if (!smrast::tap::write_file_atomic(
                        drawid_path,
                        reinterpret_cast<const uint8_t*>(&dhdr), sizeof(dhdr),
                        reinterpret_cast<const uint8_t*>(draw_ids.data()), px_cnt * sizeof(uint32_t),
                        tap_writer.next_seq(), err)) {
                    return false;
                }
                files_out += 1u;
                bytes_out += sizeof(dhdr) + px_cnt * sizeof(uint32_t);
                return true;
            });
    }
    if (work.has_normal_copy) {
        const auto& cr = work.normal_copy;
        char npath[512];
        snprintf(npath, sizeof(npath), "%s/f%06llu_gbuf_normal_fmt%u.bin",
                 work.tap_dir.c_str(), (unsigned long long)fid, (unsigned)cr.fmt);
        enqueue_direct_bin(npath, cr);
        if (work.export_previews) {
            snprintf(npath, sizeof(npath), "%s/f%06llu_gbuf_normal.ppm",
                     work.tap_dir.c_str(), (unsigned long long)fid);
            enqueue_direct_preview(npath, cr, find_lazy_depth(cr.rp_idx, cr.w, cr.h));
        }
    }
    return true;
}

bool VkReplayEngine::tap_run_id_pass_and_roi(const std::string& tap_dir, std::vector<uint32_t>* opt_out_draw_ids) {
    const bool use_inline_shadow = (opt_out_draw_ids == nullptr &&
                                    tap_frame.inline_draw_only_used &&
                                    tap_frame.id_target_is_dynamic &&
                                    tap_frame.inline_draw_only_img != VK_NULL_HANDLE &&
                                    tap_frame.inline_draw_only_w > 0u && tap_frame.inline_draw_only_h > 0u &&
                                    tap_frame.id_target_w == tap_frame.inline_draw_only_w &&
                                    tap_frame.id_target_h == tap_frame.inline_draw_only_h &&
                                    tap_frame.inline_draw_only_rps.count(tap_frame.id_target_rp) != 0);
    if (tap_frame.id_target_rp == UINT32_MAX ||
        (!use_inline_shadow && (!tap_id_img || !tap_id_view || tap_frame.id_depth_snaps.empty() || tap_id_w == 0 || tap_id_h == 0))) {
        fprintf(stderr, "[smrast_replay --tap] WARN: ID-Pass skipped (no matching GBuffer+Depth RP found on f%06llu)\n",
                (unsigned long long)tap_frame.fid);
        return false;
    }
    tap_frame.id_target_rps.clear();
    tap_frame.id_max_rp = 0;
    if (!use_inline_shadow) {
        tap_frame.id_draws_exec = 0;
        tap_frame.id_pipes_ok = 0;
        tap_frame.id_pipes_fail = 0;
    }
    if (opt_out_draw_ids && !tap_frame.inline_7mrt_rps.empty()) {
        for (uint32_t rpi : tap_frame.inline_7mrt_rps) {
            if (rpi < tap_frame.rps.size() &&
                tap_frame.id_depth_snaps.find(tap_frame.rps[rpi].dep_img_id) != tap_frame.id_depth_snaps.end()) {
                tap_frame.id_target_rps.insert(rpi);
                if (rpi > tap_frame.id_max_rp) tap_frame.id_max_rp = rpi;
            }
        }
        if (tap_frame.id_target_rps.empty()) return false;
    } else if (tap_cfg.gbuf_rp >= 0) {
        tap_frame.id_target_rps.insert((uint32_t)tap_cfg.gbuf_rp);
        tap_frame.id_max_rp = (uint32_t)tap_cfg.gbuf_rp;
    } else {
        // Multi-bucket DX12/Anvil/UE5 support: include every opaque geometry RP on the primary depth
        // buffer (allowing cc >= min(max_cc, 4) so Z-prepass BasePass buckets with dw=0 and cc=6 are not
        // dropped when a single velocity bucket has cc=7) AND every VisBuffer/Nanite material-resolve RP
        // that shares the primary GBuffer col0 image with its own snapshotted MaterialDepth buffer.
        const uint32_t min_gbuf_cc = std::min<uint32_t>(tap_frame.id_target_max_cc, 4u);
        for (const auto& rl : tap_frame.rps) {
            if (rl.draw_count == 0u || rl.any_blend) continue;
            if (rl.draw_count <= 2u && rl.vert_count <= 8ull && rl.mesh_draw_count == 0u && rl.indirect_draw_count == 0u) continue;
            if (rl.width != tap_frame.id_target_w || rl.height != tap_frame.id_target_h) continue;
            if (rl.is_dynamic != tap_frame.id_target_is_dynamic) continue;
            if (tap_frame.id_depth_snaps.find(rl.dep_img_id) == tap_frame.id_depth_snaps.end()) continue;
            const bool same_dep = (rl.dep_img_id == tap_frame.id_target_dep_img_id);
            const bool is_primary_geom = same_dep && (rl.any_depth_write || (min_gbuf_cc >= 2u && rl.color_count >= min_gbuf_cc));
            const bool is_aux_gbuf = !same_dep && rl.color_count >= 4u &&
                                     tap_frame.id_target_col0_img_id != 0ull &&
                                     rl.col0_img_id == tap_frame.id_target_col0_img_id;
            if (is_primary_geom || is_aux_gbuf) {
                tap_frame.id_target_rps.insert(rl.rp_idx);
                if (rl.rp_idx > tap_frame.id_max_rp) tap_frame.id_max_rp = rl.rp_idx;
            }
        }
        if (tap_frame.id_target_rps.empty()) {
            tap_frame.id_target_rps.insert(tap_frame.id_target_rp);
            tap_frame.id_max_rp = tap_frame.id_target_rp;
        }
    }
    size_t total_cbs = 0;
    for (const auto& sr : tap_frame.frame_submits) total_cbs += sr.cbs.size();
    if (!use_inline_shadow && total_cbs == 0) return false;

    VkCommandPool id_pool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> id_cbs;
    if (!use_inline_shadow) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
        if (CreateCommandPool(dev, &pci, nullptr, &id_pool) != VK_SUCCESS || !id_pool) return false;
        id_cbs.assign(total_cbs, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, id_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, (uint32_t)total_cbs};
        if (AllocateCommandBuffers(dev, &cbai, id_cbs.data()) != VK_SUCCESS) {
            if (id_pool && DestroyCommandPool) DestroyCommandPool(dev, id_pool, nullptr);
            return false;
        }
    }
    VkImage read_id_img = use_inline_shadow ? tap_frame.inline_draw_only_img : tap_id_img;
    if (use_inline_shadow) {
        tap_id_w = tap_frame.inline_draw_only_w;
        tap_id_h = tap_frame.inline_draw_only_h;
    }

    // Plan live GPU indirect draw buffer snapshots (copied into rb_buf right before each RP executes!)
    const VkDeviceSize rgba_bytes = (VkDeviceSize)tap_id_w * (VkDeviceSize)tap_id_h * 4ull;
    tap_frame.id_ind_copies.clear();
    tap_frame.id_ind_copied_rps.clear();
    VkDeviceSize ind_cursor = (rgba_bytes + 63ull) & ~63ull;
    if (!use_inline_shadow && CmdCopyBuffer && !tap_frame.ind_reads.empty()) {
        tap_frame.id_ind_copies.reserve(tap_frame.ind_reads.size());
        for (const auto& ir : tap_frame.ind_reads) {
            if (ir.draw_idx >= tap_frame.draws.size()) continue;
            const auto& dm = tap_frame.draws[ir.draw_idx];
            if (tap_frame.id_target_rps.count(dm.rp_idx) == 0) continue;
            // Large GPU-culled multi-object static buckets (e.g. cnt=60..483 foliage/world) already have
            // 100% invariant ind_key; dynamic per-object indirect draws (cnt <= 24) suffer indirect-slot shifts!
            if (ir.cnt > 24u) continue;
            VkBuffer b = lookup(bufs, ir.buf_id);
            auto bsit = buf_sizes.find(ir.buf_id);
            if (!b || bsit == buf_sizes.end()) continue;
            const uint32_t stride = (ir.stride >= 16u && ir.stride <= 256u) ? ir.stride : 20u;
            const uint32_t n_cmds = std::max<uint32_t>(ir.cnt, 1u);
            const uint32_t need_bytes = (n_cmds - 1u) * stride + 20u;
            if (ir.off + need_bytes > bsit->second) continue;
            tap_frame.id_ind_copies.push_back({ir.draw_idx, dm.rp_idx, b, ir.off, ind_cursor, need_bytes, stride, n_cmds, ir.is_indexed, false});
            ind_cursor = (ind_cursor + need_bytes + 15ull) & ~15ull;
        }
    }
    if (!rotate_readback_slot() || !ensure_readback(ind_cursor)) {
        if (id_pool && DestroyCommandPool) DestroyCommandPool(dev, id_pool, nullptr);
        return false;
    }
    const uint32_t id_rb_slot = rb_ring_idx;

    size_t ci = 0;
    if (!use_inline_shadow) {
        tap_frame.id_color_cleared = false;
        tap_frame.reset_pass(TapPassMode::ID_PASS);
        for (const auto& sr : tap_frame.frame_submits) {
            if (!tap_frame.in_rp && tap_frame.next_rp_idx > tap_frame.id_max_rp) break;
            for (const auto& blob : sr.cbs) {
                if (!tap_frame.in_rp && tap_frame.next_rp_idx > tap_frame.id_max_rp) break;
                if (blob && ci < id_cbs.size()) {
                    const uint64_t skey = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(blob.get())) ^
                                          (static_cast<uint64_t>(tap_frame.next_rp_idx) * 0x9e3779b97f4a7c15ull);
                    auto sit = tap_frame.cb_spans.find(skey);
                    bool skip_cb = false;
                    if (sit != tap_frame.cb_spans.end() && !tap_frame.in_rp &&
                        !sit->second.susp_in && !sit->second.susp_out &&
                        !sit->second.has_buf_side_effect &&
                        sit->second.first_rp == tap_frame.next_rp_idx) {
                        skip_cb = true;
                        for (uint32_t rpi = sit->second.first_rp; rpi < sit->second.end_rp; ++rpi) {
                            if (tap_frame.id_target_rps.count(rpi) != 0u) { skip_cb = false; break; }
                        }
                        if (skip_cb) {
                            tap_frame.next_rp_idx = sit->second.end_rp;
                            tap_frame.next_draw_id = sit->second.end_draw_id;
                        }
                    }
                    if (!skip_cb) record_cb_blob_into(id_cbs[ci++], *blob, false);
                }
            }
        }
        printf("[smrast_replay --tap] ID-Pass f%06llu: targeting %zu opaque RP(s) (max_rp=%u, cbs=%zu/%zu, draws=%llu, id_pipes=%llu ok/%llu fail) on %ux%u depth fmt=%d\n",
               (unsigned long long)tap_frame.fid, tap_frame.id_target_rps.size(), tap_frame.id_max_rp,
               ci, total_cbs, (unsigned long long)tap_frame.id_draws_exec,
               (unsigned long long)tap_frame.id_pipes_ok, (unsigned long long)tap_frame.id_pipes_fail,
               tap_id_w, tap_id_h, (int)tap_id_depth_fmt);
    } else {
        printf("[smrast_replay --tap] ID-Pass f%06llu: inline draw-id MRT %zu RP(s) (draws=%llu, id_pipes=%llu ok/%llu fail) on %ux%u depth fmt=%d\n",
               (unsigned long long)tap_frame.fid, tap_frame.inline_draw_only_rps.size(),
               (unsigned long long)tap_frame.inline_id_draws,
               (unsigned long long)tap_frame.id_pipes_ok, (unsigned long long)tap_frame.id_pipes_fail,
               tap_id_w, tap_id_h, (int)tap_id_depth_fmt);
    }
    fflush(stdout);
    // Record readback of tap_id_img (R8G8B8A8_UNORM) via rb_buf and submit alongside id_cbs
    // in a single fence-waited QueueSubmit (eliminates two back-to-back QueueWaitIdle stalls).
    ResetCommandBuffer(aux_cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    BeginCommandBuffer(aux_cb, &bi);
    const bool id_was_written = use_inline_shadow ? tap_frame.inline_draw_cleared : tap_frame.id_color_cleared;
    VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        id_was_written ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, read_id_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                       0, nullptr, 0, nullptr, 1, &to_src);
    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {tap_id_w, tap_id_h, 1};
    CmdCopyImageToBuffer(aux_cb, read_id_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &reg);
    EndCommandBuffer(aux_cb);

    std::vector<VkCommandBuffer> sub_cbs;
    sub_cbs.reserve(ci + 1u);
    for (size_t k = 0; k < ci; ++k) sub_cbs.push_back(id_cbs[k]);
    sub_cbs.push_back(aux_cb);
    VkFence id_fence = VK_NULL_HANDLE;
    if (CreateFence && WaitForFences) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (CreateFence(dev, &fci, nullptr, &id_fence) != VK_SUCCESS) id_fence = VK_NULL_HANDLE;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = (uint32_t)sub_cbs.size();
    si.pCommandBuffers = sub_cbs.data();
    VkResult sr = QueueSubmit(q_slots[0], 1, &si, id_fence);
    bool id_done = (sr == VK_SUCCESS);
    if (sr == VK_SUCCESS && id_fence && WaitForFences) {
        VkResult wr = WaitForFences(dev, 1, &id_fence, VK_TRUE, 10000000000ull);
        if (wr != VK_SUCCESS) {
            id_done = false;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: tap_run_id_pass_and_roi WaitForFences r=%d\n", (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    } else if (sr == VK_SUCCESS) {
        QueueWaitIdle(q_slots[0]);
    } else {
        sync_faulted = true;
        fprintf(stderr, "[replay] ERROR: tap_run_id_pass_and_roi QueueSubmit r=%d\n", (int)sr);
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
    }
    if (id_done) {
        if (id_fence && DestroyFence) DestroyFence(dev, id_fence, nullptr);
        if (id_pool && DestroyCommandPool) DestroyCommandPool(dev, id_pool, nullptr);
    } else {
        pending_tap_epochs[id_rb_slot].state = smrast::tap::TapEpochState::FaultedLeaked;
        return false; // Quarantine id_fence/id_pool/rb_ring slot if GPU may still execute them (N01).
    }

    // Decode live GPU indirect draw commands into hardware-invariant geometry signature (ind_geo_key).
    // For multi-part character/prop draws (cnt = 2..12), pick the dominant active sub-mesh (argmax indexCount)
    // so culling a tiny accessory/strap never shifts the object's stable identity!
    for (const auto& ic : tap_frame.id_ind_copies) {
        if (!ic.copied) continue;
        const uint8_t* base = rb_ptr + ic.dst_off;
        uint32_t best_c0 = 0u, best_c2 = 0u, best_c3 = 0u;
        bool any_valid = false;
        for (uint32_t k = 0; k < ic.n_cmds; ++k) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(base + (size_t)k * ic.cmd_stride);
            // VkDrawIndexedIndirectCommand: {indexCount, instanceCount, firstIndex, vertexOffset, firstInstance}
            const uint32_t c0 = w[0], c1 = w[1], c2 = w[2], c3 = w[3];
            if (c0 == 0u || c1 == 0u) continue;
            if (!any_valid || c0 > best_c0 || (c0 == best_c0 && c2 < best_c2)) {
                any_valid = true;
                best_c0 = c0;
                best_c2 = c2;
                best_c3 = ic.is_indexed ? c3 : 0u;
            }
        }
        if (any_valid) {
            uint64_t gh = 14695981039346656037ull;
            uint64_t words[3] = { best_c0, best_c2, best_c3 };
            for (int wi = 0; wi < 3; ++wi) {
                gh ^= words[wi];
                gh *= 1099511628211ull;
            }
            tap_frame.draws[ic.draw_idx].ind_geo_key = gh;
        }
    }

    const size_t px_cnt = (size_t)tap_id_w * (size_t)tap_id_h;
    const bool has_locked_keys = !tap_cfg.skip_draws.empty() || !tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty() ||
                                 !tap_cfg.skip_vb0.empty() || !tap_cfg.skip_ib.empty() || !tap_cfg.skip_ind.empty();
    const bool can_offload_id = (opt_out_draw_ids == nullptr) &&
                                (tap_cfg.mask_only || (!tap_cfg.dual_hide_enabled && !tap_cfg.hide_continuous));
    if (can_offload_id) {
        char bpath[512];
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_rp%03u_gbuf_drawid_fmt98.bin",
                 tap_dir.c_str(), (unsigned long long)tap_frame.fid, tap_frame.id_target_rp);
        std::string drawid_path(bpath);
        const uint64_t fid = tap_frame.fid;
        const uint32_t id_rp = tap_frame.id_target_rp;
        const uint32_t pw = tap_id_w, ph = tap_id_h;
        const uint8_t* id_rgba_ptr = rb_ring[id_rb_slot].ptr;
        std::shared_ptr<void> rb_guard = acquire_rb_slot_guard(id_rb_slot);
        const bool exp_prev = tap_cfg.export_previews;
        const bool auto_roi = tap_cfg.auto_roi_enabled;
        const bool hide_prop = tap_cfg.hide_propagate_mesh;
        const uint32_t rx0 = tap_cfg.roi_x0, ry0 = tap_cfg.roi_y0, rx1 = tap_cfg.roi_x1, ry1 = tap_cfg.roi_y1;
        const float rmin_z = tap_cfg.roi_min_z;
        const uint32_t rmin_px = tap_cfg.roi_min_px, rmin_pct = tap_cfg.roi_min_pct;
        const uint8_t* depth_src = nullptr;
        size_t depth_bytes = 0u;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        std::shared_ptr<void> stg_guard;
        if (auto_roi && tap_frame.id_depth_copy_idx < tap_frame.copies.size() && tap_staging_ptr) {
            const auto& dc = tap_frame.copies[tap_frame.id_depth_copy_idx];
            if (dc.w == pw && dc.h == ph) {
                tap_staging_dirty = true;
                stg_guard = acquire_staging_slot_guard(tap_staging_idx);
                depth_src = tap_staging_ptr + dc.staging_off;
                depth_bytes = (size_t)dc.bytes;
                depth_fmt = dc.fmt;
            }
        }
        std::shared_ptr<std::vector<SmReplayTapDrawMeta>> draws_copy;
        if (exp_prev || has_locked_keys || (auto_roi && hide_prop)) {
            draws_copy = std::make_shared<std::vector<SmReplayTapDrawMeta>>(tap_frame.draws);
        }
        std::shared_ptr<SmReplayTapConfig> cfg_copy;
        if (has_locked_keys) cfg_copy = std::make_shared<SmReplayTapConfig>(tap_cfg);
        const size_t acct = px_cnt * sizeof(uint32_t) + (exp_prev ? px_cnt * 3u : 0u);
        tap_writer.enqueue_custom_task(
            drawid_path, acct,
            [this, drawid_path, tap_dir, fid, id_rp, pw, ph, px_cnt, id_rgba_ptr,
             rb_guard = std::move(rb_guard), stg_guard = std::move(stg_guard),
             depth_src, depth_bytes, depth_fmt, exp_prev, auto_roi, has_locked_keys, hide_prop,
             rx0, ry0, rx1, ry1, rmin_z, rmin_px, rmin_pct, draws_copy, cfg_copy](
                uint32_t, std::string& err, uint64_t& files_out, uint64_t& bytes_out) mutable -> bool {
                std::vector<uint32_t> draw_ids(px_cnt);
                sm_replay_tap_unpack_id_rgba8(id_rgba_ptr, px_cnt, draw_ids.data());
                rb_guard.reset();

                SmReplayTapFileHeader dhdr{SM_REPLAY_TAP_MAGIC, fid, id_rp,
                    SM_REPLAY_TAP_ATT_DRAWID, pw, ph, (uint32_t)VK_FORMAT_R32_UINT, 4u};
                if (!smrast::tap::write_file_atomic(
                        drawid_path,
                        reinterpret_cast<const uint8_t*>(&dhdr), sizeof(dhdr),
                        reinterpret_cast<const uint8_t*>(draw_ids.data()), px_cnt * sizeof(uint32_t),
                        tap_writer.next_seq(), err)) {
                    stg_guard.reset();
                    return false;
                }
                files_out += 1u;
                bytes_out += sizeof(dhdr) + px_cnt * sizeof(uint32_t);
                if (exp_prev) {
                    char ppath[512];
                    snprintf(ppath, sizeof(ppath), "%s/f%06llu_rp%03u_gbuf_drawid.ppm",
                             tap_dir.c_str(), (unsigned long long)fid, id_rp);
                    if (!sm_replay_tap_write_stable_id_ppm(ppath, pw, ph, draw_ids.data(), *draws_copy)) {
                        stg_guard.reset();
                        err = std::string("sm_replay_tap_write_stable_id_ppm(") + ppath + ") failed";
                        return false;
                    }
                    files_out += 1u;
                    bytes_out += (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
                }

                auto write_mask = [&](const std::vector<uint8_t>& mask_u8) -> bool {
                    if (mask_u8.size() != px_cnt) return true;
                    char mpath[512];
                    snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.bin", tap_dir.c_str(), (unsigned long long)fid);
                    SmReplayTapFileHeader mhdr{SM_REPLAY_TAP_MAGIC, fid, id_rp,
                        SM_REPLAY_TAP_ATT_MASK, pw, ph, (uint32_t)VK_FORMAT_R8_UNORM, 1u};
                    if (!smrast::tap::write_file_atomic(
                            mpath,
                            reinterpret_cast<const uint8_t*>(&mhdr), sizeof(mhdr),
                            mask_u8.data(), mask_u8.size(),
                            tap_writer.next_seq(), err)) {
                        return false;
                    }
                    files_out += 1u;
                    bytes_out += sizeof(mhdr) + mask_u8.size();
                    if (exp_prev) {
                        snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.ppm", tap_dir.c_str(), (unsigned long long)fid);
                        if (!sm_replay_tap_write_preview_ppm(mpath, pw, ph, (uint32_t)VK_FORMAT_R8_UNORM,
                                                             SM_REPLAY_TAP_ATT_MASK, mask_u8.data(), mask_u8.size())) {
                            err = std::string("sm_replay_tap_write_preview_ppm(") + mpath + ") failed";
                            return false;
                        }
                        files_out += 1u;
                        bytes_out += (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
                    }
                    return true;
                };

                if (auto_roi) {
                    std::unique_ptr<float[]> depth_f32;
                    const float* depth_ptr = nullptr;
                    if (depth_src) {
                        depth_f32.reset(new float[px_cnt]);
                        if (tap_convert_depth_roi_to_f32(depth_src, depth_bytes, depth_fmt, pw, ph,
                                                         rx0, ry0, rx1, ry1, depth_f32.get())) {
                            depth_ptr = depth_f32.get();
                        }
                    }
                    stg_guard.reset();
                    std::unordered_set<uint32_t> local_skip_draws;
                    std::vector<uint8_t> mask_u8;
                    SmReplayTapAutoRoiResult rr = sm_replay_tap_auto_roi_select(
                        draw_ids.data(), depth_ptr, pw, ph, rx0, ry0, rx1, ry1,
                        rmin_z, rmin_px, rmin_pct, local_skip_draws, &mask_u8);
                    std::unordered_set<uint64_t> pvb, pib, pind;
                    if (hide_prop && !local_skip_draws.empty() && draws_copy) {
                        for (const auto& dm : *draws_copy) {
                            if (local_skip_draws.count(dm.draw_id)) {
                                if (dm.indexed >= 2u) { if (dm.ind_key) pind.insert(dm.ind_key); }
                                else if (dm.ib_key) pib.insert(dm.ib_key);
                                else if (dm.vb0_key) pvb.insert(dm.vb0_key);
                            }
                        }
                    }
                    if (!write_mask(mask_u8)) return false;
                    printf("[smrast_replay --tap] Auto-ROI f%06llu (rp=%u, roi=%u,%u-%u,%u min_z=%.4f): selected=%zu draws (%zu px, prop_vb=%zu prop_ib=%zu prop_ind=%zu)\n",
                           (unsigned long long)fid, id_rp, rx0, ry0, rx1, ry1, rmin_z,
                           rr.selected_draws, rr.selected_pixels, pvb.size(), pib.size(), pind.size());
                    fflush(stdout);
                } else {
                    stg_guard.reset();
                    if (has_locked_keys && draws_copy && cfg_copy) {
                        std::vector<uint8_t> mask_u8;
                        size_t sel_draws = 0u, sel_px = 0u;
                        sm_replay_tap_build_locked_mask(draw_ids.data(), px_cnt, *draws_copy, *cfg_copy,
                                                        mask_u8, sel_draws, sel_px);
                        if (!write_mask(mask_u8)) return false;
                        printf("[smrast_replay --tap] Locked-Mask f%06llu (rp=%u): matched=%zu draws (%zu px)\n",
                               (unsigned long long)fid, id_rp, sel_draws, sel_px);
                        fflush(stdout);
                    }
                }
                return true;
            });
        return true;
    }

    std::vector<uint32_t> draw_ids(px_cnt, SM_REPLAY_TAP_NO_DRAW);
    sm_replay_tap_unpack_id_rgba8(rb_ptr, px_cnt, draw_ids.data());
    if (opt_out_draw_ids) {
        *opt_out_draw_ids = std::move(draw_ids);
        return true;
    }

    // Write DrawID SMTAP01 .bin + optional preview .ppm (fmt=98 = R32_UINT)
    char bpath[512];
    snprintf(bpath, sizeof(bpath), "%s/f%06llu_rp%03u_gbuf_drawid_fmt98.bin",
             tap_dir.c_str(), (unsigned long long)tap_frame.fid, tap_frame.id_target_rp);
    smrast::tap::emit_tap_raw_plane(tap_writer, bpath, tap_frame.fid, tap_frame.id_target_rp,
                                    SM_REPLAY_TAP_ATT_DRAWID, tap_id_w, tap_id_h,
                                    (uint32_t)VK_FORMAT_R32_UINT, 4u, draw_ids.data(), px_cnt * sizeof(uint32_t));
    if (tap_cfg.export_previews) {
        char ppath[512];
        snprintf(ppath, sizeof(ppath), "%s/f%06llu_rp%03u_gbuf_drawid.ppm",
                 tap_dir.c_str(), (unsigned long long)tap_frame.fid, tap_frame.id_target_rp);
        std::string ps(ppath);
        auto ids_copy = std::make_shared<std::vector<uint32_t>>(draw_ids);
        auto draws_copy = std::make_shared<std::vector<SmReplayTapDrawMeta>>(tap_frame.draws);
        const uint32_t pw = tap_id_w, ph = tap_id_h;
        const size_t acct = ids_copy->size() * sizeof(uint32_t) + draws_copy->size() * sizeof(SmReplayTapDrawMeta);
        tap_writer.enqueue_custom(ps, acct, [ps, pw, ph, ids_copy, draws_copy](std::string& err, uint64_t& bytes) -> bool {
            if (!sm_replay_tap_write_stable_id_ppm(ps, pw, ph, ids_copy->data(), *draws_copy)) {
                err = "sm_replay_tap_write_stable_id_ppm(" + ps + ") failed";
                return false;
            }
            bytes = (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
            return true;
        });
    }

    // Run Auto-ROI foreground selection OR Locked-Key exact player mask generation (synchronous Dual-Hide path)
    if (tap_cfg.auto_roi_enabled) {
        std::unique_ptr<float[]> depth_f32;
        const float* depth_ptr = nullptr;
        if (tap_frame.id_depth_copy_idx < tap_frame.copies.size() && tap_staging_ptr) {
            const auto& dc = tap_frame.copies[tap_frame.id_depth_copy_idx];
            if (dc.w == tap_id_w && dc.h == tap_id_h) {
                depth_f32.reset(new float[px_cnt]);
                if (tap_convert_depth_roi_to_f32(tap_staging_ptr + dc.staging_off, dc.bytes, dc.fmt, dc.w, dc.h,
                                                 tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1,
                                                 depth_f32.get())) {
                    depth_ptr = depth_f32.get();
                }
            }
        }
        std::vector<uint8_t> mask_u8;
        SmReplayTapAutoRoiResult rr = sm_replay_tap_auto_roi_select(
            draw_ids.data(), depth_ptr, tap_id_w, tap_id_h,
            tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1,
            tap_cfg.roi_min_z, tap_cfg.roi_min_px, tap_cfg.roi_min_pct,
            tap_frame.auto_skip_draws, &mask_u8);

        // Propagate selected mesh signatures to shadow/secondary passes if enabled.
        // Note: DX12 indirect draws share a single global mega-VB at offset 0, so for indirect/mesh
        // draws ONLY propagate exact (indirect_buf, offset) ind_key; for direct draws prefer ib_key!
        if (tap_cfg.hide_propagate_mesh && !tap_frame.auto_skip_draws.empty()) {
            for (const auto& dm : tap_frame.draws) {
                if (tap_frame.auto_skip_draws.count(dm.draw_id)) {
                    if (dm.indexed >= 2u) {
                        if (dm.ind_key) tap_frame.auto_skip_ind.insert(dm.ind_key);
                    } else if (dm.ib_key) {
                        tap_frame.auto_skip_ib.insert(dm.ib_key);
                    } else if (dm.vb0_key) {
                        tap_frame.auto_skip_vb0.insert(dm.vb0_key);
                    }
                }
            }
        }
        // Write binary Player Mask (.bin + .ppm)
        if (mask_u8.size() == px_cnt) {
            char mpath[512];
            snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.bin", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
            SmReplayTapFileHeader mhdr{SM_REPLAY_TAP_MAGIC, tap_frame.fid, tap_frame.id_target_rp,
                SM_REPLAY_TAP_ATT_MASK, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R8_UNORM, 1u};
            std::vector<uint8_t> mhbytes(sizeof(mhdr));
            std::memcpy(mhbytes.data(), &mhdr, sizeof(mhdr));
            if (tap_cfg.export_previews) {
                auto mcopy = std::make_shared<std::vector<uint8_t>>(mask_u8);
                tap_writer.enqueue_atomic_binary(mpath, std::move(mhbytes), std::move(mask_u8));
                snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
                std::string ps(mpath);
                const uint32_t pw = tap_id_w, ph = tap_id_h;
                tap_writer.enqueue_custom(ps, mcopy->size(), [ps, pw, ph, mcopy](std::string& err, uint64_t& bytes) -> bool {
                    if (!sm_replay_tap_write_preview_ppm(ps, pw, ph, (uint32_t)VK_FORMAT_R8_UNORM,
                                                         SM_REPLAY_TAP_ATT_MASK, mcopy->data(), mcopy->size())) {
                        err = "sm_replay_tap_write_preview_ppm(" + ps + ") failed";
                        return false;
                    }
                    bytes = (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
                    return true;
                });
            } else {
                tap_writer.enqueue_atomic_binary(mpath, std::move(mhbytes), std::move(mask_u8));
            }
        }
        printf("[smrast_replay --tap] Auto-ROI f%06llu (rp=%u, roi=%u,%u-%u,%u min_z=%.4f): selected=%zu draws (%zu px, prop_vb=%zu prop_ib=%zu prop_ind=%zu)\n",
               (unsigned long long)tap_frame.fid, tap_frame.id_target_rp,
               tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1, tap_cfg.roi_min_z,
               rr.selected_draws, rr.selected_pixels,
               tap_frame.auto_skip_vb0.size(), tap_frame.auto_skip_ib.size(), tap_frame.auto_skip_ind.size());
        fflush(stdout);
    } else if (has_locked_keys) {
        std::vector<uint8_t> mask_u8;
        size_t sel_draws = 0u, sel_px = 0u;
        sm_replay_tap_build_locked_mask(draw_ids.data(), px_cnt, tap_frame.draws, tap_cfg,
                                        mask_u8, sel_draws, sel_px);
        if (mask_u8.size() == px_cnt) {
            char mpath[512];
            snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.bin", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
            SmReplayTapFileHeader mhdr{SM_REPLAY_TAP_MAGIC, tap_frame.fid, tap_frame.id_target_rp,
                SM_REPLAY_TAP_ATT_MASK, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R8_UNORM, 1u};
            std::vector<uint8_t> mhbytes(sizeof(mhdr));
            std::memcpy(mhbytes.data(), &mhdr, sizeof(mhdr));
            if (tap_cfg.export_previews) {
                auto mcopy = std::make_shared<std::vector<uint8_t>>(mask_u8);
                tap_writer.enqueue_atomic_binary(mpath, std::move(mhbytes), std::move(mask_u8));
                snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
                std::string ps(mpath);
                const uint32_t pw = tap_id_w, ph = tap_id_h;
                tap_writer.enqueue_custom(ps, mcopy->size(), [ps, pw, ph, mcopy](std::string& err, uint64_t& bytes) -> bool {
                    if (!sm_replay_tap_write_preview_ppm(ps, pw, ph, (uint32_t)VK_FORMAT_R8_UNORM,
                                                         SM_REPLAY_TAP_ATT_MASK, mcopy->data(), mcopy->size())) {
                        err = "sm_replay_tap_write_preview_ppm(" + ps + ") failed";
                        return false;
                    }
                    bytes = (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
                    return true;
                });
            } else {
                tap_writer.enqueue_atomic_binary(mpath, std::move(mhbytes), std::move(mask_u8));
            }
        }
        printf("[smrast_replay --tap] Locked-Mask f%06llu (rp=%u): matched=%zu draws (%zu px)\n",
               (unsigned long long)tap_frame.fid, tap_frame.id_target_rp, sel_draws, sel_px);
        fflush(stdout);
    }
    return true;
}

bool VkReplayEngine::tap_run_hide_pass(uint64_t iid, uint32_t w, uint32_t h, VkFormat fmt, const std::string& tap_dir) {
    size_t total_cbs = 0;
    for (const auto& sr : tap_frame.frame_submits) total_cbs += sr.cbs.size();
    if (total_cbs == 0) return false;

    VkCommandPool h_pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
    if (CreateCommandPool(dev, &pci, nullptr, &h_pool) != VK_SUCCESS || !h_pool) return false;
    std::vector<VkCommandBuffer> h_cbs(total_cbs, VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, h_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, (uint32_t)total_cbs};
    if (AllocateCommandBuffers(dev, &cbai, h_cbs.data()) != VK_SUCCESS) {
        if (DestroyCommandPool) DestroyCommandPool(dev, h_pool, nullptr);
        return false;
    }

    tap_frame.reset_pass(TapPassMode::HIDE);
    tap_frame.hide_skipped_draws = 0;
    size_t ci = 0;
    std::vector<VkCommandBuffer> batch;
    batch.reserve(16);
    VkFence hfence = VK_NULL_HANDLE;
    if (CreateFence) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        CreateFence(dev, &fci, nullptr, &hfence);
    }
    bool hide_submitted = false;
    for (const auto& sr : tap_frame.frame_submits) {
        bool batch_susp = false;
        for (const auto& blob : sr.cbs) {
            if (!blob || ci >= h_cbs.size()) continue;
            VkCommandBuffer cb = h_cbs[ci++];
            batch_susp = record_cb_blob_into(cb, *blob, false);
            batch.push_back(cb);
        }
        if (!batch.empty() && !batch_susp) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = (uint32_t)batch.size();
            si.pCommandBuffers = batch.data();
            QueueSubmit(q_slots[0], 1, &si, VK_NULL_HANDLE);
            hide_submitted = true;
            batch.clear();
        }
    }
    if (!batch.empty()) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = (uint32_t)batch.size();
        si.pCommandBuffers = batch.data();
        QueueSubmit(q_slots[0], 1, &si, hfence);
        hide_submitted = true;
        batch.clear();
    } else if (hide_submitted && hfence) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        QueueSubmit(q_slots[0], 0, &si, hfence);
    }
    bool hide_done = true;
    if (hide_submitted && hfence && WaitForFences) {
        VkResult wr = WaitForFences(dev, 1, &hfence, VK_TRUE, 10000000000ull);
        if (wr != VK_SUCCESS) {
            hide_done = false;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: tap_run_hide_pass WaitForFences r=%d\n", (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    } else if (hide_submitted) {
        QueueWaitIdle(q_slots[0]);
    }
    if (hide_done) {
        if (hfence && DestroyFence) DestroyFence(dev, hfence, nullptr);
        if (DestroyCommandPool) DestroyCommandPool(dev, h_pool, nullptr);
    }

    char hpath[512];
    snprintf(hpath, sizeof(hpath), "%s/replay_f%06llu_hid.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
    double hmean = 0.0;
    bool ok = dump_present_ppm(iid, w, h, fmt, hpath, hmean);
    if (ok) {
        printf("[smrast_replay --tap] Hide-Pass f%06llu -> %s (skipped=%llu draws, mean=%.2f)\n",
               (unsigned long long)tap_frame.fid, hpath, (unsigned long long)tap_frame.hide_skipped_draws, hmean);
        fflush(stdout);
    }
    return ok;
}

void VkReplayEngine::tap_finish_frame(uint64_t fid, uint64_t iid, uint32_t w, uint32_t h, VkFormat fmt, const std::string& render_out) {
    if (!tap_frame.active || tap_frame.fid != fid) return;
    const std::string tap_dir = tap_cfg.out_dir.empty() ? render_out : tap_cfg.out_dir;
    mkdir(tap_dir.c_str(), 0755);
    poll_completed_tap_epochs();
    poll_completed_tap_staging();
    poll_completed_present_readbacks();

    // Because dump_present_ppm and tap_staging_ring are pipelined asynchronously on MQ traces,
    // wait on the main thread ONLY when launching dependent ID/Hide/7MRT passes, reading ind_ib_copies,
    // or when no present timeline ticket exists to track tap_frame.copies asynchronously.
    bool frame_gpu_done = (!seen_mq || schedule_single_queue);
    VkSemaphore rsem_ff = readback_sem();
    const bool mq_async_ok = (seen_mq && !schedule_single_queue && WaitSemaphores != nullptr && rsem_ff != VK_NULL_HANDLE);
    const bool have_present_ticket = (mq_async_ok && last_present_fid == fid && last_present_sem_val > 0ull);
    const bool has_skip_filters = !tap_cfg.skip_draws.empty() || !tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty() ||
                                  !tap_cfg.skip_vb0.empty() || !tap_cfg.skip_ib.empty() || !tap_cfg.skip_ind.empty() ||
                                  !tap_cfg.skip_asset_ids.empty();
    // Materialize any still-deferred GBuffer copies (never clobbered by a later pass):
    // copy directly from VkImage -> tap_staging_buf inside record_stg_xfer.
    struct DirectImgXfer {
        VkImage im = VK_NULL_HANDLE;
        uint32_t base_mip = 0u, base_layer = 0u, w = 0u, h = 0u;
        VkImageAspectFlags bar_asp = 0u, cpy_asp = 0u;
        VkImageLayout eff_lay = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t off = 0ull;
    };
    std::vector<DirectImgXfer> direct_gbuf_xfers;
    if (tap_frame.deferred_gbuf_cnt > 0u) {
        direct_gbuf_xfers.reserve(tap_frame.deferred_gbuf_cnt);
        for (uint32_t i = 0u; i <= SM_REPLAY_TAP_MAX_MRT; ++i) {
            auto& dg = tap_frame.deferred_gbuf[i];
            if (!dg.active) continue;
            dg.active = false;
            dg.img_id = 0ull;
            auto vit = view_metas.find(dg.req.view_id);
            if (vit == view_metas.end()) continue;
            const ViewMeta& vm = vit->second;
            VkImage im = lookup(imgs, vm.img_id);
            auto imit = img_metas.find(vm.img_id);
            if (!im || imit == img_metas.end() || !imit->second.can_xfer_src || imit->second.samples > 1u) continue;
            const uint32_t cw = std::max(1u, imit->second.w >> vm.base_mip);
            const uint32_t ch = std::max(1u, imit->second.h >> vm.base_mip);
            const VkFormat cfmt = (vm.fmt != VK_FORMAT_UNDEFINED) ? vm.fmt : imit->second.fmt;
            const uint32_t cbpp = sm_replay_tap_format_bpp((uint32_t)cfmt, dg.req.is_depth);
            const uint64_t cbytes = (uint64_t)cw * (uint64_t)ch * (uint64_t)cbpp;
            size_t reuse_idx = SIZE_MAX;
            bool reuse_buf = false;
            uint64_t off = (tap_frame.staging_cursor + 255ull) & ~255ull;
            auto sit = tap_frame.gbuf_copy_slot.find(dg.req.att_idx);
            if (sit != tap_frame.gbuf_copy_slot.end() && sit->second < tap_frame.copies.size()) {
                reuse_idx = sit->second;
                const auto& prev = tap_frame.copies[reuse_idx];
                if (prev.bytes >= cbytes && prev.w == cw && prev.h == ch) {
                    reuse_buf = true;
                    off = prev.staging_off;
                }
            }
            if (!ensure_tap_staging(off + cbytes) || off + cbytes > tap_staging_cap) continue;
            if (!reuse_buf) tap_frame.staging_cursor = off + cbytes;
            VkImageLayout lay = get_img_layout_subres(im, vm.base_mip, vm.base_layer, dg.req.cur_lay);
            if (lay == VK_IMAGE_LAYOUT_UNDEFINED) {
                lay = dg.req.is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            direct_gbuf_xfers.push_back({im, vm.base_mip, vm.base_layer, cw, ch,
                tap_full_aspect(cfmt, dg.req.is_depth),
                dg.req.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, lay, off});
            TapCopyRec cr{};
            cr.rp_idx = dg.req.rp_idx; cr.att_idx = dg.req.att_idx; cr.tag = dg.tag;
            cr.w = cw; cr.h = ch; cr.fmt = cfmt; cr.bpp = cbpp;
            cr.staging_off = off; cr.bytes = cbytes; cr.in_dev_scratch = false;
            if (reuse_idx != SIZE_MAX) {
                tap_frame.copies[reuse_idx] = std::move(cr);
                if (dg.req.is_depth) tap_frame.id_depth_copy_idx = reuse_idx;
            } else {
                const size_t new_idx = tap_frame.copies.size();
                if (dg.req.is_depth) tap_frame.id_depth_copy_idx = new_idx;
                tap_frame.gbuf_copy_slot[dg.req.att_idx] = new_idx;
                tap_frame.copies.push_back(std::move(cr));
            }
        }
        tap_frame.deferred_gbuf_cnt = 0u;
    }
    const uint64_t pre_id_staging_cursor = tap_frame.staging_cursor;
    bool async_inline_id = false;
    uint64_t async_inline_id_off = 0ull;
    if (mq_async_ok && tap_cfg.id_pass_enabled && !tap_cfg.asset_mrt_enabled &&
        !tap_cfg.auto_roi_enabled && !tap_cfg.dual_hide_enabled && !tap_cfg.hide_continuous &&
        !tap_cfg.mask_only && !tap_cfg.export_previews && !has_skip_filters &&
        tap_frame.id_target_rp != UINT32_MAX &&
        tap_frame.inline_draw_only_used && tap_frame.id_target_is_dynamic &&
        tap_frame.inline_draw_only_img != VK_NULL_HANDLE &&
        tap_frame.inline_draw_only_w > 0u && tap_frame.inline_draw_only_h > 0u &&
        tap_frame.id_target_w == tap_frame.inline_draw_only_w &&
        tap_frame.id_target_h == tap_frame.inline_draw_only_h &&
        tap_frame.inline_draw_only_rps.count(tap_frame.id_target_rp) != 0) {
        const uint64_t id_bytes = (uint64_t)tap_frame.inline_draw_only_w * (uint64_t)tap_frame.inline_draw_only_h * 4ull;
        const uint64_t id_off = (tap_frame.staging_cursor + 255ull) & ~255ull;
        if (ensure_tap_staging(id_off + id_bytes) && id_off + id_bytes <= tap_staging_cap) {
            async_inline_id = true;
            async_inline_id_off = id_off;
            tap_frame.staging_cursor = id_off + id_bytes;
        }
    }
    const bool asset_mrt_will_run = (tap_cfg.asset_mrt_enabled && tap_frame.inline_asset_cleared &&
                                     tap_asset_img && tap_asset_draw_img && tap_asset_w > 0 && tap_asset_h > 0);
    const bool async_ind_ib = (mq_async_ok && asset_mrt_will_run && CmdCopyBuffer != nullptr &&
                               !tap_frame.ind_ib_copies.empty() && tap_staging_buf != VK_NULL_HANDLE);
    bool any_dev_scratch_copy = false;
    for (const auto& cr : tap_frame.copies) { if (cr.in_dev_scratch) { any_dev_scratch_copy = true; break; } }
    if (seen_mq && !schedule_single_queue) {
        const bool need_frame_gpu_done =
            (!tap_frame.copies.empty() && !have_present_ticket && !(mq_async_ok && (any_dev_scratch_copy || !direct_gbuf_xfers.empty() || async_inline_id))) ||
            (tap_cfg.id_pass_enabled && !async_inline_id) ||
            tap_cfg.auto_roi_enabled ||
            tap_cfg.dual_hide_enabled ||
            (tap_cfg.asset_mrt_enabled && asset_tag_active && !tap_frame.ind_ib_copies.empty() && !async_ind_ib) ||
            (tap_frame.inline_has_7mrt && !tap_frame.inline_7mrt_shadow_done);
        if (need_frame_gpu_done) {
            if (have_present_ticket) {
                if (last_present_sem_val > last_present_waited_val) {
                    uint64_t tv = last_present_sem_val;
                    VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &rsem_ff, &tv};
                    VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull);
                    if (wr != VK_SUCCESS) {
                        sync_faulted = true;
                        fprintf(stderr, "[replay] ERROR: tap_finish_frame WaitSemaphores r=%d (fid=%llu)\n",
                                (int)wr, (unsigned long long)fid);
                        if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                        return;
                    }
                    last_present_waited_val = tv;
                }
            } else if (wait_resolved_mq_lanes() != VK_SUCCESS) {
                return;
            }
            frame_gpu_done = true;
        }
    }

    // 1. Write Pass-Map JSON asynchronously (format on worker thread, preserving exact pre-inline-ID staging_mb)
    if (tap_cfg.probe || tap_cfg.gbuf_enabled || tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.preui_enabled) {
        char jpath[512];
        snprintf(jpath, sizeof(jpath), "%s/pass_map_f%06llu.json", tap_dir.c_str(), (unsigned long long)fid);
        std::string pm_path(jpath);
        const size_t n_copies = tap_frame.copies.size();
        const size_t stg_bytes = (size_t)pre_id_staging_cursor;
        auto rps_copy = std::make_shared<std::vector<SmReplayTapRpLog>>(tap_frame.rps);
        tap_writer.enqueue_custom(pm_path, 65536u, [this, pm_path, fid, rps_copy = std::move(rps_copy), n_copies, stg_bytes](
                                      std::string& err, uint64_t& out_b) mutable -> bool {
            std::string txt = sm_replay_tap_format_pass_map_json(fid, *rps_copy, n_copies, stg_bytes);
            rps_copy.reset();
            const bool ok = smrast::tap::write_file_atomic(
                pm_path, reinterpret_cast<const uint8_t*>(txt.data()), txt.size(), nullptr, 0u, tap_writer.next_seq(), err);
            if (ok) out_b = txt.size();
            return ok;
        });
    }

    // 2. Write Pass-1 staged GBuffer & Pre-UI planes (.bin + optional .ppm preview) directly from tap_staging_ring
    // via AsyncTapWriter workers (zero main-thread memcpy; GPU-gated asynchronously via PendingTapStaging).
    bool inline_id_handled_async = false;
    if ((tap_staging_ptr || any_dev_scratch_copy || tap_frame.has_dev_scratch_copies) && (!tap_frame.copies.empty() || async_inline_id)) {
        struct GbufRpSummary { uint32_t w = 0u, h = 0u, color_cnt = 0u; uint32_t fmts[SM_REPLAY_TAP_MAX_MRT]{}; };
        std::unordered_map<uint32_t, GbufRpSummary> gbuf_rp_info;
        for (const auto& cr : tap_frame.copies) {
            if (cr.att_idx < SM_REPLAY_TAP_MAX_MRT) {
                auto& gs = gbuf_rp_info[cr.rp_idx];
                gs.w = cr.w; gs.h = cr.h;
                if (cr.att_idx + 1u > gs.color_cnt) gs.color_cnt = cr.att_idx + 1u;
                gs.fmts[cr.att_idx] = (uint32_t)cr.fmt;
            }
        }
        bool has_normal_copy = false;
        TapCopyRec normal_copy{};
        uint32_t primary_gbuf_rp = UINT32_MAX;
        uint32_t primary_gbuf_w = 0u, primary_gbuf_h = 0u, gbuf_color_cnt = 0u;
        uint32_t gbuf_color_fmts[SM_REPLAY_TAP_MAX_MRT]{};
        for (const auto& kv : gbuf_rp_info) {
            const uint32_t rpi = kv.first;
            const auto& gs = kv.second;
            if (tap_cfg.gbuf_rp >= 0 && static_cast<int32_t>(rpi) != tap_cfg.gbuf_rp) continue;
            const uint64_t area = static_cast<uint64_t>(gs.w) * gs.h;
            const uint64_t best_area = static_cast<uint64_t>(primary_gbuf_w) * primary_gbuf_h;
            const bool better = (primary_gbuf_rp == UINT32_MAX) ||
                                (area > best_area) ||
                                (area == best_area && gs.color_cnt > gbuf_color_cnt) ||
                                (area == best_area && gs.color_cnt == gbuf_color_cnt && rpi > primary_gbuf_rp);
            if (better) {
                primary_gbuf_rp = rpi;
                primary_gbuf_w = gs.w; primary_gbuf_h = gs.h;
                gbuf_color_cnt = gs.color_cnt;
                memcpy(gbuf_color_fmts, gs.fmts, sizeof(gbuf_color_fmts));
            }
        }

        // Universal SPIR-V IR GBuffer Normal MRT Auto-Detection:
        // Vote across the primary GBuffer RP (and matching full-res buckets), rejecting packed nonlinear velocity!
        if (tap_cfg.gbuf_rp < 0 && primary_gbuf_rp != UINT32_MAX &&
            tap_frame.id_depth_copy_idx < tap_frame.copies.size()) {
            auto& dcr = tap_frame.copies[(size_t)tap_frame.id_depth_copy_idx];
            if (dcr.att_idx == SM_REPLAY_TAP_ATT_DEPTH && dcr.w == primary_gbuf_w && dcr.h == primary_gbuf_h) {
                dcr.rp_idx = primary_gbuf_rp;
            }
        }
        if (tap_cfg.gbuf_enabled && primary_gbuf_rp != UINT32_MAX && gbuf_color_cnt > 0u && !tap_fs_normal_info.empty()) {
            uint32_t normal_votes[SM_REPLAY_TAP_MAX_MRT]{};
            uint32_t vel_votes[SM_REPLAY_TAP_MAX_MRT]{};
            uint64_t primary_dep_id = tap_frame.id_target_dep_img_id;
            uint64_t primary_col0_id = tap_frame.id_target_col0_img_id;
            for (const auto& rpl : tap_frame.rps) {
                if (rpl.rp_idx == primary_gbuf_rp) {
                    if (primary_dep_id == 0ull) primary_dep_id = rpl.dep_img_id;
                    if (primary_col0_id == 0ull) primary_col0_id = rpl.col0_img_id;
                    break;
                }
            }
            std::unordered_set<uint32_t> primary_gbuf_rps;
            primary_gbuf_rps.insert(primary_gbuf_rp);
            for (const auto& rpl : tap_frame.rps) {
                if (!sm_replay_tap_is_gbuf_candidate(rpl, tap_cfg)) continue;
                if (rpl.rp_idx > primary_gbuf_rp) continue;
                if (rpl.width != primary_gbuf_w || rpl.height != primary_gbuf_h) continue;
                const bool same_dep = (primary_dep_id != 0ull && rpl.dep_img_id == primary_dep_id);
                const bool same_col0 = (primary_col0_id != 0ull && rpl.col0_img_id == primary_col0_id);
                if (!same_dep && !same_col0) continue;
                primary_gbuf_rps.insert(rpl.rp_idx);
            }
            for (const auto& d : tap_frame.draws) {
                if (!primary_gbuf_rps.count(d.rp_idx) || d.fs_hash == 0ull) continue;
                auto fit = tap_fs_normal_info.find(d.fs_hash);
                if (fit == tap_fs_normal_info.end()) continue;
                const auto& ni = fit->second;
                if (ni.normal_loc >= 0 && ni.normal_loc < (int32_t)SM_REPLAY_TAP_MAX_MRT) {
                    normal_votes[ni.normal_loc]++;
                }
                for (uint32_t k = 0; k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                    if (ni.is_packed_velocity[k]) vel_votes[k]++;
                }
            }
            int32_t best_norm_att = -1;
            uint32_t best_norm_v = 0u;
            for (uint32_t k = 0; k < gbuf_color_cnt && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                if (normal_votes[k] > best_norm_v && normal_votes[k] > vel_votes[k]) {
                    best_norm_v = normal_votes[k];
                    best_norm_att = (int32_t)k;
                }
            }
            char mpath[512];
            snprintf(mpath, sizeof(mpath), "%s/f%06llu_gbuf_meta.json", tap_dir.c_str(), (unsigned long long)fid);
            tap_writer.enqueue_atomic_text(
                mpath, sm_replay_tap_format_gbuf_meta_json(fid, best_norm_att, normal_votes, vel_votes,
                                                           gbuf_color_cnt, gbuf_color_fmts,
                                                           primary_gbuf_rp, primary_gbuf_w, primary_gbuf_h));
            if (best_norm_att >= 0) {
                for (const auto& cr : tap_frame.copies) {
                    if (cr.rp_idx == primary_gbuf_rp && (int32_t)cr.att_idx == best_norm_att) {
                        has_normal_copy = true;
                        normal_copy = cr;
                        break;
                    }
                }
            }
        }
        const uint32_t stg_slot = tap_staging_idx;
        PendingTapStaging& ps = tap_staging_pending[stg_slot];
        ps = PendingTapStaging{};
        ps.pending = true;
        ps.fid = fid;
        ps.wait_sem_val = (frame_gpu_done || !have_present_ticket) ? 0ull : last_present_sem_val;
        ps.export_previews = tap_cfg.export_previews;
        ps.tap_dir = tap_dir;
        ps.copies.clear();
        ps.copies.reserve(tap_frame.copies.size());
        for (const auto& cr : tap_frame.copies) {
            if (tap_cfg.preui_rp < 0 && cr.att_idx == SM_REPLAY_TAP_ATT_PREUI &&
                primary_gbuf_rp != UINT32_MAX && cr.rp_idx <= primary_gbuf_rp) {
                continue;
            }
            ps.copies.push_back(cr);
        }
        ps.has_normal_copy = has_normal_copy;
        ps.normal_copy = std::move(normal_copy);
        if (async_inline_id) {
            ps.has_inline_id = true;
            ps.inline_id_rp = tap_frame.id_target_rp;
            ps.inline_id_w = tap_frame.inline_draw_only_w;
            ps.inline_id_h = tap_frame.inline_draw_only_h;
            ps.inline_id_off = async_inline_id_off;
        }
        auto& dss = tap_dev_scratch[tap_dev_scratch_idx & 1u];
        std::vector<VkBufferCopy> dev_copies;
        uint64_t max_dev_end = 0ull;
        bool ds_copy_ok = true;
        if ((any_dev_scratch_copy || tap_frame.has_dev_scratch_copies)) {
            stat_tap_dev_scratch_frames++;
            stat_tap_dev_scratch_overwrites += tap_frame.overwrite_count;
            if (dss.buf && CmdCopyBuffer) {
                dev_copies.reserve(ps.copies.size() + 1u);
                auto add_dev_copy = [&](const TapCopyRec& cr) {
                    if (!cr.in_dev_scratch || cr.bytes == 0ull) return;
                    for (const auto& ex : dev_copies) {
                        if (ex.srcOffset == cr.staging_off && ex.size == cr.bytes) return;
                    }
                    dev_copies.push_back({cr.staging_off, cr.staging_off, cr.bytes});
                    if (cr.staging_off + cr.bytes > max_dev_end) max_dev_end = cr.staging_off + cr.bytes;
                };
                for (const auto& cr : ps.copies) add_dev_copy(cr);
                if (ps.has_normal_copy) add_dev_copy(ps.normal_copy);
            }
        }
        if (!dev_copies.empty() && (!ensure_tap_staging(max_dev_end) || max_dev_end > tap_staging_cap)) {
            ds_copy_ok = false;
            ps.faulted = true;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: tap_dev_scratch flush ensure_tap_staging(%llu) failed (fid=%llu)\n",
                    (unsigned long long)max_dev_end, (unsigned long long)fid);
        }
        const bool need_stg_xfer = ds_copy_ok && (!dev_copies.empty() || !direct_gbuf_xfers.empty() || async_inline_id);
        if (need_stg_xfer) {
            VkBuffer dst_stg = tap_staging_buf;
            const bool id_written = tap_frame.inline_draw_cleared;
            VkImage id_im = tap_frame.inline_draw_only_img;
            const uint32_t id_w = tap_frame.inline_draw_only_w, id_h = tap_frame.inline_draw_only_h;
            auto record_stg_xfer = [&](VkCommandBuffer cbuf) {
                if (!dev_copies.empty()) {
                    VkMemoryBarrier bmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                    CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 1u, &bmb, 0, nullptr, 0, nullptr);
                    CmdCopyBuffer(cbuf, dss.buf, dst_stg, (uint32_t)dev_copies.size(), dev_copies.data());
                }
                if (!direct_gbuf_xfers.empty()) {
                    VkImageMemoryBarrier pre[SM_REPLAY_TAP_MAX_MRT + 1u]{};
                    VkImageMemoryBarrier post[SM_REPLAY_TAP_MAX_MRT + 1u]{};
                    uint32_t nb = 0u;
                    for (const auto& dx : direct_gbuf_xfers) {
                        if (dx.eff_lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) continue;
                        bool dup = false;
                        for (uint32_t j = 0u; j < nb; ++j) {
                            if (pre[j].image == dx.im && pre[j].subresourceRange.baseMipLevel == dx.base_mip &&
                                pre[j].subresourceRange.baseArrayLayer == dx.base_layer) { dup = true; break; }
                        }
                        if (dup) continue;
                        pre[nb] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            dx.eff_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dx.im,
                            {dx.bar_asp, dx.base_mip, 1u, dx.base_layer, 1u}};
                        post[nb] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dx.eff_lay,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dx.im,
                            {dx.bar_asp, dx.base_mip, 1u, dx.base_layer, 1u}};
                        nb++;
                    }
                    if (nb > 0u) {
                        CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           0, 0, nullptr, 0, nullptr, nb, pre);
                    }
                    for (const auto& dx : direct_gbuf_xfers) {
                        VkBufferImageCopy reg{};
                        reg.bufferOffset = dx.off;
                        reg.imageSubresource = {dx.cpy_asp, dx.base_mip, dx.base_layer, 1u};
                        reg.imageExtent = {dx.w, dx.h, 1u};
                        CmdCopyImageToBuffer(cbuf, dx.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_stg, 1u, &reg);
                    }
                    if (nb > 0u) {
                        CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           0, 0, nullptr, 0, nullptr, nb, post);
                    }
                }
                if (async_inline_id) {
                    VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        id_written ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, id_im,
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 0, nullptr, 0, nullptr, 1u, &to_src);
                    VkBufferImageCopy reg{};
                    reg.bufferOffset = async_inline_id_off;
                    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    reg.imageExtent = {id_w, id_h, 1};
                    CmdCopyImageToBuffer(cbuf, id_im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_stg, 1u, &reg);
                }
            };
            const bool must_sync_stg = (!mq_async_ok || tap_cfg.auto_roi_enabled || tap_cfg.dual_hide_enabled ||
                                        (tap_cfg.id_pass_enabled && !async_inline_id));
            if (mq_async_ok && !must_sync_stg) {
                auto ticket = submit_mq_readback_cmd(record_stg_xfer, /*wait_all_lanes=*/!frame_gpu_done);
                if (ticket) {
                    ps.wait_sem_val = *ticket;
                    if (!dev_copies.empty()) dss.last_rb_ticket = *ticket;
                    if (tap_rb_sem && (!direct_gbuf_xfers.empty() || async_inline_id)) {
                        require_render_rb_wait(*ticket);
                        bool need_up_w = false;
                        for (const auto& dx : direct_gbuf_xfers) {
                            auto& prev_t = present_img_rb_ticket[dx.im];
                            if (*ticket > prev_t) prev_t = *ticket;
                            if (dx.eff_lay != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                                need_up_w = true;
                            }
                        }
                        if (need_up_w) require_upload_rb_wait(*ticket);
                    }
                    if (async_inline_id) {
                        inline_id_handled_async = true;
                        tap_id_w = id_w; tap_id_h = id_h;
                        printf("[smrast_replay --tap] ID-Pass f%06llu: inline draw-id MRT %zu RP(s) (draws=%llu, id_pipes=%llu ok/%llu fail) on %ux%u depth fmt=%d\n",
                               (unsigned long long)fid, tap_frame.inline_draw_only_rps.size(),
                               (unsigned long long)tap_frame.inline_id_draws,
                               (unsigned long long)tap_frame.id_pipes_ok, (unsigned long long)tap_frame.id_pipes_fail,
                               id_w, id_h, (int)tap_frame.id_target_depth_fmt);
                    }
                } else {
                    ps.pending = false;
                    sync_faulted = true;
                }
            } else {
                ResetCommandBuffer(aux_cb, 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                BeginCommandBuffer(aux_cb, &bi);
                record_stg_xfer(aux_cb);
                EndCommandBuffer(aux_cb);
                if (submit_aux_cb_wait(q_slots[0]) == VK_SUCCESS) {
                    ps.wait_sem_val = 0ull;
                    if (async_inline_id) inline_id_handled_async = true;
                } else {
                    ps.pending = false;
                }
            }
        }
        sm_update_dev_scratch_hysteresis(resource_plan.allow_dev_scratch, tap_frame.overwrite_count,
                                         tap_dev_scratch_active, tap_dev_scratch_idle_streak);
        tap_staging_dirty = true;
        if (ds_copy_ok) {
            tap_staging_gpu_unwaited = (ps.pending && ps.wait_sem_val > last_present_waited_val);
            if (ps.pending && ps.wait_sem_val <= last_present_waited_val) {
                (void)harvest_pending_tap_staging(stg_slot);
            } else {
                poll_completed_tap_staging();
            }
        }
    } else if (tap_staging_dirty) {
        tap_staging_gpu_unwaited = !frame_gpu_done;
    }

    // 3. Track B Single-Pass Inline Pixel-Level Asset Provenance + DrawID MRT readback (zero heuristics!)
    bool draws_jsonl_deferred = false;
    if (tap_cfg.asset_mrt_enabled && tap_frame.inline_asset_cleared && tap_asset_img && tap_asset_draw_img && tap_asset_w > 0 && tap_asset_h > 0) {
        // For 7-MRT BasePasses (nc==7, e.g. UE4/UE5 on DX11/DX12), maxColorAttachments==8 allows only
        // the [7] Asset-MRT inline; recover exact per-pixel draw_ids via our 1-attachment depth-equal ID-Pass!
        std::vector<uint32_t> draw_ids_7mrt;
        if (tap_frame.inline_has_7mrt && !tap_frame.inline_7mrt_shadow_done) {
            tap_run_id_pass_and_roi(tap_dir, &draw_ids_7mrt);
        }
        const size_t px_cnt = (size_t)tap_asset_w * (size_t)tap_asset_h;
        const VkDeviceSize asset_bytes = (VkDeviceSize)px_cnt * 16ull;
        const VkDeviceSize draw_bytes = (VkDeviceSize)px_cnt * 4ull;
        const VkDeviceSize draw_off = (asset_bytes + 63ull) & ~63ull;
        // Collect unique full-res GPU RT provenance slices populated by BDA Render-Graph Taint
        struct RtCopyItem { uint32_t base_word = 0u; VkDeviceSize rb_off = 0ull; };
        std::vector<RtCopyItem> rt_copies;
        std::unordered_map<uint32_t, VkDeviceSize> slice_to_rb_off;
        VkDeviceSize total_rb_bytes = (draw_off + draw_bytes + 63ull) & ~63ull;
        if (taint_ready && taint_img_prov_buf && !taint_dirty_imgs.empty()) {
            for (uint64_t diid : taint_dirty_imgs) {
                auto sit = taint_img_slices.find(diid);
                if (sit == taint_img_slices.end()) continue;
                const TaintImgSlice& sl = sit->second;
                if (sl.base_word == 0u || sl.w != tap_asset_w || sl.h != tap_asset_h) continue;
                if (slice_to_rb_off.find(sl.base_word) == slice_to_rb_off.end()) {
                    slice_to_rb_off[sl.base_word] = total_rb_bytes;
                    rt_copies.push_back({sl.base_word, total_rb_bytes});
                    total_rb_bytes += ((VkDeviceSize)px_cnt * 4ull + 63ull) & ~63ull;
                }
            }
        }
        // Collect amortized O(1) unseen IB slices (head<=256 + tail<=64 indices, <=1280 B each) for this frame
        std::vector<PendingDrawIbRec> pending_ib_draws;
        std::vector<PendingIndIbRec> pending_ind_ib;
        std::vector<VkBufferCopy> ind_ib_rb_copies;
        std::vector<IbMissCopyRec> ib_miss_copies;
        std::unordered_set<IbSliceKey, IbSliceKeyHash> ib_miss_seen;
        if (asset_tag_active && (!tap_frame.ind_ib_copies.empty() || !tap_frame.direct_gpu_ib_draws.empty())) {
            pending_ib_draws.reserve(tap_frame.ind_ib_copies.size() + tap_frame.direct_gpu_ib_draws.size());
            for (const auto& dr : tap_frame.direct_gpu_ib_draws) {
                if (dr.draw_vec_idx < tap_frame.draws.size() && dr.idx_cnt >= 3u) {
                    pending_ib_draws.push_back({dr.draw_vec_idx, {dr.ib_buf_id, dr.byte_off, dr.idx_cnt, dr.ib_type & 1u, get_buf_content_ver(dr.ib_buf_id)}});
                }
            }
            if (!frame_gpu_done && async_ind_ib && tap_staging_buf != VK_NULL_HANDLE) {
                VkDeviceSize dst_off = (total_rb_bytes + 15ull) & ~15ull;
                pending_ind_ib.reserve(tap_frame.ind_ib_copies.size());
                for (const auto& ic : tap_frame.ind_ib_copies) {
                    if (ic.draw_vec_idx >= tap_frame.draws.size() || ic.staging_off + 20ull > tap_staging_cap) continue;
                    pending_ind_ib.push_back({ic.draw_vec_idx, ic.ib_buf_id, ic.ib_off, ic.ib_type,
                                              get_buf_content_ver(ic.ib_buf_id), dst_off});
                    if (!ind_ib_rb_copies.empty() &&
                        ind_ib_rb_copies.back().srcOffset + ind_ib_rb_copies.back().size == ic.staging_off &&
                        ind_ib_rb_copies.back().dstOffset + ind_ib_rb_copies.back().size == dst_off) {
                        ind_ib_rb_copies.back().size += 20ull;
                    } else {
                        ind_ib_rb_copies.push_back({ic.staging_off, dst_off, 20ull});
                    }
                    dst_off += 20ull;
                }
                if (!ind_ib_rb_copies.empty()) total_rb_bytes = (dst_off + 15ull) & ~15ull;
            } else if (tap_staging_ptr) {
                for (const auto& ic : tap_frame.ind_ib_copies) {
                    if (ic.draw_vec_idx >= tap_frame.draws.size()) continue;
                    if (ic.staging_off + 20ull > tap_staging_cap) continue;
                    uint32_t w[5]{};
                    std::memcpy(w, tap_staging_ptr + ic.staging_off, 20u);
                    const uint32_t idx_cnt = w[0], inst_cnt = w[1], first_idx = w[2];
                    if (idx_cnt < 3u || inst_cnt == 0u) continue;
                    const uint32_t tbit = (ic.ib_type == 1u) ? 1u : 0u;
                    const uint64_t boff = ic.ib_off + (uint64_t)first_idx * (tbit ? 4ull : 2ull);
                    pending_ib_draws.push_back({ic.draw_vec_idx, {ic.ib_buf_id, boff, idx_cnt, tbit, get_buf_content_ver(ic.ib_buf_id)}});
                }
            }
            for (const auto& pd : pending_ib_draws) {
                auto cit = ib_slice_cache.find(pd.key);
                if (cit != ib_slice_cache.end()) {
                    auto& dm = tap_frame.draws[pd.draw_vec_idx];
                    apply_ib_tag_to_draw(dm, cit->second);
                    continue;
                }
                if (!ib_miss_seen.insert(pd.key).second) continue;
                VkBuffer vk_ib = lookup(bufs, pd.key.ib_id);
                auto bsit = buf_sizes.find(pd.key.ib_id);
                const uint64_t elem_sz = pd.key.idx_type ? 4ull : 2ull;
                const uint64_t need_ib = (uint64_t)pd.key.idx_cnt * elem_sz;
                if (!vk_ib || bsit == buf_sizes.end() || pd.key.byte_off > bsit->second || need_ib > bsit->second - pd.key.byte_off) {
                    continue;
                }
                const uint32_t head_n = std::min<uint32_t>(pd.key.idx_cnt, 256u);
                const uint32_t tail_start = (pd.key.idx_cnt > 256u) ? std::max<uint32_t>(256u, pd.key.idx_cnt - 64u) : pd.key.idx_cnt;
                const uint32_t tail_n = pd.key.idx_cnt - tail_start;
                const VkDeviceSize copy_bytes = (VkDeviceSize)(head_n + tail_n) * elem_sz;
                ib_miss_copies.push_back({pd.key, vk_ib, head_n, tail_start, tail_n, total_rb_bytes});
                total_rb_bytes += (copy_bytes + 15ull) & ~15ull;
            }
        }
        struct IndIbSnapRec { uint64_t buf_id; VkBuffer vk_buf; VkDeviceSize sz; VkDeviceSize rb_off; };
        std::vector<IndIbSnapRec> ind_ib_snap_copies;
        if (!pending_ind_ib.empty() && !tap_dyn_ind_ib_bufs.empty()) {
            std::unordered_set<uint64_t> snap_seen;
            VkDeviceSize snap_tot = 0ull;
            for (const auto& pi : pending_ind_ib) {
                if (pi.ib_buf_id == 0ull || tap_dyn_ind_ib_bufs.count(pi.ib_buf_id) == 0u) continue;
                if (!snap_seen.insert(pi.ib_buf_id).second) continue;
                VkBuffer vk_ib = lookup(bufs, pi.ib_buf_id);
                auto bsi = buf_sizes.find(pi.ib_buf_id);
                if (!vk_ib || bsi == buf_sizes.end() || bsi->second == 0ull || bsi->second > (16ull << 20)) continue;
                if (snap_tot + bsi->second > (32ull << 20)) continue;
                const VkDeviceSize soff = (total_rb_bytes + 255ull) & ~255ull;
                ind_ib_snap_copies.push_back({pi.ib_buf_id, vk_ib, bsi->second, soff});
                total_rb_bytes = soff + bsi->second;
                snap_tot += bsi->second;
            }
        }
        if (rotate_readback_slot() && ensure_readback(total_rb_bytes)) {
            const uint32_t red_slot = rb_ring_idx;
            const bool run_gpu_reduce = ensure_tap_gpu_reducer(red_slot) && tap_reduce_ptr[red_slot] != nullptr;
            auto record_asset_rb = [&](VkCommandBuffer cbuf) {
                VkImageMemoryBarrier bs[2]{};
                VkImage ims[2] = {tap_asset_img, tap_asset_draw_img};
                if (run_gpu_reduce) {
                    for (uint32_t i = 0; i < 2u; ++i) {
                        bs[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[i],
                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    }
                    // Zero 32B header (except table_mask at offset 12), fill keys[] with 0xFFFFFFFF and counts[] with 0
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], 0, 12ull, 0u);
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], 12ull, 4ull, kTapReduceSlots - 1u);
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], 16ull, 16ull, 0u);
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], kTapReduceKeysOff, kTapReduceKeysBytes, 0xFFFFFFFFu);
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], kTapReduceCntsOff, kTapReduceCntsBytes, 0u);
                    VkMemoryBarrier rmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                    CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       0, 1u, &rmb, 0, nullptr, 2u, bs);
                    CmdBindPipeline(cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, tap_reduce_pipe);
                    CmdBindDescriptorSets(cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, tap_reduce_pl, 0u, 1u, &tap_reduce_ds[red_slot], 0u, nullptr);
                    uint32_t pc[2] = {tap_asset_w, tap_asset_h};
                    CmdPushConstants(cbuf, tap_reduce_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 8u, pc);
                    CmdDispatch(cbuf, (tap_asset_w + 15u) / 16u, (tap_asset_h + 15u) / 16u, 1u);
                    for (uint32_t i = 0; i < 2u; ++i) {
                        bs[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[i],
                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    }
                } else {
                    for (uint32_t i = 0; i < 2u; ++i) {
                        bs[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[i],
                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    }
                }
                VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT};
                const auto& ep_ib_misses = pending_tap_epochs[red_slot].ib_miss_copies;
                const bool need_buf_bar = (run_gpu_reduce || !rt_copies.empty() || !ep_ib_misses.empty() || !ind_ib_rb_copies.empty() || !ind_ib_snap_copies.empty());
                CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                   0, need_buf_bar ? 1u : 0u, need_buf_bar ? &tmb : nullptr, 0, nullptr, 2, bs);
                VkBufferImageCopy r0{};
                r0.bufferOffset = 0;
                r0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r0.imageExtent = {tap_asset_w, tap_asset_h, 1};
                CmdCopyImageToBuffer(cbuf, tap_asset_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &r0);
                VkBufferImageCopy r1{};
                r1.bufferOffset = draw_off;
                r1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r1.imageExtent = {tap_asset_w, tap_asset_h, 1};
                CmdCopyImageToBuffer(cbuf, tap_asset_draw_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &r1);
                for (const auto& rc : rt_copies) {
                    VkBufferCopy bc{(VkDeviceSize)rc.base_word * 4ull, rc.rb_off, (VkDeviceSize)px_cnt * 4ull};
                    CmdCopyBuffer(cbuf, taint_img_prov_buf, rb_buf, 1, &bc);
                }
                if (CmdCopyBuffer && !ind_ib_rb_copies.empty()) {
                    CmdCopyBuffer(cbuf, tap_staging_buf, rb_buf, (uint32_t)ind_ib_rb_copies.size(), ind_ib_rb_copies.data());
                }
                if (CmdCopyBuffer && !ind_ib_snap_copies.empty()) {
                    for (const auto& sc : ind_ib_snap_copies) {
                        VkBufferCopy bc{0ull, sc.rb_off, sc.sz};
                        CmdCopyBuffer(cbuf, sc.vk_buf, rb_buf, 1u, &bc);
                    }
                }
                if (CmdCopyBuffer) {
                    for (const auto& mc : ep_ib_misses) {
                        const VkDeviceSize esz = mc.key.idx_type ? 4ull : 2ull;
                        VkBufferCopy bcs[2]{};
                        uint32_t nbc = 1u;
                        bcs[0] = {mc.key.byte_off, mc.rb_off, (VkDeviceSize)mc.head_n * esz};
                        if (mc.tail_n > 0u) {
                            bcs[1] = {mc.key.byte_off + (VkDeviceSize)mc.tail_start * esz,
                                      mc.rb_off + (VkDeviceSize)mc.head_n * esz,
                                      (VkDeviceSize)mc.tail_n * esz};
                            nbc = 2u;
                        }
                        CmdCopyBuffer(cbuf, mc.vk_buf, rb_buf, nbc, bcs);
                    }
                }
            };
            // Populate concurrent TapEpoch slot (P0-07 / P2-03) and dispatch via unified TapOutputPipeline
            PendingTapAssetEpoch& ep = pending_tap_epochs[rb_ring_idx];
            ep = PendingTapAssetEpoch{};
            ep.fid = fid;
            ep.w = tap_asset_w;
            ep.h = tap_asset_h;
            ep.draw_off = draw_off;
            ep.run_gpu_reduce = run_gpu_reduce;
            ep.write_draws_jsonl = true;
            ep.tap_dir = tap_dir;
            ep.inline_id_rps = tap_frame.inline_id_rps;
            ep.inline_id_draws = tap_frame.inline_id_draws;
            ep.id_pipes_ok = tap_frame.id_pipes_ok;
            ep.id_pipes_fail = tap_frame.id_pipes_fail;
            ep.draws = tap_frame.draws;
            ep.ds_snaps = std::move(tap_frame.ds_snaps);
            ep.draw_ids_7mrt = std::move(draw_ids_7mrt);
            if (!rt_copies.empty()) {
                for (uint64_t diid : taint_dirty_imgs) {
                    auto sit = taint_img_slices.find(diid);
                    if (sit == taint_img_slices.end()) continue;
                    auto oit = slice_to_rb_off.find(sit->second.base_word);
                    if (oit != slice_to_rb_off.end()) ep.rt_img_rb_off[diid] = oit->second;
                }
            }
            ep.ib_miss_copies = std::move(ib_miss_copies);
            ep.pending_ib_draws = std::move(pending_ib_draws);
            ep.pending_ind_ib = std::move(pending_ind_ib);
            for (const auto& sc : ind_ib_snap_copies) ep.ib_rb_snap_off[sc.buf_id] = sc.rb_off;
            if (!ep.pending_ind_ib.empty()) {
                for (const auto& pi : ep.pending_ind_ib) {
                    if (pi.ib_buf_id != 0ull && ep.ib_rb_snap_off.count(pi.ib_buf_id) == 0u) {
                        ep.pending_ind_ib_bufs.insert(pi.ib_buf_id);
                        const uint64_t mid = res_versions.buf_mem_id(pi.ib_buf_id);
                        if (mid != 0ull) ep.pending_ind_ib_mems.insert(mid);
                    }
                }
            }

            // Section 5.2 (v2:309-310): O(1) persistent COW snapshot of binding/view/image metadata.
            // Avoids copying entire DX12 bindless heaps (~20k-500k views) on the main thread;
            // the worker resolves only the ~100-300 unique images actually visible on screen.
            {
                const auto fzt0 = std::chrono::steady_clock::now();
                ep.frozen_ds_snap = ds_img_views.snapshot();
                ep.frozen_view_to_img_snap = cow_view_to_img.snapshot();
                ep.frozen_img_rec_snap = cow_img_rec.snapshot();
                ep.use_manuka = (resolver_ctx.frozen && smas02_index.is_open() &&
                                 smas02_index.info().sha256_hex == resolver_ctx.snapshot_digest_sha256);
                prof_tap_freeze_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fzt0).count();
            }

            const uint32_t sub_slot = rb_ring_idx & 1u;
            stat_tap_slot_submits[sub_slot]++;
            if (tap_last_submit_slot >= 0 && tap_last_submit_slot != static_cast<int32_t>(sub_slot)) {
                stat_tap_slot_alternations++;
            }
            tap_last_submit_slot = static_cast<int32_t>(sub_slot);

            if (seen_mq && !schedule_single_queue && WaitSemaphores && rsem_ff) {
                auto ticket = submit_mq_readback_cmd(record_asset_rb, /*wait_all_lanes=*/true);
                if (ticket) {
                    ep.wait_sem_val = *ticket;
                    if (tap_rb_sem) {
                        tap_asset_ring[tap_asset_idx & 1u].last_rb_ticket = *ticket;
                        if (!rt_copies.empty()) taint_rb_ticket = *ticket;
                        if (!ep.ib_miss_copies.empty() || !ep.pending_ind_ib_bufs.empty() || !ind_ib_snap_copies.empty()) {
                            require_upload_rb_wait(*ticket);
                            require_render_rb_wait(*ticket);
                        }
                    }
                    ep.pending = true;
                    if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) pending_ind_ib_epochs++;
                    if (!ind_ib_rb_copies.empty() && tap_staging_idx < kTapStagingSlots) {
                        PendingTapStaging& sps = tap_staging_pending[tap_staging_idx];
                        if (!sps.pending) {
                            sps = PendingTapStaging{};
                            sps.pending = true;
                            sps.fid = fid;
                            sps.wait_sem_val = *ticket;
                        } else if (*ticket > sps.wait_sem_val) {
                            sps.wait_sem_val = *ticket;
                        }
                        tap_staging_dirty = true;
                        tap_staging_gpu_unwaited = true;
                    }
                    ep.state = smrast::tap::TapEpochState::Submitted;
                    draws_jsonl_deferred = true;
                    uint32_t pend_now = 0u;
                    for (uint32_t ps = 0u; ps < active_tap_rb_slots; ++ps) {
                        if (pending_tap_epochs[ps].pending) pend_now++;
                    }
                    if (pend_now > stat_tap_max_pending_epochs) stat_tap_max_pending_epochs = pend_now;
                } else {
                    ep.pending = false;
                    ep.state = smrast::tap::TapEpochState::Free;
                    sync_faulted = true;
                }
                // Async concurrent TapEpoch: return immediately with ZERO CPU WaitSemaphores stall!
                // Harvested on ring wrap (Frame N+2) or at replay EOF via flush_all_pending_tap_epochs().
            } else {
                ResetCommandBuffer(aux_cb, 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                BeginCommandBuffer(aux_cb, &bi);
                record_asset_rb(aux_cb);
                EndCommandBuffer(aux_cb);
                if (submit_aux_cb_wait(q_slots[0]) == VK_SUCCESS) {
                    ep.wait_sem_val = 0ull;
                    ep.pending = true;
                    ep.state = smrast::tap::TapEpochState::Submitted;
                    uint32_t pend_now = 0u;
                    for (uint32_t ps = 0u; ps < active_tap_rb_slots; ++ps) {
                        if (pending_tap_epochs[ps].pending) pend_now++;
                    }
                    if (pend_now > stat_tap_max_pending_epochs) stat_tap_max_pending_epochs = pend_now;
                    draws_jsonl_deferred = true;
                    stat_tap_immediate_harvests++;
                    harvest_pending_tap_epoch(rb_ring_idx);
                }
            }
        }
    } else if (!inline_id_handled_async && (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled)) {
        tap_run_id_pass_and_roi(tap_dir);
    }

    // Write Draws JSONL after ID-Pass so GPU-readback ind_geo_key & stable_id match the exported ID map!
    // (When Asset-MRT submits an epoch, draws.jsonl is committed atomically inside the epoch harvest after ib_miss_copies
    // resolves, making ib_hash emission deterministic across runs and ring depths.)
    const size_t summary_draws = tap_frame.draws.size();
    if (!draws_jsonl_deferred && (tap_cfg.probe || tap_cfg.gbuf_enabled || tap_cfg.id_pass_enabled || tap_cfg.asset_mrt_enabled || tap_cfg.dual_hide_enabled || tap_cfg.preui_enabled)) {
        char jpath[512];
        snprintf(jpath, sizeof(jpath), "%s/f%06llu_draws.jsonl", tap_dir.c_str(), (unsigned long long)fid);
        std::string dj_path(jpath);
        const SmAssetIndex* aidx = asset_index.empty() ? nullptr : &asset_index;
        auto draws_mv = std::make_shared<std::vector<SmReplayTapDrawMeta>>(std::move(tap_frame.draws));
        tap_writer.enqueue_custom(dj_path, 262144u, [this, dj_path, draws_mv = std::move(draws_mv), aidx](
                                      std::string& err, uint64_t& out_b) mutable -> bool {
            std::string txt = sm_replay_tap_format_draws_jsonl(*draws_mv, aidx);
            draws_mv.reset();
            const bool ok = smrast::tap::write_file_atomic(
                dj_path, reinterpret_cast<const uint8_t*>(txt.data()), txt.size(), nullptr, 0u, tap_writer.next_seq(), err);
            if (ok) out_b = txt.size();
            return ok;
        });
    }

    // 4. Execute Dual-Pass Hide Replay (skipped if hide_continuous already hid inline, or mask_only is set)
    bool has_any_hide = !tap_cfg.skip_draws.empty() || !tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty() ||
                        !tap_cfg.skip_vb0.empty() || !tap_cfg.skip_ib.empty() || !tap_cfg.skip_ind.empty() ||
                        !tap_cfg.skip_asset_ids.empty() || !tap_frame.auto_skip_draws.empty();
    if (tap_cfg.dual_hide_enabled && !tap_cfg.hide_continuous && !tap_cfg.mask_only && has_any_hide) {
        tap_run_hide_pass(iid, w, h, fmt, tap_dir);
    }

    printf("[smrast_replay --tap] Frame %llu summary: rps=%zu draws=%zu copies=%zu (%.1f MB) id_rp=%d -> %s\n",
           (unsigned long long)fid, tap_frame.rps.size(), summary_draws, tap_frame.copies.size(),
           (double)tap_frame.staging_cursor / (1024.0 * 1024.0),
           (tap_frame.id_target_rp == UINT32_MAX) ? -1 : (int)tap_frame.id_target_rp, tap_dir.c_str());
    fflush(stdout);
    tap_frame.active = false;
    tap_frame.pass_mode = TapPassMode::OFF;
}

} // namespace smrast::replay

#pragma once
// Per-Subresource VkImageLayout Tracker (P1-01 + Exact Snapshot Extension).
// Tracks whole-image and (aspect_idx, mip, arrayLayer) layouts across Vulkan barriers,
// render pass finalLayouts, and image destruction in O(1) without leaking stale layout
// entries across handle reuse or truncating >8 array layers.

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vulkan/vulkan.h>

namespace smrast::replay {

class ImageLayoutTracker {
public:
    // aspect_idx: 0 = color / depth / combined depth-stencil, 1 = separate stencil aspect
    static inline uint64_t pack_subres(uint32_t mip, uint32_t layer, uint8_t aspect_idx = 0u) noexcept {
        return (static_cast<uint64_t>(aspect_idx & 1u) << 63u) |
               (static_cast<uint64_t>(mip & 0x7FFFFFFFu) << 32u) |
               static_cast<uint64_t>(layer);
    }

    static inline uint8_t unpack_aspect(uint64_t k) noexcept { return static_cast<uint8_t>((k >> 63u) & 1ull); }
    static inline uint32_t unpack_mip(uint64_t k) noexcept { return static_cast<uint32_t>((k >> 32u) & 0x7FFFFFFFull); }
    static inline uint32_t unpack_layer(uint64_t k) noexcept { return static_cast<uint32_t>(k & 0xFFFFFFFFull); }

    void clear() {
        img_layouts_.clear();
        img_stencil_layouts_.clear();
        per_img_subres_.clear();
    }

    void set_whole(VkImage im, VkImageLayout nl) {
        if (!im) return;
        img_layouts_[im] = nl;
        img_stencil_layouts_.erase(im);
        per_img_subres_.erase(im);
    }

    void set_whole_aspect(VkImage im, uint8_t aspect_idx, VkImageLayout nl) {
        if (!im) return;
        if (aspect_idx == 0u) {
            img_layouts_[im] = nl;
        } else {
            img_stencil_layouts_[im] = nl;
        }
        auto pit = per_img_subres_.find(im);
        if (pit != per_img_subres_.end()) {
            for (auto it = pit->second.begin(); it != pit->second.end(); ) {
                if (unpack_aspect(it->first) == (aspect_idx & 1u)) it = pit->second.erase(it);
                else ++it;
            }
            if (pit->second.empty()) per_img_subres_.erase(pit);
        }
    }

    void set_range(VkImage im, const VkImageSubresourceRange& r, VkImageLayout nl,
                   uint32_t img_mips = 16u, uint32_t img_layers = 8u) {
        if (!im) return;
        const bool is_stencil_only = (r.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT);
        const bool is_depth_only   = (r.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
        const bool is_combined_ds  = ((r.aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ==
                                      (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
        const bool covers_all_mips = (r.baseMipLevel == 0u &&
            (r.levelCount == VK_REMAINING_MIP_LEVELS || r.levelCount >= img_mips));
        const bool covers_all_lays = (r.baseArrayLayer == 0u &&
            (r.layerCount == VK_REMAINING_ARRAY_LAYERS || r.layerCount >= img_layers));

        if (covers_all_mips && covers_all_lays) {
            if (is_stencil_only) {
                set_whole_aspect(im, 1u, nl);
            } else if (is_depth_only) {
                // Separate depth-only whole transition: keep existing stencil whole layout if any
                if (!img_stencil_layouts_.count(im)) {
                    auto lit = img_layouts_.find(im);
                    if (lit != img_layouts_.end()) img_stencil_layouts_[im] = lit->second;
                }
                set_whole_aspect(im, 0u, nl);
            } else {
                // Color or combined depth+stencil whole-image transition
                set_whole(im, nl);
            }
            return;
        }

        const uint32_t eff_mips = (r.levelCount == VK_REMAINING_MIP_LEVELS)
            ? (img_mips > r.baseMipLevel ? (img_mips - r.baseMipLevel) : 1u)
            : std::min<uint32_t>(r.levelCount, img_mips > r.baseMipLevel ? (img_mips - r.baseMipLevel) : r.levelCount);
        const uint32_t eff_lays = (r.layerCount == VK_REMAINING_ARRAY_LAYERS)
            ? (img_layers > r.baseArrayLayer ? (img_layers - r.baseArrayLayer) : 1u)
            : std::min<uint32_t>(r.layerCount, img_layers > r.baseArrayLayer ? (img_layers - r.baseArrayLayer) : r.layerCount);
        // Hard safety cap against malformed trace metadata (still supports up to 64 mips x 4096 layers!)
        const uint32_t max_mips = std::min<uint32_t>(eff_mips, 64u);
        const uint32_t max_lays = std::min<uint32_t>(eff_lays, 4096u);

        auto& sub = per_img_subres_[im];
        auto write_aspect = [&](uint8_t aidx) {
            for (uint32_t m = 0; m < max_mips; ++m) {
                for (uint32_t l = 0; l < max_lays; ++l) {
                    sub[pack_subres(r.baseMipLevel + m, r.baseArrayLayer + l, aidx)] = nl;
                }
            }
        };
        if (is_stencil_only) {
            write_aspect(1u);
        } else if (is_depth_only) {
            write_aspect(0u);
        } else {
            write_aspect(0u);
            if (is_combined_ds && (img_stencil_layouts_.count(im) || !sub.empty())) {
                write_aspect(1u);
            }
        }
    }

    VkImageLayout get_subres_aspect(VkImage im, uint8_t aspect_idx, uint32_t mip, uint32_t layer,
                                    VkImageLayout fallback) const {
        const uint8_t aidx = aspect_idx & 1u;
        auto pit = per_img_subres_.find(im);
        if (pit != per_img_subres_.end()) {
            auto sit = pit->second.find(pack_subres(mip, layer, aidx));
            if (sit != pit->second.end()) {
                return (sit->second != VK_IMAGE_LAYOUT_UNDEFINED) ? sit->second : fallback;
            }
        }
        if (aidx == 1u) {
            auto slit = img_stencil_layouts_.find(im);
            if (slit != img_stencil_layouts_.end()) {
                return (slit->second != VK_IMAGE_LAYOUT_UNDEFINED) ? slit->second : fallback;
            }
        }
        auto lit = img_layouts_.find(im);
        if (lit != img_layouts_.end() && lit->second != VK_IMAGE_LAYOUT_UNDEFINED) return lit->second;
        return fallback;
    }

    VkImageLayout get_subres(VkImage im, uint32_t mip, uint32_t layer, VkImageLayout fallback) const {
        return get_subres_aspect(im, 0u, mip, layer, fallback);
    }

    VkImageLayout get_whole(VkImage im, VkImageLayout fallback) const {
        auto lit = img_layouts_.find(im);
        if (lit != img_layouts_.end() && lit->second != VK_IMAGE_LAYOUT_UNDEFINED) return lit->second;
        return fallback;
    }

    bool has_non_undefined(VkImage im) const {
        auto lit = img_layouts_.find(im);
        if (lit != img_layouts_.end() && lit->second != VK_IMAGE_LAYOUT_UNDEFINED) return true;
        auto slit = img_stencil_layouts_.find(im);
        if (slit != img_stencil_layouts_.end() && slit->second != VK_IMAGE_LAYOUT_UNDEFINED) return true;
        auto pit = per_img_subres_.find(im);
        if (pit != per_img_subres_.end()) {
            for (const auto& kv : pit->second) {
                if (kv.second != VK_IMAGE_LAYOUT_UNDEFINED) return true;
            }
        }
        return false;
    }

    void erase(VkImage im) {
        img_layouts_.erase(im);
        img_stencil_layouts_.erase(im);
        per_img_subres_.erase(im);
    }

    template <typename Fn>
    void for_each_tracked_layout(Fn&& fn) const {
        for (const auto& kv : img_layouts_) {
            fn(kv.first, 0u, 0u, kv.second);
        }
        for (const auto& ikv : per_img_subres_) {
            for (const auto& skv : ikv.second) {
                if (unpack_aspect(skv.first) != 0u) continue;
                const uint32_t mip = unpack_mip(skv.first);
                const uint32_t lay = unpack_layer(skv.first);
                if (mip == 0u && lay == 0u && img_layouts_.count(ikv.first)) continue;
                fn(ikv.first, mip, lay, skv.second);
            }
        }
    }

    std::unordered_map<VkImage, VkImageLayout>& raw_whole_map() noexcept { return img_layouts_; }
    const std::unordered_map<VkImage, VkImageLayout>& raw_whole_map() const noexcept { return img_layouts_; }
    size_t subres_image_count() const noexcept { return per_img_subres_.size(); }

private:
    std::unordered_map<VkImage, VkImageLayout> img_layouts_;
    std::unordered_map<VkImage, VkImageLayout> img_stencil_layouts_;
    std::unordered_map<VkImage, std::unordered_map<uint64_t, VkImageLayout>> per_img_subres_;
};

} // namespace smrast::replay

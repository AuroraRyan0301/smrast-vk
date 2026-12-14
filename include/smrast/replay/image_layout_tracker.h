#pragma once
// Per-Subresource VkImageLayout Tracker (P1-01).
// Tracks whole-image and (mip, arrayLayer) layouts across Vulkan barriers, render passes,
// and image destruction in O(1) without leaking stale layout entries across handle reuse.

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vulkan/vulkan.h>

namespace smrast::replay {

class ImageLayoutTracker {
public:
    static inline uint64_t pack_subres(uint32_t mip, uint32_t layer) noexcept {
        return (static_cast<uint64_t>(mip) << 32u) | static_cast<uint64_t>(layer);
    }

    void clear() {
        img_layouts_.clear();
        per_img_subres_.clear();
    }

    void set_whole(VkImage im, VkImageLayout nl) {
        if (!im) return;
        img_layouts_[im] = nl;
        per_img_subres_.erase(im);
    }

    void set_range(VkImage im, const VkImageSubresourceRange& r, VkImageLayout nl) {
        if (!im) return;
        // Fast-path whole-image barriers (99%+ of DX12/Vulkan barriers): O(1), zero subresource bloat!
        if (r.baseMipLevel == 0u && r.baseArrayLayer == 0u &&
            r.levelCount == VK_REMAINING_MIP_LEVELS && r.layerCount == VK_REMAINING_ARRAY_LAYERS) {
            set_whole(im, nl);
            return;
        }
        const uint32_t max_mips = (r.levelCount == VK_REMAINING_MIP_LEVELS) ? 16u : std::min<uint32_t>(r.levelCount, 16u);
        const uint32_t max_lays = (r.layerCount == VK_REMAINING_ARRAY_LAYERS) ? 8u : std::min<uint32_t>(r.layerCount, 8u);
        if (r.baseMipLevel == 0u && r.baseArrayLayer == 0u) img_layouts_[im] = nl;
        auto& sub = per_img_subres_[im];
        for (uint32_t m = 0; m < max_mips; ++m) {
            for (uint32_t l = 0; l < max_lays; ++l) {
                sub[pack_subres(r.baseMipLevel + m, r.baseArrayLayer + l)] = nl;
            }
        }
    }

    VkImageLayout get_subres(VkImage im, uint32_t mip, uint32_t layer, VkImageLayout fallback) const {
        auto pit = per_img_subres_.find(im);
        if (pit != per_img_subres_.end()) {
            auto sit = pit->second.find(pack_subres(mip, layer));
            if (sit != pit->second.end() && sit->second != VK_IMAGE_LAYOUT_UNDEFINED) return sit->second;
        }
        auto lit = img_layouts_.find(im);
        if (lit != img_layouts_.end() && lit->second != VK_IMAGE_LAYOUT_UNDEFINED) return lit->second;
        return fallback;
    }

    VkImageLayout get_whole(VkImage im, VkImageLayout fallback) const {
        auto lit = img_layouts_.find(im);
        if (lit != img_layouts_.end() && lit->second != VK_IMAGE_LAYOUT_UNDEFINED) return lit->second;
        return fallback;
    }

    void erase(VkImage im) {
        img_layouts_.erase(im);
        per_img_subres_.erase(im);
    }

    template <typename Fn>
    void for_each_tracked_layout(Fn&& fn) const {
        for (const auto& kv : img_layouts_) {
            fn(kv.first, 0u, 0u, kv.second);
        }
        for (const auto& ikv : per_img_subres_) {
            for (const auto& skv : ikv.second) {
                const uint32_t mip = static_cast<uint32_t>(skv.first >> 32u);
                const uint32_t lay = static_cast<uint32_t>(skv.first & 0xFFFFFFFFu);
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
    std::unordered_map<VkImage, std::unordered_map<uint64_t, VkImageLayout>> per_img_subres_;
};

} // namespace smrast::replay

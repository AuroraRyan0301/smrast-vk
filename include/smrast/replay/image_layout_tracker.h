#pragma once
// Per-Subresource VkImageLayout Tracker (P1-01).
// Tracks whole-image and (mip, arrayLayer) layouts across Vulkan barriers, render passes,
// and image destruction without leaking stale layout entries across handle reuse.

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vulkan/vulkan.h>

namespace smrast::replay {

class ImageLayoutTracker {
public:
    struct SubresKey {
        VkImage img = VK_NULL_HANDLE;
        uint32_t mip = 0u;
        uint32_t layer = 0u;
        bool operator==(const SubresKey& o) const noexcept {
            return img == o.img && mip == o.mip && layer == o.layer;
        }
    };
    struct SubresKeyHash {
        size_t operator()(const SubresKey& k) const noexcept {
            return static_cast<size_t>(reinterpret_cast<uintptr_t>(k.img) ^
                                       (static_cast<uint64_t>(k.mip) * 0x9E3779B97F4A7C15ull) ^
                                       (static_cast<uint64_t>(k.layer) * 0xBF58476D1CE4E5B9ull));
        }
    };

    void clear() {
        img_layouts_.clear();
        subres_layouts_.clear();
    }

    void set_whole(VkImage im, VkImageLayout nl) {
        if (im) img_layouts_[im] = nl;
    }

    void set_range(VkImage im, const VkImageSubresourceRange& r, VkImageLayout nl) {
        if (!im) return;
        const uint32_t max_mips = (r.levelCount == VK_REMAINING_MIP_LEVELS) ? 16u : std::min<uint32_t>(r.levelCount, 16u);
        const uint32_t max_lays = (r.layerCount == VK_REMAINING_ARRAY_LAYERS) ? 8u : std::min<uint32_t>(r.layerCount, 8u);
        if (r.baseMipLevel == 0u && r.baseArrayLayer == 0u) img_layouts_[im] = nl;
        for (uint32_t m = 0; m < max_mips; ++m) {
            for (uint32_t l = 0; l < max_lays; ++l) {
                subres_layouts_[{im, r.baseMipLevel + m, r.baseArrayLayer + l}] = nl;
            }
        }
    }

    VkImageLayout get_subres(VkImage im, uint32_t mip, uint32_t layer, VkImageLayout fallback) const {
        auto sit = subres_layouts_.find({im, mip, layer});
        if (sit != subres_layouts_.end() && sit->second != VK_IMAGE_LAYOUT_UNDEFINED) return sit->second;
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
        for (auto it = subres_layouts_.begin(); it != subres_layouts_.end(); ) {
            if (it->first.img == im) it = subres_layouts_.erase(it);
            else ++it;
        }
    }

    std::unordered_map<VkImage, VkImageLayout>& raw_whole_map() noexcept { return img_layouts_; }
    const std::unordered_map<VkImage, VkImageLayout>& raw_whole_map() const noexcept { return img_layouts_; }
    const std::unordered_map<SubresKey, VkImageLayout, SubresKeyHash>& raw_subres_map() const noexcept { return subres_layouts_; }

private:
    std::unordered_map<VkImage, VkImageLayout> img_layouts_;
    std::unordered_map<SubresKey, VkImageLayout, SubresKeyHash> subres_layouts_;
};

} // namespace smrast::replay

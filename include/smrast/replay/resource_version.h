#pragma once
// Unified Resource Generation & Content Version Table (P1-03 / Section 10.3).
// Tracks exact (generation, content_version) for VkDeviceMemory, VkBuffer, and VkImage so
// IB slice caches, RawBuf caches, texture content caches, and Tap provenance NEVER serve
// stale entries across CPU updates, GPU copies/dispatches, sparse rebinds, or handle reuse.

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace smrast::replay {

struct ResourceVersionStamp {
    uint32_t generation = 0;
    uint64_t content_version = 0;
    bool operator==(const ResourceVersionStamp& o) const noexcept {
        return generation == o.generation && content_version == o.content_version;
    }
};

class ResourceVersionTable {
public:
    void clear() {
        mem_gen_.clear();
        mem_ver_.clear();
        buf_gen_.clear();
        buf_ver_.clear();
        buf_bind_.clear();
        mem_to_bufs_.clear();
        img_gen_.clear();
        img_ver_.clear();
        global_epoch_ = 1ull;
    }

    uint64_t buf_mem_id(uint64_t buf_id) const noexcept { auto it = buf_bind_.find(buf_id); return it != buf_bind_.end() ? it->second.first : 0ull; }

    // --- VkDeviceMemory ---
    uint32_t on_alloc_mem(uint64_t mem_id) {
        uint32_t g = ++mem_gen_[mem_id];
        mem_ver_[mem_id] = ++global_epoch_;
        mem_to_bufs_[mem_id].clear();
        return g;
    }
    void on_free_mem(uint64_t mem_id) {
        mem_ver_[mem_id] = ++global_epoch_;
        mem_to_bufs_.erase(mem_id);
    }
    void on_mem_write(uint64_t mem_id) {
        const uint64_t v = ++global_epoch_;
        mem_ver_[mem_id] = v;
        auto it = mem_to_bufs_.find(mem_id);
        if (it != mem_to_bufs_.end()) {
            for (uint64_t bid : it->second) buf_ver_[bid] = v;
        }
    }

    // --- VkBuffer ---
    uint32_t on_create_buf(uint64_t buf_id) {
        uint32_t g = ++buf_gen_[buf_id];
        buf_ver_[buf_id] = ++global_epoch_;
        buf_bind_.erase(buf_id);
        return g;
    }
    void on_bind_buf(uint64_t buf_id, uint64_t mem_id, uint64_t mem_off) {
        buf_bind_[buf_id] = {mem_id, mem_off};
        auto& vec = mem_to_bufs_[mem_id];
        vec.push_back(buf_id);
        buf_ver_[buf_id] = ++global_epoch_;
    }
    void on_destroy_buf(uint64_t buf_id) {
        buf_ver_[buf_id] = ++global_epoch_;
        buf_bind_.erase(buf_id);
    }
    void on_buf_write(uint64_t buf_id) {
        const uint64_t v = ++global_epoch_;
        buf_ver_[buf_id] = v;
        auto bit = buf_bind_.find(buf_id);
        if (bit != buf_bind_.end()) mem_ver_[bit->second.first] = v;
    }
    void on_all_gpu_writes_bump() {
        // Conservative bump after opaque GPU shader/compute writes to storage/BDA buffers
        ++global_epoch_;
    }

    ResourceVersionStamp buf_stamp(uint64_t buf_id) const noexcept {
        ResourceVersionStamp st{};
        auto git = buf_gen_.find(buf_id);
        if (git != buf_gen_.end()) st.generation = git->second;
        auto vit = buf_ver_.find(buf_id);
        if (vit != buf_ver_.end()) st.content_version = vit->second;
        auto bit = buf_bind_.find(buf_id);
        if (bit != buf_bind_.end()) {
            auto mvit = mem_ver_.find(bit->second.first);
            if (mvit != mem_ver_.end() && mvit->second > st.content_version) {
                st.content_version = mvit->second;
            }
        }
        return st;
    }

    // --- VkImage ---
    uint32_t on_create_img(uint64_t img_id) {
        uint32_t g = ++img_gen_[img_id];
        img_ver_[img_id] = ++global_epoch_;
        return g;
    }
    void on_img_write(uint64_t img_id) {
        img_ver_[img_id] = ++global_epoch_;
    }
    void on_destroy_img(uint64_t img_id) {
        img_ver_[img_id] = ++global_epoch_;
    }
    ResourceVersionStamp img_stamp(uint64_t img_id) const noexcept {
        ResourceVersionStamp st{};
        auto git = img_gen_.find(img_id);
        if (git != img_gen_.end()) st.generation = git->second;
        auto vit = img_ver_.find(img_id);
        if (vit != img_ver_.end()) st.content_version = vit->second;
        return st;
    }

private:
    uint64_t global_epoch_ = 1ull;
    std::unordered_map<uint64_t, uint32_t> mem_gen_;
    std::unordered_map<uint64_t, uint64_t> mem_ver_;
    std::unordered_map<uint64_t, uint32_t> buf_gen_;
    std::unordered_map<uint64_t, uint64_t> buf_ver_;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> buf_bind_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> mem_to_bufs_;
    std::unordered_map<uint64_t, uint32_t> img_gen_;
    std::unordered_map<uint64_t, uint64_t> img_ver_;
};

} // namespace smrast::replay

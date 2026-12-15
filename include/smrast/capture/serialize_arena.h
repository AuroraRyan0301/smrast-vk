#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstring>
#include <vector>

#include "smrast_calllog.h"
#include "smrast_seccmd.h"

namespace smrast::capture {

inline void put_u8(uint8_t*& p, uint8_t v) noexcept {
    *p++ = v;
}
inline void put_u32(uint8_t*& p, uint32_t v) noexcept {
    std::memcpy(p, &v, 4u);
    p += 4u;
}
inline void put_u64(uint8_t*& p, uint64_t v) noexcept {
    std::memcpy(p, &v, 8u);
    p += 8u;
}
inline void put_bytes(uint8_t*& p, const void* src, size_t n) noexcept {
    if (n > 0u) {
        std::memcpy(p, src, n);
        p += n;
    }
}

inline const VkWriteDescriptorSetAccelerationStructureKHR*
find_as_write_ext(const VkWriteDescriptorSet& w) noexcept {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(w.pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
            return reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(n);
        }
    }
#else
    (void)w;
#endif
    return nullptr;
}

inline uint8_t classify_ds_write_kind(const VkWriteDescriptorSet& w) noexcept {
    switch (w.descriptorType) {
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
            return w.pBufferInfo ? 1u : 0u;
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            return w.pImageInfo ? 2u : 0u;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            return w.pTexelBufferView ? 3u : 0u;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
            const auto* asw = find_as_write_ext(w);
            return (asw && asw->pAccelerationStructures && asw->accelerationStructureCount > 0u) ? 4u : 0u;
        }
#endif
        default:
            return 0u;
    }
}

// Single-pass exact-size serializer for SMCL_OP_UPDATE_DS + SMCL_OP_COPY_DS into reusable scratch buffer.
// Runs lock-free on calling thread before acquiring g_cl.mtx.
inline uint32_t serialize_update_ds_ops(uint32_t write_cnt, const VkWriteDescriptorSet* writes,
                                        uint32_t copy_cnt, const VkCopyDescriptorSet* copies,
                                        std::vector<uint8_t>& out) {
    uint32_t kept_cnt = 0u;
    size_t write_bytes = 0u;
    if (writes && write_cnt > 0u) {
        for (uint32_t i = 0u; i < write_cnt; ++i) {
            const uint8_t kind = classify_ds_write_kind(writes[i]);
            if (kind == 0u) continue;
            kept_cnt++;
            // dstSet(8) + dstBinding(4) + dstArrayElement(4) + descriptorCount(4) + descriptorType(4) + kind(1) = 25 B
            write_bytes += 25u;
            const size_t dc = writes[i].descriptorCount;
            if (kind == 1u)      write_bytes += dc * 24u; // buf(8) + off(8) + range(8)
            else if (kind == 2u) write_bytes += dc * 20u; // sampler(8) + iv(8) + layout(4)
            else if (kind == 3u) write_bytes += dc * 8u;  // bv(8)
            else if (kind == 4u) write_bytes += dc * 8u;  // as(8)
        }
        if (kept_cnt > 0u) write_bytes += 5u; // op(1) + kept_cnt(4)
    }
    const size_t copy_bytes = (copies && copy_cnt > 0u) ? (5u + (size_t)copy_cnt * 36u) : 0u;
    const size_t total = write_bytes + copy_bytes;
    out.resize(total);
    if (total == 0u) return 0u;

    uint8_t* p = out.data();
    if (kept_cnt > 0u) {
        put_u8(p, SMCL_OP_UPDATE_DS);
        put_u32(p, kept_cnt);
        for (uint32_t i = 0u; i < write_cnt; ++i) {
            const auto& w = writes[i];
            const uint8_t kind = classify_ds_write_kind(w);
            if (kind == 0u) continue;
            put_u64(p, (uint64_t)(uintptr_t)w.dstSet);
            put_u32(p, w.dstBinding);
            put_u32(p, w.dstArrayElement);
            put_u32(p, w.descriptorCount);
            put_u32(p, (uint32_t)w.descriptorType);
            put_u8(p, kind);
            if (kind == 1u) {
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    put_u64(p, (uint64_t)(uintptr_t)w.pBufferInfo[k].buffer);
                    put_u64(p, w.pBufferInfo[k].offset);
                    put_u64(p, w.pBufferInfo[k].range);
                }
            } else if (kind == 2u) {
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    put_u64(p, (uint64_t)(uintptr_t)w.pImageInfo[k].sampler);
                    put_u64(p, (uint64_t)(uintptr_t)w.pImageInfo[k].imageView);
                    put_u32(p, (uint32_t)w.pImageInfo[k].imageLayout);
                }
            } else if (kind == 3u) {
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    put_u64(p, (uint64_t)(uintptr_t)w.pTexelBufferView[k]);
                }
            } else if (kind == 4u) {
                const auto* asw = find_as_write_ext(w);
                for (uint32_t k = 0u; k < w.descriptorCount; ++k) {
                    const uint64_t ash = (asw && k < asw->accelerationStructureCount)
                        ? (uint64_t)(uintptr_t)asw->pAccelerationStructures[k] : 0ull;
                    put_u64(p, ash);
                }
            }
        }
    }
    if (copy_bytes > 0u) {
        put_u8(p, SMCL_OP_COPY_DS);
        put_u32(p, copy_cnt);
        for (uint32_t i = 0u; i < copy_cnt; ++i) {
            const auto& cp = copies[i];
            put_u64(p, (uint64_t)(uintptr_t)cp.srcSet);
            put_u32(p, cp.srcBinding);
            put_u32(p, cp.srcArrayElement);
            put_u64(p, (uint64_t)(uintptr_t)cp.dstSet);
            put_u32(p, cp.dstBinding);
            put_u32(p, cp.dstArrayElement);
            put_u32(p, cp.descriptorCount);
        }
    }
    return kept_cnt;
}

// Exact-size single-resize binary serializer for SmSecCmd command buffer blobs.
inline void serialize_seccmd_stream(const std::vector<SmSecCmd>& cmds, std::vector<uint8_t>& out) {
    constexpr size_t kFixedCmdBytes =
        1u + sizeof(SmSecCmd::u) + sizeof(SmSecCmd::i) + sizeof(SmSecCmd::f) +
        sizeof(SmSecCmd::h) + sizeof(SmSecCmd::off) + 4u + 4u;
    size_t total = 4u + cmds.size() * kFixedCmdBytes;
    for (const auto& c : cmds) {
        total += c.blob.size() + c.dyn_offs.size() * sizeof(uint32_t);
    }
    out.resize(total);
    uint8_t* p = out.data();
    put_u32(p, (uint32_t)cmds.size());
    for (const auto& c : cmds) {
        put_u8(p, (uint8_t)c.type);
        put_bytes(p, c.u, sizeof(c.u));
        put_bytes(p, c.i, sizeof(c.i));
        put_bytes(p, c.f, sizeof(c.f));
        put_bytes(p, c.h, sizeof(c.h));
        put_bytes(p, c.off, sizeof(c.off));
        put_u32(p, (uint32_t)c.blob.size());
        if (!c.blob.empty()) put_bytes(p, c.blob.data(), c.blob.size());
        put_u32(p, (uint32_t)c.dyn_offs.size());
        if (!c.dyn_offs.empty()) put_bytes(p, c.dyn_offs.data(), c.dyn_offs.size() * sizeof(uint32_t));
    }
}

} // namespace smrast::capture

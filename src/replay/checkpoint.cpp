#include "smrast/replay/checkpoint.h"
#include "smrast/common/checked_math.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <unistd.h>

namespace smrast::replay {

namespace {

inline void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4u);
}
inline void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8u);
}
inline void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_u32(b, static_cast<uint32_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

struct Rd {
    const uint8_t* p = nullptr;
    size_t n = 0u;
    size_t off = 0u;
    bool u32(uint32_t& v) {
        if (off + 4u > n) return false;
        std::memcpy(&v, p + off, 4u); off += 4u; return true;
    }
    bool u64(uint64_t& v) {
        if (off + 8u > n) return false;
        std::memcpy(&v, p + off, 8u); off += 8u; return true;
    }
    bool str(std::string& s) {
        uint32_t len = 0u;
        if (!u32(len) || off + len > n) return false;
        s.assign(reinterpret_cast<const char*>(p + off), len);
        off += len;
        return true;
    }
};

} // namespace

bool save_replay_checkpoint(const std::string& path,
                            ReplayCheckpoint& ckpt,
                            std::string* err_out) {
    if (path.empty()) {
        if (err_out) *err_out = "empty checkpoint path";
        return false;
    }
    std::vector<uint8_t> buf;
    buf.reserve(4096u);
    const uint32_t flags = ckpt.has_post_init_dynamic_objects ? kCheckpointFlagHasPostInitDynamicObjects : 0u;
    push_u64(buf, kCheckpointMagic);
    push_u32(buf, kCheckpointVersion);
    push_u32(buf, flags);
    push_u64(buf, ckpt.frame_id);
    push_u64(buf, ckpt.generation);
    push_str(buf, ckpt.trace_digest_sha256);
    push_u64(buf, ckpt.post_init_object_count);
    push_str(buf, ckpt.backend_fingerprint);
    ckpt.version = kCheckpointVersion;

    push_u32(buf, static_cast<uint32_t>(ckpt.memories.size()));
    for (const auto& m : ckpt.memories) {
        push_u64(buf, m.mem_id);
        push_u32(buf, m.mem_type_idx);
        push_u32(buf, m.flags);
        push_u64(buf, static_cast<uint64_t>(m.bytes.size()));
        buf.insert(buf.end(), m.bytes.begin(), m.bytes.end());
    }

    push_u32(buf, static_cast<uint32_t>(ckpt.bda_relocs.size()));
    for (const auto& b : ckpt.bda_relocs) {
        push_u64(buf, b.rec_bda);
        push_u64(buf, b.size);
        push_u64(buf, b.live_bda);
    }

    push_u32(buf, static_cast<uint32_t>(ckpt.image_layouts.size()));
    for (const auto& il : ckpt.image_layouts) {
        push_u64(buf, il.img_id);
        push_u32(buf, il.mip);
        push_u32(buf, il.layer);
        push_u32(buf, il.vk_layout);
    }

    push_u32(buf, static_cast<uint32_t>(ckpt.timeline_sems.size()));
    for (const auto& s : ckpt.timeline_sems) {
        push_u64(buf, s.sem_id);
        push_u64(buf, s.timeline_value);
    }

    const auto digest = smrast::common::sha256_bytes(buf.data(), buf.size());
    ckpt.checkpoint_sha256_hex = smrast::common::sha256_hex(digest);
    buf.insert(buf.end(), digest.begin(), digest.end());

    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long long>(getpid()));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        if (err_out) *err_out = "failed opening checkpoint tmp file: " + tmp;
        return false;
    }
    const bool wok = (std::fwrite(buf.data(), 1u, buf.size(), f) == buf.size());
    const bool cok = (std::fclose(f) == 0);
    if (!wok || !cok) {
        unlink(tmp.c_str());
        if (err_out) *err_out = "failed writing checkpoint bytes";
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        if (err_out) *err_out = "failed atomic rename of checkpoint";
        return false;
    }
    return true;
}

bool load_replay_checkpoint(const std::string& path,
                            ReplayCheckpoint& out_ckpt,
                            std::string* err_out) {
    out_ckpt = ReplayCheckpoint{};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err_out) *err_out = "failed opening checkpoint: " + path;
        return false;
    }
    const auto sz = ifs.tellg();
    if (sz < 64) {
        if (err_out) *err_out = "checkpoint file too small";
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        if (err_out) *err_out = "failed reading checkpoint";
        return false;
    }
    const size_t payload_len = raw.size() - 32u;
    const auto computed = smrast::common::sha256_bytes(raw.data(), payload_len);
    if (std::memcmp(computed.data(), raw.data() + payload_len, 32u) != 0) {
        if (err_out) *err_out = "checkpoint SHA-256 integrity verification failed (corrupted or tampered)";
        return false;
    }
    out_ckpt.checkpoint_sha256_hex = smrast::common::sha256_hex(computed);

    Rd r{raw.data(), payload_len, 0u};
    uint64_t magic = 0u;
    uint32_t ver = 0u, flags = 0u;
    if (!r.u64(magic) || !r.u32(ver) || !r.u32(flags) || magic != kCheckpointMagic || (ver != 1u && ver != 2u)) {
        if (err_out) *err_out = "invalid checkpoint magic or version";
        return false;
    }
    out_ckpt.version = ver;
    out_ckpt.has_post_init_dynamic_objects = (flags & kCheckpointFlagHasPostInitDynamicObjects) != 0u;
    if (!r.u64(out_ckpt.frame_id) || !r.u64(out_ckpt.generation) || !r.str(out_ckpt.trace_digest_sha256)) {
        if (err_out) *err_out = "truncated checkpoint header";
        return false;
    }
    if (ver >= 2u) {
        if (!r.u64(out_ckpt.post_init_object_count) || !r.str(out_ckpt.backend_fingerprint)) {
            if (err_out) *err_out = "truncated v2 checkpoint metadata";
            return false;
        }
    }

    uint32_t n_mem = 0u;
    if (!r.u32(n_mem)) { if (err_out) *err_out = "truncated memory count"; return false; }
    out_ckpt.memories.resize(n_mem);
    for (uint32_t i = 0u; i < n_mem; ++i) {
        uint64_t bsz = 0u;
        if (!r.u64(out_ckpt.memories[i].mem_id) ||
            !r.u32(out_ckpt.memories[i].mem_type_idx) ||
            !r.u32(out_ckpt.memories[i].flags) ||
            !r.u64(bsz) || bsz > payload_len - r.off) {
            if (err_out) *err_out = "truncated checkpoint memory entry";
            return false;
        }
        out_ckpt.memories[i].bytes.assign(r.p + r.off, r.p + r.off + static_cast<size_t>(bsz));
        r.off += static_cast<size_t>(bsz);
    }

    uint32_t n_bda = 0u;
    if (!r.u32(n_bda)) { if (err_out) *err_out = "truncated bda count"; return false; }
    out_ckpt.bda_relocs.resize(n_bda);
    for (uint32_t i = 0u; i < n_bda; ++i) {
        if (!r.u64(out_ckpt.bda_relocs[i].rec_bda) ||
            !r.u64(out_ckpt.bda_relocs[i].size) ||
            !r.u64(out_ckpt.bda_relocs[i].live_bda)) {
            if (err_out) *err_out = "truncated checkpoint bda entry";
            return false;
        }
    }

    uint32_t n_il = 0u;
    if (!r.u32(n_il)) { if (err_out) *err_out = "truncated image layout count"; return false; }
    out_ckpt.image_layouts.resize(n_il);
    for (uint32_t i = 0u; i < n_il; ++i) {
        if (!r.u64(out_ckpt.image_layouts[i].img_id) ||
            !r.u32(out_ckpt.image_layouts[i].mip) ||
            !r.u32(out_ckpt.image_layouts[i].layer) ||
            !r.u32(out_ckpt.image_layouts[i].vk_layout)) {
            if (err_out) *err_out = "truncated checkpoint image layout entry";
            return false;
        }
    }

    uint32_t n_sem = 0u;
    if (!r.u32(n_sem)) { if (err_out) *err_out = "truncated semaphore count"; return false; }
    out_ckpt.timeline_sems.resize(n_sem);
    for (uint32_t i = 0u; i < n_sem; ++i) {
        if (!r.u64(out_ckpt.timeline_sems[i].sem_id) ||
            !r.u64(out_ckpt.timeline_sems[i].timeline_value)) {
            if (err_out) *err_out = "truncated checkpoint semaphore entry";
            return false;
        }
    }

    if (r.off != payload_len) {
        if (err_out) *err_out = "trailing unexpected bytes in checkpoint";
        return false;
    }
    return true;
}

} // namespace smrast::replay

#include "smrast/tap/output_pipeline.h"
#include "smrast/common/checked_math.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace smrast::tap {

namespace {

constexpr uint32_t kVkFmtR8Uint  = 13u;
constexpr uint32_t kVkFmtR32Uint = 98u;
constexpr uint32_t kVkFmtR64Uint = 110u;

struct LegendKey {
    uint64_t img_id = 0;
    uint32_t aid = 0;
    bool operator==(const LegendKey& o) const noexcept { return img_id == o.img_id && aid == o.aid; }
};
struct LegendKeyHash {
    size_t operator()(const LegendKey& k) const noexcept {
        return static_cast<size_t>(k.img_id ^ (static_cast<uint64_t>(k.aid) * 0x9E3779B97F4A7C15ull));
    }
};
struct LegendRec {
    uint32_t px = 0;
    uint32_t aid = 0;
    uint64_t hash = 0;
    uint8_t  prov = 0;
};

static inline uint8_t prov_to_confidence(uint8_t prov) noexcept {
    switch (prov) {
        case SM_ASSET_PROV_SMAS01:      return 255u;
        case SM_ASSET_PROV_STATIC_HASH: return 192u;
        case SM_ASSET_PROV_GPU_RT:      return 128u;
        case SM_ASSET_PROV_AMBIGUOUS:   return 64u;
        default:                        return 0u;
    }
}

static void enqueue_plane_bin(AsyncTapWriter& writer,
                              const std::string& path,
                              uint64_t fid,
                              uint32_t att_idx,
                              uint32_t w,
                              uint32_t h,
                              uint32_t vk_fmt,
                              uint32_t bpp,
                              const void* payload,
                              size_t payload_bytes) {
    SmReplayTapFileHeader hdr{SM_REPLAY_TAP_MAGIC, fid, 0u, att_idx, w, h, vk_fmt, bpp};
    std::vector<uint8_t> hbytes(sizeof(hdr));
    std::memcpy(hbytes.data(), &hdr, sizeof(hdr));
    std::vector<uint8_t> pbytes(payload_bytes);
    if (payload && payload_bytes > 0u) std::memcpy(pbytes.data(), payload, payload_bytes);
    writer.enqueue_atomic_binary(path, std::move(hbytes), std::move(pbytes));
}

} // namespace

void emit_tap_asset_bundle(AsyncTapWriter& writer, const TapBundleEmitInput& in) {
    const size_t px_cnt = static_cast<size_t>(in.width) * static_cast<size_t>(in.height);
    if (px_cnt == 0u || in.out_dir.empty()) return;

    char bpath[512];
    char fn_buf[128];

    // 1. Draw-ID plane (R32_UINT)
    if (in.draw_ids) {
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_gbuf_drawid_fmt98.bin",
                 in.out_dir.c_str(), (unsigned long long)in.frame_id);
        enqueue_plane_bin(writer, bpath, in.frame_id, SM_REPLAY_TAP_ATT_DRAWID,
                          in.width, in.height, kVkFmtR32Uint, 4u, in.draw_ids, px_cnt * sizeof(uint32_t));
    }

    // 2. Asset-ID 64-bit hash plane (R64_UINT)
    if (in.pixel_asset_hashes) {
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_asset_id_fmt110.bin",
                 in.out_dir.c_str(), (unsigned long long)in.frame_id);
        enqueue_plane_bin(writer, bpath, in.frame_id, SM_REPLAY_TAP_ATT_ASSETID,
                          in.width, in.height, kVkFmtR64Uint, 8u, in.pixel_asset_hashes, px_cnt * sizeof(uint64_t));
    }

    // 3. Provenance (R8_UINT) + Confidence (R8_UINT) + Canonical Group Ref (R32_UINT)
    if (in.pixel_prov_u8) {
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_provenance_r8ui.bin",
                 in.out_dir.c_str(), (unsigned long long)in.frame_id);
        enqueue_plane_bin(writer, bpath, in.frame_id, SM_REPLAY_TAP_ATT_MASK,
                          in.width, in.height, kVkFmtR8Uint, 1u, in.pixel_prov_u8, px_cnt);

        std::vector<uint8_t> conf(px_cnt);
        for (size_t i = 0; i < px_cnt; ++i) conf[i] = prov_to_confidence(in.pixel_prov_u8[i]);
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_confidence_r8ui.bin",
                 in.out_dir.c_str(), (unsigned long long)in.frame_id);
        enqueue_plane_bin(writer, bpath, in.frame_id, SM_REPLAY_TAP_ATT_MASK,
                          in.width, in.height, kVkFmtR8Uint, 1u, conf.data(), px_cnt);
    }

    if (in.pixel_asset_ids) {
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_canonical_group_ref.r32ui",
                 in.out_dir.c_str(), (unsigned long long)in.frame_id);
        enqueue_plane_bin(writer, bpath, in.frame_id, SM_REPLAY_TAP_ATT_ASSETID,
                          in.width, in.height, kVkFmtR32Uint, 4u, in.pixel_asset_ids, px_cnt * sizeof(uint32_t));
    }

    // 4. Optional preview PPMs
    if (in.export_previews && in.pixel_asset_hashes && in.pixel_prov_u8) {
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_asset_id.ppm",
                 in.out_dir.c_str(), (unsigned long long)in.frame_id);
        writer.enqueue_entity_ppm(bpath, in.width, in.height,
                                  std::vector<uint64_t>(in.pixel_asset_hashes, in.pixel_asset_hashes + px_cnt));
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_asset_prov.ppm",
                 in.out_dir.c_str(), (unsigned long long)in.frame_id);
        writer.enqueue_prov_ppm(bpath, in.width, in.height,
                                std::vector<uint8_t>(in.pixel_prov_u8, in.pixel_prov_u8 + px_cnt));
    }

    // 5. O(P) hash-aggregated, deterministically sorted JSON-escaped legend
    if (in.pixel_prov_u8 && in.pixel_img_ids && in.pixel_asset_ids && in.pixel_asset_hashes) {
        std::unordered_map<LegendKey, LegendRec, LegendKeyHash> agg;
        agg.reserve(512u);
        for (size_t i = 0; i < px_cnt; ++i) {
            if (in.pixel_prov_u8[i] == SM_ASSET_PROV_NONE) continue;
            auto& lr = agg[{in.pixel_img_ids[i], in.pixel_asset_ids[i]}];
            lr.px++;
            lr.aid = in.pixel_asset_ids[i];
            lr.hash = in.pixel_asset_hashes[i];
            lr.prov = in.pixel_prov_u8[i];
        }
        std::vector<std::pair<LegendKey, LegendRec>> rows(agg.begin(), agg.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            if (a.first.img_id != b.first.img_id) return a.first.img_id < b.first.img_id;
            return a.first.aid < b.first.aid;
        });

        using smrast::common::json_escape;
        std::string lbody;
        lbody.reserve(rows.size() * 192u);
        char line_buf[2048];
        for (const auto& kv : rows) {
            const uint64_t iid = kv.first.img_id;
            const auto& lr = kv.second;
            const SmAssetEntry* ae = (lr.aid && in.opt_asset_index && !in.opt_asset_index->empty())
                ? in.opt_asset_index->get(lr.aid) : nullptr;
            uint32_t fmt = 0u, iw = 0u, ih = 0u, wop = 0u;
            if (in.opt_img_meta) {
                auto imit = in.opt_img_meta->find(iid);
                if (imit != in.opt_img_meta->end()) {
                    fmt = imit->second.vk_format;
                    iw  = imit->second.width;
                    ih  = imit->second.height;
                    wop = imit->second.write_ops;
                }
            }
            const std::string ep = ae ? json_escape(ae->path) : std::string();
            const std::string eg = ae ? json_escape(ae->group) : std::string();
            int n = snprintf(line_buf, sizeof(line_buf),
                             "{\"img\":\"%016llx\",\"px\":%u,\"prov\":%u,\"asset_id\":%u,\"hash\":\"%016llx\",\"fmt\":%u,\"w\":%u,\"h\":%u,\"write_ops\":\"0x%x\",\"path\":\"%s\",\"group\":\"%s\"}\n",
                             (unsigned long long)iid, lr.px, (unsigned)lr.prov, lr.aid, (unsigned long long)lr.hash,
                             fmt, iw, ih, wop, ep.c_str(), eg.c_str());
            if (n > 0) lbody.append(line_buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(line_buf)) - 1)));
        }
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_asset_legend.jsonl",
                 in.out_dir.c_str(), (unsigned long long)in.frame_id);
        writer.enqueue_atomic_text(bpath, std::move(lbody));
    }

    // 6. Schema-v2 TapFrameManifest JSON
    const size_t total_static = in.stats.smas_hit_px + in.stats.static_hash_px;
    TapFrameManifest man{};
    man.backend = in.backend;
    man.icd_path = in.icd_path;
    man.device_name = in.device_name;
    man.trace_dir = in.trace_dir;
    man.frame_id = in.frame_id;
    man.width = in.width;
    man.height = in.height;
    man.snapshot = in.snapshot;
    man.metrics.total_pixels = px_cnt;
    man.metrics.foreground_pixels = in.stats.covered_px;
    man.metrics.background_or_sky_pixels = (px_cnt >= in.stats.covered_px) ? (px_cnt - in.stats.covered_px) : 0ull;
    man.metrics.fingerprint_available_pixels = total_static;
    man.metrics.candidate_hit_pixels = in.stats.smas_hit_px;
    man.metrics.unique_candidate_pixels = in.stats.smas_hit_px;
    man.metrics.verified_asset_pixels = in.stats.smas_hit_px;
    man.metrics.verified_group_pixels = in.stats.smas_hit_px;
    man.metrics.ambiguous_pixels = in.stats.ambiguous_px;
    man.metrics.dynamic_gpu_rt_pixels = in.stats.gpu_rt_px;
    man.metrics.unaccounted_pixels = in.stats.unaccounted_px;

    const auto asset_ev = (in.snapshot.snapshot_format == "none")
        ? smrast::common::EvidenceClass::SampledFingerprint
        : smrast::common::EvidenceClass::UniqueFingerprintInSnapshot;
    if (in.pixel_asset_hashes) {
        snprintf(fn_buf, sizeof(fn_buf), "f%06llu_asset_id_fmt110.bin", (unsigned long long)in.frame_id);
        man.planes.push_back({"asset_id", fn_buf, "VK_FORMAT_R64_UINT", in.width, in.height, asset_ev});
    }
    if (in.draw_ids) {
        snprintf(fn_buf, sizeof(fn_buf), "f%06llu_gbuf_drawid_fmt98.bin", (unsigned long long)in.frame_id);
        man.planes.push_back({"draw_id", fn_buf, "VK_FORMAT_R32_UINT", in.width, in.height,
                              smrast::common::EvidenceClass::VerifiedNativeReference});
    }
    if (in.pixel_prov_u8) {
        snprintf(fn_buf, sizeof(fn_buf), "f%06llu_provenance_r8ui.bin", (unsigned long long)in.frame_id);
        man.planes.push_back({"provenance", fn_buf, "VK_FORMAT_R8_UINT", in.width, in.height,
                              smrast::common::EvidenceClass::VerifiedNativeReference});
        snprintf(fn_buf, sizeof(fn_buf), "f%06llu_confidence_r8ui.bin", (unsigned long long)in.frame_id);
        man.planes.push_back({"confidence", fn_buf, "VK_FORMAT_R8_UINT", in.width, in.height,
                              smrast::common::EvidenceClass::VerifiedNativeReference});
    }
    if (in.pixel_asset_ids) {
        snprintf(fn_buf, sizeof(fn_buf), "f%06llu_canonical_group_ref.r32ui", (unsigned long long)in.frame_id);
        man.planes.push_back({"canonical_group_ref", fn_buf, "VK_FORMAT_R32_UINT", in.width, in.height, asset_ev});
    }
    snprintf(bpath, sizeof(bpath), "%s/f%06llu_manifest.json",
             in.out_dir.c_str(), (unsigned long long)in.frame_id);
    writer.enqueue_atomic_text(bpath, format_tap_frame_manifest_json(man));
}

void emit_tap_raw_plane(AsyncTapWriter& writer,
                        const std::string& path,
                        uint64_t frame_id,
                        uint32_t rp_idx,
                        uint32_t att_idx,
                        uint32_t width,
                        uint32_t height,
                        uint32_t vk_fmt,
                        uint32_t bpp,
                        const void* payload,
                        size_t payload_bytes) {
    SmReplayTapFileHeader hdr{SM_REPLAY_TAP_MAGIC, frame_id, rp_idx, att_idx, width, height, vk_fmt, bpp};
    std::vector<uint8_t> hbytes(sizeof(hdr));
    std::memcpy(hbytes.data(), &hdr, sizeof(hdr));
    std::vector<uint8_t> pbytes(payload_bytes);
    if (payload && payload_bytes > 0u) std::memcpy(pbytes.data(), payload, payload_bytes);
    writer.enqueue_atomic_binary(path, std::move(hbytes), std::move(pbytes));
}

void emit_tap_manifest(AsyncTapWriter& writer,
                       const std::string& path,
                       const TapFrameManifest& manifest) {
    writer.enqueue_atomic_text(path, format_tap_frame_manifest_json(manifest));
}

} // namespace smrast::tap

#include "smrast/tap/output_pipeline.h"
#include "smrast/tap/exr_writer.h"
#include "smrast/common/checked_math.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <unordered_set>

namespace smrast::tap {

namespace {

constexpr uint32_t kVkFmtR8Uint  = 13u;
constexpr uint32_t kVkFmtR32Uint = 98u;
constexpr uint32_t kVkFmtR64Uint = 110u;

struct LegendKey {
    uint64_t img_id = 0;
    uint32_t aid = 0;
    uint32_t gid = 0;
    bool operator==(const LegendKey& o) const noexcept {
        return img_id == o.img_id && aid == o.aid && gid == o.gid;
    }
};
struct LegendKeyHash {
    size_t operator()(const LegendKey& k) const noexcept {
        uint64_t h = k.img_id ^ (static_cast<uint64_t>(k.aid) * 0x9E3779B97F4A7C15ull)
                              ^ (static_cast<uint64_t>(k.gid) * 0xBF58476D1CE4E5B9ull);
        return static_cast<size_t>(h);
    }
};
struct LegendRec {
    uint32_t px = 0;
    uint32_t aid = 0;
    uint32_t gid = 0;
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

static AsyncTapWriter::Job make_plane_bin_job(const std::string& path,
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
    return AsyncTapWriter::make_atomic_binary_job(path, std::move(hbytes), std::move(pbytes));
}

} // namespace

bool build_tap_asset_bundle_jobs(const TapBundleEmitInput& in,
                                 std::vector<AsyncTapWriter::Job>& out_planes,
                                 AsyncTapWriter::Job& out_commit) {
    out_planes.clear();
    const size_t px_cnt = static_cast<size_t>(in.width) * static_cast<size_t>(in.height);
    if (px_cnt == 0u || in.out_dir.empty()) return false;

    char fn_buf[128];
    auto make_out_path = [&](const char* suffix) -> std::string {
        std::snprintf(fn_buf, sizeof(fn_buf), "f%06llu_%s",
                      (unsigned long long)in.frame_id, suffix);
        return in.out_dir + "/" + fn_buf;
    };

    std::vector<AsyncTapWriter::Job> tx_planes;
    tx_planes.reserve(12u);

    const bool want_v2  = (in.export_format == TapExportFormat::V2 || in.export_format == TapExportFormat::BOTH);
    const bool want_exr = (in.export_format == TapExportFormat::EXR || in.export_format == TapExportFormat::BOTH);

    // 1. Draw-ID plane (R32_UINT)
    if (want_v2 && in.draw_ids) {
        tx_planes.push_back(make_plane_bin_job(
            make_out_path("gbuf_drawid_fmt98.bin"), in.frame_id, SM_REPLAY_TAP_ATT_DRAWID,
            in.width, in.height, kVkFmtR32Uint, 4u, in.draw_ids, px_cnt * sizeof(uint32_t)));
    }

    // 2. Asset-ID 64-bit hash plane (R64_UINT)
    if (want_v2 && in.pixel_asset_hashes) {
        tx_planes.push_back(make_plane_bin_job(
            make_out_path("asset_id_fmt110.bin"), in.frame_id, SM_REPLAY_TAP_ATT_ASSETID,
            in.width, in.height, kVkFmtR64Uint, 8u, in.pixel_asset_hashes, px_cnt * sizeof(uint64_t)));
    }

    // 3. Provenance (R8_UINT) + Confidence (R8_UINT) + Canonical Group Ref (R32_UINT)
    if (want_v2 && in.pixel_prov_u8) {
        tx_planes.push_back(make_plane_bin_job(
            make_out_path("provenance_r8ui.bin"), in.frame_id, SM_REPLAY_TAP_ATT_MASK,
            in.width, in.height, kVkFmtR8Uint, 1u, in.pixel_prov_u8, px_cnt));

        std::vector<uint8_t> conf(px_cnt);
        for (size_t i = 0; i < px_cnt; ++i) conf[i] = prov_to_confidence(in.pixel_prov_u8[i]);
        SmReplayTapFileHeader chdr{SM_REPLAY_TAP_MAGIC, in.frame_id, 0u, SM_REPLAY_TAP_ATT_MASK,
                                   in.width, in.height, kVkFmtR8Uint, 1u};
        std::vector<uint8_t> chbytes(sizeof(chdr));
        std::memcpy(chbytes.data(), &chdr, sizeof(chdr));
        tx_planes.push_back(AsyncTapWriter::make_atomic_binary_job(
            make_out_path("confidence_r8ui.bin"), std::move(chbytes), std::move(conf)));
    }

    const bool emit_group_plane = (in.pixel_group_ids != nullptr || in.pixel_asset_ids != nullptr);
    if (want_v2 && emit_group_plane) {
        if (in.pixel_group_ids) {
            tx_planes.push_back(make_plane_bin_job(
                make_out_path("canonical_group_ref.r32ui"), in.frame_id, SM_REPLAY_TAP_ATT_ASSETID,
                in.width, in.height, kVkFmtR32Uint, 4u, in.pixel_group_ids, px_cnt * sizeof(uint32_t)));
        } else {
            // Never silently alias asset_id as canonical_group_id when group IDs were not supplied!
            std::vector<uint32_t> zeros(px_cnt, 0u);
            tx_planes.push_back(make_plane_bin_job(
                make_out_path("canonical_group_ref.r32ui"), in.frame_id, SM_REPLAY_TAP_ATT_ASSETID,
                in.width, in.height, kVkFmtR32Uint, 4u, zeros.data(), px_cnt * sizeof(uint32_t)));
        }
    }

    // 3b. Section 5.1: Multi-Part OpenEXR 2.0 + Cryptomatte 1.2 container (ZIPS lossless compression)
    bool emitted_exr = false;
    if (want_exr) {
        const ExrCompression comp = in.exr_use_zips ? ExrCompression::ZIPS : ExrCompression::NONE;
        std::vector<ExrPart> parts;

        // Optional independent-resolution "beauty" part (RGBA FLOAT32)
        if (in.beauty_rgba_f32 && in.beauty_w > 0u && in.beauty_h > 0u) {
            const size_t bpx = static_cast<size_t>(in.beauty_w) * static_cast<size_t>(in.beauty_h);
            ExrPart bp{};
            bp.name = "beauty";
            bp.width = in.beauty_w;
            bp.height = in.beauty_h;
            bp.compression = comp;
            std::vector<float> r(bpx), g(bpx), b(bpx), a(bpx);
            for (size_t i = 0u; i < bpx; ++i) {
                r[i] = in.beauty_rgba_f32[i * 4u + 0u];
                g[i] = in.beauty_rgba_f32[i * 4u + 1u];
                b[i] = in.beauty_rgba_f32[i * 4u + 2u];
                a[i] = in.beauty_rgba_f32[i * 4u + 3u];
            }
            auto mkf = [&](const char* nm, const std::vector<float>& src) {
                ExrChannel c{nm, ExrPixelType::FLOAT, {}};
                c.data.resize(bpx * 4u);
                std::memcpy(c.data.data(), src.data(), bpx * 4u);
                return c;
            };
            bp.channels.push_back(mkf("A", a));
            bp.channels.push_back(mkf("B", b));
            bp.channels.push_back(mkf("G", g));
            bp.channels.push_back(mkf("R", r));
            bp.string_attrs["smrast_color_space"] = in.beauty_color_space.empty() ? "linear_srgb" : in.beauty_color_space;
            parts.push_back(std::move(bp));
        }

        // Optional independent-resolution "geometry" part (Z FLOAT32)
        if (in.depth_f32 && in.depth_w > 0u && in.depth_h > 0u) {
            const size_t dpx = static_cast<size_t>(in.depth_w) * static_cast<size_t>(in.depth_h);
            ExrPart gp{};
            gp.name = "geometry";
            gp.width = in.depth_w;
            gp.height = in.depth_h;
            gp.compression = comp;
            ExrChannel cz{"Z", ExrPixelType::FLOAT, {}};
            cz.data.resize(dpx * 4u);
            std::memcpy(cz.data.data(), in.depth_f32, dpx * 4u);
            gp.channels.push_back(std::move(cz));
            gp.string_attrs["smrast_depth_convention"] = in.depth_reversed_z ? "reversed_z" : "standard_z";
            parts.push_back(std::move(gp));
        }

        // Identity part (UINT32 channels: draw_id, asset_lo, asset_hi, group_ref)
        {
            ExrPart idp{};
            idp.name = "identity";
            idp.width = in.width;
            idp.height = in.height;
            idp.compression = comp;
            ExrChannel c_draw{"draw_id", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            ExrChannel c_alo{"asset_lo", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            ExrChannel c_ahi{"asset_hi", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            ExrChannel c_grp{"group_ref", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            if (in.draw_ids) std::memcpy(c_draw.data.data(), in.draw_ids, px_cnt * 4u);
            if (in.pixel_asset_hashes) {
                uint8_t* alo_p = c_alo.data.data();
                uint8_t* ahi_p = c_ahi.data.data();
                for (size_t i = 0; i < px_cnt; ++i) {
                    const uint64_t h = in.pixel_asset_hashes[i];
                    const uint32_t lo = static_cast<uint32_t>(h & 0xFFFFFFFFull);
                    const uint32_t hi = static_cast<uint32_t>(h >> 32u);
                    std::memcpy(alo_p + i * 4u, &lo, 4u);
                    std::memcpy(ahi_p + i * 4u, &hi, 4u);
                }
            }
            if (in.pixel_group_ids) std::memcpy(c_grp.data.data(), in.pixel_group_ids, px_cnt * 4u);
            idp.channels.push_back(std::move(c_draw));
            idp.channels.push_back(std::move(c_alo));
            idp.channels.push_back(std::move(c_ahi));
            idp.channels.push_back(std::move(c_grp));
            idp.string_attrs["smrast_backend"] = in.backend;
            idp.string_attrs["smrast_snapshot_digest"] = in.snapshot.snapshot_digest;
            idp.string_attrs["smrast_snapshot_uri"] = in.snapshot.snapshot_path;
            parts.push_back(std::move(idp));
        }
        // Evidence part (full 6 UINT32 channels per Section 5.1:
        // asset_evidence, group_evidence, candidate_count, provenance, confidence, valid_mask)
        if (in.pixel_prov_u8) {
            ExrPart evp{};
            evp.name = "evidence";
            evp.width = in.width;
            evp.height = in.height;
            evp.compression = comp;
            ExrChannel c_aev{"asset_evidence", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            ExrChannel c_gev{"group_evidence", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            ExrChannel c_ccnt{"candidate_count", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            ExrChannel c_prov{"provenance", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            ExrChannel c_conf{"confidence", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            ExrChannel c_valid{"valid_mask", ExrPixelType::UINT, std::vector<uint8_t>(px_cnt * 4u, 0u)};
            uint8_t* p_aev = c_aev.data.data();
            uint8_t* p_gev = c_gev.data.data();
            uint8_t* p_ccnt = c_ccnt.data.data();
            uint8_t* p_prov = c_prov.data.data();
            uint8_t* p_conf = c_conf.data.data();
            uint8_t* p_valid = c_valid.data.data();
            for (size_t i = 0; i < px_cnt; ++i) {
                const uint8_t pv = in.pixel_prov_u8[i];
                const uint32_t v_prov = static_cast<uint32_t>(pv);
                const uint32_t v_conf = static_cast<uint32_t>(prov_to_confidence(pv));
                const uint32_t v_valid = (pv != SM_ASSET_PROV_NONE) ? 1u : 0u;
                const uint32_t v_aev = in.pixel_asset_ev_u8
                    ? static_cast<uint32_t>(in.pixel_asset_ev_u8[i])
                    : ((pv == SM_ASSET_PROV_SMAS01) ? 3u
                      : ((pv == SM_ASSET_PROV_AMBIGUOUS) ? 2u
                      : ((pv == SM_ASSET_PROV_STATIC_HASH) ? 1u : 0u)));
                const uint32_t v_gev = in.pixel_group_ev_u8
                    ? static_cast<uint32_t>(in.pixel_group_ev_u8[i])
                    : (((in.pixel_group_ids ? in.pixel_group_ids[i] : 0u) != 0u) ? 3u
                      : ((pv == SM_ASSET_PROV_AMBIGUOUS) ? 2u : 0u));
                const uint32_t v_ccnt = in.pixel_cand_cnt_u32
                    ? in.pixel_cand_cnt_u32[i]
                    : ((pv == SM_ASSET_PROV_SMAS01) ? 1u : ((pv == SM_ASSET_PROV_AMBIGUOUS) ? 2u : 0u));
                const size_t bo = i * 4u;
                std::memcpy(p_aev + bo, &v_aev, 4u);
                std::memcpy(p_gev + bo, &v_gev, 4u);
                std::memcpy(p_ccnt + bo, &v_ccnt, 4u);
                std::memcpy(p_prov + bo, &v_prov, 4u);
                std::memcpy(p_conf + bo, &v_conf, 4u);
                std::memcpy(p_valid + bo, &v_valid, 4u);
            }
            evp.channels.push_back(std::move(c_aev));
            evp.channels.push_back(std::move(c_gev));
            evp.channels.push_back(std::move(c_ccnt));
            evp.channels.push_back(std::move(c_prov));
            evp.channels.push_back(std::move(c_conf));
            evp.channels.push_back(std::move(c_valid));
            parts.push_back(std::move(evp));
        }
        // Cryptomatte 1.2 part ("crypto_asset")
        if (in.pixel_asset_hashes) {
            std::map<uint64_t, std::string> id_names;
            std::unordered_set<uint64_t> seen_h;
            seen_h.reserve(256u);
            uint64_t last_h = 0u;
            for (size_t i = 0; i < px_cnt; ++i) {
                const uint64_t h = in.pixel_asset_hashes[i];
                if (h == 0u || h == last_h) continue;
                last_h = h;
                if (!seen_h.insert(h).second) continue;
                uint32_t aid = in.pixel_asset_ids ? in.pixel_asset_ids[i] : 0u;
                const SmAssetEntry* ae = (aid && in.opt_asset_index && !in.opt_asset_index->empty())
                    ? in.opt_asset_index->get(aid) : nullptr;
                if (ae && !ae->path.empty()) {
                    id_names[h] = ae->path;
                } else {
                    char hb[32];
                    std::snprintf(hb, sizeof(hb), "hash_%016llx", (unsigned long long)h);
                    id_names[h] = hb;
                }
            }
            ExrPart cp = build_cryptomatte_part("crypto_asset", in.width, in.height, in.pixel_asset_hashes, id_names);
            cp.compression = comp;
            parts.push_back(std::move(cp));
        }
        if (!parts.empty()) {
            // Offload OpenEXR 2.0 + ZIPS encoding onto AsyncTapWriter background thread inside FrameTransaction
            // so the replay main thread is never stalled by deflate while preserving fail-closed atomic commit!
            tx_planes.push_back(AsyncTapWriter::make_encode_exr_job(
                make_out_path("bundle.exr"), std::move(parts)));
            emitted_exr = true;
        }
    }

    // 4. Optional preview PPMs
    if (in.export_previews && in.pixel_asset_hashes && in.pixel_prov_u8) {
        tx_planes.push_back(AsyncTapWriter::make_entity_ppm_job(
            make_out_path("asset_id.ppm"), in.width, in.height,
            std::vector<uint64_t>(in.pixel_asset_hashes, in.pixel_asset_hashes + px_cnt)));
        tx_planes.push_back(AsyncTapWriter::make_prov_ppm_job(
            make_out_path("asset_prov.ppm"), in.width, in.height,
            std::vector<uint8_t>(in.pixel_prov_u8, in.pixel_prov_u8 + px_cnt)));
    }

    // 5. O(P) hash-aggregated, deterministically sorted JSON-escaped legend (unbounded dynamic string; N14)
    if (in.pixel_prov_u8 && in.pixel_img_ids && in.pixel_asset_ids && in.pixel_asset_hashes) {
        std::unordered_map<LegendKey, LegendRec, LegendKeyHash> agg;
        agg.reserve(512u);
        bool has_last_k = false;
        LegendKey last_k{};
        LegendRec* last_lr = nullptr;
        for (size_t i = 0; i < px_cnt; ++i) {
            if (in.pixel_prov_u8[i] == SM_ASSET_PROV_NONE) continue;
            const uint32_t gid = in.pixel_group_ids ? in.pixel_group_ids[i] : 0u;
            const LegendKey k{in.pixel_img_ids[i], in.pixel_asset_ids[i], gid};
            if (!has_last_k || !(k == last_k)) {
                last_k = k;
                has_last_k = true;
                last_lr = &agg[k];
                last_lr->aid = k.aid;
                last_lr->gid = gid;
                last_lr->hash = in.pixel_asset_hashes[i];
                last_lr->prov = in.pixel_prov_u8[i];
            } else {
                last_lr->hash = in.pixel_asset_hashes[i];
                last_lr->prov = in.pixel_prov_u8[i];
            }
            last_lr->px++;
        }
        std::vector<std::pair<LegendKey, LegendRec>> rows(agg.begin(), agg.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            if (a.first.img_id != b.first.img_id) return a.first.img_id < b.first.img_id;
            if (a.first.aid != b.first.aid) return a.first.aid < b.first.aid;
            return a.first.gid < b.first.gid;
        });

        using smrast::common::json_escape;
        std::string lbody;
        lbody.reserve(rows.size() * 256u);
        char num_buf[256];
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
            int n = std::snprintf(num_buf, sizeof(num_buf),
                                  "{\"img\":\"%016llx\",\"px\":%u,\"prov\":%u,\"asset_id\":%u,\"group_id\":%u,\"hash\":\"%016llx\",\"fmt\":%u,\"w\":%u,\"h\":%u,\"write_ops\":\"0x%x\",\"path\":\"",
                                  (unsigned long long)iid, lr.px, (unsigned)lr.prov, lr.aid, lr.gid,
                                  (unsigned long long)lr.hash, fmt, iw, ih, wop);
            if (n > 0) lbody.append(num_buf, static_cast<size_t>(n));
            lbody.append(ep);
            lbody.append("\",\"group\":\"");
            lbody.append(eg);
            lbody.append("\"}\n");
        }
        tx_planes.push_back(AsyncTapWriter::make_atomic_text_job(
            make_out_path("asset_legend.jsonl"), std::move(lbody)));
    }

    // 6. Schema-v2 TapFrameManifest JSON (honest split metrics, N11; published LAST via FrameTransaction, N14)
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
    man.metrics.fingerprint_available_pixels = in.stats.fingerprint_avail_px;
    man.metrics.candidate_hit_pixels = in.stats.candidate_hit_px;
    man.metrics.unique_candidate_pixels = in.stats.unique_candidate_px;
    man.metrics.verified_asset_pixels = in.stats.verified_asset_px;
    man.metrics.verified_group_pixels = in.stats.verified_group_px;
    man.metrics.ambiguous_pixels = in.stats.ambiguous_px;
    man.metrics.dynamic_gpu_rt_pixels = in.stats.gpu_rt_px;
    man.metrics.unsupported_pixels = in.stats.unsupported_px;
    man.metrics.unaccounted_pixels = in.stats.unaccounted_px;

    smrast::common::EvidenceClass asset_ev = smrast::common::EvidenceClass::SampledFingerprint;
    if (in.snapshot.snapshot_format != "none") {
        if (in.stats.ambiguous_px > 0u && in.stats.verified_asset_px == 0u) {
            asset_ev = smrast::common::EvidenceClass::Ambiguous;
        } else if (in.stats.verified_asset_px > 0u) {
            asset_ev = smrast::common::EvidenceClass::UniqueFingerprintInSnapshot;
        }
    }
    smrast::common::EvidenceClass group_ev = smrast::common::EvidenceClass::Unsupported;
    if (in.stats.verified_group_px > 0u) {
        group_ev = smrast::common::EvidenceClass::UniqueFingerprintInSnapshot;
    } else if (in.stats.ambiguous_px > 0u) {
        group_ev = smrast::common::EvidenceClass::Ambiguous;
    }

    if (want_v2 && in.pixel_asset_hashes) {
        std::snprintf(fn_buf, sizeof(fn_buf), "f%06llu_asset_id_fmt110.bin", (unsigned long long)in.frame_id);
        man.planes.push_back({"asset_id", fn_buf, "VK_FORMAT_R64_UINT", in.width, in.height, asset_ev});
    }
    if (want_v2 && in.draw_ids) {
        std::snprintf(fn_buf, sizeof(fn_buf), "f%06llu_gbuf_drawid_fmt98.bin", (unsigned long long)in.frame_id);
        man.planes.push_back({"draw_id", fn_buf, "VK_FORMAT_R32_UINT", in.width, in.height,
                              smrast::common::EvidenceClass::VerifiedNativeReference});
    }
    if (want_v2 && in.pixel_prov_u8) {
        std::snprintf(fn_buf, sizeof(fn_buf), "f%06llu_provenance_r8ui.bin", (unsigned long long)in.frame_id);
        man.planes.push_back({"provenance", fn_buf, "VK_FORMAT_R8_UINT", in.width, in.height,
                              smrast::common::EvidenceClass::VerifiedNativeReference});
        std::snprintf(fn_buf, sizeof(fn_buf), "f%06llu_confidence_r8ui.bin", (unsigned long long)in.frame_id);
        man.planes.push_back({"confidence", fn_buf, "VK_FORMAT_R8_UINT", in.width, in.height,
                              smrast::common::EvidenceClass::VerifiedNativeReference});
    }
    if (want_v2 && emit_group_plane) {
        std::snprintf(fn_buf, sizeof(fn_buf), "f%06llu_canonical_group_ref.r32ui", (unsigned long long)in.frame_id);
        man.planes.push_back({"canonical_group_ref", fn_buf, "VK_FORMAT_R32_UINT", in.width, in.height, group_ev});
    }
    if (emitted_exr) {
        std::snprintf(fn_buf, sizeof(fn_buf), "f%06llu_bundle.exr", (unsigned long long)in.frame_id);
        man.planes.push_back({"exr_multipart_cryptomatte", fn_buf, "OPENEXR_MULTIPART_V2", in.width, in.height, asset_ev});
    }
    out_commit = AsyncTapWriter::make_atomic_text_job(
        make_out_path("manifest.json"), format_tap_frame_manifest_json(man));
    out_planes = std::move(tx_planes);
    return true;
}

void emit_tap_asset_bundle(AsyncTapWriter& writer, const TapBundleEmitInput& in) {
    std::vector<AsyncTapWriter::Job> tx_planes;
    AsyncTapWriter::Job commit_job{};
    if (!build_tap_asset_bundle_jobs(in, tx_planes, commit_job)) return;
    writer.enqueue_frame_transaction(std::move(tx_planes), std::move(commit_job));
}

std::vector<uint8_t> build_tap_raw_plane_bytes(uint64_t frame_id,
                                               uint32_t rp_idx,
                                               uint32_t att_idx,
                                               uint32_t width,
                                               uint32_t height,
                                               uint32_t vk_fmt,
                                               uint32_t bpp,
                                               const void* payload,
                                               size_t payload_bytes) {
    SmReplayTapFileHeader hdr{SM_REPLAY_TAP_MAGIC, frame_id, rp_idx, att_idx, width, height, vk_fmt, bpp};
    std::vector<uint8_t> buf(sizeof(hdr) + payload_bytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (payload && payload_bytes > 0u) std::memcpy(buf.data() + sizeof(hdr), payload, payload_bytes);
    return buf;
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

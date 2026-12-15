#pragma once
// Unified HW Vulkan + SW SmRast Tap Asset Output Pipeline (P1-08 / Section 11.6 & 12.1).
// Single shared emitter for:
//   - fXXXXXX_gbuf_drawid_fmt98.bin       (VK_FORMAT_R32_UINT)
//   - fXXXXXX_asset_id_fmt110.bin         (VK_FORMAT_R64_UINT)
//   - fXXXXXX_provenance_r8ui.bin         (VK_FORMAT_R8_UINT)
//   - fXXXXXX_confidence_r8ui.bin         (VK_FORMAT_R8_UINT)
//   - fXXXXXX_canonical_group_ref.r32ui   (VK_FORMAT_R32_UINT)
//   - fXXXXXX_asset_legend.jsonl          (JSON-escaped, O(P) hash aggregation)
//   - fXXXXXX_manifest.json               (schema v2 with 8 honest split metrics)
//   - optional fXXXXXX_asset_id.ppm & fXXXXXX_asset_prov.ppm previews

#include "smrast/tap/async_writer.h"
#include "smrast/tap/visibility_provider.h"
#include "smrast_asset_index.h"
#include "smrast_replay_tap.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace smrast::tap {

struct ImageLegendMeta {
    uint32_t vk_format = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t write_ops = 0;
};

enum class TapExportFormat : uint8_t {
    V2   = 0u,
    EXR  = 1u,
    BOTH = 2u,
};

struct TapBundleEmitInput {
    std::string out_dir;
    uint64_t frame_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool export_previews = false;
    TapExportFormat export_format = TapExportFormat::V2;

    std::string backend;
    std::string icd_path;
    std::string device_name;
    std::string trace_dir;
    SnapshotProvenance snapshot;

    const SmAssetIndex* opt_asset_index = nullptr;
    const std::unordered_map<uint64_t, ImageLegendMeta>* opt_img_meta = nullptr;

    const uint32_t* draw_ids = nullptr;
    const uint64_t* pixel_asset_hashes = nullptr;
    const uint8_t*  pixel_prov_u8 = nullptr;
    const uint32_t* pixel_asset_ids = nullptr;
    const uint32_t* pixel_group_ids = nullptr; // true SMAS02 canonical_group_id (NEVER aliased to asset_id!)
    const uint64_t* pixel_img_ids = nullptr;
    // Optional per-pixel detailed evidence channels (Section 5.1 full 6-channel evidence part)
    const uint8_t*  pixel_asset_ev_u8 = nullptr;
    const uint8_t*  pixel_group_ev_u8 = nullptr;
    const uint32_t* pixel_cand_cnt_u32 = nullptr;
    // Optional independent-resolution beauty & geometry EXR parts (Section 5.1)
    const float* beauty_rgba_f32 = nullptr;
    uint32_t beauty_w = 0u;
    uint32_t beauty_h = 0u;
    std::string beauty_color_space = "linear_srgb";
    const float* depth_f32 = nullptr;
    uint32_t depth_w = 0u;
    uint32_t depth_h = 0u;
    bool depth_reversed_z = true;
    bool exr_use_zips = true;
    SmReplayTapAssetResolveStats stats{};
};

// Build the schema-v2 Tap asset plane jobs and commit manifest job without enqueueing.
// Returns false if the input has zero pixels or an empty output directory.
bool build_tap_asset_bundle_jobs(const TapBundleEmitInput& in,
                                 std::vector<AsyncTapWriter::Job>& out_planes,
                                 AsyncTapWriter::Job& out_commit);

// Enqueue the entire schema-v2 Tap asset plane bundle atomically via AsyncTapWriter.
void emit_tap_asset_bundle(AsyncTapWriter& writer, const TapBundleEmitInput& in);

// Build a single raw binary tap plane buffer with canonical 40-byte SmReplayTapFileHeader.
std::vector<uint8_t> build_tap_raw_plane_bytes(uint64_t frame_id,
                                               uint32_t rp_idx,
                                               uint32_t att_idx,
                                               uint32_t width,
                                               uint32_t height,
                                               uint32_t vk_fmt,
                                               uint32_t bpp,
                                               const void* payload,
                                               size_t payload_bytes);

// Enqueue a single raw binary tap plane with canonical SmReplayTapFileHeader via AsyncTapWriter.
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
                        size_t payload_bytes);

// Enqueue a schema-v2 TapFrameManifest JSON atomically via AsyncTapWriter.
void emit_tap_manifest(AsyncTapWriter& writer,
                       const std::string& path,
                       const TapFrameManifest& manifest);

} // namespace smrast::tap

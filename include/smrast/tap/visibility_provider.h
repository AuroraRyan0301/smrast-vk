#pragma once
// Unified HW Vulkan + SW SmRast VisibilityProvider & Tap Output Manifest Schema (P1-08).
// Guarantees identical directory layout, manifest.json metadata, provenance/evidence reporting,
// and honest split quality metrics regardless of --icd backend.

#include "smrast/common/checked_math.h"

#include <cstdint>
#include <string>
#include <vector>

namespace smrast::tap {

// Multi-source Provenance State (Section 11.2 / 11.4)
enum class ProvenanceState : uint8_t {
    Empty       = 0,
    Unique      = 1,
    Multiple    = 2,
    Generated   = 3,
    Unsupported = 4,
};

struct VisibilityObservationPlan {
    uint64_t frame_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::string out_dir;
};

// Unified HW Vulkan + SW SmRast VisibilityProvider contract (Section 12.1 / P1-08)
class IVisibilityProvider {
public:
    virtual ~IVisibilityProvider() = default;
    virtual const char* backend_name() const noexcept = 0;
    virtual bool supports_inline_mrt() const noexcept = 0;
    virtual bool supports_native_visbuf() const noexcept = 0;
};

class HardwareMrtVisibilityProvider final : public IVisibilityProvider {
public:
    const char* backend_name() const noexcept override { return "hw_vulkan"; }
    bool supports_inline_mrt() const noexcept override { return true; }
    bool supports_native_visbuf() const noexcept override { return false; }
};

class SoftwareRasterVisibilityProvider final : public IVisibilityProvider {
public:
    const char* backend_name() const noexcept override { return "sw_smrast"; }
    bool supports_inline_mrt() const noexcept override { return false; }
    bool supports_native_visbuf() const noexcept override { return true; }
};

struct VisibilityQualityMetrics {
    uint64_t total_pixels = 0;
    uint64_t background_or_sky_pixels = 0;
    uint64_t foreground_pixels = 0;
    uint64_t fingerprint_available_pixels = 0;
    uint64_t candidate_hit_pixels = 0;
    uint64_t unique_candidate_pixels = 0;
    uint64_t verified_asset_pixels = 0;
    uint64_t verified_group_pixels = 0;
    uint64_t ambiguous_pixels = 0;
    uint64_t dynamic_gpu_rt_pixels = 0;
    uint64_t unsupported_pixels = 0;
    uint64_t unaccounted_pixels = 0;

    double fingerprint_available_rate() const noexcept;
    double candidate_hit_rate() const noexcept;
    double unique_candidate_rate() const noexcept;
    double verified_asset_rate() const noexcept;
    double verified_group_rate() const noexcept;
    double ambiguous_rate() const noexcept;
    double unsupported_rate() const noexcept;
};

struct SnapshotProvenance {
    std::string snapshot_format = "none"; // "SMAS02", "SMAS01_LEGACY", or "none"
    std::string snapshot_path;
    std::string snapshot_digest;          // SHA-256 hex for SMAS02
    std::string game_id;
    std::string build_id;
    uint64_t    database_revision = 0;
    uint64_t    asset_count = 0;
    uint64_t    group_count = 0;
};

struct TapPlaneEntry {
    std::string name;        // e.g. "rgb", "depth", "normal", "albedo", "asset_id", "instance_mask"
    std::string path;        // relative filename in output dir
    std::string format;      // e.g. "VK_FORMAT_R64_UINT", "PPM_RGB8", "F32_BIN"
    uint32_t    width = 0;
    uint32_t    height = 0;
    smrast::common::EvidenceClass evidence = smrast::common::EvidenceClass::Unsupported;
};

struct TapFrameManifest {
    uint32_t    schema_version = 2u;
    std::string backend = "hw_vulkan"; // "hw_vulkan" or "sw_smrast"
    std::string icd_path;
    std::string device_name;
    std::string trace_dir;
    uint64_t    frame_id = 0;
    uint32_t    width = 0;
    uint32_t    height = 0;
    SnapshotProvenance snapshot;
    VisibilityQualityMetrics metrics;
    std::vector<TapPlaneEntry> planes;
};

// Format a schema-versioned, strictly JSON-escaped manifest.json string.
std::string format_tap_frame_manifest_json(const TapFrameManifest& m);

// Write a schema-versioned, strictly JSON-escaped manifest.json with checked flush & close.
bool write_tap_frame_manifest_json(const std::string& path, const TapFrameManifest& m);

// Detect backend label ("sw_smrast" vs "hw_vulkan") from ICD path or device name.
std::string detect_visibility_backend(const std::string& icd_path, const std::string& device_name);

} // namespace smrast::tap

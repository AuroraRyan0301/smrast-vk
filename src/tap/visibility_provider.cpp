#include "smrast/tap/visibility_provider.h"

#include <cstdio>

namespace smrast::tap {

namespace {
double safe_ratio(uint64_t num, uint64_t den) noexcept {
    return (den == 0ull) ? 0.0 : (static_cast<double>(num) / static_cast<double>(den));
}
} // namespace

double VisibilityQualityMetrics::fingerprint_available_rate() const noexcept {
    return safe_ratio(fingerprint_available_pixels, foreground_pixels);
}
double VisibilityQualityMetrics::candidate_hit_rate() const noexcept {
    return safe_ratio(candidate_hit_pixels, foreground_pixels);
}
double VisibilityQualityMetrics::unique_candidate_rate() const noexcept {
    return safe_ratio(unique_candidate_pixels, foreground_pixels);
}
double VisibilityQualityMetrics::verified_asset_rate() const noexcept {
    return safe_ratio(verified_asset_pixels, foreground_pixels);
}
double VisibilityQualityMetrics::ambiguous_rate() const noexcept {
    return safe_ratio(ambiguous_pixels, foreground_pixels);
}
double VisibilityQualityMetrics::unsupported_rate() const noexcept {
    return safe_ratio(unsupported_pixels, foreground_pixels);
}

std::string detect_visibility_backend(const std::string& icd_path, const std::string& device_name) {
    if (icd_path.find("libvulkan_smrast") != std::string::npos ||
        device_name.find("SmRast") != std::string::npos) {
        return "sw_smrast";
    }
    return "hw_vulkan";
}

bool write_tap_frame_manifest_json(const std::string& path, const TapFrameManifest& m) {
    using smrast::common::json_escape;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;

    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"schema_version\": %u,\n", m.schema_version);
    std::fprintf(f, "  \"backend\": \"%s\",\n", json_escape(m.backend).c_str());
    std::fprintf(f, "  \"icd_path\": \"%s\",\n", json_escape(m.icd_path).c_str());
    std::fprintf(f, "  \"device_name\": \"%s\",\n", json_escape(m.device_name).c_str());
    std::fprintf(f, "  \"trace_dir\": \"%s\",\n", json_escape(m.trace_dir).c_str());
    std::fprintf(f, "  \"frame_id\": %llu,\n", (unsigned long long)m.frame_id);
    std::fprintf(f, "  \"resolution\": [%u, %u],\n", m.width, m.height);

    std::fprintf(f, "  \"snapshot\": {\n");
    std::fprintf(f, "    \"format\": \"%s\",\n", json_escape(m.snapshot.snapshot_format).c_str());
    std::fprintf(f, "    \"path\": \"%s\",\n", json_escape(m.snapshot.snapshot_path).c_str());
    std::fprintf(f, "    \"digest\": \"%s\",\n", json_escape(m.snapshot.snapshot_digest).c_str());
    std::fprintf(f, "    \"game_id\": \"%s\",\n", json_escape(m.snapshot.game_id).c_str());
    std::fprintf(f, "    \"build_id\": \"%s\",\n", json_escape(m.snapshot.build_id).c_str());
    std::fprintf(f, "    \"database_revision\": %llu,\n", (unsigned long long)m.snapshot.database_revision);
    std::fprintf(f, "    \"asset_count\": %llu,\n", (unsigned long long)m.snapshot.asset_count);
    std::fprintf(f, "    \"group_count\": %llu\n", (unsigned long long)m.snapshot.group_count);
    std::fprintf(f, "  },\n");

    const auto& q = m.metrics;
    std::fprintf(f, "  \"metrics\": {\n");
    std::fprintf(f, "    \"total_pixels\": %llu,\n", (unsigned long long)q.total_pixels);
    std::fprintf(f, "    \"background_or_sky_pixels\": %llu,\n", (unsigned long long)q.background_or_sky_pixels);
    std::fprintf(f, "    \"foreground_pixels\": %llu,\n", (unsigned long long)q.foreground_pixels);
    std::fprintf(f, "    \"fingerprint_available_pixels\": %llu,\n", (unsigned long long)q.fingerprint_available_pixels);
    std::fprintf(f, "    \"candidate_hit_pixels\": %llu,\n", (unsigned long long)q.candidate_hit_pixels);
    std::fprintf(f, "    \"unique_candidate_pixels\": %llu,\n", (unsigned long long)q.unique_candidate_pixels);
    std::fprintf(f, "    \"verified_asset_pixels\": %llu,\n", (unsigned long long)q.verified_asset_pixels);
    std::fprintf(f, "    \"ambiguous_pixels\": %llu,\n", (unsigned long long)q.ambiguous_pixels);
    std::fprintf(f, "    \"dynamic_gpu_rt_pixels\": %llu,\n", (unsigned long long)q.dynamic_gpu_rt_pixels);
    std::fprintf(f, "    \"unsupported_pixels\": %llu,\n", (unsigned long long)q.unsupported_pixels);
    std::fprintf(f, "    \"unaccounted_pixels\": %llu,\n", (unsigned long long)q.unaccounted_pixels);
    std::fprintf(f, "    \"fingerprint_available_rate\": %.6f,\n", q.fingerprint_available_rate());
    std::fprintf(f, "    \"candidate_hit_rate\": %.6f,\n", q.candidate_hit_rate());
    std::fprintf(f, "    \"unique_candidate_rate\": %.6f,\n", q.unique_candidate_rate());
    std::fprintf(f, "    \"verified_asset_rate\": %.6f,\n", q.verified_asset_rate());
    std::fprintf(f, "    \"ambiguous_rate\": %.6f,\n", q.ambiguous_rate());
    std::fprintf(f, "    \"unsupported_rate\": %.6f\n", q.unsupported_rate());
    std::fprintf(f, "  },\n");

    std::fprintf(f, "  \"planes\": [\n");
    for (size_t i = 0; i < m.planes.size(); ++i) {
        const auto& p = m.planes[i];
        std::fprintf(f,
                     "    {\"name\":\"%s\",\"path\":\"%s\",\"format\":\"%s\",\"width\":%u,\"height\":%u,\"evidence\":\"%s\"}%s\n",
                     json_escape(p.name).c_str(), json_escape(p.path).c_str(), json_escape(p.format).c_str(),
                     p.width, p.height, smrast::common::evidence_class_name(p.evidence),
                     (i + 1u < m.planes.size()) ? "," : "");
    }
    std::fprintf(f, "  ]\n");
    std::fprintf(f, "}\n");

    const bool err = (std::ferror(f) != 0);
    const int rc = std::fclose(f);
    return (!err && rc == 0);
}

} // namespace smrast::tap

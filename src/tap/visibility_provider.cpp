#include "smrast/tap/visibility_provider.h"

#include <cstdarg>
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
double VisibilityQualityMetrics::verified_group_rate() const noexcept {
    return safe_ratio(verified_group_pixels, foreground_pixels);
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

std::string format_tap_frame_manifest_json(const TapFrameManifest& m) {
    using smrast::common::json_escape;
    std::string out;
    out.reserve(2048);
    auto app = [&](const char* fmt, ...) {
        char buf[1024];
        va_list ap;
        va_start(ap, fmt);
        int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        if (n > 0) {
            if ((size_t)n < sizeof(buf)) {
                out.append(buf, (size_t)n);
            } else {
                std::string big((size_t)n + 1u, '\0');
                va_list ap2;
                va_start(ap2, fmt);
                std::vsnprintf(big.data(), big.size(), fmt, ap2);
                va_end(ap2);
                out.append(big.data(), (size_t)n);
            }
        }
    };

    app("{\n");
    app("  \"schema_version\": %u,\n", m.schema_version);
    app("  \"backend\": \"%s\",\n", json_escape(m.backend).c_str());
    app("  \"icd_path\": \"%s\",\n", json_escape(m.icd_path).c_str());
    app("  \"device_name\": \"%s\",\n", json_escape(m.device_name).c_str());
    app("  \"trace_dir\": \"%s\",\n", json_escape(m.trace_dir).c_str());
    app("  \"frame_id\": %llu,\n", (unsigned long long)m.frame_id);
    app("  \"resolution\": [%u, %u],\n", m.width, m.height);

    app("  \"snapshot\": {\n");
    app("    \"format\": \"%s\",\n", json_escape(m.snapshot.snapshot_format).c_str());
    app("    \"path\": \"%s\",\n", json_escape(m.snapshot.snapshot_path).c_str());
    app("    \"digest\": \"%s\",\n", json_escape(m.snapshot.snapshot_digest).c_str());
    app("    \"game_id\": \"%s\",\n", json_escape(m.snapshot.game_id).c_str());
    app("    \"build_id\": \"%s\",\n", json_escape(m.snapshot.build_id).c_str());
    app("    \"database_revision\": %llu,\n", (unsigned long long)m.snapshot.database_revision);
    app("    \"asset_count\": %llu,\n", (unsigned long long)m.snapshot.asset_count);
    app("    \"group_count\": %llu\n", (unsigned long long)m.snapshot.group_count);
    app("  },\n");

    const auto& q = m.metrics;
    app("  \"metrics\": {\n");
    app("    \"total_pixels\": %llu,\n", (unsigned long long)q.total_pixels);
    app("    \"background_or_sky_pixels\": %llu,\n", (unsigned long long)q.background_or_sky_pixels);
    app("    \"foreground_pixels\": %llu,\n", (unsigned long long)q.foreground_pixels);
    app("    \"fingerprint_available_pixels\": %llu,\n", (unsigned long long)q.fingerprint_available_pixels);
    app("    \"candidate_hit_pixels\": %llu,\n", (unsigned long long)q.candidate_hit_pixels);
    app("    \"unique_candidate_pixels\": %llu,\n", (unsigned long long)q.unique_candidate_pixels);
    app("    \"verified_asset_pixels\": %llu,\n", (unsigned long long)q.verified_asset_pixels);
    app("    \"verified_group_pixels\": %llu,\n", (unsigned long long)q.verified_group_pixels);
    app("    \"ambiguous_pixels\": %llu,\n", (unsigned long long)q.ambiguous_pixels);
    app("    \"dynamic_gpu_rt_pixels\": %llu,\n", (unsigned long long)q.dynamic_gpu_rt_pixels);
    app("    \"unsupported_pixels\": %llu,\n", (unsigned long long)q.unsupported_pixels);
    app("    \"unaccounted_pixels\": %llu,\n", (unsigned long long)q.unaccounted_pixels);
    app("    \"fingerprint_available_rate\": %.6f,\n", q.fingerprint_available_rate());
    app("    \"candidate_hit_rate\": %.6f,\n", q.candidate_hit_rate());
    app("    \"unique_candidate_rate\": %.6f,\n", q.unique_candidate_rate());
    app("    \"verified_asset_rate\": %.6f,\n", q.verified_asset_rate());
    app("    \"verified_group_rate\": %.6f,\n", q.verified_group_rate());
    app("    \"ambiguous_rate\": %.6f,\n", q.ambiguous_rate());
    app("    \"unsupported_rate\": %.6f\n", q.unsupported_rate());
    app("  },\n");

    app("  \"planes\": [\n");
    for (size_t i = 0; i < m.planes.size(); ++i) {
        const auto& p = m.planes[i];
        app("    {\"name\":\"%s\",\"path\":\"%s\",\"format\":\"%s\",\"width\":%u,\"height\":%u,\"evidence\":\"%s\"}%s\n",
            json_escape(p.name).c_str(), json_escape(p.path).c_str(), json_escape(p.format).c_str(),
            p.width, p.height, smrast::common::evidence_class_name(p.evidence),
            (i + 1u < m.planes.size()) ? "," : "");
    }
    app("  ]\n");
    app("}\n");
    return out;
}

bool write_tap_frame_manifest_json(const std::string& path, const TapFrameManifest& m) {
    const std::string body = format_tap_frame_manifest_json(m);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool wok = (std::fwrite(body.data(), 1, body.size(), f) == body.size());
    const bool err = (!wok || std::ferror(f) != 0);
    const int rc = std::fclose(f);
    return (!err && rc == 0);
}

} // namespace smrast::tap

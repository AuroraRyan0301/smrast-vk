#include "smrast/c_api.h"
#include "smrast/asset/smas02_reader.h"
#include "smrast/trace/frame_ir.h"

#include <cstdio>
#include <cstring>
#include <new>
#include <string>

struct smrast_smas02_handle {
    smrast::asset::Smas02MmapIndex index;
};

namespace {

void write_err(char* buf, size_t cap, const char* msg) {
    if (!buf || cap == 0u) return;
    if (!msg) { buf[0] = '\0'; return; }
    std::snprintf(buf, cap, "%s", msg);
}

} // namespace

extern "C" {

uint32_t smrast_c_abi_version(void) {
    return SMRAST_C_ABI_VERSION;
}

smrast_status_t smrast_smas02_open(const smrast_smas02_open_desc_t* desc,
                                   smrast_smas02_t* out_handle,
                                   char* err_buf,
                                   size_t err_cap) {
    write_err(err_buf, err_cap, "");
    if (!desc || !out_handle) {
        write_err(err_buf, err_cap, "null desc or out_handle");
        return SMRAST_STATUS_INVALID_ARG;
    }
    *out_handle = nullptr;
    if (desc->struct_size != sizeof(smrast_smas02_open_desc_t) ||
        desc->abi_version != SMRAST_C_ABI_VERSION) {
        write_err(err_buf, err_cap, "smrast_smas02_open_desc_t struct_size or abi_version mismatch");
        return SMRAST_STATUS_ABI_MISMATCH;
    }
    if (!desc->path_utf8 || !desc->path_utf8[0]) {
        write_err(err_buf, err_cap, "empty SMAS02 path");
        return SMRAST_STATUS_INVALID_ARG;
    }
    smrast_smas02_handle* h = new (std::nothrow) smrast_smas02_handle();
    if (!h) {
        write_err(err_buf, err_cap, "out of memory");
        return SMRAST_STATUS_INTERNAL_ERROR;
    }
    std::string err;
    if (!h->index.open(desc->path_utf8, desc->verify_sha256 != 0u, &err)) {
        delete h;
        write_err(err_buf, err_cap, err.empty() ? "failed loading SMAS02" : err.c_str());
        return SMRAST_STATUS_CORRUPT_DATA;
    }
    *out_handle = h;
    return SMRAST_STATUS_OK;
}

void smrast_smas02_close(smrast_smas02_t handle) {
    delete handle;
}

smrast_status_t smrast_smas02_get_stats(smrast_smas02_t handle,
                                        smrast_smas02_stats_t* out_stats,
                                        char* err_buf,
                                        size_t err_cap) {
    write_err(err_buf, err_cap, "");
    if (!handle || !out_stats) {
        write_err(err_buf, err_cap, "null handle or out_stats");
        return SMRAST_STATUS_INVALID_ARG;
    }
    if (out_stats->struct_size != sizeof(smrast_smas02_stats_t) ||
        out_stats->abi_version != SMRAST_C_ABI_VERSION) {
        write_err(err_buf, err_cap, "smrast_smas02_stats_t struct_size or abi_version mismatch");
        return SMRAST_STATUS_ABI_MISMATCH;
    }
    const auto& info = handle->index.info();
    out_stats->asset_count = info.asset_count;
    out_stats->group_count = info.group_count;
    out_stats->bucket_count = info.bucket_count;
    out_stats->candidate_count = info.candidate_count;
    out_stats->max_probe = info.max_probe;
    out_stats->flags = info.flags;
    out_stats->database_revision = info.database_revision;
    return SMRAST_STATUS_OK;
}

smrast_status_t smrast_smas02_lookup_hash(smrast_smas02_t handle,
                                          uint64_t key_hash,
                                          uint8_t fingerprint_kind,
                                          smrast_lookup_result_t* out_result,
                                          char* err_buf,
                                          size_t err_cap) {
    write_err(err_buf, err_cap, "");
    if (!handle || !out_result) {
        write_err(err_buf, err_cap, "null argument");
        return SMRAST_STATUS_INVALID_ARG;
    }
    if (out_result->struct_size != sizeof(smrast_lookup_result_t) ||
        out_result->abi_version != SMRAST_C_ABI_VERSION) {
        write_err(err_buf, err_cap, "smrast_lookup_result_t struct_size or abi_version mismatch");
        return SMRAST_STATUS_ABI_MISMATCH;
    }
    const auto r = handle->index.lookup(key_hash, static_cast<SmAssetFingerprintKind>(fingerprint_kind));
    out_result->found = r.found ? 1u : 0u;
    out_result->candidate_count = r.cand_count;
    out_result->unique_asset_id = r.unique_asset_id;
    out_result->canonical_group_id = r.canonical_group_id;
    out_result->canonical_group_hash = r.canonical_group_hash;
    out_result->asset_evidence = static_cast<uint8_t>(r.asset_evidence);
    out_result->group_evidence = static_cast<uint8_t>(r.group_evidence);
    out_result->reserved = 0u;
    out_result->meta = r.meta;
    return r.found ? SMRAST_STATUS_OK : SMRAST_STATUS_NOT_FOUND;
}

smrast_status_t smrast_trace_inspect(const smrast_trace_inspect_desc_t* desc,
                                     smrast_trace_summary_t* out_summary,
                                     char* err_buf,
                                     size_t err_cap) {
    write_err(err_buf, err_cap, "");
    if (!desc || !out_summary) {
        write_err(err_buf, err_cap, "null desc or out_summary");
        return SMRAST_STATUS_INVALID_ARG;
    }
    if (desc->struct_size != sizeof(smrast_trace_inspect_desc_t) ||
        desc->abi_version != SMRAST_C_ABI_VERSION ||
        out_summary->struct_size != sizeof(smrast_trace_summary_t) ||
        out_summary->abi_version != SMRAST_C_ABI_VERSION) {
        write_err(err_buf, err_cap, "trace inspect struct_size or abi_version mismatch");
        return SMRAST_STATUS_ABI_MISMATCH;
    }
    smrast::trace::FrameIrSummary ir{};
    const bool ok = smrast::trace::decode_frame_ir(desc->packet_bytes, desc->packet_size, ir, false);
    out_summary->valid = ok ? 1u : 0u;
    out_summary->smcl_version = ir.version;
    out_summary->frame_id = ir.frame_id;
    out_summary->record_count = ir.record_count;
    out_summary->pool_ref_count = ir.pool_ref_count;
    out_summary->buf_delta_count = ir.buf_delta_count;
    out_summary->submit_mq_count = ir.submit_mq_count;
    out_summary->cb_submit_count = ir.cb_submit_count;
    if (!ok) {
        write_err(err_buf, err_cap, ir.error_message.c_str());
        return SMRAST_STATUS_CORRUPT_DATA;
    }
    return SMRAST_STATUS_OK;
}

} // extern "C"

#ifndef SMRAST_C_API_H
#define SMRAST_C_API_H

/* Versioned Stable C ABI Boundary (Section 5.6).
 * Rules:
 *   - Fixed-width little-endian POD types only (no C++ STL across DSO boundaries).
 *   - Every descriptor/result struct carries struct_size + abi_version.
 *   - Opaque handles for stateful readers.
 *   - Structured status codes + caller-owned UTF-8 error message buffer.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SMRAST_C_ABI_VERSION 1u

typedef enum smrast_status_t {
    SMRAST_STATUS_OK = 0,
    SMRAST_STATUS_INVALID_ARG = 1,
    SMRAST_STATUS_ABI_MISMATCH = 2,
    SMRAST_STATUS_IO_ERROR = 3,
    SMRAST_STATUS_CORRUPT_DATA = 4,
    SMRAST_STATUS_NOT_FOUND = 5,
    SMRAST_STATUS_INTERNAL_ERROR = 6
} smrast_status_t;

typedef struct smrast_smas02_handle* smrast_smas02_t;

typedef struct smrast_smas02_open_desc_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t verify_sha256;
    uint32_t reserved;
    const char* path_utf8;
} smrast_smas02_open_desc_t;

typedef struct smrast_smas02_stats_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t asset_count;
    uint32_t group_count;
    uint32_t bucket_count;
    uint32_t candidate_count;
    uint32_t max_probe;
    uint32_t flags;
    uint64_t database_revision;
} smrast_smas02_stats_t;

typedef struct smrast_lookup_result_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t found;
    uint32_t candidate_count;
    uint32_t unique_asset_id;
    uint32_t canonical_group_id;
    uint64_t canonical_group_hash;
    uint8_t  asset_evidence;
    uint8_t  group_evidence;
    uint16_t reserved;
    uint32_t meta;
} smrast_lookup_result_t;

typedef struct smrast_trace_inspect_desc_t {
    uint32_t struct_size;
    uint32_t abi_version;
    const uint8_t* packet_bytes;
    size_t packet_size;
} smrast_trace_inspect_desc_t;

typedef struct smrast_trace_summary_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t valid;
    uint32_t smcl_version;
    uint64_t frame_id;
    uint64_t record_count;
    uint64_t pool_ref_count;
    uint64_t buf_delta_count;
    uint64_t submit_mq_count;
    uint64_t cb_submit_count;
} smrast_trace_summary_t;

typedef struct smrast_exr_verify_result_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t valid;
    uint32_t exr_version;
    uint32_t is_multipart;
    uint32_t part_count;
} smrast_exr_verify_result_t;

typedef struct smrast_checkpoint_info_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t valid;
    uint32_t checkpoint_version;
    uint32_t has_post_init_dynamic_objects;
    uint32_t memory_count;
    uint32_t bda_reloc_count;
    uint32_t image_layout_count;
    uint64_t frame_id;
    uint64_t post_init_object_count;
} smrast_checkpoint_info_t;

uint32_t smrast_c_abi_version(void);

smrast_status_t smrast_smas02_open(const smrast_smas02_open_desc_t* desc,
                                   smrast_smas02_t* out_handle,
                                   char* err_buf,
                                   size_t err_cap);

void smrast_smas02_close(smrast_smas02_t handle);

smrast_status_t smrast_smas02_get_stats(smrast_smas02_t handle,
                                        smrast_smas02_stats_t* out_stats,
                                        char* err_buf,
                                        size_t err_cap);

smrast_status_t smrast_smas02_lookup_hash(smrast_smas02_t handle,
                                          uint64_t key_hash,
                                          uint8_t fingerprint_kind,
                                          smrast_lookup_result_t* out_result,
                                          char* err_buf,
                                          size_t err_cap);

smrast_status_t smrast_trace_inspect(const smrast_trace_inspect_desc_t* desc,
                                     smrast_trace_summary_t* out_summary,
                                     char* err_buf,
                                     size_t err_cap);

smrast_status_t smrast_exr_verify_buffer(const uint8_t* data,
                                         size_t len,
                                         smrast_exr_verify_result_t* out_res,
                                         char* err_buf,
                                         size_t err_cap);

smrast_status_t smrast_checkpoint_verify_file(const char* path_utf8,
                                              smrast_checkpoint_info_t* out_info,
                                              char* err_buf,
                                              size_t err_cap);

int smrast_resolver_is_pinned_uri(const char* uri_utf8);

#ifdef __cplusplus
}
#endif

#endif /* SMRAST_C_API_H */

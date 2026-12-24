#include "smrast_trace_compiler.h"
#include "smrast/replay/snapshot.h"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kSmsn01Magic = 0x0031304E534D53ull; // "SMSN01\0\0"

std::string strip_slashes(std::string s) {
    while (s.size() > 1u && s.back() == '/') s.pop_back();
    return s;
}

bool has_legacy_init_files(const std::string& dir) {
    struct stat st{};
    if (stat((dir + "/init.smcl.zst").c_str(), &st) == 0) return true;
    if (stat((dir + "/init.smcl").c_str(), &st) == 0) return true;
    DIR* d = opendir(dir.c_str());
    if (!d) return false;
    bool found = false;
    while (auto* e = readdir(d)) {
        const std::string nm(e->d_name);
        if ((nm.rfind("init_p", 0) == 0 || nm.rfind("init_chunk_", 0) == 0) &&
            nm.find(".smcl") != std::string::npos) {
            found = true;
            break;
        }
    }
    closedir(d);
    return found;
}

bool check_smsn01_magic(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint64_t magic = 0ull;
    const bool ok = (fread(&magic, sizeof(magic), 1u, f) == 1u) && (magic == kSmsn01Magic);
    fclose(f);
    return ok;
}

bool copy_file_atomic(const std::string& src, const std::string& dst, uint64_t& out_bytes) {
    out_bytes = 0ull;
    FILE* in = fopen(src.c_str(), "rb");
    if (!in) return false;
    const std::string tmp = dst + ".tmp." + std::to_string(static_cast<unsigned long long>(getpid()));
    FILE* out = fopen(tmp.c_str(), "wb");
    if (!out) { fclose(in); return false; }
    std::vector<uint8_t> buf(4u * 1024u * 1024u);
    bool ok = true;
    while (true) {
        const size_t n = fread(buf.data(), 1u, buf.size(), in);
        if (n > 0u) {
            if (fwrite(buf.data(), 1u, n, out) != n) { ok = false; break; }
            out_bytes += n;
        }
        if (n < buf.size()) {
            if (ferror(in)) ok = false;
            break;
        }
    }
    if (fflush(out) != 0) ok = false;
    if (fclose(out) != 0) ok = false;
    fclose(in);
    if (!ok || rename(tmp.c_str(), dst.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    return true;
}

bool carry_over_snapshot(const std::string& src_snap, const std::string& dst_snap,
                         SmPoolClosureMode mode, std::string& out_method, uint64_t& out_bytes) {
    struct stat st{};
    if (stat(src_snap.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    out_bytes = static_cast<uint64_t>(st.st_size);
    unlink(dst_snap.c_str());
    if (mode != SmPoolClosureMode::Copy) {
        if (link(src_snap.c_str(), dst_snap.c_str()) == 0) {
            out_method = "hardlink";
            return true;
        }
    }
    out_method = "copy";
    return copy_file_atomic(src_snap, dst_snap, out_bytes);
}

} // namespace

static void print_usage(const char* argv0) {
    fprintf(stderr,
            "Usage: %s <src_calllog_dir> <dst_calllog_dir> [options]\n"
            "Offline DX12 -> DX11-style Trace Compiler (.smcl v4.1 -> v4.2 compiled fast-path)\n"
            "Options:\n"
            "  --coalesce-gap <bytes>     Merge nearby changed spans within N bytes (default: 0 = strict exact)\n"
            "  --keep-large-pool-kb <KB>  Keep POOL_BLOB/CHUNKS_REF >= KB in pool/ to avoid duplication (default: 1)\n"
            "  --no-mem-opt               Disable Pass 1 (memory write coalescing & XOR folding)\n"
            "  --no-adaptive-xor          Disable adaptive frame-to-frame XOR on UPLOAD_BATCH\n"
            "  --no-copy-ds-opt           Disable Pass 2 (descriptor state machine & CopyDS batching)\n"
            "  --flatten-single-queue     Enable Pass 3 single-queue deterministic DAG flattening\n"
            "  --no-prune-dead            Disable Pass 4 (dead pipeline & shader module pruning)\n"
            "  --no-rename-ds             Disable Pass 5 (2-bank ping-pong descriptor renaming for depth=2)\n"
            "  --trim-start <frame_id>    Enable Pass 6 prefix trim (fold frames < N into init_p*.smcl.zst)\n"
            "  --gop-size <N>             Pack N frames per .smgp.zst for cross-frame zstd --long (default: 32, 0=per-frame)\n"
            "  --zstd-long <0|20..28>     Zstd LDM windowLog (default: 27 = 128 MB, 0=off)\n"
            "  --zstd-level <1..19>       Zstd compression level for compiled frames (default: 3)\n"
            "  --byte-shuffle             Enable adaptive 4-byte float32 plane shuffle on UPLOAD_BATCH\n"
            "  --pack-gop-cbs             Embed GOP-local .cb blobs into SMGP01 v2 packs (Zstd --long)\n"
            "  --snapshot-cas <dir>       Deduplicate SMSN01 snapshot bulk sections into shared CAS dir\n"
            "  --snapshot-recompress      Recompress SMSN01 snapshot at --zstd-level (without CAS)\n"
            "  --archive                  Archival preset: gop=128, zstd=10, long=27, shuffle4, pack-gop-cbs, snap-recompress\n"
            "  --max-frames <N>           Compile only first N frames (default: 0 = all)\n",
            argv0);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }
    SmTraceCompileOptions opts;
    opts.src_dir = argv[1];
    opts.dst_dir = argv[2];
    std::string snapshot_cas_dir;
    bool snapshot_recompress = false;
    bool explicit_gop = false;
    bool explicit_zstd_level = false;
    bool archive_preset = false;

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--coalesce-gap") == 0 && i + 1 < argc) {
            opts.coalesce_gap = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        } else if (strcmp(argv[i], "--keep-large-pool-kb") == 0 && i + 1 < argc) {
            opts.keep_large_pool_kb = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        } else if (strcmp(argv[i], "--no-mem-opt") == 0) {
            opts.optimize_mem = false;
        } else if (strcmp(argv[i], "--no-adaptive-xor") == 0) {
            opts.adaptive_xor = false;
        } else if (strcmp(argv[i], "--no-copy-ds-opt") == 0) {
            opts.optimize_copy_ds = false;
        } else if (strcmp(argv[i], "--flatten-single-queue") == 0) {
            opts.flatten_single_queue = true;
        } else if (strcmp(argv[i], "--no-prune-dead") == 0) {
            opts.prune_dead_objects = false;
        } else if (strcmp(argv[i], "--no-rename-ds") == 0) {
            opts.rename_ds_pingpong = false;
        } else if (strcmp(argv[i], "--trim-start") == 0 && i + 1 < argc) {
            opts.trim_start_frame = strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--gop-size") == 0 && i + 1 < argc) {
            opts.gop_size = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
            explicit_gop = true;
        } else if (strcmp(argv[i], "--zstd-long") == 0 && i + 1 < argc) {
            opts.zstd_long_log = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--zstd-level") == 0 && i + 1 < argc) {
            opts.zstd_level = atoi(argv[++i]);
            explicit_zstd_level = true;
        } else if (strcmp(argv[i], "--byte-shuffle") == 0) {
            opts.byte_shuffle = true;
        } else if (strcmp(argv[i], "--pack-gop-cbs") == 0) {
            opts.pack_gop_cbs = true;
        } else if (strcmp(argv[i], "--snapshot-cas") == 0 && i + 1 < argc) {
            snapshot_cas_dir = strip_slashes(argv[++i]);
        } else if (strcmp(argv[i], "--snapshot-recompress") == 0) {
            snapshot_recompress = true;
        } else if (strcmp(argv[i], "--archive") == 0) {
            archive_preset = true;
        } else if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) {
            opts.max_frames = strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--hermetic-pool") == 0 && i + 1 < argc) {
            const char* m = argv[++i];
            if (strcmp(m, "hardlink") == 0) opts.pool_closure = SmPoolClosureMode::Hardlink;
            else if (strcmp(m, "copy") == 0) opts.pool_closure = SmPoolClosureMode::Copy;
            else if (strcmp(m, "symlink") == 0) opts.pool_closure = SmPoolClosureMode::Symlink;
            else { fprintf(stderr, "Unknown --hermetic-pool mode: %s (expected hardlink|copy|symlink)\n", m); return 1; }
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (archive_preset) {
        if (!explicit_gop) opts.gop_size = 128u;
        if (!explicit_zstd_level) opts.zstd_level = 10;
        opts.byte_shuffle = true;
        opts.pack_gop_cbs = true;
        snapshot_recompress = true;
    }
    const std::string src_clean = strip_slashes(opts.src_dir);
    const std::string dst_clean = strip_slashes(opts.dst_dir);
    const std::string src_snap = src_clean + "/snapshot.smsn";
    struct stat snap_st{};
    const bool has_mid_snapshot = (stat(src_snap.c_str(), &snap_st) == 0);
    const bool has_init_files = has_legacy_init_files(src_clean);
    const bool is_snapshot_clip = has_mid_snapshot && !has_init_files;

    if (has_mid_snapshot) {
        if (!check_smsn01_magic(src_snap)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: invalid SMSN01 snapshot header in %s\n", src_snap.c_str());
            return 2;
        }
        if (is_snapshot_clip && opts.trim_start_frame > 1u) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: --trim-start is unsupported on mid-session snapshot.smsn clips (no init.smcl* stream)\n");
            return 2;
        }
        if (is_snapshot_clip && opts.rename_ds_pingpong) {
            printf("[smrast_trace_compile] Detected mid-session snapshot.smsn clip (no init.smcl*); disabling DS ping-pong rename (pre-existing DS live in snapshot)\n");
            opts.rename_ds_pingpong = false;
        }
    }

    printf("[smrast_trace_compile] %s -> %s (gap=%uB, keep_pool=%uKB, mem=%d, ds=%d, sq=%d, prune=%d, pingpong=%d, trim=%llu, zstd=%d, snap_clip=%d)\n",
           opts.src_dir.c_str(), opts.dst_dir.c_str(),
           opts.coalesce_gap, opts.keep_large_pool_kb,
           (int)opts.optimize_mem, (int)opts.optimize_copy_ds,
           (int)opts.flatten_single_queue, (int)opts.prune_dead_objects,
           (int)opts.rename_ds_pingpong, static_cast<unsigned long long>(opts.trim_start_frame),
           opts.zstd_level, (int)is_snapshot_clip);
    fflush(stdout);

    SmTraceCompileStats st{};
    if (!sm_compile_trace_dir(opts, st)) {
        fprintf(stderr, "[smrast_trace_compile] FAILED\n");
        return 2;
    }

    std::string carried_snap_method;
    uint64_t carried_snap_bytes = 0ull;
    smrast::replay::SnapCasStats snap_cas_stats{};
    if (has_mid_snapshot) {
        const std::string dst_snap = dst_clean + "/snapshot.smsn";
        if (!snapshot_cas_dir.empty() || snapshot_recompress) {
            std::string serr;
            if (!smrast::replay::snap_compress_to_cas(src_snap, dst_snap, snapshot_cas_dir,
                                                      opts.zstd_level, 8, snap_cas_stats, &serr)) {
                fprintf(stderr, "[smrast_trace_compile] ERROR: snapshot compression failed: %s\n", serr.c_str());
                return 2;
            }
            carried_snap_method = snapshot_cas_dir.empty() ? "recompress" : "cas";
            carried_snap_bytes = snap_cas_stats.dst_file_bytes;
            if (!snapshot_cas_dir.empty()) {
                const std::string dst_cas_link = dst_clean + "/snap_cas";
                char rcas[PATH_MAX]{};
                const std::string cas_abs = (realpath(snapshot_cas_dir.c_str(), rcas) != nullptr)
                    ? std::string(rcas) : snapshot_cas_dir;
                unlink(dst_cas_link.c_str());
                if (symlink(cas_abs.c_str(), dst_cas_link.c_str()) != 0) {
                    fprintf(stderr, "[smrast_trace_compile] WARN: failed symlinking %s -> %s: %s\n",
                            dst_cas_link.c_str(), cas_abs.c_str(), strerror(errno));
                }
            }
        } else if (!carry_over_snapshot(src_snap, dst_snap, opts.pool_closure, carried_snap_method, carried_snap_bytes)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed carrying over %s -> %s: %s\n",
                    src_snap.c_str(), dst_snap.c_str(), strerror(errno));
            return 2;
        }
        // If clip relied on a shared parent ../pool (no local pool/ in src_dir or dst_dir), symlink dst_dir/pool!
        struct stat dst_pool_st{}, parent_pool_st{};
        const std::string dst_pool = dst_clean + "/pool";
        const std::string src_parent_pool = src_clean + "/../pool";
        if (lstat(dst_pool.c_str(), &dst_pool_st) != 0 &&
            stat(src_parent_pool.c_str(), &parent_pool_st) == 0 && S_ISDIR(parent_pool_st.st_mode)) {
            char rb[PATH_MAX]{};
            const std::string target_pool = (realpath(src_parent_pool.c_str(), rb) != nullptr)
                ? std::string(rb) : src_parent_pool;
            if (symlink(target_pool.c_str(), dst_pool.c_str()) != 0) {
                fprintf(stderr, "[smrast_trace_compile] WARN: failed symlinking shared parent pool %s -> %s: %s\n",
                        dst_pool.c_str(), target_pool.c_str(), strerror(errno));
            }
        }
    }

    const double mb = 1024.0 * 1024.0;
    printf("\n=== SmRast Offline Trace Compiler Summary ===\n");
    printf("  Frames compiled   : %llu (%.2f s, %.1f frames/s)\n",
           static_cast<unsigned long long>(st.frames_compiled), st.elapsed_sec,
           (st.elapsed_sec > 0.0) ? (static_cast<double>(st.frames_compiled) / st.elapsed_sec) : 0.0);
    if (st.frames_folded_init > 0) {
        printf("  Prefix trimmed    : %llu frames folded into %llu init_p*.smcl.zst chunks\n",
               static_cast<unsigned long long>(st.frames_folded_init),
               static_cast<unsigned long long>(st.init_chunks_written));
    }
    printf("  Raw frame bytes   : %.2f MB -> %.2f MB (%.1f%% reduction)\n",
           static_cast<double>(st.src_raw_bytes) / mb, static_cast<double>(st.dst_raw_bytes) / mb,
           st.src_raw_bytes ? (100.0 * (1.0 - static_cast<double>(st.dst_raw_bytes) / static_cast<double>(st.src_raw_bytes))) : 0.0);
    printf("  Disk (.smcl.zst)  : %.2f MB -> %.2f MB (%.1f%% reduction, pool/ symlinked)\n",
           static_cast<double>(st.src_disk_bytes) / mb, static_cast<double>(st.dst_disk_bytes) / mb,
           st.src_disk_bytes ? (100.0 * (1.0 - static_cast<double>(st.dst_disk_bytes) / static_cast<double>(st.src_disk_bytes))) : 0.0);
    printf("  Dead pruning      : pipelines %llu/%llu pruned (%.1f%%), shaders %llu/%llu pruned (%.1f%%)\n",
           static_cast<unsigned long long>(st.pipes_pruned),
           static_cast<unsigned long long>(st.pipes_total),
           st.pipes_total ? (100.0 * static_cast<double>(st.pipes_pruned) / static_cast<double>(st.pipes_total)) : 0.0,
           static_cast<unsigned long long>(st.mods_pruned),
           static_cast<unsigned long long>(st.mods_total),
           st.mods_total ? (100.0 * static_cast<double>(st.mods_pruned) / static_cast<double>(st.mods_total)) : 0.0);
    printf("  Memory writes     : %llu ops (%llu XOR) -> %llu UPLOAD_BATCHes (%llu adaptive-XOR, %llu spans)\n",
           static_cast<unsigned long long>(st.mem_writes_in),
           static_cast<unsigned long long>(st.mem_xor_in),
           static_cast<unsigned long long>(st.upload_batches_out),
           static_cast<unsigned long long>(st.upload_xor_batches_out),
           static_cast<unsigned long long>(st.upload_spans_out));
    if (st.gop_packs_written > 0) {
        printf("  GOP packs         : %llu .smgp.zst packs (gop_size=%u, zstd_long=%d, level=%d)\n",
               static_cast<unsigned long long>(st.gop_packs_written),
               opts.gop_size, opts.zstd_long_log, opts.zstd_level);
    }
    printf("  Memory payload    : %.2f MB -> %.2f MB\n",
           static_cast<double>(st.mem_bytes_in) / mb, static_cast<double>(st.upload_bytes_out) / mb);
    printf("  CopyDS calls      : %llu ops -> %llu batched ops\n",
           static_cast<unsigned long long>(st.copy_ds_ops_in),
           static_cast<unsigned long long>(st.copy_ds_batches_out));
    printf("  CopyDS entries    : %llu -> %llu (%llu no-op slots eliminated)\n",
           static_cast<unsigned long long>(st.copy_ds_entries_in),
           static_cast<unsigned long long>(st.copy_ds_entries_out),
           static_cast<unsigned long long>(st.copy_ds_slots_noop));
    printf("  DS Ping-Pong      : %llu bindless heaps cloned, %llu CBs rewritten, %llu catchup slots\n",
           static_cast<unsigned long long>(st.pingpong_ds_cloned),
           static_cast<unsigned long long>(st.cbs_rewritten),
           static_cast<unsigned long long>(st.pingpong_catchup_slots));
    printf("  Submits           : %llu total (%llu flattened to single-queue)\n",
           static_cast<unsigned long long>(st.submits_in),
           static_cast<unsigned long long>(st.submits_flattened));
    if (st.upload_shuffle_batches_out > 0 || st.gop_cbs_packed > 0) {
        printf("  Archive codecs    : SHUFFLE4 batches=%llu | GOP-packed CBs=%llu (%.2f MB raw)\n",
               static_cast<unsigned long long>(st.upload_shuffle_batches_out),
               static_cast<unsigned long long>(st.gop_cbs_packed),
               static_cast<double>(st.gop_cb_raw_bytes) / mb);
    }
    if (has_mid_snapshot && (carried_snap_method == "cas" || carried_snap_method == "recompress")) {
        printf("  Snapshot (%s)     : %.2f MB -> %.2f MB (CAS chunks: %llu total, %llu new [%.2f MB], %llu reused, %.2f MB zero)\n",
               carried_snap_method.c_str(),
               static_cast<double>(snap_cas_stats.src_file_bytes) / mb,
               static_cast<double>(snap_cas_stats.dst_file_bytes) / mb,
               static_cast<unsigned long long>(snap_cas_stats.cas_chunks_total),
               static_cast<unsigned long long>(snap_cas_stats.cas_chunks_new),
               static_cast<double>(snap_cas_stats.cas_new_disk_bytes) / mb,
               static_cast<unsigned long long>(snap_cas_stats.cas_chunks_reused),
               static_cast<double>(snap_cas_stats.zero_chunk_bytes) / mb);
    }
    printf("  Pipeline hints    : depth1=%llu, depth2+=%llu\n",
           static_cast<unsigned long long>(st.frames_depth1),
           static_cast<unsigned long long>(st.frames_depth2));
    if (!carried_snap_method.empty()) {
        printf("  Snapshot carried  : %s/snapshot.smsn (%s, %.2f MB)\n",
               dst_clean.c_str(), carried_snap_method.c_str(),
               static_cast<double>(carried_snap_bytes) / mb);
    }
    return 0;
}

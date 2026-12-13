#include "smrast_trace_compiler.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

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
        } else if (strcmp(argv[i], "--zstd-long") == 0 && i + 1 < argc) {
            opts.zstd_long_log = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--zstd-level") == 0 && i + 1 < argc) {
            opts.zstd_level = atoi(argv[++i]);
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

    printf("[smrast_trace_compile] %s -> %s (gap=%uB, keep_pool=%uKB, mem=%d, ds=%d, sq=%d, prune=%d, pingpong=%d, trim=%llu, zstd=%d)\n",
           opts.src_dir.c_str(), opts.dst_dir.c_str(),
           opts.coalesce_gap, opts.keep_large_pool_kb,
           (int)opts.optimize_mem, (int)opts.optimize_copy_ds,
           (int)opts.flatten_single_queue, (int)opts.prune_dead_objects,
           (int)opts.rename_ds_pingpong, static_cast<unsigned long long>(opts.trim_start_frame),
           opts.zstd_level);
    fflush(stdout);

    SmTraceCompileStats st{};
    if (!sm_compile_trace_dir(opts, st)) {
        fprintf(stderr, "[smrast_trace_compile] FAILED\n");
        return 2;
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
    printf("  Pipeline hints    : depth1=%llu, depth2+=%llu\n",
           static_cast<unsigned long long>(st.frames_depth1),
           static_cast<unsigned long long>(st.frames_depth2));
    return 0;
}

#!/usr/bin/env bash
# Local nightly real-GPU verification runner for SmRast-VK (safe for Public repos:
# runs ONLY trusted origin/main in an isolated detached worktree, never PR code).
set -euo pipefail

export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:${PATH:-}"

MAIN_REPO="${SMRAST_NIGHTLY_REPO:-/workspace/smrast_bucketA}"
WT_DIR="${SMRAST_NIGHTLY_WT:-/workspace/smrast_nightly_wt}"
LOG_DIR="${SMRAST_NIGHTLY_LOGS:-/workspace/smrast_nightly_logs}"
CACHE_DIR="${SMRAST_NIGHTLY_CACHE:-/workspace/smrast_nightly_cache}"
LOCK_FILE="${SMRAST_NIGHTLY_LOCK:-/tmp/smrast_gpu_nightly.lock}"
TARGET_REF="${SMRAST_NIGHTLY_REF:-origin/main}"
KEEP_DAYS="${SMRAST_NIGHTLY_KEEP_DAYS:-14}"
SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
fi

mkdir -p "$LOG_DIR" "$CACHE_DIR"
STAMP="$(date -u +%Y-%m-%d_%H%M%SZ)"
LOG_FILE="$LOG_DIR/nightly_${STAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[nightly] SKIP: another nightly run holds $LOCK_FILE"
    exit 0
fi

# Pick an idle GPU (prefer GPU 0, which matches bench/baselines.json UUID a99e2bfa...)
GPU_IDX=""
for idx in ${SMRAST_NIGHTLY_GPUS:-0 1}; do
    mem="$(nvidia-smi -i "$idx" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 999999)"
    if [[ "$mem" =~ ^[0-9]+$ && "$mem" -lt "${SMRAST_NIGHTLY_IDLE_MIB:-4096}" ]]; then
        GPU_IDX="$idx"
        break
    fi
done
if [[ -z "$GPU_IDX" ]]; then
    echo "[nightly] SKIP: no idle GPU (<${SMRAST_NIGHTLY_IDLE_MIB:-4096} MiB used)"
    exit 0
fi

if [[ "$TARGET_REF" == "origin/main" ]]; then
    echo "[nightly] Fetching origin/main in $MAIN_REPO..."
    git -C "$MAIN_REPO" fetch --quiet origin main
fi
COMMIT_SHA="$(git -C "$MAIN_REPO" rev-parse --verify "${TARGET_REF}^{commit}")"
echo "[nightly] stamp=$STAMP ref=$TARGET_REF sha=$COMMIT_SHA gpu=$GPU_IDX smoke=$SMOKE"

if [[ -d "$WT_DIR/.git" || -f "$WT_DIR/.git" ]]; then
    git -C "$WT_DIR" checkout --detach --force "$COMMIT_SHA"
    git -C "$WT_DIR" reset --hard "$COMMIT_SHA"
    git -C "$WT_DIR" clean -fdx -e build
else
    rm -rf "$WT_DIR"
    git -C "$MAIN_REPO" worktree add --detach --force "$WT_DIR" "$COMMIT_SHA"
fi

cd "$WT_DIR"
export SMRAST_SHADER_CACHE_DIR="$CACHE_DIR"
export __GL_SHADER_DISK_CACHE=1
export __GL_SHADER_DISK_CACHE_PATH="$CACHE_DIR/gl_cache"
export __GL_SHADER_DISK_CACHE_SIZE=$((8 * 1024 * 1024 * 1024))
export CUDA_CACHE_DISABLE=0
export CUDA_CACHE_PATH="$CACHE_DIR/cuda_cache"
export CUDA_CACHE_MAXSIZE=$((4 * 1024 * 1024 * 1024))
mkdir -p "$__GL_SHADER_DISK_CACHE_PATH" "$CUDA_CACHE_PATH"

FAILS=0
RESULTS=()
run_step() {
    local name="$1"; shift
    local t0 t1 rc=0
    t0="$(date +%s)"
    echo "=== [nightly] STEP: $name ==="
    "$@" || rc=$?
    t1="$(date +%s)"
    echo "=== [nightly] STEP $name rc=$rc ($((t1-t0))s) ==="
    RESULTS+=("\"$name\": {\"rc\": $rc, \"sec\": $((t1 - t0))}")
    if [[ "$rc" -ne 0 ]]; then
        FAILS=$((FAILS + 1))
    fi
}

check_build() {
    local blog="$WT_DIR/build/nightly_build.log"
    mkdir -p "$WT_DIR/build"
    make -j"$(nproc)" all build/test_unit >"$blog" 2>&1 || { tail -n 80 "$blog"; return 1; }
    local wc
    wc="$(grep -c 'warning:' "$blog" || true)"
    echo "[nightly] build warnings=$wc"
    if [[ "$wc" -ne 0 ]]; then
        grep 'warning:' "$blog" | head -n 40
        return 1
    fi
}

check_static() {
    local r1 r2 r3
    r1="$(grep -rnE 'std::regex|<regex>' src/ include/ | grep -vE ':[0-9]+:[[:space:]]*//' | wc -l || true)"
    r2="$(grep -rnE '\b78u\b' src/icd/ | wc -l || true)"
    r3="$(grep -rnE 'smrast_v1[23]' src/ include/ tools/ scripts/ tests/ | wc -l || true)"
    echo "[nightly] static std::regex=$r1 hardcode_78u=$r2 legacy_v13=$r3"
    [[ "$r1" -eq 0 && "$r2" -eq 0 && "$r3" -eq 0 ]]
    python3 scripts/check_env_manifest.py
}

check_shader_stats() {
    local tr="/workspace/smrast_prof_4gpu/traces/wuwa_solaris_world_tour"
    if [[ ! -d "$tr" ]]; then
        echo "[nightly] SKIP shader_stats (missing $tr)"
        return 0
    fi
    local sjson="$LOG_DIR/shader_stats_${STAMP}.json"
    local slog="$LOG_DIR/shader_stats_${STAMP}.txt"
    SMRAST_SHADER_DIR="$WT_DIR/build" SMRAST_PIPE_STATS=1 SMRAST_SHADER_STATS_JSON="$sjson" \
        SMRAST_RING_STRICT=1 SMRAST_STRICT_NO_DROP=1 \
        "$WT_DIR/build/smrast_replay" "$tr" --icd "$WT_DIR/build/libvulkan_smrast.so" \
        --gpu "$GPU_IDX" --render /tmp/smrast_nightly_stats_out --max-frames 185 --dump-from 185 \
        --mfr-json /tmp/smrast_nightly_stats_out/mfr.json >"$slog" 2>&1
    rm -rf /tmp/smrast_nightly_stats_out
    grep -E 'ShaderStats|reg=|lmem=|spill|dropped_draws|tcs_fail|TCS lowering' "$slog" | head -n 40 || true
}

check_baselines() {
    local tr_root="/workspace/smrast_prof_4gpu/traces"
    if [[ "$GPU_IDX" != "0" ]]; then
        echo "[nightly] SKIP baselines (baselines keyed to GPU 0, running on GPU $GPU_IDX)"
        return 0
    fi
    local icd_hw="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0"
    local icd_sw="$WT_DIR/build/libvulkan_smrast.so"
    local bfail=0
    local checked=0

    # 4-game cross-game regression matrix: WuWa + ACU + ACS + Mingmo (HW + SW)
    local specs=(
        "wuwa_solaris_world_tour|180-205|hw|wuwa_pure"
        "wuwa_solaris_world_tour|180-205|sw|wuwa_sw_pure"
        "acu_paris_1080p_tour|180-205|hw|acu_pure"
        "acu_paris_1080p_tour|180-205|sw|acu_sw_pure"
        "acs_kyoto_v41_uffd_120_trimmed|1660-1685|hw|acs_pure"
        "mingmo_world_trimmed|2110-2135|hw|mingmo_pure"
    )
    for spec in "${specs[@]}"; do
        IFS='|' read -r tname brange kind tag <<< "$spec"
        local tr="$tr_root/$tname"
        if [[ ! -d "$tr" ]]; then
            echo "[nightly] SKIP baseline $tag (missing $tr)"
            continue
        fi
        local icd="$icd_hw"
        if [[ "$kind" == "sw" ]]; then
            icd="$icd_sw"
        fi
        echo "[nightly] baseline-check $tag ($kind, $tname, $brange)"
        checked=$((checked + 1))
        SMRAST_SHADER_DIR="$WT_DIR/build" python3 -I tools/smrast_perf_bench.py \
            --mode baseline-check --baseline-file bench/baselines.json \
            --replay-bin build/smrast_replay --trace "$tr" \
            --icd "$icd" --gpu 0 --bench-range "$brange" --profile-tag "$tag" \
            --auto-rerun-on-burst 1 --max-regression-pct 8.0 || bfail=$((bfail + 1))
    done
    echo "[nightly] 4-game baselines checked=$checked fails=$bfail"
    [[ "$checked" -ge 4 && "$bfail" -eq 0 ]]
}

run_step "static" check_static
run_step "build" check_build
run_step "test-unit" make test-unit
run_step "test-replay-export" make test-replay-export
run_step "perf-bench-selftest" python3 -I -B tools/smrast_perf_bench.py --self-test
run_step "farm-selftest" python3 -I -B tools/smrast_farm_scheduler.py --self-test
run_step "4game-ab-selftest" python3 -I -B scripts/run_4game_ab_check.py --self-test
run_step "test-smcl-contract" make test-smcl-contract SMCL_CONTRACT_GPU="$GPU_IDX"
run_step "test-vvl" env VVL_GPU="$GPU_IDX" make test-vvl

check_real_trace_vvl() {
    local trace_dir="${SMRAST_NIGHTLY_TRACES_DIR:-/workspace/smrast_prof_4gpu/traces}/acu_paris_1080p_tour"
    [[ -d "$trace_dir" ]] || { echo "[nightly] SKIP real-trace VVL (missing $trace_dir)"; return 0; }
    local out_dir="$RUN_DIR/vvl_acu_real"
    mkdir -p "$out_dir"
    local log="$RUN_DIR/vvl_acu_real.log"
    local lpath="$HOME/.local/share/vulkan/explicit_layer.d:/usr/share/vulkan/explicit_layer.d:/etc/vulkan/explicit_layer.d"
    VK_ADD_LAYER_PATH="$lpath" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation         VK_ICD_FILENAMES="${VVL_NV_ICD_JSON:-/usr/share/vulkan/icd.d/nvidia_icd.json}"         timeout 180 ./build/smrast_replay "$trace_dir"         --icd "${VVL_LOADER_SO:-/usr/lib/x86_64-linux-gnu/libvulkan.so.1}" --gpu "$GPU_IDX"         --render "$out_dir" --max-frames 100 --dump-from 100 >"$log" 2>&1
    local errs
    errs="$(grep -c 'Validation Error' "$log" || true)"
    echo "[nightly] real-trace VVL (acu_paris_1080p_tour f1..100): validation_errors=$errs"
    [[ "$errs" -eq 0 ]]
}

if [[ "$SMOKE" -eq 0 ]]; then
    run_step "real-trace-vvl" check_real_trace_vvl
    run_step "test-replay-export-games" make test-replay-export-games REPLAY_EXPORT_GPU="$GPU_IDX"
    run_step "baseline-check" check_baselines
    run_step "shader-stats" check_shader_stats
fi

{
    echo "{"
    echo "  \"stamp\": \"$STAMP\","
    echo "  \"ref\": \"$TARGET_REF\","
    echo "  \"sha\": \"$COMMIT_SHA\","
    echo "  \"gpu\": $GPU_IDX,"
    echo "  \"smoke\": $SMOKE,"
    echo "  \"fails\": $FAILS,"
    echo "  \"log\": \"$LOG_FILE\","
    echo "  \"steps\": {$(IFS=,; echo "${RESULTS[*]}")}"
    echo "}"
} > "$LOG_DIR/latest_status.json"
ln -sfn "$LOG_FILE" "$LOG_DIR/latest.log"
find "$LOG_DIR" -type f \( -name 'nightly_*.log' -o -name 'shader_stats_*' \) -mtime +"$KEEP_DAYS" -delete 2>/dev/null || true

echo "[nightly] DONE fails=$FAILS sha=$COMMIT_SHA"
exit $((FAILS > 0 ? 1 : 0))

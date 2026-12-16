#!/usr/bin/env bash
# Fail-closed Vulkan Validation Layer gate (frontend + SMRAST backend + frozen SMCL contract trace).
set -euo pipefail

BUILD_DIR="${1:-build}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BDIR="$(cd "$REPO_ROOT/$BUILD_DIR" 2>/dev/null && pwd || (cd "$BUILD_DIR" && pwd))"
LOADER_SO="${VVL_LOADER_SO:-/usr/lib/x86_64-linux-gnu/libvulkan.so.1}"
NV_ICD_JSON="${VVL_NV_ICD_JSON:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
NV_ICD_SO="${VVL_NV_ICD_SO:-/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0}"
GPU_IDX="${VVL_GPU:-0}"
SKIP_HW="${VVL_SKIP_HW:-0}"
FIXTURE="$REPO_ROOT/tests/fixtures/smcl_contract"

LAYER_PATHS=()
for d in "$HOME/.local/share/vulkan/explicit_layer.d" "/usr/share/vulkan/explicit_layer.d" "/etc/vulkan/explicit_layer.d"; do
    [[ -d "$d" ]] && LAYER_PATHS+=("$d")
done
if [[ -n "${VK_ADD_LAYER_PATH:-}" ]]; then
    LAYER_PATHS=("$VK_ADD_LAYER_PATH" "${LAYER_PATHS[@]}")
fi
export VK_ADD_LAYER_PATH="$(IFS=:; echo "${LAYER_PATHS[*]}")"

FOUND_VVL=0
for d in "${LAYER_PATHS[@]}"; do
    if [[ -f "$d/VkLayer_khronos_validation.json" ]]; then
        FOUND_VVL=1
        break
    fi
done
if [[ "$FOUND_VVL" -eq 0 ]]; then
    echo "[test-vvl] ERROR: VK_LAYER_KHRONOS_validation manifest not found in VK_ADD_LAYER_PATH=$VK_ADD_LAYER_PATH" >&2
    echo "[test-vvl] Install vulkan-validationlayers or extract VkLayer_khronos_validation.{so,json} into ~/.local/." >&2
    exit 2
fi
if [[ ! -f "$LOADER_SO" ]]; then
    echo "[test-vvl] ERROR: Vulkan loader not found: $LOADER_SO (set VVL_LOADER_SO)" >&2
    exit 2
fi

TMPDIR_VVL="$(mktemp -d /tmp/smrast_vvl_XXXXXX)"
trap 'rm -rf "$TMPDIR_VVL"' EXIT

SM_ICD_JSON="$TMPDIR_VVL/smrast_icd.json"
cat > "$SM_ICD_JSON" <<JSON
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "$BDIR/libvulkan_smrast.so",
    "api_version": "1.3.275"
  }
}
JSON

export SMRAST_SHADER_DIR="$BDIR"
export SMRAST_RING_STRICT=1
export SMRAST_STRICT_NO_DROP=1
export SMRAST_SHADER_CACHE_DIR="$TMPDIR_VVL/cache"
export SMRAST_NO_MICROPROBE_CACHE=1

FAILS=0
run_case() {
    local name="$1"; shift
    local log="$TMPDIR_VVL/${name}.log"
    local rc=0
    VK_LOADER_DEBUG=layer VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation timeout 180 "$@" >"$log" 2>&1 || rc=$?
    local loaded errs
    loaded="$(grep -c 'Insert instance layer "VK_LAYER_KHRONOS_validation"' "$log" || true)"
    errs="$(grep -c 'Validation Error' "$log" || true)"
    if [[ "$rc" -ne 0 || "$loaded" -eq 0 || "$errs" -ne 0 ]]; then
        echo "[test-vvl] FAIL $name: rc=$rc vvl_loaded=$loaded validation_errors=$errs"
        grep -E 'Validation Error|ERROR:|ABORTING|FAIL' "$log" | head -n 30 || true
        FAILS=$((FAILS + 1))
    else
        echo "[test-vvl] PASS $name: rc=0 vvl_loaded=$loaded validation_errors=0"
    fi
}

if [[ "$SKIP_HW" != "1" ]]; then
    run_case "lossless_diff_hw" env VK_ICD_FILENAMES="$NV_ICD_JSON" "$BDIR/test_lossless_diff"
    run_case "conformance_sw_backend" env VK_ICD_FILENAMES="$NV_ICD_JSON" SMRAST_BACKEND_ICD="$LOADER_SO" \
        "$BDIR/test_hw_vs_sw_conformance" --hw-icd "$NV_ICD_SO" --sw-icd "$BDIR/libvulkan_smrast.so" --gpu "$GPU_IDX"
    run_case "smcl_contract_hw" env VK_ICD_FILENAMES="$NV_ICD_JSON" \
        "$BDIR/smrast_replay" "$FIXTURE" --icd "$LOADER_SO" --gpu "$GPU_IDX" \
        --render "$TMPDIR_VVL/c_hw" --max-frames 2 --dump-from 1
fi

run_case "lossless_diff_sw_frontend" env VK_ICD_FILENAMES="$SM_ICD_JSON" SMRAST_ENABLE=1 "$BDIR/test_lossless_diff"
run_case "smcl_contract_sw_backend" env VK_ICD_FILENAMES="$NV_ICD_JSON" SMRAST_BACKEND_ICD="$LOADER_SO" \
    "$BDIR/smrast_replay" "$FIXTURE" --icd "$BDIR/libvulkan_smrast.so" --gpu "$GPU_IDX" \
    --render "$TMPDIR_VVL/c_sw" --max-frames 2 --dump-from 1

if [[ "$FAILS" -ne 0 ]]; then
    echo "[test-vvl] SUMMARY: FAIL ($FAILS case(s) failed)"
    exit 1
fi
echo "[test-vvl] SUMMARY: PASS (0 validation errors)"

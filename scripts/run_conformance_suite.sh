#!/usr/bin/env bash
# run_conformance_suite.sh — Reproducible Regression, Differential & Portability Test Suite
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
ICD_JSON="/tmp/smrast_suite_icd.json"

cat > "${ICD_JSON}" <<EOF
{"file_format_version":"1.0.0","ICD":{"library_path":"${BUILD_DIR}/libvulkan_smrast.so","api_version":"1.3.275"}}
EOF

export VK_ICD_FILENAMES="${ICD_JSON}"
export SMRAST_SHADER_DIR="${BUILD_DIR}"

PASS_CNT=0
FAIL_CNT=0
REPORT=""

run_case() {
    local name="$1"
    shift
    if "$@" > /tmp/smrast_case.log 2>&1; then
        PASS_CNT=$((PASS_CNT + 1))
        REPORT="${REPORT}\n| ${name} | PASS |"
        echo "[PASS] ${name}"
    else
        FAIL_CNT=$((FAIL_CNT + 1))
        REPORT="${REPORT}\n| ${name} | FAIL |"
        echo "[FAIL] ${name}"
        tail -n 20 /tmp/smrast_case.log
    fi
}

echo "=== 1. Feature & Regression Tests (v0.4 .. v1.7 + Audit Hardening) ==="
for t in test_v04_features test_v05_features test_v06_features test_v07_features \
         test_v08_features test_v09_features test_v10_features test_v11_features \
         test_v12_features test_v13_features test_v14_features \
         test_v14_correctness_and_portability test_v15_features test_v16_features \
         test_vk13_game_features test_hopper_cuda test_audit_hardening; do
    if [ -x "${BUILD_DIR}/${t}" ]; then
        run_case "${t}" "${BUILD_DIR}/${t}"
    fi
done
if [ -x "${BUILD_DIR}/test_audit_hardening" ]; then
    run_case "test_audit_hardening_nohopper" env SMRAST_HOPPER_PTX=0 "${BUILD_DIR}/test_audit_hardening"
fi

echo ""
echo "=== 2. Differential Testing (Reference vs Auto vs Optimized vs Generic Profile & v1.6/v1.7 Hopper PTX) ==="
SMRAST_RASTER_PATH=reference SMRAST_DEBUG_DISPATCH=1 "${BUILD_DIR}/test_v14_correctness_and_portability" --dump /tmp/sm_diff_ref.raw
SMRAST_RASTER_PATH=auto      SMRAST_DEBUG_DISPATCH=1 "${BUILD_DIR}/test_v14_correctness_and_portability" --dump /tmp/sm_diff_auto.raw
SMRAST_RASTER_PATH=optimized SMRAST_DEBUG_DISPATCH=1 "${BUILD_DIR}/test_v14_correctness_and_portability" --dump /tmp/sm_diff_opt.raw
SMRAST_HOPPER_PTX=0          SMRAST_DEBUG_DISPATCH=1 "${BUILD_DIR}/test_v14_correctness_and_portability" --dump /tmp/sm_diff_nohopper.raw
SMRAST_PROFILE=generic SMRAST_DISABLE_BINDLESS=1 SMRAST_DEBUG_CAPS=1 "${BUILD_DIR}/test_v14_correctness_and_portability" --dump /tmp/sm_diff_generic.raw
SMRAST_RASTER_PATH=reference "${BUILD_DIR}/test_v16_features" --dump /tmp/sm_v16_ref.raw
SMRAST_RASTER_PATH=auto      "${BUILD_DIR}/test_v16_features" --dump /tmp/sm_v16_auto.raw
SMRAST_HOPPER_PTX=0          "${BUILD_DIR}/test_v16_features" --dump /tmp/sm_v16_nohopper.raw
SMRAST_NO_QUAD_INLINE=1 SMRAST_NO_DIRECT_DEPTH=1 SMRAST_NO_FINE_STENCIL=1 SMRAST_NO_VS_SORT=1 "${BUILD_DIR}/test_v16_features" --dump /tmp/sm_v16_nofp.raw

python3 - << 'PY'
import sys

def diff_raw(a_path, b_path, label):
    a = open(a_path, "rb").read()
    b = open(b_path, "rb").read()
    assert len(a) == len(b), f"{label}: size mismatch {len(a)} vs {len(b)}"
    max_d = 0
    diff_px = 0
    for i in range(0, len(a), 4):
        d = max(abs(a[i+c] - b[i+c]) for c in range(4))
        if d > 0:
            diff_px += 1
            if d > max_d:
                max_d = d
    status = "PASS" if max_d == 0 else "FAIL"
    print(f"[{status}] Differential {label}: diff_pixels={diff_px}/{len(a)//4}, max_channel_diff={max_d}")
    if max_d != 0:
        sys.exit(1)

diff_raw("/tmp/sm_diff_ref.raw",  "/tmp/sm_diff_auto.raw",     "Reference vs Auto")
diff_raw("/tmp/sm_diff_ref.raw",  "/tmp/sm_diff_opt.raw",      "Reference vs Optimized")
diff_raw("/tmp/sm_diff_ref.raw",  "/tmp/sm_diff_nohopper.raw", "Reference vs Vulkan-Compute (No-Hopper)")
diff_raw("/tmp/sm_diff_auto.raw", "/tmp/sm_diff_nohopper.raw", "Hopper-PTX vs Vulkan-Compute")
diff_raw("/tmp/sm_diff_ref.raw",  "/tmp/sm_diff_generic.raw",  "Reference vs Generic-NoBindless Profile")
diff_raw("/tmp/sm_v16_ref.raw",   "/tmp/sm_v16_auto.raw",      "v1.6+v1.7 Reference vs Auto")
diff_raw("/tmp/sm_v16_auto.raw",  "/tmp/sm_v16_nohopper.raw",  "v1.6+v1.7 Hopper-PTX vs Vulkan-Compute")
diff_raw("/tmp/sm_v16_ref.raw",   "/tmp/sm_v16_nofp.raw",      "v1.6+v1.7 Reference vs No-FastPaths")
PY
PASS_CNT=$((PASS_CNT + 8))
REPORT="${REPORT}\n| diff_reference_vs_auto | PASS |"
REPORT="${REPORT}\n| diff_reference_vs_optimized | PASS |"
REPORT="${REPORT}\n| diff_reference_vs_nohopper | PASS |"
REPORT="${REPORT}\n| diff_hopper_vs_nohopper | PASS |"
REPORT="${REPORT}\n| diff_reference_vs_generic_profile | PASS |"
REPORT="${REPORT}\n| diff_v16_reference_vs_auto | PASS |"
REPORT="${REPORT}\n| diff_v16_hopper_vs_nohopper | PASS |"
REPORT="${REPORT}\n| diff_v16_reference_vs_nofastpaths | PASS |"

echo ""
echo "=== 3. Performance Benchmark (1080p ~1M Tris PBR) ==="
"${BUILD_DIR}/smrast_stress_bench" | grep "RESULT |" || true

echo ""
echo "=== Conformance Summary ==="
printf "| Test Case | Status |\n| :--- | :--- |%b\n" "${REPORT}"
echo "Total: ${PASS_CNT} passed, ${FAIL_CNT} failed."
[ "${FAIL_CNT}" -eq 0 ]

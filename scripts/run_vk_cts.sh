#!/usr/bin/env bash
# run_vk_cts.sh — Run Khronos official VK-GL-CTS (deqp-vk) modules against SmRast-VK
# Produces structured per-module statistics, failure samples, and a Markdown Conformance Dashboard.
#
# Usage:
#   bash scripts/run_vk_cts.sh <DEQP_VK_DIR> [OUT_MD] [CTS_TAG]
# Example:
#   bash scripts/run_vk_cts.sh /workspace/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
DEQP_DIR="${1:-/workspace/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan}"
OUT_MD="${2:-${ROOT_DIR}/docs/CTS_DASHBOARD.md}"
CTS_TAG="${3:-vulkan-cts-1.3.9.2}"
TIMEOUT_SEC="${CTS_MODULE_TIMEOUT:-120}"

DEQP_BIN="${DEQP_DIR}/deqp-vk"
if [ ! -x "${DEQP_BIN}" ]; then
    echo "ERROR: deqp-vk not found at ${DEQP_BIN}. Run scripts/setup_vk_cts.sh first." >&2
    exit 1
fi

ICD_JSON="/tmp/smrast_cts_icd.json"
cat > "${ICD_JSON}" <<EOF
{"file_format_version":"1.0.0","ICD":{"library_path":"${BUILD_DIR}/libvulkan_smrast.so","api_version":"1.3.275"}}
EOF

export VK_ICD_FILENAMES="${ICD_JSON}"
export SMRAST_SHADER_DIR="${BUILD_DIR}"
export SMRAST_RASTER_PATH="${SMRAST_RASTER_PATH:-auto}"

mkdir -p "$(dirname "${OUT_MD}")" /tmp/smrast_cts_logs

COMMIT_SHA="${SMRAST_COMMIT_SHA:-$(git -C "${ROOT_DIR}" rev-parse --short HEAD 2>/dev/null || echo 'unknown')}"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'Unknown GPU')"
DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo 'Unknown')"
RUN_DATE="$(date -u '+%Y-%m-%d %H:%M UTC')"

python3 - "${DEQP_DIR}" "${OUT_MD}" "${CTS_TAG}" "${COMMIT_SHA}" "${GPU_NAME}" "${DRIVER_VER}" "${RUN_DATE}" "${TIMEOUT_SEC}" << 'PY'
import os, re, subprocess, sys, time

deqp_dir, out_md, cts_tag, commit_sha, gpu_name, driver_ver, run_date, timeout_s = sys.argv[1:9]
timeout_s = int(timeout_s)
deqp_bin = os.path.join(deqp_dir, "deqp-vk")

# Curated core Vulkan 1.3 CTS baseline slices covering API, Pipeline, Draw, Rasterization,
# Shader Execution, Synchronization, and RenderPass (fast, deterministic, reproducible).
MODULES = [
    ("API Info (Core & Ext)",      "dEQP-VK.api.info.extension_core_versions.*"),
    ("API Device Features2",       "dEQP-VK.api.info.get_physical_device_properties2.features.core"),
    ("API Buffer Creation",        "dEQP-VK.api.buffer.basic.*"),
    ("API Command Buffers",        "dEQP-VK.api.command_buffers.allocate_*"),
    ("API Copy & Blit (Buffer)",   "dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.*"),
    ("Draw (Simple & Instanced)",  "dEQP-VK.draw.renderpass.simple_draw.*"),
    ("Rasterization (Points)",     "dEQP-VK.rasterization.primitives.stride_zero.*"),
    ("Rasterization (Culling)",    "dEQP-VK.rasterization.culling.*"),
    ("Pipeline (Blend RGBA8)",     "dEQP-VK.pipeline.monolithic.blend.format.r8g8b8a8_unorm.states.color_1mca_1mca_*"),
    ("Pipeline (Depth Triangles)", "dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat.compare_ops.triangle_list_always_*"),
    ("Pipeline (Depth All)",       "dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat.compare_ops.*"),
    ("Pipeline (Stencil D24S8)",   "dEQP-VK.pipeline.monolithic.stencil.format.d24_unorm_s8_uint.states.fail_decc.pass_decc.dfail_decc.*"),
    ("Shader Execution (GLSL)",    "dEQP-VK.glsl.operator.binary_operator.add.mediump_float*"),
    ("Synchronization (Fences)",   "dEQP-VK.synchronization.smoke.fences*"),
    ("Synchronization (Barriers)", "dEQP-VK.synchronization.op.single_queue.binary_semaphore.write_clear_color_image_read_copy_image_to_buffer*"),
    ("Compute Shaders (Basic)",    "dEQP-VK.compute.pipeline.basic.empty_shader*"),
]

results = []
known_failures = []

for label, pattern in MODULES:
    safe = re.sub(r'[^a-zA-Z0-9_.-]+', '_', label)
    qpa = f"/tmp/smrast_cts_logs/{safe}.qpa"
    if os.path.exists(qpa):
        os.remove(qpa)
    cmd = [
        deqp_bin,
        f"--deqp-case={pattern}",
        f"--deqp-log-filename={qpa}",
        "--deqp-log-images=disable",
        "--deqp-log-shader-sources=disable",
        "--deqp-surface-type=fbo",
        "--deqp-visibility=hidden",
    ]
    t0 = time.time()
    crashed = False
    timed_out = False
    rc = 0
    stdout = ""
    try:
        p = subprocess.run(cmd, cwd=deqp_dir, capture_output=True, text=True, timeout=timeout_s)
        rc = p.returncode
        stdout = p.stdout + "\n" + p.stderr
        if rc < 0 or rc >= 128:
            crashed = True
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc = -9
        stdout = (e.stdout.decode(errors="ignore") if isinstance(e.stdout, bytes) else (e.stdout or ""))
    dt = time.time() - t0

    # Parse QPA or stdout summary
    passed = failed = not_supp = qual_warn = total = 0
    fail_cases = []
    if os.path.exists(qpa):
        cur_case = None
        with open(qpa, "r", errors="ignore") as f:
            for line in f:
                if line.startswith("#beginTestCaseResult "):
                    cur_case = line.split(" ", 1)[1].strip()
                elif line.startswith(' <Result StatusCode="'):
                    m = re.search(r'StatusCode="([^"]+)"', line)
                    if m:
                        st = m.group(1)
                        total += 1
                        if st == "Pass":
                            passed += 1
                        elif st == "NotSupported":
                            not_supp += 1
                        elif st in ("QualityWarning", "CompatibilityWarning"):
                            qual_warn += 1
                            passed += 1
                        else:
                            failed += 1
                            if cur_case and len(fail_cases) < 5:
                                fail_cases.append((cur_case, st))
    if total == 0:
        # Fallback to stdout totals
        m_p = re.search(r'Passed:\s+(\d+)/(\d+)', stdout)
        m_f = re.search(r'Failed:\s+(\d+)/(\d+)', stdout)
        m_n = re.search(r'Not supported:\s+(\d+)/(\d+)', stdout)
        if m_p:
            passed = int(m_p.group(1))
            total = int(m_p.group(2))
        if m_f:
            failed = int(m_f.group(1))
        if m_n:
            not_supp = int(m_n.group(1))

    crash_cnt = 1 if (crashed or timed_out) else 0
    note = ""
    if timed_out:
        note = f"TIMEOUT ({timeout_s}s)"
    elif crashed:
        note = f"CRASH (rc={rc})"
    elif total == 0:
        note = "0 matched (check pattern)"

    results.append({
        "label": label,
        "pattern": pattern,
        "total": total,
        "passed": passed,
        "failed": failed,
        "not_supp": not_supp,
        "crash": crash_cnt,
        "time": dt,
        "note": note,
    })
    for c_name, st in fail_cases:
        known_failures.append((label, c_name, st))
    if crash_cnt:
        known_failures.append((label, pattern, note))

    print(f"[CTS] {label:<28} | total={total:4d} pass={passed:4d} fail={failed:4d} n/s={not_supp:4d} crash={crash_cnt} ({dt:.1f}s) {note}", flush=True)

tot_all = sum(r["total"] for r in results)
tot_pass = sum(r["passed"] for r in results)
tot_fail = sum(r["failed"] for r in results)
tot_ns = sum(r["not_supp"] for r in results)
tot_crash = sum(r["crash"] for r in results)
eff_den = tot_pass + tot_fail
pass_rate = (100.0 * tot_pass / eff_den) if eff_den > 0 else 0.0

lines = [
    "# Khronos VK-GL-CTS Conformance Baseline Dashboard",
    "",
    "> **Status**: Uncertified developer baseline run using official Khronos `VK-GL-CTS` (`deqp-vk`). Passing a subset of CTS cases does **not** constitute official Khronos Vulkan Conformance certification.",
    "",
    "## Environment Metadata",
    "",
    "| Field | Value |",
    "| :--- | :--- |",
    f"| **CTS Version** | `{cts_tag}` (official Khronos `VK-GL-CTS`) |",
    f"| **SmRast-VK Commit** | `{commit_sha}` |",
    f"| **GPU** | `{gpu_name}` |",
    f"| **NVIDIA Driver** | `{driver_ver}` |",
    f"| **Raster Path Mode** | `{os.environ.get('SMRAST_RASTER_PATH', 'auto')}` |",
    f"| **Run Date** | `{run_date}` |",
    "",
    "## Module Baseline Summary",
    "",
    f"**Aggregate**: `{tot_pass}` Passed · `{tot_fail}` Failed · `{tot_ns}` NotSupported · `{tot_crash}` Crashes/Timeouts · **Pass Rate (excl. NotSupported): {pass_rate:.1f}%**",
    "",
    "| Module | CTS Pattern | Total | Pass | Fail | NotSupported | Crash/Timeout | Time | Notes |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
]

for r in results:
    lines.append(
        f"| {r['label']} | `{r['pattern']}` | {r['total']} | {r['passed']} | {r['failed']} | {r['not_supp']} | {r['crash']} | {r['time']:.1f}s | {r['note']} |"
    )

lines += [
    "",
    "## Known Failures & Diagnostics",
    "",
]
if known_failures:
    lines += [
        "| Module | Case / Pattern | Status |",
        "| :--- | :--- | :--- |",
    ]
    for mod, cname, st in known_failures[:40]:
        lines.append(f"| {mod} | `{cname}` | `{st}` |")
else:
    lines.append("No failures or crashes observed in the baseline slices.")

lines += [
    "",
    "## Reproducing This Dashboard",
    "",
    "```bash",
    f"bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts {cts_tag}",
    f"bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md {cts_tag}",
    "```",
    "",
]

with open(out_md, "w") as f:
    f.write("\n".join(lines))

print(f"\n[CTS] Wrote dashboard to {out_md} (Pass={tot_pass}, Fail={tot_fail}, NotSupp={tot_ns}, Crash={tot_crash}, Rate={pass_rate:.1f}%)")
PY

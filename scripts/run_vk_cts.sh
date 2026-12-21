#!/usr/bin/env bash
# run_vk_cts.sh — Run Khronos official VK-GL-CTS (deqp-vk) modules against SmRast-VK
# Produces structured per-module statistics, failure samples, and a Markdown Conformance Dashboard.
#
# Usage:
#   bash scripts/run_vk_cts.sh [--quick] <DEQP_VK_DIR> [OUT_MD] [CTS_TAG]
# Example:
#   bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md vulkan-cts-1.3.9.2
set -euo pipefail

SUITE_MODE="extended"
if [ "${1:-}" = "--quick" ]; then
    SUITE_MODE="quick"
    shift
fi

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
DEQP_DIR="${1:-/tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan}"
OUT_MD="${2:-${ROOT_DIR}/docs/CTS_DASHBOARD.md}"
CTS_TAG="${3:-vulkan-cts-1.3.9.2}"
TIMEOUT_SEC="${CTS_MODULE_TIMEOUT:-300}"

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
if [ -n "${SMRAST_CTS_GPU_NAME:-}" ]; then
    GPU_NAME="${SMRAST_CTS_GPU_NAME}"
elif [ -n "${SMRAST_GPU_INDEX:-}" ]; then
    GPU_NAME="$(nvidia-smi -i "${SMRAST_GPU_INDEX}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'Unknown GPU')"
else
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'Unknown GPU')"
fi
DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo 'Unknown')"
RUN_DATE="$(date -u '+%Y-%m-%d %H:%M UTC')"

python3 - "${DEQP_DIR}" "${OUT_MD}" "${CTS_TAG}" "${COMMIT_SHA}" "${GPU_NAME}" "${DRIVER_VER}" "${RUN_DATE}" "${TIMEOUT_SEC}" "${SUITE_MODE}" << 'PY'
import os, re, subprocess, sys, time

deqp_dir, out_md, cts_tag, commit_sha, gpu_name, driver_ver, run_date, timeout_s, suite_mode = sys.argv[1:10]
timeout_s = int(timeout_s)
deqp_bin = os.path.join(deqp_dir, "deqp-vk")

QUICK_MODULES = [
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

# Comprehensive Core Vulkan 1.3 Graphics & Compute Suite (~16,400+ official cases across 36 modules),
# transparently covering both 100%-passing subsystems and known partial-pass areas.
EXTENDED_MODULES = [
    ("API Info (Core & Ext)",             "dEQP-VK.api.info.extension_core_versions.*"),
    ("API Device Features2 (All)",        "dEQP-VK.api.info.get_physical_device_properties2.features.*"),
    ("API Buffer Creation",               "dEQP-VK.api.buffer.basic.*"),
    ("API Command Buffers",               "dEQP-VK.api.command_buffers.allocate_*"),
    ("API Copy & Blit (Buffer)",          "dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.*"),
    ("Draw (Simple & Instanced)",         "dEQP-VK.draw.renderpass.simple_draw.*"),
    ("Draw (Indirect Draw All)",          "dEQP-VK.draw.renderpass.indirect_draw.*"),
    ("Draw (Dynamic Rendering Simple)",   "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.simple_draw.*"),
    ("Dynamic Rendering (Basic+Resume)",  "dEQP-VK.dynamic_rendering.primary_cmd_buff.basic.*"),
    ("RenderPass (RGBA8 Subpasses)",      "dEQP-VK.renderpass.dedicated_allocation.formats.r8g8b8a8_unorm.*"),
    ("RenderPass (Load/Store Op None)",   "dEQP-VK.renderpass.suballocation.load_store_op_none.*"),
    ("Pipeline (Vertex Input All Single)","dEQP-VK.pipeline.monolithic.vertex_input.single_attribute.*"),
    ("Pipeline (Blend RGBA8 All)",        "dEQP-VK.pipeline.monolithic.blend.format.r8g8b8a8_unorm.states.*"),
    ("Pipeline (Blend RGBA16F All)",      "dEQP-VK.pipeline.monolithic.blend.format.r16g16b16a16_sfloat.states.*"),
    ("Pipeline (Blend Dual-Source RGBA8)","dEQP-VK.pipeline.monolithic.blend.dual_source.format.r8g8b8a8_unorm.*"),
    ("Pipeline (Depth D16_UNORM All)",    "dEQP-VK.pipeline.monolithic.depth.format.d16_unorm.compare_ops.*"),
    ("Pipeline (Depth D24S8 All)",        "dEQP-VK.pipeline.monolithic.depth.format.d24_unorm_s8_uint.compare_ops.*"),
    ("Pipeline (Depth D32_SFLOAT All)",   "dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat.compare_ops.*"),
    ("Pipeline (Depth D32FS8 All)",       "dEQP-VK.pipeline.monolithic.depth.format.d32_sfloat_s8_uint.compare_ops.*"),
    ("Pipeline (Stencil S8_UINT Full)",   "dEQP-VK.pipeline.monolithic.stencil.format.s8_uint.states.*"),
    ("Pipeline (Stencil D24S8 Full)",     "dEQP-VK.pipeline.monolithic.stencil.format.d24_unorm_s8_uint.states.*"),
    ("Pipeline (Stencil D32FS8 Full)",    "dEQP-VK.pipeline.monolithic.stencil.format.d32_sfloat_s8_uint.states.*"),
    ("Rasterization (Fill Rules)",        "dEQP-VK.rasterization.fill_rules.*"),
    ("Rasterization (Culling)",           "dEQP-VK.rasterization.culling.*"),
    ("Rasterization (Primitives)",        "dEQP-VK.rasterization.primitives.*"),
    ("Rasterization (Flatshading)",       "dEQP-VK.rasterization.flatshading.*"),
    ("Rasterization (Provoking Vertex)",  "dEQP-VK.rasterization.provoking_vertex.*"),
    ("Clipping (User Clip/Cull Dist)",    "dEQP-VK.clipping.user_defined.*"),
    ("Geometry Shaders (Basic)",          "dEQP-VK.geometry.basic.*"),
    ("Tessellation (Primitive Discard)",  "dEQP-VK.tessellation.primitive_discard.*"),
    ("GLSL (Binary Add Operators)",       "dEQP-VK.glsl.operator.binary_operator.add.*"),
    ("GLSL (Derivatives dFdx/dFdy/fw)",   "dEQP-VK.glsl.derivate.*.fbo_float.*"),
    ("Query Pool (Occlusion Basic)",      "dEQP-VK.query_pool.occlusion_query.basic_*"),
    ("Synchronization (Smoke+Barriers)",  "dEQP-VK.synchronization.smoke.*"),
    ("Synchronization (Sem+Copy)",        "dEQP-VK.synchronization.op.single_queue.binary_semaphore.write_clear_color_image_read_copy_image_to_buffer*"),
    ("Compute Shaders (Basic All)",       "dEQP-VK.compute.pipeline.basic.*"),
]

MODULES = QUICK_MODULES if suite_mode == "quick" else EXTENDED_MODULES

results = []
known_failures = []

for label, pattern in MODULES:
    safe = re.sub(r'[^a-zA-Z0-9_.-]+', '_', label)
    qpa = f"/tmp/smrast_cts_logs/{safe}.qpa"
    out_log = f"/tmp/smrast_cts_logs/{safe}.out"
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
    with open(out_log, "w") as lf:
        proc = subprocess.Popen(cmd, cwd=deqp_dir, stdout=lf, stderr=subprocess.STDOUT)
        next_hb = t0 + 20.0
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            now = time.time()
            if now - t0 > timeout_s:
                proc.kill()
                proc.wait()
                timed_out = True
                rc = -9
                break
            if now >= next_hb:
                print(f"[CTS]   ... running {label} ({now - t0:.0f}s elapsed)", flush=True)
                next_hb = now + 20.0
            time.sleep(0.25)
    dt = time.time() - t0
    if not timed_out and (rc < 0 or rc >= 128):
        crashed = True
    stdout = open(out_log, "r", errors="ignore").read() if os.path.exists(out_log) else ""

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
                            if cur_case and len(fail_cases) < 3:
                                fail_cases.append((cur_case, st))
    if total == 0:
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

    eff = passed + failed
    m_rate = f"{(100.0 * passed / eff):.1f}%" if eff > 0 else "N/A"
    results.append({
        "label": label,
        "pattern": pattern,
        "total": total,
        "passed": passed,
        "failed": failed,
        "not_supp": not_supp,
        "crash": crash_cnt,
        "rate": m_rate,
        "time": dt,
        "note": note,
    })
    for c_name, st in fail_cases:
        known_failures.append((label, c_name, st))
    if crash_cnt:
        known_failures.append((label, pattern, note))

    print(f"[CTS] {label:<34} | tot={total:5d} pass={passed:5d} fail={failed:4d} n/s={not_supp:3d} cr={crash_cnt} rate={m_rate:>6s} ({dt:.1f}s) {note}", flush=True)

tot_all = sum(r["total"] for r in results)
tot_pass = sum(r["passed"] for r in results)
tot_fail = sum(r["failed"] for r in results)
tot_ns = sum(r["not_supp"] for r in results)
tot_crash = sum(r["crash"] for r in results)
tot_time = sum(r["time"] for r in results)
eff_den = tot_pass + tot_fail
pass_rate = (100.0 * tot_pass / eff_den) if eff_den > 0 else 0.0

lines = [
    "# Khronos VK-GL-CTS Conformance Baseline Dashboard",
    "",
    "> **Status**: Uncertified developer baseline run using official Khronos `VK-GL-CTS` (`deqp-vk`). Passing a subset of CTS cases does **not** constitute official Khronos Vulkan Conformance certification. Both 100%-passing modules and known partial-pass subsystems are reported transparently below.",
    "",
    "## Environment Metadata",
    "",
    "| Field | Value |",
    "| :--- | :--- |",
    f"| **CTS Version** | `{cts_tag}` (official Khronos `VK-GL-CTS`) |",
    f"| **Suite Scope** | `{suite_mode}` ({len(results)} core modules, `{tot_all:,}` total cases, `{tot_time:.1f}s`) |",
    f"| **SmRast-VK Commit** | `{commit_sha}` |",
    f"| **GPU** | `{gpu_name}` |",
    f"| **NVIDIA Driver** | `{driver_ver}` |",
    f"| **Raster Path Mode** | `{os.environ.get('SMRAST_RASTER_PATH', 'auto')}` |",
    f"| **Run Date** | `{run_date}` |",
    "",
    "## Module Baseline Summary",
    "",
    f"**Aggregate**: `{tot_pass:,}` Passed · `{tot_fail:,}` Failed · `{tot_ns:,}` NotSupported · `{tot_crash}` Crashes/Timeouts · **Pass Rate (excl. NotSupported): {pass_rate:.2f}%**",
    "",
    "| Module | CTS Pattern | Total | Pass | Fail | NotSupported | Crash | Pass Rate | Time | Notes |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
]

for r in results:
    lines.append(
        f"| {r['label']} | `{r['pattern']}` | {r['total']} | {r['passed']} | {r['failed']} | {r['not_supp']} | {r['crash']} | {r['rate']} | {r['time']:.1f}s | {r['note']} |"
    )

lines += [
    "",
    "## Sampled Known Failures & Open Work Items",
    "",
    "Up to 3 representative failing cases per non-100% module are listed below for transparent engineering triage:",
    "",
]
if known_failures:
    lines += [
        "| Module | Representative Case / Pattern | Status |",
        "| :--- | :--- | :--- |",
    ]
    for mod, cname, st in known_failures[:60]:
        lines.append(f"| {mod} | `{cname}` | `{st}` |")
else:
    lines.append("No failures or crashes observed in the evaluated slices.")

lines += [
    "",
    "## Reproducing This Dashboard",
    "",
    "```bash",
    f"# 1. Build official Khronos VK-GL-CTS (headless Vulkan target)",
    f"bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts {cts_tag}",
    "",
    f"# 2. Run the full {len(results)}-module Core Graphics & Compute suite (or pass --quick for the 16-module smoke check)",
    f"bash scripts/run_vk_cts.sh /tmp/vk-gl-cts/build-vk/external/vulkancts/modules/vulkan docs/CTS_DASHBOARD.md {cts_tag}",
    "```",
    "",
]

with open(out_md, "w") as f:
    f.write("\n".join(lines))

print(f"\n[CTS] Wrote dashboard to {out_md} (Total={tot_all}, Pass={tot_pass}, Fail={tot_fail}, NotSupp={tot_ns}, Crash={tot_crash}, Rate={pass_rate:.2f}%)")
PY

#!/usr/bin/env python3
"""
4-Game Cross-Game Pareto A/B Regression Gate for SmRast-VK.
Prevents "optimize Game A, silently regress Game B/C/D" by running
interleaved before/after replay measurements across WuWa, ACU, ACS, and Mingmo
(using each build's own SW ICD when icd-kind=sw) and evaluating them via
tools/smrast_perf_bench.py --mode ab-check.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_TRACES_ROOT = "/workspace/smrast_prof_4gpu/traces"

FOUR_GAME_MATRIX = [
    {"id": "wuwa",   "trace": "wuwa_solaris_world_tour",        "range": "180-205",   "hw_tag": "wuwa_pure",   "sw_tag": "wuwa_sw_pure"},
    {"id": "acu",    "trace": "acu_paris_1080p_tour",           "range": "180-205",   "hw_tag": "acu_pure",    "sw_tag": "acu_sw_pure"},
    {"id": "acs",    "trace": "acs_kyoto_v41_uffd_120_trimmed", "range": "1660-1685", "hw_tag": "acs_pure",    "sw_tag": "acs_sw_pure"},
    {"id": "mingmo", "trace": "mingmo_world_trimmed",           "range": "2110-2135", "hw_tag": "mingmo_pure", "sw_tag": "mingmo_sw_pure"},
]


def resolve_sw_icd(replay_bin, explicit_icd):
    if explicit_icd:
        return explicit_icd
    cand = os.path.join(os.path.dirname(os.path.abspath(replay_bin)), "libvulkan_smrast.so")
    return cand if os.path.isfile(cand) else "build/libvulkan_smrast.so"


def build_ab_eval_command(perf_bench_py, pairs, min_target_gain_pct, max_companion_reg_pct,
                          max_gpu_active_reg_pct=None, json_out=None):
    """Build tools/smrast_perf_bench.py --mode ab-check command from (role, before_json, after_json) tuples."""
    cmd = [
        sys.executable, "-I", perf_bench_py,
        "--mode", "ab-check",
        "--min-target-gain-pct", str(min_target_gain_pct),
        "--max-companion-regression-pct", str(max_companion_reg_pct),
    ]
    if max_gpu_active_reg_pct is not None:
        cmd.extend(["--max-gpu-active-regression-pct", str(max_gpu_active_reg_pct)])
    for role, bef_p, aft_p in pairs:
        cmd.extend(["--ab-pair", f"{role}:{bef_p}:{aft_p}"])
    if json_out:
        cmd.extend(["--json-out", json_out])
    return cmd


def run_one_mfr(replay_bin, trace_dir, icd_path, gpu, bench_range, mfr_out,
                pcache_path, cache_dir, is_sw, timeout_s=300):
    env = os.environ.copy()
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        env["SMRAST_SHADER_CACHE_DIR"] = cache_dir
    if is_sw:
        env["SMRAST_GPU_TIMESTAMPS_SW"] = "1"
    end_f = bench_range.split("-")[-1]
    with tempfile.TemporaryDirectory(prefix="smrast_ab4_out_") as out_td:
        cmd = [
            replay_bin, trace_dir,
            "--icd", icd_path,
            "--gpu", str(gpu),
            "--render", out_td,
            "--dump-from", "99999999",
            "--bench-range", bench_range,
            "--max-frames", end_f,
            "--mfr-json", mfr_out,
        ]
        if pcache_path:
            os.makedirs(os.path.dirname(pcache_path), exist_ok=True)
            cmd.extend(["--pcache", pcache_path])
        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout_s)
        if r.returncode != 0 or not os.path.isfile(mfr_out):
            tail = "\n".join((r.stdout or "").splitlines()[-25:])
            raise RuntimeError(f"replay failed (rc={r.returncode}) for {trace_dir}:\n{tail}")
        return json.loads(Path(mfr_out).read_text(encoding="utf-8"))


def run_self_test():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    perf_bench_py = os.path.join(repo_root, "tools", "smrast_perf_bench.py")
    base_mfr = {
        "gpu": "UnitGPU", "device_uuid": "uuid-0", "driver_version": 1,
        "icd_kind": "sw", "median_ms": 15.0, "full_export_median_ms": 15.0,
        "p95_ms": 16.5, "gpu_wait_per_frame_ms": 13.0, "gpu_active_median_ms": 13.5,
        "rss_kib": 500000, "dropped_draws": 0, "tcs_fail_count": 0, "sub_fail": 0,
    }
    with tempfile.TemporaryDirectory() as td:
        pairs = []
        for g in FOUR_GAME_MATRIX:
            role = "target" if g["id"] == "acu" else "companion"
            bp = os.path.join(td, f"bef_{g['id']}.json")
            ap = os.path.join(td, f"aft_{g['id']}.json")
            Path(bp).write_text(json.dumps(base_mfr), encoding="utf-8")
            aft = dict(base_mfr)
            if role == "target":
                aft["median_ms"] = 13.5
                aft["full_export_median_ms"] = 13.5
                aft["gpu_active_median_ms"] = 12.2
            Path(ap).write_text(json.dumps(aft), encoding="utf-8")
            pairs.append((role, bp, ap))
        jout = os.path.join(td, "ab_eval.json")
        cmd = build_ab_eval_command(perf_bench_py, pairs, 5.0, 5.0, json_out=jout)
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert r.returncode == 0, f"ab-check self-test failed (rc={r.returncode}):\n{r.stdout}"
        rep = json.loads(Path(jout).read_text(encoding="utf-8"))
        assert rep["verdict"] == "PASS" and len(rep["pairs"]) == 4, f"Unexpected report: {rep}"
    print("[run_4game_ab_check] SELF-TEST PASS (4-game ab-check contract verified end-to-end)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="4-game cross-game Pareto A/B gate (WuWa, ACU, ACS, Mingmo)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--before-bin", default="")
    ap.add_argument("--after-bin", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--icd-kind", choices=["hw", "sw", "both"], default="hw")
    ap.add_argument("--hw-icd", default="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")
    ap.add_argument("--sw-icd", default="", help="Shared SW ICD fallback (if before/after SW ICDs not specified)")
    ap.add_argument("--before-sw-icd", default="", help="Before SW ICD .so (defaults to sibling of --before-bin)")
    ap.add_argument("--after-sw-icd", default="", help="After SW ICD .so (defaults to sibling of --after-bin)")
    ap.add_argument("--target", choices=["", "wuwa", "acu", "acs", "mingmo"], default="wuwa")
    ap.add_argument("--games", default="wuwa,acu,acs,mingmo", help="Comma-separated subset of games")
    ap.add_argument("--traces-root", default=DEFAULT_TRACES_ROOT)
    ap.add_argument("--extra-trace", action="append", default=[],
                    help="Additional role:id:trace_dir:range spec (e.g. target:acu_v42:/path:900-1020)")
    ap.add_argument("--cache-root", default="/tmp/smrast_ab4_cache")
    ap.add_argument("--cycles", type=int, default=1, help="Number of interleaved A,B,B,A measurement cycles")
    ap.add_argument("--min-target-gain-pct", type=float, default=-5.0)
    ap.add_argument("--max-companion-regression-pct", type=float, default=5.0)
    ap.add_argument("--max-gpu-active-regression-pct", type=float, default=None)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.before_bin or not args.after_bin:
        ap.error("--before-bin and --after-bin are required unless --self-test is set")

    games_subset = [x.strip() for x in args.games.split(",") if x.strip()]
    entries = []
    for g in FOUR_GAME_MATRIX:
        if g["id"] in games_subset:
            tp = os.path.join(args.traces_root, g["trace"])
            if not os.path.isdir(tp):
                print(f"[run_4game_ab_check] ERROR: missing trace directory: {tp}", file=sys.stderr)
                return 2
            role = "target" if g["id"] == args.target else "companion"
            entries.append((role, g["id"], tp, g["range"]))
    for spec in args.extra_trace:
        parts = spec.split(":", 3)
        if len(parts) != 4 or parts[0] not in ("target", "companion"):
            print(f"[run_4game_ab_check] ERROR: bad --extra-trace {spec!r}", file=sys.stderr)
            return 2
        if not os.path.isdir(parts[2]):
            print(f"[run_4game_ab_check] ERROR: missing extra trace {parts[2]}", file=sys.stderr)
            return 2
        entries.append((parts[0], parts[1], parts[2], parts[3]))
    entries.sort(key=lambda e: (0 if e[0] == "target" else 1, e[1]))

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    perf_bench_py = os.path.join(repo_root, "tools", "smrast_perf_bench.py")

    kinds = ["hw", "sw"] if args.icd_kind == "both" else [args.icd_kind]
    rc = 0
    for kind in kinds:
        is_sw = (kind == "sw")
        bef_icd = resolve_sw_icd(args.before_bin, args.before_sw_icd or args.sw_icd) if is_sw else args.hw_icd
        aft_icd = resolve_sw_icd(args.after_bin,  args.after_sw_icd  or args.sw_icd) if is_sw else args.hw_icd
        print(f"[run_4game_ab_check] Running {kind.upper()} Pareto gate (before_icd={bef_icd}, after_icd={aft_icd})...", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"smrast_ab4_{kind}_") as td:
            pairs = []
            for role, gid, tdir, brange in entries:
                bef_c = os.path.join(args.cache_root, kind, "before", gid)
                aft_c = os.path.join(args.cache_root, kind, "after",  gid)
                bef_pc = os.path.join(bef_c, f"{gid}.pcache")
                aft_pc = os.path.join(aft_c, f"{gid}.pcache")
                # Warmup both sides once if pcache does not yet exist
                if not os.path.isfile(bef_pc):
                    print(f"  [{gid}] warming BEFORE cache...", flush=True)
                    run_one_mfr(args.before_bin, tdir, bef_icd, args.gpu, brange,
                                os.path.join(td, f"warm_bef_{gid}.json"), bef_pc, bef_c, is_sw, timeout_s=args.timeout)
                if not os.path.isfile(aft_pc):
                    print(f"  [{gid}] warming AFTER cache...", flush=True)
                    run_one_mfr(args.after_bin, tdir, aft_icd, args.gpu, brange,
                                os.path.join(td, f"warm_aft_{gid}.json"), aft_pc, aft_c, is_sw, timeout_s=args.timeout)
                # Interleaved ABBA cycles; keep the cleanest (lowest median_ms) sample per side
                best_bef = None
                best_aft = None
                for c in range(max(1, args.cycles)):
                    for tag, rbin, icd, cdir, pc in [
                        ("bef", args.before_bin, bef_icd, bef_c, bef_pc),
                        ("aft", args.after_bin,  aft_icd, aft_c, aft_pc),
                        ("aft", args.after_bin,  aft_icd, aft_c, aft_pc),
                        ("bef", args.before_bin, bef_icd, bef_c, bef_pc),
                    ]:
                        out_j = os.path.join(td, f"{tag}_{gid}_c{c}_{id(tag)}.json")
                        m = run_one_mfr(rbin, tdir, icd, args.gpu, brange, out_j, pc, cdir, is_sw, timeout_s=args.timeout)
                        med = float(m.get("median_ms") or 1e18)
                        if tag == "bef":
                            if best_bef is None or med < best_bef[0]:
                                best_bef = (med, m)
                        else:
                            if best_aft is None or med < best_aft[0]:
                                best_aft = (med, m)
                bp = os.path.join(td, f"final_bef_{gid}.json")
                ap = os.path.join(td, f"final_aft_{gid}.json")
                Path(bp).write_text(json.dumps(best_bef[1], indent=2), encoding="utf-8")
                Path(ap).write_text(json.dumps(best_aft[1], indent=2), encoding="utf-8")
                pairs.append((role, bp, ap))
                print(f"  [{role}:{gid}] bef_med={best_bef[1].get('median_ms',0):.3f}ms (act={best_bef[1].get('gpu_active_median_ms',0):.3f}ms) -> aft_med={best_aft[1].get('median_ms',0):.3f}ms (act={best_aft[1].get('gpu_active_median_ms',0):.3f}ms)", flush=True)

            jout = ""
            if args.json_out:
                jout = args.json_out if len(kinds) == 1 else f"{args.json_out}.{kind}.json"
            cmd = build_ab_eval_command(
                perf_bench_py, pairs, args.min_target_gain_pct,
                args.max_companion_regression_pct, args.max_gpu_active_regression_pct,
                json_out=jout or None,
            )
            r = subprocess.run(cmd)
            if r.returncode != 0:
                rc = r.returncode
    return rc


if __name__ == "__main__":
    sys.exit(main())

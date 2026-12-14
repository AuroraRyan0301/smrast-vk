#!/usr/bin/env python3
"""
SmRast Industrial Performance Benchmark & Structural Regression Gate Harness
(astra63_perf_design.md Ch. 10-15)

Modes:
  --mode l1       Run L1 CPU microbenchmarks (build/test_perf) + zero-alloc gates
  --mode l3       Run single replay binary on a real trace & evaluate structural perf gates
  --mode compare  Interleaved A-B-B-A paired Before-vs-After GPU benchmark with
                  Paired Bootstrap 95% CI (PASS / FAIL / INCONCLUSIVE) + structural gates
  --self-test     Deterministic unit verification of bootstrap CI & fail-closed gates
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def paired_bootstrap_ratio_ci(
    before: List[float],
    after: List[float],
    n_boot: int = 4000,
    seed: int = 20261214,
) -> Dict[str, Any]:
    """
    Paired bootstrap over ratio = median(after) / median(before) (or paired frame ratios).
    ratio < 1.0 means AFTER is faster (lower ms); ratio > 1.0 means AFTER regressed.
    """
    n = min(len(before), len(after))
    if n == 0:
        return {
            "n": 0,
            "before_median": 0.0,
            "after_median": 0.0,
            "ratio_median": 0.0,
            "delta_pct": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "valid": False,
        }
    b = before[:n]
    a = after[:n]
    b_med = statistics.median(b)
    a_med = statistics.median(a)
    if b_med <= 0.0:
        return {
            "n": n,
            "before_median": b_med,
            "after_median": a_med,
            "ratio_median": 0.0,
            "delta_pct": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "valid": False,
        }
    rng = random.Random(seed)
    ratios: List[float] = []
    # Pairwise ratios preserve frame-by-frame / cycle-by-cycle correlation (ABBA)
    pair_ratios = [a[i] / b[i] for i in range(n) if b[i] > 0.0]
    m = len(pair_ratios)
    if m == 0:
        return {
            "n": 0,
            "before_median": b_med,
            "after_median": a_med,
            "ratio_median": 0.0,
            "delta_pct": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "valid": False,
        }
    for _ in range(n_boot):
        sample = [pair_ratios[rng.randrange(m)] for _ in range(m)]
        ratios.append(statistics.median(sample))
    ratios.sort()
    r_med = statistics.median(pair_ratios)
    lo = percentile(ratios, 0.025)
    hi = percentile(ratios, 0.975)
    return {
        "n": m,
        "before_median": b_med,
        "after_median": a_med,
        "ratio_median": r_med,
        "delta_pct": (r_med - 1.0) * 100.0,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "valid": True,
    }


def classify_perf_delta(
    ci: Dict[str, Any],
    max_regression_pct: float = 5.0,
    max_ci_halfwidth_pct: float = 6.0,
) -> str:
    """
    Three-state industrial perf verdict (astra63_perf_design.md Ch. 11):
      FAIL          if invalid OR CI lower bound exceeds regression budget (statistically proven slowdown)
      INCONCLUSIVE  if CI upper bound exceeds budget AND CI half-width is too noisy to tell
      PASS          if CI upper bound <= 1 + budget (statistically proven within budget)
    """
    if not ci.get("valid", False) or ci.get("n", 0) == 0:
        return "FAIL"
    budget = 1.0 + (max_regression_pct / 100.0)
    lo = float(ci["ci95_lo"])
    hi = float(ci["ci95_hi"])
    halfwidth_pct = ((hi - lo) * 0.5) * 100.0
    if lo > budget:
        return "FAIL"
    if hi <= budget:
        return "PASS"
    if halfwidth_pct > max_ci_halfwidth_pct:
        return "INCONCLUSIVE"
    # Tight CI straddling budget: fail closed if median itself exceeds budget
    return "FAIL" if float(ci["ratio_median"]) > budget else "PASS"


def check_exr_actual_compression(exr_dir: Path, expect_comp: int) -> Tuple[bool, str]:
    """Verify every *_bundle.exr in exr_dir has OpenEXR header compression == expect_comp (Gate S21)."""
    exrs = sorted(exr_dir.glob("*_bundle.exr"))
    if not exrs:
        return False, "no *_bundle.exr files emitted"
    for p in exrs:
        data = p.read_bytes()
        if len(data) < 32 or struct.unpack_from("<I", data, 0)[0] != 20000630:
            return False, f"{p.name}: bad EXR magic"
        # Scan multi-part headers for compression attribute
        off = 8
        parts = 0
        while off < len(data):
            if data[off] == 0:
                break
            part_comp = None
            while off < len(data) and data[off] != 0:
                end_n = data.find(b"\x00", off)
                if end_n < 0:
                    return False, f"{p.name}: truncated attr name"
                aname = data[off:end_n].decode("ascii", errors="replace")
                off = end_n + 1
                end_t = data.find(b"\x00", off)
                if end_t < 0:
                    return False, f"{p.name}: truncated attr type"
                off = end_t + 1
                if off + 4 > len(data):
                    return False, f"{p.name}: truncated attr size"
                asz = struct.unpack_from("<I", data, off)[0]
                off += 4
                if off + asz > len(data):
                    return False, f"{p.name}: truncated attr payload"
                if aname == "compression" and asz == 1:
                    part_comp = data[off]
                off += asz
            off += 1  # consume part header terminator
            parts += 1
            if part_comp is None or part_comp != expect_comp:
                return False, f"{p.name} part {parts}: actual compression={part_comp} != expected {expect_comp}"
        if parts == 0:
            return False, f"{p.name}: zero EXR parts"
    return True, f"verified {len(exrs)} EXR files (compression={expect_comp})"


def evaluate_structural_gates(
    mfr: Dict[str, Any],
    *,
    expect_tap_frames: int = 0,
    expect_exr_comp: Optional[int] = None,
    tap_dir: Optional[Path] = None,
    strict_steady_drains: bool = True,
) -> List[Dict[str, Any]]:
    """Evaluate Zero-Tolerance Structural Perf Gates (astra63_perf_design.md Ch. 13)."""
    gates: List[Dict[str, Any]] = []

    def add(gid: str, name: str, ok: bool, detail: str) -> None:
        gates.append({"id": gid, "name": name, "passed": bool(ok), "detail": detail})

    # S01: Non-empty benchmark samples (never silently pass on 0 samples)
    cnt = int(mfr.get("bench_count", 0))
    ft = mfr.get("frame_times_ms", [])
    add("S01", "non_empty_samples", cnt > 0 and len(ft) == cnt, f"bench_count={cnt} len(frame_times_ms)={len(ft)}")

    # S02: Zero decode errors & zero submit failures
    stats = mfr.get("stats", {})
    dec_err = int(stats.get("decode_errors", 0))
    sub_fail = int(stats.get("submit_fail", 0))
    add("S02", "zero_runtime_faults", dec_err == 0 and sub_fail == 0, f"decode_errors={dec_err} submit_fail={sub_fail}")

    # S03: Zero AsyncTapWriter errors
    writer = mfr.get("writer", {})
    w_err = int(writer.get("error_count", 0))
    add("S03", "zero_writer_errors", w_err == 0, f"writer.error_count={w_err}")

    # S04: Steady-state drain_all_gpu == 0 (when telemetry present and strict requested)
    drains = mfr.get("drains", {})
    if "steady_state" in drains and strict_steady_drains:
        sd = int(drains["steady_state"])
        add("S04", "zero_steady_state_drains", sd == 0, f"drains.steady_state={sd}")

    # S05-S07: Tap dual-slot concurrency gates (only when >= 4 Tap frames exported on MQ)
    tap = mfr.get("tap", {})
    if expect_tap_frames >= 4 and "slot0_submits" in tap:
        s0 = int(tap.get("slot0_submits", 0))
        s1 = int(tap.get("slot1_submits", 0))
        tot = s0 + s1
        bal = (min(s0, s1) / tot) if tot > 0 else 0.0
        alts = int(tap.get("slot_alternations", 0))
        alt_ratio = (alts / max(1, tot - 1)) if tot > 1 else 0.0
        max_pend = int(tap.get("max_pending_epochs", 0))
        imm = int(tap.get("immediate_harvests", 0))
        add("S05", "tap_dual_slot_balance", tot >= expect_tap_frames and bal >= 0.45,
            f"slot0={s0} slot1={s1} balance={bal:.3f}")
        add("S06", "tap_slot_alternation", alt_ratio >= 0.95,
            f"alternations={alts}/{max(1, tot - 1)} ({alt_ratio:.3f})")
        add("S07", "tap_async_overlap", max_pend >= 2 and imm == 0,
            f"max_pending_epochs={max_pend} immediate_harvests={imm}")

    # S08: EXR actual compression == requested compression (no silent libz fallback)
    if expect_exr_comp is not None and tap_dir is not None:
        ok, msg = check_exr_actual_compression(tap_dir, expect_exr_comp)
        add("S08", "exr_actual_compression", ok, msg)

    return gates


def run_replay_once(
    replay_bin: str,
    trace_dir: str,
    icd_path: str,
    gpu_index: int,
    bench_range: str,
    work_dir: Path,
    extra_args: List[str],
    clear_smrast_gpu_env: bool = False,
) -> Tuple[int, Dict[str, Any], float, str]:
    out_dir = work_dir / "render_out"
    tap_dir = work_dir / "tap_out"
    mfr_path = work_dir / "mfr.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    tap_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        replay_bin,
        trace_dir,
        "--render",
        str(out_dir),
        "--icd",
        icd_path,
        "--gpu",
        str(gpu_index),
        "--bench-range",
        bench_range,
        "--mfr-json",
        str(mfr_path),
    ]
    for a in extra_args:
        cmd.append(str(tap_dir) if a == "__TAP_DIR__" else a)

    env = os.environ.copy()
    if clear_smrast_gpu_env:
        env.pop("SMRAST_GPU_INDEX", None)

    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall_s = time.monotonic() - t0
    mfr: Dict[str, Any] = {}
    if mfr_path.exists():
        try:
            mfr = json.loads(mfr_path.read_text(encoding="utf-8"))
        except Exception as e:
            mfr = {"_parse_error": str(e)}
    return proc.returncode, mfr, wall_s, (proc.stdout + "\n" + proc.stderr)[-4000:]


def run_self_test() -> int:
    # 1. Identical distributions -> PASS
    b = [10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.0, 10.1]
    a_same = [10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.0, 10.1]
    ci_same = paired_bootstrap_ratio_ci(b, a_same)
    assert classify_perf_delta(ci_same, max_regression_pct=5.0) == "PASS", ci_same

    # 2. Clear 15% regression -> FAIL
    a_slow = [x * 1.15 for x in b]
    ci_slow = paired_bootstrap_ratio_ci(b, a_slow)
    assert classify_perf_delta(ci_slow, max_regression_pct=5.0) == "FAIL", ci_slow

    # 3. Clear 15% speedup -> PASS
    a_fast = [x * 0.85 for x in b]
    ci_fast = paired_bootstrap_ratio_ci(b, a_fast)
    assert classify_perf_delta(ci_fast, max_regression_pct=5.0) == "PASS", ci_fast

    # 4. Empty samples -> FAIL (fail-closed)
    ci_empty = paired_bootstrap_ratio_ci([], [])
    assert classify_perf_delta(ci_empty) == "FAIL", ci_empty

    # 5. Structural gates reject steady drains > 0 and slot starvation
    bad_mfr = {
        "bench_count": 8,
        "frame_times_ms": [10.0] * 8,
        "stats": {"decode_errors": 0, "submit_fail": 0},
        "writer": {"error_count": 0},
        "drains": {"steady_state": 3},
        "tap": {"slot0_submits": 8, "slot1_submits": 0, "slot_alternations": 0, "max_pending_epochs": 1, "immediate_harvests": 8},
    }
    gates = {g["id"]: g["passed"] for g in evaluate_structural_gates(bad_mfr, expect_tap_frames=8)}
    assert gates["S01"] is True
    assert gates["S04"] is False
    assert gates["S05"] is False
    assert gates["S06"] is False
    assert gates["S07"] is False
    print("[smrast_perf_bench --self-test] ALL PASSED (Paired Bootstrap CI + Fail-Closed Structural Gates)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SmRast Industrial Perf Benchmark & Gate Harness")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    ap.add_argument("--mode", choices=["l1", "l3", "compare"], default="l3")
    ap.add_argument("--test-perf-bin", default="./build/test_perf")
    ap.add_argument("--replay-bin", default="./build/smrast_replay")
    ap.add_argument("--before-bin", default="", help="Baseline binary for --mode compare (e.g. baseline-r3)")
    ap.add_argument("--after-bin", default="", help="Candidate binary for --mode compare (e.g. HEAD)")
    ap.add_argument("--trace", default="", help="Trace directory")
    ap.add_argument("--icd", default="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")
    ap.add_argument("--gpu", type=int, required=False, default=None, help="Explicit GPU index (required for l3/compare)")
    ap.add_argument("--bench-range", default="1460-1499")
    ap.add_argument("--cycles", type=int, default=1, help="Number of ABBA cycles (each cycle runs A,B,B,A)")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra arg for smrast_replay (use __TAP_DIR__ placeholder)")
    ap.add_argument("--expect-tap-frames", type=int, default=0)
    ap.add_argument("--expect-exr-comp", type=int, default=None)
    ap.add_argument("--max-regression-pct", type=float, default=5.0)
    ap.add_argument("--no-strict-steady-drains", action="store_true")
    ap.add_argument("--clear-smrast-gpu-env", action="store_true")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--md-out", default="")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.mode == "l1":
        with tempfile.TemporaryDirectory(prefix="smrast_l1_") as td:
            jpath = args.json_out or os.path.join(td, "l1.json")
            cmd = [args.test_perf_bin, "--json", jpath]
            if args.quick:
                cmd.append("--quick")
            proc = subprocess.run(cmd)
            return proc.returncode

    if args.gpu is None:
        print("ERROR: --gpu <idx> MUST be explicitly provided for l3/compare modes (never default to GPU 0!)", file=sys.stderr)
        return 2
    if not args.trace:
        print("ERROR: --trace <dir> is required for l3/compare modes", file=sys.stderr)
        return 2

    if args.mode == "l3":
        with tempfile.TemporaryDirectory(prefix="smrast_l3_") as td:
            wd = Path(td)
            rc, mfr, wall_s, log_tail = run_replay_once(
                args.replay_bin, args.trace, args.icd, args.gpu, args.bench_range, wd, args.extra_arg,
                clear_smrast_gpu_env=args.clear_smrast_gpu_env,
            )
            gates = evaluate_structural_gates(
                mfr,
                expect_tap_frames=args.expect_tap_frames,
                expect_exr_comp=args.expect_exr_comp,
                tap_dir=wd / "tap_out",
                strict_steady_drains=not args.no_strict_steady_drains,
            )
            gates_ok = all(g["passed"] for g in gates)
            verdict = "PASS" if (rc == 0 and gates_ok) else "FAIL"
            report = {
                "mode": "l3",
                "verdict": verdict,
                "rc": rc,
                "wall_s": round(wall_s, 3),
                "gpu": args.gpu,
                "trace": args.trace,
                "bench_range": args.bench_range,
                "mfr": mfr,
                "gates": gates,
            }
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[smrast_perf_bench l3] verdict={verdict} rc={rc} wall={wall_s:.2f}s avg={mfr.get('avg_ms', 0):.3f}ms full={mfr.get('full_export_avg_ms', 0):.3f}ms")
            for g in gates:
                print(f"  [{g['id']}] {'PASS' if g['passed'] else 'FAIL'} {g['name']}: {g['detail']}")
            if verdict != "PASS":
                print("--- replay log tail ---")
                print(log_tail)
            return 0 if verdict == "PASS" else 1

    # Compare mode: Interleaved A B B A cycles
    if not args.before_bin or not args.after_bin:
        print("ERROR: --before-bin and --after-bin are required for --mode compare", file=sys.stderr)
        return 2

    schedule = ["A", "B", "B", "A"] * max(1, args.cycles)
    before_runs: List[Dict[str, Any]] = []
    after_runs: List[Dict[str, Any]] = []
    after_gates_all: List[Dict[str, Any]] = []
    any_rc_fail = False

    with tempfile.TemporaryDirectory(prefix="smrast_cmp_") as td:
        for step_i, tag in enumerate(schedule):
            wd = Path(td) / f"step_{step_i:02d}_{tag}"
            wd.mkdir(parents=True, exist_ok=True)
            bin_path = args.before_bin if tag == "A" else args.after_bin
            rc, mfr, wall_s, log_tail = run_replay_once(
                bin_path, args.trace, args.icd, args.gpu, args.bench_range, wd, args.extra_arg,
                clear_smrast_gpu_env=args.clear_smrast_gpu_env,
            )
            if rc != 0:
                any_rc_fail = True
                print(f"[compare] ERROR step {step_i} ({tag}) rc={rc}\n{log_tail}", file=sys.stderr)
            rec = {"step": step_i, "tag": tag, "rc": rc, "wall_s": wall_s, "mfr": mfr}
            if tag == "A":
                before_runs.append(rec)
            else:
                after_runs.append(rec)
                if not after_gates_all:
                    after_gates_all = evaluate_structural_gates(
                        mfr,
                        expect_tap_frames=args.expect_tap_frames,
                        expect_exr_comp=args.expect_exr_comp,
                        tap_dir=wd / "tap_out",
                        strict_steady_drains=not args.no_strict_steady_drains,
                    )
            # Clean heavy render/tap payloads between runs to save disk
            shutil.rmtree(wd / "render_out", ignore_errors=True)
            shutil.rmtree(wd / "tap_out", ignore_errors=True)

    b_frames: List[float] = []
    a_frames: List[float] = []
    for r in before_runs:
        b_frames.extend([float(x) for x in r["mfr"].get("frame_times_ms", [])])
    for r in after_runs:
        a_frames.extend([float(x) for x in r["mfr"].get("frame_times_ms", [])])

    ci_pure = paired_bootstrap_ratio_ci(b_frames, a_frames)
    perf_verdict = classify_perf_delta(ci_pure, max_regression_pct=args.max_regression_pct)
    gates_ok = all(g["passed"] for g in after_gates_all)
    overall = "PASS" if (not any_rc_fail and gates_ok and perf_verdict == "PASS") else (
        "INCONCLUSIVE" if (not any_rc_fail and gates_ok and perf_verdict == "INCONCLUSIVE") else "FAIL"
    )

    b_avg = statistics.median([float(r["mfr"].get("avg_ms", 0.0)) for r in before_runs]) if before_runs else 0.0
    a_avg = statistics.median([float(r["mfr"].get("avg_ms", 0.0)) for r in after_runs]) if after_runs else 0.0
    a_full = statistics.median([float(r["mfr"].get("full_export_avg_ms", a_avg)) for r in after_runs]) if after_runs else 0.0
    b_wall = statistics.median([r["wall_s"] for r in before_runs]) if before_runs else 0.0
    a_wall = statistics.median([r["wall_s"] for r in after_runs]) if after_runs else 0.0

    report = {
        "mode": "compare",
        "overall_verdict": overall,
        "perf_verdict": perf_verdict,
        "gates_passed": gates_ok,
        "schedule": schedule,
        "gpu": args.gpu,
        "trace": args.trace,
        "bench_range": args.bench_range,
        "before_avg_ms": round(b_avg, 4),
        "after_avg_ms": round(a_avg, 4),
        "after_full_export_avg_ms": round(a_full, 4),
        "before_wall_s": round(b_wall, 3),
        "after_wall_s": round(a_wall, 3),
        "ci_pure": ci_pure,
        "after_gates": after_gates_all,
        "before_runs": [{"step": r["step"], "rc": r["rc"], "wall_s": round(r["wall_s"], 3), "avg_ms": r["mfr"].get("avg_ms"), "median_ms": r["mfr"].get("median_ms"), "p95_ms": r["mfr"].get("p95_ms")} for r in before_runs],
        "after_runs": [{"step": r["step"], "rc": r["rc"], "wall_s": round(r["wall_s"], 3), "avg_ms": r["mfr"].get("avg_ms"), "median_ms": r["mfr"].get("median_ms"), "p95_ms": r["mfr"].get("p95_ms"), "full_export_avg_ms": r["mfr"].get("full_export_avg_ms"), "rss_kib": r["mfr"].get("rss_kib")} for r in after_runs],
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"### Compare Verdict: **{overall}** (perf={perf_verdict}, gates={'PASS' if gates_ok else 'FAIL'})",
        f"- Trace: `{args.trace}` (`--gpu {args.gpu}`, range `{args.bench_range}`, schedule `{''.join(schedule)}`)",
        f"- Pure Replay Avg: Before `{b_avg:.3f} ms` -> After `{a_avg:.3f} ms` (median paired ratio `{ci_pure['ratio_median']:.4f}`, delta `{ci_pure['delta_pct']:+.2f}%`, 95% CI `[{ci_pure['ci95_lo']:.4f}, {ci_pure['ci95_hi']:.4f}]`)",
        f"- Full Export Avg (After, incl. async EXR + flush): `{a_full:.3f} ms` | Total Process Wall: Before `{b_wall:.2f}s` -> After `{a_wall:.2f}s`",
        "",
        "| Gate | Name | Result | Detail |",
        "|---|---|---|---|",
    ]
    for g in after_gates_all:
        md_lines.append(f"| {g['id']} | `{g['name']}` | {'PASS' if g['passed'] else 'FAIL'} | {g['detail']} |")
    md_text = "\n".join(md_lines) + "\n"
    if args.md_out:
        Path(args.md_out).write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

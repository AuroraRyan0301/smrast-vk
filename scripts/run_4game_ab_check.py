#!/usr/bin/env python3
"""
4-Game Cross-Game Pareto A/B Regression Gate for SmRast-VK.
Prevents "optimize Game A, silently regress Game B/C/D" by running
tools/smrast_perf_bench.py --mode ab-check across WuWa, ACU, ACS, and Mingmo.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

DEFAULT_TRACES_ROOT = "/workspace/smrast_prof_4gpu/traces"

FOUR_GAME_MATRIX = [
    {"id": "wuwa",   "trace": "wuwa_solaris_world_tour",        "range": "180-205",   "hw_tag": "wuwa_pure",   "sw_tag": "wuwa_sw_pure"},
    {"id": "acu",    "trace": "acu_paris_1080p_tour",           "range": "180-205",   "hw_tag": "acu_pure",    "sw_tag": "acu_sw_pure"},
    {"id": "acs",    "trace": "acs_kyoto_v41_uffd_120_trimmed", "range": "1660-1685", "hw_tag": "acs_pure",    "sw_tag": "acs_sw_pure"},
    {"id": "mingmo", "trace": "mingmo_world_trimmed",           "range": "2110-2135", "hw_tag": "mingmo_pure", "sw_tag": "mingmo_sw_pure"},
]


def build_ab_command(perf_bench_py, before_bin, after_bin, gpu, icd, target_game,
                     traces_root, cycles, min_target_gain_pct, max_companion_reg_pct,
                     games_subset=None, json_out=None):
    selected = [g for g in FOUR_GAME_MATRIX if (not games_subset or g["id"] in games_subset)]
    ordered = sorted(selected, key=lambda g: (0 if g["id"] == target_game else 1, g["id"]))
    cmd = [
        sys.executable, "-I", perf_bench_py,
        "--mode", "ab-check",
        "--before-bin", before_bin,
        "--after-bin", after_bin,
        "--icd", icd,
        "--gpu", str(gpu),
        "--cycles", str(cycles),
        "--min-target-gain-pct", str(min_target_gain_pct),
        "--max-companion-regression-pct", str(max_companion_reg_pct),
        "--auto-rerun-on-burst", "1",
    ]
    for g in ordered:
        role = "target" if g["id"] == target_game else "companion"
        tr_path = os.path.join(traces_root, g["trace"])
        cmd.extend(["--ab-pair", f"{role}:{g['id']}:{tr_path}:{g['range']}"])
    if json_out:
        cmd.extend(["--json-out", json_out])
    return cmd


def run_self_test():
    with tempfile.TemporaryDirectory() as td:
        for g in FOUR_GAME_MATRIX:
            os.makedirs(os.path.join(td, g["trace"]), exist_ok=True)
        cmd = build_ab_command(
            "tools/smrast_perf_bench.py", "/tmp/before", "/tmp/after", 0,
            "/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0", "acu", td, 2, 0.0, 5.0,
            json_out=os.path.join(td, "out.json"),
        )
        pairs = [cmd[i + 1] for i in range(len(cmd)) if cmd[i] == "--ab-pair"]
        assert len(pairs) == 4, f"Expected 4 ab-pairs, got {len(pairs)}"
        assert pairs[0].startswith("target:acu:"), f"Expected target:acu first, got {pairs[0]}"
        companions = [p for p in pairs[1:] if p.startswith("companion:")]
        assert len(companions) == 3, f"Expected 3 companions, got {companions}"
        names = {p.split(":")[1] for p in pairs}
        assert names == {"wuwa", "acu", "acs", "mingmo"}, f"Missing game in {names}"
    print("[run_4game_ab_check] SELF-TEST PASS (4 games wired: wuwa, acu, acs, mingmo)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="4-game cross-game Pareto A/B gate (WuWa, ACU, ACS, Mingmo)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--before-bin", default="")
    ap.add_argument("--after-bin", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--icd-kind", choices=["hw", "sw", "both"], default="hw")
    ap.add_argument("--hw-icd", default="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")
    ap.add_argument("--sw-icd", default="build/libvulkan_smrast.so")
    ap.add_argument("--target", choices=["wuwa", "acu", "acs", "mingmo"], default="wuwa")
    ap.add_argument("--games", default="wuwa,acu,acs,mingmo", help="Comma-separated subset of games")
    ap.add_argument("--traces-root", default=DEFAULT_TRACES_ROOT)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--min-target-gain-pct", type=float, default=-5.0)
    ap.add_argument("--max-companion-regression-pct", type=float, default=5.0)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.before_bin or not args.after_bin:
        ap.error("--before-bin and --after-bin are required unless --self-test is set")

    games_subset = [x.strip() for x in args.games.split(",") if x.strip()]
    for g in FOUR_GAME_MATRIX:
        if g["id"] in games_subset:
            tp = os.path.join(args.traces_root, g["trace"])
            if not os.path.isdir(tp):
                print(f"[run_4game_ab_check] ERROR: missing trace directory: {tp}", file=sys.stderr)
                return 2

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    perf_bench_py = os.path.join(repo_root, "tools", "smrast_perf_bench.py")

    kinds = ["hw", "sw"] if args.icd_kind == "both" else [args.icd_kind]
    rc = 0
    for kind in kinds:
        icd = args.hw_icd if kind == "hw" else args.sw_icd
        jout = ""
        if args.json_out:
            jout = args.json_out if len(kinds) == 1 else f"{args.json_out}.{kind}.json"
        cmd = build_ab_command(
            perf_bench_py, args.before_bin, args.after_bin, args.gpu, icd,
            args.target, args.traces_root, args.cycles,
            args.min_target_gain_pct, args.max_companion_regression_pct,
            games_subset=games_subset, json_out=jout or None,
        )
        print(f"[run_4game_ab_check] Running {kind.upper()} 4-game Pareto gate (target={args.target})...", flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            rc = r.returncode
    return rc


if __name__ == "__main__":
    sys.exit(main())

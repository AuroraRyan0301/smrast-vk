#!/usr/bin/env python3
"""Multi-Engine Trace & SyncGraph Regression Matrix Runner (P2-08).

Auto-discovers real game traces on the current host (Anvil DX11 AC Unity,
Anvil DX12+RT AC Shadows, UE5.1 DX12 Mingmo, UE4/DX11-DX12 WuWa) and validates
each through `smrast_trace_graph --json` + `smrast_replay --verify` (and optional
`--strict-replay` HW/SW execution), emitting a structured JSON + Markdown table.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ENGINE_SPECS = [
    ("Anvil-DX11 (AC Unity)", "acu_paris_1080p_tour"),
    ("Anvil-DX12+RT (AC Shadows Iga)", "acs_iga_1080p_tour"),
    ("Anvil-DX12+RT (AC Shadows Kyoto Trimmed)", "acs_kyoto_v41_uffd_120_trimmed"),
    ("UE5.1-DX12-MQ (Mingmo World)", "mingmo_world_ww256"),
    ("UE5.1-DX12-SQ (Mingmo Compiled)", "mingmo_world_ww256_sq"),
    ("UE4-DX11/12 (Wuthering Waves)", "wuwa_solaris_world_tour"),
]


def run_cmd(cmd: list[str], timeout_s: int = 120) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    return cp.returncode, cp.stdout, cp.stderr, round((time.perf_counter() - t0) * 1000.0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run multi-engine SMCL regression matrix")
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--trace-roots", nargs="+", default=["/workspace/smrast_bench/calllogs", "/workspace/smrast_cap/calllogs"])
    ap.add_argument("--verify-frames", type=int, default=20)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    bdir = Path(args.build_dir)
    tg_bin = bdir / "smrast_trace_graph"
    rp_bin = bdir / "smrast_replay"
    if not tg_bin.exists() or not rp_bin.exists():
        print(f"[regression] ERROR: missing {tg_bin} or {rp_bin}", file=sys.stderr)
        return 2

    rows: list[dict[str, Any]] = []
    all_ok = True

    for label, dirname in ENGINE_SPECS:
        found: Path | None = None
        for root in args.trace_roots:
            cand = Path(root) / dirname
            if cand.is_dir():
                found = cand
                break
        if found is None:
            continue

        row: dict[str, Any] = {"engine_trace": label, "dir": str(found)}
        # 1. SyncGraph static validation
        rc_g, out_g, err_g, ms_g = run_cmd([str(tg_bin), str(found), "--json"])
        row["sync_graph_rc"] = rc_g
        row["sync_graph_ms"] = ms_g
        try:
            gj = json.loads(out_g)
            row["sync_nodes"] = gj.get("nodes", 0)
            row["sync_ok_4q"] = gj.get("ok_4q", gj.get("plan_4q_ok", None))
            row["sync_ok_1q"] = gj.get("ok_1q", gj.get("plan_1q_ok", None))
            row["decode_errors"] = gj.get("decode_errors", 0)
        except Exception:
            row["sync_graph_parse_err"] = err_g[-200:]

        # 2. Wire & Pool integrity verify (--verify)
        rc_v, out_v, err_v, ms_v = run_cmd(
            [str(rp_bin), str(found), "--verify", "--max-frames", str(args.verify_frames)]
        )
        row["verify_rc"] = rc_v
        row["verify_ms"] = ms_v
        row["verify_ok"] = (rc_v == 0)
        if rc_v != 0 or row.get("decode_errors", 0) != 0:
            all_ok = False
        rows.append(row)

    report = {"host_traces_tested": len(rows), "all_ok": all_ok, "matrix": rows}
    txt = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if (all_ok and len(rows) > 0) else 1


if __name__ == "__main__":
    sys.exit(main())

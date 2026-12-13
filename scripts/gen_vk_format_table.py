#!/usr/bin/env python3
"""Single-source VkFormat block-info code generator & cross-language parity gate (P1-04).

Validates that C++ (`src/smrast_asset_index.cpp`), Python (`raw_data_3d_v3/raw_data_3d_v3/gpu_hash.py`),
and Rust (`raw_data_3d_v3/rust/src/gpu_hash.rs`) all implement the exact same 105-format mapping
defined in `schemas/vk_format_block_info.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "schemas" / "vk_format_block_info.json"
CPP_PATH = ROOT / "src" / "smrast_asset_index.cpp"


def load_schema() -> dict[int, tuple[int, int, int]]:
    data = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    out: dict[int, tuple[int, int, int]] = {}
    for g in data["groups"]:
        val = (int(g["block_w"]), int(g["block_h"]), int(g["block_bytes"]))
        for f in g["formats"]:
            fi = int(f)
            if fi in out:
                raise ValueError(f"Duplicate VkFormat {fi} in schema")
            out[fi] = val
    return out


def parse_cpp_table(path: Path) -> dict[int, tuple[int, int, int]]:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"bool sm_asset_vk_format_block_info\([^{]*\{(.*?)\n\}", text, re.S)
    if not m:
        raise RuntimeError(f"Could not find sm_asset_vk_format_block_info in {path}")
    body = m.group(1)
    out: dict[int, tuple[int, int, int]] = {}
    pending: list[int] = []
    for line in body.splitlines():
        code = line.split("//", 1)[0]
        for cm in re.finditer(r"case\s+(\d+)u?\s*:", code):
            pending.append(int(cm.group(1)))
        bm = re.search(
            r"block_w\s*=\s*(\d+)u?\s*;\s*block_h\s*=\s*(\d+)u?\s*;\s*block_bytes\s*=\s*(\d+)u?\s*;\s*return\s+true",
            code,
        )
        if bm:
            val = (int(bm.group(1)), int(bm.group(2)), int(bm.group(3)))
            for f in pending:
                out[f] = val
            pending.clear()
    return out


def parse_py_table(path: Path) -> dict[int, tuple[int, int, int]]:
    text = path.read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    m = re.search(r"(VK_FORMAT_BLOCK_INFO:.*?)(?=\ndef )", text, re.S)
    if not m:
        raise RuntimeError(f"Could not find VK_FORMAT_BLOCK_INFO in {path}")
    exec(m.group(1), ns, ns)
    raw = ns["VK_FORMAT_BLOCK_INFO"]
    return {int(k): (int(v[0]), int(v[1]), int(v[2])) for k, v in raw.items()}  # type: ignore[union-attr]


def parse_rs_table(path: Path) -> dict[int, tuple[int, int, int]]:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"pub fn vk_format_block_info\([^{]*\{(.*?)\n\}", text, re.S)
    if not m:
        raise RuntimeError(f"Could not find vk_format_block_info in {path}")
    body = m.group(1)
    out: dict[int, tuple[int, int, int]] = {}
    for line in body.splitlines():
        am = re.search(r"(.+?)=>\s*Some\(\((\d+),\s*(\d+),\s*(\d+)\)\)", line)
        if not am:
            continue
        pat, bw, bh, bb = am.group(1).strip(), int(am.group(2)), int(am.group(3)), int(am.group(4))
        for tok in pat.split("|"):
            tok = tok.strip()
            if "..=" in tok:
                lo, hi = tok.split("..=")
                for f in range(int(lo), int(hi) + 1):
                    out[f] = (bw, bh, bb)
            elif tok.isdigit():
                out[int(tok)] = (bw, bh, bb)
    return out


def check_parity(expected: dict[int, tuple[int, int, int]], name: str, actual: dict[int, tuple[int, int, int]]) -> list[str]:
    errs: list[str] = []
    for k in sorted(set(expected) | set(actual)):
        if expected.get(k) != actual.get(k):
            errs.append(f"{name}: VkFormat {k} expected={expected.get(k)} actual={actual.get(k)}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Verify C++/Python/Rust tables match schema")
    ap.add_argument("--raw-data-repo", type=Path, default=ROOT.parent / "raw_data_3d_v3")
    ap.add_argument("--emit", choices=["cpp", "py", "rs"], default=None)
    args = ap.parse_args()

    expected = load_schema()
    if args.emit:
        data = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        for g in data["groups"]:
            fmts = g["formats"]
            if args.emit == "cpp":
                cases = " ".join(f"case {f}u:" for f in fmts)
                print(f"        // {g['name']}\n        {cases}\n            block_w = {g['block_w']}u; block_h = {g['block_h']}u; block_bytes = {g['block_bytes']}u; return true;")
            elif args.emit == "py":
                print(f"for _f in {tuple(fmts)}:\n    VK_FORMAT_BLOCK_INFO[_f] = ({g['block_w']}, {g['block_h']}, {g['block_bytes']})")
            elif args.emit == "rs":
                pat = " | ".join(str(f) for f in fmts)
                print(f"        {pat} => Some(({g['block_w']}, {g['block_h']}, {g['block_bytes']})),")
        return 0

    errs: list[str] = []
    cpp_tbl = parse_cpp_table(CPP_PATH)
    errs.extend(check_parity(expected, "C++", cpp_tbl))
    checked = [f"C++({len(cpp_tbl)})"]

    py_path = args.raw_data_repo / "raw_data_3d_v3" / "gpu_hash.py"
    if py_path.exists():
        py_tbl = parse_py_table(py_path)
        errs.extend(check_parity(expected, "Python", py_tbl))
        checked.append(f"Python({len(py_tbl)})")

    rs_path = args.raw_data_repo / "rust" / "src" / "gpu_hash.rs"
    if rs_path.exists():
        rs_tbl = parse_rs_table(rs_path)
        errs.extend(check_parity(expected, "Rust", rs_tbl))
        checked.append(f"Rust({len(rs_tbl)})")

    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"PASS: VkFormat block-info schema ({len(expected)} formats) verified across {', '.join(checked)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

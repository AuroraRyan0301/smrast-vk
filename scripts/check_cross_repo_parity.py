#!/usr/bin/env python3
"""Cross-Repo Single-Source Parity Gate (Section 6.6 / P1-09).

Verifies byte-exact parity of shared SMAS header/implementation files between
`smrast-vk-bucketA` and companion `raw_data_3d_v3` so hashing & format tables
can never silently diverge.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


PAIRS = [
    ("include/smrast_asset_index.h", "extractors/native/anvil_v42/include/smrast_asset_index.h"),
    ("src/smrast_asset_index.cpp", "extractors/native/anvil_v42/src/smrast_asset_index.cpp"),
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smrast", default="/Users/aurora/.gemini/antigravity/scratch/smrast-vk-bucketA")
    ap.add_argument("--kiwi", default="/Users/aurora/.gemini/antigravity/scratch/raw_data_3d_v3")
    args = ap.parse_args()

    ok = True
    for rel_a, rel_b in PAIRS:
        pa = Path(args.smrast) / rel_a
        pb = Path(args.kiwi) / rel_b
        if not pa.exists() or not pb.exists():
            print(f"[parity] MISSING: {pa} or {pb}", file=sys.stderr)
            ok = False
            continue
        ha, hb = sha256(pa), sha256(pb)
        if ha != hb:
            print(f"[parity] MISMATCH: {rel_a} ({ha[:12]}) != {rel_b} ({hb[:12]})", file=sys.stderr)
            ok = False
        else:
            print(f"[parity] OK: {rel_a} == {rel_b} ({ha[:16]})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

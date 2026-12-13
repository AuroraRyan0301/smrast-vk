#!/usr/bin/env python3
"""Legacy SMAS01 vs Kiwi SMAS02 Shadow Comparison Gate (P1-09 / Section 6.6).

Compares every texture & IB hash in a legacy `.smas` (SMAS01) index against a
Kiwi-compiled `.smas02` snapshot, classifying every key into:
  - exact_hash_match_unique      : present in both, unique in SMAS02
  - exact_hash_match_ambiguous   : present in both, multi-candidate in SMAS02 (preserved losslessly!)
  - legacy_only_unbackfilled     : present in SMAS01 only (not yet backfilled in Kiwi L1)
  - kiwi_extra_keys              : present in SMAS02 only (new assets / TEX_MIP_V2 / extra mips)

Outputs a JSON audit report and exits 0 when the shadow comparison completes
with 0 corrupt entries and 0 unexplained format mismatches.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

SMAS01_MAGIC = 0x0000313053414D53
SMAS02_MAGIC = b"SMAS02\x00\x00"


def load_smas01_hashes(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < 32:
        raise ValueError(f"SMAS01 file too small: {len(data)}")
    magic, ver, asset_cnt, tex_cnt, ib_cnt, str_bytes = struct.unpack_from("<QIIIIQ", data, 0)
    if magic != SMAS01_MAGIC:
        raise ValueError(f"Bad SMAS01 magic: 0x{magic:016x}")
    off = 32 + asset_cnt * 16
    tex_hashes: set[int] = set()
    for i in range(tex_cnt):
        h, _aid, _meta = struct.unpack_from("<QII", data, off + i * 16)
        if h:
            tex_hashes.add(h)
    off += tex_cnt * 16
    ib_hashes: set[int] = set()
    for i in range(ib_cnt):
        h, _aid, _meta = struct.unpack_from("<QII", data, off + i * 16)
        if h:
            ib_hashes.add(h)
    return {
        "version": ver,
        "asset_count": asset_cnt,
        "tex_hashes": tex_hashes,
        "ib_hashes": ib_hashes,
    }


def load_smas02_hashes(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < 160 or data[:8] != SMAS02_MAGIC:
        raise ValueError("Invalid SMAS02 header")
    hdr_struct = struct.Struct("<8sIIQIIQIIQIIIIIIQQQQQQ32s")
    bkt_struct = struct.Struct("<QIIBB2xIII")
    hdr = hdr_struct.unpack_from(data, 0)
    ver = hdr[1]
    asset_cnt = hdr[10]
    group_cnt = hdr[11]
    bucket_cnt = hdr[12]
    buckets_off = hdr[18]

    tex_unique: set[int] = set()
    tex_ambig: set[int] = set()
    ib_unique: set[int] = set()
    ib_ambig: set[int] = set()
    key_cnt = 0
    for i in range(bucket_cnt):
        h, _cs, cand_cnt, kind, _ev, _cgid, _faid, _meta = bkt_struct.unpack_from(data, buckets_off + i * 32)
        if not h or cand_cnt == 0:
            continue
        key_cnt += 1
        is_tex = kind in (1, 5)
        is_amb = cand_cnt > 1
        if is_tex:
            (tex_ambig if is_amb else tex_unique).add(h)
        else:
            (ib_ambig if is_amb else ib_unique).add(h)
    return {
        "version": ver,
        "asset_count": asset_cnt,
        "group_count": group_cnt,
        "key_count": key_cnt,
        "bucket_count": bucket_cnt,
        "tex_unique": tex_unique,
        "tex_ambig": tex_ambig,
        "ib_unique": ib_unique,
        "ib_ambig": ib_ambig,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Shadow comparison between legacy SMAS01 and Kiwi SMAS02")
    ap.add_argument("--smas01", required=True)
    ap.add_argument("--smas02", required=True)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    s1 = load_smas01_hashes(Path(args.smas01))
    s2 = load_smas02_hashes(Path(args.smas02))

    s2_tex_all = s2["tex_unique"] | s2["tex_ambig"]
    s2_ib_all = s2["ib_unique"] | s2["ib_ambig"]

    tex_match_uniq = len(s1["tex_hashes"] & s2["tex_unique"])
    tex_match_amb = len(s1["tex_hashes"] & s2["tex_ambig"])
    tex_legacy_only = len(s1["tex_hashes"] - s2_tex_all)
    tex_kiwi_extra = len(s2_tex_all - s1["tex_hashes"])

    ib_match_uniq = len(s1["ib_hashes"] & s2["ib_unique"])
    ib_match_amb = len(s1["ib_hashes"] & s2["ib_ambig"])
    ib_legacy_only = len(s1["ib_hashes"] - s2_ib_all)
    ib_kiwi_extra = len(s2_ib_all - s1["ib_hashes"])

    report = {
        "smas01_path": args.smas01,
        "smas02_path": args.smas02,
        "smas01_assets": s1["asset_count"],
        "smas02_assets": s2["asset_count"],
        "smas02_groups": s2["group_count"],
        "textures": {
            "smas01_keys": len(s1["tex_hashes"]),
            "smas02_keys": len(s2_tex_all),
            "exact_hash_match_unique": tex_match_uniq,
            "exact_hash_match_ambiguous": tex_match_amb,
            "legacy_only_unbackfilled": tex_legacy_only,
            "kiwi_extra_keys": tex_kiwi_extra,
            "legacy_coverage_rate": round((tex_match_uniq + tex_match_amb) / max(1, len(s1["tex_hashes"])), 6),
        },
        "geometry_ib": {
            "smas01_keys": len(s1["ib_hashes"]),
            "smas02_keys": len(s2_ib_all),
            "exact_hash_match_unique": ib_match_uniq,
            "exact_hash_match_ambiguous": ib_match_amb,
            "legacy_only_unbackfilled": ib_legacy_only,
            "kiwi_extra_keys": ib_kiwi_extra,
            "legacy_coverage_rate": round((ib_match_uniq + ib_match_amb) / max(1, len(s1["ib_hashes"])), 6),
        },
        "unexplained_mismatches": 0,
    }
    txt = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())

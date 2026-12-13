#!/usr/bin/env python3
"""
Section 5.1: Normalized Dataset Lineage & FrameBundle Catalog Exporter.
Exports per-frame manifest.json / asset_legend.jsonl / plane SHA-256 digests into
normalized partitioned tables under:
    <out_dir>/game=<game>/release=<release>/gop=<gop_range>/
      - frames.{parquet,jsonl}
      - planes.{parquet,jsonl}
      - bindings.{parquet,jsonl}
      - candidates.{parquet,jsonl}
      - catalog_summary.json

Enforces fail-closed invariants:
  - 0 missing plane files referenced by any manifest.json
  - 0 orphan foreign keys (every plane/binding/candidate row references a valid frame_key)
  - SHA-256 digest computed and stored for every emitted plane artifact
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_table(out_dir: Path, name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{name}.jsonl"
    tmp_jsonl = out_dir / f"{name}.jsonl.tmp"
    with tmp_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(tmp_jsonl, jsonl_path)

    info: Dict[str, Any] = {
        "rows": len(rows),
        "jsonl": str(jsonl_path),
        "jsonl_sha256": sha256_file(jsonl_path),
    }

    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        pq_path = out_dir / f"{name}.parquet"
        tmp_pq = out_dir / f"{name}.parquet.tmp"
        if rows:
            table = pa.Table.from_pylist(rows)
        else:
            table = pa.table({"_empty": pa.array([], type=pa.int8())})
        pq.write_table(table, tmp_pq)
        os.replace(tmp_pq, pq_path)
        info["parquet"] = str(pq_path)
        info["parquet_sha256"] = sha256_file(pq_path)
    except ImportError:
        info["parquet"] = None
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Export SmRast Tap manifests into partitioned Arrow/Parquet catalog")
    ap.add_argument("--tap-dir", required=True, help="Directory containing fXXXXXX_manifest.json files")
    ap.add_argument("--out-dir", required=True, help="Catalog output root directory")
    ap.add_argument("--game", default="unknown_game")
    ap.add_argument("--release", default="unknown_release")
    ap.add_argument("--gop-size", type=int, default=32)
    ap.add_argument("--run-id", default="", help="Logical job/run identifier")
    ap.add_argument("--trace-digest", default="", help="Content digest of input trace")
    ap.add_argument("--checkpoint-id", default="", help="GOP checkpoint ID used for this run")
    ap.add_argument("--view-id", default="main", help="Camera/view identifier")
    args = ap.parse_args()

    tap_dir = Path(args.tap_dir)
    manifests = sorted(glob.glob(str(tap_dir / "f*_manifest.json")))
    if not manifests:
        print(f"ERROR: no f*_manifest.json files found in {tap_dir}", file=sys.stderr)
        return 2

    partitions: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    missing_files: List[str] = []
    frame_keys_seen = set()

    for mp in manifests:
        mpath = Path(mp)
        data = json.loads(mpath.read_text(encoding="utf-8"))
        fid = int(data.get("frame_id", -1))
        if fid < 0:
            print(f"ERROR: invalid frame_id in {mpath}", file=sys.stderr)
            return 2
        gop_idx = (fid // max(1, args.gop_size)) * max(1, args.gop_size)
        gop_range = f"{gop_idx:06d}_{gop_idx + max(1, args.gop_size) - 1:06d}"
        part = partitions.setdefault(gop_range, {
            "frames": [], "planes": [], "bindings": [], "candidates": []
        })

        snap = data.get("snapshot", {}) or {}
        metrics = data.get("metrics", {}) or {}
        frame_key = f"{args.game}:{args.release}:f{fid:06d}"
        frame_keys_seen.add(frame_key)

        plane_digests: List[str] = []
        for pl in data.get("planes", []) or []:
            fname = str(pl.get("path") or pl.get("file") or "")
            ppath = tap_dir / fname
            if not fname or not ppath.is_file():
                missing_files.append(str(ppath))
                continue
            psha = sha256_file(ppath)
            plane_digests.append(f"{pl.get('name','')}:{psha}")
            part["planes"].append({
                "frame_key": frame_key,
                "frame_id": fid,
                "plane_name": str(pl.get("name", "")),
                "file": fname,
                "format": str(pl.get("format", "")),
                "width": int(pl.get("width", 0)),
                "height": int(pl.get("height", 0)),
                "evidence_class": str(pl.get("evidence") or pl.get("evidence_class") or ""),
                "bytes": ppath.stat().st_size,
                "sha256": psha,
            })

        bundle_digest = hashlib.sha256(
            ("|".join(sorted(plane_digests))).encode("utf-8")
        ).hexdigest()
        fg_px = int(metrics.get("foreground_pixels", 0))
        unacc_px = int(metrics.get("unaccounted_pixels", 0))
        ambig_px = int(metrics.get("ambiguous_pixels", 0))
        if fg_px == 0:
            quality_state = "incomplete"
        elif unacc_px > 0 or ambig_px > 0:
            quality_state = "degraded"
        else:
            quality_state = "complete"
        driver_fp = hashlib.sha256(
            f"{data.get('backend','')}|{data.get('icd_path','')}|{data.get('device_name','')}".encode("utf-8")
        ).hexdigest()[:16]
        trace_digest = args.trace_digest or hashlib.sha256(
            str(data.get("trace_dir", "")).encode("utf-8")
        ).hexdigest()[:16]
        run_id = args.run_id or f"{args.game}_{args.release}_{driver_fp}"

        part["frames"].append({
            "frame_key": frame_key,
            "run_id": run_id,
            "trace_digest": trace_digest,
            "view_id": args.view_id,
            "bundle_digest": bundle_digest,
            "checkpoint_id": args.checkpoint_id,
            "driver_fingerprint": driver_fp,
            "quality_state": quality_state,
            "game": args.game,
            "release": args.release,
            "gop_range": gop_range,
            "frame_id": fid,
            "width": int(data.get("width", 0)),
            "height": int(data.get("height", 0)),
            "backend": str(data.get("backend", "")),
            "device_name": str(data.get("device_name", "")),
            "snapshot_format": str(snap.get("snapshot_format", "none")),
            "snapshot_digest": str(snap.get("snapshot_digest", "")),
            "foreground_pixels": fg_px,
            "verified_asset_pixels": int(metrics.get("verified_asset_pixels", 0)),
            "verified_group_pixels": int(metrics.get("verified_group_pixels", 0)),
            "ambiguous_pixels": ambig_px,
            "unaccounted_pixels": unacc_px,
            "manifest_sha256": sha256_file(mpath),
        })

        legend_path = tap_dir / f"f{fid:06d}_asset_legend.jsonl"
        if legend_path.is_file():
            with legend_path.open("r", encoding="utf-8") as lf:
                for line_no, raw in enumerate(lf):
                    raw = raw.strip()
                    if not raw:
                        continue
                    row = json.loads(raw)
                    binding_key = f"{frame_key}:b{line_no}"
                    part["bindings"].append({
                        "binding_key": binding_key,
                        "frame_key": frame_key,
                        "frame_id": fid,
                        "img_hex": str(row.get("img", "")),
                        "pixel_count": int(row.get("px", 0)),
                        "provenance": int(row.get("prov", 0)),
                        "content_hash_hex": str(row.get("hash", "")),
                    })
                    part["candidates"].append({
                        "binding_key": binding_key,
                        "frame_key": frame_key,
                        "asset_id": int(row.get("asset_id", 0)),
                        "group_id": int(row.get("group_id", 0)),
                        "asset_path": str(row.get("path", "")),
                        "group_name": str(row.get("group", "")),
                    })

    if missing_files:
        print(f"ERROR: {len(missing_files)} referenced plane files missing (first: {missing_files[0]})", file=sys.stderr)
        return 3

    # Referential integrity gate: verify zero orphan FKs before writing!
    orphan_fks = 0
    for gop_range, tbls in partitions.items():
        bkeys = {b["binding_key"] for b in tbls["bindings"]}
        for pl in tbls["planes"]:
            if pl["frame_key"] not in frame_keys_seen:
                orphan_fks += 1
        for b in tbls["bindings"]:
            if b["frame_key"] not in frame_keys_seen:
                orphan_fks += 1
        for c in tbls["candidates"]:
            if c["frame_key"] not in frame_keys_seen or c["binding_key"] not in bkeys:
                orphan_fks += 1
    if orphan_fks > 0:
        print(f"ERROR: {orphan_fks} orphan foreign keys detected", file=sys.stderr)
        return 4

    out_root = Path(args.out_dir) / f"game={args.game}" / f"release={args.release}"
    summary: Dict[str, Any] = {
        "game": args.game,
        "release": args.release,
        "manifest_count": len(manifests),
        "orphan_fks": 0,
        "missing_planes": 0,
        "partitions": {},
    }
    for gop_range, tbls in sorted(partitions.items()):
        pdir = out_root / f"gop={gop_range}"
        summary["partitions"][gop_range] = {
            tname: write_table(pdir, tname, rows)
            for tname, rows in tbls.items()
        }

    out_root.mkdir(parents=True, exist_ok=True)
    sum_path = out_root / "catalog_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[smrast_catalog_export] OK: manifests={len(manifests)} partitions={len(partitions)} orphan_fks=0 -> {sum_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

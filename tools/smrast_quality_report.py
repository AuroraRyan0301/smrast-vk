#!/usr/bin/env python3
"""Dataset-Wide Asset Attribution Quality Gate & Benchmark Ledger Aggregator (P2-09 / P2-10).

Aggregates multi-frame / multi-game `fXXXXXX_manifest.json` files emitted by `smrast_replay`
(both HW Vulkan and SW SmRast backends) and computes all 8 mandatory honest provenance metrics:
  1. fingerprint_available_rate
  2. candidate_hit_rate
  3. unique_candidate_rate
  4. verified_asset_rate
  5. verified_group_rate
  6. ambiguous_rate
  7. unsupported_rate
  8. incorrect_assignment_rate (evaluated strictly against optional human ground-truth JSON;
     never fabricated — reported as null when no GT annotations are supplied).

Also ingests optional benchmark JSONs (`smrast_smas02_bench`, `run_regression_matrix`,
`hw_vs_sw_diff`) into a unified Section 13.3 Full-Pipeline Benchmark Ledger.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _safe_rate(num: int, den: int) -> float:
    return round(num / den, 6) if den > 0 else 0.0


def evaluate_ground_truth(gt_path: Path, tap_dirs: list[Path]) -> dict[str, Any]:
    """Evaluate human ground-truth pixel assertions against `fXXXXXX_asset_id_fmt110.bin` + legend."""
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    samples = gt.get("samples", []) if isinstance(gt, dict) else gt
    total = 0
    incorrect = 0
    missing = 0
    details: list[dict[str, Any]] = []

    legend_cache: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}

    def load_legend(d: Path, fid: int) -> dict[str, dict[str, Any]]:
        key = (str(d), fid)
        if key not in legend_cache:
            lp = d / f"f{fid:06d}_asset_legend.jsonl"
            by_hash: dict[str, dict[str, Any]] = {}
            if lp.exists():
                for line in lp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    by_hash[str(rec.get("hash", "")).lower()] = rec
            legend_cache[key] = by_hash
        return legend_cache[key]

    for s in samples:
        fid = int(s["frame_id"])
        x, y = int(s["x"]), int(s["y"])
        exp_sub = str(s.get("expected_path_substr", ""))
        exp_grp = str(s.get("expected_group_substr", ""))
        exp_hash = str(s.get("expected_hash", "")).lower()

        bin_p: Path | None = None
        tap_d: Path | None = None
        for d in tap_dirs:
            cand = d / f"f{fid:06d}_asset_id_fmt110.bin"
            if cand.exists():
                bin_p = cand
                tap_d = d
                break
        if bin_p is None or tap_d is None:
            missing += 1
            continue

        raw = bin_p.read_bytes()
        if len(raw) < 40:
            missing += 1
            continue
        # SmReplayTapFileHeader: magic(8), fid(8), rp(4), att(4), w(4), h(4), fmt(4), bpp(4) = 40B
        _magic, _fid, _rp, _att, w, h, _fmt, bpp = struct.unpack_from("<QQIIIIII", raw, 0)
        if bpp != 8 or x < 0 or y < 0 or x >= w or y >= h:
            missing += 1
            continue
        off = 40 + (y * w + x) * 8
        if off + 8 > len(raw):
            missing += 1
            continue
        obs_h = struct.unpack_from("<Q", raw, off)[0]
        obs_hex = f"{obs_h:016x}"
        leg = load_legend(tap_d, fid).get(obs_hex, {})
        obs_path = str(leg.get("path", ""))
        obs_grp = str(leg.get("group", ""))

        total += 1
        ok = True
        if exp_hash and obs_hex != exp_hash:
            ok = False
        if exp_sub and exp_sub not in obs_path:
            ok = False
        if exp_grp and exp_grp not in obs_grp:
            ok = False
        if not ok:
            incorrect += 1
            details.append({
                "frame_id": fid, "x": x, "y": y,
                "observed_hash": obs_hex, "observed_path": obs_path, "observed_group": obs_grp,
                "expected_path_substr": exp_sub, "expected_group_substr": exp_grp, "expected_hash": exp_hash,
            })

    return {
        "gt_samples_evaluated": total,
        "gt_samples_missing": missing,
        "gt_incorrect": incorrect,
        "incorrect_assignment_rate": _safe_rate(incorrect, total) if total > 0 else None,
        "mismatches": details[:32],
    }


SMTAP01_MAGIC = 0x0031305041544D53  # "SMTAP01\0"

_FMT_BPP = {
    "VK_FORMAT_R8_UINT": 1,
    "VK_FORMAT_R32_UINT": 4,
    "VK_FORMAT_R32_SFLOAT": 4,
    "VK_FORMAT_R64_UINT": 8,
    "VK_FORMAT_R16G16B16A16_SFLOAT": 8,
    "VK_FORMAT_R32G32B32A32_UINT": 16,
    "VK_FORMAT_R32G32B32A32_SFLOAT": 16,
}


_FMT_VK = {
    "VK_FORMAT_R8_UINT": 13,
    "VK_FORMAT_R32_UINT": 98,
    "VK_FORMAT_R32_SFLOAT": 100,
    "VK_FORMAT_R64_UINT": 110,
}


def _verify_exr_file(fp: Path) -> str | None:
    """Fail-closed structural OpenEXR 2.0+ multi-part header & chunk-table verifier (R3-10)."""
    data = fp.read_bytes()
    n = len(data)
    if n < 16:
        return f"truncated EXR ({n}B)"
    magic, ver_flags = struct.unpack_from("<II", data, 0)
    if magic != 20000630:
        return f"invalid OpenEXR magic 0x{magic:08x}"
    ver = ver_flags & 0xFF
    is_mp = (ver_flags & 0x1000) != 0
    if ver != 2 or not is_mp:
        return f"expected OpenEXR v2 multi-part (ver={ver}, mp={is_mp})"
    pos = 8
    chunk_counts: list[int] = []
    while pos < n:
        if data[pos] == 0:
            pos += 1
            break
        ccnt = 0
        ph = 0
        while pos < n:
            if data[pos] == 0:
                pos += 1
                break
            z1 = data.find(b"\x00", pos)
            if z1 < 0:
                return "truncated EXR attr name"
            aname = data[pos:z1].decode("utf-8", errors="replace")
            pos = z1 + 1
            z2 = data.find(b"\x00", pos)
            if z2 < 0:
                return "truncated EXR attr type"
            atype = data[pos:z2].decode("utf-8", errors="replace")
            pos = z2 + 1
            if pos + 4 > n:
                return "truncated EXR attr size"
            (asz,) = struct.unpack_from("<i", data, pos)
            pos += 4
            if asz < 0 or pos + asz > n:
                return f"EXR attr {aname} out of bounds ({asz})"
            if aname == "chunkCount" and atype == "int" and asz == 4:
                (ccnt,) = struct.unpack_from("<i", data, pos)
            elif aname == "dataWindow" and atype == "box2i" and asz == 16:
                x0, y0, x1, y1 = struct.unpack_from("<iiii", data, pos)
                if x1 < x0 or y1 < y0:
                    return "invalid EXR dataWindow"
                ph = y1 - y0 + 1
            pos += asz
        if ph <= 0:
            return "incomplete EXR part header"
        chunk_counts.append(ccnt if ccnt > 0 else ph)
    if not chunk_counts:
        return "EXR has zero parts"
    for pi, cc in enumerate(chunk_counts):
        for _ in range(cc):
            if pos + 8 > n:
                return "truncated EXR chunk offset table"
            (off,) = struct.unpack_from("<Q", data, pos)
            pos += 8
            if off + 12 > n:
                return "EXR chunk offset out of bounds"
            pnum, _y, dsz = struct.unpack_from("<iii", data, off)
            if pnum != pi or dsz < 0 or off + 12 + dsz > n:
                return "corrupt EXR chunk header/payload"
    return None


def validate_manifest_planes(mp: Path, data: dict[str, Any]) -> list[str]:
    """Fail-closed validation that every plane declared in manifest.json exists on disk with valid header & payload (R3-10)."""
    errs: list[str] = []
    planes = data.get("planes", [])
    if not isinstance(planes, list) or len(planes) == 0:
        return [f"{mp}: manifest declares zero planes"]
    man_fid = int(data.get("frame_id", -1))
    res = data.get("resolution", [0, 0])
    man_w = int(res[0]) if isinstance(res, list) and len(res) >= 2 else 0
    man_h = int(res[1]) if isinstance(res, list) and len(res) >= 2 else 0
    for pl in planes:
        rel = str(pl.get("path", ""))
        pname = str(pl.get("name", "?"))
        pfmt = str(pl.get("format", ""))
        pw = int(pl.get("width", man_w))
        ph = int(pl.get("height", man_h))
        if not rel:
            errs.append(f"{mp}: plane {pname} missing path")
            continue
        fp = mp.parent / rel
        if not fp.is_file():
            errs.append(f"{mp}: missing plane file {rel} ({pname})")
            continue
        fsize = fp.stat().st_size
        if rel.endswith((".bin", ".r32ui")):
            if fsize < 40:
                errs.append(f"{mp}: truncated SMTAP01 header in {rel} ({fsize}B)")
                continue
            with fp.open("rb") as f:
                hdr = f.read(40)
            magic, fid, _rp, _att, hw, hh, vkf, bpp = struct.unpack("<QQIIIIII", hdr)
            if magic != SMTAP01_MAGIC:
                errs.append(f"{mp}: invalid SMTAP01 magic in {rel} (0x{magic:016x})")
                continue
            if man_fid >= 0 and fid != man_fid:
                errs.append(f"{mp}: SMTAP01 frame_id mismatch in {rel}: hdr={fid} manifest={man_fid}")
                continue
            exp_vkf = _FMT_VK.get(pfmt)
            if exp_vkf is not None and vkf != exp_vkf:
                errs.append(f"{mp}: SMTAP01 vk_format mismatch in {rel}: hdr={vkf} expected={exp_vkf} ({pfmt})")
                continue
            exp_bpp = _FMT_BPP.get(pfmt, bpp)
            if hw != pw or hh != ph or bpp == 0 or (exp_bpp and bpp != exp_bpp):
                errs.append(f"{mp}: header mismatch in {rel}: hdr=({hw}x{hh},bpp={bpp}) vs manifest=({pw}x{ph},{pfmt})")
                continue
            exp_sz = 40 + hw * hh * bpp
            if fsize != exp_sz:
                errs.append(f"{mp}: size mismatch in {rel}: got {fsize}B expected {exp_sz}B")
        elif rel.endswith(".exr") or pfmt.startswith("OPENEXR"):
            exr_err = _verify_exr_file(fp)
            if exr_err is not None:
                errs.append(f"{mp}: invalid EXR {rel}: {exr_err}")
        elif fsize == 0:
            errs.append(f"{mp}: empty plane file {rel}")
    return errs


def aggregate_manifests(manifest_paths: list[Path]) -> dict[str, Any]:
    by_game: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_backend: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[str, int] = defaultdict(int)
    schema_errors: list[str] = []
    plane_errors: list[str] = []

    keys = (
        "total_pixels",
        "background_or_sky_pixels",
        "foreground_pixels",
        "fingerprint_available_pixels",
        "candidate_hit_pixels",
        "unique_candidate_pixels",
        "verified_asset_pixels",
        "verified_group_pixels",
        "ambiguous_pixels",
        "dynamic_gpu_rt_pixels",
        "unsupported_pixels",
        "unaccounted_pixels",
    )

    for mp in manifest_paths:
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except Exception as exc:
            schema_errors.append(f"{mp}: invalid JSON ({exc})")
            continue
        if data.get("schema_version") != 2:
            schema_errors.append(f"{mp}: schema_version={data.get('schema_version')}")
        plane_errors.extend(validate_manifest_planes(mp, data))
        backend = str(data.get("backend", "unknown"))
        snap = data.get("snapshot", {})
        game_id = str(snap.get("game_id") or Path(str(data.get("trace_dir", "unknown"))).name)
        m = data.get("metrics", {})
        for k in keys:
            v = int(m.get(k, 0))
            totals[k] += v
            by_game[game_id][k] += v
            by_backend[backend][k] += v
        totals["frames"] += 1
        by_game[game_id]["frames"] += 1
        by_backend[backend]["frames"] += 1

    def rates(acc: dict[str, int]) -> dict[str, Any]:
        fg = acc.get("foreground_pixels", 0)
        return {
            "frames": acc.get("frames", 0),
            "foreground_pixels": fg,
            "fingerprint_available_rate": _safe_rate(acc.get("fingerprint_available_pixels", 0), fg),
            "candidate_hit_rate": _safe_rate(acc.get("candidate_hit_pixels", 0), fg),
            "unique_candidate_rate": _safe_rate(acc.get("unique_candidate_pixels", 0), fg),
            "verified_asset_rate": _safe_rate(acc.get("verified_asset_pixels", 0), fg),
            "verified_group_rate": _safe_rate(acc.get("verified_group_pixels", 0), fg),
            "ambiguous_rate": _safe_rate(acc.get("ambiguous_pixels", 0), fg),
            "unsupported_rate": _safe_rate(acc.get("unsupported_pixels", 0), fg),
            "dynamic_gpu_rt_rate": _safe_rate(acc.get("dynamic_gpu_rt_pixels", 0), fg),
            "unaccounted_rate": _safe_rate(acc.get("unaccounted_pixels", 0), fg),
        }

    return {
        "manifest_count": len(manifest_paths),
        "schema_errors": schema_errors,
        "plane_errors": plane_errors,
        "overall": rates(totals),
        "by_game": {g: rates(v) for g, v in sorted(by_game.items())},
        "by_backend": {b: rates(v) for b, v in sorted(by_backend.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Dataset quality report & Section 13.3 benchmark ledger")
    ap.add_argument("--tap-dirs", nargs="+", required=True, help="One or more tap output directories")
    ap.add_argument("--ground-truth", default="", help="Optional human ground-truth JSON file")
    ap.add_argument("--smas02-bench", default="", help="Optional smrast_smas02_bench JSON")
    ap.add_argument("--regression-jsons", nargs="*", default=[], help="Optional regression matrix JSONs")
    ap.add_argument("--hw-vs-sw-json", default="", help="Optional hw_vs_sw_diff JSON")
    ap.add_argument("--max-incorrect-rate", type=float, default=0.0)
    ap.add_argument("--max-unaccounted-rate", type=float, default=0.05)
    ap.add_argument("--min-fingerprint-rate", type=float, default=0.0)
    ap.add_argument("--require-nonempty-fg", action="store_true", help="Fail gate if foreground_pixels == 0")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    tap_dirs = [Path(d) for d in args.tap_dirs]
    gate_failures: list[str] = []
    manifests: list[Path] = []
    for d in tap_dirs:
        if not d.is_dir():
            gate_failures.append(f"tap_dir_missing:{d}")
        else:
            manifests.extend(sorted(d.glob("f*_manifest.json")))

    agg = aggregate_manifests(manifests)
    gt_res: dict[str, Any] = {
        "gt_samples_evaluated": 0,
        "gt_samples_missing": 0,
        "gt_incorrect": 0,
        "incorrect_assignment_rate": None,
        "mismatches": [],
    }
    if args.ground_truth:
        gt_p = Path(args.ground_truth)
        if not gt_p.is_file():
            gate_failures.append(f"ground_truth_missing:{gt_p}")
        else:
            gt_res = evaluate_ground_truth(gt_p, tap_dirs)
            if gt_res["gt_samples_missing"] > 0:
                gate_failures.append(f"gt_samples_missing={gt_res['gt_samples_missing']}")
            if gt_res["gt_samples_evaluated"] == 0:
                gate_failures.append("gt_samples_evaluated=0")

    if agg["schema_errors"]:
        gate_failures.append(f"schema_errors={len(agg['schema_errors'])}")
    if agg["plane_errors"]:
        gate_failures.append(f"plane_errors={len(agg['plane_errors'])}")
    if agg["manifest_count"] == 0:
        gate_failures.append("no_manifests_found")
    else:
        ov = agg["overall"]
        if args.require_nonempty_fg and ov["foreground_pixels"] == 0:
            gate_failures.append("incomplete:foreground_pixels=0")
        if ov["unaccounted_rate"] > args.max_unaccounted_rate:
            gate_failures.append(f"unaccounted_rate {ov['unaccounted_rate']} > {args.max_unaccounted_rate}")
        if ov["fingerprint_available_rate"] < args.min_fingerprint_rate:
            gate_failures.append(f"fingerprint_available_rate {ov['fingerprint_available_rate']} < {args.min_fingerprint_rate}")
    if gt_res["incorrect_assignment_rate"] is not None and gt_res["incorrect_assignment_rate"] > args.max_incorrect_rate:
        gate_failures.append(f"incorrect_assignment_rate {gt_res['incorrect_assignment_rate']} > {args.max_incorrect_rate}")

    ledger: dict[str, Any] = {}
    if args.smas02_bench:
        bp = Path(args.smas02_bench)
        if not bp.is_file():
            gate_failures.append(f"smas02_bench_missing:{bp}")
        else:
            ledger["smas02_bench"] = json.loads(bp.read_text(encoding="utf-8"))
    if args.hw_vs_sw_json:
        hp = Path(args.hw_vs_sw_json)
        if not hp.is_file():
            gate_failures.append(f"hw_vs_sw_json_missing:{hp}")
        else:
            ledger["hw_vs_sw_diff"] = json.loads(hp.read_text(encoding="utf-8"))
    if args.regression_jsons:
        regs = []
        for p in args.regression_jsons:
            rp = Path(p)
            if not rp.is_file():
                gate_failures.append(f"regression_json_missing:{rp}")
            else:
                regs.append(json.loads(rp.read_text(encoding="utf-8")))
        ledger["regression_matrices"] = regs

    report = {
        "quality_gate_passed": len(gate_failures) == 0,
        "status": "passed" if len(gate_failures) == 0 else "failed_or_incomplete",
        "gate_failures": gate_failures,
        "attribution_quality": agg,
        "ground_truth": gt_res,
        "benchmark_ledger": ledger,
    }
    out_s = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(out_s + "\n", encoding="utf-8")
    print(out_s)
    return 0 if report["quality_gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

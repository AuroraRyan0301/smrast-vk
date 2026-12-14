#!/usr/bin/env python3
"""Real-trace HW Vulkan vs SW SmRast Differential Replay Verifier (P1-08 / P2-06).

Compares matching rendered PPM frames and schema-v2 TapFrameManifest JSON files
produced by `smrast_replay --icd <hw>` vs `smrast_replay --icd <sw>`.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

SMTAP01_MAGIC = 0x0031305041544D53  # "SMTAP01\0"


def read_smtap_plane(path: Path) -> tuple[int, int, int, bytes]:
    raw = path.read_bytes()
    if len(raw) < 40:
        raise ValueError(f"Truncated SMTAP01 header in {path} ({len(raw)}B)")
    magic, _fid, _rp, _att, w, h, _vkf, bpp = struct.unpack_from("<QQIIIIII", raw, 0)
    if magic != SMTAP01_MAGIC:
        raise ValueError(f"Invalid SMTAP01 magic in {path}: 0x{magic:016x}")
    exp = 40 + w * h * bpp
    if bpp == 0 or len(raw) != exp:
        raise ValueError(f"SMTAP01 payload size mismatch in {path}: got {len(raw)}, expected {exp}")
    return w, h, bpp, raw[40:]


def read_ppm(path: Path) -> tuple[int, int, bytes]:
    raw = path.read_bytes()
    idx = 0
    tokens: list[bytes] = []
    n = len(raw)
    while len(tokens) < 4 and idx < n:
        while idx < n and raw[idx] in b" \t\r\n":
            idx += 1
        if idx < n and raw[idx] == ord("#"):
            while idx < n and raw[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < n and raw[idx] not in b" \t\r\n":
            idx += 1
        tokens.append(raw[start:idx])
    if len(tokens) < 4 or tokens[0] != b"P6" or tokens[3] != b"255":
        raise ValueError(f"Unsupported PPM header in {path}: {tokens!r}")
    w, h = int(tokens[1]), int(tokens[2])
    if idx < n and raw[idx] in b" \t\r\n":
        idx += 1
    pix = raw[idx : idx + w * h * 3]
    if len(pix) != w * h * 3:
        raise ValueError(f"Truncated PPM payload in {path}: got {len(pix)}, expected {w * h * 3}")
    return w, h, pix


def compare_ppm(hw_p: Path, sw_p: Path) -> dict[str, Any]:
    w1, h1, b1 = read_ppm(hw_p)
    w2, h2, b2 = read_ppm(sw_p)
    if (w1, h1) != (w2, h2):
        return {"ok": False, "error": f"resolution_mismatch {(w1, h1)} vs {(w2, h2)}"}
    n = len(b1)
    # Fast pure-Python stride-sampled or full comparison using memoryview/bytes
    sq_err = 0
    abs_err = 0
    exact = 0
    mean_hw = 0
    mean_sw = 0
    hist = [0] * 256
    max_err = 0
    for a, b in zip(b1, b2):
        mean_hw += a
        mean_sw += b
        d = a - b
        if d == 0:
            exact += 1
            hist[0] += 1
        else:
            ad = -d if d < 0 else d
            abs_err += ad
            sq_err += ad * ad
            hist[ad] += 1
            if ad > max_err:
                max_err = ad
    p99_target = int(math.ceil(0.99 * max(n, 1)))
    cum = 0
    p99_err = 0
    for val, cnt in enumerate(hist):
        cum += cnt
        if cum >= p99_target:
            p99_err = val
            break
    mse = sq_err / max(n, 1)
    mae = abs_err / max(n, 1)
    psnr = 99.0 if mse == 0.0 else (10.0 * math.log10((255.0 * 255.0) / mse))
    return {
        "ok": True,
        "width": w1,
        "height": h1,
        "mean_hw": round(mean_hw / max(n, 1), 3),
        "mean_sw": round(mean_sw / max(n, 1), 3),
        "mae": round(mae, 4),
        "rmse": round(math.sqrt(mse), 4),
        "psnr_db": round(psnr, 2),
        "p99_abs_err": p99_err,
        "max_abs_err": max_err,
        "exact_channel_ratio": round(exact / max(n, 1), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="HW vs SW differential replay verifier")
    ap.add_argument("--hw-dir", required=True)
    ap.add_argument("--sw-dir", required=True)
    ap.add_argument("--hw-tap-dir", default="")
    ap.add_argument("--sw-tap-dir", default="")
    ap.add_argument("--min-psnr-db", type=float, default=20.0)
    ap.add_argument("--max-p99-err", type=int, default=255)
    ap.add_argument("--max-abs-err", type=int, default=255)
    ap.add_argument("--require-nonempty-fg", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    hw_dir = Path(args.hw_dir)
    sw_dir = Path(args.sw_dir)
    hw_ppms = sorted(hw_dir.glob("*.ppm"))
    report: dict[str, Any] = {"hw_dir": str(hw_dir), "sw_dir": str(sw_dir), "frames": [], "manifests": [], "ok": True}

    if not hw_ppms:
        report["ok"] = False
        report["error"] = "no_hw_ppm_frames"
        print(json.dumps(report, indent=2))
        return 2

    for hp in hw_ppms:
        sp = sw_dir / hp.name
        if not sp.exists():
            report["frames"].append({"file": hp.name, "ok": False, "error": "missing_sw_ppm"})
            report["ok"] = False
            continue
        res = compare_ppm(hp, sp)
        res["file"] = hp.name
        if (
            not res.get("ok")
            or res.get("psnr_db", 0.0) < args.min_psnr_db
            or res.get("p99_abs_err", 0) > args.max_p99_err
            or res.get("max_abs_err", 0) > args.max_abs_err
        ):
            res["ok"] = False
            report["ok"] = False
        report["frames"].append(res)

    if args.hw_tap_dir or args.sw_tap_dir:
        if not (args.hw_tap_dir and args.sw_tap_dir):
            report["ok"] = False
            report["error"] = "both_hw_and_sw_tap_dirs_required"
        else:
            htd, std = Path(args.hw_tap_dir), Path(args.sw_tap_dir)
            hw_manifests = sorted(htd.glob("f*_manifest.json")) if htd.is_dir() else []
            if not hw_manifests:
                report["ok"] = False
                report["manifests"].append({"ok": False, "error": "no_hw_manifests_found"})
            for hm in hw_manifests:
                sm = std / hm.name
                entry: dict[str, Any] = {"file": hm.name, "plane_checks": []}
                if not sm.is_file():
                    entry["ok"] = False
                    entry["error"] = "missing_sw_manifest"
                    report["ok"] = False
                else:
                    hj = json.loads(hm.read_text(encoding="utf-8"))
                    sj = json.loads(sm.read_text(encoding="utf-8"))
                    h_planes = hj.get("planes", [])
                    s_planes = sj.get("planes", [])
                    schema_ok = (
                        hj.get("schema_version") == sj.get("schema_version") == 2
                        and hj.get("backend") == "hw_vulkan"
                        and sj.get("backend") == "sw_smrast"
                        and hj.get("resolution") == sj.get("resolution")
                        and len(h_planes) > 0
                        and [p["name"] for p in h_planes] == [p["name"] for p in s_planes]
                    )
                    planes_ok = True
                    for hp_meta, sp_meta in zip(h_planes, s_planes):
                        hp_f = htd / str(hp_meta.get("path", ""))
                        sp_f = std / str(sp_meta.get("path", ""))
                        pchk: dict[str, Any] = {"name": hp_meta.get("name"), "path": hp_meta.get("path")}
                        if not hp_f.is_file() or not sp_f.is_file():
                            pchk["ok"] = False
                            pchk["error"] = "missing_plane_file"
                            planes_ok = False
                        elif hp_f.name.endswith((".bin", ".r32ui")):
                            try:
                                hw_w, hw_h, hw_bpp, hw_pay = read_smtap_plane(hp_f)
                                sw_w, sw_h, sw_bpp, sw_pay = read_smtap_plane(sp_f)
                                if (hw_w, hw_h, hw_bpp) != (sw_w, sw_h, sw_bpp):
                                    pchk["ok"] = False
                                    pchk["error"] = "plane_header_mismatch"
                                    planes_ok = False
                                else:
                                    same = (hw_pay == sw_pay)
                                    pchk["byte_exact"] = same
                                    if not same and hw_bpp in (1, 4, 8):
                                        n_el = hw_w * hw_h
                                        mism = sum(
                                            1 for off in range(0, len(hw_pay), hw_bpp)
                                            if hw_pay[off : off + hw_bpp] != sw_pay[off : off + hw_bpp]
                                        )
                                        ratio = round(mism / max(n_el, 1), 6)
                                        pchk["mismatch_ratio"] = ratio
                                    # R3-10: Exact ID/mask planes MUST match bit-for-bit (never sign ok=True on 100% wrong IDs!)
                                    exact_id_plane = str(hp_meta.get("name", "")) in (
                                        "draw_id", "asset_id", "canonical_group_ref", "provenance", "confidence"
                                    )
                                    if exact_id_plane and not same:
                                        pchk["ok"] = False
                                        pchk["error"] = f"exact_id_mismatch (ratio={pchk.get('mismatch_ratio', 1.0)})"
                                        planes_ok = False
                                    else:
                                        pchk["ok"] = True
                            except Exception as exc:
                                pchk["ok"] = False
                                pchk["error"] = str(exc)
                                planes_ok = False
                        else:
                            pchk["ok"] = hp_f.stat().st_size > 0 and sp_f.stat().st_size > 0
                            if not pchk["ok"]:
                                pchk["error"] = "empty_plane_file"
                                planes_ok = False
                        entry["plane_checks"].append(pchk)

                    hw_fg = int(hj.get("metrics", {}).get("foreground_pixels", 0))
                    sw_fg = int(sj.get("metrics", {}).get("foreground_pixels", 0))
                    fg_ok = (not args.require_nonempty_fg) or (hw_fg > 0 and sw_fg > 0)
                    entry.update({
                        "ok": schema_ok and planes_ok and fg_ok,
                        "schema_ok": schema_ok,
                        "planes_ok": planes_ok,
                        "fg_ok": fg_ok,
                        "hw_backend": hj.get("backend"),
                        "sw_backend": sj.get("backend"),
                        "resolution": hj.get("resolution"),
                        "hw_fg_px": hw_fg,
                        "sw_fg_px": sw_fg,
                    })
                    if not entry["ok"]:
                        report["ok"] = False
                report["manifests"].append(entry)

    out_s = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(out_s + "\n", encoding="utf-8")
    print(out_s)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

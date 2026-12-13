#!/usr/bin/env python3
"""Real-trace HW Vulkan vs SW SmRast Differential Replay Verifier (P1-08 / P2-06).

Compares matching rendered PPM frames and schema-v2 TapFrameManifest JSON files
produced by `smrast_replay --icd <hw>` vs `smrast_replay --icd <sw>`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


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
    # Use chunks for speed without requiring numpy
    for a, b in zip(b1, b2):
        mean_hw += a
        mean_sw += b
        d = a - b
        if d == 0:
            exact += 1
        else:
            abs_err += -d if d < 0 else d
            sq_err += d * d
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
        "exact_channel_ratio": round(exact / max(n, 1), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="HW vs SW differential replay verifier")
    ap.add_argument("--hw-dir", required=True)
    ap.add_argument("--sw-dir", required=True)
    ap.add_argument("--hw-tap-dir", default="")
    ap.add_argument("--sw-tap-dir", default="")
    ap.add_argument("--min-psnr-db", type=float, default=20.0)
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
        if not res.get("ok") or res.get("psnr_db", 0.0) < args.min_psnr_db:
            report["ok"] = False
        report["frames"].append(res)

    if args.hw_tap_dir and args.sw_tap_dir:
        htd, std = Path(args.hw_tap_dir), Path(args.sw_tap_dir)
        for hm in sorted(htd.glob("f*_manifest.json")):
            sm = std / hm.name
            entry: dict[str, Any] = {"file": hm.name}
            if not sm.exists():
                entry["ok"] = False
                entry["error"] = "missing_sw_manifest"
                report["ok"] = False
            else:
                hj = json.loads(hm.read_text(encoding="utf-8"))
                sj = json.loads(sm.read_text(encoding="utf-8"))
                schema_ok = (
                    hj.get("schema_version") == sj.get("schema_version") == 2
                    and hj.get("backend") == "hw_vulkan"
                    and sj.get("backend") == "sw_smrast"
                    and hj.get("resolution") == sj.get("resolution")
                    and [p["name"] for p in hj.get("planes", [])] == [p["name"] for p in sj.get("planes", [])]
                )
                entry.update({
                    "ok": schema_ok,
                    "hw_backend": hj.get("backend"),
                    "sw_backend": sj.get("backend"),
                    "resolution": hj.get("resolution"),
                    "hw_fg_px": hj.get("metrics", {}).get("foreground_pixels", 0),
                    "sw_fg_px": sj.get("metrics", {}).get("foreground_pixels", 0),
                })
                if not schema_ok:
                    report["ok"] = False
            report["manifests"].append(entry)

    out_s = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(out_s + "\n", encoding="utf-8")
    print(out_s)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

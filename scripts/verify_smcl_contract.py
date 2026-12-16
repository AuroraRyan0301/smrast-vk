#!/usr/bin/env python3
"""Fail-closed frozen SMCL v4 contract trace verifier (HW and/or SW)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_ppm_rgb(p: Path) -> tuple[int, int, bytes]:
    data = p.read_bytes()
    i1 = data.index(b"\n") + 1
    if data[:i1].strip() != b"P6":
        raise ValueError(f"{p}: not P6 PPM")
    i2 = data.index(b"\n", i1) + 1
    w, h = (int(x) for x in data[i1:i2].split())
    i3 = data.index(b"\n", i2) + 1
    rgb = data[i3:]
    if len(rgb) != w * h * 3:
        raise ValueError(f"{p}: expected {w*h*3} bytes, got {len(rgb)}")
    return w, h, rgb


def _run_backend(
    name: str,
    replay_bin: Path,
    fixture_dir: Path,
    build_dir: Path,
    icd: str,
    gpu: int,
    frames: list[int],
    work_dir: Path,
    cache_dir: Path,
    timeout_s: int,
) -> dict[str, Any]:
    out_dir = work_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    mfr_path = out_dir / "mfr.json"
    env = os.environ.copy()
    env.update({
        "SMRAST_RING_STRICT": "1",
        "SMRAST_STRICT_NO_DROP": "1",
        "SMRAST_SHADER_DIR": str(build_dir.resolve()),
        "SMRAST_SHADER_CACHE_DIR": str(cache_dir.resolve()),
    })
    cmd = [
        str(replay_bin), str(fixture_dir),
        "--icd", icd,
        "--gpu", str(gpu),
        "--render", str(out_dir),
        "--max-frames", str(max(frames)),
        "--dump-from", str(min(frames)),
        "--mfr-json", str(mfr_path),
    ]
    cp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    res: dict[str, Any] = {"ok": False, "rc": cp.returncode, "out_dir": str(out_dir)}
    if cp.returncode != 0:
        res["error"] = "replay_nonzero"
        res["tail"] = (cp.stdout + "\n" + cp.stderr)[-1200:]
        return res
    if not mfr_path.is_file():
        res["error"] = "missing_mfr_json"
        res["tail"] = (cp.stdout + "\n" + cp.stderr)[-1200:]
        return res
    mfr = json.loads(mfr_path.read_text(encoding="utf-8"))
    st = mfr.get("stats", {})
    res["telemetry"] = {
        "bda_exact": int(st.get("bda_exact", 0)),
        "bda_reloc": int(st.get("bda_reloc", 0)),
        "img_ovl_dedicated": int(st.get("img_ovl_dedicated", 0)),
        "pipe_fail": int(st.get("pipe_fail", 0)),
        "decode_errors": int(st.get("decode_errors", 0)),
        "submit_fail": int(st.get("submit_fail", 0)),
        "dropped_draws": int(mfr.get("dropped_draws", 0)),
        "tcs_fail_count": int(mfr.get("tcs_fail_count", 0)),
    }
    res["ppm_sha256"] = {}
    res["ppm_paths"] = {}
    for fid in frames:
        pp = out_dir / f"replay_f{fid:06d}.ppm"
        if not pp.is_file():
            res["error"] = f"missing_ppm_{pp.name}"
            return res
        res["ppm_sha256"][str(fid)] = _sha256(pp)
        res["ppm_paths"][str(fid)] = pp
    res["ok"] = True
    return res


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Verify frozen SMCL v4 contract trace")
    ap.add_argument("--fixture", default=str(repo / "tests" / "fixtures" / "smcl_contract"))
    ap.add_argument("--build-dir", default=str(repo / "build"))
    ap.add_argument("--hw-icd", default="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")
    ap.add_argument("--sw-icd", default="")
    ap.add_argument("--mode", choices=("both", "hw", "sw"), default="both")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    fixture = Path(args.fixture).resolve()
    manifest_p = fixture / "manifest.json"
    if not manifest_p.is_file():
        print(json.dumps({"ok": False, "error": f"missing manifest: {manifest_p}"}))
        return 2
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    # 1. Verify frozen input file hashes
    file_errors: list[str] = []
    for rel, meta in manifest["files"].items():
        fp = fixture / rel
        if not fp.is_file():
            file_errors.append(f"missing:{rel}")
            continue
        if fp.stat().st_size != int(meta["bytes"]):
            file_errors.append(f"size:{rel}:{fp.stat().st_size}!={meta['bytes']}")
            continue
        got = _sha256(fp)
        if got != meta["sha256"]:
            file_errors.append(f"sha256:{rel}:{got}!={meta['sha256']}")
    if file_errors:
        print(json.dumps({"ok": False, "error": "fixture_integrity_failed", "details": file_errors}, indent=2))
        return 2

    bdir = Path(args.build_dir).resolve()
    replay_bin = bdir / "smrast_replay"
    sw_icd = args.sw_icd or str(bdir / "libvulkan_smrast.so")
    if not replay_bin.is_file():
        print(json.dumps({"ok": False, "error": f"missing {replay_bin}"}))
        return 2

    frames: list[int] = [int(x) for x in manifest["frames"]]
    exp = manifest["expected"]
    exp_w, exp_h = int(manifest["resolution"][0]), int(manifest["resolution"][1])

    work_dir = Path(tempfile.mkdtemp(prefix="smrast_smcl_contract_"))
    try:
        cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (work_dir / "cache")
        backends: dict[str, dict[str, Any]] = {}
        all_ok = True
        run_list = []
        if args.mode in ("both", "hw"):
            run_list.append(("hw", args.hw_icd, exp["hw_ppm_sha256"]))
        if args.mode in ("both", "sw"):
            run_list.append(("sw", sw_icd, exp["sw_ppm_sha256"]))

        for name, icd, exp_hashes in run_list:
            r = _run_backend(name, replay_bin, fixture, bdir, icd, args.gpu, frames, work_dir, cache_dir, args.timeout)
            checks: list[str] = []
            if r["ok"]:
                t = r["telemetry"]
                if t["bda_exact"] + t["bda_reloc"] < int(exp["min_bda_used"]):
                    checks.append(f"bda_used={t['bda_exact']+t['bda_reloc']}<{exp['min_bda_used']}")
                for k in ("pipe_fail", "decode_errors", "submit_fail", "dropped_draws", "tcs_fail_count"):
                    if t[k] > int(exp[f"max_{k}"]):
                        checks.append(f"{k}={t[k]}>{exp[f'max_{k}']}")
                for fid in frames:
                    sf = str(fid)
                    w, h, _ = _load_ppm_rgb(r["ppm_paths"][sf])
                    if (w, h) != (exp_w, exp_h):
                        checks.append(f"f{fid}_res={w}x{h}!={exp_w}x{exp_h}")
                    got_h = r["ppm_sha256"][sf]
                    if got_h != exp_hashes[sf]:
                        checks.append(f"f{fid}_sha256={got_h}!={exp_hashes[sf]}")
            if checks:
                r["ok"] = False
                r["failures"] = checks
            if not r["ok"]:
                all_ok = False
            backends[name] = {k: v for k, v in r.items() if k != "ppm_paths"}

        hw_vs_sw: dict[str, Any] = {}
        if "hw" in backends and "sw" in backends and backends["hw"].get("rc") == 0 and backends["sw"].get("rc") == 0:
            for fid in frames:
                hp = work_dir / "hw" / f"replay_f{fid:06d}.ppm"
                sp = work_dir / "sw" / f"replay_f{fid:06d}.ppm"
                if hp.is_file() and sp.is_file():
                    _, _, hb = _load_ppm_rgb(hp)
                    _, _, sb = _load_ppm_rgb(sp)
                    mx = max((abs(a - b) for a, b in zip(hb, sb)), default=0)
                    nz = sum(1 for a, b in zip(hb, sb) if a != b)
                    hw_vs_sw[str(fid)] = {"nz_bytes": nz, "max_lsb": mx}
                    if mx > int(exp["max_sw_vs_hw_lsb"]):
                        all_ok = False
                        hw_vs_sw[str(fid)]["ok"] = False

        report = {
            "ok": all_ok,
            "fixture_files": len(manifest["files"]),
            "mode": args.mode,
            "gpu": args.gpu,
            "backends": backends,
        }
        if hw_vs_sw:
            report["hw_vs_sw"] = hw_vs_sw
        txt = json.dumps(report, indent=2)
        if args.out_json:
            Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if all_ok else 1
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

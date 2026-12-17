#!/usr/bin/env python3
"""Fail-closed HW Vulkan vs SW SmRast replay multi-channel export verifier.

Validates GBuffer MRTs (albedo/color), depth (D24_UNORM/D16_UNORM/D32_SFLOAT),
auto-detected normal (matching primary RP in gbuf_meta.json), pre-UI color,
ID-pass draw_id, player/instance mask (--tap-hide-auto), Track B asset-MRT
manifest + identity/evidence planes, and OpenEXR Multi-Part Cryptomatte bundles.

Can be used either:
  1. End-to-end on real traces (default): runs `smrast_replay` on HW and SW ICDs
     for each selected case with `SMRAST_RING_STRICT=1` and `SMRAST_MQ_SYNC_FRAME=0`.
  2. Directly on pre-exported directories (`--verify-dirs`), used by unit tests
     and custom trace runs.

Any missing required file/plane, corrupt header, resolution/RP mismatch, empty
foreground/mask (when required), ring overflow, or accuracy regression exits
non-zero.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback only on minimal hosts
    np = None

SMTAP01_MAGIC = 0x0031305041544D53  # "SMTAP01\0"
NO_DRAW_ID = 0xFFFFFFFF
EXR_MAGIC = 0x01312F76
EXR_FLAG_MULTIPART = 0x1000
REQUIRED_EXR_PARTS = {"identity", "evidence", "crypto_asset"}
MANIFEST_EXACT_PLANES = ("draw_id", "asset_id", "canonical_group_ref", "provenance", "confidence")
U8_FORMATS = {9, 13, 37, 43, 44, 50, 58}
D16_FORMATS = {124, 128}
D24_FORMATS = {125, 129}
D32F_FORMATS = {126, 130}
LOG_ERROR_RE = re.compile(r"Ring '.*' overflow|VK_ERROR_DEVICE_LOST|\[smrast_replay\] ERROR:|\[replay\] ERROR:")


@dataclass
class Thresholds:
    min_rgb_psnr_db: float = 45.0
    min_gbuf_psnr_db: float = 45.0
    min_preui_psnr_db: float = 40.0
    max_hdr_mismatch: float = 0.005
    max_packed_mismatch: float = 0.01
    max_d24_diff: int = 16
    max_d24_gt1_ratio: float = 0.001
    max_s8_diff_ratio: float = 0.0001
    max_d16_diff: int = 2
    max_d32_fdiff: float = 1e-5
    max_manifest_id_mismatch: float = 0.0
    max_idpass_mismatch: float = 0.0001
    max_mask_mismatch: float = 0.0001
    min_gbuf_colors: int = 2


@dataclass
class Requirements:
    require_rgb: bool = True
    require_gbuf: bool = False
    require_depth: bool = False
    require_normal: bool = False
    require_preui: bool = False
    require_drawid: bool = False
    require_mask: bool = False
    require_nonempty_mask: bool = False
    require_manifest: bool = False
    require_exr: bool = False
    require_nonempty_fg: bool = True
    expected_primary_rp: int | None = None


@dataclass
class GameCase:
    name: str
    trace_dirname: str
    frame: int
    roi: str = ""
    expected_primary_rp: int | None = None
    pcache_candidates: tuple[str, ...] = ()
    cache_candidates: tuple[str, ...] = ()


GAME_CASES: dict[str, GameCase] = {
    "wuwa": GameCase(
        name="wuwa",
        trace_dirname="wuwa_solaris_world_tour",
        frame=200,
        roi="1300,200,1919,560,0.004",
        expected_primary_rp=2,
        pcache_candidates=(
            "/workspace/smrast_prof_4gpu/lc0_wuwa_19df.pcache",
        ),
        cache_candidates=(
            "/workspace/smrast_prof_4gpu/cache_lc0_wuwa",
            "/workspace/smrast_prof_4gpu/cache_6000d",
        ),
    ),
    "acu": GameCase(
        name="acu",
        trace_dirname="acu_paris_v42",
        frame=1000,
        roi="",
        expected_primary_rp=15,
        cache_candidates=(
            "/workspace/smrast_prof_4gpu/cache_lc0_acu",
        ),
    ),
}


def read_smtap(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 40:
        raise ValueError(f"truncated SMTAP01 header ({len(raw)}B)")
    magic, fid, rp, att, w, h, vkf, bpp = struct.unpack_from("<QQIIIIII", raw, 0)
    if magic != SMTAP01_MAGIC:
        raise ValueError(f"invalid SMTAP01 magic 0x{magic:016x}")
    exp = 40 + w * h * bpp
    if w == 0 or h == 0 or bpp == 0 or len(raw) != exp:
        raise ValueError(f"SMTAP01 size mismatch: got {len(raw)}, expected {exp} ({w}x{h} bpp={bpp})")
    return {"fid": fid, "rp": rp, "att": att, "w": w, "h": h, "fmt": vkf, "bpp": bpp, "payload": raw[40:]}


def read_ppm(path: Path) -> tuple[int, int, bytes]:
    raw = path.read_bytes()
    idx = 0
    n = len(raw)
    toks: list[bytes] = []
    while len(toks) < 4 and idx < n:
        while idx < n and raw[idx] in b" \t\r\n":
            idx += 1
        if idx < n and raw[idx] == ord("#"):
            while idx < n and raw[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < n and raw[idx] not in b" \t\r\n":
            idx += 1
        toks.append(raw[start:idx])
    if len(toks) < 4 or toks[0] != b"P6" or toks[3] != b"255":
        raise ValueError(f"unsupported PPM header: {toks!r}")
    w, h = int(toks[1]), int(toks[2])
    if idx < n and raw[idx] in b" \t\r\n":
        idx += 1
    pix = raw[idx : idx + w * h * 3]
    if len(pix) != w * h * 3:
        raise ValueError(f"truncated PPM payload: got {len(pix)}, expected {w * h * 3}")
    return w, h, pix


def parse_exr_multipart(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    if len(data) < 16:
        raise ValueError(f"truncated EXR ({len(data)}B)")
    magic, vf = struct.unpack_from("<II", data, 0)
    if magic != EXR_MAGIC:
        raise ValueError(f"invalid EXR magic 0x{magic:08x}")
    if (vf & 0xFF) != 2 or (vf & EXR_FLAG_MULTIPART) == 0:
        raise ValueError(f"expected OpenEXR v2 multi-part, got version_field=0x{vf:x}")

    def read_cstr(pos: int) -> tuple[bytes, int]:
        end = data.find(b"\x00", pos)
        if end < 0:
            raise ValueError("unterminated EXR C-string")
        return data[pos:end], end + 1

    off = 8
    parts: list[dict[str, Any]] = []
    while True:
        if off >= len(data):
            raise ValueError("unexpected EOF in EXR part headers")
        if data[off] == 0:
            off += 1
            break
        part: dict[str, Any] = {"name": "", "size": None, "channels": []}
        while True:
            if off >= len(data):
                raise ValueError("unexpected EOF in EXR attribute list")
            if data[off] == 0:
                off += 1
                break
            aname, off = read_cstr(off)
            atype, off = read_cstr(off)
            if off + 4 > len(data):
                raise ValueError("truncated EXR attribute size")
            (asz,) = struct.unpack_from("<I", data, off)
            off += 4
            if off + asz > len(data):
                raise ValueError(f"truncated EXR attribute {aname!r}")
            aval = data[off : off + asz]
            off += asz
            if aname == b"name" and atype == b"string":
                part["name"] = aval.decode("utf-8", errors="strict")
            elif aname == b"dataWindow" and atype == b"box2i" and asz == 16:
                x0, y0, x1, y1 = struct.unpack("<iiii", aval)
                part["size"] = [x1 - x0 + 1, y1 - y0 + 1]
            elif aname == b"channels" and atype == b"chlist":
                co = 0
                chans: list[str] = []
                while co < len(aval) and aval[co] != 0:
                    cend = aval.find(b"\x00", co)
                    if cend < 0 or cend + 17 > len(aval):
                        raise ValueError("truncated EXR chlist entry")
                    chans.append(aval[co:cend].decode("utf-8", errors="strict"))
                    co = cend + 17
                part["channels"] = chans
        if not part["name"] or part["size"] is None or not part["channels"]:
            raise ValueError(f"incomplete EXR part header: {part}")
        parts.append(part)
    if not parts or off >= len(data):
        raise ValueError("EXR missing parts or pixel chunk table")
    return parts


def _u8_psnr(a: bytes, b: bytes) -> tuple[float, int, int, int]:
    if np is not None:
        va = np.frombuffer(a, dtype=np.uint8)
        vb = np.frombuffer(b, dtype=np.uint8)
        d = np.abs(va.astype(np.int16) - vb.astype(np.int16))
        mse = float(np.mean(d.astype(np.float64) ** 2)) if d.size else 0.0
        mx = int(d.max()) if d.size else 0
        p99 = int(np.percentile(d, 99)) if d.size else 0
        nz = int(np.count_nonzero(d))
    else:
        sq = mx = nz = 0
        hist = [0] * 256
        for x, y in zip(a, b):
            ad = x - y if x >= y else y - x
            hist[ad] += 1
            if ad:
                nz += 1
                sq += ad * ad
                if ad > mx:
                    mx = ad
        n = max(len(a), 1)
        mse = sq / n
        tgt = int(math.ceil(0.99 * n))
        cum = p99 = 0
        for v, c in enumerate(hist):
            cum += c
            if cum >= tgt:
                p99 = v
                break
    psnr = 99.99 if mse == 0.0 else round(10.0 * math.log10((255.0 * 255.0) / mse), 2)
    return psnr, p99, mx, nz


def _elem_mismatch(a: bytes, b: bytes, bpp: int) -> int:
    if a == b:
        return 0
    if np is not None and bpp in (1, 2, 4, 8):
        dt = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[bpp]
        return int(np.count_nonzero(np.frombuffer(a, dt) != np.frombuffer(b, dt)))
    return sum(1 for off in range(0, len(a), bpp) if a[off : off + bpp] != b[off : off + bpp])


def compare_color_plane(ha: dict[str, Any], sb: dict[str, Any], min_psnr: float, th: Thresholds) -> dict[str, Any]:
    fmt, bpp, w, h = ha["fmt"], ha["bpp"], ha["w"], ha["h"]
    res: dict[str, Any] = {"w": w, "h": h, "fmt": fmt, "bpp": bpp}
    if (w, h, fmt, bpp) != (sb["w"], sb["h"], sb["fmt"], sb["bpp"]):
        return {**res, "ok": False, "error": f"header_mismatch sw=({sb['w']},{sb['h']},fmt={sb['fmt']},bpp={sb['bpp']})"}
    pa, pb = ha["payload"], sb["payload"]
    if pa == pb:
        return {**res, "ok": True, "byte_exact": True, "psnr_db": 99.99}

    if fmt in U8_FORMATS:
        psnr, p99, mx, nz = _u8_psnr(pa, pb)
        res.update(psnr_db=psnr, p99=p99, max=mx, diff_bytes=nz, ok=(psnr >= min_psnr))
    elif fmt == 64:  # A2B10G10R10_UNORM_PACK32
        if np is not None:
            va = np.frombuffer(pa, np.uint32)
            vb = np.frombuffer(pb, np.uint32)
            mse = 0.0
            for sh in (0, 10, 20):
                d = ((va >> sh) & 1023).astype(np.float64) - ((vb >> sh) & 1023).astype(np.float64)
                mse += float(np.mean((d / 1023.0) ** 2)) / 3.0
        else:
            sq = 0.0
            n = w * h
            for (xa,), (xb,) in zip(struct.iter_unpack("<I", pa), struct.iter_unpack("<I", pb)):
                for sh in (0, 10, 20):
                    d = ((xa >> sh) & 1023) - ((xb >> sh) & 1023)
                    sq += (d / 1023.0) ** 2
            mse = sq / max(n * 3, 1)
        psnr = 99.99 if mse == 0.0 else round(10.0 * math.log10(1.0 / mse), 2)
        res.update(psnr_db=psnr, ok=(psnr >= min_psnr))
    elif fmt == 77:  # R16G16_UNORM
        if np is not None:
            va = np.frombuffer(pa, np.uint16).astype(np.float64) / 65535.0
            vb = np.frombuffer(pb, np.uint16).astype(np.float64) / 65535.0
            mse = float(np.mean((va - vb) ** 2))
        else:
            sq = 0.0
            for (xa,), (xb,) in zip(struct.iter_unpack("<H", pa), struct.iter_unpack("<H", pb)):
                sq += ((xa - xb) / 65535.0) ** 2
            mse = sq / max(w * h * 2, 1)
        psnr = 99.99 if mse == 0.0 else round(10.0 * math.log10(1.0 / mse), 2)
        res.update(psnr_db=psnr, ok=(psnr >= min_psnr))
    elif fmt in (76, 97, 100, 109):  # R16F / RGBA16F / R32F / RGBA32F
        if np is not None:
            dt = np.float16 if fmt in (76, 97) else np.float32
            va = np.frombuffer(pa, dt).astype(np.float32)
            vb = np.frombuffer(pb, dt).astype(np.float32)
            fa, fb = np.isfinite(va), np.isfinite(vb)
            fin_ok = bool(np.array_equal(fa, fb))
            both = fa & fb
            diff_r = float(np.count_nonzero(va[both] != vb[both])) / max(va.size, 1)
            mx = float(np.max(np.abs(va[both] - vb[both]))) if np.any(both) else 0.0
        else:
            code = "<e" if fmt in (76, 97) else "<f"
            es = 2 if fmt in (76, 97) else 4
            tot = len(pa) // es
            nz = 0
            mx = 0.0
            fin_ok = True
            for (xa,), (xb,) in zip(struct.iter_unpack(code, pa), struct.iter_unpack(code, pb)):
                if math.isfinite(xa) != math.isfinite(xb):
                    fin_ok = False
                elif math.isfinite(xa) and xa != xb:
                    nz += 1
                    mx = max(mx, abs(xa - xb))
            diff_r = nz / max(tot, 1)
        res.update(finite_match=fin_ok, diff_ratio=round(diff_r, 6), max_fdiff=mx,
                   ok=(fin_ok and diff_r <= th.max_hdr_mismatch))
    else:
        mism = _elem_mismatch(pa, pb, bpp)
        ratio = mism / max(w * h, 1)
        res.update(diff_ratio=round(ratio, 6), ok=(ratio <= th.max_packed_mismatch))
    if not res["ok"]:
        res.setdefault("error", "threshold_exceeded")
    return res


def compare_depth_plane(ha: dict[str, Any], sb: dict[str, Any], th: Thresholds) -> dict[str, Any]:
    fmt, bpp, w, h = ha["fmt"], ha["bpp"], ha["w"], ha["h"]
    res: dict[str, Any] = {"w": w, "h": h, "fmt": fmt, "bpp": bpp}
    if (w, h, fmt, bpp) != (sb["w"], sb["h"], sb["fmt"], sb["bpp"]):
        return {**res, "ok": False, "error": "header_mismatch"}
    pa, pb = ha["payload"], sb["payload"]
    n = max(w * h, 1)
    if fmt in D24_FORMATS:
        if np is not None:
            va = np.frombuffer(pa, np.uint32)
            vb = np.frombuffer(pb, np.uint32)
            dd = np.abs((va & 0xFFFFFF).astype(np.int32) - (vb & 0xFFFFFF).astype(np.int32))
            mx = int(dd.max())
            gt1 = int(np.count_nonzero(dd > 1))
            s8d = int(np.count_nonzero((va >> 24) != (vb >> 24))) if fmt == 129 else 0
        else:
            mx = gt1 = s8d = 0
            for (xa,), (xb,) in zip(struct.iter_unpack("<I", pa), struct.iter_unpack("<I", pb)):
                d = abs((xa & 0xFFFFFF) - (xb & 0xFFFFFF))
                if d > mx:
                    mx = d
                if d > 1:
                    gt1 += 1
                if fmt == 129 and (xa >> 24) != (xb >> 24):
                    s8d += 1
        gt1_r, s8_r = gt1 / n, s8d / n
        ok = (mx <= th.max_d24_diff and gt1_r <= th.max_d24_gt1_ratio and s8_r <= th.max_s8_diff_ratio)
        res.update(d24_max=mx, d24_gt1=gt1, s8_diff=s8d, ok=ok)
    elif fmt in D16_FORMATS:
        if np is not None:
            dd = np.abs(np.frombuffer(pa, np.uint16).astype(np.int32) - np.frombuffer(pb, np.uint16).astype(np.int32))
            mx = int(dd.max())
        else:
            mx = max(abs(xa - xb) for (xa,), (xb,) in zip(struct.iter_unpack("<H", pa), struct.iter_unpack("<H", pb)))
        res.update(d16_max=mx, ok=(mx <= th.max_d16_diff))
    elif fmt in D32F_FORMATS:
        if np is not None:
            va = np.frombuffer(pa, np.float32)
            vb = np.frombuffer(pb, np.float32)
            fa, fb = np.isfinite(va), np.isfinite(vb)
            fin_ok = bool(np.array_equal(fa, fb))
            both = fa & fb
            mx = float(np.max(np.abs(va[both] - vb[both]))) if np.any(both) else 0.0
        else:
            mx = 0.0
            fin_ok = True
            for (xa,), (xb,) in zip(struct.iter_unpack("<f", pa), struct.iter_unpack("<f", pb)):
                if math.isfinite(xa) != math.isfinite(xb):
                    fin_ok = False
                elif math.isfinite(xa):
                    mx = max(mx, abs(xa - xb))
        res.update(finite_match=fin_ok, max_fdiff=mx, ok=(fin_ok and mx <= th.max_d32_fdiff))
    else:
        return {**res, "ok": False, "error": f"unsupported_depth_fmt_{fmt}"}
    if not res["ok"]:
        res.setdefault("error", "depth_threshold_exceeded")
    return res


def compare_id_plane(
    hp: Path, sp: Path, max_mismatch: float, *, require_nonempty_draw: bool = False,
    require_u8_mask: bool = False, require_nonempty_mask: bool = False,
) -> dict[str, Any]:
    if not hp.is_file() or not sp.is_file():
        return {"ok": False, "error": f"missing_file (hw={hp.is_file()}, sw={sp.is_file()})"}
    try:
        ha, sb = read_smtap(hp), read_smtap(sp)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    w, h, fmt, bpp = ha["w"], ha["h"], ha["fmt"], ha["bpp"]
    if (w, h, fmt, bpp) != (sb["w"], sb["h"], sb["fmt"], sb["bpp"]):
        return {"ok": False, "error": "header_mismatch"}
    if require_u8_mask and bpp != 1:
        return {"ok": False, "error": f"expected bpp=1 mask, got {bpp}"}
    n = max(w * h, 1)
    mism = _elem_mismatch(ha["payload"], sb["payload"], bpp)
    ratio = mism / n
    res: dict[str, Any] = {"w": w, "h": h, "fmt": fmt, "bpp": bpp, "diff_px": mism, "mismatch_ratio": round(ratio, 8), "byte_exact": mism == 0}
    ok = ratio <= max_mismatch
    if require_nonempty_draw:
        if bpp != 4:
            return {**res, "ok": False, "error": f"expected bpp=4 drawid, got {bpp}"}
        if np is not None:
            hfg = int(np.count_nonzero(np.frombuffer(ha["payload"], np.uint32) != NO_DRAW_ID))
            sfg = int(np.count_nonzero(np.frombuffer(sb["payload"], np.uint32) != NO_DRAW_ID))
        else:
            hfg = sum(1 for (x,) in struct.iter_unpack("<I", ha["payload"]) if x != NO_DRAW_ID)
            sfg = sum(1 for (x,) in struct.iter_unpack("<I", sb["payload"]) if x != NO_DRAW_ID)
        res.update(hw_fg_px=hfg, sw_fg_px=sfg)
        if hfg == 0 or sfg == 0:
            ok = False
            res["error"] = "empty_drawid_foreground"
    if require_u8_mask:
        if np is not None:
            hnz = int(np.count_nonzero(np.frombuffer(ha["payload"], np.uint8)))
            snz = int(np.count_nonzero(np.frombuffer(sb["payload"], np.uint8)))
        else:
            hnz = sum(1 for b in ha["payload"] if b)
            snz = sum(1 for b in sb["payload"] if b)
        res.update(hw_mask_px=hnz, sw_mask_px=snz)
        if require_nonempty_mask and (hnz == 0 or snz == 0):
            ok = False
            res["error"] = "empty_player_mask"
    if not ok:
        res.setdefault("error", f"mismatch_ratio {ratio:.8f} > {max_mismatch:.8f}")
    res["ok"] = ok
    return res


def verify_export_dirs(
    hw_rgb: Path | None, sw_rgb: Path | None, hw_tap: Path, sw_tap: Path,
    frame: int, req: Requirements, th: Thresholds,
) -> dict[str, Any]:
    pfx = f"f{frame:06d}"
    checks: dict[str, Any] = {}
    ok = True

    def record(key: str, val: dict[str, Any]) -> None:
        nonlocal ok
        checks[key] = val
        if not val.get("ok"):
            ok = False

    # 1. RGB beauty PPM
    if req.require_rgb:
        if hw_rgb is None or sw_rgb is None or not hw_rgb.is_dir() or not sw_rgb.is_dir():
            record("rgb", {"ok": False, "error": "missing_rgb_dirs"})
        else:
            ppms = sorted(hw_rgb.glob(f"*{pfx}*.ppm"))
            if not ppms:
                record("rgb", {"ok": False, "error": f"no_hw_ppm_matching_{pfx}"})
            else:
                hp = ppms[0]
                sp = sw_rgb / hp.name
                if not sp.is_file():
                    record("rgb", {"ok": False, "error": f"missing_sw_ppm_{hp.name}"})
                else:
                    try:
                        w1, h1, b1 = read_ppm(hp)
                        w2, h2, b2 = read_ppm(sp)
                        if (w1, h1) != (w2, h2):
                            record("rgb", {"ok": False, "error": "resolution_mismatch"})
                        else:
                            psnr, p99, mx, _ = _u8_psnr(b1, b2)
                            record("rgb", {"file": hp.name, "w": w1, "h": h1, "psnr_db": psnr, "p99": p99, "max": mx, "ok": psnr >= th.min_rgb_psnr_db})
                    except Exception as exc:
                        record("rgb", {"ok": False, "error": str(exc)})

    # 2. GBuffer meta, color MRTs, depth, and auto-detected normal
    hm_meta = hw_tap / f"{pfx}_gbuf_meta.json"
    sm_meta = sw_tap / f"{pfx}_gbuf_meta.json"
    primary_rp: int | None = None
    primary_w = primary_h = 0
    if req.require_gbuf or req.require_depth or req.require_normal:
        if not hm_meta.is_file() or not sm_meta.is_file():
            record("gbuf_meta", {"ok": False, "error": f"missing_gbuf_meta (hw={hm_meta.is_file()}, sw={sm_meta.is_file()})"})
        else:
            try:
                hj = json.loads(hm_meta.read_text(encoding="utf-8"))
                sj = json.loads(sm_meta.read_text(encoding="utf-8"))
            except Exception as exc:
                record("gbuf_meta", {"ok": False, "error": f"invalid_json: {exc}"})
                hj = sj = None
            if hj is not None and sj is not None:
                same_keys = (
                    hj.get("rp_idx") == sj.get("rp_idx")
                    and hj.get("width") == sj.get("width")
                    and hj.get("height") == sj.get("height")
                    and hj.get("normal_att") == sj.get("normal_att")
                    and hj.get("color_count") == sj.get("color_count")
                    and hj.get("color_fmts") == sj.get("color_fmts")
                    and isinstance(hj.get("rp_idx"), int)
                    and int(hj.get("width", 0)) > 0
                    and int(hj.get("height", 0)) > 0
                )
                rp_ok = (req.expected_primary_rp is None) or (hj.get("rp_idx") == req.expected_primary_rp)
                cc_ok = int(hj.get("color_count", 0)) >= th.min_gbuf_colors
                record("gbuf_meta", {
                    "rp_idx": hj.get("rp_idx"), "width": hj.get("width"), "height": hj.get("height"),
                    "normal_att": hj.get("normal_att"), "color_count": hj.get("color_count"),
                    "ok": same_keys and rp_ok and cc_ok,
                    **({} if same_keys and rp_ok and cc_ok else {"error": f"meta_mismatch same={same_keys} rp_ok={rp_ok} cc_ok={cc_ok}"}),
                })
                if isinstance(hj.get("rp_idx"), int):
                    primary_rp = int(hj["rp_idx"])
                    primary_w = int(hj.get("width", 0))
                    primary_h = int(hj.get("height", 0))
                    cc = int(hj.get("color_count", 0))
                    tfm_list = hj.get("color_fmts", [])
                    if req.require_gbuf:
                        for k in range(cc):
                            fmt = tfm_list[k] if k < len(tfm_list) else None
                            hp = hw_tap / f"{pfx}_rp{primary_rp:03d}_gbuf_col{k}_fmt{fmt}.bin"
                            sp = sw_tap / hp.name
                            if not hp.is_file() or not sp.is_file():
                                record(f"gbuf_col{k}", {"ok": False, "error": f"missing {hp.name} (hw={hp.is_file()}, sw={sp.is_file()})"})
                            else:
                                try:
                                    record(f"gbuf_col{k}", compare_color_plane(read_smtap(hp), read_smtap(sp), th.min_gbuf_psnr_db, th))
                                except Exception as exc:
                                    record(f"gbuf_col{k}", {"ok": False, "error": str(exc)})
                    if req.require_depth:
                        dfiles = sorted(hw_tap.glob(f"{pfx}_rp{primary_rp:03d}_gbuf_depth_fmt*.bin"))
                        if not dfiles:
                            record("gbuf_depth", {"ok": False, "error": f"missing_depth_for_rp{primary_rp:03d}"})
                        else:
                            hp = dfiles[0]
                            sp = sw_tap / hp.name
                            if not sp.is_file():
                                record("gbuf_depth", {"ok": False, "error": f"missing_sw_{hp.name}"})
                            else:
                                try:
                                    ha, sb = read_smtap(hp), read_smtap(sp)
                                    dr = compare_depth_plane(ha, sb, th)
                                    if (ha["w"], ha["h"]) != (primary_w, primary_h):
                                        dr.update(ok=False, error="depth_dim_mismatch_vs_meta")
                                    record("gbuf_depth", dr)
                                except Exception as exc:
                                    record("gbuf_depth", {"ok": False, "error": str(exc)})
                    natt = int(hj.get("normal_att", -1))
                    if req.require_normal:
                        if natt < 0 or natt >= len(tfm_list):
                            record("gbuf_normal", {"ok": False, "error": f"no_normal_att_selected ({natt})"})
                        else:
                            nfmt = tfm_list[natt]
                            hp = hw_tap / f"{pfx}_gbuf_normal_fmt{nfmt}.bin"
                            sp = sw_tap / hp.name
                            if not hp.is_file() or not sp.is_file():
                                record("gbuf_normal", {"ok": False, "error": f"missing {hp.name} (hw={hp.is_file()}, sw={sp.is_file()})"})
                            else:
                                try:
                                    ha, sb = read_smtap(hp), read_smtap(sp)
                                    nr = compare_color_plane(ha, sb, th.min_gbuf_psnr_db, th)
                                    if ha["rp"] != primary_rp or sb["rp"] != primary_rp or (ha["w"], ha["h"]) != (primary_w, primary_h):
                                        nr.update(ok=False, error=f"normal_rp_or_dim_mismatch got rp={ha['rp']}/{sb['rp']} {ha['w']}x{ha['h']} exp rp={primary_rp} {primary_w}x{primary_h}")
                                    record("gbuf_normal", nr)
                                except Exception as exc:
                                    record("gbuf_normal", {"ok": False, "error": str(exc)})

    # 3. Pre-UI color
    if req.require_preui:
        pfiles = sorted(hw_tap.glob(f"{pfx}_rp*_preui_fmt*.bin"))
        if not pfiles:
            record("preui", {"ok": False, "error": "missing_preui"})
        else:
            hp = pfiles[-1]
            sp = sw_tap / hp.name
            if not sp.is_file():
                record("preui", {"ok": False, "error": f"missing_sw_{hp.name}"})
            else:
                try:
                    record("preui", compare_color_plane(read_smtap(hp), read_smtap(sp), th.min_preui_psnr_db, th))
                except Exception as exc:
                    record("preui", {"ok": False, "error": str(exc)})

    # 4. ID-Pass draw_id
    if req.require_drawid:
        if primary_rp is not None:
            dfiles = [hw_tap / f"{pfx}_rp{primary_rp:03d}_gbuf_drawid_fmt98.bin"]
            if not dfiles[0].is_file():
                dfiles = sorted(hw_tap.glob(f"{pfx}_rp*_gbuf_drawid_fmt98.bin"))
        else:
            dfiles = sorted(hw_tap.glob(f"{pfx}_rp*_gbuf_drawid_fmt98.bin"))
        if not dfiles or not dfiles[0].is_file():
            record("idpass_drawid", {"ok": False, "error": "missing_idpass_drawid"})
        else:
            hp = dfiles[0]
            record("idpass_drawid", compare_id_plane(hp, sw_tap / hp.name, th.max_idpass_mismatch, require_nonempty_draw=req.require_nonempty_fg))

    # 5. Player / instance mask
    if req.require_mask:
        hp = hw_tap / f"{pfx}_player_mask.bin"
        record("player_mask", compare_id_plane(hp, sw_tap / hp.name, th.max_mask_mismatch,
                                               require_u8_mask=True, require_nonempty_mask=req.require_nonempty_mask))

    # 6. Track B Asset-MRT manifest + OpenEXR Multi-Part
    if req.require_manifest or req.require_exr:
        hm = hw_tap / f"{pfx}_manifest.json"
        sm = sw_tap / f"{pfx}_manifest.json"
        if not hm.is_file() or not sm.is_file():
            record("manifest", {"ok": False, "error": f"missing_manifest (hw={hm.is_file()}, sw={sm.is_file()})"})
        else:
            try:
                hj = json.loads(hm.read_text(encoding="utf-8"))
                sj = json.loads(sm.read_text(encoding="utf-8"))
            except Exception as exc:
                record("manifest", {"ok": False, "error": f"invalid_json: {exc}"})
                hj = sj = None
            if hj is not None and sj is not None:
                h_planes = hj.get("planes", [])
                s_planes = sj.get("planes", [])
                schema_ok = (
                    hj.get("schema_version") == sj.get("schema_version") == 2
                    and hj.get("backend") == "hw_vulkan"
                    and sj.get("backend") == "sw_smrast"
                    and hj.get("resolution") == sj.get("resolution")
                    and len(h_planes) > 0
                    and [p.get("name") for p in h_planes] == [p.get("name") for p in s_planes]
                )
                hw_fg = int(hj.get("metrics", {}).get("foreground_pixels", 0))
                sw_fg = int(sj.get("metrics", {}).get("foreground_pixels", 0))
                fg_ok = (not req.require_nonempty_fg) or (hw_fg > 0 and sw_fg > 0 and hw_fg == sw_fg)
                record("manifest", {"schema_ok": schema_ok, "hw_fg_px": hw_fg, "sw_fg_px": sw_fg,
                                    "resolution": hj.get("resolution"), "ok": schema_ok and fg_ok})
                exp_res = hj.get("resolution")
                saw_exr = False
                for hp_meta in h_planes:
                    pname = str(hp_meta.get("name", ""))
                    ppath = str(hp_meta.get("path", ""))
                    hpf, spf = hw_tap / ppath, sw_tap / ppath
                    if pname in MANIFEST_EXACT_PLANES:
                        record(f"plane_{pname}", compare_id_plane(hpf, spf, th.max_manifest_id_mismatch))
                    elif pname == "exr_multipart_cryptomatte" or ppath.endswith(".exr"):
                        saw_exr = True
                        if not hpf.is_file() or not spf.is_file():
                            record("exr_bundle", {"ok": False, "error": f"missing_exr (hw={hpf.is_file()}, sw={spf.is_file()})"})
                        else:
                            try:
                                hparts = parse_exr_multipart(hpf)
                                sparts = parse_exr_multipart(spf)
                                hnames = {p["name"] for p in hparts}
                                snames = {p["name"] for p in sparts}
                                parts_ok = (
                                    REQUIRED_EXR_PARTS.issubset(hnames)
                                    and hnames == snames
                                    and hparts == sparts
                                    and all(p["size"] == exp_res for p in hparts)
                                )
                                record("exr_bundle", {
                                    "parts": [p["name"] for p in hparts],
                                    "hw_bytes": hpf.stat().st_size, "sw_bytes": spf.stat().st_size,
                                    "ok": parts_ok,
                                    **({} if parts_ok else {"error": f"exr_part_mismatch hw={hparts} sw={sparts} exp_res={exp_res}"}),
                                })
                            except Exception as exc:
                                record("exr_bundle", {"ok": False, "error": str(exc)})
                if req.require_exr and not saw_exr:
                    record("exr_bundle", {"ok": False, "error": "manifest_missing_exr_plane"})

    det_keys = {"gbuf_meta", "gbuf_depth", "gbuf_normal", "idpass_drawid", "player_mask",
                "manifest", "exr_bundle", "asset_id", "group_ref", "draws_jsonl"}
    nondet_keys = {"preui", "rgb"}
    deterministic_planes: dict[str, Any] = {}
    nondeterministic_planes: dict[str, Any] = {}
    for k, v in checks.items():
        if k in nondet_keys:
            nondeterministic_planes[k] = v
        elif k in det_keys or k.startswith("gbuf_col") or k.startswith("asset_") or k.startswith("id_"):
            deterministic_planes[k] = v
        else:
            deterministic_planes[k] = v
    det_ok = all(bool(v.get("ok")) for v in deterministic_planes.values())
    nondet_ok = all(bool(v.get("ok")) for v in nondeterministic_planes.values())
    return {
        "ok": ok,
        "frame": frame,
        "checks": checks,
        "deterministic_ok": det_ok,
        "nondeterministic_ok": nondet_ok,
        "deterministic_planes": deterministic_planes,
        "nondeterministic_planes": nondeterministic_planes,
    }


def _seed_cache(src_candidates: tuple[str, ...], dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for raw in src_candidates:
        src = Path(raw)
        if not src.is_dir():
            continue
        for sub in ("pcache", "spv", "ptx_cubin"):
            sdir = src / sub
            if not sdir.is_dir():
                continue
            for item in sdir.rglob("*"):
                if not item.is_file():
                    continue
                rel = item.relative_to(src)
                tp = dst / rel
                if tp.exists():
                    continue
                try:
                    tp.parent.mkdir(parents=True, exist_ok=True)
                    if sub == "pcache":
                        shutil.copy2(item, tp)
                    else:
                        try:
                            os.link(item, tp)
                        except OSError:
                            shutil.copy2(item, tp)
                except OSError:
                    pass


def _run_replay(
    rp_bin: Path, trace: Path, icd: str, gpu: int, frame: int,
    rgb_dir: Path, tap_dir: Path, extra_args: list[str],
    pcache: str, env: dict[str, str], timeout_s: int,
) -> dict[str, Any]:
    rgb_dir.mkdir(parents=True, exist_ok=True)
    tap_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(rp_bin), str(trace), "--icd", icd, "--gpu", str(gpu),
        "--render", str(rgb_dir), "--max-frames", str(frame), "--dump-frames", str(frame),
        "--tap-dir", str(tap_dir), "--tap-frames", str(frame),
    ]
    if pcache:
        cmd += ["--pcache", pcache]
    cmd += extra_args
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    dt = round(time.perf_counter() - t0, 2)
    combined = cp.stdout + "\n" + cp.stderr
    bad = LOG_ERROR_RE.findall(combined)
    ok = (cp.returncode == 0 and not bad)
    res: dict[str, Any] = {"rc": cp.returncode, "sec": dt, "ok": ok}
    if bad:
        res["log_errors"] = bad[:5]
    if not ok:
        res["tail"] = "\n".join(combined.splitlines()[-15:])
    return res


def run_game_case(
    case: GameCase, trace: Path, rp_bin: Path, build_dir: Path,
    hw_icd: str, sw_icd: str, gpu: int, work_dir: Path,
    extra_cache: str, pcache_override: str, th: Thresholds, timeout_s: int,
) -> dict[str, Any]:
    cache_dir = work_dir / f"cache_{case.name}"
    cands = (extra_cache,) + case.cache_candidates if extra_cache else case.cache_candidates
    _seed_cache(cands, cache_dir)
    pcache_seed = ""
    if not pcache_override:
        for p_cand in case.pcache_candidates:
            if Path(p_cand).is_file():
                pcache_seed = p_cand
                break

    base_env = os.environ.copy()
    hw_env = {**base_env, "SMRAST_MQ_SYNC_FRAME": "0"}
    sw_env = {
        **base_env,
        "SMRAST_MQ_SYNC_FRAME": "0",
        "SMRAST_RING_STRICT": "1",
        "SMRAST_SHADER_DIR": str(build_dir.resolve()),
        "SMRAST_SHADER_CACHE_DIR": str(cache_dir.resolve()),
    }

    sub_results: dict[str, Any] = {}
    all_ok = True

    # Mode A: GBuffer + depth + normal + pre-UI + ID-pass (+ optional player mask)
    id_args = ["--tap-gbuf", "auto", "--tap-preui", "auto"]
    if case.roi:
        id_args += ["--tap-hide-auto", case.roi, "--tap-mask-only"]
    else:
        id_args += ["--tap-id-pass"]
    id_req = Requirements(
        require_rgb=True, require_gbuf=True, require_depth=True, require_normal=True,
        require_preui=True, require_drawid=True,
        require_mask=bool(case.roi), require_nonempty_mask=bool(case.roi),
        expected_primary_rp=case.expected_primary_rp,
    )
    # Mode B: GBuffer + Track B Asset-MRT + OpenEXR Multi-Part + manifest
    am_args = ["--tap-gbuf", "auto", "--tap-asset-mrt", "--tap-format", "both"]
    am_req = Requirements(
        require_rgb=True, require_gbuf=True, require_depth=True, require_normal=True,
        require_manifest=True, require_exr=True, require_nonempty_fg=True,
        expected_primary_rp=case.expected_primary_rp,
    )

    def _isolated_pcache(dst: Path) -> str:
        if pcache_override:
            return pcache_override
        if not pcache_seed:
            return ""
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pcache_seed, dst)
        return str(dst)

    for mode, m_args, req in (("id_pass", id_args, id_req), ("asset_mrt", am_args, am_req)):
        mdir = work_dir / f"{case.name}_{mode}"
        hw_pc = _isolated_pcache(mdir / "hw_seed.pcache")
        sw_pc = _isolated_pcache(mdir / "sw_seed.pcache")
        hw_r = _run_replay(rp_bin, trace, hw_icd, gpu, case.frame, mdir / "hw_rgb", mdir / "hw_tap", m_args, hw_pc, hw_env, timeout_s)
        sw_r = _run_replay(rp_bin, trace, sw_icd, gpu, case.frame, mdir / "sw_rgb", mdir / "sw_tap", m_args, sw_pc, sw_env, timeout_s)
        if hw_r["ok"] and sw_r["ok"]:
            ver = verify_export_dirs(mdir / "hw_rgb", mdir / "sw_rgb", mdir / "hw_tap", mdir / "sw_tap", case.frame, req, th)
        else:
            ver = {"ok": False, "error": "replay_failed"}
        mok = hw_r["ok"] and sw_r["ok"] and ver["ok"]
        if not mok:
            all_ok = False
        sub_results[mode] = {"ok": mok, "hw": hw_r, "sw": sw_r, "verify": ver}

    return {"case": case.name, "trace": str(trace), "frame": case.frame, "ok": all_ok, "modes": sub_results}


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-closed HW vs SW replay export verifier")
    ap.add_argument("--verify-dirs", action="store_true", help="Verify pre-exported HW/SW directories")
    ap.add_argument("--hw-rgb", default="")
    ap.add_argument("--sw-rgb", default="")
    ap.add_argument("--hw-tap", default="")
    ap.add_argument("--sw-tap", default="")
    ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--no-require-rgb", action="store_true")
    ap.add_argument("--require-gbuf", action="store_true")
    ap.add_argument("--require-depth", action="store_true")
    ap.add_argument("--require-normal", action="store_true")
    ap.add_argument("--require-preui", action="store_true")
    ap.add_argument("--require-drawid", action="store_true")
    ap.add_argument("--require-mask", action="store_true")
    ap.add_argument("--require-nonempty-mask", action="store_true")
    ap.add_argument("--require-manifest", action="store_true")
    ap.add_argument("--require-exr", action="store_true")
    ap.add_argument("--expected-primary-rp", type=int, default=-1)

    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--hw-icd", default="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")
    ap.add_argument("--sw-icd", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cases", default="all", help="Comma-separated case names (wuwa,acu) or 'all'")
    ap.add_argument("--trace-roots", nargs="+", default=[
        "/workspace/smrast_prof_4gpu/traces",
        "/workspace/smrast_bench/calllogs",
        "/workspace/smrast_cap/calllogs",
    ])
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--pcache", default="")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--max-manifest-id-mismatch", type=float, default=0.0)
    ap.add_argument("--max-idpass-mismatch", type=float, default=0.0001)
    args = ap.parse_args()

    th = Thresholds(
        max_manifest_id_mismatch=args.max_manifest_id_mismatch,
        max_idpass_mismatch=args.max_idpass_mismatch,
    )

    if args.verify_dirs:
        if not args.hw_tap or not args.sw_tap:
            print(json.dumps({"ok": False, "error": "--hw-tap and --sw-tap required"}))
            return 2
        req = Requirements(
            require_rgb=not args.no_require_rgb,
            require_gbuf=args.require_gbuf,
            require_depth=args.require_depth,
            require_normal=args.require_normal,
            require_preui=args.require_preui,
            require_drawid=args.require_drawid,
            require_mask=args.require_mask or args.require_nonempty_mask,
            require_nonempty_mask=args.require_nonempty_mask,
            require_manifest=args.require_manifest,
            require_exr=args.require_exr,
            expected_primary_rp=(None if args.expected_primary_rp < 0 else args.expected_primary_rp),
        )
        rep = verify_export_dirs(
            Path(args.hw_rgb) if args.hw_rgb else None,
            Path(args.sw_rgb) if args.sw_rgb else None,
            Path(args.hw_tap), Path(args.sw_tap), args.frame, req, th,
        )
        txt = json.dumps(rep, indent=2)
        if args.out_json:
            Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if rep["ok"] else 1

    bdir = Path(args.build_dir)
    rp_bin = bdir / "smrast_replay"
    sw_icd = args.sw_icd or str((bdir / "libvulkan_smrast.so").resolve())
    if not rp_bin.is_file() or not Path(sw_icd).is_file() or not Path(args.hw_icd).is_file():
        print(json.dumps({"ok": False, "error": f"missing binary/ICD rp={rp_bin} sw={sw_icd} hw={args.hw_icd}"}))
        return 2

    explicit = args.cases != "all"
    wanted = list(GAME_CASES.keys()) if not explicit else [c.strip() for c in args.cases.split(",") if c.strip()]
    for name in wanted:
        if name not in GAME_CASES:
            print(json.dumps({"ok": False, "error": f"unknown case {name!r}, valid={sorted(GAME_CASES)}"}))
            return 2

    resolved: list[tuple[GameCase, Path]] = []
    missing: list[str] = []
    for name in wanted:
        case = GAME_CASES[name]
        found = next((Path(r) / case.trace_dirname for r in args.trace_roots if (Path(r) / case.trace_dirname).is_dir()), None)
        if found is None:
            missing.append(f"{name} ({case.trace_dirname})")
        else:
            resolved.append((case, found))

    if explicit and missing:
        print(json.dumps({"ok": False, "error": "missing_requested_traces", "missing": missing}))
        return 2
    if not resolved:
        print(json.dumps({"ok": False, "error": "no_traces_found", "trace_roots": args.trace_roots}))
        return 2

    work_dir = Path(tempfile.mkdtemp(prefix="smrast_replay_export_"))
    try:
        results = []
        all_ok = True
        for case, trace in resolved:
            r = run_game_case(case, trace, rp_bin, bdir, args.hw_icd, sw_icd, args.gpu, work_dir,
                              args.cache_dir, args.pcache, th, args.timeout)
            results.append(r)
            if not r["ok"]:
                all_ok = False
        report = {"ok": all_ok, "gpu": args.gpu, "cases_run": len(results), "results": results}
        if missing:
            report["skipped_absent_traces"] = missing
        txt = json.dumps(report, indent=2)
        if args.out_json:
            Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if all_ok else 1
    finally:
        if not args.keep_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            print(f"[verify_replay_export] kept work_dir={work_dir}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())

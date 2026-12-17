#!/usr/bin/env python3
"""Offline fail-closed unit tests for scripts/verify_replay_export.py and --tap-hide-auto CLI."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VERIFY = REPO / "scripts" / "verify_replay_export.py"
REPLAY = REPO / "build" / "smrast_replay"
SMTAP01_MAGIC = 0x0031305041544D53
EXR_MAGIC = 0x01312F76


def _write_smtap(path: Path, fid: int, rp: int, att: int, w: int, h: int, fmt: int, bpp: int, payload: bytes) -> None:
    hdr = struct.pack("<QQIIIIII", SMTAP01_MAGIC, fid, rp, att, w, h, fmt, bpp)
    path.write_bytes(hdr + payload)


def _write_ppm(path: Path, w: int, h: int, rgb: bytes) -> None:
    path.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + rgb)


def _make_exr_multipart(w: int, h: int, part_names: tuple[str, ...] = ("identity", "evidence", "crypto_asset")) -> bytes:
    buf = bytearray(struct.pack("<II", EXR_MAGIC, 2 | 0x1000))
    for name in part_names:
        nb = name.encode("utf-8")
        buf += b"name\x00string\x00" + struct.pack("<I", len(nb)) + nb
        buf += b"dataWindow\x00box2i\x00" + struct.pack("<Iiiii", 16, 0, 0, w - 1, h - 1)
        ch = b"R\x00" + struct.pack("<iiii", 0, 0, 1, 1) + b"\x00"
        buf += b"channels\x00chlist\x00" + struct.pack("<I", len(ch)) + ch
        buf += b"\x00"
    buf += b"\x00"
    buf += b"\x00" * 16  # placeholder offset table / payload
    return bytes(buf)


def _populate_valid_pair(root: Path, fid: int = 5, rp: int = 2, w: int = 4, h: int = 4) -> None:
    n = w * h
    pfx = f"f{fid:06d}"
    for sub in ("hw_rgb", "sw_rgb", "hw_tap", "sw_tap"):
        (root / sub).mkdir(exist_ok=True)
    rgb = bytes([80, 120, 200] * n)
    _write_ppm(root / "hw_rgb" / f"replay_{pfx}.ppm", w, h, rgb)
    _write_ppm(root / "sw_rgb" / f"replay_{pfx}.ppm", w, h, rgb)

    meta = {
        "frame_id": fid, "rp_idx": rp, "width": w, "height": h,
        "normal_att": 1, "color_count": 3, "color_fmts": [37, 64, 97],
        "normal_votes": [0, 8, 0, 0, 0, 0, 0, 0], "packed_velocity_votes": [0] * 8,
    }
    manifest = {
        "schema_version": 2, "frame_id": fid, "resolution": [w, h],
        "metrics": {"total_pixels": n, "foreground_pixels": n, "background_or_sky_pixels": 0},
        "planes": [
            {"name": "asset_id", "path": f"{pfx}_asset_id_fmt110.bin"},
            {"name": "draw_id", "path": f"{pfx}_gbuf_drawid_fmt98.bin"},
            {"name": "canonical_group_ref", "path": f"{pfx}_canonical_group_ref.r32ui"},
            {"name": "provenance", "path": f"{pfx}_provenance_r8ui.bin"},
            {"name": "confidence", "path": f"{pfx}_confidence_r8ui.bin"},
            {"name": "exr_multipart_cryptomatte", "path": f"{pfx}_bundle.exr"},
        ],
    }
    col0 = bytes([100, 150, 200, 255] * n)
    col1 = struct.pack(f"<{n}I", *([(512 << 20) | (512 << 10) | 512 | (3 << 30)] * n))
    col2 = struct.pack(f"<{n * 4}e", *([0.25, 0.5, 0.75, 1.0] * n))
    depth = struct.pack(f"<{n}I", *([12345] * n))
    drawid = struct.pack(f"<{n}I", *([16] * n))
    mask = bytes([0, 255] * (n // 2))
    exr = _make_exr_multipart(w, h)

    for side, backend in (("hw_tap", "hw_vulkan"), ("sw_tap", "sw_smrast")):
        d = root / side
        (d / f"{pfx}_gbuf_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (d / f"{pfx}_manifest.json").write_text(json.dumps({**manifest, "backend": backend}), encoding="utf-8")
        _write_smtap(d / f"{pfx}_rp{rp:03d}_gbuf_col0_fmt37.bin", fid, rp, 0, w, h, 37, 4, col0)
        _write_smtap(d / f"{pfx}_rp{rp:03d}_gbuf_col1_fmt64.bin", fid, rp, 1, w, h, 64, 4, col1)
        _write_smtap(d / f"{pfx}_rp{rp:03d}_gbuf_col2_fmt97.bin", fid, rp, 2, w, h, 97, 8, col2)
        _write_smtap(d / f"{pfx}_rp{rp:03d}_gbuf_depth_fmt129.bin", fid, rp, 0xFFFF, w, h, 129, 4, depth)
        _write_smtap(d / f"{pfx}_gbuf_normal_fmt64.bin", fid, rp, 1, w, h, 64, 4, col1)
        _write_smtap(d / f"{pfx}_rp010_preui_fmt50.bin", fid, 10, 0xFFFE, w, h, 50, 4, col0)
        _write_smtap(d / f"{pfx}_rp{rp:03d}_gbuf_drawid_fmt98.bin", fid, rp, 0xFFFD, w, h, 98, 4, drawid)
        _write_smtap(d / f"{pfx}_player_mask.bin", fid, rp, 0xFFFC, w, h, 9, 1, mask)
        _write_smtap(d / f"{pfx}_asset_id_fmt110.bin", fid, rp, 0xFFFA, w, h, 110, 8, struct.pack(f"<{n}Q", *([42] * n)))
        _write_smtap(d / f"{pfx}_gbuf_drawid_fmt98.bin", fid, rp, 0xFFFB, w, h, 98, 4, drawid)
        _write_smtap(d / f"{pfx}_canonical_group_ref.r32ui", fid, rp, 0xFFF9, w, h, 98, 4, struct.pack(f"<{n}I", *([7] * n)))
        _write_smtap(d / f"{pfx}_provenance_r8ui.bin", fid, rp, 0xFFF8, w, h, 13, 1, bytes([1] * n))
        _write_smtap(d / f"{pfx}_confidence_r8ui.bin", fid, rp, 0xFFF7, w, h, 13, 1, bytes([255] * n))
        (d / f"{pfx}_bundle.exr").write_bytes(exr)


def _run_verify(root: Path, fid: int = 5, rp: int = 2) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, str(VERIFY), "--verify-dirs", "--frame", str(fid),
            "--hw-rgb", str(root / "hw_rgb"), "--sw-rgb", str(root / "sw_rgb"),
            "--hw-tap", str(root / "hw_tap"), "--sw-tap", str(root / "sw_tap"),
            "--require-gbuf", "--require-depth", "--require-normal", "--require-preui",
            "--require-drawid", "--require-nonempty-mask", "--require-manifest", "--require-exr",
            "--expected-primary-rp", str(rp),
        ],
        capture_output=True, text=True,
    )


class TestReplayExportFailClosed(unittest.TestCase):
    def test_valid_full_export_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _populate_valid_pair(root)
            cp = _run_verify(root)
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
            self.assertTrue(json.loads(cp.stdout)["ok"])

    def test_rejects_normal_rp_or_resolution_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _populate_valid_pair(root)
            # Mimic half-res rp=1 normal overriding rp=2 primary GBuffer
            for side in ("hw_tap", "sw_tap"):
                _write_smtap(root / side / "f000005_gbuf_normal_fmt64.bin", 5, 1, 1, 2, 2, 64, 4, b"\x00" * 16)
            cp = _run_verify(root)
            self.assertNotEqual(cp.returncode, 0, cp.stdout)
            self.assertFalse(json.loads(cp.stdout)["checks"]["gbuf_normal"]["ok"])

    def test_rejects_dropped_drawid_and_asset_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _populate_valid_pair(root)
            bad = struct.pack("<16I", 0xFFFFFFFF, *([16] * 15))
            _write_smtap(root / "sw_tap" / "f000005_gbuf_drawid_fmt98.bin", 5, 2, 0xFFFB, 4, 4, 98, 4, bad)
            _write_smtap(root / "sw_tap" / "f000005_rp002_gbuf_drawid_fmt98.bin", 5, 2, 0xFFFD, 4, 4, 98, 4, bad)
            cp = _run_verify(root)
            self.assertNotEqual(cp.returncode, 0, cp.stdout)
            rep = json.loads(cp.stdout)
            self.assertFalse(rep["checks"]["plane_draw_id"]["ok"])
            self.assertFalse(rep["checks"]["idpass_drawid"]["ok"])

    def test_rejects_empty_mask_and_empty_drawid_and_missing_plane(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _populate_valid_pair(root)
            for side in ("hw_tap", "sw_tap"):
                _write_smtap(root / side / "f000005_player_mask.bin", 5, 2, 0xFFFC, 4, 4, 9, 1, b"\x00" * 16)
                _write_smtap(root / side / "f000005_rp002_gbuf_drawid_fmt98.bin", 5, 2, 0xFFFD, 4, 4, 98, 4, struct.pack("<16I", *([0xFFFFFFFF] * 16)))
            (root / "sw_tap" / "f000005_rp002_gbuf_col0_fmt37.bin").unlink()
            cp = _run_verify(root)
            self.assertNotEqual(cp.returncode, 0, cp.stdout)
            rep = json.loads(cp.stdout)
            self.assertFalse(rep["checks"]["player_mask"]["ok"])
            self.assertFalse(rep["checks"]["idpass_drawid"]["ok"])
            self.assertFalse(rep["checks"]["gbuf_col0"]["ok"])

    def test_rejects_depth_and_exr_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _populate_valid_pair(root)
            _write_smtap(root / "sw_tap" / "f000005_rp002_gbuf_depth_fmt129.bin", 5, 2, 0xFFFF, 4, 4, 129, 4, struct.pack("<16I", *([12400] * 16)))
            (root / "sw_tap" / "f000005_bundle.exr").write_bytes(_make_exr_multipart(4, 4, ("identity", "evidence")))
            cp = _run_verify(root)
            self.assertNotEqual(cp.returncode, 0, cp.stdout)
            rep = json.loads(cp.stdout)
            self.assertFalse(rep["checks"]["gbuf_depth"]["ok"])
            self.assertFalse(rep["checks"]["exr_bundle"]["ok"])

    def test_rejects_d32f_depth_error_and_truncated_smtap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _populate_valid_pair(root)
            (root / "hw_tap" / "f000005_rp002_gbuf_depth_fmt129.bin").unlink()
            (root / "sw_tap" / "f000005_rp002_gbuf_depth_fmt129.bin").unlink()
            _write_smtap(root / "hw_tap" / "f000005_rp002_gbuf_depth_fmt130.bin", 5, 2, 0xFFFF, 4, 4, 130, 4, struct.pack("<16f", *([0.001] * 16)))
            _write_smtap(root / "sw_tap" / "f000005_rp002_gbuf_depth_fmt130.bin", 5, 2, 0xFFFF, 4, 4, 130, 4, struct.pack("<16f", *([0.002] * 16)))
            (root / "sw_tap" / "f000005_rp010_preui_fmt50.bin").write_bytes(b"short")
            cp = _run_verify(root)
            self.assertNotEqual(cp.returncode, 0, cp.stdout)
            rep = json.loads(cp.stdout)
            self.assertFalse(rep["checks"]["gbuf_depth"]["ok"])
            self.assertFalse(rep["checks"]["preui"]["ok"])

    def test_cli_rejects_malformed_hide_auto_roi(self) -> None:
        if not REPLAY.is_file():
            self.fail(f"missing {REPLAY}; build smrast_replay first")
        for bad in ("0.3,0.2,0.7,0.9", "1,2,3,4abc", "1,2,3"):
            cp = subprocess.run([str(REPLAY), "/nonexistent_trace", "--tap-hide-auto", bad], capture_output=True, text=True)
            self.assertNotEqual(cp.returncode, 0, f"bad ROI {bad!r} accepted")
            self.assertIn("invalid --tap-hide-auto ROI", cp.stderr)

    def test_missing_explicit_trace_fails_closed(self) -> None:
        cp = subprocess.run([sys.executable, str(VERIFY), "--cases", "wuwa", "--trace-roots", "/nonexistent_smrast_root"], capture_output=True, text=True)
        self.assertNotEqual(cp.returncode, 0, cp.stdout)


    def test_splits_deterministic_and_nondeterministic_planes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _populate_valid_pair(root)
            # Corrupt only preui (nondeterministic post-process plane); deterministic planes must remain ok.
            _write_smtap(root / "sw_tap" / "f000005_rp010_preui_fmt50.bin", 5, 10, 0, 4, 4, 50, 4, bytes([0] * 64))
            cp = _run_verify(root)
            self.assertNotEqual(cp.returncode, 0, cp.stdout)
            rep = json.loads(cp.stdout)
            self.assertTrue(rep["deterministic_ok"], rep)
            self.assertFalse(rep["nondeterministic_ok"], rep)
            self.assertIn("gbuf_depth", rep["deterministic_planes"])
            self.assertIn("idpass_drawid", rep["deterministic_planes"])
            self.assertIn("preui", rep["nondeterministic_planes"])
            self.assertNotIn("preui", rep["deterministic_planes"])


if __name__ == "__main__":
    unittest.main()

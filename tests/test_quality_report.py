#!/usr/bin/env python3
"""Fail-closed regression tests for quality & HW-vs-SW differential gates (N15)."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QREP = REPO / "tools" / "smrast_quality_report.py"
DIFF = REPO / "scripts" / "hw_vs_sw_diff.py"
SMTAP01_MAGIC = 0x0031305041544D53


def _write_plane(path: Path, fid: int, w: int, h: int, bpp: int, payload: bytes) -> None:
    hdr = struct.pack("<QQIIIIII", SMTAP01_MAGIC, fid, 0, 0xFFFA, w, h, 110 if bpp == 8 else 98, bpp)
    path.write_bytes(hdr + payload)


def _write_ppm(path: Path, w: int, h: int, rgb: bytes) -> None:
    path.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + rgb)


def _write_manifest(d: Path, fid: int, backend: str, fg: int = 4) -> None:
    m = {
        "schema_version": 2,
        "backend": backend,
        "icd_path": "libvulkan.so.1" if backend == "hw_vulkan" else "libvulkan_smrast.so",
        "device_name": "test",
        "trace_dir": "trace",
        "frame_id": fid,
        "resolution": [2, 2],
        "snapshot": {"format": "SMAS02", "game_id": "test", "build_id": "b1"},
        "metrics": {
            "total_pixels": 4,
            "background_or_sky_pixels": 4 - fg,
            "foreground_pixels": fg,
            "fingerprint_available_pixels": fg,
            "candidate_hit_pixels": fg,
            "unique_candidate_pixels": fg,
            "verified_asset_pixels": fg,
            "verified_group_pixels": fg,
            "ambiguous_pixels": 0,
            "dynamic_gpu_rt_pixels": 0,
            "unsupported_pixels": 0,
            "unaccounted_pixels": 0,
        },
        "planes": [
            {"name": "asset_id", "path": f"f{fid:06d}_asset_id_fmt110.bin", "format": "VK_FORMAT_R64_UINT", "width": 2, "height": 2, "evidence": "unique_fingerprint_in_snapshot"},
            {"name": "draw_id", "path": f"f{fid:06d}_gbuf_drawid_fmt98.bin", "format": "VK_FORMAT_R32_UINT", "width": 2, "height": 2, "evidence": "verified_native_reference"},
        ],
    }
    (d / f"f{fid:06d}_manifest.json").write_text(json.dumps(m), encoding="utf-8")


class TestFailClosedGatesN15(unittest.TestCase):
    def test_quality_report_fails_closed_on_missing_gt_or_missing_planes_or_empty_fg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "tap"
            d.mkdir()
            _write_manifest(d, 1, "hw_vulkan", fg=4)
            # 1. Manifest-only without plane files MUST fail non-zero!
            cp = subprocess.run([sys.executable, str(QREP), "--tap-dirs", str(d)], capture_output=True, text=True)
            self.assertNotEqual(cp.returncode, 0, f"manifest-only passed: {cp.stdout}")
            rep = json.loads(cp.stdout)
            self.assertFalse(rep["quality_gate_passed"])

            # Write valid plane files -> should now pass without GT
            _write_plane(d / "f000001_asset_id_fmt110.bin", 1, 2, 2, 8, struct.pack("<4Q", 11, 11, 11, 11))
            _write_plane(d / "f000001_gbuf_drawid_fmt98.bin", 1, 2, 2, 4, struct.pack("<4I", 1, 1, 1, 1))
            cp_ok = subprocess.run([sys.executable, str(QREP), "--tap-dirs", str(d)], capture_output=True, text=True)
            self.assertEqual(cp_ok.returncode, 0, cp_ok.stdout)

            # 2. Explicitly requested missing --ground-truth file MUST fail non-zero!
            cp_gt = subprocess.run(
                [sys.executable, str(QREP), "--tap-dirs", str(d), "--ground-truth", str(Path(td) / "missing_gt.json")],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(cp_gt.returncode, 0, f"missing GT passed: {cp_gt.stdout}")

            # 3. Missing GT sample (frame 99 not present) MUST fail non-zero!
            gt_p = Path(td) / "gt.json"
            gt_p.write_text(json.dumps({"samples": [{"frame_id": 99, "x": 0, "y": 0, "expected_hash": "000000000000000b"}]}))
            cp_gt2 = subprocess.run(
                [sys.executable, str(QREP), "--tap-dirs", str(d), "--ground-truth", str(gt_p)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(cp_gt2.returncode, 0, f"missing GT sample passed: {cp_gt2.stdout}")

            # 4. --require-nonempty-fg with foreground_pixels == 0 MUST fail non-zero!
            d_empty = Path(td) / "tap_empty"
            d_empty.mkdir()
            _write_manifest(d_empty, 1, "hw_vulkan", fg=0)
            _write_plane(d_empty / "f000001_asset_id_fmt110.bin", 1, 2, 2, 8, b"\x00" * 32)
            _write_plane(d_empty / "f000001_gbuf_drawid_fmt98.bin", 1, 2, 2, 4, b"\xff" * 16)
            cp_fg = subprocess.run(
                [sys.executable, str(QREP), "--tap-dirs", str(d_empty), "--require-nonempty-fg"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(cp_fg.returncode, 0, f"empty fg passed: {cp_fg.stdout}")

    def test_hw_vs_sw_diff_fails_when_sw_planes_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for sub in ("hw_rgb", "sw_rgb", "hw_tap", "sw_tap"):
                (root / sub).mkdir()
            _write_ppm(root / "hw_rgb" / "frame_000001.ppm", 2, 2, bytes([100, 120, 140] * 4))
            _write_ppm(root / "sw_rgb" / "frame_000001.ppm", 2, 2, bytes([100, 120, 140] * 4))
            _write_manifest(root / "hw_tap", 1, "hw_vulkan", fg=4)
            _write_manifest(root / "sw_tap", 1, "sw_smrast", fg=4)
            _write_plane(root / "hw_tap" / "f000001_asset_id_fmt110.bin", 1, 2, 2, 8, struct.pack("<4Q", 7, 7, 7, 7))
            _write_plane(root / "hw_tap" / "f000001_gbuf_drawid_fmt98.bin", 1, 2, 2, 4, struct.pack("<4I", 1, 1, 1, 1))

            # SW planes missing -> MUST fail non-zero!
            cp_fail = subprocess.run(
                [
                    sys.executable, str(DIFF),
                    "--hw-dir", str(root / "hw_rgb"),
                    "--sw-dir", str(root / "sw_rgb"),
                    "--hw-tap-dir", str(root / "hw_tap"),
                    "--sw-tap-dir", str(root / "sw_tap"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(cp_fail.returncode, 0, f"missing SW planes passed: {cp_fail.stdout}")

            # Add matching SW planes -> MUST pass!
            _write_plane(root / "sw_tap" / "f000001_asset_id_fmt110.bin", 1, 2, 2, 8, struct.pack("<4Q", 7, 7, 7, 7))
            _write_plane(root / "sw_tap" / "f000001_gbuf_drawid_fmt98.bin", 1, 2, 2, 4, struct.pack("<4I", 1, 1, 1, 1))
            cp_ok = subprocess.run(
                [
                    sys.executable, str(DIFF),
                    "--hw-dir", str(root / "hw_rgb"),
                    "--sw-dir", str(root / "sw_rgb"),
                    "--hw-tap-dir", str(root / "hw_tap"),
                    "--sw-tap-dir", str(root / "sw_tap"),
                    "--require-nonempty-fg",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(cp_ok.returncode, 0, cp_ok.stdout)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Unit tests for tools/smrast_quality_report.py (P2-10)."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "smrast_quality_report.py"


class TestQualityReport(unittest.TestCase):
    def test_aggregation_and_ground_truth_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tap_dir = d / "tap_acs"
            tap_dir.mkdir()

            # Write 2 schema-v2 manifests
            for fid in (1, 2):
                man = {
                    "schema_version": 2,
                    "backend": "hw_vulkan",
                    "icd_path": "/usr/lib/libvulkan.so.1",
                    "device_name": "RTX",
                    "trace_dir": "/traces/acs_kyoto",
                    "frame_id": fid,
                    "resolution": [4, 2],
                    "snapshot": {"format": "SMAS02", "game_id": "acs", "asset_count": 100, "group_count": 90},
                    "metrics": {
                        "total_pixels": 8,
                        "background_or_sky_pixels": 2,
                        "foreground_pixels": 6,
                        "fingerprint_available_pixels": 6,
                        "candidate_hit_pixels": 5,
                        "unique_candidate_pixels": 5,
                        "verified_asset_pixels": 5,
                        "verified_group_pixels": 5,
                        "ambiguous_pixels": 1,
                        "dynamic_gpu_rt_pixels": 0,
                        "unsupported_pixels": 0,
                        "unaccounted_pixels": 0,
                    },
                    "planes": [],
                }
                (tap_dir / f"f{fid:06d}_manifest.json").write_text(json.dumps(man), encoding="utf-8")

            # Write f000001 asset_id binary (4x2 u64) + legend
            hdr = struct.pack("<QQIIIIII", 0x3154524D52534D53, 1, 0, 1, 4, 2, 110, 8)
            pixels = [0x1111222233334444, 0xAAAABBBBCCCCDDDD] + [0] * 6
            (tap_dir / "f000001_asset_id_fmt110.bin").write_bytes(hdr + struct.pack("<8Q", *pixels))
            (tap_dir / "f000001_asset_legend.jsonl").write_text(
                json.dumps({"hash": "1111222233334444", "path": "Chars/Naoe/Hair", "group": "Naoe_Hair"}) + "\n"
                + json.dumps({"hash": "aaaabbbbccccdddd", "path": "Env/Tree_Pine", "group": "Tree_Pine"}) + "\n",
                encoding="utf-8",
            )

            # 1. Passing GT (0% incorrect)
            gt_ok = d / "gt_ok.json"
            gt_ok.write_text(json.dumps({"samples": [
                {"frame_id": 1, "x": 0, "y": 0, "expected_path_substr": "Naoe/Hair"},
                {"frame_id": 1, "x": 1, "y": 0, "expected_group_substr": "Tree_Pine"},
            ]}), encoding="utf-8")
            cp = subprocess.run(
                [sys.executable, str(TOOL), "--tap-dirs", str(tap_dir), "--ground-truth", str(gt_ok),
                 "--max-incorrect-rate", "0.0"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
            rep = json.loads(cp.stdout)
            self.assertTrue(rep["quality_gate_passed"])
            self.assertEqual(rep["ground_truth"]["incorrect_assignment_rate"], 0.0)
            self.assertAlmostEqual(rep["attribution_quality"]["overall"]["verified_asset_rate"], 10 / 12, places=4)

            # 2. Failing GT (50% incorrect -> MUST exit non-zero!)
            gt_bad = d / "gt_bad.json"
            gt_bad.write_text(json.dumps({"samples": [
                {"frame_id": 1, "x": 0, "y": 0, "expected_path_substr": "WrongAsset"},
                {"frame_id": 1, "x": 1, "y": 0, "expected_group_substr": "Tree_Pine"},
            ]}), encoding="utf-8")
            cp2 = subprocess.run(
                [sys.executable, str(TOOL), "--tap-dirs", str(tap_dir), "--ground-truth", str(gt_bad),
                 "--max-incorrect-rate", "0.0"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(cp2.returncode, 0)
            rep2 = json.loads(cp2.stdout)
            self.assertFalse(rep2["quality_gate_passed"])
            self.assertEqual(rep2["ground_truth"]["incorrect_assignment_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()

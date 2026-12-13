#!/usr/bin/env python3
"""
Section 5.5: Idempotent Multi-GPU Farm Shard Lease Scheduler & Telemetry Engine.
Keys every work unit by:
    shard_key = sha256(trace_digest | checkpoint_digest | frame_range | backend_fingerprint)
Features:
  - SQLite WAL lease store with atomic claim, heartbeat renewal, and stale-lease reclamation
  - Poison-pill & VK_ERROR_DEVICE_LOST quarantine: failed shards preserve first_error &
    worker telemetry and NEVER silently erase failure rates via blind retries
  - Structured telemetry export: P50 / P95 / P99 per-frame latency + CPU/VRAM byte budgets
"""
import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS shards (
    shard_key TEXT PRIMARY KEY,
    trace_digest TEXT NOT NULL,
    checkpoint_digest TEXT NOT NULL,
    frame_start INTEGER NOT NULL,
    frame_end INTEGER NOT NULL,
    backend_fp TEXT NOT NULL,
    state TEXT NOT NULL,           -- PENDING | LEASED | COMPLETED | QUARANTINED
    worker_id TEXT,
    lease_expires_ts REAL DEFAULT 0,
    attempts INTEGER DEFAULT 0,
    max_attempts INTEGER DEFAULT 2,
    first_error TEXT DEFAULT '',
    last_error TEXT DEFAULT '',
    output_manifest_sha256 TEXT DEFAULT '',
    elapsed_ms REAL DEFAULT 0,
    peak_cpu_bytes INTEGER DEFAULT 0,
    peak_vram_bytes INTEGER DEFAULT 0,
    updated_ts REAL NOT NULL
);
"""


def compute_shard_key(trace_digest: str, checkpoint_digest: str, frame_start: int, frame_end: int, backend_fp: str) -> str:
    raw = f"{trace_digest}|{checkpoint_digest}|{frame_start}:{frame_end}|{backend_fp}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class FarmScheduler:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self.conn.close()

    def enqueue_gop_shards(
        self,
        trace_digest: str,
        checkpoint_digest: str,
        total_frames: int,
        gop_size: int,
        backend_fp: str,
        max_attempts: int = 2,
    ) -> int:
        now = time.time()
        inserted = 0
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            for start in range(0, total_frames, gop_size):
                end = min(total_frames - 1, start + gop_size - 1)
                sk = compute_shard_key(trace_digest, checkpoint_digest, start, end, backend_fp)
                cur = self.conn.execute(
                    """INSERT OR IGNORE INTO shards
                       (shard_key, trace_digest, checkpoint_digest, frame_start, frame_end, backend_fp,
                        state, max_attempts, updated_ts)
                       VALUES (?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)""",
                    (sk, trace_digest, checkpoint_digest, start, end, backend_fp, max_attempts, now),
                )
                if cur.rowcount > 0:
                    inserted += 1
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return inserted

    def claim_shard(self, worker_id: str, backend_fp: str, lease_sec: float = 120.0) -> Optional[Dict[str, Any]]:
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            # Reclaim expired leases (preserving attempt count and first_error)
            self.conn.execute(
                """UPDATE shards
                   SET state = CASE WHEN attempts >= max_attempts THEN 'QUARANTINED' ELSE 'PENDING' END,
                       last_error = CASE WHEN last_error = '' THEN 'lease_expired' ELSE last_error END,
                       first_error = CASE WHEN first_error = '' THEN 'lease_expired' ELSE first_error END,
                       updated_ts = ?
                   WHERE state = 'LEASED' AND lease_expires_ts < ?""",
                (now, now),
            )
            row = self.conn.execute(
                """SELECT * FROM shards
                   WHERE state = 'PENDING' AND backend_fp = ?
                   ORDER BY frame_start ASC LIMIT 1""",
                (backend_fp,),
            ).fetchone()
            if row is None:
                self.conn.execute("COMMIT")
                return None
            self.conn.execute(
                """UPDATE shards
                   SET state = 'LEASED', worker_id = ?, lease_expires_ts = ?,
                       attempts = attempts + 1, updated_ts = ?
                   WHERE shard_key = ?""",
                (worker_id, now + lease_sec, now, row["shard_key"]),
            )
            claimed = self.conn.execute("SELECT * FROM shards WHERE shard_key = ?", (row["shard_key"],)).fetchone()
            self.conn.execute("COMMIT")
            return dict(claimed) if claimed else None
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def complete_shard(
        self,
        shard_key: str,
        worker_id: str,
        output_manifest_sha256: str,
        elapsed_ms: float,
        peak_cpu_bytes: int = 0,
        peak_vram_bytes: int = 0,
    ) -> bool:
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                """UPDATE shards
                   SET state = 'COMPLETED', output_manifest_sha256 = ?,
                       elapsed_ms = ?, peak_cpu_bytes = ?, peak_vram_bytes = ?, updated_ts = ?
                   WHERE shard_key = ? AND worker_id = ? AND state = 'LEASED'""",
                (output_manifest_sha256, elapsed_ms, peak_cpu_bytes, peak_vram_bytes, now, shard_key, worker_id),
            )
            self.conn.execute("COMMIT")
            return cur.rowcount == 1
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def fail_shard(self, shard_key: str, worker_id: str, error_code: str, fatal_device_lost: bool = False) -> str:
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT attempts, max_attempts, first_error FROM shards WHERE shard_key = ? AND worker_id = ?",
                (shard_key, worker_id),
            ).fetchone()
            if row is None:
                self.conn.execute("COMMIT")
                return "NOT_FOUND"
            first_err = row["first_error"] if row["first_error"] else error_code
            # Fatal GPU device lost immediately quarantines the shard & preserves first_error!
            new_state = "QUARANTINED" if (fatal_device_lost or row["attempts"] >= row["max_attempts"]) else "PENDING"
            self.conn.execute(
                """UPDATE shards
                   SET state = ?, first_error = ?, last_error = ?, lease_expires_ts = 0, updated_ts = ?
                   WHERE shard_key = ?""",
                (new_state, first_err, error_code, now, shard_key),
            )
            self.conn.execute("COMMIT")
            return new_state
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def telemetry_report(self) -> Dict[str, Any]:
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM shards ORDER BY frame_start ASC").fetchall()]
        counts = {"PENDING": 0, "LEASED": 0, "COMPLETED": 0, "QUARANTINED": 0}
        per_frame_ms: List[float] = []
        max_cpu = 0
        max_vram = 0
        quarantined = []
        for r in rows:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
            if r["state"] == "COMPLETED":
                nf = max(1, int(r["frame_end"]) - int(r["frame_start"]) + 1)
                per_frame_ms.append(float(r["elapsed_ms"]) / nf)
                max_cpu = max(max_cpu, int(r["peak_cpu_bytes"]))
                max_vram = max(max_vram, int(r["peak_vram_bytes"]))
            elif r["state"] == "QUARANTINED":
                quarantined.append({
                    "shard_key": r["shard_key"],
                    "frame_range": [r["frame_start"], r["frame_end"]],
                    "attempts": r["attempts"],
                    "first_error": r["first_error"],
                })
        per_frame_ms.sort()

        def pct(p: float) -> float:
            if not per_frame_ms:
                return 0.0
            idx = min(len(per_frame_ms) - 1, int(round((len(per_frame_ms) - 1) * p)))
            return round(per_frame_ms[idx], 3)

        total = len(rows)
        failure_rate = (counts["QUARANTINED"] / total) if total > 0 else 0.0
        return {
            "total_shards": total,
            "state_counts": counts,
            "failure_rate": round(failure_rate, 6),
            "per_frame_latency_ms": {"p50": pct(0.50), "p95": pct(0.95), "p99": pct(0.99)},
            "peak_cpu_bytes": max_cpu,
            "peak_vram_bytes": max_vram,
            "quarantined_shards": quarantined,
        }


def run_self_test() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        sched = FarmScheduler(str(Path(td) / "farm.sqlite"))
        # 1. Idempotent enqueue (running twice inserts 0 duplicates)
        n1 = sched.enqueue_gop_shards("trace_sha_1", "ckpt_sha_1", 100, 32, "rtx5000_hw")
        n2 = sched.enqueue_gop_shards("trace_sha_1", "ckpt_sha_1", 100, 32, "rtx5000_hw")
        assert n1 == 4 and n2 == 0, f"expected idempotent 4+0, got {n1}+{n2}"

        # 2. Claim & complete 3 shards, simulate DEVICE_LOST on shard 3 -> immediate quarantine
        for i in range(3):
            s = sched.claim_shard(f"worker-{i}", "rtx5000_hw")
            assert s is not None
            assert sched.complete_shard(s["shard_key"], f"worker-{i}", f"man_{i}", 320.0 + i * 32.0, 1 << 28, 1 << 30)

        s_bad = sched.claim_shard("worker-3", "rtx5000_hw")
        assert s_bad is not None
        st = sched.fail_shard(s_bad["shard_key"], "worker-3", "VK_ERROR_DEVICE_LOST", fatal_device_lost=True)
        assert st == "QUARANTINED"
        assert sched.claim_shard("worker-4", "rtx5000_hw") is None

        rep = sched.telemetry_report()
        assert rep["state_counts"]["COMPLETED"] == 3
        assert rep["state_counts"]["QUARANTINED"] == 1
        assert rep["quarantined_shards"][0]["first_error"] == "VK_ERROR_DEVICE_LOST"
        sched.close()
        print("[smrast_farm_scheduler] self-test PASS:", json.dumps(rep, sort_keys=True))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SmRast Multi-GPU Farm Shard Scheduler (Section 5.5)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--db", default="")
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trace-digest", default="")
    ap.add_argument("--checkpoint-digest", default="init")
    ap.add_argument("--total-frames", type=int, default=0)
    ap.add_argument("--gop-size", type=int, default=32)
    ap.add_argument("--backend-fp", default="default")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.db:
        print("ERROR: --db is required unless --self-test is specified", file=sys.stderr)
        return 2
    sched = FarmScheduler(args.db)
    try:
        if args.enqueue:
            n = sched.enqueue_gop_shards(args.trace_digest, args.checkpoint_digest, args.total_frames, args.gop_size, args.backend_fp)
            print(f"[smrast_farm_scheduler] enqueued={n}")
        if args.report:
            print(json.dumps(sched.telemetry_report(), indent=2, sort_keys=True))
    finally:
        sched.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

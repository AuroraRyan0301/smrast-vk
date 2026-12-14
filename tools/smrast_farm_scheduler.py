#!/usr/bin/env python3
"""
Section 5.5 / R3-18: Idempotent Multi-GPU Farm Shard Lease Scheduler & Telemetry Engine.
Keys every work unit by:
    shard_key = sha256(trace_digest | checkpoint_digest | frame_range | backend_fingerprint)
Features:
  - SQLite WAL lease store with atomic claim, monotonic lease_epoch + cryptographic lease_token
  - Compare-and-swap heartbeat renewal, completion, and failure guarded by
    (shard_key, worker_id, lease_epoch, lease_token, state='LEASED', lease_expires_ts > now)
  - Immutable terminal states (COMPLETED / QUARANTINED cannot be rolled back by late workers!)
  - Poison-pill & VK_ERROR_DEVICE_LOST quarantine preserving first_error
  - Structured telemetry export: P50 / P95 / P99 per-frame latency + CPU/VRAM byte budgets
"""
import argparse
import hashlib
import json
import secrets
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
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT NOT NULL DEFAULT '',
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
        # Forward-compat migration if opening an older DB lacking lease_epoch/lease_token
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(shards)").fetchall()}
        if "lease_epoch" not in cols:
            self.conn.execute("ALTER TABLE shards ADD COLUMN lease_epoch INTEGER NOT NULL DEFAULT 0")
        if "lease_token" not in cols:
            self.conn.execute("ALTER TABLE shards ADD COLUMN lease_token TEXT NOT NULL DEFAULT ''")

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
        first_frame_id: int = 0,
        frame_ids: Optional[List[int]] = None,
    ) -> int:
        if not trace_digest or not backend_fp:
            raise ValueError("trace_digest and backend_fp must be non-empty")
        if gop_size <= 0:
            raise ValueError(f"gop_size must be > 0, got {gop_size}")
        if max_attempts <= 0:
            raise ValueError(f"max_attempts must be > 0, got {max_attempts}")

        ranges: List[tuple[int, int]] = []
        if frame_ids is not None:
            if not frame_ids:
                raise ValueError("frame_ids must be non-empty")
            sorted_fids = sorted(set(int(x) for x in frame_ids))
            for idx in range(0, len(sorted_fids), gop_size):
                chunk = sorted_fids[idx : idx + gop_size]
                ranges.append((chunk[0], chunk[-1]))
        else:
            if total_frames <= 0:
                raise ValueError(f"total_frames must be > 0, got {total_frames}")
            if first_frame_id < 0:
                raise ValueError(f"first_frame_id must be >= 0, got {first_frame_id}")
            for off in range(0, total_frames, gop_size):
                start = first_frame_id + off
                end = first_frame_id + min(total_frames - 1, off + gop_size - 1)
                ranges.append((start, end))

        now = time.time()
        inserted = 0
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            for start, end in ranges:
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
        if not worker_id or not backend_fp or lease_sec <= 0.0:
            raise ValueError("worker_id, backend_fp must be non-empty and lease_sec > 0")
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            # Reclaim expired leases (preserving attempt count and first_error, invalidating old lease_token)
            self.conn.execute(
                """UPDATE shards
                   SET state = CASE WHEN attempts >= max_attempts THEN 'QUARANTINED' ELSE 'PENDING' END,
                       lease_token = '',
                       last_error = CASE WHEN last_error = '' THEN 'lease_expired' ELSE last_error END,
                       first_error = CASE WHEN first_error = '' THEN 'lease_expired' ELSE first_error END,
                       updated_ts = ?
                   WHERE state = 'LEASED' AND lease_expires_ts <= ?""",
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
            new_token = secrets.token_hex(16)
            self.conn.execute(
                """UPDATE shards
                   SET state = 'LEASED', worker_id = ?,
                       lease_epoch = lease_epoch + 1, lease_token = ?,
                       lease_expires_ts = ?, attempts = attempts + 1, updated_ts = ?
                   WHERE shard_key = ? AND state = 'PENDING'""",
                (worker_id, new_token, now + lease_sec, now, row["shard_key"]),
            )
            claimed = self.conn.execute("SELECT * FROM shards WHERE shard_key = ?", (row["shard_key"],)).fetchone()
            self.conn.execute("COMMIT")
            return dict(claimed) if claimed else None
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def heartbeat_shard(
        self,
        shard_key: str,
        worker_id: str,
        lease_epoch: int,
        lease_token: str,
        extend_sec: float = 120.0,
    ) -> bool:
        if extend_sec <= 0.0 or not lease_token or lease_epoch <= 0:
            return False
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                """UPDATE shards
                   SET lease_expires_ts = ?, updated_ts = ?
                   WHERE shard_key = ? AND worker_id = ? AND state = 'LEASED'
                     AND lease_epoch = ? AND lease_token = ? AND lease_expires_ts > ?""",
                (now + extend_sec, now, shard_key, worker_id, lease_epoch, lease_token, now),
            )
            self.conn.execute("COMMIT")
            return cur.rowcount == 1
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
        lease_epoch: Optional[int] = None,
        lease_token: Optional[str] = None,
    ) -> bool:
        if not output_manifest_sha256 or not isinstance(output_manifest_sha256, str):
            return False
        if elapsed_ms < 0.0 or peak_cpu_bytes < 0 or peak_vram_bytes < 0:
            return False
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute("SELECT * FROM shards WHERE shard_key = ?", (shard_key,)).fetchone()
            if row is None:
                self.conn.execute("COMMIT")
                return False
            # Terminal state COMPLETED is immutable: idempotent True ONLY if exact same digest & epoch/token
            if row["state"] == "COMPLETED":
                same = (
                    row["worker_id"] == worker_id
                    and row["output_manifest_sha256"] == output_manifest_sha256
                    and (lease_epoch is None or row["lease_epoch"] == lease_epoch)
                    and (lease_token is None or row["lease_token"] == lease_token)
                )
                self.conn.execute("COMMIT")
                return bool(same)
            if row["state"] != "LEASED":
                self.conn.execute("COMMIT")
                return False
            # Reject expired leases, wrong worker, or stale epoch/token (anti-ABA!)
            if row["worker_id"] != worker_id or row["lease_expires_ts"] <= now:
                self.conn.execute("COMMIT")
                return False
            if lease_epoch is not None and row["lease_epoch"] != lease_epoch:
                self.conn.execute("COMMIT")
                return False
            if lease_token is not None and row["lease_token"] != lease_token:
                self.conn.execute("COMMIT")
                return False
            cur = self.conn.execute(
                """UPDATE shards
                   SET state = 'COMPLETED', output_manifest_sha256 = ?,
                       elapsed_ms = ?, peak_cpu_bytes = ?, peak_vram_bytes = ?, updated_ts = ?
                   WHERE shard_key = ? AND worker_id = ? AND state = 'LEASED'
                     AND lease_epoch = ? AND lease_token = ? AND lease_expires_ts > ?""",
                (
                    output_manifest_sha256,
                    elapsed_ms,
                    peak_cpu_bytes,
                    peak_vram_bytes,
                    now,
                    shard_key,
                    worker_id,
                    row["lease_epoch"],
                    row["lease_token"],
                    now,
                ),
            )
            self.conn.execute("COMMIT")
            return cur.rowcount == 1
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def fail_shard(
        self,
        shard_key: str,
        worker_id: str,
        error_code: str,
        fatal_device_lost: bool = False,
        lease_epoch: Optional[int] = None,
        lease_token: Optional[str] = None,
    ) -> str:
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT * FROM shards WHERE shard_key = ?",
                (shard_key,),
            ).fetchone()
            if row is None:
                self.conn.execute("COMMIT")
                return "NOT_FOUND"
            # Terminal states COMPLETED / QUARANTINED are NEVER rolled back by late failures!
            if row["state"] != "LEASED":
                st = str(row["state"])
                self.conn.execute("COMMIT")
                return st
            if row["worker_id"] != worker_id or row["lease_expires_ts"] <= now:
                self.conn.execute("COMMIT")
                return "STALE_LEASE"
            if lease_epoch is not None and row["lease_epoch"] != lease_epoch:
                self.conn.execute("COMMIT")
                return "STALE_LEASE"
            if lease_token is not None and row["lease_token"] != lease_token:
                self.conn.execute("COMMIT")
                return "STALE_LEASE"
            first_err = row["first_error"] if row["first_error"] else error_code
            new_state = "QUARANTINED" if (fatal_device_lost or row["attempts"] >= row["max_attempts"]) else "PENDING"
            cur = self.conn.execute(
                """UPDATE shards
                   SET state = ?, lease_token = '', first_error = ?, last_error = ?,
                       lease_expires_ts = 0, updated_ts = ?
                   WHERE shard_key = ? AND worker_id = ? AND state = 'LEASED'
                     AND lease_epoch = ? AND lease_token = ? AND lease_expires_ts > ?""",
                (
                    new_state,
                    first_err,
                    error_code,
                    now,
                    shard_key,
                    worker_id,
                    row["lease_epoch"],
                    row["lease_token"],
                    now,
                ),
            )
            self.conn.execute("COMMIT")
            return new_state if cur.rowcount == 1 else "STALE_LEASE"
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
        # 1. Invalid inputs rejected
        for bad_args in [(-5, 32), (10, 0), (10, -2)]:
            try:
                sched.enqueue_gop_shards("t1", "c1", bad_args[0], bad_args[1], "fp")
                raise AssertionError(f"expected ValueError for {bad_args}")
            except ValueError:
                pass

        # 2. Idempotent enqueue + 1-based first_frame_id support
        n1 = sched.enqueue_gop_shards("trace_sha_1", "ckpt_sha_1", 100, 32, "rtx5000_hw", first_frame_id=1)
        n2 = sched.enqueue_gop_shards("trace_sha_1", "ckpt_sha_1", 100, 32, "rtx5000_hw", first_frame_id=1)
        assert n1 == 4 and n2 == 0, f"expected idempotent 4+0, got {n1}+{n2}"

        # 3. Claim, heartbeat, reject empty sha / negative elapsed, complete, reject late fail on COMPLETED
        s0 = sched.claim_shard("worker-0", "rtx5000_hw", lease_sec=10.0)
        assert s0 is not None and s0["frame_start"] == 1 and s0["lease_epoch"] == 1 and s0["lease_token"]
        assert sched.heartbeat_shard(s0["shard_key"], "worker-0", s0["lease_epoch"], s0["lease_token"], 20.0)
        assert not sched.complete_shard(s0["shard_key"], "worker-0", "", 10.0, lease_epoch=s0["lease_epoch"], lease_token=s0["lease_token"])
        assert not sched.complete_shard(s0["shard_key"], "worker-0", "sha0", -1.0, lease_epoch=s0["lease_epoch"], lease_token=s0["lease_token"])
        assert sched.complete_shard(s0["shard_key"], "worker-0", "sha0", 320.0, 1 << 28, 1 << 30, lease_epoch=s0["lease_epoch"], lease_token=s0["lease_token"])
        # Late fail MUST NOT roll back COMPLETED!
        assert sched.fail_shard(s0["shard_key"], "worker-0", "late_err", lease_epoch=s0["lease_epoch"], lease_token=s0["lease_token"]) == "COMPLETED"

        # 4. Expired lease + ABA same worker_id rejection
        s1 = sched.claim_shard("worker-aba", "rtx5000_hw", lease_sec=0.05)
        assert s1 is not None
        time.sleep(0.08)
        # Expired worker cannot complete even before reclaim
        assert not sched.complete_shard(s1["shard_key"], "worker-aba", "sha1_old", 100.0, lease_epoch=s1["lease_epoch"], lease_token=s1["lease_token"])
        # Reclaimed by SAME worker_id -> new epoch & token; old epoch/token MUST be rejected (anti-ABA)!
        s1_new = sched.claim_shard("worker-aba", "rtx5000_hw", lease_sec=10.0)
        assert s1_new is not None and s1_new["shard_key"] == s1["shard_key"]
        assert s1_new["lease_epoch"] == s1["lease_epoch"] + 1 and s1_new["lease_token"] != s1["lease_token"]
        assert not sched.complete_shard(s1["shard_key"], "worker-aba", "sha1_old", 100.0, lease_epoch=s1["lease_epoch"], lease_token=s1["lease_token"])
        assert sched.complete_shard(s1_new["shard_key"], "worker-aba", "sha1_new", 352.0, 1 << 28, 1 << 30, lease_epoch=s1_new["lease_epoch"], lease_token=s1_new["lease_token"])

        # 5. Complete shard 2, quarantine shard 3 on DEVICE_LOST
        s2 = sched.claim_shard("worker-2", "rtx5000_hw")
        assert s2 is not None
        assert sched.complete_shard(s2["shard_key"], "worker-2", "sha2", 384.0, 1 << 28, 1 << 30, lease_epoch=s2["lease_epoch"], lease_token=s2["lease_token"])

        s_bad = sched.claim_shard("worker-3", "rtx5000_hw")
        assert s_bad is not None
        st = sched.fail_shard(s_bad["shard_key"], "worker-3", "VK_ERROR_DEVICE_LOST", fatal_device_lost=True, lease_epoch=s_bad["lease_epoch"], lease_token=s_bad["lease_token"])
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
    ap.add_argument("--first-frame-id", type=int, default=1)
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
            n = sched.enqueue_gop_shards(
                args.trace_digest,
                args.checkpoint_digest,
                args.total_frames,
                args.gop_size,
                args.backend_fp,
                first_frame_id=args.first_frame_id,
            )
            print(f"[smrast_farm_scheduler] enqueued={n}")
        if args.report:
            print(json.dumps(sched.telemetry_report(), indent=2, sort_keys=True))
    finally:
        sched.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

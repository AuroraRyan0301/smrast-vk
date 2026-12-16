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
import math
import json
import os
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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


def parse_gpu_specs(spec_str: str) -> List[Tuple[int, int]]:
    """Parse heterogeneous GPU worker spec like '0:2,1' -> [(0,0), (0,1), (1,0)]."""
    slots: List[Tuple[int, int]] = []
    for raw in spec_str.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" in tok:
            g_s, c_s = tok.split(":", 1)
            gpu_idx = int(g_s.strip())
            cnt = int(c_s.strip())
        else:
            gpu_idx = int(tok)
            cnt = 1
        if gpu_idx < 0 or cnt <= 0:
            raise ValueError(f"invalid --gpus token '{tok}'")
        for si in range(cnt):
            slots.append((gpu_idx, si))
    if not slots:
        raise ValueError("--gpus must specify at least one GPU slot")
    return slots


def _compute_shard_manifest_sha256(mfr_path: Path, tap_dir: Path, render_dir: Path) -> str:
    h = hashlib.sha256()
    if mfr_path.exists():
        h.update(b"mfr:")
        h.update(mfr_path.read_bytes())
    for label, d in ((b"tap:", tap_dir), (b"render:", render_dir)):
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(d).as_posix().encode("utf-8")
                    h.update(label + rel + f":{p.stat().st_size}\n".encode("ascii"))
    return h.hexdigest()


def detect_trace_first_frame_id(trace_dir: str) -> int:
    td = Path(trace_dir)
    if not td.is_dir():
        return 1
    best: Optional[int] = None
    try:
        for entry in os.scandir(td):
            name = entry.name
            if not name.startswith("f") or ".smcl" not in name:
                continue
            stem = name[1:].split(".", 1)[0]
            if not stem.isdigit():
                continue
            fid = int(stem)
            if fid >= 1 and (best is None or fid < best):
                best = fid
    except OSError:
        return 1
    return best if best is not None else 1


def resolve_farm_shader_cache_dir(explicit: str = "") -> str:
    if explicit:
        return os.path.normpath(explicit)
    for k, suffix in (("SMRAST_SHADER_CACHE_DIR", ""), ("XDG_CACHE_HOME", "smrast"), ("HOME", ".cache/smrast")):
        v = os.environ.get(k, "").strip()
        if v:
            return os.path.normpath(os.path.join(v, suffix) if suffix else v)
    return "/tmp/smrast_cache"


def build_worker_cache_env(
    base_env: Dict[str, str],
    shader_cache_dir: str,
    total_workers: int,
    avail_cpus: int,
    is_warmup: bool = False,
    nv_cache_size_bytes: int = 8 * 1024 * 1024 * 1024,
) -> Dict[str, str]:
    env = dict(base_env)
    if shader_cache_dir:
        cdir = os.path.normpath(shader_cache_dir)
        gl_dir = os.path.join(cdir, "nv_gl_cache")
        cu_dir = os.path.join(cdir, "nv_cuda_cache")
        os.makedirs(gl_dir, exist_ok=True)
        os.makedirs(cu_dir, exist_ok=True)
        env["SMRAST_SHADER_CACHE_DIR"] = cdir
        env.setdefault("__GL_SHADER_DISK_CACHE", "1")
        env.setdefault("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", "1")
        env.setdefault("__GL_SHADER_DISK_CACHE_PATH", gl_dir)
        env.setdefault("__GL_SHADER_DISK_CACHE_SIZE", str(nv_cache_size_bytes))
        env.setdefault("CUDA_CACHE_DISABLE", "0")
        env.setdefault("CUDA_CACHE_PATH", cu_dir)
        env.setdefault("CUDA_CACHE_MAXSIZE", str(nv_cache_size_bytes))
    if is_warmup:
        env.setdefault("SMRAST_EAGER_MODE_VARIANTS", "1")
        env.setdefault("SMRAST_ASYNC_COMPILE_WORKERS", str(max(4, min(avail_cpus, 32))))
    else:
        per_w = max(1, min(16, avail_cpus // max(1, total_workers)))
        env.setdefault("SMRAST_ASYNC_COMPILE_WORKERS", str(per_w))
        env.setdefault("SMRAST_STRICT_NO_DROP", "1")
    return env



SW_DEFAULT_WORKER_VRAM_BYTES = 14 * 1024 * 1024 * 1024


def query_nvidia_smi_gpus() -> Dict[int, Dict[str, Any]]:
    """Query per-GPU free/total VRAM (bytes) and compute capability via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        )
    except Exception:
        return {}
    info: Dict[int, Dict[str, Any]] = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            free_mb = float(parts[1]) if parts[1] not in ("", "N/A", "[N/A]") else 0.0
            total_mb = float(parts[2]) if parts[2] not in ("", "N/A", "[N/A]") else 0.0
            cc_parts = parts[3].split(".", 1)
            cc_maj = int(cc_parts[0]) if cc_parts and cc_parts[0].isdigit() else 0
            cc_min = int(cc_parts[1]) if len(cc_parts) > 1 and cc_parts[1].isdigit() else 0
            info[idx] = {
                "free_bytes": int(max(0.0, free_mb) * 1024.0 * 1024.0),
                "total_bytes": int(max(0.0, total_mb) * 1024.0 * 1024.0),
                "cc_major": cc_maj,
                "cc_minor": cc_min,
            }
        except ValueError:
            continue
    return info


def is_sw_icd(icd_path: str, warmup_mfr: Optional[Dict[str, Any]] = None) -> bool:
    if warmup_mfr and warmup_mfr.get("icd_kind"):
        return str(warmup_mfr["icd_kind"]).strip().lower() == "sw"
    return "smrast" in Path(icd_path or "").name.lower()


def resolve_hopper_ptx(
    mode: str,
    sw_backend: bool,
    gpu_indices: List[int],
    gpu_info: Dict[int, Dict[str, Any]],
    warmup_mfr: Optional[Dict[str, Any]] = None,
    warmup_gpu: Optional[int] = None,
    base_env: Optional[Dict[str, str]] = None,
) -> Tuple[str, str]:
    """Return a single uniform ('0'|'1', reason) for SMRAST_HOPPER_PTX across the whole job."""
    m = (mode or "auto").strip().lower()
    if m == "on":
        return "1", "explicit-on"
    if m == "off":
        return "0", "explicit-off"
    if m != "auto":
        raise ValueError(f"invalid hopper_ptx mode '{mode}' (expected auto|on|off)")
    if base_env:
        ev = base_env.get("SMRAST_HOPPER_PTX", "").strip()
        if ev in ("0", "1"):
            return ev, "env-override"
    if not sw_backend:
        return "0", "hw-icd"
    uniq = sorted(set(gpu_indices))
    if not uniq:
        return "0", "no-gpus"
    ccs: Dict[int, int] = {}
    for g in uniq:
        cm = int((gpu_info.get(g) or {}).get("cc_major") or 0)
        if cm <= 0 and warmup_mfr and warmup_gpu == g:
            cm = int(warmup_mfr.get("cc_major") or 0)
        if cm > 0:
            ccs[g] = cm
    if len(ccs) == len(uniq) and set(ccs.values()) == {9}:
        return "1", "auto-hopper-uniform"
    if 9 in ccs.values():
        print(
            f"[smrast_farm_scheduler] Hopper PTX auto-disabled: heterogeneous/unknown GPU cc={ccs} (uniformity required)",
            file=sys.stderr,
        )
        return "0", "auto-mixed-cc-disabled"
    return "0", "auto-non-hopper"


def compute_vram_capped_slots(
    gpu_slots: List[Tuple[int, int]],
    gpu_info: Dict[int, Dict[str, Any]],
    warmup_mfr: Optional[Dict[str, Any]],
    warmup_gpu: Optional[int],
    sw_backend: bool,
    est_worker_vram_mb: int = 0,
    max_workers_per_gpu: int = 0,
    headroom_frac: float = 0.85,
) -> Tuple[List[Tuple[int, int]], Dict[str, Any]]:
    """Clamp per-GPU worker counts to floor(headroom_frac * free_vram / per_worker_vram)."""
    if headroom_frac <= 0.0 or headroom_frac > 1.0:
        raise ValueError(f"vram_headroom_frac must be in (0, 1], got {headroom_frac}")
    per_gpu_req: Dict[int, int] = {}
    gpu_order: List[int] = []
    for g, _ in gpu_slots:
        if g not in per_gpu_req:
            per_gpu_req[g] = 0
            gpu_order.append(g)
        per_gpu_req[g] += 1

    wp_used = int((warmup_mfr or {}).get("peak_vram_used_bytes") or 0)
    if est_worker_vram_mb > 0:
        per_worker_bytes = int(est_worker_vram_mb) * 1024 * 1024
        est_source = "explicit"
    elif wp_used > 0:
        if sw_backend:
            per_worker_bytes = max(wp_used, SW_DEFAULT_WORKER_VRAM_BYTES)
            est_source = "warmup+sw-floor" if wp_used < SW_DEFAULT_WORKER_VRAM_BYTES else "warmup"
        else:
            per_worker_bytes = wp_used
            est_source = "warmup"
    elif sw_backend:
        per_worker_bytes = SW_DEFAULT_WORKER_VRAM_BYTES
        est_source = "sw-default"
    else:
        per_worker_bytes = 0
        est_source = "none"

    capped: List[Tuple[int, int]] = []
    adjustments: List[Dict[str, Any]] = []
    for g in gpu_order:
        req = per_gpu_req[g]
        eff = req
        reasons: List[str] = []
        free_b = int((gpu_info.get(g) or {}).get("free_bytes") or 0)
        if free_b <= 0 and warmup_mfr and warmup_gpu == g:
            wb = int(warmup_mfr.get("vram_budget_bytes") or 0)
            wu = int(warmup_mfr.get("vram_usage_bytes") or 0)
            free_b = max(0, wb - wu)
        vram_cap: Optional[int] = None
        if per_worker_bytes > 0 and free_b > 0:
            vram_cap = max(1, int(math.floor(headroom_frac * free_b / per_worker_bytes)))
            if vram_cap < eff:
                eff = vram_cap
                reasons.append(f"vram_cap={vram_cap}")
        if max_workers_per_gpu > 0 and max_workers_per_gpu < eff:
            eff = max_workers_per_gpu
            reasons.append(f"max_workers_per_gpu={max_workers_per_gpu}")
        if eff < req:
            print(
                f"[smrast_farm_scheduler] Capped gpu={g} workers {req} -> {eff} "
                f"(free={free_b / (1 << 30):.2f} GiB, est={per_worker_bytes / (1 << 30):.2f} GiB [{est_source}], "
                f"headroom={headroom_frac:.2f}, reasons={','.join(reasons)})",
                file=sys.stderr,
            )
            adjustments.append({
                "gpu": g,
                "requested": req,
                "effective": eff,
                "free_vram_bytes": free_b,
                "per_worker_vram_bytes": per_worker_bytes,
                "vram_cap": vram_cap,
                "reasons": reasons,
            })
        for si in range(eff):
            capped.append((g, si))

    meta = {
        "est_worker_vram_bytes": per_worker_bytes,
        "est_source": est_source,
        "headroom_frac": headroom_frac,
        "max_workers_per_gpu": max_workers_per_gpu,
        "requested_total": len(gpu_slots),
        "effective_total": len(capped),
        "adjustments": adjustments,
    }
    return capped, meta


def run_shared_cache_warmup(
    replay_bin: str,
    trace_dir: str,
    icd_path: str,
    gpu_idx: int,
    backend_fp: str,
    shader_cache_dir: str,
    pcache_path: str = "",
    avail_cpus: int = 8,
    trace_digest: str = "",
    hopper_ptx: str = "",
) -> Dict[str, Any]:
    td_key = trace_digest or os.path.abspath(trace_dir)
    bin_mtime = "0"
    try:
        st = os.stat(replay_bin)
        bin_mtime = f"{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        pass
    icd_mtime = "0"
    try:
        st = os.stat(icd_path)
        icd_mtime = f"{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        pass
    ptx_tag = f"|ptx={hopper_ptx}" if hopper_ptx == "1" else ""
    wkey = hashlib.sha256(
        f"warmup-v1|{td_key}|{backend_fp}|{icd_path}|{icd_mtime}|{bin_mtime}{ptx_tag}".encode("utf-8")
    ).hexdigest()[:16]
    marker_dir = Path(shader_cache_dir) / "warmup_markers"
    marker_dir.mkdir(parents=True, exist_ok=True)
    marker_path = marker_dir / f"{wkey}.done"
    if marker_path.exists():
        cached_mfr: Dict[str, Any] = {}
        try:
            cached_mfr = json.loads(marker_path.read_text(encoding="utf-8")).get("mfr") or {}
        except Exception:
            cached_mfr = {}
        return {"key": wkey, "ran": False, "skipped_cached": True, "rc": 0, "marker": str(marker_path), "mfr": cached_mfr}
    mfr_tmp = marker_dir / f"{wkey}.{os.getpid()}.mfr.json"
    cmd = [
        replay_bin, trace_dir,
        "--warmup-cache-only",
        "--icd", icd_path,
        "--gpu", str(gpu_idx),
        "--mfr-json", str(mfr_tmp),
    ]
    if pcache_path:
        cmd.extend(["--pcache", pcache_path])
    env = build_worker_cache_env(os.environ, shader_cache_dir, total_workers=1, avail_cpus=avail_cpus, is_warmup=True)
    if hopper_ptx in ("0", "1"):
        env["SMRAST_HOPPER_PTX"] = hopper_ptx
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt_ms = (time.monotonic() - t0) * 1000.0
    mfr_data: Dict[str, Any] = {}
    if mfr_tmp.exists():
        try:
            mfr_data = json.loads(mfr_tmp.read_text(encoding="utf-8"))
        except Exception:
            mfr_data = {}
    if proc.returncode == 0:
        tmp_mk = marker_dir / f"{wkey}.{os.getpid()}.tmp"
        tmp_mk.write_text(json.dumps({"key": wkey, "elapsed_ms": round(dt_ms, 2), "mfr": mfr_data}, sort_keys=True), encoding="utf-8")
        os.replace(tmp_mk, marker_path)
    try:
        mfr_tmp.unlink(missing_ok=True)
    except OSError:
        pass
    return {"key": wkey, "ran": True, "skipped_cached": False, "rc": int(proc.returncode), "elapsed_ms": round(dt_ms, 2), "marker": str(marker_path), "mfr": mfr_data, "tail": (proc.stdout or "")[-500:]}


def run_farm_workers(
    db_path: str,
    backend_fp: str,
    gpu_slots: List[Tuple[int, int]],
    replay_bin: str,
    trace_dir: str,
    icd_path: str,
    out_dir: str,
    pcache_path: str = "",
    replay_workers: int = 0,
    mem_budget_mb: int = 0,
    lease_sec: float = 120.0,
    heartbeat_sec: float = 15.0,
    extra_args: Optional[List[str]] = None,
    worker_prefix: str = "",
    max_consecutive_fails: int = 3,
    poll_sleep_sec: float = 0.5,
    trace_first_frame_id: int = 0,
    shader_cache_dir: str = "",
    warmup_cache: bool = False,
    trace_digest: str = "",
    est_worker_vram_mb: int = 0,
    max_workers_per_gpu: int = 0,
    vram_headroom_frac: float = 0.85,
    hopper_ptx: str = "auto",
    gpu_info_override: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Dynamic work-stealing GOP shard executor (Cycles WorkBalancer style over SQLite WAL leases)."""
    prefix = worker_prefix or socket.gethostname()
    eff_first_fid = trace_first_frame_id if trace_first_frame_id >= 1 else detect_trace_first_frame_id(trace_dir)
    extra = list(extra_args or [])
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        avail_cpus = len(os.sched_getaffinity(0))
    except Exception:
        avail_cpus = os.cpu_count() or 1
    gpu_info = dict(gpu_info_override) if gpu_info_override is not None else query_nvidia_smi_gpus()
    gpu_indices = [g for g, _ in gpu_slots]
    warmup_gpu = gpu_slots[0][0] if gpu_slots else None
    sw_pre = is_sw_icd(icd_path)
    eff_hopper_ptx, hopper_ptx_reason = resolve_hopper_ptx(
        hopper_ptx, sw_pre, gpu_indices, gpu_info, base_env=os.environ
    )
    eff_cache_dir = resolve_farm_shader_cache_dir(shader_cache_dir) if (shader_cache_dir or warmup_cache) else ""
    warmup_info: Dict[str, Any] = {"ran": False, "skipped_cached": False}
    if warmup_cache and gpu_slots:
        warmup_info = run_shared_cache_warmup(
            replay_bin=replay_bin, trace_dir=trace_dir, icd_path=icd_path,
            gpu_idx=gpu_slots[0][0], backend_fp=backend_fp,
            shader_cache_dir=eff_cache_dir, pcache_path=pcache_path,
            avail_cpus=avail_cpus, trace_digest=trace_digest,
            hopper_ptx=eff_hopper_ptx,
        )
        if warmup_info.get("rc", 0) != 0:
            raise RuntimeError(f"shared cache warmup failed (rc={warmup_info.get('rc')}): {warmup_info.get('tail', '')}")
    warmup_mfr = warmup_info.get("mfr") if isinstance(warmup_info.get("mfr"), dict) else {}
    sw_backend = is_sw_icd(icd_path, warmup_mfr)
    eff_hopper_ptx, hopper_ptx_reason = resolve_hopper_ptx(
        hopper_ptx, sw_backend, gpu_indices, gpu_info,
        warmup_mfr=warmup_mfr, warmup_gpu=warmup_gpu, base_env=os.environ,
    )
    if eff_hopper_ptx == "1" and hopper_ptx_reason == "auto-hopper-uniform":
        print(f"[smrast_farm_scheduler] Auto-enabled SMRAST_HOPPER_PTX=1 uniformly across Hopper GPUs {sorted(set(gpu_indices))}", file=sys.stderr)
    eff_gpu_slots, vram_cap_meta = compute_vram_capped_slots(
        gpu_slots=gpu_slots,
        gpu_info=gpu_info,
        warmup_mfr=warmup_mfr,
        warmup_gpu=warmup_gpu,
        sw_backend=sw_backend,
        est_worker_vram_mb=est_worker_vram_mb,
        max_workers_per_gpu=max_workers_per_gpu,
        headroom_frac=vram_headroom_frac,
    )
    eff_replay_workers = replay_workers if replay_workers > 0 else max(1, avail_cpus // max(1, len(eff_gpu_slots)))

    worker_stats: Dict[str, Dict[str, Any]] = {}
    stats_lock = threading.Lock()
    t_wall0 = time.monotonic()

    def worker_main(gpu_idx: int, slot_idx: int) -> None:
        wid = f"{prefix}-gpu{gpu_idx}-s{slot_idx}"
        wstat = {"worker_id": wid, "gpu": gpu_idx, "slot": slot_idx, "completed": 0, "failed": 0, "frames": 0, "elapsed_ms": 0.0, "peak_vram_used_bytes": 0, "peak_vram_delta_bytes": 0}
        consec_fail = 0
        sched = FarmScheduler(db_path)
        try:
            while consec_fail < max(1, max_consecutive_fails):
                shard = sched.claim_shard(wid, backend_fp, lease_sec=lease_sec)
                if shard is None:
                    row = sched.conn.execute(
                        "SELECT COUNT(*) AS c FROM shards WHERE backend_fp = ? AND state IN ('PENDING','LEASED')",
                        (backend_fp,),
                    ).fetchone()
                    if row is None or int(row["c"]) == 0:
                        break
                    time.sleep(poll_sleep_sec)
                    continue

                sk = str(shard["shard_key"])
                f0 = int(shard["frame_start"])
                f1 = int(shard["frame_end"])
                epoch = int(shard["lease_epoch"])
                token = str(shard["lease_token"])
                shard_dir = out_root / f"shard_{f0:06d}_{f1:06d}_{sk[:8]}"
                render_dir = shard_dir / "render"
                tap_dir = shard_dir / "tap"
                mfr_path = shard_dir / "mfr.json"
                render_dir.mkdir(parents=True, exist_ok=True)
                tap_dir.mkdir(parents=True, exist_ok=True)

                cmd = [
                    replay_bin,
                    trace_dir,
                    "--render", str(render_dir),
                    "--icd", icd_path,
                    "--gpu", str(gpu_idx),
                    "--dump-from", str(f0),
                    "--max-frames", str(max(1, f1 - eff_first_fid + 1)),
                    "--bench-range", f"{f0}-{f1}",
                    "--mfr-json", str(mfr_path),
                    "--workers", str(eff_replay_workers),
                ]
                if mem_budget_mb > 0:
                    cmd.extend(["--mem-budget-mb", str(mem_budget_mb)])
                if pcache_path:
                    cmd.extend(["--pcache", pcache_path])
                for a in extra:
                    cmd.append(str(tap_dir) if a == "__TAP_DIR__" else a)

                stop_hb = threading.Event()
                hb_interval = max(0.05, min(heartbeat_sec, lease_sec * 0.4))

                def hb_loop() -> None:
                    hb_sched = FarmScheduler(db_path)
                    try:
                        while not stop_hb.wait(hb_interval):
                            hb_sched.heartbeat_shard(sk, wid, epoch, token, extend_sec=lease_sec)
                    finally:
                        hb_sched.close()

                hb_th = threading.Thread(target=hb_loop, daemon=True)
                hb_th.start()
                st0 = time.monotonic()
                rc = -1
                out_tail = ""
                try:
                    w_env = build_worker_cache_env(os.environ, eff_cache_dir, total_workers=len(eff_gpu_slots), avail_cpus=avail_cpus, is_warmup=False)
                    w_env["SMRAST_HOPPER_PTX"] = eff_hopper_ptx
                    proc = subprocess.Popen(cmd, env=w_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    stdout_txt, _ = proc.communicate()
                    rc = int(proc.returncode or 0)
                    out_tail = (stdout_txt or "")[-2000:]
                except Exception as exc:
                    out_tail = f"spawn_error: {exc}"
                finally:
                    stop_hb.set()
                    hb_th.join(timeout=5.0)
                elapsed_ms = (time.monotonic() - st0) * 1000.0

                mfr: Dict[str, Any] = {}
                if mfr_path.exists():
                    try:
                        mfr = json.loads(mfr_path.read_text(encoding="utf-8"))
                    except Exception:
                        mfr = {}
                writer_errs = int((mfr.get("writer") or {}).get("error_count") or 0)
                submit_fails = int((mfr.get("stats") or {}).get("submit_fail") or 0)
                dropped_draws = int(mfr.get("dropped_draws") or 0)
                tcs_fails = int(mfr.get("tcs_fail_count") or 0)
                ok = (rc == 0 and writer_errs == 0 and submit_fails == 0 and dropped_draws == 0 and tcs_fails == 0)

                if ok:
                    digest = _compute_shard_manifest_sha256(mfr_path, tap_dir, render_dir)
                    peak_cpu = int(mfr.get("rss_kib") or 0) * 1024
                    peak_vram_used = int(mfr.get("peak_vram_used_bytes") or 0)
                    peak_vram_delta = int(mfr.get("peak_vram_delta_bytes") or 0)
                    peak_vram = peak_vram_used or peak_vram_delta
                    wstat["peak_vram_used_bytes"] = max(wstat["peak_vram_used_bytes"], peak_vram_used)
                    wstat["peak_vram_delta_bytes"] = max(wstat["peak_vram_delta_bytes"], peak_vram_delta)
                    sched.complete_shard(sk, wid, digest, elapsed_ms, peak_cpu, peak_vram, epoch, token)
                    nf = max(1, f1 - f0 + 1)
                    wstat["completed"] += 1
                    wstat["frames"] += nf
                    wstat["elapsed_ms"] += elapsed_ms
                    consec_fail = 0
                else:
                    fatal = ("VK_ERROR_DEVICE_LOST" in out_tail)
                    err_code = "VK_ERROR_DEVICE_LOST" if fatal else f"rc={rc}:werr={writer_errs}:sfail={submit_fails}:drop={dropped_draws}:tcs={tcs_fails}"
                    sched.fail_shard(sk, wid, err_code, fatal_device_lost=fatal, lease_epoch=epoch, lease_token=token)
                    wstat["failed"] += 1
                    consec_fail += 1
        finally:
            sched.close()
        wstat["elapsed_ms"] = round(wstat["elapsed_ms"], 3)
        wstat["avg_fps"] = round((wstat["frames"] * 1000.0 / wstat["elapsed_ms"]) if wstat["elapsed_ms"] > 0 else 0.0, 3)
        with stats_lock:
            worker_stats[wid] = wstat

    threads = [threading.Thread(target=worker_main, args=(g, si)) for (g, si) in eff_gpu_slots]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    wall_s = max(1e-6, time.monotonic() - t_wall0)
    total_frames = sum(w["frames"] for w in worker_stats.values())
    sched = FarmScheduler(db_path)
    try:
        rep = sched.telemetry_report()
    finally:
        sched.close()
    max_pv_used = max((int(w.get("peak_vram_used_bytes") or 0) for w in worker_stats.values()), default=0)
    max_pv_delta = max((int(w.get("peak_vram_delta_bytes") or 0) for w in worker_stats.values()), default=0)
    rep["peak_vram_used_bytes"] = max_pv_used
    rep["peak_vram_delta_bytes"] = max_pv_delta
    return {
        "wall_s": round(wall_s, 3),
        "total_frames": total_frames,
        "aggregate_fps": round(total_frames / wall_s, 3),
        "replay_workers_per_slot": eff_replay_workers,
        "effective_gpu_slots": [[g, si] for (g, si) in eff_gpu_slots],
        "vram_cap": vram_cap_meta,
        "hopper_ptx": eff_hopper_ptx,
        "hopper_ptx_reason": hopper_ptx_reason,
        "workers": [worker_stats[k] for k in sorted(worker_stats.keys())],
        "telemetry": rep,
        "warmup": warmup_info,
        "shader_cache_dir": eff_cache_dir,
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
        assert parse_gpu_specs("0:2,1") == [(0, 0), (0, 1), (1, 0)]
        # End-to-end heterogeneous run_farm_workers smoke with mock replay executable
        db2 = str(Path(td) / "farm_run.db")
        s2 = FarmScheduler(db2)
        s2.enqueue_gop_shards("td2", "ck2", total_frames=40, gop_size=10, backend_fp="fp2", first_frame_id=1, max_attempts=2)
        s2.close()
        mock_bin = Path(td) / "mock_replay.py"
        marker = Path(td) / "flaky_once"
        mock_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys, time\n"
            "args = sys.argv[1:]\n"
            "gpu = args[args.index('--gpu')+1]\n"
            "mfr = pathlib.Path(args[args.index('--mfr-json')+1])\n"
            "br = args[args.index('--bench-range')+1]\n"
            "time.sleep(0.01 if gpu == '0' else 0.06)\n"
            f"mk = pathlib.Path({str(marker)!r})\n"
            "if br == '21-30' and not mk.exists():\n"
            "    mk.write_text('1')\n"
            "    sys.exit(9)\n"
            "if br == '31-40':\n"
            "    print('VK_ERROR_DEVICE_LOST')\n"
            "    sys.exit(1)\n"
            "mf = int(args[args.index('--max-frames')+1])\n"
            "mfr.write_text(json.dumps({'rss_kib': 1234, 'vram_bytes': 99999999999, 'peak_vram_delta_bytes': 42000000, 'max_frames_seen': mf, 'writer': {'error_count': 0}, 'stats': {'submit_fail': 0}}))\n",
            encoding="utf-8",
        )
        mock_bin.chmod(0o755)
        summary = run_farm_workers(
            db_path=db2,
            backend_fp="fp2",
            gpu_slots=[(0, 0), (1, 0)],
            replay_bin=str(mock_bin),
            trace_dir=td,
            icd_path="/dev/null",
            out_dir=str(Path(td) / "out"),
            replay_workers=1,
            lease_sec=10.0,
            heartbeat_sec=1.0,
            poll_sleep_sec=0.05,
        )
        assert summary["telemetry"]["state_counts"]["COMPLETED"] == 3, summary
        assert summary["telemetry"]["state_counts"]["QUARANTINED"] == 1, summary
        assert summary["telemetry"]["peak_vram_bytes"] == 42000000, summary["telemetry"]
        t_off = Path(td) / "acs_mock"
        t_off.mkdir()
        (t_off / "f000000.smcl.zst").write_bytes(b"")
        (t_off / "f001600.smcl.zst").write_bytes(b"")
        (t_off / "f001665.smcl.zst").write_bytes(b"")
        assert detect_trace_first_frame_id(str(t_off)) == 1600
        db3 = str(Path(td) / "farm_off.db")
        s3 = FarmScheduler(db3)
        s3.enqueue_gop_shards("td3", "ck3", total_frames=6, gop_size=6, backend_fp="fp3", first_frame_id=1660)
        s3.close()
        out3 = Path(td) / "out3"
        sum3 = run_farm_workers(db_path=db3, backend_fp="fp3", gpu_slots=[(0, 0)], replay_bin=str(mock_bin),
                                trace_dir=str(t_off), icd_path="/dev/null", out_dir=str(out3),
                                replay_workers=1, lease_sec=10.0, heartbeat_sec=1.0, poll_sleep_sec=0.05)
        assert sum3["telemetry"]["state_counts"]["COMPLETED"] == 1
        mfrs = list(out3.rglob("mfr.json"))
        assert len(mfrs) == 1 and json.loads(mfrs[0].read_text())["max_frames_seen"] == 66
        # Verify warmup-cache-only runs once, skips on repeat, and propagates persistent cache env + thread cap
        mock_w = Path(td) / "mock_warmup.py"
        w_log = Path(td) / "w_log.txt"
        mock_w.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            f"log = pathlib.Path({str(w_log)!r})\n"
            "if '--warmup-cache-only' in args:\n"
            "    with log.open('a') as f: f.write('WARMUP:' + os.environ.get('SMRAST_EAGER_MODE_VARIANTS','') + ':' + os.environ.get('SMRAST_SHADER_CACHE_DIR','') + '\\n')\n"
            "    mfr = pathlib.Path(args[args.index('--mfr-json')+1])\n"
            "    mfr.write_text(json.dumps({'warmup_cache_only': True, 'warmup_pipes_compiled': 7}))\n"
            "    sys.exit(0)\n"
            "with log.open('a') as f: f.write('WORK:' + os.environ.get('SMRAST_SHADER_CACHE_DIR','') + ':' + os.environ.get('SMRAST_STRICT_NO_DROP','') + ':' + os.environ.get('__GL_SHADER_DISK_CACHE_SIZE','') + '\\n')\n"
            "mfr = pathlib.Path(args[args.index('--mfr-json')+1])\n"
            "mfr.write_text(json.dumps({'rss_kib': 100, 'writer': {'error_count': 0}, 'stats': {'submit_fail': 0}}))\n",
            encoding="utf-8",
        )
        mock_w.chmod(0o755)
        cdir_test = str(Path(td) / "shared_cache")
        db4 = str(Path(td) / "farm_w.db")
        s4 = FarmScheduler(db4)
        s4.enqueue_gop_shards("td4", "ck4", total_frames=4, gop_size=4, backend_fp="fp4", first_frame_id=1)
        s4.close()
        sum4 = run_farm_workers(db_path=db4, backend_fp="fp4", gpu_slots=[(0, 0), (0, 1)], replay_bin=str(mock_w),
                                trace_dir=td, icd_path="/dev/null", out_dir=str(Path(td) / "out4"),
                                shader_cache_dir=cdir_test, warmup_cache=True, trace_digest="td4",
                                lease_sec=10.0, heartbeat_sec=1.0, poll_sleep_sec=0.05)
        assert sum4["warmup"]["ran"] is True and sum4["warmup"]["skipped_cached"] is False, sum4["warmup"]
        # Second warmup call with same key must skip
        w2 = run_shared_cache_warmup(str(mock_w), td, "/dev/null", 0, "fp4", cdir_test, avail_cpus=8, trace_digest="td4")
        assert w2["skipped_cached"] is True and w2["ran"] is False, w2
        lines_w = w_log.read_text(encoding="utf-8").splitlines()
        assert lines_w[0] == f"WARMUP:1:{cdir_test}", lines_w
        assert any(ln == f"WORK:{cdir_test}:1:{8*1024*1024*1024}" for ln in lines_w), lines_w
        env_cap = build_worker_cache_env({}, cdir_test, total_workers=4, avail_cpus=16, is_warmup=False)
        assert env_cap["SMRAST_ASYNC_COMPILE_WORKERS"] == "4", env_cap
        # D08: VRAM auto-cap & Hopper PTX uniform policy & peak_vram_used_bytes precedence
        gi_mix = {
            0: {"free_bytes": 70 << 30, "total_bytes": 72 << 30, "cc_major": 12, "cc_minor": 0},
            1: {"free_bytes": 90 << 30, "total_bytes": 96 << 30, "cc_major": 9, "cc_minor": 0},
        }
        gi_hop = {
            0: {"free_bytes": 90 << 30, "total_bytes": 96 << 30, "cc_major": 9, "cc_minor": 0},
            1: {"free_bytes": 90 << 30, "total_bytes": 96 << 30, "cc_major": 9, "cc_minor": 0},
        }
        assert resolve_hopper_ptx("auto", True, [0, 1], gi_hop, base_env={}) == ("1", "auto-hopper-uniform")
        assert resolve_hopper_ptx("auto", True, [0, 1], gi_mix, base_env={}) == ("0", "auto-mixed-cc-disabled")
        assert resolve_hopper_ptx("auto", True, [0], gi_mix, base_env={}) == ("0", "auto-non-hopper")
        assert resolve_hopper_ptx("auto", False, [0, 1], gi_hop, base_env={}) == ("0", "hw-icd")
        assert resolve_hopper_ptx("off", True, [0], gi_hop, base_env={}) == ("0", "explicit-off")
        assert resolve_hopper_ptx("on", True, [0], gi_mix, base_env={}) == ("1", "explicit-on")
        assert resolve_hopper_ptx("auto", True, [0], gi_hop, base_env={"SMRAST_HOPPER_PTX": "0"}) == ("0", "env-override")
        # floor(0.85 * 70 / 14) = 4 on gpu 0 (SW default floor), floor(0.85 * 90 / 20) = 3 with warmup=20GiB
        cs1, cm1 = compute_vram_capped_slots([(0, i) for i in range(8)], gi_mix, {}, 0, True)
        assert len(cs1) == 4 and cm1["est_source"] == "sw-default" and len(cm1["adjustments"]) == 1, (cs1, cm1)
        cs2, cm2 = compute_vram_capped_slots([(1, i) for i in range(6)], gi_mix, {"peak_vram_used_bytes": 20 << 30}, 1, True)
        assert len(cs2) == 3 and cm2["est_source"] == "warmup", (cs2, cm2)
        cs3, _ = compute_vram_capped_slots([(0, i) for i in range(6)], gi_mix, {}, 0, False, est_worker_vram_mb=1024, max_workers_per_gpu=2)
        assert len(cs3) == 2, cs3
        # Tiny GPU still keeps at least 1 worker
        cs4, _ = compute_vram_capped_slots([(0, 0), (0, 1)], {0: {"free_bytes": 4 << 30, "total_bytes": 4 << 30, "cc_major": 8, "cc_minor": 6}}, {}, 0, True)
        assert cs4 == [(0, 0)], cs4
        # peak_vram_used_bytes preferred over peak_vram_delta_bytes & vram_bytes + Hopper PTX env injected
        mock_p = Path(td) / "mock_ptx.py"
        p_log = Path(td) / "p_log.txt"
        mock_p.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            f"log = pathlib.Path({str(p_log)!r})\n"
            "mfr = pathlib.Path(args[args.index('--mfr-json')+1])\n"
            "with log.open('a') as f: f.write(('W:' if '--warmup-cache-only' in args else 'R:') + os.environ.get('SMRAST_HOPPER_PTX','') + chr(10))\n"
            "mfr.write_text(json.dumps({'icd_kind': 'sw', 'cc_major': 9, 'rss_kib': 200, 'vram_bytes': 99999999999, 'peak_vram_used_bytes': 55000000, 'peak_vram_delta_bytes': 42000000, 'writer': {'error_count': 0}, 'stats': {'submit_fail': 0}}))\n",
            encoding="utf-8",
        )
        mock_p.chmod(0o755)
        db5 = str(Path(td) / "farm_p.db")
        s5 = FarmScheduler(db5)
        s5.enqueue_gop_shards("td5", "ck5", total_frames=4, gop_size=2, backend_fp="fp5", first_frame_id=1)
        s5.close()
        sum5 = run_farm_workers(
            db_path=db5, backend_fp="fp5", gpu_slots=[(0, i) for i in range(8)],
            replay_bin=str(mock_p), trace_dir=td, icd_path="/tmp/libvulkan_smrast.so",
            out_dir=str(Path(td) / "out5"), shader_cache_dir=str(Path(td) / "sc5"),
            warmup_cache=True, trace_digest="td5", est_worker_vram_mb=30720,
            lease_sec=10.0, heartbeat_sec=1.0, poll_sleep_sec=0.05,
            gpu_info_override={0: {"free_bytes": 90 << 30, "total_bytes": 96 << 30, "cc_major": 9, "cc_minor": 0}},
        )
        assert sum5["hopper_ptx"] == "1" and sum5["hopper_ptx_reason"] == "auto-hopper-uniform", sum5
        # floor(0.85 * 90 GiB / 30 GiB) = 2
        assert len(sum5["effective_gpu_slots"]) == 2, sum5
        assert sum5["telemetry"]["peak_vram_bytes"] == 55000000, sum5["telemetry"]
        assert sum5["telemetry"]["peak_vram_used_bytes"] == 55000000, sum5["telemetry"]
        assert sum5["telemetry"]["peak_vram_delta_bytes"] == 42000000, sum5["telemetry"]
        plines = p_log.read_text(encoding="utf-8").splitlines()
        assert plines[0] == "W:1" and all(x == "R:1" for x in plines[1:]), plines
        # Cached warmup must still return mfr
        w5_cached = run_shared_cache_warmup(str(mock_p), td, "/tmp/libvulkan_smrast.so", 0, "fp5", str(Path(td) / "sc5"), trace_digest="td5", hopper_ptx="1")
        assert w5_cached["skipped_cached"] is True and w5_cached["mfr"].get("peak_vram_used_bytes") == 55000000, w5_cached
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
    ap.add_argument("--run-workers", action="store_true", help="Spawn dynamic work-stealing replay workers")
    ap.add_argument("--gpus", default="", help="GPU slot spec, e.g. '0:2,1:1'")
    ap.add_argument("--replay-bin", default="./build/smrast_replay")
    ap.add_argument("--trace", default="")
    ap.add_argument("--icd", default="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")
    ap.add_argument("--pcache", default="")
    ap.add_argument("--shader-cache-dir", default="", help="Persistent shared shader/pcache/CUBIN root")
    ap.add_argument("--warmup-cache", action="store_true", help="Run single-process --warmup-cache-only before spawning workers")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--replay-workers", type=int, default=0)
    ap.add_argument("--mem-budget-mb", type=int, default=0)
    ap.add_argument("--est-worker-vram-mb", type=int, default=0, help="Estimated per-worker VRAM (MiB) for concurrency auto-cap (0 = auto)")
    ap.add_argument("--max-workers-per-gpu", type=int, default=0, help="Hard cap on workers spawned per GPU (0 = unlimited)")
    ap.add_argument("--vram-headroom-frac", type=float, default=0.85, help="Fraction of free VRAM usable by auto-capped workers (default 0.85)")
    ap.add_argument("--hopper-ptx", choices=["auto", "on", "off"], default="auto", help="Uniform SMRAST_HOPPER_PTX policy (auto enables 1 only on uniform Hopper cc=9 SW)")
    ap.add_argument("--trace-first-frame-id", type=int, default=0, help="Override trace first frame ID (0 = auto-detect from fNNNNNN.smcl*)")
    ap.add_argument("--lease-sec", type=float, default=120.0)
    ap.add_argument("--heartbeat-sec", type=float, default=15.0)
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--json-out", default="")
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
        if args.run_workers:
            if not args.gpus or not args.trace or not args.out_dir:
                print("ERROR: --run-workers requires --gpus, --trace, and --out-dir", file=sys.stderr)
                return 2
            sched.close()
            summary = run_farm_workers(
                db_path=args.db,
                backend_fp=args.backend_fp,
                gpu_slots=parse_gpu_specs(args.gpus),
                replay_bin=args.replay_bin,
                trace_dir=args.trace,
                icd_path=args.icd,
                out_dir=args.out_dir,
                pcache_path=args.pcache,
                replay_workers=args.replay_workers,
                mem_budget_mb=args.mem_budget_mb,
                lease_sec=args.lease_sec,
                heartbeat_sec=args.heartbeat_sec,
                extra_args=args.extra_arg,
                trace_first_frame_id=args.trace_first_frame_id,
                shader_cache_dir=args.shader_cache_dir,
                warmup_cache=args.warmup_cache,
                trace_digest=args.trace_digest,
                est_worker_vram_mb=args.est_worker_vram_mb,
                max_workers_per_gpu=args.max_workers_per_gpu,
                vram_headroom_frac=args.vram_headroom_frac,
                hopper_ptx=args.hopper_ptx,
            )
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0 if summary["telemetry"]["state_counts"].get("QUARANTINED", 0) == 0 else 1
        if args.report:
            print(json.dumps(sched.telemetry_report(), indent=2, sort_keys=True))
    finally:
        sched.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

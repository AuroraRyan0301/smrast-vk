#!/usr/bin/env python3
"""Single-GPU multi-process throughput benchmark for smrast_replay (C11)."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time


def parse_nvidia_smi(gpu_idx):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_idx}",
             "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=2.0
        ).strip().splitlines()
        if not out:
            return None, None
        parts = [p.strip() for p in out[0].split(",")]
        mem = float(parts[0]) if parts[0] not in ("", "[N/A]", "N/A") else None
        util = float(parts[1]) if len(parts) > 1 and parts[1] not in ("", "[N/A]", "N/A") else None
        return mem, util
    except Exception:
        return None, None


def read_proc_rss_kib(pid):
    try:
        rss = hwm = 0
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
        return rss, hwm
    except Exception:
        return 0, 0


def read_proc_cpu_s(pid, clk_tck):
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            s = f.read()
        rp = s.rfind(")")
        fields = s[rp + 2:].split()
        utime = int(fields[11])
        stime = int(fields[12])
        return (utime + stime) / clk_tck
    except Exception:
        return 0.0


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_batch(args, n, base_out, base_env):
    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    procs = []
    out_dirs = []
    log_files = []
    env = dict(base_env)
    per_w = max(1, args.total_cpus // max(1, 2 * n))
    env["SMRAST_ASYNC_COMPILE_WORKERS"] = str(per_w)

    for i in range(n):
        od = os.path.join(base_out, f"n{n}_w{i}")
        shutil.rmtree(od, ignore_errors=True)
        os.makedirs(od, exist_ok=True)
        lf = os.path.join(base_out, f"n{n}_w{i}.log")
        mj = os.path.join(base_out, f"n{n}_w{i}_mfr.json")
        cmd = [
            args.replay, args.trace,
            "--icd", args.icd,
            "--gpu", str(args.gpu),
            "--render", od,
            "--max-frames", str(args.max_frames),
            "--bench-range", args.bench_range,
            "--mfr-json", mj,
        ]
        if args.dump_from is not None:
            cmd += ["--dump-from", str(args.dump_from)]
        if args.extra_arg:
            cmd += args.extra_arg
        out_dirs.append((od, mj, lf))
        log_files.append(open(lf, "wb"))
        procs.append((cmd, log_files[-1]))

    stop_ev = threading.Event()
    stats = {"peak_vram": 0.0, "utils": [], "peak_rss_kib": 0, "cpu_last": {}}
    live_pids = []
    lock = threading.Lock()

    def sampler():
        while not stop_ev.is_set():
            m, u = parse_nvidia_smi(args.gpu)
            if m is not None and m > stats["peak_vram"]:
                stats["peak_vram"] = m
            if u is not None:
                stats["utils"].append(u)
            with lock:
                pids = list(live_pids)
            srss = 0
            for pid in pids:
                r, h = read_proc_rss_kib(pid)
                srss += r
                cs = read_proc_cpu_s(pid, clk_tck)
                if cs > stats["cpu_last"].get(pid, 0.0):
                    stats["cpu_last"][pid] = cs
            if srss > stats["peak_rss_kib"]:
                stats["peak_rss_kib"] = srss
            stop_ev.wait(0.1)

    t_thr = threading.Thread(target=sampler, daemon=True)
    t_thr.start()

    children = []
    t0 = time.monotonic()
    for cmd, fh in procs:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        children.append(p)
        with lock:
            live_pids.append(p.pid)

    rcs = []
    for p, fh in zip(children, log_files):
        try:
            rc = p.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = 124
        rcs.append(rc)
        fh.close()
    wall_s = time.monotonic() - t0
    stop_ev.set()
    t_thr.join(timeout=2.0)

    workers = []
    md5s = set()
    sum_hwm_kib = 0
    for i, (od, mj, lf) in enumerate(out_dirs):
        w = {"idx": i, "rc": rcs[i]}
        if os.path.exists(mj):
            try:
                jd = json.load(open(mj))
                w["fps"] = jd.get("fps", 0.0)
                w["avg_ms"] = jd.get("avg_ms", 0.0)
                w["median_ms"] = jd.get("median_ms", 0.0)
                w["rss_kib"] = jd.get("rss_kib", 0)
                w["dropped_draws"] = jd.get("dropped_draws", 0)
                w["tcs_fail_count"] = jd.get("tcs_fail_count", 0)
                w["gpu_active_ms"] = jd.get("gpu_active_ms")
                w["gpu_bubble_ms"] = jd.get("gpu_bubble_ms")
                sum_hwm_kib += int(w["rss_kib"] or 0)
            except Exception as e:
                w["mfr_err"] = str(e)
        if args.dump_from is not None:
            ppm = os.path.join(od, f"replay_f{args.dump_from:06d}.ppm")
            if os.path.exists(ppm):
                w["md5"] = file_md5(ppm)
                md5s.add(w["md5"])
        workers.append(w)
        if not args.keep_outputs:
            shutil.rmtree(od, ignore_errors=True)

    ok_w = [w for w in workers if w["rc"] == 0 and w.get("fps", 0.0) > 0.0]
    agg_bench_fps = sum(w["fps"] for w in ok_w)
    agg_med_fps = sum((1000.0 / w["median_ms"]) for w in ok_w if w.get("median_ms", 0.0) > 0.0)
    agg_wall_fps = (len(ok_w) * args.max_frames / wall_s) if wall_s > 0 else 0.0
    cpu_pct = 100.0 * sum(stats["cpu_last"].values()) / wall_s if wall_s > 0 else 0.0
    avg_util = sum(stats["utils"]) / len(stats["utils"]) if stats["utils"] else None
    drops = sum(int(w.get("dropped_draws", 0) or 0) for w in workers)
    tcs_f = sum(int(w.get("tcs_fail_count", 0) or 0) for w in workers)
    return {
        "n": n,
        "ok": len(ok_w),
        "failed": n - len(ok_w),
        "rcs": rcs,
        "wall_s": round(wall_s, 3),
        "agg_bench_fps": round(agg_bench_fps, 2),
        "agg_med_fps": round(agg_med_fps, 2),
        "agg_wall_fps": round(agg_wall_fps, 2),
        "per_proc_bench_fps": round(agg_bench_fps / max(1, len(ok_w)), 2),
        "per_proc_med_ms": round(sum(w["median_ms"] for w in ok_w) / max(1, len(ok_w)), 3) if ok_w else 0.0,
        "peak_vram_mib": round(stats["peak_vram"], 1),
        "sum_peak_rss_mib": round(max(stats["peak_rss_kib"], sum_hwm_kib) / 1024.0, 1),
        "cpu_pct_total": round(cpu_pct, 1),
        "avg_gpu_util_pct": round(avg_util, 1) if avg_util is not None else None,
        "md5_unique": len(md5s),
        "md5_sample": next(iter(md5s), None),
        "dropped_draws": drops,
        "tcs_fail_count": tcs_f,
        "workers": workers,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--icd", required=True)
    ap.add_argument("--shader-dir", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--max-frames", type=int, required=True)
    ap.add_argument("--bench-range", required=True)
    ap.add_argument("--dump-from", type=int, default=None)
    ap.add_argument("--concurrencies", default="1,2,3,4")
    ap.add_argument("--total-cpus", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--label", default="mp")
    ap.add_argument("--work-dir", default="/tmp/smrast_mp_bench")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--keep-outputs", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)
    base_env = dict(os.environ)
    base_env["SMRAST_SHADER_DIR"] = args.shader_dir
    base_env["SMRAST_SHADER_CACHE_DIR"] = args.cache_dir
    base_env.setdefault("__GL_SHADER_DISK_CACHE_PATH", os.path.join(args.cache_dir, "gl"))
    base_env.setdefault("__GL_SHADER_DISK_CACHE_SIZE", str(8 << 30))
    base_env.setdefault("CUDA_CACHE_PATH", os.path.join(args.cache_dir, "cuda"))
    base_env.setdefault("CUDA_CACHE_MAXSIZE", str(8 << 30))
    for kv in args.env:
        k, v = kv.split("=", 1)
        base_env[k] = v

    if args.warmup:
        run_batch(args, 1, os.path.join(args.work_dir, args.label + "_warm"), base_env)

    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    results = []
    base_fps = None
    print(f"=== C11 MP [{args.label}] trace={os.path.basename(args.trace)} range={args.bench_range} gpu={args.gpu} ===")
    for n in concs:
        r = run_batch(args, n, os.path.join(args.work_dir, args.label), base_env)
        if base_fps is None and r["n"] == 1 and r["agg_bench_fps"] > 0:
            base_fps = r["agg_bench_fps"]
        eff = (r["agg_bench_fps"] / (n * base_fps)) if (base_fps and n > 0) else 0.0
        r["scale_eff"] = round(eff, 3)
        results.append(r)
        print(f"  N={n}: ok={r['ok']}/{n} agg_fps={r['agg_bench_fps']:7.2f} (med={r['agg_med_fps']:7.2f} wall={r['agg_wall_fps']:6.2f}) "
              f"per={r['per_proc_bench_fps']:6.2f} eff={eff:.2f} wall={r['wall_s']:5.1f}s "
              f"vram={r['peak_vram_mib']:6.0f}MiB rss={r['sum_peak_rss_mib']:6.0f}MiB cpu={r['cpu_pct_total']:5.0f}% "
              f"md5u={r['md5_unique']} drop={r['dropped_draws']}")
        sys.stdout.flush()

    payload = {"label": args.label, "trace": args.trace, "bench_range": args.bench_range, "gpu": args.gpu, "results": results}
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()

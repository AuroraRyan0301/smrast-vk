#!/usr/bin/env python3
"""
Unified 3-Way Automated SmRast-VK Benchmark Runner & Quality Analyzer
Targets:
  - rtx_hw     : LC0 GPU 0 Native NVIDIA RTX PRO 5000 Vulkan ICD (Ground Truth)
  - rtx_smrast : LC0 GPU 0 Latest SmRast-VK (f65eedd) Compute Rasterizer
  - h20_smrast : v2v_1125 GPU 0 Real NVIDIA H20 SmRast-VK (f65eedd) Compute Rasterizer

Usage:
  python3 run_bench.py --mode rtx_hw --manifest manifest.json
  python3 run_bench.py --mode rtx_smrast --manifest manifest.json
  python3 run_bench.py --mode h20_smrast --manifest manifest.json
  python3 run_bench.py --analyze --manifest manifest.json --out report_dir
"""
import argparse, glob, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

def default_paths(mode):
    if mode in ("rtx_hw", "rtx_smrast"):
        return {
            "replay": "/workspace/smrast_bench/tools/vksdk_new/1.4.363.1/x86_64/bin/gfxrecon-replay",
            "replay_lib": "/workspace/smrast_bench/tools/vksdk_new/1.4.363.1/x86_64/lib",
            "smrast_replay": "/workspace/smrast_bucketA/build/smrast_replay",
            "smrast_icd_so": "/lib/x86_64-linux-gnu/libvulkan.so.1" if mode == "rtx_hw" else "/workspace/smrast_bucketA/build/libvulkan_smrast.so",
            "layer_path": "/workspace/smrast_bench/layers/explicit_layer.d",
            "icd": "/usr/share/vulkan/icd.d/nvidia_icd.json" if mode == "rtx_hw" else "/workspace/smrast_bucketA/build/smrast_icd.json",
            "shader_dir": "/workspace/smrast_bucketA/build",
            "cache_dir": f"/workspace/smrast_bench/cache/{mode}",
            "out_root": f"/workspace/smrast_bench/out/{mode}",
            "trace_root": "/workspace/smrast_bench/traces/pruned",
            "calllog_root": "/workspace/smrast_bench/calllogs",
        }
    else:  # h20_smrast
        return {
            "replay": "/workspace/smrast_bench/tools/gfxr105/bin/gfxrecon-replay",
            "replay_lib": "/workspace/smrast_bench/tools/gfxr105/lib",
            "smrast_replay": "/workspace/smrast_bucketA/build/smrast_replay",
            "smrast_icd_so": "/workspace/smrast_bucketA/build/libvulkan_smrast.so",
            "layer_path": "/workspace/smrast_bench/layers/explicit_layer.d",
            "icd": "/workspace/smrast_bucketA/build/smrast_icd.json",
            "shader_dir": "/workspace/smrast_bucketA/build",
            "cache_dir": "/workspace/smrast_bench/cache/h20_smrast",
            "out_root": "/workspace/smrast_bench/out/h20_smrast",
            "trace_root": "/workspace/smrast_bench/traces/pruned",
            "calllog_root": "/workspace/smrast_bench/calllogs",
        }

def build_env(mode, cfg, cache_group, is_calllog=False):
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    if not is_calllog:
        env["VK_ICD_FILENAMES"] = cfg["icd"]
        env["VK_DRIVER_FILES"] = cfg["icd"]
        env["VK_LAYER_PATH"] = cfg["layer_path"]
        env["VK_INSTANCE_LAYERS"] = "VK_LAYER_TRIM_SEM_FIX"
        env["LD_LIBRARY_PATH"] = cfg["replay_lib"] + ":" + env.get("LD_LIBRARY_PATH", "")
    else:
        env.pop("VK_INSTANCE_LAYERS", None)
        if mode == "rtx_hw":
            env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
            env["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    nv_cache = os.path.join(cfg["cache_dir"], "nv_glcache")
    os.makedirs(nv_cache, exist_ok=True)
    env["__GL_SHADER_DISK_CACHE"] = "1"
    env["__GL_SHADER_DISK_CACHE_PATH"] = nv_cache
    env["__GL_SHADER_DISK_CACHE_SKIP_CLEANUP"] = "1"
    if mode in ("rtx_smrast", "h20_smrast"):
        sm_cache = os.path.join(cfg["cache_dir"], "smrast_cache", cache_group)
        os.makedirs(sm_cache, exist_ok=True)
        env["SMRAST_GPU_INDEX"] = "0"
        env["SMRAST_SHADER_DIR"] = cfg["shader_dir"]
        env["SMRAST_SHADER_CACHE_DIR"] = sm_cache
        env["SMRAST_ALLOW_BAR1_HVV"] = "1"
        env["SMRAST_NO_ASYNC_COMPILE"] = "1"
        if mode == "rtx_smrast":
            env["SMRAST_REAL_ICD"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
            env["SMRAST_HOPPER_PTX"] = "0"
    return env

def parse_replay_stdout(txt):
    res = {}
    m = re.search(r"Load time:\s*([0-9.]+)\s*seconds", txt)
    if m: res["load_time_s"] = float(m.group(1))
    m = re.search(r"Total time:\s*([0-9.]+)\s*seconds", txt)
    if m: res["total_time_s"] = float(m.group(1))
    m = re.search(r"(?:Replay|Measured) FPS:\s*([0-9.]+)\s*fps,\s*([0-9.]+)\s*seconds,\s*(\d+)\s*frames?", txt)
    if m:
        res["replay_fps"] = float(m.group(1))
        res["replay_s"] = float(m.group(2))
        res["replay_frames"] = int(m.group(3))
    return res

def dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try: total += os.path.getsize(os.path.join(root, fn))
            except OSError: pass
    return total

def run_smcalllog_group(mode, cfg, cl_dir, spots, results, out_json, timeout_s):
    from PIL import Image
    cache_group = spots[0].get("cache_group", "ac_shadows")
    env = build_env(mode, cfg, cache_group, is_calllog=True)

    # Union of all eval frames & combined bench range across spots sharing cl_dir
    all_eval = set()
    min_lo, max_hi = None, 0
    spot_ranges = {}
    for sp in spots:
        ev = [int(x.strip()) for x in str(sp["eval_frames"]).split(",") if x.strip()]
        all_eval.update(ev)
        r_lo, r_hi = [int(x) for x in str(sp["mfr_range"]).split("-")]
        spot_ranges[sp["name"]] = (ev, r_lo, r_hi)
        min_lo = r_lo if min_lo is None else min(min_lo, r_lo)
        max_hi = max(max_hi, r_hi)
    max_frame = max([max_hi] + list(all_eval))
    eval_csv = ",".join(str(x) for x in sorted(all_eval))
    bench_str = f"{min_lo}-{max_hi}"

    grp_dir = os.path.join(cfg["out_root"], "_calllog_" + os.path.basename(cl_dir.rstrip("/")))
    raw_dir = os.path.join(grp_dir, "raw_ppm")
    shutil.rmtree(raw_dir, ignore_errors=True)
    os.makedirs(raw_dir, exist_ok=True)
    pcache_args = []
    if mode == "rtx_hw":
        os.makedirs(cfg["cache_dir"], exist_ok=True)
        pcache_args = ["--pcache", os.path.join(cfg["cache_dir"], f"{cache_group}_hw_pcache.bin")]

    base_cmd = [
        cfg["smrast_replay"], cl_dir,
        "--render", raw_dir,
        "--icd", cfg["smrast_icd_so"],
        "--gpu", "0",
        "--max-frames", str(max_frame),
    ] + pcache_args

    print(f"\n[{mode}] === SmCallLog GROUP: {os.path.basename(cl_dir)} ({len(spots)} spots, frames 1..{max_frame}, bench={bench_str}) ===", flush=True)
    # Pass 1: Quality dump (also warms pipeline/driver cache)
    mfr1 = os.path.join(grp_dir, "mfr_pass1.json")
    cmd1 = base_cmd + ["--dump-frames", eval_csv, "--bench-range", bench_str, "--mfr-json", mfr1]
    t0 = time.time()
    p1 = subprocess.run(cmd1, env=env, capture_output=True, text=True, timeout=timeout_s)
    dt1 = time.time() - t0
    open(os.path.join(grp_dir, "pass1_frames.log"), "w").write(p1.stdout + "\n--- STDERR ---\n" + p1.stderr)
    print(f"  Pass1 (frames): rc={p1.returncode} wall={dt1:.2f}s eval={len(all_eval)}", flush=True)

    # Pass 2: Warm-cache pure timing run (NO frame readback!)
    mfr2 = os.path.join(grp_dir, "mfr_pass2.json")
    if os.path.exists(mfr2): os.remove(mfr2)
    cmd2 = base_cmd + ["--dump-from", "999999999", "--bench-range", bench_str, "--mfr-json", mfr2]
    t0 = time.time()
    p2 = subprocess.run(cmd2, env=env, capture_output=True, text=True, timeout=timeout_s)
    dt2 = time.time() - t0
    open(os.path.join(grp_dir, "pass2_perf.log"), "w").write(p2.stdout + "\n--- STDERR ---\n" + p2.stderr)
    mfr_data = json.load(open(mfr2)) if os.path.exists(mfr2) else {}
    ftimes = mfr_data.get("frame_times_ms", [])
    print(f"  Pass2 (perf)  : rc={p2.returncode} wall={dt2:.2f}s bench_frames={len(ftimes)} overall_fps={mfr_data.get('fps', 0.0):.2f}", flush=True)

    cl_bytes = dir_size_bytes(cl_dir)
    for sp in spots:
        name = sp["name"]
        ev, r_lo, r_hi = spot_ranges[name]
        sdir = os.path.join(cfg["out_root"], name)
        fdir = os.path.join(sdir, "frames")
        shutil.rmtree(fdir, ignore_errors=True)
        os.makedirs(fdir, exist_ok=True)
        pngs = []
        for f in ev:
            src_ppm = os.path.join(raw_dir, f"replay_f{f:06d}.ppm")
            if os.path.exists(src_ppm):
                dst_png = os.path.join(fdir, f"f_{f:06d}.png")
                Image.open(src_ppm).convert("RGB").save(dst_png)
                pngs.append(dst_png)
        # Slice per-spot frame_times_ms from Pass 2 warm run
        s0 = max(0, r_lo - min_lo)
        s1 = min(len(ftimes), r_hi - min_lo + 1)
        sub = ftimes[s0:s1]
        if sub:
            avg_ms = sum(sub) / len(sub)
            fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
            srt = sorted(sub)
            med_ms = srt[len(srt) // 2]
            p95_ms = srt[min(len(srt) - 1, int(math.floor(0.95 * (len(srt) - 1))))]
            p99_ms = srt[min(len(srt) - 1, int(math.floor(0.99 * (len(srt) - 1))))]
        else:
            avg_ms = fps = med_ms = p95_ms = p99_ms = 0.0
        print(f"  -> {name}: pngs={len(pngs)}/{len(ev)} fps={fps:.2f} (avg={avg_ms:.2f}ms med={med_ms:.2f}ms p95={p95_ms:.2f}ms)", flush=True)
        results["spots"][name] = {
            "game": sp.get("game", ""),
            "description": sp.get("description", ""),
            "type": "smcalllog",
            "total_frames": len(sub) if sub else (r_hi - r_lo + 1),
            "trace_bytes": cl_bytes,
            "pass1_rc": p1.returncode,
            "pass1_wall_s": round(dt1, 3),
            "png_count": len(pngs),
            "png_files": [os.path.basename(x) for x in pngs],
            "pass2_rc": p2.returncode,
            "pass2_wall_s": round(dt2, 3),
            "fps": round(fps, 3),
            "ms_per_frame": round(avg_ms, 3),
            "median_ms": round(med_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "p99_ms": round(p99_ms, 3),
            "stats": mfr_data.get("stats", {}),
            "gpu": mfr_data.get("gpu", ""),
        }
        json.dump(results, open(out_json, "w"), indent=2)

def run_mode(mode, manifest_path, spots_filter=None, timeout_s=900):
    manifest = json.load(open(manifest_path))
    cfg = default_paths(mode)
    os.makedirs(cfg["out_root"], exist_ok=True)
    out_json = os.path.join(cfg["out_root"], f"results_{mode}.json")
    if spots_filter and os.path.exists(out_json):
        results = json.load(open(out_json))
        results["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    else:
        results = {"mode": mode, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "spots": {}}

    # Group smcalllog spots by calllog directory so shared captures replay only once per pass
    cl_groups = {}
    cl_order = []
    for spot in manifest["spots"]:
        name = spot["name"]
        if spots_filter and name not in spots_filter:
            continue
        if spot.get("type") == "smcalllog":
            cl = spot["calllog"]
            if not os.path.isabs(cl):
                cl = os.path.join(cfg["calllog_root"], cl)
            if not os.path.isdir(cl):
                print(f"[{mode}] SKIP {name}: missing calllog dir {cl}", flush=True)
                continue
            if cl not in cl_groups:
                cl_groups[cl] = []
                cl_order.append(cl)
            cl_groups[cl].append(spot)
            continue
        trace = spot["trace"]
        if not os.path.isabs(trace):
            trace = os.path.join(cfg["trace_root"], trace)
        if not os.path.exists(trace):
            print(f"[{mode}] SKIP {name}: missing {trace}", flush=True)
            continue

        sdir = os.path.join(cfg["out_root"], name)
        fdir = os.path.join(sdir, "frames")
        shutil.rmtree(fdir, ignore_errors=True)
        os.makedirs(fdir, exist_ok=True)
        cache_group = spot.get("cache_group", spot.get("game", name).lower().replace(" ", "_").replace("'", ""))
        env = build_env(mode, cfg, cache_group)

        eval_frames = spot.get("eval_frames", "1,12,23,34,45")
        mfr_range = spot.get("mfr_range", f"1-{spot.get('total_frames', 45) + 1}")
        common_args = [
            cfg["replay"], "--gpu", "0", "--swapchain", "offscreen",
            "-m", "rebind", "--remove-unsupported", "--pcj", "16", "--omit-pipeline-cache-data",
        ]

        print(f"\n[{mode}] === SPOT: {name} ({spot.get('game','')}) ===", flush=True)
        # Pass 1: Quality dump (also warms shader/pipeline cache)
        cmd1 = common_args + [
            "--screenshots", eval_frames,
            "--screenshot-format", "png",
            "--screenshot-dir", fdir,
            "--screenshot-prefix", "f",
            trace,
        ]
        t0 = time.time()
        p1 = subprocess.run(cmd1, env=env, capture_output=True, text=True, timeout=timeout_s)
        dt1 = time.time() - t0
        open(os.path.join(sdir, "pass1_frames.log"), "w").write(p1.stdout + "\n--- STDERR ---\n" + p1.stderr)
        pngs = sorted(glob.glob(os.path.join(fdir, "*.png")))
        print(f"  Pass1 (frames): rc={p1.returncode} wall={dt1:.2f}s pngs={len(pngs)}", flush=True)

        # Pass 2: Warm-cache pure timing run (NO screenshot readback!)
        mfr_file = os.path.join(sdir, "mfr.json")
        if os.path.exists(mfr_file):
            os.remove(mfr_file)
        cmd2 = common_args + [
            "--mfr", mfr_range,
            "--quit-after-measurement-range",
            "--measurement-file", mfr_file,
            trace,
        ]
        t0 = time.time()
        p2 = subprocess.run(cmd2, env=env, capture_output=True, text=True, timeout=timeout_s)
        dt2 = time.time() - t0
        open(os.path.join(sdir, "pass2_perf.log"), "w").write(p2.stdout + "\n--- STDERR ---\n" + p2.stderr)
        parsed = parse_replay_stdout(p2.stdout + "\n" + p2.stderr)
        mfr_data = json.load(open(mfr_file)) if os.path.exists(mfr_file) else {}
        fps = parsed.get("replay_fps", 0.0)
        if not fps and "frame_stats" in mfr_data:
            fps = float(mfr_data["frame_stats"].get("fps", 0.0))
        ms = (1000.0 / fps) if fps > 0 else 0.0
        print(f"  Pass2 (perf)  : rc={p2.returncode} wall={dt2:.2f}s fps={fps:.2f} ({ms:.2f} ms/f) load={parsed.get('load_time_s', 0):.2f}s", flush=True)

        results["spots"][name] = {
            "game": spot.get("game", ""),
            "description": spot.get("description", ""),
            "total_frames": spot.get("total_frames", 0),
            "trace_bytes": os.path.getsize(trace),
            "pass1_rc": p1.returncode,
            "pass1_wall_s": round(dt1, 3),
            "png_count": len(pngs),
            "png_files": [os.path.basename(x) for x in pngs],
            "pass2_rc": p2.returncode,
            "pass2_wall_s": round(dt2, 3),
            "fps": round(fps, 3),
            "ms_per_frame": round(ms, 3),
            "parsed": parsed,
            "mfr": mfr_data,
        }
        json.dump(results, open(out_json, "w"), indent=2)

    for cl in cl_order:
        run_smcalllog_group(mode, cfg, cl, cl_groups[cl], results, out_json, timeout_s)

    print(f"\n[{mode}] Wrote {out_json}", flush=True)

def compute_ssim_rgb(a, b):
    """Fast exact windowed SSIM (8x8 box mean/var/cov) on float32 [0..255] RGB."""
    import numpy as np
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    # Downsample into 8x8 blocks (exact non-overlapping window SSIM, fast & deterministic)
    h, w, c = a.shape
    hb, wb = (h // 8) * 8, (w // 8) * 8
    a = a[:hb, :wb, :].reshape(hb // 8, 8, wb // 8, 8, c)
    b = b[:hb, :wb, :].reshape(hb // 8, 8, wb // 8, 8, c)
    mu_a = a.mean(axis=(1, 3))
    mu_b = b.mean(axis=(1, 3))
    va = ((a - mu_a[:, None, :, None, :]) ** 2).mean(axis=(1, 3))
    vb = ((b - mu_b[:, None, :, None, :]) ** 2).mean(axis=(1, 3))
    cov = ((a - mu_a[:, None, :, None, :]) * (b - mu_b[:, None, :, None, :])).mean(axis=(1, 3))
    num = (2.0 * mu_a * mu_b + C1) * (2.0 * cov + C2)
    den = (mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2)
    return float((num / den).mean())

def compare_pair(path_a, path_b):
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        b = np.asarray(Image.open(path_b).convert("RGB").resize((a.shape[1], a.shape[0]), Image.BILINEAR), dtype=np.float32)
    ad = np.abs(b - a)
    mse = float(np.mean(ad * ad))
    psnr = 99.99 if mse == 0.0 else float(10.0 * math.log10(255.0 * 255.0 / mse))
    ssim = compute_ssim_rgb(a, b)
    mae = float(ad.mean())
    maxd = float(ad.max())
    ex0 = float((ad == 0).mean() * 100.0)
    gt5 = float((ad.max(axis=2) > 5.0).mean() * 100.0)
    return {"psnr_db": round(psnr, 2), "ssim": round(ssim, 4), "mae": round(mae, 3), "max_diff": round(maxd, 1), "exact0_pct": round(ex0, 2), "gt5_pct": round(gt5, 2)}

def analyze(manifest_path, root_dir, out_dir):
    import numpy as np
    from PIL import Image, ImageDraw
    manifest = json.load(open(manifest_path))
    os.makedirs(out_dir, exist_ok=True)
    modes = ["rtx_hw", "rtx_smrast", "h20_smrast"]
    res = {}
    for m in modes:
        p = os.path.join(root_dir, m, f"results_{m}.json")
        res[m] = json.load(open(p)) if os.path.exists(p) else {"spots": {}}

    summary = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "spots": []}
    md = [
        "# SmRast-VK 3-Way Automated Benchmark Report",
        "",
        "> **Targets**: `RTX_NATIVE_HW (GT)` (RTX PRO 5000 Blackwell 595) vs `RTX_SMRAST` (SmRast-VK on RTX PRO 5000, `SMRAST_HOPPER_PTX=0`) vs `H20_SMRAST` (SmRast-VK on Real NVIDIA H20 535, Hopper PTX)",
        "> **Captures**: Assassin's Creed Unity (DX11/DXVK via `.gfxr`) & Assassin's Creed Shadows (DX12/vkd3d-proton via `SmCallLog v3.0`)",
        "",
        "| Game | Spot | Frames | RTX HW (GT) FPS | RTX SmRast FPS | H20 SmRast FPS | RTX SmRast vs GT (PSNR / SSIM / MAE) | H20 SmRast vs GT (PSNR / SSIM / MAE) | H20 vs RTX SmRast (PSNR / SSIM) |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]

    for spot in manifest["spots"]:
        name = spot["name"]
        game = spot.get("game", "")
        r_hw = res["rtx_hw"]["spots"].get(name, {})
        r_rs = res["rtx_smrast"]["spots"].get(name, {})
        r_h2 = res["h20_smrast"]["spots"].get(name, {})

        def frame_map(m):
            d = os.path.join(root_dir, m, name, "frames")
            return {os.path.basename(x): x for x in sorted(glob.glob(os.path.join(d, "*.png")))}

        fm_hw, fm_rs, fm_h2 = frame_map("rtx_hw"), frame_map("rtx_smrast"), frame_map("h20_smrast")
        common_rs = sorted(set(fm_hw) & set(fm_rs))
        common_h2 = sorted(set(fm_hw) & set(fm_h2))
        common_x  = sorted(set(fm_rs) & set(fm_h2))

        def agg(keys, ma, mb):
            if not keys: return None
            rows = [compare_pair(ma[k], mb[k]) for k in keys]
            return {
                "n_frames": len(rows),
                "psnr_db": round(sum(r["psnr_db"] for r in rows) / len(rows), 2),
                "ssim": round(sum(r["ssim"] for r in rows) / len(rows), 4),
                "mae": round(sum(r["mae"] for r in rows) / len(rows), 3),
                "gt5_pct": round(sum(r["gt5_pct"] for r in rows) / len(rows), 2),
                "per_frame": dict(zip(keys, rows)),
            }

        m_rs_gt = agg(common_rs, fm_hw, fm_rs)
        m_h2_gt = agg(common_h2, fm_hw, fm_h2)
        m_h2_rs = agg(common_x,  fm_rs, fm_h2)

        # Render 4-panel visual proof grid for middle common frame
        common_all = sorted(set(fm_hw) & set(fm_rs) & set(fm_h2))
        grid_path = None
        if common_all:
            mid = common_all[len(common_all) // 2]
            W, H = 640, 360
            im_hw = Image.open(fm_hw[mid]).convert("RGB")
            im_rs = Image.open(fm_rs[mid]).convert("RGB")
            im_h2 = Image.open(fm_h2[mid]).convert("RGB")
            diff10 = np.clip(np.abs(np.asarray(im_h2, dtype=np.float32) - np.asarray(im_hw, dtype=np.float32)) * 10.0, 0, 255).astype(np.uint8)
            im_df = Image.fromarray(diff10)
            canvas = Image.new("RGB", (W * 2, (H + 28) * 2), (16, 18, 24))
            panels = [
                (im_hw, f"{name} | RTX_NATIVE_HW (GT) | {r_hw.get('fps',0):.1f} FPS"),
                (im_rs, f"RTX_SMRAST | {r_rs.get('fps',0):.1f} FPS | PSNR={m_rs_gt['psnr_db']:.2f}dB SSIM={m_rs_gt['ssim']:.4f}"),
                (im_h2, f"H20_SMRAST | {r_h2.get('fps',0):.1f} FPS | PSNR={m_h2_gt['psnr_db']:.2f}dB SSIM={m_h2_gt['ssim']:.4f}"),
                (im_df, f"10x |H20_SMRAST - GT| | MAE={m_h2_gt['mae']:.2f} (>5/255: {m_h2_gt['gt5_pct']:.2f}%)"),
            ]
            draw = ImageDraw.Draw(canvas)
            for idx, (im, lbl) in enumerate(panels):
                px = (idx % 2) * W
                py = (idx // 2) * (H + 28)
                canvas.paste(im.resize((W, H), Image.BILINEAR), (px, py + 28))
                draw.text((px + 10, py + 7), lbl, fill=(235, 240, 250))
            grid_path = os.path.join(out_dir, f"grid_{name}.png")
            canvas.save(grid_path)

        def fmt_q(q):
            return f"{q['psnr_db']:.2f} dB / {q['ssim']:.4f} / {q['mae']:.2f}" if q else "N/A"
        def fmt_x(q):
            return f"{q['psnr_db']:.2f} dB / {q['ssim']:.4f}" if q else "N/A"

        md.append(
            f"| {game} | `{name}` | {spot.get('total_frames',0)} | "
            f"{r_hw.get('fps',0):.2f} ({r_hw.get('ms_per_frame',0):.1f}ms) | "
            f"{r_rs.get('fps',0):.2f} ({r_rs.get('ms_per_frame',0):.1f}ms) | "
            f"{r_h2.get('fps',0):.2f} ({r_h2.get('ms_per_frame',0):.1f}ms) | "
            f"{fmt_q(m_rs_gt)} | {fmt_q(m_h2_gt)} | {fmt_x(m_h2_rs)} |"
        )
        summary["spots"].append({
            "name": name, "game": game, "description": spot.get("description", ""),
            "total_frames": spot.get("total_frames", 0),
            "rtx_hw": r_hw, "rtx_smrast": r_rs, "h20_smrast": r_h2,
            "rtx_smrast_vs_gt": m_rs_gt, "h20_smrast_vs_gt": m_h2_gt, "h20_vs_rtx_smrast": m_h2_rs,
            "grid_png": os.path.basename(grid_path) if grid_path else None,
        })

    open(os.path.join(out_dir, "benchmark_report.md"), "w").write("\n".join(md) + "\n")
    json.dump(summary, open(os.path.join(out_dir, "benchmark_report.json"), "w"), indent=2)
    print("\n".join(md))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rtx_hw", "rtx_smrast", "h20_smrast"])
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default="/workspace/smrast_bench/out")
    ap.add_argument("--out", default="/workspace/smrast_bench/report")
    ap.add_argument("--spots", nargs="*")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()
    if args.analyze:
        analyze(args.manifest, args.root, args.out)
    elif args.mode:
        run_mode(args.mode, args.manifest, args.spots, args.timeout)
    else:
        ap.error("Specify --mode or --analyze")

if __name__ == "__main__":
    main()

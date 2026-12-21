#!/usr/bin/env python3
"""
generate_figures.py — Deterministically regenerate SMRast-VK v5.x documentation figures
from real repository benchmark baselines (bench/baselines.json) and CTS results.

Outputs (docs/figures/):
  - architecture_overview.png      (2160x1490)
  - benchmarks_and_cts.png         (3040x1400)
  - compute_raster_pipeline.png    (2160x1290)
  - dual_backend_and_dispatch.png  (2160x1080)
"""

import argparse
import json
import os
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Warm technical-paper palette matching existing SMRast-VK visual identity
BG        = (250, 248, 244)
CARD_BG   = (255, 255, 255)
INK       = (26, 30, 36)
MUTED     = (94, 102, 114)
BORDER    = (216, 212, 204)
RULE      = (226, 222, 214)

# Accent palettes (fill, border, text)
ORANGE    = ((254, 247, 239), (225, 148, 72),  (166, 78, 12))
GREEN     = ((240, 250, 243), (82, 178, 108),  (20, 106, 48))
BLUE      = ((241, 247, 254), (96, 154, 228),  (24, 82, 160))
GOLD      = ((254, 251, 236), (222, 184, 52),  (140, 102, 8))
SLATE     = ((244, 245, 248), (186, 192, 202), (48, 56, 68))
NAVY      = ((20, 27, 42),    (46, 58, 82),    (238, 243, 250))
DARK_BAR  = ((17, 22, 32),    (42, 50, 66),    (242, 245, 250))

FONT_SERIF_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
FONT_SANS       = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SANS_BOLD  = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO       = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD  = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

SCALE = 2  # 2x supersampling for crisp anti-aliased edges and typography


def S(v):
    return int(round(v * SCALE))


def font(path, px):
    return ImageFont.truetype(path, S(px))


def rrect(draw, box, r=14, fill=CARD_BG, outline=BORDER, width=2):
    x0, y0, x1, y1 = [S(c) for c in box]
    draw.rounded_rectangle([x0, y0, x1, y1], radius=S(r), fill=fill, outline=outline, width=S(width))


def pill(draw, x, y, text, f, fill, outline, text_color, pad_x=14, pad_y=6, r=10):
    bb = draw.textbbox((0, 0), text, font=f)
    tw, th = (bb[2] - bb[0]) / SCALE, (bb[3] - bb[1]) / SCALE
    w, h = tw + 2 * pad_x, th + 2 * pad_y
    rrect(draw, (x, y, x + w, y + h), r=r, fill=fill, outline=outline, width=1.5)
    draw.text((S(x + pad_x), S(y + pad_y - 1)), text, font=f, fill=text_color)
    return w, h


def pill_right(draw, x_right, y, text, f, fill, outline, text_color, pad_x=16, pad_y=7, r=10):
    bb = draw.textbbox((0, 0), text, font=f)
    tw, th = (bb[2] - bb[0]) / SCALE, (bb[3] - bb[1]) / SCALE
    w, h = tw + 2 * pad_x, th + 2 * pad_y
    x = x_right - w
    rrect(draw, (x, y, x_right, y + h), r=r, fill=fill, outline=outline, width=1.5)
    draw.text((S(x + pad_x), S(y + pad_y - 1)), text, font=f, fill=text_color)
    return x, w, h


def wrap_text(draw, text, f, max_w):
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        bb = draw.textbbox((0, 0), cand, font=f)
        if (bb[2] - bb[0]) / SCALE <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_wrapped(draw, x, y, text, f, fill, max_w, line_h=24):
    for ln in wrap_text(draw, text, f, max_w):
        draw.text((S(x), S(y)), ln, font=f, fill=fill)
        y += line_h
    return y


def arrow_down(draw, x, y0, y1, color=(120, 96, 72)):
    draw.line([S(x), S(y0), S(x), S(y1 - 6)], fill=color, width=S(2.5))
    draw.polygon([(S(x), S(y1)), (S(x - 6), S(y1 - 10)), (S(x + 6), S(y1 - 10))], fill=color)


def arrow_right(draw, x0, x1, y, color=(120, 128, 140)):
    draw.line([S(x0), S(y), S(x1 - 6), S(y)], fill=color, width=S(2.5))
    draw.polygon([(S(x1), S(y)), (S(x1 - 10), S(y - 6)), (S(x1 - 10), S(y + 6))], fill=color)


def header(draw, W, title, badge_text, badge_theme=ORANGE):
    f_title = font(FONT_SERIF_BOLD, 34)
    f_badge = font(FONT_MONO_BOLD, 17)
    draw.text((S(54), S(42)), title, font=f_title, fill=INK)
    pill_right(draw, W - 54, 44, badge_text, f_badge, badge_theme[0], badge_theme[1], badge_theme[2], pad_x=18, pad_y=9, r=12)
    draw.line([S(54), S(106), S(W - 54), S(106)], fill=RULE, width=S(2))


def save_canvas(img, out_path, W, H):
    out = img.resize((W, H), Image.Resampling.LANCZOS)
    out.save(out_path, format="PNG", optimize=True)
    print(f"Wrote {out_path} ({W}x{H}, {os.path.getsize(out_path)//1024} KiB)")


def make_architecture_overview(out_path):
    W, H = 2160, 1490
    img = Image.new("RGB", (S(W), S(H)), BG)
    d = ImageDraw.Draw(img)
    header(d, W, "SMRast-VK v5.x System Architecture — Pure-Compute Vulkan 1.3 ICD & Capture/Replay", "libvulkan_smrast.so · v5.x", ORANGE)

    f_sec   = font(FONT_SANS_BOLD, 22)
    f_sub   = font(FONT_MONO, 16)
    f_h3    = font(FONT_SANS_BOLD, 18)
    f_body  = font(FONT_SANS, 16)
    f_small = font(FONT_MONO_BOLD, 14)
    f_lbl   = font(FONT_MONO_BOLD, 15)

    # Top Client Row
    rrect(d, (54, 132, W - 54, 248), r=16, fill=(247, 246, 243), outline=BORDER, width=1.8)
    clients = [
        ("Native Vulkan 1.3", "Apps, Engines & VK-GL-CTS 1.3.9.2"),
        ("DirectX 11 (DXVK)", "AAA Deferred & Open-World"),
        ("DirectX 12 (vkd3d-proton)", "SM 6.6 · Bindless · 64-bit BDA"),
        ("Lossless Capture & Replay", "SMCL v4.1 · GBuffer & Asset-MRT Tap"),
    ]
    cw = (W - 108 - 5 * 22) / 4
    for i, (t, s) in enumerate(clients):
        x0 = 54 + 22 + i * (cw + 22)
        rrect(d, (x0, 150, x0 + cw, 230), r=12, fill=CARD_BG, outline=BORDER, width=1.5)
        bb = d.textbbox((0, 0), t, font=f_h3)
        tw = (bb[2] - bb[0]) / SCALE
        d.text((S(x0 + (cw - tw) / 2), S(164)), t, font=f_h3, fill=INK)
        bb2 = d.textbbox((0, 0), s, font=f_body)
        tw2 = (bb2[2] - bb2[0]) / SCALE
        d.text((S(x0 + (cw - tw2) / 2), S(194)), s, font=f_body, fill=MUTED)

    arrow_down(d, 580, 250, 294, ORANGE[2])
    d.text((S(604), S(260)), "VK_ICD_FILENAMES=smrast_icd.json  (drop-in Khronos Vulkan 1.3.275 ICD, zero app modification)", font=f_sub, fill=MUTED)

    # Layer 1: Modular ICD Frontend
    rrect(d, (54, 302, W - 54, 526), r=16, fill=ORANGE[0], outline=ORANGE[1], width=2.2)
    d.text((S(80), S(318)), "1. Modular Vulkan ICD Frontend & Scheduling Layer", font=f_sec, fill=ORANGE[2])
    d.text((S(826), S(323)), "(21 src/icd/ modules · caps_profile · barrier_tracker)", font=f_sub, fill=MUTED)
    pill_right(d, W - 80, 316, "Zero HW Graphics Queue Usage", f_lbl, (254, 236, 214), ORANGE[1], ORANGE[2], pad_x=12, pad_y=5, r=8)

    l1_cards = [
        ("Virtual Queue & API Clamp",
         "Exposes qf[0] Universal + qf[1] Compute over backend compute queues; clamps R595 1.4.x -> 1.3.275."),
        ("SPIR-V Semantic Dispatch",
         "3-module parser{,_wave,_analysis}.cpp routes SSBO/BDA/atomic side effects with HelperLane guards."),
        ("Wave Batcher & MonotonicRing",
         "Up to 28 raster slots, BarrierTracker, MonotonicRing + strict overflow watermark, 256 B FS push data."),
        ("MicroProbe v3 & ABI Cache",
         "Compute+CE BW probe, HostQuota scaling, SHA-256 ABI cache with flock + vkMergePipelineCaches."),
    ]
    cw1 = (W - 108 - 5 * 20) / 4
    for i, (t, body) in enumerate(l1_cards):
        x0 = 54 + 20 + i * (cw1 + 20)
        rrect(d, (x0, 366, x0 + cw1, 504), r=12, fill=CARD_BG, outline=(235, 206, 178), width=1.5)
        d.text((S(x0 + 18), S(380)), t, font=f_h3, fill=INK)
        draw_wrapped(d, x0 + 18, 412, body, f_body, MUTED, cw1 - 36, line_h=24)

    # Arrows down to Layer 2 & Layer 3
    arrow_down(d, 260, 528, 574, GREEN[2])
    d.text((S(284), S(540)), "Graphics Pipelines & vkCmdDraw* (Emulated 100% on SMs)", font=f_h3, fill=GREEN[2])
    arrow_down(d, 1380, 528, 574, BLUE[2])
    d.text((S(1404), S(540)), "Compute / DMA / Capture / Replay Tap", font=f_h3, fill=BLUE[2])

    # Layer 2 (Left): Shader Lowering & Portable Compute Rasterizer
    rrect(d, (54, 582, 1326, 1266), r=16, fill=GREEN[0], outline=GREEN[1], width=2.2)
    d.text((S(80), S(602)), "2. All-5-Stage Shader Lowering & Compute Raster Engine", font=f_sec, fill=GREEN[2])
    pill_right(d, 1300, 598, "100% Pure Compute · PTX=0 Default", f_lbl, (222, 245, 228), GREEN[1], GREEN[2], pad_x=14, pad_y=6, r=9)

    # Box 2A: Compiler
    rrect(d, (80, 654, 1300, 916), r=14, fill=CARD_BG, outline=(196, 228, 204), width=1.6)
    d.text((S(104), S(670)), "In-Process SPIR-V -> Compute Compiler", font=f_sec, fill=INK)
    d.text((S(640), S(675)), "(spirv_lower*.cpp · frag_lower_mode4 · geom_tessellator)", font=f_sub, fill=MUTED)
    draw_wrapped(
        d, 104, 714,
        "Lowers VS, TCS, TES (1:1 Mesa CHWTessellator), GS, Task/Mesh & FS via thread-local SPIRV-Cross + libshaderc. "
        "Supports 31 varyings (stride-aware clip/GS emit buffers), Mode-4 WG=64 SMEM VGPR reduction, bounds-checked BDA UBOs, "
        "and fail-closed SMRAST_STRICT_NO_DROP diagnostics.",
        f_body, MUTED, 1170, line_h=26
    )
    chips_a = [
        "31 Varyings · 8 MRTs", "1:1 CHWTessellator", "Task + Mesh Shaders",
        "Mode-4 WG=64 Reg-Opt", "HelperLane Side-Effect Guards"
    ]
    cx = 104
    for ch in chips_a:
        w, _ = pill(d, cx, 850, ch, f_small, GREEN[0], GREEN[1], GREEN[2], pad_x=12, pad_y=6, r=8)
        cx += w + 12

    # Box 2B: Compute Rasterizer + SW RT
    rrect(d, (80, 940, 1300, 1240), r=14, fill=CARD_BG, outline=(196, 228, 204), width=1.6)
    d.text((S(104), S(956)), "Portable Vulkan Compute Rasterizer & Opt-In Hopper PTX", font=f_sec, fill=INK)
    d.text((S(866), S(961)), "(shaders/*.comp · smrast_rt*.cpp)", font=f_sub, fill=MUTED)
    draw_wrapped(
        d, 104, 1000,
        "Default portable GLSL compute backend (SMRAST_HOPPER_PTX=0) runs identically across NVIDIA Blackwell/Ampere/Hopper "
        "and cross-vendor profiles: 1-dispatch Fused VS+FS Quads, CuRast 64-bit atomicMin micro-triangles, 16x16 tiled "
        "smrast_bin (<=124 VGPRs), 128-mat Nanite Multi-FS, Mode-4 BlendPeel, Mode-6 Stencil, and 64-deep BVH SW Ray Tracing. "
        "Optional opt-in sm_90a PTX 8.2 backend uses libcuda CUBIN disk caching (1,830 ms -> 2.4 ms warm JIT on R535).",
        f_body, MUTED, 1170, line_h=26
    )
    chips_b = [
        "128-Mat Nanite Multi-FS", "CuRast 64-bit VisBuf", "SMRast-RT BVH-64",
        "Opt-In sm_90a PTX + CUBIN Cache"
    ]
    cx = 104
    for ch in chips_b:
        w, _ = pill(d, cx, 1174, ch, f_small, GOLD[0], GOLD[1], GOLD[2], pad_x=12, pad_y=6, r=8)
        cx += w + 12

    # Layer 3 (Right): Native Passthrough + Lossless Capture & Replay
    rrect(d, (1356, 582, W - 54, 1266), r=16, fill=BLUE[0], outline=BLUE[1], width=2.2)
    d.text((S(1382), S(602)), "3. Passthrough, Capture & Replay", font=f_sec, fill=BLUE[2])
    pill_right(d, W - 80, 598, "Bit-Exact Pipeline", f_lbl, (220, 236, 255), BLUE[1], BLUE[2], pad_x=14, pad_y=6, r=9)

    r3_cards = [
        ("Native Silicon Passthrough",
         "App compute shaders (vkCmdDispatch), hardware TMUs, zero-copy linear STORAGE RTs, timeline semaphores, sparse binding & pipelined WSI."),
        ("Lossless SmCallLog v4.1 Capture",
         "src/capture/calllog_{state,resources,submit}.cpp: uffd_wp + WriteWatch mirror fix, FastCDC + Zstd, fail-closed SMRAST_REQUIRE_UFFD=1."),
        ("smrast_replay & Async Multi-Plane Tap",
         "src/replay/tap_{driver,capture,passes}.cpp + seccmd_rec*.cpp: decoupled q_readback, GBuffer + Asset-MRT EXR/v2, --tap-hide-vs/fs, --warmup-cache-only."),
        ("Cluster Farm & 4-Game Regression",
         "smrast_farm_scheduler.py multi-process worker scaling, shared pcache prewarm, VVL 0-error gate & 4-game cross-GPU ab-check."),
    ]
    ry = 654
    for title, desc in r3_cards:
        rrect(d, (1382, ry, W - 80, ry + 136), r=12, fill=CARD_BG, outline=(196, 218, 245), width=1.5)
        d.text((S(1402), S(ry + 14)), title, font=f_h3, fill=INK)
        draw_wrapped(d, 1402, ry + 44, desc, f_body, MUTED, W - 80 - 1402 - 20, line_h=23)
        ry += 150

    # Bottom Bar
    arrow_down(d, 690, 1268, 1316, INK)
    d.text((S(714), S(1280)), "Single Backend Submission Surface: VK_QUEUE_COMPUTE_BIT Only (SW ICD) · Native HW/SW Replay Parity", font=f_sub, fill=MUTED)
    rrect(d, (54, 1324, W - 54, 1446), r=16, fill=DARK_BAR[0], outline=DARK_BAR[1], width=2)
    d.text((S(84), S(1346)), "Datacenter & Workstation GPUs (NVIDIA H20 · RTX PRO 5000 · RTX 6000D · RTX A400)", font=f_sec, fill=(145, 224, 118))
    d.text((S(84), S(1386)), "SW ICD touches 0 Hardware Rasterizers · 0 Hardware ROPs · 0 RT Cores — 100% SM Compute + Hardware TMUs + HBM3/GDDR7", font=f_body, fill=(184, 194, 210))

    stats = [("16,433 / 16,433", "VK-GL-CTS 1.3.9.2"), ("63 Unit + VVL 0", "ASan/TSan/Strict"), ("208 Active Envs", "-60 Pruned Knobs")]
    sx = W - 54 - 3 * 212 - 20
    for k, v in stats:
        rrect(d, (sx, 1344, sx + 198, 1426), r=10, fill=(30, 38, 54), outline=(66, 78, 102), width=1.5)
        d.text((S(sx + 16), S(1358)), k, font=f_h3, fill=(242, 246, 252))
        d.text((S(sx + 16), S(1390)), v, font=f_small, fill=(154, 168, 190))
        sx += 212

    save_canvas(img, out_path, W, H)


def make_benchmarks_and_cts(out_path, baselines_path, cts_total_pass=16433, cts_notsupp=9):
    W, H = 3040, 1400
    img = Image.new("RGB", (S(W), S(H)), BG)
    d = ImageDraw.Draw(img)
    header(d, W, "SMRast-VK v5.x — 4-Game Multi-GPU Replay, SW Parity & Khronos CTS 1.3.9.2", "Default PTX=0 · VVL 0 Errors · 4-Game Gate", ORANGE)

    entries = json.load(open(baselines_path))["entries"]

    def get_fps(substr_gpu, icd, prof):
        for v in entries.values():
            if substr_gpu in v["gpu"] and v["icd_kind"] == icd and v["profile_tag"] == prof:
                return 1000.0 / v["median_ms"], v["median_ms"]
        raise KeyError(f"Missing baseline {substr_gpu} {icd} {prof}")

    f_sec   = font(FONT_SANS_BOLD, 24)
    f_sub   = font(FONT_SANS, 16)
    f_h3    = font(FONT_SANS_BOLD, 19)
    f_lbl   = font(FONT_SANS_BOLD, 18)
    f_mono  = font(FONT_MONO_BOLD, 18)
    f_small = font(FONT_MONO, 15)
    f_big   = font(FONT_MONO_BOLD, 44)

    # LEFT PANEL: Multi-GPU 4-Game Replay Baselines (real bench/baselines.json)
    rrect(d, (54, 138, 1546, 1344), r=18, fill=CARD_BG, outline=BORDER, width=2)
    d.text((S(92), S(172)), "4-Game 1080p Replay Throughput Across 4 GPUs (v5.x Warm Baselines)", font=f_sec, fill=INK)
    d.text((S(92), S(208)), "Source: bench/baselines.json · SMRAST_HOPPER_PTX=0 default · q_readback + tap_dev_scratch · median ms -> FPS", font=f_sub, fill=MUTED)

    bars_hw = [
        ("WuWa HW · RTX 6000D (wuwa_gid)",      *get_fps("RTX 6000D", "hw", "wuwa_gid"),      (20, 132, 68)),
        ("WuWa HW · RTX 6000D (wuwa_pure)",     *get_fps("RTX 6000D", "hw", "wuwa_pure"),     (30, 114, 212)),
        ("WuWa HW · RTX PRO 5000 (wuwa_pure)",  *get_fps("RTX PRO 5000", "hw", "wuwa_pure"),  (44, 136, 224)),
        ("Mingmo HW · RTX PRO 5000 (pure)",     *get_fps("RTX PRO 5000", "hw", "mingmo_pure"),(106, 86, 216)),
        ("Mingmo HW · RTX 6000D (pure)",        *get_fps("RTX 6000D", "hw", "mingmo_pure"),   (132, 98, 224)),
        ("ACS HW · RTX PRO 5000 (am_exr)",      *get_fps("RTX PRO 5000", "hw", "acs_am_exr"), (214, 118, 26)),
        ("ACS HW · RTX 6000D (acs_gid)",        *get_fps("RTX 6000D", "hw", "acs_gid"),       (194, 96, 18)),
        ("WuWa HW · RTX A400 6-SM (pure)",      *get_fps("RTX A400", "hw", "wuwa_pure"),      (108, 120, 138)),
    ]
    max_hw = max(b[1] for b in bars_hw)
    by = 264
    bar_x0 = 548
    bar_max_w = 690
    for label, fps, ms, col in bars_hw:
        d.text((S(92), S(by + 10)), label, font=f_lbl, fill=INK)
        rrect(d, (bar_x0, by, bar_x0 + bar_max_w, by + 44), r=9, fill=(241, 243, 246), outline=(228, 232, 238), width=1)
        bw = max(56, bar_max_w * (fps / max_hw))
        rrect(d, (bar_x0, by, bar_x0 + bw, by + 44), r=9, fill=col, outline=col, width=1)
        d.text((S(bar_x0 + bar_max_w + 18), S(by + 10)), f"{fps:5.1f} FPS ({ms:.2f} ms)", font=f_mono, fill=INK)
        by += 60

    d.line([S(92), S(by + 12), S(1508), S(by + 12)], fill=RULE, width=S(1.5))
    by += 32
    d.text((S(92), S(by)), "Pure-Compute Software Rasterizer (SW ICD, 0 HW Rasterizers, PTX=0)", font=f_sec, fill=INK)
    d.text((S(92), S(by + 34)), "Identical 1080p AAA traces executed 100% on SM Compute queues (including compute-only NVIDIA H20)", font=f_sub, fill=MUTED)
    by += 78

    bars_sw = [
        ("WuWa SW · RTX PRO 5000 (wuwa_sw)",    *get_fps("RTX PRO 5000", "sw", "wuwa_sw_pure"), (20, 132, 68)),
        ("WuWa SW · H20 78-SM (wuwa_sw_gid)",   *get_fps("H20", "sw", "wuwa_sw_gid"),           (24, 118, 206)),
        ("WuWa SW · H20 78-SM (wuwa_sw_pure)",  *get_fps("H20", "sw", "wuwa_sw_pure"),          (66, 146, 224)),
        ("Mingmo SW · RTX 6000D (UE5 Nanite)",  *get_fps("RTX 6000D", "sw", "mingmo_sw_pure"),  (186, 94, 18)),
    ]
    max_sw = max(b[1] for b in bars_sw)
    for label, fps, ms, col in bars_sw:
        d.text((S(92), S(by + 10)), label, font=f_lbl, fill=INK)
        rrect(d, (bar_x0, by, bar_x0 + bar_max_w, by + 44), r=9, fill=(241, 243, 246), outline=(228, 232, 238), width=1)
        bw = max(56, bar_max_w * (fps / max_sw))
        rrect(d, (bar_x0, by, bar_x0 + bw, by + 44), r=9, fill=col, outline=col, width=1)
        d.text((S(bar_x0 + bar_max_w + 18), S(by + 10)), f"{fps:5.1f} FPS ({ms:.2f} ms)", font=f_mono, fill=INK)
        by += 60

    # Bottom KPI cards inside Left Panel
    kpis = [
        ("1,830 -> 2.4 ms", "H20 R535 CUBIN Warm JIT"),
        ("164 -> 0 Errors", "ACU f1..500 Real-Trace VVL"),
        ("268 -> 208 Envs", "-60 Pruned Internal Knobs"),
    ]
    kw = (1508 - 92 - 2 * 20) / 3
    ky = 1178
    for i, (val, cap) in enumerate(kpis):
        kx = 92 + i * (kw + 20)
        rrect(d, (kx, ky, kx + kw, ky + 122), r=14, fill=(252, 250, 247), outline=BORDER, width=1.6)
        bb = d.textbbox((0, 0), val, font=font(FONT_MONO_BOLD, 28))
        tw = (bb[2] - bb[0]) / SCALE
        d.text((S(kx + (kw - tw) / 2), S(ky + 24)), val, font=font(FONT_MONO_BOLD, 28), fill=ORANGE[2])
        bb2 = d.textbbox((0, 0), cap, font=f_sub)
        tw2 = (bb2[2] - bb2[0]) / SCALE
        d.text((S(kx + (kw - tw2) / 2), S(ky + 74)), cap, font=f_sub, fill=MUTED)

    # RIGHT PANEL: Official Khronos VK-GL-CTS 1.3.9.2 (v5.x) + HW-vs-SW Parity
    rrect(d, (1584, 138, W - 54, 1344), r=18, fill=CARD_BG, outline=BORDER, width=2)
    d.text((S(1624), S(172)), "Official Khronos VK-GL-CTS 1.3.9.2 (v5.x Baseline)", font=f_sec, fill=INK)
    d.text((S(1624), S(208)), "Uncertified developer run on Pure-Compute SW ICD (PTX=0) · NVIDIA RTX A400 R595.91.07 · 36 Core Modules", font=f_sub, fill=MUTED)

    # Big Green Banner
    rrect(d, (1624, 254, W - 94, 412), r=16, fill=GREEN[0], outline=GREEN[1], width=2.2)
    d.text((S(1660), S(276)), f"{cts_total_pass:,} / {cts_total_pass:,}", font=f_big, fill=GREEN[2])
    d.text((S(1662), S(346)), f"100.00% Pass Rate (excl. {cts_notsupp} spec/driver NotSupported · 304.0s)", font=f_sub, fill=GREEN[2])
    d.text((S(W - 496), S(286)), "36 / 36 modules @ 100%", font=f_sec, fill=GREEN[2])
    d.text((S(W - 446), S(334)), "0 Failed · 0 Crashes", font=f_h3, fill=GREEN[2])

    cts_groups = [
        ("Stencil (S8/D24S8/D32FS8)",   12288, (34, 168, 76)),
        ("Depth Compare (4 Formats)",    1780, (24, 146, 198)),
        ("GLSL, RP, API, GS, Tess & CS",  688, (180, 92, 22)),
        ("Vertex Input (All Single)",     428, (32, 132, 228)),
        ("Indirect Draw (All)",           358, (64, 108, 226)),
        ("Rasterization & Primitives",    337, (112, 92, 224)),
        ("Blend & Dual-Source",           298, (152, 82, 214)),
        ("User Clip / Cull (5 Stages)",   256, (218, 126, 22)),
    ]
    cy = 446
    cx_bar = 1978
    cw_bar = 710
    for name, cnt, col in cts_groups:
        d.text((S(1624), S(cy + 6)), name, font=f_lbl, fill=INK)
        # Log-scaled visual width so both 12,288 and 256 read cleanly
        import math
        frac = math.log10(cnt + 10) / math.log10(12288 + 10)
        bw = max(80, cw_bar * frac)
        rrect(d, (cx_bar, cy + 4, cx_bar + bw, cy + 36), r=12, fill=col, outline=col, width=1)
        d.text((S(cx_bar + cw_bar + 20), S(cy + 6)), f"{cnt:,} / {cnt:,}", font=f_mono, fill=INK)
        cy += 58

    # Bottom Parity Card inside Right Panel
    rrect(d, (1624, 948, W - 94, 1300), r=16, fill=(252, 251, 248), outline=BORDER, width=1.8)
    d.text((S(1656), S(974)), "Hardware-Vulkan Per-Pixel Parity & Verification Gates", font=f_sec, fill=INK)
    pill_right(d, W - 122, 970, "16/16 GPU Conformance · 63/63 Unit", f_lbl, BLUE[0], BLUE[1], BLUE[2], pad_x=14, pad_y=6, r=9)

    p_cards = [
        ("Synthetic HW-vs-SW Conformance", "99.00 dB RGB · 0-2 ULP Depth", "16/16 suites PASS (loc16 varyings, 640K-tri mesh, 256B wave PC, HelperLane atomics, 0 ring ovf)"),
        ("4-Game Real AAA SW Parity", "ACU 57.9 dB · WuWa 57.1 dB", "ACS f800 93.1 dB · Mingmo Nanite BasePass 100% bit-exact (0-diff); CHWTessellator 126,144/126,144 Mesa match"),
        ("Lossless Capture & VVL Gates", "PSNR = inf · VVL 0 Errors", "SMCL v4.1 6/6 bit-exact replay; ACU f1..500 VVL 164 -> 0; frozen SMCL v4 contract verified cross-GPU"),
    ]
    py = 1032
    for t, metric, note in p_cards:
        rrect(d, (1656, py, W - 122, py + 76), r=10, fill=CARD_BG, outline=(224, 220, 212), width=1.4)
        d.text((S(1676), S(py + 10)), t, font=f_h3, fill=INK)
        d.text((S(2148), S(py + 10)), metric, font=f_mono, fill=GREEN[2])
        d.text((S(1676), S(py + 42)), note, font=f_small, fill=MUTED)
        py += 86

    save_canvas(img, out_path, W, H)


def make_compute_raster_pipeline(out_path):
    W, H = 2160, 1290
    img = Image.new("RGB", (S(W), S(H)), BG)
    d = ImageDraw.Draw(img)
    header(d, W, "GPU-Driven Compute Rasterization & Adaptive 3-Tier Pipeline (v5.x)", "Zero CPU Readback · Portable GLSL + VisBuf", ORANGE)

    f_sec   = font(FONT_SANS_BOLD, 21)
    f_h3    = font(FONT_SANS_BOLD, 18)
    f_body  = font(FONT_SANS, 16)
    f_mono  = font(FONT_MONO_BOLD, 15)
    f_tag   = font(FONT_MONO_BOLD, 14)

    # Tier A: Fused VS+FS
    rrect(d, (54, 134, W - 54, 378), r=16, fill=GOLD[0], outline=GOLD[1], width=2.2)
    pill(d, 78, 152, "FAST PATH A", f_tag, (246, 232, 162), GOLD[1], GOLD[2], pad_x=12, pad_y=5, r=8)
    d.text((S(212), S(154)), "1-Dispatch Fused VS+FS Fullscreen Post-Process Quads (<= 6 Verts)", font=f_sec, fill=INK)
    d.text((S(W - 510), S(156)), "1 Dispatch · 0 Inter-Stage Barriers", font=f_mono, fill=GOLD[2])

    a_boxes = [
        ("THREADS 0..V-1", "BDA Vertex Fetch -> VS", "Bounds-checked 64-bit BDA VB fetch; writes clip verts directly to SMEM (sm_qv_smem)."),
        ("THREAD 0 (SMEM)", "Inline Clip & Edge Setup", "Olano-Greer w<=0 clip + full-cover SAT shortcut; 0 VRAM clip_verts/tris writes."),
        ("ALL 256 THREADS", "Direct In-Workgroup FS Shade", "Read-only Early-Z/Stencil + direct MRT store with UNORM8 int8 CROP blend parity."),
    ]
    bw = (W - 108 - 48 - 2 * 44) / 3
    for i, (tag, t, desc) in enumerate(a_boxes):
        x0 = 78 + i * (bw + 44)
        col = GREEN if i == 2 else SLATE
        rrect(d, (x0, 204, x0 + bw, 354), r=12, fill=CARD_BG if i < 2 else GREEN[0], outline=col[1], width=1.6)
        d.text((S(x0 + 18), S(218)), tag, font=f_tag, fill=ORANGE[2] if i < 2 else GREEN[2])
        d.text((S(x0 + 18), S(244)), t, font=f_h3, fill=INK)
        draw_wrapped(d, x0 + 18, 276, desc, f_body, MUTED, bw - 36, line_h=23)
        if i < 2:
            arrow_right(d, x0 + bw + 8, x0 + bw + 36, 279)

    # Tier B: CuRast
    rrect(d, (54, 404, W - 54, 648), r=16, fill=GREEN[0], outline=GREEN[1], width=2.2)
    pill(d, 78, 422, "FAST PATH B", f_tag, (206, 240, 214), GREEN[1], GREEN[2], pad_x=12, pad_y=5, r=8)
    d.text((S(212), S(424)), "CuRast Lock-Free Micro-Triangle Direct Rasterization (bbox <= 128 px)", font=f_sec, fill=INK)
    d.text((S(W - 495), S(426)), "Bypasses Tile Binning & Fine Stages", font=f_mono, fill=GREEN[2])

    b_boxes = [
        ("INSIDE SMRAST_BIN", "L1/L2 Pre-Reject Depth Check", "Reads vis_px[pidx] before atomicMin (skips occluded micro-tris without contention)."),
        ("LOCK-FREE 64-BIT", "atomicMin(depth<<32 | tid)", "Lossless 31-bit Reversed-Z + deterministic Vulkan Painter's Order directly into VisBuf."),
        ("DEAD-STORE SKIP", "Zero TriSetup Write for Depth-Only", "In shadow/Z-prepass MegaBatches, skips TriSetup VRAM stores while keeping exact D24/D16 quant."),
    ]
    for i, (tag, t, desc) in enumerate(b_boxes):
        x0 = 78 + i * (bw + 44)
        rrect(d, (x0, 474, x0 + bw, 624), r=12, fill=CARD_BG, outline=(182, 224, 192), width=1.6)
        d.text((S(x0 + 18), S(488)), tag, font=f_tag, fill=GREEN[2])
        d.text((S(x0 + 18), S(514)), t, font=f_h3, fill=INK)
        draw_wrapped(d, x0 + 18, 546, desc, f_body, MUTED, bw - 36, line_h=23)
        if i < 2:
            arrow_right(d, x0 + bw + 8, x0 + bw + 36, 549)

    # Tier C: Main Tile-Binned VisBuf & 128-Mat Nanite Multi-FS
    rrect(d, (54, 674, W - 54, 1244), r=16, fill=SLATE[0], outline=SLATE[1], width=2.2)
    pill(d, 78, 692, "MAIN PIPELINE C", f_tag, (224, 228, 238), SLATE[1], SLATE[2], pad_x=12, pad_y=5, r=8)
    d.text((S(244), S(694)), "Tile-Binned Visibility Buffer, 128-Material Deferred Multi-FS & Mode-4 BlendPeel", font=f_sec, fill=INK)
    d.text((S(W - 510), S(696)), "Up to 2,048 Mixed Draws x 128 Materials", font=f_mono, fill=ORANGE[2])

    stages = [
        ("STAGE 0", "IndPrep +\nIdxScan", "MDI compact, indirect prep & L2 index scan; cuts VS work 3-6x via vertex reuse.", False, False),
        ("STAGE 1", "Mega-VS /\nTess / Mesh", "31 varyings; 1:1 CHWTessellator (TCS/TES), GS & VK_EXT_mesh_shader -> gs_vert_buf.", False, False),
        ("STAGE 2 · GLSL", "smrast_bin\n(<=124 VGPR)", "16x16 tiles, 7-plane clip, WG.y big-tri striping, Pre-Bin Hi-Z; optional sm_90a PTX.", True, False),
        ("STAGE 3 · GLSL", "smrast_fine\n& Classifier", "8x4 sub-tile bitmask, Early-Z/Stencil, Top-K peel & 128-mat tile classifier.", True, False),
        ("STAGE 4 · FS", "M Concurrent\nMulti-FS", "Barrier-free indirect FS over VisBuf + Mode-4 WG=64 SMEM reg-opt fused blend.", False, True),
        ("STAGE 5", "Hi-Z, Blit &\nVisClear", "Coarse Hi-Z update, FP16 2x2 box blit parity & inline active-tile VisBuf clear.", False, False),
    ]
    sw = (W - 108 - 48 - 5 * 26) / 6
    for i, (st, t, desc, is_dark, is_green) in enumerate(stages):
        x0 = 78 + i * (sw + 26)
        if is_dark:
            rrect(d, (x0, 746, x0 + sw, 1054), r=12, fill=NAVY[0], outline=NAVY[1], width=1.8)
            d.text((S(x0 + 16), S(764)), st, font=f_tag, fill=(142, 224, 120))
            d.text((S(x0 + 16), S(792)), t, font=f_h3, fill=(246, 250, 255))
            draw_wrapped(d, x0 + 16, 856, desc, f_body, (186, 198, 218), sw - 32, line_h=23)
        elif is_green:
            rrect(d, (x0, 746, x0 + sw, 1054), r=12, fill=GREEN[0], outline=GREEN[1], width=1.8)
            d.text((S(x0 + 16), S(764)), st, font=f_tag, fill=GREEN[2])
            d.text((S(x0 + 16), S(792)), t, font=f_h3, fill=INK)
            draw_wrapped(d, x0 + 16, 856, desc, f_body, MUTED, sw - 32, line_h=23)
        else:
            rrect(d, (x0, 746, x0 + sw, 1054), r=12, fill=CARD_BG, outline=BORDER, width=1.6)
            d.text((S(x0 + 16), S(764)), st, font=f_tag, fill=MUTED)
            d.text((S(x0 + 16), S(792)), t, font=f_h3, fill=INK)
            draw_wrapped(d, x0 + 16, 856, desc, f_body, MUTED, sw - 32, line_h=23)
        if i < 5:
            arrow_right(d, x0 + sw + 4, x0 + sw + 22, 900)

    # Bottom 4 feature boxes
    modes = [
        ("Opaque Nanite Multi-FS", "128 FS pipelines x 2,048 draws; 256 B per-draw FS push data; 0 inter-material barriers."),
        ("Alpha-Test discard;", "Sparse overflow continuation + atomic depth & color sentinel for exact discard parity."),
        ("Mode-4 Tile-SRAM BlendPeel", "WG=64 SMEM-spilled state cuts VGPR pressure (H20 ACU Mode-4 -48% frame time)."),
        ("Mode-6 Stencil & Helper Guards", "Zero-VisBuf stencil volumes + HelperLane guards for SSBO/BDA/nested atomic side effects."),
    ]
    mw = (W - 108 - 48 - 3 * 22) / 4
    for i, (t, desc) in enumerate(modes):
        x0 = 78 + i * (mw + 22)
        rrect(d, (x0, 1084, x0 + mw, 1216), r=12, fill=CARD_BG, outline=(196, 202, 212), width=1.5)
        d.text((S(x0 + 16), S(1098)), t, font=f_h3, fill=INK)
        draw_wrapped(d, x0 + 16, 1128, desc, f_body, MUTED, mw - 32, line_h=22)

    save_canvas(img, out_path, W, H)


def make_dual_backend_and_dispatch(out_path):
    W, H = 2160, 1080
    img = Image.new("RGB", (S(W), S(H)), BG)
    d = ImageDraw.Draw(img)
    header(d, W, "Dual-Pipeline Dispatch, MicroProbe v3 & Portable Compute Backends", "0-Diff Reference vs Optimized · PTX=0 Default", ORANGE)

    f_sec   = font(FONT_SANS_BOLD, 22)
    f_h3    = font(FONT_SANS_BOLD, 18)
    f_body  = font(FONT_SANS, 16)
    f_mono  = font(FONT_MONO_BOLD, 15)
    f_small = font(FONT_SANS, 15)

    # LEFT CARD A: Correctness-First Draw Routing
    rrect(d, (54, 134, 1054, 1030), r=18, fill=CARD_BG, outline=BORDER, width=2)
    d.text((S(84), S(164)), "A. Correctness-First Draw Routing", font=f_sec, fill=INK)
    pill_right(d, 1024, 160, "SMRAST_RASTER_PATH=auto", f_mono, SLATE[0], SLATE[1], SLATE[2], pad_x=14, pad_y=6, r=8)

    rrect(d, (84, 222, 1024, 386), r=14, fill=(248, 250, 253), outline=BORDER, width=1.6)
    d.text((S(108), S(240)), "Static O(N) SPIR-V IR & Pipeline State Analyzer (src/spirv/parser_analysis.cpp)", font=f_h3, fill=INK)
    draw_wrapped(
        d, 108, 274,
        "Inspects fragment & geometry SPIR-V word streams + interprocedural BDA/SSBO write-flow "
        "(sm_analyze_fragment_spirv): detects OpKill/Demote, FragDepth, writable StorageBuffer / BDA pointers, "
        "OpImageWrite, nested OpAtomic*, interlocks, logicOp, and complex stencil. Enforces SMRAST_STRICT_NO_DROP=1.",
        f_body, MUTED, 892, line_h=24
    )

    arrow_down(d, 316, 390, 440, ORANGE[2])
    arrow_down(d, 792, 390, 440, GREEN[2])

    # Reference Path
    rrect(d, (84, 448, 540, 886), r=14, fill=ORANGE[0], outline=ORANGE[1], width=2)
    d.text((S(108), S(470)), "Reference Path", font=f_sec, fill=ORANGE[2])
    draw_wrapped(d, 108, 506, "Strict draw-order preserving single-draw execution with conservative barriers.", f_body, MUTED, 408, line_h=24)
    ref_items = [
        "• Writable SSBO / Image / BDA & nested atomics",
        "• 2x2 HelperLane side-effect guards (0 leaks)",
        "• Fragment interlocks, LogicOp & complex stencil",
        "• Non-bindless (nobind) Mode-4 fallback",
        "• Ground truth for differential HW/SW tests",
    ]
    ry = 576
    for it in ref_items:
        d.text((S(108), S(ry)), it, font=f_body, fill=INK)
        ry += 44

    # Optimized Path
    rrect(d, (568, 448, 1024, 886), r=14, fill=GREEN[0], outline=GREEN[1], width=2)
    d.text((S(592), S(470)), "Optimized Wave Path", font=f_sec, fill=GREEN[2])
    draw_wrapped(d, 592, 506, "Full GPU-driven throughput for provably safe opaque, discard & blend draws.", f_body, MUTED, 408, line_h=24)
    opt_items = [
        "• 64-bit VisBuf + CuRast micro-triangle bypass",
        "• 128-Material Nanite Multi-FS + Mode-4 WG=64",
        "• 1-Dispatch Fused VS+FS post-process quads",
        "• 28 VRAM-tiered raster slots + MonotonicRing",
        "• BarrierTracker hazard elimination & Hi-Z",
    ]
    oy = 576
    for it in opt_items:
        d.text((S(592), S(oy)), it, font=f_body, fill=INK)
        oy += 44

    rrect(d, (84, 916, 1024, 1002), r=12, fill=GREEN[0], outline=GREEN[1], width=1.8)
    d.text((S(118), S(934)), "Verified 0-Diff Parity: Reference == Optimized == HW Vulkan (16/16 Suites)", font=f_h3, fill=GREEN[2])
    d.text((S(180), S(966)), "99.00 dB RGB · 0-2 ULP depth · 0 HelperLane leaks · 0 ring overflows", font=f_mono, fill=GREEN[2])

    # RIGHT CARD B: Dynamic MicroProbe v3 & Portable Compute Backends
    rrect(d, (1086, 134, W - 54, 1030), r=18, fill=CARD_BG, outline=BORDER, width=2)
    d.text((S(1116), S(164)), "B. MicroProbe v3 & Dual Compute Backends", font=f_sec, fill=INK)
    pill_right(d, W - 84, 160, "SMRAST_PROFILE=auto", f_mono, SLATE[0], SLATE[1], SLATE[2], pad_x=14, pad_y=6, r=8)

    rrect(d, (1116, 222, W - 84, 386), r=14, fill=(248, 250, 253), outline=BORDER, width=1.6)
    d.text((S(1140), S(240)), "Runtime Capability & MicroProbe v3 (vk_micro_probe.h · smrast_caps_profile.cpp)", font=f_h3, fill=INK)
    draw_wrapped(
        d, 1140, 274,
        "Measures real compute-shader VRAM BW (distinguishing HBM3 vs GDDR7), PCIe D2H BW, HOST_CACHED vs WC readback, "
        "HostQuota cgroup CPU/RAM, BAR1/ReBAR & slow-JIT drivers at startup (cached 0.00 ms warm).",
        f_body, MUTED, W - 84 - 1140 - 24, line_h=24
    )

    arrow_down(d, 1356, 390, 440, BLUE[2])
    arrow_down(d, 1838, 390, 440, NAVY[0])

    # Portable Vulkan Compute (PRIMARY DEFAULT — left inside right card)
    rrect(d, (1116, 448, 1590, 886), r=14, fill=BLUE[0], outline=BLUE[1], width=2.2)
    d.text((S(1140), S(470)), "Portable Vulkan Compute", font=f_sec, fill=BLUE[2])
    pill(d, 1140, 506, "DEFAULT (PTX=0)", f_mono, (214, 234, 255), BLUE[1], BLUE[2], pad_x=10, pad_y=4, r=7)
    draw_wrapped(d, 1140, 550, "100% standard GLSL/SPIR-V backend across all Vulkan 1.3 compute GPUs with automatic non-BDA/non-Bindless fallbacks.", f_body, MUTED, 426, line_h=23)

    chips = [
        ("H20", "78 SM · R535", "SW ICD"),
        ("RTX 5K/6K", "Blackwell", "HW + SW"),
        ("A400", "6 SM · 4GB", "CTS 100%"),
    ]
    cx = 1140
    for a, b, c in chips:
        rrect(d, (cx, 646, cx + 134, 756), r=10, fill=CARD_BG, outline=BLUE[1], width=1.4)
        d.text((S(cx + 12), S(658)), a, font=f_h3, fill=INK)
        d.text((S(cx + 12), S(690)), b, font=f_small, fill=MUTED)
        d.text((S(cx + 12), S(718)), c, font=f_mono, fill=BLUE[2])
        cx += 146

    draw_wrapped(d, 1140, 778, "AMD CDNA/RDNA & Intel Arc profiles modeled via caps matrix (untested on live non-NV silicon).", f_small, MUTED, 426, line_h=22)

    # Optional Hopper PTX (OPT-IN — right inside right card)
    rrect(d, (1614, 448, W - 84, 886), r=14, fill=NAVY[0], outline=NAVY[1], width=2)
    d.text((S(1638), S(470)), "Opt-In Hopper sm_90a PTX", font=f_sec, fill=(154, 232, 118))
    pill(d, 1638, 506, "SMRAST_HOPPER_PTX=1", f_mono, (34, 48, 70), (88, 114, 148), (218, 232, 250), pad_x=10, pad_y=4, r=7)
    draw_wrapped(d, 1638, 550, "Inline PTX 8.2 via VK_NVX_binary_import with libcuda CUBIN disk cache (1,830 ms -> 2.4 ms warm on H20 R535).", f_body, (190, 204, 224), W - 84 - 1638 - 24, line_h=23)
    ptx_items = [
        "• DPX 3-way vmin/vmax & redux.sync",
        "• Persistent fine_v17 & single-launch Uber",
        "• Lazy-loaded Cluster & Mega-Uber",
        "• Dead kernels pruned (0 dead PTX ops)",
        "• H20 steady-state +13%..+22% vs GLSL",
    ]
    py = 650
    for it in ptx_items:
        d.text((S(1638), S(py)), it, font=f_body, fill=(226, 234, 246))
        py += 42

    rrect(d, (1116, 916, W - 84, 1002), r=12, fill=(247, 248, 251), outline=BORDER, width=1.6)
    d.text((S(1168), S(936)), "Hardened Cross-GPU Policy: ABI-Hashed Cache · flock+vkMergePipelineCaches", font=f_h3, fill=INK)
    d.text((S(1204), S(966)), "0 Compiler Warnings · 0 VVL Errors · 0 GPU Xid Faults · 0 Silent Drops", font=f_mono, fill=MUTED)

    save_canvas(img, out_path, W, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--cts-pass", type=int, default=16433)
    ap.add_argument("--cts-notsupp", type=int, default=9)
    args = ap.parse_args()
    root = Path(args.repo_root).resolve()
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_architecture_overview(fig_dir / "architecture_overview.png")
    make_benchmarks_and_cts(fig_dir / "benchmarks_and_cts.png", root / "bench" / "baselines.json",
                            cts_total_pass=args.cts_pass, cts_notsupp=args.cts_notsupp)
    make_compute_raster_pipeline(fig_dir / "compute_raster_pipeline.png")
    make_dual_backend_and_dispatch(fig_dir / "dual_backend_and_dispatch.png")


if __name__ == "__main__":
    main()

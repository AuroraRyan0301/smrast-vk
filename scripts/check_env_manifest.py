#!/usr/bin/env python3
"""Static gate for SMRAST_* environment variables and SmConfig fields (C13).

Verifies:
1. Every SMRAST_* environment variable assigned/exported/setenv'd in repo code,
   scripts, tests, bench, tools, or Makefile is actively read somewhere.
2. Every active SMRAST_* read is registered in tests/smrast_env_manifest.txt
   with a valid category (public|capture|replay|debug|internal_knob|script),
   and the manifest has no stale entries.
3. No unexpected overlap between SmConfig (src/smrast_config.cpp) and direct
   getenv() calls in src/ or include/ (unless tagged `,dual_read` in manifest).
4. Every SmConfig struct field in include/smrast_config.h is referenced at least
   once outside its initialization block in src/smrast_config.cpp (or is
   `dump_config`, which is read by sm_config_dump inside smrast_config.cpp).

Use `--generate` to regenerate tests/smrast_env_manifest.txt (sorted).
"""
from __future__ import annotations

import pathlib
import re
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tests" / "smrast_env_manifest.txt"
VALID_CATS = {"public", "capture", "replay", "debug", "internal_knob", "script"}
CPP_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
SKIP_DIRS = {"build", ".git", "docs", "__pycache__"}
SKIP_ASSIGN_FILES = {
    "tests/smrast_env_manifest.txt",
    "scripts/check_env_manifest.py",
}
SKIP_ASSIGN_EXTS = {
    ".md", ".txt", ".json", ".spv", ".ppm", ".png", ".zst", ".bin", ".o", ".a", ".so", ".raw", ".exr", ".comp",
}

READ_CPP_RE = re.compile(
    r'\b(?:std::)?(?:getenv|secure_getenv|env_[a-z0-9_]+)\s*\(\s*"(SMRAST_[A-Z0-9_]+)"'
)
READ_PY_RE = re.compile(r'(?:environ\.get|getenv)\s*\(\s*["\'](SMRAST_[A-Z0-9_]+)["\']')
READ_PY_IDX_RE = re.compile(r'environ\s*\[\s*["\'](SMRAST_[A-Z0-9_]+)["\']\s*\]')
READ_SH_RE = re.compile(r'\$\{?(SMRAST_[A-Z0-9_]+)\b')
READ_MK_RE = re.compile(r'\$\((SMRAST_[A-Z0-9_]+)\)')

ASSIGN_SETENV_RE = re.compile(r'\bsetenv\s*\(\s*"(SMRAST_[A-Z0-9_]+)"')
ASSIGN_PY_RE = re.compile(r'(?:\[\s*["\'](SMRAST_[A-Z0-9_]+)["\']\s*\]\s*=|["\'](SMRAST_[A-Z0-9_]+)["\']\s*:)')
ASSIGN_SH_RE = re.compile(r'(?:^|[\s;&(])(?:export\s+|env\s+)?(SMRAST_[A-Z0-9_]+)=')


def iter_repo_files():
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        yield p, rel.as_posix()


def strip_cpp_line_comment(ln: str) -> str:
    idx = ln.find("//")
    if idx != -1:
        # naive quote check to avoid chopping inside URLs
        if ln[:idx].count('"') % 2 == 0:
            return ln[:idx]
    return ln


def collect_reads_and_assigns():
    cfg_reads: set[str] = set()
    direct_src_reads: dict[str, list[str]] = defaultdict(list)
    tool_cpp_reads: dict[str, list[str]] = defaultdict(list)
    script_reads: dict[str, list[str]] = defaultdict(list)
    assigns: dict[str, list[str]] = defaultdict(list)

    for p, rel in iter_repo_files():
        suf = p.suffix
        if suf in SKIP_ASSIGN_EXTS and suf not in CPP_EXTS and suf not in {".py", ".sh"}:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = txt.splitlines()

        if suf in CPP_EXTS:
            in_src_inc = rel.startswith(("src/", "include/"))
            in_tool = rel.startswith("tools/")
            in_test = rel.startswith(("tests/", "bench/"))
            for i, raw in enumerate(lines, 1):
                ln = strip_cpp_line_comment(raw)
                s = ln.lstrip()
                if s.startswith(("*", "/*")):
                    continue
                if in_src_inc or in_tool or in_test:
                    for m in READ_CPP_RE.finditer(ln):
                        k = m.group(1)
                        if rel == "src/smrast_config.cpp":
                            cfg_reads.add(k)
                        elif in_src_inc:
                            direct_src_reads[k].append(f"{rel}:{i}")
                        else:
                            tool_cpp_reads[k].append(f"{rel}:{i}")
                if rel not in SKIP_ASSIGN_FILES and not s.startswith("#define"):
                    for m in ASSIGN_SETENV_RE.finditer(ln):
                        assigns[m.group(1)].append(f"{rel}:{i}")
        elif suf == ".py":
            if rel in SKIP_ASSIGN_FILES:
                continue
            for i, raw in enumerate(lines, 1):
                s = raw.lstrip()
                if s.startswith("#"):
                    continue
                for m in READ_PY_RE.finditer(raw):
                    script_reads[m.group(1)].append(f"{rel}:{i}")
                for m in READ_PY_IDX_RE.finditer(raw):
                    after = raw[m.end():m.end() + 4].lstrip()
                    if not after.startswith("=") or after.startswith("=="):
                        script_reads[m.group(1)].append(f"{rel}:{i}")
                for m in ASSIGN_PY_RE.finditer(raw):
                    if raw[m.end():m.end()+1] == "=": continue
                    k = m.group(1) or m.group(2)
                    assigns[k].append(f"{rel}:{i}")
        elif suf == ".sh" or rel == "Makefile":
            for i, raw in enumerate(lines, 1):
                s = raw.lstrip()
                if s.startswith("#"):
                    continue
                for m in READ_SH_RE.finditer(raw):
                    script_reads[m.group(1)].append(f"{rel}:{i}")
                if rel == "Makefile":
                    for m in READ_MK_RE.finditer(raw):
                        script_reads[m.group(1)].append(f"{rel}:{i}")
                for m in ASSIGN_SH_RE.finditer(raw):
                    k = m.group(1)
                    if k.startswith("SMRAST_COMPILER_ABI_"):
                        continue
                    assigns[k].append(f"{rel}:{i}")

    return cfg_reads, direct_src_reads, tool_cpp_reads, script_reads, assigns


def check_smconfig_fields() -> list[str]:
    cfg_h = ROOT / "include" / "smrast_config.h"
    txt = cfg_h.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r'struct\s+SmConfig\s*\{(.*?)\n\};', txt, re.S)
    if not m:
        return ["Could not locate struct SmConfig in include/smrast_config.h"]
    body = m.group(1)
    fields: list[str] = []
    field_re = re.compile(
        r'^\s*(?:bool|int|uint32_t|int32_t|uint64_t|int64_t|size_t|float|double|std::string|const\s+char\*)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b'
    )
    for raw in body.splitlines():
        ln = strip_cpp_line_comment(raw)
        if "(" in ln:  # skip methods
            continue
        fm = field_re.match(ln)
        if fm:
            fields.append(fm.group(1))

    # Build concatenated corpus of src/ + include/ + tools/ + tests/ + bench/ excluding smrast_config.{h,cpp}
    corpus_parts = []
    for p, rel in iter_repo_files():
        if p.suffix not in CPP_EXTS:
            continue
        if rel in {"include/smrast_config.h", "src/smrast_config.cpp"}:
            continue
        if rel.startswith(("src/", "include/", "tools/", "tests/", "bench/")):
            corpus_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    corpus = "\n".join(corpus_parts)

    cfg_cpp = (ROOT / "src" / "smrast_config.cpp").read_text(encoding="utf-8", errors="ignore")
    dead = []
    for f in fields:
        if re.search(rf'(?:\.|->)\s*{re.escape(f)}\b', corpus):
            continue
        # dump_config is actively consumed inside smrast_config.cpp itself (if (c.dump_config) ...)
        if f == "dump_config" and re.search(r'\bif\s*\(\s*[a-zA-Z_]*\.?dump_config\b', cfg_cpp):
            continue
        dead.append(f)
    return dead


def classify(k: str, cfg_reads, direct_src_reads, tool_cpp_reads, script_reads) -> str:
    public_set = {
        "SMRAST_SHADER_DIR",
        "SMRAST_SHADER_CACHE_DIR",
        "SMRAST_BACKEND_ICD",
        "SMRAST_GPU_INDEX",
        "SMRAST_PROFILE",
        "SMRAST_RASTER_PATH",
        "SMRAST_STRICT_NO_DROP",
        "SMRAST_REQUIRE_UFFD",
        "SMRAST_MEM_BUDGET_MB",
    }
    if k in public_set:
        return "public"
    if any(k.startswith(p) for p in ("SMRAST_NIGHTLY_", "SMRAST_COMMIT_SHA", "SMRAST_VVL_", "SMRAST_CAP_", "SMRAST_TEST_")):
        return "script"
    if any(k.startswith(p) for p in (
        "SMRAST_CALLLOG_", "SMRAST_DIRTY_", "SMRAST_WRITEWATCH_", "SMRAST_UFFD_",
        "SMRAST_SOFTDIRTY_", "SMRAST_CAPTURE_", "SMRAST_VCLOCK_", "SMRAST_LIVE_DUMP",
        "SMRAST_FRAME_CAPTURE", "SMRAST_HOOK_",
    )):
        return "capture"
    if any(k.startswith(p) for p in (
        "SMRAST_DEBUG", "SMRAST_XRAY", "SMRAST_FAULT", "SMRAST_DEV_FAULT",
        "SMRAST_DUMP_", "SMRAST_LOG", "SMRAST_PIPE_STATS", "SMRAST_SHADER_STATS",
        "SMRAST_PRINT_", "SMRAST_DIAG", "SMRAST_TRACE_", "SMRAST_DRAW_DEBUG",
        "SMRAST_STATS", "SMRAST_VERIFY_", "SMRAST_AUDIT_", "SMRAST_WARN_",
        "SMRAST_SILENT", "SMRAST_QUIET", "SMRAST_VERBOSE", "SMRAST_RING_STATS",
        "SMRAST_MICROPROBE_DEBUG", "SMRAST_HOPPER_DEBUG", "SMRAST_SHOW_",
        "SMRAST_WATCH_", "SMRAST_BREAK_", "SMRAST_ABORT_", "SMRAST_CRASH_",
        "SMRAST_SYNC_DEBUG", "SMRAST_SAVE_", "SMRAST_CHECK_",
    )):
        return "debug"
    if any(k.startswith(p) for p in (
        "SMRAST_TAP_", "SMRAST_MQ_", "SMRAST_PIPE_SYNC_", "SMRAST_REPLAY_",
        "SMRAST_TAINT_", "SMRAST_SECCMD_", "SMRAST_GPU_TIMESTAMPS", "SMRAST_NO_GPU_TIMESTAMPS",
        "SMRAST_PCACHE", "SMRAST_EXR_", "SMRAST_DRAIN_", "SMRAST_READBACK_",
        "SMRAST_UPLOAD_", "SMRAST_STAGING_", "SMRAST_BDA_RELOC", "SMRAST_BIND_",
        "SMRAST_PREUI_", "SMRAST_ASSET_", "SMRAST_SKIP_FRAME", "SMRAST_DAG_",
        "SMRAST_COALESCE_", "SMRAST_EXPORT_", "SMRAST_FRAME_",
    )):
        return "replay"
    if k in cfg_reads:
        return "internal_knob"
    locs = direct_src_reads.get(k, []) + tool_cpp_reads.get(k, [])
    if locs and all(l.startswith("src/capture/") or "vclock" in l for l in locs):
        return "capture"
    if locs and all(l.startswith(("src/replay/", "tools/")) for l in locs):
        return "replay"
    if k in script_reads and not locs:
        return "script"
    return "internal_knob"


def load_manifest() -> dict[str, tuple[str, set[str]]]:
    out: dict[str, tuple[str, set[str]]] = {}
    if not MANIFEST.exists():
        return out
    for i, raw in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 2:
            raise ValueError(f"{MANIFEST}:{i}: expected '<NAME> <category> [flags]'")
        name, cat = parts[0], parts[1]
        flags = set(parts[2].split(",")) if len(parts) >= 3 and not parts[2].startswith("#") else set()
        if cat not in VALID_CATS:
            raise ValueError(f"{MANIFEST}:{i}: invalid category {cat!r}")
        if name in out:
            raise ValueError(f"{MANIFEST}:{i}: duplicate entry {name}")
        out[name] = (cat, flags)
    return out


def main() -> int:
    gen = "--generate" in sys.argv[1:]
    cfg_reads, direct_src_reads, tool_cpp_reads, script_reads, assigns = collect_reads_and_assigns()
    all_reads = cfg_reads | set(direct_src_reads) | set(tool_cpp_reads) | set(script_reads)
    overlaps = cfg_reads & (set(direct_src_reads) | set(tool_cpp_reads))

    if gen:
        lines = [
            "# SmRast-VK active SMRAST_* environment variable manifest (C13).",
            "# Format: <NAME> <category> [flags] [# note]",
            "# Categories: public | capture | replay | debug | internal_knob | script",
            "# Flags: dual_read (read in both src/smrast_config.cpp and direct getenv)",
            "# Regenerate after intentional edits: python3 scripts/check_env_manifest.py --generate",
            "",
        ]
        for k in sorted(all_reads):
            cat = classify(k, cfg_reads, direct_src_reads, tool_cpp_reads, script_reads)
            flag = " dual_read" if k in overlaps else ""
            lines.append(f"{k:<42s} {cat}{flag}")
        MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {len(all_reads)} entries to {MANIFEST.relative_to(ROOT)} (overlaps={sorted(overlaps)})")
        return 0

    errors: list[str] = []

    # 1. Dead assignments
    for k in sorted(assigns):
        if k not in all_reads:
            locs = ", ".join(sorted(set(assigns[k]))[:5])
            errors.append(f"DEAD_ASSIGN {k}: assigned/exported at [{locs}] but never read")

    # 2. SmConfig dead fields
    dead_fields = check_smconfig_fields()
    for f in dead_fields:
        errors.append(f"DEAD_SMCONFIG_FIELD SmConfig::{f}: never referenced outside src/smrast_config.cpp")

    # 3. Manifest parity
    try:
        manifest = load_manifest()
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    missing = sorted(all_reads - set(manifest))
    stale = sorted(set(manifest) - all_reads)
    for k in missing:
        errors.append(f"MANIFEST_MISSING {k}: read in repo but absent from tests/smrast_env_manifest.txt")
    for k in stale:
        errors.append(f"MANIFEST_STALE {k}: listed in tests/smrast_env_manifest.txt but never read")

    # 4. Dual-read overlaps must be explicitly flagged
    for k in sorted(overlaps):
        if k in manifest and "dual_read" not in manifest[k][1]:
            locs = sorted(set(direct_src_reads.get(k, []) + tool_cpp_reads.get(k, [])))
            errors.append(f"UNDECLARED_DUAL_READ {k}: in smrast_config.cpp AND {locs} (tag dual_read if intentional)")
    for k, (_, flags) in sorted(manifest.items()):
        if "dual_read" in flags and k not in overlaps:
            errors.append(f"STALE_DUAL_READ {k}: tagged dual_read in manifest but only read in one place")

    if errors:
        print(f"[check_env_manifest] FAIL ({len(errors)} issue(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    from collections import Counter
    cc = Counter(cat for cat, _ in manifest.values())
    cat_str = " ".join(f"{c}={cc[c]}" for c in sorted(VALID_CATS) if cc[c])
    print(f"[check_env_manifest] PASS: active={len(manifest)} ({cat_str}) cfg={len(cfg_reads)} dual_read={len(overlaps)} dead_assign=0 dead_field=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

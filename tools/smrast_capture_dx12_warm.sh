#!/usr/bin/env bash
# P2-3: Persistent DX12 Shader-Cache + Post-Warmup CallLog Capture Harness
# Populates VKD3D_SHADER_CACHE_PATH & __GL_SHADER_DISK_CACHE_PATH and delays
# SMRAST_CALLLOG recording via calllog.req ("start") until PSO compilation settles
# (frame-based --warmup-seq trigger with wall-clock ceiling), eliminating cold-start
# PSO-storm bubbles from captured traces.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR=""
CACHE_DIR=""
EXE="/workspace/smrast_cap/mingmo_stage/Project_Plague/Binaries/Win64/SmRastMingmo_GPU1.exe"
PROTON="/workspace/wuwa_ps/tools/GE-Proton11-12/proton"
WINESERVER="/workspace/wuwa_ps/tools/GE-Proton11-12/files/bin/wineserver"
COMPAT_DATA="/tmp/pfx_mingmo_a400"
SRC_COMPAT_DATA="/workspace/smrast_cap/pfx_mingmo"
LAYER_DIR="${REPO_ROOT}/build"
GPU_INDEX="2"
DEVICE_NAME="A400"
DISPLAY_NUM=":97"
DIRTY_MODE="auto"
LIVE_DUMP="every:60"
WARMUP_SEQ="120"
WARMUP_MAX_SECS="25"
PREWARM_SECS="22"
PREWARM_PASS="0"
CAPTURE_FRAMES="240"
MAX_WAIT_SECS="60"
NSYS_PREFIX=""
EXTRA_ARGS="-windowed -ResX=1280 -ResY=720 -dx12 -nosplash -nocrashreport -NOFORCEFEEDBACK -nosound"

usage() {
  cat <<USAGE
Usage: $0 --out-dir <dir> [options]
  --out-dir <dir>         Output calllog directory (required)
  --cache-dir <dir>       Persistent vkd3d + NVIDIA GL shader cache dir
  --exe <path>            Windows DX12 executable path
  --compat-data <dir>     Isolated Proton compatdata dir (auto-cloned if missing)
  --gpu-index <N>         CUDA_VISIBLE_DEVICES index (default: 2)
  --device-name <str>     VKD3D_FILTER_DEVICE_NAME / DXVK_FILTER_DEVICE_NAME (default: A400)
  --display <:N>          Isolated Xvfb display (default: :97)
  --layer-dir <dir>       Directory containing libVkLayer_SMRAST_calllog.so
  --dirty-mode <mode>     SMRAST_CALLLOG_DIRTY_MODE (default: auto)
  --live-dump <spec>      SMRAST_CALLLOG_LIVE_DUMP (default: every:60)
  --warmup-seq <N>        Wait until [SmCallLog-Prof] seq >= N before sending start (default: 120)
  --warmup-secs <S>       Max seconds to wait for warmup before sending start (default: 25)
  --prewarm-pass          Run an initial unrecorded pre-warm pass if cache-dir is cold
  --prewarm-secs <S>      Duration of optional pre-warm pass (default: 22)
  --frames <N>            Number of frames to capture after start (default: 240)
  --nsys <prefix>         Optional nsys output prefix for profiling the warm capture
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)       OUT_DIR="$2"; shift 2 ;;
    --cache-dir)     CACHE_DIR="$2"; shift 2 ;;
    --exe)           EXE="$2"; shift 2 ;;
    --compat-data)   COMPAT_DATA="$2"; shift 2 ;;
    --gpu-index)     GPU_INDEX="$2"; shift 2 ;;
    --device-name)   DEVICE_NAME="$2"; shift 2 ;;
    --display)       DISPLAY_NUM="$2"; shift 2 ;;
    --layer-dir)     LAYER_DIR="$2"; shift 2 ;;
    --dirty-mode)    DIRTY_MODE="$2"; shift 2 ;;
    --live-dump)     LIVE_DUMP="$2"; shift 2 ;;
    --warmup-seq)    WARMUP_SEQ="$2"; shift 2 ;;
    --warmup-secs)   WARMUP_MAX_SECS="$2"; shift 2 ;;
    --prewarm-pass)  PREWARM_PASS="1"; shift ;;
    --prewarm-secs)  PREWARM_SECS="$2"; shift 2 ;;
    --frames)        CAPTURE_FRAMES="$2"; shift 2 ;;
    --nsys)          NSYS_PREFIX="$2"; shift 2 ;;
    --extra-args)    EXTRA_ARGS="$2"; shift 2 ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${OUT_DIR}" ]]; then
  echo "ERROR: --out-dir is required" >&2
  exit 2
fi

if [[ -z "${CACHE_DIR}" ]]; then
  CACHE_DIR="$(dirname "${OUT_DIR}")/smrast_dx12_shader_cache"
fi

mkdir -p "${OUT_DIR}" "${CACHE_DIR}/vkd3d" "${CACHE_DIR}/glcache" "${CACHE_DIR}/dxvk" /tmp/steam_compat_dummy

if [[ ! -d "${COMPAT_DATA}/pfx" ]]; then
  if [[ ! -d "${SRC_COMPAT_DATA}/pfx" ]]; then
    echo "ERROR: compat-data ${COMPAT_DATA}/pfx missing and source ${SRC_COMPAT_DATA}/pfx not found" >&2
    exit 1
  fi
  echo "[dx12-warm] Cloning isolated Proton prefix ${SRC_COMPAT_DATA} -> ${COMPAT_DATA}"
  cp -a "${SRC_COMPAT_DATA}" "${COMPAT_DATA}"
fi

PFX="${COMPAT_DATA}/pfx"
DISP_ID="${DISPLAY_NUM#:}"
XVFB_PID=""
cleanup() {
  WINEPREFIX="${PFX}" "${WINESERVER}" -k 2>/dev/null || true
  if [[ -n "${XVFB_PID}" ]]; then
    kill "${XVFB_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ ! -S "/tmp/.X11-unix/X${DISP_ID}" ]]; then
  Xvfb "${DISPLAY_NUM}" -screen 0 1280x720x24 -nolisten tcp >/dev/null 2>&1 &
  XVFB_PID=$!
  sleep 1
fi

export DISPLAY="${DISPLAY_NUM}"
export STEAM_COMPAT_DATA_PATH="${COMPAT_DATA}"
export STEAM_COMPAT_CLIENT_INSTALL_PATH=/tmp/steam_compat_dummy
export WINEPREFIX="${PFX}"
export WINEDLLOVERRIDES="mscoree=d;mshtml=d;winemenubuilder.exe=d;d3d11,d3d10core,dxgi,d3d12,d3d12core,dsound=n,b"
export WINEDEBUG=-all
export PROTON_LOG=0
export PROTON_USE_WINED3D=0
export PROTON_ENABLE_NVAPI=0
export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
export DXVK_FILTER_DEVICE_NAME="${DEVICE_NAME}"
export DXVK_SYNC_INTERVAL=0
export VKD3D_VULKAN_DEVICE=0
export VKD3D_FILTER_DEVICE_NAME="${DEVICE_NAME}"
export VKD3D_CONFIG="nodxr,no_upload_hvv"
export VKD3D_SHADER_CACHE_PATH="${CACHE_DIR}/vkd3d"
export DXVK_STATE_CACHE_PATH="${CACHE_DIR}/dxvk"
export __GL_SHADER_DISK_CACHE=1
export __GL_SHADER_DISK_CACHE_PATH="${CACHE_DIR}/glcache"
export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json

# Optional Pass 1: Pre-warm persistent vkd3d + NVIDIA GL shader disk caches when cold.
if [[ "${PREWARM_PASS}" == "1" ]]; then
  CACHE_FILES=$(find "${CACHE_DIR}" -type f -size +0c 2>/dev/null | wc -l)
  if [[ "${CACHE_FILES}" -eq 0 ]]; then
    echo "[dx12-warm] Pass 1 (cold cache): pre-warming persistent vkd3d & GL shader caches for ${PREWARM_SECS}s..."
    # shellcheck disable=SC2086
    python3 "${PROTON}" runinprefix "${EXE}" ${EXTRA_ARGS} > "${OUT_DIR}/prewarm.log" 2>&1 &
    PW_PID=$!
    sleep "${PREWARM_SECS}"
    WINEPREFIX="${PFX}" "${WINESERVER}" -k 2>/dev/null || true
    wait "${PW_PID}" 2>/dev/null || true
    CACHE_FILES=$(find "${CACHE_DIR}" -type f -size +0c 2>/dev/null | wc -l)
    echo "[dx12-warm] Pass 1 complete: persisted ${CACHE_FILES} shader cache files in ${CACHE_DIR}"
  else
    echo "[dx12-warm] Reusing warm shader cache (${CACHE_FILES} files in ${CACHE_DIR})"
  fi
fi

# Pass 2: Warm Capture with SMRAST_CALLLOG_AUTO=0 -> wait seq >= WARMUP_SEQ -> send start -> stop after CAPTURE_FRAMES
rm -rf "${OUT_DIR}"/f*.smcl* "${OUT_DIR}"/init* "${OUT_DIR}"/pool "${OUT_DIR}"/live_frames "${OUT_DIR}"/calllog.* "${OUT_DIR}"/index.*
LOG_FILE="${OUT_DIR}/capture_warm.log"
: > "${LOG_FILE}"
export VK_LAYER_PATH="${LAYER_DIR}"
export VK_INSTANCE_LAYERS="VK_LAYER_SMRAST_calllog"
export SMRAST_CALLLOG_DIR="${OUT_DIR}"
export SMRAST_CALLLOG_AUTO=0
export SMRAST_CALLLOG_HEADLESS_WSI=1
export SMRAST_CALLLOG_PROFILE=1
export SMRAST_CALLLOG_LIVE_DUMP="${LIVE_DUMP}"
export SMRAST_CALLLOG_DIRTY_MODE="${DIRTY_MODE}"

echo "[dx12-warm] Launching warm DX12 capture -> ${OUT_DIR} (warmup_seq=${WARMUP_SEQ}, max_warm=${WARMUP_MAX_SECS}s, target=${CAPTURE_FRAMES}f)"
if [[ -n "${NSYS_PREFIX}" ]]; then
  # shellcheck disable=SC2086
  /usr/local/cuda/bin/nsys profile --force-overwrite=true -o "${NSYS_PREFIX}" \
    --trace=vulkan,osrt --vulkan-gpu-workload=individual --sample=none --cpuctxsw=none \
    --wait=all --duration="$((WARMUP_MAX_SECS + MAX_WAIT_SECS))" \
    python3 "${PROTON}" runinprefix "${EXE}" ${EXTRA_ARGS} > "${LOG_FILE}" 2>&1 &
  GAME_PID=$!
else
  # shellcheck disable=SC2086
  python3 "${PROTON}" runinprefix "${EXE}" ${EXTRA_ARGS} > "${LOG_FILE}" 2>&1 &
  GAME_PID=$!
fi

# Poll for frame-based warmup completion ([SmCallLog-Prof] seq >= WARMUP_SEQ)
WARMED=0
for ((t = 1; t <= WARMUP_MAX_SECS * 4; ++t)); do
  CUR_SEQ=$(grep -oE '\[SmCallLog-Prof\] seq=[0-9]+' "${LOG_FILE}" 2>/dev/null | tail -n 1 | cut -d= -f2 || echo 0)
  if [[ "${CUR_SEQ:-0}" -ge "${WARMUP_SEQ}" ]]; then
    echo "[dx12-warm] Warmup reached seq=${CUR_SEQ} (>= ${WARMUP_SEQ}) at t=$((t/4))s -> triggering calllog.req start"
    WARMED=1
    break
  fi
  sleep 0.25
done
if [[ "${WARMED}" -eq 0 ]]; then
  echo "[dx12-warm] Warmup ceiling (${WARMUP_MAX_SECS}s) reached -> triggering calllog.req start"
fi
echo "start" > "${OUT_DIR}/calllog.req"

TARGET_FILE=$(printf "%s/f%06d.smcl.zst" "${OUT_DIR}" "$((CAPTURE_FRAMES + 5))")
CAPTURED=0
for ((t = 1; t <= MAX_WAIT_SECS * 4; ++t)); do
  if [[ -f "${TARGET_FILE}" ]]; then
    echo "[dx12-warm] Reached target ${CAPTURE_FRAMES} frames at t=+$((t/4))s -> triggering calllog.req stop"
    echo "stop" > "${OUT_DIR}/calllog.req"
    CAPTURED=1
    break
  fi
  sleep 0.25
done
if [[ "${CAPTURED}" -eq 0 ]]; then
  echo "[dx12-warm] WARN: timeout (${MAX_WAIT_SECS}s) before ${CAPTURE_FRAMES} frames; sending stop" >&2
  echo "stop" > "${OUT_DIR}/calllog.req"
fi
# Wait deterministically until CallLogState prints "Recording STOPPED (async queue drained)"
for ((w = 1; w <= 40; ++w)); do
  if grep -q "Recording STOPPED" "${LOG_FILE}" 2>/dev/null; then
    sleep 0.5
    break
  fi
  sleep 0.25
done

WINEPREFIX="${PFX}" "${WINESERVER}" -k 2>/dev/null || true
wait "${GAME_PID}" 2>/dev/null || true

NF=$(find "${OUT_DIR}" -maxdepth 1 -name 'f*.smcl.zst' 2>/dev/null | wc -l)
NL=$(find "${OUT_DIR}/live_frames" -maxdepth 1 -name 'live_f*.ppm' 2>/dev/null | wc -l)
NC=$(find "${CACHE_DIR}" -type f -size +0c 2>/dev/null | wc -l)
echo "[dx12-warm] Done: frames=${NF} live_dumps=${NL} cache_files=${NC}"
grep -E "SmCallLog-Prof|Recording STARTED|Recording STOPPED" "${LOG_FILE}" | tail -n 20 || true

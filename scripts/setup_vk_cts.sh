#!/usr/bin/env bash
# setup_vk_cts.sh — Reproducible build script for Khronos official VK-GL-CTS (deqp-vk)
# Usage:
#   bash scripts/setup_vk_cts.sh [CTS_DIR] [CTS_TAG]
# Example:
#   bash scripts/setup_vk_cts.sh /tmp/vk-gl-cts vulkan-cts-1.3.9.2
set -euo pipefail

CTS_DIR="${1:-/tmp/vk-gl-cts}"
CTS_TAG="${2:-vulkan-cts-1.3.9.2}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
# Cap parallelism to avoid OOM on high-core-count datacenter servers
if [ "${JOBS}" -gt 64 ]; then
    JOBS=64
fi

echo "[VK-GL-CTS] Target dir : ${CTS_DIR}"
echo "[VK-GL-CTS] Target tag : ${CTS_TAG}"
echo "[VK-GL-CTS] Build jobs : ${JOBS}"

if [ ! -d "${CTS_DIR}/.git" ] && [ ! -f "${CTS_DIR}/CMakeLists.txt" ]; then
    echo "[VK-GL-CTS] Cloning KhronosGroup/VK-GL-CTS (${CTS_TAG})..."
    git clone --depth 1 --branch "${CTS_TAG}" https://github.com/KhronosGroup/VK-GL-CTS.git "${CTS_DIR}"
fi

cd "${CTS_DIR}"

if [ ! -d "external/glslang/src" ] || [ ! -d "external/spirv-tools/src" ]; then
    echo "[VK-GL-CTS] Fetching external dependencies..."
    python3 external/fetch_sources.py --protocol https
fi

BUILD_DIR="${CTS_DIR}/build-vk"
DEQP_TARGET="${DEQP_TARGET:-vulkan_headless}"
echo "[VK-GL-CTS] Configuring CMake (Ninja, Release, target=${DEQP_TARGET}, Vulkan-only deqp-vk)..."
cmake -S "${CTS_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DDEQP_TARGET="${DEQP_TARGET}" \
    -DDE_DEBUG=OFF \
    -DSELECTED_BUILD_TARGETS="deqp-vk"

echo "[VK-GL-CTS] Building deqp-vk with -j${JOBS}..."
cmake --build "${BUILD_DIR}" --target deqp-vk -j "${JOBS}"

DEQP_BIN="${BUILD_DIR}/external/vulkancts/modules/vulkan/deqp-vk"
if [ ! -x "${DEQP_BIN}" ]; then
    echo "[VK-GL-CTS] ERROR: deqp-vk binary not found at ${DEQP_BIN}" >&2
    exit 1
fi

echo "[VK-GL-CTS] Built successfully: ${DEQP_BIN}"
ls -lh "${DEQP_BIN}"

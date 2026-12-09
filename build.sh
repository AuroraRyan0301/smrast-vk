#!/usr/bin/env bash
set -euo pipefail
make -j"$(nproc)" "$@"
echo "Built SMRast-VK successfully!"

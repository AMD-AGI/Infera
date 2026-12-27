#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Print what decides this node's env.sh: the amdgpu driver and peer-memory
# client (GEM, README "KV registration"), the RDMA NICs with their GID
# MC_GID_INDEX and PCI path next to each GPU's (RDMA_DEVICES order), and the
# host memory left for the prefill's CPU KV tier (CPU_KV_BYTES). Read-only.
#
# Usage: bash engine/check_node.sh
set -uo pipefail
amdgpu="$(cat /sys/module/amdgpu/version 2>/dev/null || echo unknown)"
peer="$(lsmod | awk '{print $1}' | grep -E 'peer' | paste -sd, -)"
echo "amdgpu $amdgpu, kernel $(uname -r), peer-memory modules: ${peer:-none}"
case "$amdgpu" in
6.16.*) [[ -n "$peer" ]] && echo "-> GEM=0 (6.16 with peer memory)" || echo "-> GEM=1 (6.16 without peer memory)" ;;
6.19.* | 7.*) echo "-> GEM=1 (6.19 and later charge pinned VRAM twice through dma-buf and peer memory)" ;;
*) echo "-> unknown driver: GEM=1 is the safe choice" ;;
esac
echo "RDMA NICs (state, GID 1, PCI):"
for d in /sys/class/infiniband/*; do
    printf '  %-10s %-14s %-40s %s\n' "$(basename "$d")" "$(cat "$d/ports/1/state" 2>/dev/null)" \
        "$(cat "$d/ports/1/gids/1" 2>/dev/null)" "$(readlink -f "$d/device")"
done
echo "GPUs (PCI, by DRM card):"
for d in /sys/class/drm/card*/device; do
    [[ -e "$d/mem_info_vram_total" ]] && echo "  $(readlink -f "$d")"
done
grep -E '^(MemTotal|MemAvailable):' /proc/meminfo

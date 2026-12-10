#!/usr/bin/env bash
# Phase 0 (gap kit v3b, 12-10): INSIDE a container of the AKLR run image with 4 GPUs (started by p0_run.sh). The Forge
# overlay smla kernels idx2 / idx4 (idx3 = idx2's kernel with MX off) run eagerly at n = 180/192/240 on AKLR's draws of
# the PR #512 (061ebd0e3) dsv4_sparse_decode schemas, the compressed pool at the schema's own size (> 2 GiB, 64-bit
# gathers; plus the small-pool variant) via forge2's mxqk_check.py (case base: SQNR vs the contract reference, MX on/off,
# per-call time with AKLR's clock). override_idx2/idx4/sparse_mla.py = the NFS overlay files rewritten to the AKLR import
# form by to_aklr_override.py (byte-identical to forge2's c00_orig / c02_exact64; sha256 in SOURCES.sha256).
# Lanes (one GPU each, in parallel): idx2 x {inv_rope, plain}, idx4 x {inv_rope, plain}; each lane its own Triton cache,
# scanned afterwards (triton_cache_scan.py: kernel hash, LDS, v_mfma_scale count). Markers: /out/DONE (lanes.rc) or /out/STOP.
# Env: LANE_GPUS (0,1,2,3), TRIALS (3), DEADLINE_MIN (45). Layout: /kit ro, /w/pr AKLR tree, /out, /cache. Deletes nothing.
set -uo pipefail
LANE_GPUS=${LANE_GPUS:-0,1,2,3}; TRIALS=${TRIALS:-3}; DEADLINE_MIN=${DEADLINE_MIN:-45}
mkdir -p /out/lanes /cache/tmp /cache/xdg /cache/aklr-kernels
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TMPDIR=/cache/tmp XDG_CACHE_HOME=/cache/xdg \
  AKLR_KERNEL_CACHE_DIR=/cache/aklr-kernels AKLR_SGLANG_PLUGIN=0 AKLR_VLLM_PLUGIN=0 AKLR_AITER_PLUGIN=0 AKLR_TRACE=0
say() { echo "$(date -u +%FT%TZ) [p0 ctr] $*" | tee -a /out/ctr.log; }
stop() { say "STOP: $*"; echo "$*" > /out/STOP; exit 1; }
say "start LANE_GPUS=$LANE_GPUS TRIALS=$TRIALS DEADLINE_MIN=$DEADLINE_MIN"
python3 -c "import torch, triton, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'hip', torch.version.hip, 'triton', triton.__version__, 'gpus', torch.cuda.device_count())" 2>&1 | tee -a /out/env.txt
(cd /kit && sha256sum -c --quiet SOURCES.sha256) || stop "kit hash"
for ov in idx2 idx4; do
  python3 -I /kit/mxqk_check.py --aklr-src /w/pr --override-src /kit/override_$ov --dry-run > /out/dryrun_$ov.log 2>&1 || stop "in-container dry run $ov (see /out/dryrun_$ov.log)"
done
say "in-container dry runs OK"
IFS=, read -r -a G <<< "$LANE_GPUS"; [ "${#G[@]}" -ge 4 ] || stop "need 4 GPUs in LANE_GPUS"
lane() {   # lane <name> <gpu> <override> <schema>
  local name=$1 g=$2 ov=$3 sch=$4; mkdir -p "/cache/triton_$name"
  say "lane $name gpu $g start"
  HIP_VISIBLE_DEVICES=$g TRITON_CACHE_DIR=/cache/triton_$name timeout "$((DEADLINE_MIN * 60))" python3 -I /kit/mxqk_check.py --aklr-src /w/pr \
    --override-src /kit/override_$ov --schemas "$sch" --cases base --trials "$TRIALS" --out "/out/mxqk_${ov}_$sch.jsonl" > "/out/lanes/$name.log" 2>&1
  local rc=$?; echo "$name $rc" >> /out/lanes.rc; say "lane $name gpu $g rc=$rc"
  python3 -I /kit/triton_cache_scan.py "/cache/triton_$name" --name sparse_mla --out "/out/triton_$name" > /dev/null 2>&1
}
lane idx2_inv_rope "${G[0]}" idx2 inv_rope & lane idx2_plain "${G[1]}" idx2 plain &
lane idx4_inv_rope "${G[2]}" idx4 inv_rope & lane idx4_plain "${G[3]}" idx4 plain &
wait
python3 -I /kit/summarize.py /out > /out/SUMMARY.md 2> /out/summarize.err || say "summarize failed (see /out/summarize.err)"
say "done; /out/SUMMARY.md"
cp /out/lanes.rc /out/DONE

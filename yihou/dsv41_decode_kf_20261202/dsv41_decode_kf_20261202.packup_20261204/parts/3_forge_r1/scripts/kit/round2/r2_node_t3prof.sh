#!/bin/bash
# Round 2, ON the node (host, uid yihou) right after the grant, in parallel with launch_all (campaigns GEMM/smla/mHC on
# GPUs 0-2, re-measure 3; MoE/indexer campaigns wait for $FR/kfcap/DONE). Runs the A-vs-C kernel profile on GPUs 4-7 and
# then releases GPUs 4/5 to the MoE/indexer campaigns by staging the capture data + DONE:
#   1 model copy NFS -> node-local (12 parallel cp)  2 aiter main 826369e9a + flydsl 0.5.5 overlay, JIT prebuild (CPU)
#   3 tool3 kit + container yihou-dsv41-t3prof (GPUs 4-7)  4 profiled B32 L128k points: arm A, arm C
#   5 kernel tables (per family, A vs C) -> NFS  6 stop the container; stage kfcap (routing.pt + idx chains) + DONE
# Every step logs to $OUT/r2_t3prof.log. Deletes nothing. Run a NODE-LOCAL copy (cp to $F first): bash reads its script
# lazily, and the 15:0xZ kit re-stage replaced the NFS file under a running copy ("Stale file handle", round 2).
# usage: cp r2_node_t3prof.sh $F/ && setsid nohup bash $F/r2_node_t3prof.sh > log 2>&1 &
set -uo pipefail
R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; F=$R/forge; N=/shared_nfs/yihou/dsv41_decode_kf
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
OUT=$N/t3_abc_20261203/r2_profile; mkdir -p "$OUT"
ts() { date -u +%FT%TZ; }
say() { echo "$(ts) $*"; echo "$(ts) $*" >> "$OUT/r2_t3prof.log"; }
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CACHE_DIR=$R/cache_t3 MODEL_DIR=$R/models/DeepSeek-V4.1-Flash \
  CONTAINER=yihou-dsv41-t3prof IMAGE=$IMG PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d \
  GPUS=4,5,6,7 PIDHOST=0
mkdir -p "$MODEL_DIR" "$KIT_DIR" "$WORK_DIR" "$CACHE_DIR" "$F"
# 1 model copy (background)
( S=/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash; cd $S
  for f in $(ls | grep -v safetensors); do cp -rn "$f" "$MODEL_DIR/" 2>/dev/null; done
  ls *.safetensors | xargs -P 12 -I{} cp -n {} "$MODEL_DIR/{}"; echo done > "$R/models/COPY_DONE" ) &
MPID=$!
# 2 aiter main + flydsl overlay + prebuild (CPU container)
[ -d $F/aiter_main ] || cp -a $N/refs/aiter_main $F/aiter_main
docker run --rm --network host -v $F:$F --entrypoint bash $IMG -c "pip install -q --no-deps --target $F/pyov_c flydsl==0.5.5" \
  > "$OUT/flydsl_install.log" 2>&1
cp "$N/forge_kit/kit/round2/aiter_prebuild.py" "$F/aiter_prebuild.py"
[ "$(ls $F/aiter_main/aiter/jit/*.so 2>/dev/null | wc -l)" -ge 10 ] || docker run --rm --name yihou-dsv41kf-aiterbuild --network host -e GPU_ARCHS=gfx950 -e PYTORCH_ROCM_ARCH=gfx950 -e MAX_JOBS=96 \
  -e PYTHONPATH=$F/pyov_c -e HOME=$F/home_aiterbuild -v $F:$F -v $F/aiter_main:/sgl-workspace/aiter --entrypoint bash $IMG \
  -c "cd /tmp && python3 $F/aiter_prebuild.py module_aiter_core module_custom_all_reduce module_sample module_rmsnorm_quant module_quant module_moe_topk module_moe_sorting_opus module_mhc module_inverse_rope_group_quant module_deepgemm_opus" \
  > "$OUT/aiter_prebuild.log" 2>&1
say "aiter prebuild: $(ls $F/aiter_main/aiter/jit/*.so | wc -l) modules present, $(grep -c ^FAILED "$OUT/aiter_prebuild.log" 2>/dev/null) failed"
# 3 kit + container
tar -xzf $N/round2/kit_t3.tgz -C "$KIT_DIR"
bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh >> "$OUT/r2_t3prof.log" 2>&1
# copy on the host into CACHE_DIR (= /cache in the container; $F is NOT mounted there: the 15:3xZ C profile silently ran
# the image's aiter because the in-container copy from $F failed) - root container for the root-owned build outputs
docker run --rm -v $F:$F -v $CACHE_DIR:$CACHE_DIR --entrypoint bash $IMG -c \
  "[ -d $CACHE_DIR/aiter_main ] || cp -a $F/aiter_main $CACHE_DIR/aiter_main; [ -d $CACHE_DIR/pyov_c ] || cp -a $F/pyov_c $CACHE_DIR/pyov_c"
docker exec $CONTAINER test -f /cache/aiter_main/aiter/__init__.py || say "ERROR /cache/aiter_main missing in $CONTAINER (arm C would be invalid)"
wait $MPID; say "model copy done ($(du -sh --apparent-size "$MODEL_DIR" | cut -f1))"
# 4 profiled points (B32, L128k), arm A then arm C
for c in $(docker ps --format '{{.Names}}' | grep -E '^yihou-gpu-stress-.*-g[67]$'); do docker stop -t 10 $c > /dev/null && say "stopped burn $c (GPUs 6-7 needed by tool3)"; done
cd "$WORK_DIR"
T3_EXTRA="--profile --profile-start-step 40 --profile-num-steps 5 --profile-ranks all --profile-top-n 80" STOP_HHMM=2400 \
  bash $KIT_DIR/ab_seq_v2.sh prof 32:1:A 32:2:C >> "$OUT/r2_t3prof.log" 2>&1
# 5 kernel tables
for a in A C; do
  d=$WORK_DIR/iterations/abprof_b32_$([ $a = A ] && echo 1_A || echo 2_C)
  python3 $KIT_DIR/kernel_table.py --steps 5 --top 80 --json "$OUT/kernels_$a.json" $d/profile/*.trace.json.gz \
    > "$OUT/kernels_$a.txt" 2>&1 || say "kernel_table $a failed"
  (cd $WORK_DIR/iterations && find "$(basename $d)" -type f -size -5M | tar -cf - -T - | tar -xf - -C "$OUT")
done
say "profiles done: $(ls $OUT)"
# 6 release GPUs 4/5: stop the tool3 container, stage the capture data for MoE/indexer
docker stop -t 10 $CONTAINER > /dev/null && docker rm $CONTAINER > /dev/null
mkdir -p $F/kfcap && cp $N/kfcap_v3121/routing.pt $N/kfcap_v3121/routing_stats.md $F/kfcap/ && cp $N/kfcap_v3121/idx/idx.*.pt $F/kfcap/ \
  && touch $F/kfcap/DONE && say "kfcap staged + DONE: MoE/indexer campaigns start" || say "ERROR kfcap staging"

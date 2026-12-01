#!/bin/bash
# Round 16: P3 sparse-MLA overlay. (1) op-level check p3_vs_opus.py on GPU 0 while the model stages; (2) wait (<=25 min) for the
# leader's go file $N/runs/chain/p3_go_<node> (created only after reading the check); (3) same-job pair via go_r12ab.sh:
# base, then P3 (overlay deepseek_v4_backend_hip_radix.py via PD_VOLS + P env SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1), each with an
# 8-step P trace (prof_one.sh) and GSM8K-200 (acc_wait.sh). Usage: go_r16p3.sh <job> <node>
JOB=${1:?job}; NODE=${2:?node}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; C=$N/runs/chain
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; L=/mnt/m2m_nobackup/yihou/dsv41_sgl/p3bench; R=$N/runs/p3_vs_opus_$NODE
OV=$N/overlays/p3_fp8/deepseek_v4_backend_hip_radix.py; DST=/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py
mkdir -p "$R" "$L/triton" "$L/home" /mnt/m2m_nobackup/yihou/dsv41_sgl
bash $N/llying_repro/w/scripts/stage_model.sh > $C/stage-$NODE.log 2>&1 &
docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > $C/pull-$NODE.log 2>&1
echo "$(date -u +%FT%TZ) r16: check start"
docker run --rm --name yihou-dsv41-p3check --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  -e HIP_VISIBLE_DEVICES=0 -e HOME=/lhome -e TRITON_CACHE_DIR=/ltriton -v $L/home:/lhome -v $L/triton:/ltriton \
  -v $N/overlays/p3_fp8:/o:ro -v $R:/out --entrypoint python3 $IMG /o/p3_vs_opus.py --out /out/p3_vs_opus.json > $R/p3_vs_opus.log 2>&1
echo "$(date -u +%FT%TZ) r16: check rc=$?"
wait
for i in $(seq 1 100); do [ -f $C/p3_go_$NODE ] && break; [ -f $C/p3_stop_$NODE ] && { echo "$(date -u +%FT%TZ) r16: stop file"; exit 5; }; sleep 15; done
[ -f $C/p3_go_$NODE ] || { echo "$(date -u +%FT%TZ) r16: no go file in 25 min, not starting"; exit 4; }
echo "$(date -u +%FT%TZ) r16: go"
for v in base p3; do
  T=s12-$NODE-$v-c768f   # go_r12ab names runs s12-<node>-<tag>-c768f; pass e.g. v3248r16 as <node> for unique tags
  setsid nohup bash $C/prof_one.sh $T > $C/prof_$T.log 2>&1 < /dev/null &
  setsid nohup bash $C/acc_wait.sh $T > $C/acc_$T.log 2>&1 < /dev/null &
  if [ $v = base ]; then bash $C/go_r12ab.sh $JOB $NODE $v "" ""
  else PD_VOLS="$OV:$DST" bash $C/go_r12ab.sh $JOB $NODE $v "" "SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1"; fi
done
echo "$(date -u +%FT%TZ) r16: done"

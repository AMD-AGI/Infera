#!/bin/bash
# D-only (non-PD) bring-up on GPUs 4-7 with the X arm's D mounts (.pth, /kfov5, /kfov5_topk) to prove overlay5 activation in
# the scheduler ranks: kfov_<pid>.json at activation, topk .so in /proc/<pid>/maps after a few requests. Deletes nothing.
R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; N=/shared_nfs/yihou/dsv41_decode_kf; O=$N/e2e_kfov5/dbg_$(date -u +%H%M); mkdir -p $O $R/dbg_d3/root $R/dbg_d3/tmp $R/dbg_d3/cache
C=yihou-dsv41-kfov5-dbg3
# 3rd version: argv passed NUL-separated via xargs (dbg2 lost the --engram-config JSON quotes); stops the GPU 6,7 burn first
for b in $(docker ps --format '{{.Names}}' | grep '^yihou-gpu-stress-'); do docker stop -t 10 $b >/dev/null && echo "stopped burn $b"; done
# ab_overlay5p (periodic state dump) staged as kit_t3/ab_overlay5p (+ the root_r2 checkouts of ab_overlay5, symlinked)
[ -d $R/kit_t3/ab_overlay5p ] || { mkdir -p $R/kit_t3/ab_overlay5p && cp $N/round2/ab_overlay5p/* $R/kit_t3/ab_overlay5p/ && cp -r $R/kit_t3/ab_overlay5/root_r2 $R/kit_t3/ab_overlay5p/root_r2; }
docker run -d --rm --name $C --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined --shm-size 64g --ulimit nofile=1048576:1048576 --ulimit memlock=-1 \
  -v $R/models/DeepSeek-V4.1-Flash:/models/DeepSeek-V4.1-Flash:ro -v $R/dbg_d3/root:/root -v $R/dbg_d3/tmp:/tmp -v $R/dbg_d3/cache:/cache -v $O:/yihou/run \
  -v $R/kit_t3/ab_overlay5p:/kfov5:ro -e KFOV_DUMP_S=30 -v $R/cache_t3/aiter_topk_main/jit:/kfov5_topk:ro -v $R/e2e_kfov5/zz_kfov5.pth:/opt/venv/lib/python3.12/site-packages/zz_kfov5.pth:ro \
  -e PYTHONNOUSERSITE=1 -e PYTHONUNBUFFERED=1 -e SGLANG_DEFAULT_THINKING=1 -e SGLANG_DSV41_REASONING_EFFORT=high -e SGLANG_USE_AITER=1 \
  -e SGLANG_USE_ROCM700A=0 -e TRITON_HIP_USE_ASYNC_COPY=0 -e SGLANG_OPT_HIP_FLYDSL_MXFP8=1 -e SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 \
  -e TORCH_BLAS_PREFER_HIPBLASLT=1 -e SGLANG_SHARED_EXPERT_TP1=1 -e SGLANG_DP_SHARED_EXPERT_LOCAL=1 -e SGLANG_DP_USE_GATHERV=1 \
  -e SGLANG_DP_USE_REDUCE_SCATTER=1 -e SGLANG_AITER_CAPTURE_COPY_IN=1 -e SGLANG_HIP_DSV41_INDEX_K_PAGE8=1 -e SGLANG_SIMULATE_ACC_LEN=3.51 \
  -e SGLANG_SIMULATE_ACC_METHOD=match-expected -e SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token -e SGLANG_ENGRAM_HOST_GTT=1 \
  -e HF_HOME=/cache/hf -e XDG_CACHE_HOME=/cache/xdg -e TRITON_CACHE_DIR=/cache/triton -e ROCR_VISIBLE_DEVICES=4,5,6,7 \
  -v $R/e2e_kfov5:/t:ro --entrypoint bash lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 -c "xargs -0 -a /t/dbg_args.nul python3 -m sglang.launch_server > /yihou/run/server.log 2>&1"
echo "dbg dir $O"
for i in $(seq 1 90); do grep -qs "fired up and ready" $O/server.log && break; docker ps --format '{{.Names}}' | grep -qx $C || { echo "container died"; tail -30 $O/server.log; exit 1; }; sleep 10; done
echo "ready: $(grep -c 'fired up and ready' $O/server.log); kfov reports at activation: $(ls $O/kfov 2>/dev/null | wc -l)"
for i in 1 2 3; do curl -s -m 120 http://127.0.0.1:7200/generate -H 'Content-Type: application/json' -d '{"text":"Explain DSA top-k in one sentence.","sampling_params":{"max_new_tokens":64}}' | head -c 120; echo; done
docker exec $C bash -c 'for p in /proc/[0-9]*; do cn=$(cat $p/comm 2>/dev/null); case "$cn" in *python*|*sglang*) echo "${p#/proc/} $cn topk_so=$(grep -c module_moe_topk_kfmain $p/maps 2>/dev/null)";; esac; done'
ls -la $O/kfov 2>&1; for f in $O/kfov/*.json; do python3 -c "import json,sys;d=json.load(open('$f'));print(d['pid'],d.get('ops'),sorted(d.get('hits',{}).items())[:12])" 2>&1 | cut -c1-400; done
echo "== checks (a) KFOV_* in docker Config.Env and in the launch_server /proc environ"
docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' $C | grep -E "^KFOV|^PYTHONPATH" || echo "no KFOV_/PYTHONPATH in Config.Env"
docker exec $C bash -c 'for p in /proc/[0-9]*; do cn=$(cat $p/comm 2>/dev/null); case "$cn" in *python*|*sglang*) echo "${p#/proc/} $cn env_KFOV=$(tr "\0" "\n" < $p/environ | grep -c ^KFOV) cmd=$(tr "\0" " " < $p/cmdline | cut -c1-60)";; esac; done'
echo "== state dumps (b)(c)(d): flags, ppid, sitecustomize path, done/ready/patched/hits per pid"
sleep 35; for f in $O/kfov/kfov_state_*.json; do python3 -c "import json;d=json.load(open('$f'));print(d['pid'],d['ppid'],d['argv'][:2],d['flags'],d['sitecustomize'],'done',d['done'],'ready',d['ready'],'patched',d['patched'],'sites_imported',len(d['site_modules_imported']),'hits',sorted(d['hits'].items())[:10])" 2>&1 | cut -c1-600; done
docker stop -t 30 $C > /dev/null; echo "stopped $C"; ls $O/kfov | wc -l

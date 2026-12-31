#!/usr/bin/env bash
# pr_ab5.sh SPEC RUN SWAP (cluster A, 12-14) = pr_ab4.sh with: GSM8K from w-up/data/gsm8k_test.jsonl (the openai/gsm8k
# snapshot 740312ad that the shared HF cache holds; clients run with HF_HUB_OFFLINE=1), the kit-up probes, and only our
# own stray wiki-replay-dsv41 containers blocking the start (a cluster A job holds half a node; other jobs' containers are theirs).
# cluster A's docker-authz denies --pid=host (12-14 07:26): each arm runs in its own IPC and PID namespaces instead of
# the host's, so the two arms cannot share /dev/shm names either (the cluster B failure --pid=host avoided); the PR arm
# still starts 90 s after main. 12-14 07:44 / 07:46 the second arm still died in ncclCommInitRank with
# `hipIpcGetMemHandle failed: invalid argument` (first arm up), its worker PIDs identical to the first arm's in the
# other namespace: the PR arm now forks PID_OFFSET (10000) short-lived processes before python starts, so its PIDs
# differ from main's (scripts/ipc_probe.sh checks both cases).
# pr_ab4.sh SPEC RUN SWAP: pr_ab3.sh with the prefill workload 4x longer (2048 prompts instead of 512): the A/A control
# (both arms unmodified) gave prefill total tok/s -2.0% / +7.5% with 512 prompts (~100 s). pr_ab3.sh: pr_ab2.sh plus workload decode512 (random 1024 / 1024, 2560 prompts, concurrency 512: ~256
# sequences per rank, so decode steps gather > 512 tokens with DSpark k=2), workload mixed (random 8192 +-90% in /
# 64 out, 768 prompts, concurrency 48: long and short prompts queue together), PR_ARGS (server args for the PR arm
# only), PR_EXTRA (files outside the vllm package), /metrics dumps after each workload. pr_ab2.sh (= pr_ab.sh with --pid=host and the PR arm started 90 s after main: 12-13 16:46 two arms started
# together hit `hipIpcGetMemHandle failed: invalid argument` in ncclCommInitRank; both containers share the host IPC
# namespace and /dev/shm, and their worker PIDs were identical). One round of "main vs main + PR" on this node, the format of vllm#71125 / #71277. Two
# DeepSeek-V4.1-Flash `vllm serve` instances (DP2 x TP1 each) run at the same time from the same image: arm "main" is
# the image as shipped, arm "pr" mounts the PR's files read-only over the installed vllm package and adds PR_ENV. Before
# starting, the image's copies of the PR's files must equal the PR's base (base/ in the overlay; files absent from base/
# must not exist in the image). GPUs: SWAP=0 main 0,1 / pr 4,5; SWAP=1 pr 0,1 / main 4,5.
# Then, on both arms at once: W_prefill (`vllm bench serve` random 16384 in / 32 out, 512 prompts, concurrency 32),
# W_decode (random 1024 / 1024, 640 prompts, concurrency 64), GSM8K (zero-shot, all 1,319 test questions, concurrency
# 64, kit engine/probes/accuracy_probe.py). All with --ignore-eos where it applies; servers removed at the end.
# SPEC (sourced): IMG, OVL (overlay dir with pr/ and base/, files named by their path under vllm/ with / -> _),
#   PR_FILES (paths under the vllm package, e.g. model_executor/layers/fused_moe/split_ag_rs.py), PR_ENV (array),
#   optional COMMON_ENV_X / ARGS_X (arrays, both arms), WORKLOADS (default "prefill decode gsm8k").
# Output: logs/prab/RUN/{main,pr}/ (server.log, bench JSON, gsm8k), result.txt, and "psingle-ab" lines in summary.log.
set -uo pipefail
W=${WIKI_PATH_002}; source $W/scripts/env.sh
SPEC=$1 RUN=$2 SWAP=${3:-0}
COMMON_ENV_X=(); ARGS_X=(); PR_ENV=(); PR_EXTRA=(); PR_ARGS=(); ARM_ARGS=(); WORKLOADS="prefill decode gsm8k"
# shellcheck disable=SC1090
source "$SPEC"
LD=$W/logs/prab/$RUN; mkdir -p $LD/main $LD/pr && chmod -R 777 $LD
KITDIR=${WIKI_PATH_003}
GSM8K_JSONL=$W/data/gsm8k_test.jsonl
[ -s $GSM8K_JSONL ] || { echo "missing $GSM8K_JSONL"; exit 2; }
HFH=$W/data/hf; mkdir -p $HFH && chmod 777 $HFH
say() { echo "$(ts) psingle-ab $RUN: $*" | tee -a $W/logs/summary.log; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done

docker image inspect $IMG >/dev/null 2>&1 || { say "image $IMG missing"; exit 2; }
VD=$(docker run --rm --entrypoint python3 $IMG -c 'import os, vllm; print(os.path.dirname(vllm.__file__))' 2>/dev/null | tail -1)
[ -n "$VD" ] || { say "cannot locate the vllm package in $IMG"; exit 2; }
bad=0; MNT=()
for f in "${PR_FILES[@]}"; do
  n=vllm_${f//\//_}
  [ -f $OVL/pr/$n ] || { say "overlay file $OVL/pr/$n missing"; exit 2; }
  if [ -f $OVL/base/$n ]; then
    docker run --rm --entrypoint cat $IMG $VD/$f > $LD/img_$n 2>/dev/null
    cmp -s $LD/img_$n $OVL/base/$n || { echo "BASE MISMATCH $f"; bad=1; }
  else
    docker run --rm --entrypoint test $IMG ! -e $VD/$f || { echo "NEW FILE EXISTS IN IMAGE $f"; bad=1; }
  fi
  MNT+=(-v $OVL/pr/$n:$VD/$f:ro)
done
for x in "${PR_EXTRA[@]}"; do  # "SRC|DST|BASE": a file outside the vllm package (e.g. aiter); BASE "-" = new file
  IFS='|' read -r src dst base <<< "$x"
  if [ "$base" = - ]; then
    docker run --rm --entrypoint test $IMG ! -e $dst || { echo "NEW FILE EXISTS IN IMAGE $dst"; bad=1; }
  else
    docker run --rm --entrypoint cat $IMG $dst > $LD/img_$(basename $dst) 2>/dev/null
    cmp -s $LD/img_$(basename $dst) $base || { echo "BASE MISMATCH $dst"; bad=1; }
  fi
  MNT+=(-v $src:$dst:ro)
done
[ $bad = 0 ] || { say "image files do not match the PR's base; not running"; exit 3; }
md5sum $OVL/pr/* $OVL/base/* > $LD/overlay.md5 2>/dev/null

others=$(docker ps --format '{{.Names}}' | grep '^wiki-replay-dsv41' | grep -v '^wiki-replay-dsv41-ab-' | tr '\n' ' ')
[ -n "$others" ] && { say "our other containers running: $others; not starting"; exit 3; }
docker rm -f wiki-replay-dsv41-ab-main wiki-replay-dsv41-ab-pr >/dev/null 2>&1

# cluster A: a queue job owns 4 GPUs (AB_GPUS="g0,g1,g2,g3", e.g. from ROCR_VISIBLE_DEVICES); cluster B default 0,1,4,5
IFS=, read -r _g0 _g1 _g2 _g3 <<< "${AB_GPUS:-0,1,4,5}"
if [ "$SWAP" = 1 ]; then G_MAIN=$_g2,$_g3 G_PR=$_g0,$_g1; else G_MAIN=$_g0,$_g1 G_PR=$_g2,$_g3; fi
SPECDEC='{"method":"dspark","num_speculative_tokens":2,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'
start_arm() {  # start_arm NAME GPUS PORT SHIFT PID_OFFSET extra docker args...
  local name=$1 g=$2 port=$3 sh=$4 pidoff=$5; shift 5
  local envs=(HIP_VISIBLE_DEVICES=$g CUDA_VISIBLE_DEVICES=$g VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1
      VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE AITER_TRITON_LOG_LEVEL=ERROR VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True
      VLLM_USE_BREAKABLE_CUDAGRAPH=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 PYTHONHASHSEED=0
      VLLM_PORT=$((40000 + sh)) VLLM_DP_MASTER_PORT=$((29511 + sh)) ROCPROFILER_REGISTER_ENABLED=0
      VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536
      "${COMMON_ENV_X[@]}")
  local extra_env=(); local mnt=()
  while [ $# -gt 0 ]; do case $1 in -e) extra_env+=("$2"); shift 2 ;; -v) mnt+=(-v "$2"); shift 2 ;; *) shift ;; esac; done
  envs+=("${extra_env[@]}")
  local denv=(); for e in "${envs[@]}"; do denv+=(-e "$e"); done
  { echo "image $IMG $(docker image inspect $IMG --format '{{.Id}}')"; printf 'env %s\n' "${envs[@]}"; printf 'mount %s\n' "${mnt[@]}"
    echo "pid_offset $pidoff"; } > $LD/$name/config.txt
  docker run -d --name wiki-replay-dsv41-ab-$name --network=host --shm-size=64G --device=/dev/kfd --device=/dev/dri "${gids[@]}" \
    --cap-add=SYS_PTRACE --cap-add=IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    --ulimit nofile=1048576:1048576 -v $MODEL_MOUNT:$MODEL_MOUNT:ro "${mnt[@]}" "${denv[@]}" --entrypoint bash $IMG \
    -c 'n=$1; shift; for ((i = 0; i < n; i++)); do ( : ); done; exec python3 "$@"' _ $pidoff \
    -m vllm.entrypoints.cli.main serve --host 0.0.0.0 --port $port --model $MODEL --served-model-name $SERVED \
    --language-model-only --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 --moe-backend aiter --gpu-memory-utilization 0.90 \
    --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' --block-size 128 \
    --speculative-config "$SPECDEC" --max-model-len 262144 --disable-uvicorn-access-log --tensor-parallel-size 1 \
    --data-parallel-size 2 --data-parallel-rpc-port $((29610 + sh)) --engram-config '{"cpu_offload":true}' \
    --kv-cache-dtype fp8_e4m3 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --max-cudagraph-capture-size 1024 --max-num-batched-tokens 32768 "${ARGS_X[@]}" "${ARM_ARGS[@]}" > /dev/null \
    || { say "docker run failed for $name"; return 1; }
  ( docker logs -f wiki-replay-dsv41-ab-$name > $LD/$name/server.log 2>&1 & )
}
PEXTRA=(); for e in "${PR_ENV[@]}"; do PEXTRA+=(-e "$e"); done
for m in "${MNT[@]}"; do [ "$m" != -v ] && PEXTRA+=(-v "$m"); done
say "start: image $IMG, main GPUs $G_MAIN, pr GPUs $G_PR, PR env ${PR_ENV[*]:-none}, $((${#MNT[@]} / 2)) PR files"
t0=$SECONDS
start_arm main $G_MAIN 31500 0 0 || exit 1
sleep 90
ARM_ARGS=("${PR_ARGS[@]}")
start_arm pr $G_PR 31600 100 "${PID_OFFSET:-10000}" "${PEXTRA[@]}" || { docker rm -f wiki-replay-dsv41-ab-main >/dev/null; exit 1; }
for i in $(seq 1 360); do
  okm=0; okp=0
  curl -sf -m 5 http://127.0.0.1:31500/v1/models >/dev/null && okm=1
  curl -sf -m 5 http://127.0.0.1:31600/v1/models >/dev/null && okp=1
  [ $okm = 1 ] && [ $okp = 1 ] && break
  for a in main pr; do docker ps -q -f name=^wiki-replay-dsv41-ab-$a$ | grep -q . || { say "$a died during start-up: $(grep -aE 'Error|error' $LD/$a/server.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; docker rm -f wiki-replay-dsv41-ab-main wiki-replay-dsv41-ab-pr >/dev/null 2>&1; exit 1; }; done
  sleep 10
done
[ $okm = 1 ] && [ $okp = 1 ] || { say "not ready after 60 min"; docker rm -f wiki-replay-dsv41-ab-main wiki-replay-dsv41-ab-pr >/dev/null 2>&1; exit 1; }
say "both up in $((SECONDS - t0)) s; tracebacks main $(grep -ac Traceback $LD/main/server.log) pr $(grep -ac Traceback $LD/pr/server.log)"

client() {  # client ARM PORT NAME args...: a client container (same image) on the host network
  local arm=$1 port=$2 name=$3; shift 3
  docker run --rm --name wiki-replay-dsv41-ab-cli-$arm-$name --network=host -v $MODEL_MOUNT:$MODEL_MOUNT:ro -v $LD:$LD -v $KITDIR:$KITDIR:ro \
    -v $HFH:$HFH -e HF_HOME=$HFH -e HF_HUB_OFFLINE=1 -v $GSM8K_JSONL:$GSM8K_JSONL:ro --entrypoint "$@" > $LD/$arm/$name.log 2>&1
}
bench() {  # bench NAME in out prompts concurrency
  local name=$1 il=$2 ol=$3 np=$4 c=$5
  for a in main pr; do
    port=31500; [ $a = pr ] && port=31600
    client $a $port $name python3 $IMG -m vllm.entrypoints.cli.main bench serve --backend vllm \
      --base-url http://127.0.0.1:$port --endpoint /v1/completions \
      --model $SERVED --tokenizer $MODEL --dataset-name random --random-input-len $il --random-output-len $ol \
      --random-range-ratio ${RANGE:-0} \
      --num-prompts $np --max-concurrency $c --ignore-eos --seed 1 --percentile-metrics ttft,tpot,itl,e2el \
      --metric-percentiles 50,90 --save-result --result-dir $LD/$a --result-filename $name.json &
  done
  wait
}
for wl in $WORKLOADS; do
  case $wl in
    prefill) bench prefill 16384 32 2048 32 ;;
    decode) bench decode 1024 1024 640 64 ;;
    decode512) bench decode512 1024 1024 2560 512 ;;
    mixed) RANGE=0.9 bench mixed 8192 64 768 48 ;;
    gsm8k)
      for a in main pr; do
        port=31500; [ $a = pr ] && port=31600
        client $a $port gsm8k python3 $IMG $KITDIR/engine/probes/accuracy_probe.py gsm8k http://127.0.0.1:$port $SERVED \
          $LD/$a/gsm8k.jsonl --n 1319 --concurrency 64 --gsm8k-file $GSM8K_JSONL &
      done
      wait ;;
  esac
  curl -s -m 30 http://127.0.0.1:31500/metrics > $LD/main/metrics-$wl.txt
  curl -s -m 30 http://127.0.0.1:31600/metrics > $LD/pr/metrics-$wl.txt
  say "$wl done"
done
docker rm -f wiki-replay-dsv41-ab-main wiki-replay-dsv41-ab-pr >/dev/null 2>&1
python3 $W/scripts/pr_ab_analyze.py $LD "$WORKLOADS" | tee $LD/result.txt | sed "s/^/$(ts) psingle-ab $RUN: /" >> $W/logs/summary.log
cat $LD/result.txt

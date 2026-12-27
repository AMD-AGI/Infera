#!/usr/bin/env bash
# dsweep.sh CONF_A CONF_B RUN (12-25): decode step time of two decode stacks at the load and context lengths of the 1P1D
# AgentX decode, on two GPUs each, without a prefill instance.
# Why: the Infera example on vLLM 44d15cc43 was 22% below u16; at equal requests per rank its decode steps were 10-24%
# slower in all 16 load x context cells of the AgentX round (cr-EX-010 against cr-T4R-020). The earlier two-GPU decode
# workloads use 1k prompts, the AgentX decode holds ~170k tokens per request.
# How: each server is the production decode command (the T4R round's decode.cmd: DP2, FULL_DECODE_ONLY graphs up to 2304,
# 512 sequences, DSpark 2 with synthetic acceptance 2.43, GMU 0.945) with instr/lyl_decode_bench.py in place of Mooncake:
# vLLM's DecodeBenchConnector fills each prompt's KV with random finite values. scripts/dsweep_client.py sends one wave per
# cell (N requests on each DP rank at once); instr/vpd_steplog.py logs every step.
# Phases on one half-node job (4 GPUs g0..g3), both servers up at the same time:
#   0: A on g0,g1, B on g2,g3 - the node's first round, NOT compared; 1: swapped; 2: as phase 0. Compared: 1 and 2.
# CONF (sourced): IMG, DOCK (docker -e / -v args), optional PRE (shell command run in the container before the server),
#   optional SARGS (server args appended last).
# --shm-size 420G (12-25 10:1x; 64G in cr-DS-010): the shared Engram tables need 189 GiB of /dev/shm to be free, as with the
#   kit's --ipc=host; with 64G vLLM sharded them across the DP ranks instead of sharing them through HIP VMM.
# A server that dies does not stop the other one (12-25: cr-DS-035 lost both to one crash).
# Output: logs/dsweep/RUN/<phase>/<conf>/{config.txt,server.log,cells.csv,client.log,steplog/}, result.txt.
set -o pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; source $W/scripts/env.sh
CONF_A=$1 CONF_B=$2 RUN=$3
PHASES=${DS_PHASES:-0 1 2}
CELLS=${DS_CELLS:-50x90k,150x90k,200x90k,275x90k,275x150k,330x150k,400x90k,400x125k,330xmix150k,50x1k,200x1k,360x1k,400x1k}
A=$(basename $CONF_A .conf) B=$(basename $CONF_B .conf)
LD=$W/logs/dsweep/$RUN; mkdir -p $LD && chmod 777 $LD
say() { echo "$(ts) dsweep $RUN: $*" | tee -a $W/logs/summary.log; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
IFS=, read -r g0 g1 g2 g3 <<< "${AB_GPUS:?AB_GPUS (four GPUs of the job)}"
GP=([1]=$g0,$g1 [2]=$g2,$g3) PORT=([1]=31500 [2]=31600) SH=([1]=0 [2]=100) POFF=([1]=0 [2]=10000)
SPEC='{"method":"dspark","num_speculative_tokens":2,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":2.43,"enable_adaptive_verification":false}'
KVT='{"kv_connector":"LylDecodeBenchConnector","kv_connector_module_path":"lyl_decode_bench","kv_role":"kv_both","kv_connector_extra_config":{"fill_mean":0.0,"fill_std":0.5}}'

ensure_image() {
  docker image inspect "$1" > /dev/null 2>&1 && return 0
  local tar=/shared_nfs/liyingli/images/${1//[:\/]/_}.tar
  if [ -s "$tar" ]; then timeout 1800 docker load -i "$tar" > /dev/null 2>&1; else pull_image "$1" > /dev/null 2>&1; fi
  docker image inspect "$1" > /dev/null 2>&1
}
start_srv() {  # start_srv SLOT CONF PHASE
  local s=$1 conf=$2 ph=$3 name d IMG="" PRE="" x sp; local -a DOCK=() SARGS=()
  name=$(basename $conf .conf); d=$LD/$ph/$name; mkdir -p $d/steplog && chmod -R 777 $LD/$ph
  # shellcheck disable=SC1090
  source $conf
  ensure_image "$IMG" || { say "image $IMG missing"; return 1; }
  sp=$(docker run --rm --entrypoint python3 $IMG -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null | tail -1)
  [ -n "$sp" ] || { say "no site-packages in $IMG"; return 1; }
  local envs=(HIP_VISIBLE_DEVICES=${GP[$s]} CUDA_VISIBLE_DEVICES=${GP[$s]} VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE AITER_TRITON_LOG_LEVEL=ERROR VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True
    VLLM_USE_BREAKABLE_CUDAGRAPH=1 OMP_NUM_THREADS=1 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1 VLLM_HOST_IP=127.0.0.1
    VLLM_PORT=$((42000 + SH[s])) VLLM_DP_MASTER_PORT=$((29513 + SH[s])) VLLM_ENGINE_READY_TIMEOUT_S=3600 PYTHONHASHSEED=0
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 PYTHONFAULTHANDLER=1 ROCPROFILER_REGISTER_ENABLED=0
    VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536
    VPD_STEPLOG_DIR=/lyl-out/steplog)
  local denv=(); for x in "${envs[@]}"; do denv+=(-e "$x"); done
  { echo "image $IMG $(docker image inspect $IMG --format '{{.Id}}')"; echo "conf $conf phase $ph gpus ${GP[$s]}"
    printf 'env %s\n' "${envs[@]}"; printf 'dock %s\n' "${DOCK[@]}"; echo "pre $PRE"; printf 'sarg %s\n' "${SARGS[@]}"; } > $d/config.txt
  docker run -d --name lyl-dsv41-ds-$s --network=host --shm-size=420G --device=/dev/kfd --device=/dev/dri "${gids[@]}" \
    --cap-add=SYS_PTRACE --cap-add=IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    --ulimit nofile=1048576:1048576 -v $MODEL_MOUNT:$MODEL_MOUNT:ro -v $d:/lyl-out \
    -v $W/instr/lyl_decode_bench.py:$sp/lyl_decode_bench.py:ro \
    -v $W/instr/vpd_steplog.py:$sp/vpd_steplog.py:ro -v $W/instr/vpd_steplog.pth:$sp/vpd_steplog.pth:ro \
    "${denv[@]}" "${DOCK[@]}" --entrypoint bash $IMG \
    -c 'n=$1; pre=$2; shift 2; for ((i = 0; i < n; i++)); do ( : ); done; if [ -n "$pre" ]; then eval "$pre" || exit 9; fi; exec python3 "$@"' \
    _ ${POFF[$s]} "$PRE" \
    -m vllm.entrypoints.cli.main serve --host 0.0.0.0 --port ${PORT[$s]} --model $MODEL --served-model-name $SERVED \
    --language-model-only --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 --moe-backend aiter --gpu-memory-utilization 0.945 \
    --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' --block-size 128 \
    --speculative-config "$SPEC" --max-model-len 1048576 --disable-uvicorn-access-log --tensor-parallel-size 1 \
    --data-parallel-size 2 --data-parallel-rpc-port $((29612 + SH[s])) --engram-config '{"cpu_offload":true}' \
    --kv-cache-dtype fp8_e4m3 --kv-transfer-config "$KVT" --no-enable-prefix-caching --prefill-schedule-interval 2 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --max-num-batched-tokens 4096 \
    --max-cudagraph-capture-size 2304 --max-num-seqs 512 "${SARGS[@]}" > /dev/null \
    || { say "docker run failed: $name phase $ph"; return 1; }
  ( docker logs -f lyl-dsv41-ds-$s > $d/server.log 2>&1 & )
}
stop_all() { docker rm -f lyl-dsv41-ds-1 lyl-dsv41-ds-2 > /dev/null 2>&1; }
trap stop_all EXIT

say "start on $(hostname -s) job ${SLURM_JOB_ID:-?}: A=$A B=$B, GPUs $AB_GPUS, phases $PHASES, cells $CELLS"
for ph in $PHASES; do
  if (( ph % 2 )); then c1=$CONF_B c2=$CONF_A; else c1=$CONF_A c2=$CONF_B; fi
  n1=$(basename $c1 .conf) n2=$(basename $c2 .conf); t0=$SECONDS
  start_srv 1 $c1 $ph || exit 1
  sleep 90
  start_srv 2 $c2 $ph || exit 1
  up=0; DEAD=()
  for i in $(seq 1 360); do
    ok=0; for s in 1 2; do [ -n "${DEAD[$s]}" ] && continue; curl -sf -m 5 http://127.0.0.1:${PORT[$s]}/v1/models > /dev/null && ok=$((ok + 1)); done
    for s in 1 2; do [ -n "${DEAD[$s]}" ] || docker ps -q -f name=^lyl-dsv41-ds-$s$ | grep -q . || {
      n=$n1; (( s == 2 )) && n=$n2; DEAD[$s]=1
      say "phase $ph: $n died during start-up, going on with the other: $(grep -aE 'Fatal|Error|error' $LD/$ph/$n/server.log | grep -av 'error_' | head -3 | cut -c1-200 | tr '\n' ' ')"; }; done
    alive=0; for s in 1 2; do [ -n "${DEAD[$s]}" ] || alive=$((alive + 1)); done
    (( alive == 0 )) && break
    (( ok == alive )) && { up=1; break; }
    sleep 10
  done
  (( up )) || { say "phase $ph: no server ready"; stop_all; sleep 30; continue; }
  for n in $n1 $n2; do
    say "phase $ph: $n up ($((SECONDS - t0)) s): $(tr '\r' '\n' < $LD/$ph/$n/server.log | grep -aoE 'GPU KV cache size: [0-9,]+ tokens|Available KV cache memory: [0-9.]+ GiB|is ignored with a KV connector|GEMM2 in 2[a-z ]* blocks|Engram host table cannot use HIP VMM' | sort -u | tr '\n' ';')"
  done
  for s in 1 2; do
    [ -n "${DEAD[$s]}" ] && continue
    n=$n1; (( s == 2 )) && n=$n2
    IMG=$(bash -c "source '$([ $s = 1 ] && echo $c1 || echo $c2)' > /dev/null 2>&1; echo \$IMG")
    docker run --rm --name lyl-dsv41-ds-cli-$s --network=host -v $W/scripts:$W/scripts:ro -v $LD/$ph/$n:/lyl-out --entrypoint python3 $IMG \
      $W/scripts/dsweep_client.py --url http://127.0.0.1:${PORT[$s]} --model $SERVED --out /lyl-out/cells.csv --cells "$CELLS" \
      > $LD/$ph/$n/client.log 2>&1 &
  done
  wait %1 %2 2>/dev/null; wait
  for n in $n1 $n2; do say "phase $ph: $n cells done: $(wc -l < $LD/$ph/$n/cells.csv 2>/dev/null) cells, failed requests $(awk -F, '{s += $5} END {print s + 0}' $LD/$ph/$n/cells.csv 2>/dev/null), tracebacks $(grep -ac Traceback $LD/$ph/$n/server.log)"; done
  stop_all; sleep 60
done
python3 $W/scripts/dsweep_analyze.py $LD $A $B --phases "$(echo $PHASES | tr ' ' '\n' | grep -v '^0$' | paste -sd,)" > $LD/result.txt 2>&1
sed "s/^/$(ts) dsweep $RUN: /" $LD/result.txt | tee -a $W/logs/summary.log

#!/usr/bin/env bash
# pr_aba5.sh SPEC1 SPEC2 RUN (12-14 22:57) = pr_aba4.sh + two options, for a torch-profiler look at #72394's split steps
# before and after a decode workload (cr-E5: prefill1 +20.7%, prefill1b +21.6%, decode512, prefill1c -0.9%):
#   ABA_PHASES (default "a1 b a2"): the phases to run, e.g. "b" alone with SPEC2 = ab/aaa-44d.spec (its b = the image)
#     to run #72394 and the image side by side. With other phases than "a1 b a2" the result is a per-phase table.
#   ABA_PROFILE=1: both servers get --profiler-config (torch, CPU + GPU, no stacks, frontend ignored, traces under
#     p{1,2}/PHASE/trace/), without ROCPROFILER_REGISTER_ENABLED=0 (with it the torch profiler records no GPU kernel,
#     AUS LOG R13) and with DEBUG_HIP_GRAPH_CLASSIC_PATH=1 (the classic HIP graph executor: the default one can hang
#     when rocprofiler is registered, AUS LOG 12-01). Workloads prefill1p / prefill1cp (512 prompts of prefill1, seeds
#     105 / 106) start the profiler on both servers PROF_AT (45) s after their clients start for PROF_ITERS (3) engine steps,
#     stop it when the workload ends and wait up to 10 min for the trace files.
# pr_aba4.sh SPEC1 SPEC2 RUN (12-14 21:55) = pr_aba3.sh + prefill1b / prefill1c: prefill1 again with seeds 103 / 104, to
# measure pure-prefill steps at several points of one server's life (cr-E4: #72394 gave prefill1 +19.9% as the first
# workload in cr-E2 but -0.3% after prefill / decode / decode512 in cr-E4, on the same GPUs of v3-200).
# pr_aba3.sh SPEC1 SPEC2 RUN (12-14 20:10) = pr_aba2.sh with its own random seed for each new workload (prefill1 101,
# dwave720 102; the others keep seed 1). With one seed, the random dataset gives prompt i the same tokens in every
# workload of the same or longer input length, and prefix caching (on by default) reuses them: in
# cr-E2-010-aba2-72394diag the prefill workload, run after prefill1, hit the prefix cache for 26% of its prompt tokens
# (0.3% when it runs first, as in the first ABAs). Workloads of the first ABAs keep seed 1 and their order, so a run of
# "prefill decode decode512 ..." repeats them exactly.
# pr_aba2.sh SPEC1 SPEC2 RUN (12-14 18:30) = pr_aba.sh (unchanged, it produced the first ABAs) + two workloads:
#   prefill1 : 16384 in / 1 out, 1024 prompts, 32 concurrent: decode-free steps, as on the 1P1D prefill instance;
#   dwave720 : 1024 in / 1024 out, 720 prompts all at once (one wave): after the first prefills, steps of 360 decoding
#              requests per rank (the recipe decode's batch), with no new prefill until the wave ends.
# pr_aba.sh SPEC1 SPEC2 RUN (crusoe, 12-14): same-GPU ABA of two PRs at once on one half-node job (4 GPUs).
# Replaces the simultaneous main / pr comparison of pr_ab5.sh. Its A/A control (both arms the unmodified image, 12-14
# 08:17-08:49) gave the second arm (other GPUs, started 90 s later, PIDs offset) +4.3% / +3.3% prefill total tok/s, and
# the PR always ran in that arm. Here a PR is compared only with itself on the same two GPUs:
#   phase a1: configuration A (the image, or the image + A_FILES / A_ENV when the PR needs another PR in both arms)
#   phase b : configuration B (the image + PR_FILES / PR_EXTRA + PR_ENV + PR_ARGS)
#   phase a2: configuration A again
# PR effect = b / mean(a1, a2); a2 / a1 = drift within the run (scripts/pr_aba_analyze.py).
# Pair 1 (SPEC1) runs on the job's GPUs g0,g1 (port 31500), pair 2 (SPEC2) on g2,g3 (port 31600). In every phase pair 1
# starts first and pair 2 90 s later with its PIDs offset by PID_OFFSET (two containers with identical worker PIDs fail
# in ncclCommInitRank, scripts/ipc_probe.sh), so each pair's GPUs, ports, start order and PIDs are the same in its three
# phases, and both pairs are always in the same phase. Each phase starts both servers afresh, runs the workloads on both
# pairs at once, then removes both servers.
# SPEC (sourced, as for pr_ab5.sh): IMG, OVL, PR_FILES, PR_ENV, optional PR_EXTRA, PR_ARGS, COMMON_ENV_X, ARGS_X; for
#   configuration A optional A_OVL + A_FILES (mounted in a1 / a2, checked against the image like PR_FILES) and A_ENV.
#   Both specs must name the same IMG. A spec's WORKLOADS is ignored: ABA_WORKLOADS (default "prefill decode decode512
#   gsm8k") applies to both pairs.
# Output: logs/prab/RUN/p{1,2}/{a1,b,a2}/ (config.txt, server.log, bench JSON and logs, metrics, gsm8k), p{1,2}/result.txt,
#   "psingle-aba" lines in summary.log.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; source $W/scripts/env.sh
SPEC1=$1 SPEC2=$2 RUN=$3
WORKLOADS=${ABA_WORKLOADS:-prefill decode decode512 gsm8k}
PID_OFFSET=${PID_OFFSET:-10000}
PHASES=${ABA_PHASES:-a1 b a2}
PROFILE=${ABA_PROFILE:-0}
PROF_CFG='{"profiler":"torch","torch_profiler_dir":"/lyl-trace","torch_profiler_with_stack":false,"ignore_frontend":true}'
LD=$W/logs/prab/$RUN; mkdir -p $LD && chmod 777 $LD
KITDIR=/shared_nfs/liyingli/vllm-pd-dpsk/kit-up/examples/vllm_1p1d_dsv41_flash
GSM8K_JSONL=$W/data/gsm8k_test.jsonl
[ -s $GSM8K_JSONL ] || { echo "missing $GSM8K_JSONL"; exit 2; }
HFH=$W/data/hf; mkdir -p $HFH && chmod 777 $HFH
say() { echo "$(ts) psingle-aba $RUN: $*" | tee -a $W/logs/summary.log; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
IFS=, read -r _g0 _g1 _g2 _g3 <<< "${AB_GPUS:?AB_GPUS (four GPUs of the job)}"
G_1=$_g0,$_g1 G_2=$_g2,$_g3 PORT_1=31500 PORT_2=31600 SH_1=0 SH_2=100 POFF_1=0 POFF_2=$PID_OFFSET

# Per pair P and configuration C (a / b): DOCK_P_C (-e / -v docker args of the configuration), ARGS_P_C (server args);
# per pair: CENV_P (COMMON_ENV_X), CARGS_P (ARGS_X), NAME_P (spec name).
DOCK_1_a=(); DOCK_1_b=(); ARGS_1_a=(); ARGS_1_b=(); CENV_1=(); CARGS_1=()
DOCK_2_a=(); DOCK_2_b=(); ARGS_2_a=(); ARGS_2_b=(); CENV_2=(); CARGS_2=()
bad=0
check_vllm_files() {  # check_vllm_files P OVL ARRAY FILE...: compare the image's copies with OVL/base, add -v mounts to ARRAY
  local p=$1 ovl=$2 f n; local -n out=$3; shift 3
  for f in "$@"; do
    n=vllm_${f//\//_}
    [ -f $ovl/pr/$n ] || { say "pair $p: overlay file $ovl/pr/$n missing"; bad=1; continue; }
    if [ -f $ovl/base/$n ]; then
      docker run --rm --entrypoint cat $IMG $VD/$f > $LD/p$p/img_$n 2>/dev/null
      cmp -s $LD/p$p/img_$n $ovl/base/$n || { say "pair $p: BASE MISMATCH $f ($ovl)"; bad=1; }
    else
      docker run --rm --entrypoint test $IMG ! -e $VD/$f || { say "pair $p: NEW FILE EXISTS IN IMAGE $f"; bad=1; }
    fi
    out+=(-v "$ovl/pr/$n:$VD/$f:ro")
  done
}
load_spec() {  # load_spec P SPEC
  local p=$1 spec=$2 x src dst base
  local IMG_S OVL A_OVL="" UNIT_SRC="" WORKLOADS=""
  local -a PR_FILES=() PR_ENV=() PR_EXTRA=() PR_ARGS=() A_FILES=() A_ENV=() COMMON_ENV_X=() ARGS_X=() UNIT_TESTS=() \
    UNIT_MOUNTS=() LINT=()
  local -n dka=DOCK_${p}_a dkb=DOCK_${p}_b agb=ARGS_${p}_b cenv=CENV_$p cargs=CARGS_$p
  mkdir -p $LD/p$p
  IMG_S=$IMG
  # shellcheck disable=SC1090
  source "$spec"
  [ "$IMG" = "$IMG_S" ] || { say "pair $p: spec $spec names image $IMG, pair 1 uses $IMG_S"; bad=1; IMG=$IMG_S; return; }
  for x in "${A_ENV[@]}"; do dka+=(-e "$x"); done
  if [ ${#A_FILES[@]} -gt 0 ]; then
    [ -n "$A_OVL" ] || { say "pair $p: A_FILES without A_OVL"; bad=1; return; }
    check_vllm_files $p $A_OVL DOCK_${p}_a "${A_FILES[@]}"
  fi
  for x in "${PR_ENV[@]}"; do dkb+=(-e "$x"); done
  check_vllm_files $p $OVL DOCK_${p}_b "${PR_FILES[@]}"
  for x in "${PR_EXTRA[@]}"; do  # "SRC|DST|BASE": a file outside the vllm package (e.g. aiter); BASE "-" = new file
    IFS='|' read -r src dst base <<< "$x"
    if [ "$base" = - ]; then
      docker run --rm --entrypoint test $IMG ! -e $dst || { say "pair $p: NEW FILE EXISTS IN IMAGE $dst"; bad=1; }
    else
      docker run --rm --entrypoint cat $IMG $dst > $LD/p$p/img_$(basename $dst) 2>/dev/null
      cmp -s $LD/p$p/img_$(basename $dst) $base || { say "pair $p: BASE MISMATCH $dst"; bad=1; }
    fi
    dkb+=(-v "$src:$dst:ro")
  done
  agb=("${PR_ARGS[@]}"); cenv=("${COMMON_ENV_X[@]}"); cargs=("${ARGS_X[@]}")
  declare -g NAME_$p="$(basename "$spec" .spec)"
  md5sum $OVL/pr/* $OVL/base/* ${A_OVL:+$A_OVL/pr/* $A_OVL/base/*} > $LD/p$p/overlay.md5 2>/dev/null
}

# The image comes from SPEC1; the vllm package directory is looked up once.
IMG=$(bash -c "source '$SPEC1' >/dev/null 2>&1; echo \$IMG")
docker image inspect $IMG >/dev/null 2>&1 || { say "image $IMG missing"; exit 2; }
VD=$(docker run --rm --entrypoint python3 $IMG -c 'import os, vllm; print(os.path.dirname(vllm.__file__))' 2>/dev/null | tail -1)
[ -n "$VD" ] || { say "cannot locate the vllm package in $IMG"; exit 2; }
load_spec 1 "$SPEC1"
load_spec 2 "$SPEC2"
[ $bad = 0 ] || { say "spec or image check failed; not running"; exit 3; }

others=$(docker ps --format '{{.Names}}' | grep '^lyl-dsv41' | grep -v '^lyl-dsv41-ab-' | tr '\n' ' ')
[ -n "$others" ] && { say "our other containers running: $others; not starting"; exit 3; }
docker rm -f lyl-dsv41-ab-p1 lyl-dsv41-ab-p2 >/dev/null 2>&1

SPECDEC='{"method":"dspark","num_speculative_tokens":2,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'
start_srv() {  # start_srv P PHASE
  local p=$1 ph=$2 c=a
  [ $ph = b ] && c=b
  local -n dk=DOCK_${p}_$c ag=ARGS_${p}_$c cenv=CENV_$p cargs=CARGS_$p gp=G_$p port=PORT_$p sh=SH_$p poff=POFF_$p
  local d=$LD/p$p/$ph; mkdir -p $d && chmod 777 $d
  local rocprof=ROCPROFILER_REGISTER_ENABLED=0 prof_dock=() prof_arg=()
  if [ "$PROFILE" = 1 ]; then
    rocprof=DEBUG_HIP_GRAPH_CLASSIC_PATH=1
    mkdir -p $d/trace && chmod 777 $d/trace
    prof_dock=(-v "$d/trace:/lyl-trace"); prof_arg=(--profiler-config "$PROF_CFG")
  fi
  local envs=(HIP_VISIBLE_DEVICES=$gp CUDA_VISIBLE_DEVICES=$gp VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1
      VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE AITER_TRITON_LOG_LEVEL=ERROR VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True
      VLLM_USE_BREAKABLE_CUDAGRAPH=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 PYTHONHASHSEED=0
      VLLM_PORT=$((40000 + sh)) VLLM_DP_MASTER_PORT=$((29511 + sh)) $rocprof
      VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536
      "${cenv[@]}")
  local denv=(); for e in "${envs[@]}"; do denv+=(-e "$e"); done
  { echo "image $IMG $(docker image inspect $IMG --format '{{.Id}}')"; echo "spec $(eval echo \$NAME_$p) config $c phase $ph"
    printf 'env %s\n' "${envs[@]}"; printf 'conf %s\n' "${dk[@]}" "${prof_dock[@]}"
    printf 'arg %s\n' "${cargs[@]}" "${ag[@]}" "${prof_arg[@]}"
    echo "gpus $gp port $port pid_offset $poff"; } > $d/config.txt
  docker run -d --name lyl-dsv41-ab-p$p --network=host --shm-size=64G --device=/dev/kfd --device=/dev/dri "${gids[@]}" \
    --cap-add=SYS_PTRACE --cap-add=IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    --ulimit nofile=1048576:1048576 -v $MODEL_MOUNT:$MODEL_MOUNT:ro "${denv[@]}" "${dk[@]}" "${prof_dock[@]}" \
    --entrypoint bash $IMG \
    -c 'n=$1; shift; for ((i = 0; i < n; i++)); do ( : ); done; exec python3 "$@"' _ $poff \
    -m vllm.entrypoints.cli.main serve --host 0.0.0.0 --port $port --model $MODEL --served-model-name $SERVED \
    --language-model-only --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 --moe-backend aiter --gpu-memory-utilization 0.90 \
    --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' --block-size 128 \
    --speculative-config "$SPECDEC" --max-model-len 262144 --disable-uvicorn-access-log --tensor-parallel-size 1 \
    --data-parallel-size 2 --data-parallel-rpc-port $((29610 + sh)) --engram-config '{"cpu_offload":true}' \
    --kv-cache-dtype fp8_e4m3 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --max-cudagraph-capture-size 1024 --max-num-batched-tokens 32768 "${cargs[@]}" "${ag[@]}" "${prof_arg[@]}" > /dev/null \
    || { say "docker run failed for pair $p phase $ph"; return 1; }
  ( docker logs -f lyl-dsv41-ab-p$p > $d/server.log 2>&1 & )
}
stop_both() { docker rm -f lyl-dsv41-ab-p1 lyl-dsv41-ab-p2 >/dev/null 2>&1; }
client() {  # client P PHASE NAME args...: a client container (same image) on the host network
  local p=$1 ph=$2 name=$3; shift 3
  docker run --rm --name lyl-dsv41-ab-cli-p$p-$name --network=host -v $MODEL_MOUNT:$MODEL_MOUNT:ro -v $LD:$LD \
    -v $KITDIR:$KITDIR:ro -v $HFH:$HFH -e HF_HOME=$HFH -e HF_HUB_OFFLINE=1 -v $GSM8K_JSONL:$GSM8K_JSONL:ro \
    --entrypoint "$@" > $LD/p$p/$ph/$name.log 2>&1
}
bench() {  # bench PHASE NAME in out prompts concurrency
  local ph=$1 name=$2 il=$3 ol=$4 np=$5 c=$6 p port
  for p in 1 2; do
    port=$PORT_1; [ $p = 2 ] && port=$PORT_2
    client $p $ph $name python3 $IMG -m vllm.entrypoints.cli.main bench serve --backend vllm \
      --base-url http://127.0.0.1:$port --endpoint /v1/completions \
      --model $SERVED --tokenizer $MODEL --dataset-name random --random-input-len $il --random-output-len $ol \
      --random-range-ratio ${RANGE:-0} \
      --num-prompts $np --max-concurrency $c --ignore-eos --seed ${SEED:-1} --percentile-metrics ttft,tpot,itl,e2el \
      --metric-percentiles 50,90 --save-result --result-dir $LD/p$p/$ph --result-filename $name.json &
    if [ -n "${PROF:-}" ] && [ "$PROFILE" = 1 ]; then
      ( sleep ${PROF_AT:-45}
        rc=$(curl -s -o /dev/null -w '%{http_code}' -m 600 -X POST -H 'Content-Type: application/json' \
          -d "{\"profile_prefix\":\"$name\",\"max_iterations\":${PROF_ITERS:-3}}" http://127.0.0.1:$port/start_profile)
        echo "$(ts) start_profile $name: HTTP $rc" >> $LD/p$p/$ph/profile.log ) &
    fi
  done
  wait
  [ -n "${PROF:-}" ] && [ "$PROFILE" = 1 ] || return 0
  local t n1 n2 s1 s2 rc
  for p in 1 2; do
    port=$PORT_1; [ $p = 2 ] && port=$PORT_2
    rc=$(curl -s -o /dev/null -w '%{http_code}' -m 600 -X POST http://127.0.0.1:$port/stop_profile)
    echo "$(ts) stop_profile $name: HTTP $rc" >> $LD/p$p/$ph/profile.log
  done
  for t in $(seq 1 60); do  # each server writes one trace per DP rank; wait until both pairs have two that stopped growing
    n1=$(ls $LD/p1/$ph/trace/${name}_*.json* 2>/dev/null | wc -l); n2=$(ls $LD/p2/$ph/trace/${name}_*.json* 2>/dev/null | wc -l)
    if [ $n1 -ge 2 ] && [ $n2 -ge 2 ]; then
      s1=$(du -sb $LD/p1/$ph/trace $LD/p2/$ph/trace | awk '{s += $1} END {print s}'); sleep 15
      s2=$(du -sb $LD/p1/$ph/trace $LD/p2/$ph/trace | awk '{s += $1} END {print s}')
      [ "$s1" = "$s2" ] && break
    else
      sleep 10
    fi
  done
  for p in 1 2; do
    echo "$(ts) traces $name: $(ls $LD/p$p/$ph/trace/${name}_*.json* 2>/dev/null | wc -l) trace files" >> $LD/p$p/$ph/profile.log
  done
}

say "start: image $IMG; pair 1 = $NAME_1 on GPUs $G_1, pair 2 = $NAME_2 on GPUs $G_2; phases $PHASES; workloads $WORKLOADS"
for ph in $PHASES; do
  t0=$SECONDS
  start_srv 1 $ph || { stop_both; exit 1; }
  sleep 90
  start_srv 2 $ph || { stop_both; exit 1; }
  for i in $(seq 1 360); do
    ok1=0; ok2=0
    curl -sf -m 5 http://127.0.0.1:$PORT_1/v1/models >/dev/null && ok1=1
    curl -sf -m 5 http://127.0.0.1:$PORT_2/v1/models >/dev/null && ok2=1
    [ $ok1 = 1 ] && [ $ok2 = 1 ] && break
    for p in 1 2; do
      docker ps -q -f name=^lyl-dsv41-ab-p$p$ | grep -q . || {
        say "phase $ph: pair $p died during start-up: $(grep -aE 'Error|error' $LD/p$p/$ph/server.log | tail -2 | cut -c1-200 | tr '\n' ' ')"
        stop_both; exit 1; }
    done
    sleep 10
  done
  [ $ok1 = 1 ] && [ $ok2 = 1 ] || { say "phase $ph: not ready after 60 min"; stop_both; exit 1; }
  say "phase $ph: both up in $((SECONDS - t0)) s; tracebacks p1 $(grep -ac Traceback $LD/p1/$ph/server.log) p2 $(grep -ac Traceback $LD/p2/$ph/server.log)"
  for wl in $WORKLOADS; do
    case $wl in
      prefill) bench $ph prefill 16384 32 2048 32 ;;
      decode) bench $ph decode 1024 1024 640 64 ;;
      decode512) bench $ph decode512 1024 1024 2560 512 ;;
      prefill1) SEED=101 bench $ph prefill1 16384 1 1024 32 ;;
      dwave720) SEED=102 bench $ph dwave720 1024 1024 720 720 ;;
      prefill1b) SEED=103 bench $ph prefill1b 16384 1 1024 32 ;;
      prefill1c) SEED=104 bench $ph prefill1c 16384 1 1024 32 ;;
      prefill1p) SEED=105 PROF=1 bench $ph prefill1p 16384 1 512 32 ;;
      prefill1cp) SEED=106 PROF=1 bench $ph prefill1cp 16384 1 512 32 ;;
      mixed) RANGE=0.9 bench $ph mixed 8192 64 768 48 ;;
      gsm8k)
        for p in 1 2; do
          port=$PORT_1; [ $p = 2 ] && port=$PORT_2
          client $p $ph gsm8k python3 $IMG $KITDIR/engine/probes/accuracy_probe.py gsm8k http://127.0.0.1:$port $SERVED \
            $LD/p$p/$ph/gsm8k.jsonl --n 1319 --concurrency 64 --gsm8k-file $GSM8K_JSONL &
        done
        wait ;;
    esac
    curl -s -m 30 http://127.0.0.1:$PORT_1/metrics > $LD/p1/$ph/metrics-$wl.txt
    curl -s -m 30 http://127.0.0.1:$PORT_2/metrics > $LD/p2/$ph/metrics-$wl.txt
    say "phase $ph: $wl done"
  done
  stop_both
  sleep 60   # the next phase's servers take 90% of the GPUs' memory: let the removed ones release theirs
done
for p in 1 2; do
  if [ "$PHASES" != "a1 b a2" ]; then
    for ph in $PHASES; do for wl in $WORKLOADS; do
      [ -f $LD/p$p/$ph/$wl.json ] || { echo "$ph $wl: missing result"; continue; }
      python3 -c "import json, sys; r = json.load(open(sys.argv[1])); print('%s %s: total tok/s %.0f, TTFT p50 %.0f ms, ITL p50 %.2f ms, completed %s, failed %s' % (sys.argv[2], sys.argv[3], r['total_token_throughput'], r['median_ttft_ms'], r.get('median_itl_ms', 0), r['completed'], r.get('failed', '?')))" $LD/p$p/$ph/$wl.json $ph $wl
    done; done > $LD/p$p/result.txt
  else
    python3 $W/scripts/pr_aba_analyze.py $LD/p$p "$WORKLOADS" > $LD/p$p/result.txt
  fi
  sed "s/^/$(ts) psingle-aba $RUN: $(eval echo \$NAME_$p): /" $LD/p$p/result.txt >> $W/logs/summary.log
  cat $LD/p$p/result.txt
done

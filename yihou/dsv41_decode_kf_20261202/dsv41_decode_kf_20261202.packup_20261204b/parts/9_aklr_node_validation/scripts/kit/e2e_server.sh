#!/usr/bin/env bash
# Runs INSIDE an e2e container of $IMG. Installs the arm's AKLR checkout as AKLR's e2e does (scripts/install_aklr.sh,
# AITER image|stack) and serves DeepSeek-V4.1-Flash with AKLR's committed recipe
# benchmarks/perf/e2e_perf/recipes/DeepSeek/mi355x/sglang/serving.dsv41flash-fp4-tp4.json (@61fb0fce4), optionally
# with our D shape (CONFIG=d4: TP4 DPA4 EP4). AKLR on in both arms; the "off" arm sets AKLR_DISABLE=<this PR's
# contract ids> (docs/acceptance_criteria.md "End-to-end criterion"), the "on" arm AKLR_DISABLE=0.
# Env in: ARM PORT NCCL_PORT CONFIG AITER DISABLE_IDS PID_OFFSET ACC_LEN EXTRA_ARGS TRACE
set -euo pipefail
cd /aklr
git config --global --add safe.directory '*'
echo "[$(date -u +%FT%TZ)] arm=$ARM config=$CONFIG aiter=$AITER head=$(git rev-parse HEAD) disable=${DISABLE_IDS:-}"
bash scripts/install_aklr.sh /cache/aklr sglang "$AITER" > /run/install.log 2>&1 || { tail -20 /run/install.log; exit 1; }
set -a; source /cache/aklr/aklr.env; set +a
python3 -c 'import aklr, sglang; from importlib.metadata import version; print("aklr", aklr.__file__, "sglang", version("sglang"), "aiter", version("amd-aiter"))'

# recipe env (serving.dsv41flash-fp4-tp4.json "env")
export HF_HUB_OFFLINE=1 SGLANG_PLUGINS=aklr SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank \
  SGLANG_USE_ROCM700A=0 TORCH_BLAS_PREFER_HIPBLASLT=1 SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true SGLANG_OPT_HIP_FLYDSL_MXFP8=1 \
  SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 SGLANG_HIP_DSV41_INDEX_K_PAGE8=1 SGLANG_SIMULATE_ACC_LEN=${ACC_LEN:-4.07} \
  SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
# AKLR per arm (e2e_perf/runtime.py modes: enabled = AKLR_DISABLE=0, plugins 1)
export AKLR_SGLANG_PLUGIN=1 AKLR_AITER_PLUGIN=1
if [[ $ARM == off ]]; then export AKLR_DISABLE=${DISABLE_IDS:?}; else export AKLR_DISABLE=0; fi
[[ -n ${TRACE:-} ]] && export AKLR_TRACE=$TRACE
env | grep -E '^(AKLR_|SGLANG_|ROCR_|HIP_)' | sort > /run/server_env.txt

common=(--trust-remote-code --model-path /models/DeepSeek-V4.1-Flash --served-model-name deepseek-ai/DeepSeek-V4.1-Flash
  --mem-fraction-static 0.85 --speculative-algorithm DSPARK --speculative-dspark-block-size 5
  --enforce-shared-experts-fusion --fp8-gemm-backend aiter --enable-decoder-swa-bounded-replay
  --cuda-graph-backend-prefill disabled --disable-radix-cache --watchdog-timeout 3600 --host 127.0.0.1
  --port "$PORT" --nccl-port "$NCCL_PORT")
case $CONFIG in
  recipe) shape=(--tp 4 --ep-size 1 --cuda-graph-max-bs-decode 128 --max-running-requests 128) ;;
  d4) shape=(--tp 4 --dp-size 4 --ep-size 4 --enable-dp-attention --enable-dp-lm-head
        --cuda-graph-max-bs-decode "${D4_GBS:-64}" --max-running-requests "${D4_MR:-256}") ;;
  *) echo "bad CONFIG $CONFIG"; exit 2 ;;
esac
# shellcheck disable=SC2206
extra=(${EXTRA_ARGS:-})
echo "sglang serve ${common[*]} ${shape[*]} ${extra[*]}" > /run/server_cmd.txt
# Two engine containers on one node without --pid host: shift this one's PIDs so RCCL rank PIDs do not collide
# (KB samenode-pid-collision, verified crusoe v3-070 2026-11-27).
for ((i = 0; i < ${PID_OFFSET:-0}; i++)); do (:); done
exec sglang serve "${common[@]}" "${shape[@]}" "${extra[@]}"

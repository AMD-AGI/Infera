#!/bin/bash
set -e
cd /var/tmp/yihou
ASTK=/home/yihou/dev/git.16-19/infera/agent_sys/tools/skill/lib/astk.py
ST=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/kb_handoffs_20261204/store
latest(){ ls -d $ST/handoff.$1.*/v* | sort -V | tail -1; }
CTX=(--context model=DeepSeek-V4.1-Flash --context engine=sglang --context engine_version=1.0.0.dev20261201 --context gpu=MI355X --context image=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201)
T=(--tag sglang --tag deepseek-v4.1-flash --tag mi355x --tag decode --tag pd-disaggregation)
b(){ k=$1; n=$2; s=$3; shift 3; echo "== $n"; $ASTK remote backup "$(latest $k)" --name $n "${CTX[@]}" "${T[@]}" "$@" --summary "$s" 2>&1 | tail -2; }
b operator_workset dsv41-decode-worksets-kfcap "5 DSv4.1-Flash decode operator worksets (MoE A8W4 EP4, sparse MLA, mHC, MXFP8 GEMM, DSA indexer) from real-traffic capture (routing + indexer chains), bins B 0-20 / 20-40, gates" --tag workset --tag kernelforge --tag real-routing

# w-up (12-14): the upstream-alignment work dir on crusoe = a copy of w/ with the upstream kit (Infera
# llying/dsv41-upstream-wip 3e836a927, worktree kit-up) and the image it builds (VLLM_SOURCE=main: vLLM 899943466 + the
# vllm-prs.txt PR commits, no runtime patches). BASE_IMAGE = that build's nightly. w/ keeps the old stack (k50).
# Shared settings for the DeepSeek-V4.1-Flash Infera + vLLM 1P1D work on crusoe spur (crsuse2-m2m-v3-*, MI355X VMs,
# amdgpu 6.16.13 without peer memory -> GEM mode). Ported 2026-12-02 from the AUS env.sh (dev/pd_opt/vllm_dsv41_agentx,
# llying/vllm-1p1d-dsv41-aus-20261129) with the crusoe paths of the 11-23 work. Sourced on the compute node; the login
# node only submits jobs and reads logs.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
REPO=/shared_nfs/liyingli/vllm-pd-dpsk/kit-up
KIT=$REPO/examples/vllm_1p1d_dsv41_flash
BASE_IMAGE=vllm/vllm-openai-rocm:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4@sha256:46ec9cdee83e7dc01e7557d38f3e1923e149c93bd968446f8d3abf0c1de002c1
RUST_IMAGE=docker.io/library/rust:1-bookworm
ETCD_IMAGE=quay.io/coreos/etcd:v3.5.14
IMAGE=infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1
IMAGE_TAR=/shared_nfs/liyingli/images/${IMAGE//[:\/]/_}.tar
# 12-14: the /shared_nfs/huggingface_models flat copy now holds dangling symlinks for the safetensors; the weights come
# from the shared HF cache (module hfc, read-only), same revision 314113f8 (stage_model.sh -> stage_model_hfc.sh).
MODEL_SRC=/mnt/hf_cache/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6
# Node-local NVMe (weights, HF trace cache, AgentX runtime).
NODE_ROOT=/mnt/m2m_nobackup/liyingli_dsv41
NODE_CACHE=$NODE_ROOT
MODEL_MOUNT=$NODE_ROOT/models
MODEL=$MODEL_MOUNT/DeepSeek-V4.1-Flash
SERVED=deepseek-ai/DeepSeek-V4.1-Flash
CTR=${CTR:-lyl-dsv41-pd}
INFERENCEX_DIR=$W/InferenceX
HFC=$NODE_ROOT/hf
HF_TRACE_SRC=/shared_nfs/liyingli/home-offload/.cache/agentx-decrad/hf/hub/datasets--semianalysisai--cc-traces-weka-062126  # full copy (rev 23f152f6); the /shared_nfs/huggingface_models entry is a 9 KB stub
GSM8K_PARQUET=/shared_nfs/huggingface_models/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet
ts() { date -u +%FT%TZ; }
# Docker Hub pulls with a stale login token fail even for public images: retry anonymously.
pull_image() {
    docker image inspect "$1" > /dev/null 2>&1 && return 0
    timeout 1800 docker pull -q "$1" && return 0
    local d; d="$(mktemp -d)"; DOCKER_CONFIG="$d" timeout 1800 docker pull -q "$1"; local rc=$?; rm -rf "$d"; return $rc
}

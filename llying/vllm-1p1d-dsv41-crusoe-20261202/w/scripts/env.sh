# Shared settings for the DeepSeek-V4.1-Flash Infera + vLLM 1P1D work on crusoe spur (crsuse2-m2m-v3-*, MI355X VMs,
# amdgpu 6.16.13 without peer memory -> GEM mode). Ported 2026-12-02 from the AUS env.sh (dev/pd_opt/vllm_dsv41_agentx,
# llying/vllm-1p1d-dsv41-aus-20261129) with the crusoe paths of the 11-23 work. Sourced on the compute node; the login
# node only submits jobs and reads logs.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w
REPO=/shared_nfs/liyingli/vllm-pd-dpsk/kit
KIT=$REPO/examples/vllm_1p1d_dsv41_flash
BASE_IMAGE=vllm/vllm-openai-rocm:nightly-9c1d45c21836370104d4eb51d3b46eda20719c47@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32
RUST_IMAGE=docker.io/library/rust:1-bookworm
ETCD_IMAGE=quay.io/coreos/etcd:v3.5.14
IMAGE=infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2
IMAGE_TAR=/shared_nfs/liyingli/images/${IMAGE//[:\/]/_}.tar
MODEL_SRC=/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash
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

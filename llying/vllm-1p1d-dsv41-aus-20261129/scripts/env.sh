# Shared settings for the DeepSeek-V4.1-Flash Infera + vLLM 1P1D work on AUS (smci355-ccs-aus, one MI355X node,
# amdgpu 6.19 -> GEM mode). Ported 2026-11-29 from the crusoe env.sh. Sourced on the compute node (srun --overlap
# into the held job); the login node only reads logs.
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
REPO=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/kit
KIT=$REPO/examples/vllm_1p1d_dsv41_flash
BASE_IMAGE=vllm/vllm-openai-rocm:nightly-9c1d45c21836370104d4eb51d3b46eda20719c47@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32
RUST_IMAGE=docker.io/library/rust:1-bookworm
ETCD_IMAGE=quay.io/coreos/etcd:v3.5.14
IMAGE=infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2
MODEL_MOUNT=/perf_apps/data/models
MODEL=$MODEL_MOUNT/DeepSeek-V4.1-Flash
SERVED=deepseek-ai/DeepSeek-V4.1-Flash
CTR=${CTR:-lyl-dsv41-pd}
INFERENCEX_DIR=$W/InferenceX
NODE_CACHE=/scratch/liyingli/dsv41opt-cache
HFC=/perf_apps/liyingli/bench_agentx/dsv41-infera-vllm-20261119/hf-cache
ts() { date -u +%FT%TZ; }
pull_image() {
    docker image inspect "$1" > /dev/null 2>&1 && return 0
    local d; d="$(mktemp -d)"; DOCKER_CONFIG="$d" timeout 1800 docker pull -q "$1"; local rc=$?; rm -rf "$d"; return $rc
}

# sourced on the node: tool3/tool2 kit env (crusoe v3 node, job-local disk). Deletes nothing.
export B=/mnt/m2m_nobackup/yihou/dsv41_decode_kf
export KIT_DIR=$B/kit WORK_DIR=$B/work CACHE_DIR=$B/cache CONTAINER=yihou-dsv41-inproc-nt
export MODEL_DIR=/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash
export IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
export PINNED_DIGEST=$(docker image inspect -f '{{.Id}}' $IMAGE 2>/dev/null)
export PIDHOST=0   # crusoe: --pid=host denied
export EXTRA_MOUNTS="/shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py:/sgl-workspace/sglang/python/sglang/srt/layers/engram.py:ro"
mkdir -p $WORK_DIR $CACHE_DIR

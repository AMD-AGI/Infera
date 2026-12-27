# pr_ab spec: #72384 (optionally back UVA buffers with HIP VMM host memory, VLLM_ROCM_UVA_HIP_VMM), on the latest ROCm
# nightly; its second commit conflicts with main in vllm/v1/worker/gpu/buffer_utils.py (resolved for this test, see the
# overlay's SOURCE / buffer_utils.resolved.diff). main = the image; pr = main + the PR's files, switch on. The PR targets
# KFD queue evictions under host-memory compaction by other processes; this A/B shows performance and accuracy parity.
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72384-main
PR_FILES=(envs.py models/deepseek_v41/amd/ops/engram_host_table.py platforms/rocm_host_memory.py
          v1/worker/gpu/buffer_utils.py)
PR_ENV=(VLLM_ROCM_UVA_HIP_VMM=1)

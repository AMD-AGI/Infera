# pr72385l (12-13 18:30): #72385 again with pr_ab4.sh (prefill 2048 prompts): its +6.1% / +8.9% prefill gain is within the A/A spread of the 512-prompt workload (-2.0% / +7.5%).
# pr_ab spec: #72385 (opt-in FP8 combine for the all-gather/reduce-scatter all2all backend) + its follow-up bef7f914f1
# (fork llying/exp-moe-fp8-combine-fix: quantize and exchange only the rows bound for other ranks), on the latest ROCm
# nightly. main = the image; pr = main + the PR's files, switch on (>= 1024 tokens summed over the DP ranks, as in the
# 1P1D recipe). The combine falls to FP8 only where the AITER custom reduce-scatter declines (eager / non-uniform steps,
# i.e. prefill); decode in FULL graphs keeps the AITER path, so the prefill workload is the one this PR changes.
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72385-main
PR_FILES=(distributed/device_communicators/all2all.py distributed/device_communicators/base_device_communicator.py
          distributed/device_communicators/cuda_communicator.py distributed/device_communicators/fp8_combine.py
          distributed/device_communicators/pynccl.py envs.py)
PR_ENV=(VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024)

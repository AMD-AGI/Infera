# Decode MoE combine overlap, same-GPU ABA (pr_aba.sh, 12-14). Configuration A = the image + #72385 (overlay
# pr72385-44d = fork branch exp/72385 938ddf9691) with the FP8 combine on at the recipe's MIN_TOKENS; configuration B =
# the image + the dmo branch (overlay prdmo-44d = llying/exp-dmo-on-44d15cc b67787e3c0, i.e. 938ddf9691 + 7 commits;
# the two later commits only touch tests) with the same FP8 combine settings and the overlap on (2 parts, as the u16
# recipe's decode). B vs A is the 7 dmo commits only.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/prdmo-44d.spec
A_OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72385-44d
A_FILES=(distributed/device_communicators/all2all.py distributed/device_communicators/base_device_communicator.py
         distributed/device_communicators/cuda_communicator.py distributed/device_communicators/fp8_combine.py
         distributed/device_communicators/pynccl.py envs.py)
A_ENV=(VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024)

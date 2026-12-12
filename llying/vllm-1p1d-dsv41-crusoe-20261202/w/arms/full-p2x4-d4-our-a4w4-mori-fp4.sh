# full-p2x4-d4-our-a4w4-mori-fp4 (12-12): our decode (a4w4 experts on MoRI EPv1 + MXFP4 dispatch + p2p combine) on FOUR
# GPUs (DEP4, node B GPUs 0-3; the entry sets DECODE_GPUS) instead of eight, i.e. P8D4: 4 x P2 prefill + D4.
# Why: X/019 (P8D8, shared UMBP pool) is prefill-bound -- every prefill rank at the 32,768-token step cap, decode at 15-21 ms
# steps with <= 71 requests per rank, 119 tok/s/user -- so half the decode GPUs mostly wait. The same prefill output on 12
# GPUs instead of 16 is +33 % per GPU if D4 keeps up (twice the requests per rank: from X/023's step bins, ~30-35 ms at
# 130-140 requests per rank -> ~60 tok/s/user, still above P2D2's 33.6). The AMD recipe has no EP4 MegaMoE profile
# (aiter has v41_flash_ep2 / ep8 only) and fused_ep8 needs EP8, so D4 uses our EP path, which runs at EP2 and EP8.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/full-p2x4-d8-our-a4w4-mori-fp4.sh
export AGENTX_DECODE_EP=4

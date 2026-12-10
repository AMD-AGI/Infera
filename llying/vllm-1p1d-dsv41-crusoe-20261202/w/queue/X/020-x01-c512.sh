# X/020 (P8D8 M1) FORMAL x01 @ c512 (one scored hour): P k50 (1 x DP2, node A) + D8 DEP8 MegaMoE + fused_ep8 + S49 (node B).
# Why c512: with one P2 feeding eight decode GPUs the prefill is the bottleneck by construction (P2D2 keeps P ~90-97% busy
# at c960-c1152 with a decode that is 4x smaller), so a higher c only lengthens the P queue / TTFT (and the cold warmup
# wave: ~1,800 s at c768 on one P2 in P2D2) without adding throughput. c512 = AMD's own DEP8 decode sizing (#5383:
# max-num-seqs 72 x 8 ranks = 576 >= 512), ~64 running requests per D rank (k=2: <= 216 rows per step, inside every
# amd_kernels route's 1024-row gate and the captured graphs), and the same P load range where k50 P2D2 has steplog data.
# What M1 measures here: P saturation throughput with a fast D (P busy %, P queue, TTFT), D8 step time vs running
# requests per rank (analysis/d-step-bins.txt) at low load, cross-node KV transfer health (ionic tx/rx per rail, retx,
# "Timeout waiting for P side ready"). Not a per-GPU comparison with P2D2 (10 GPUs, P-bound): that is M3.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/x01-p2-d8dep8mega.sh CONC=512 GATE=1 EST_MIN=250
export ARM CONC GATE
entry_main() { bash "$snap/pipeline_xn.sh"; }

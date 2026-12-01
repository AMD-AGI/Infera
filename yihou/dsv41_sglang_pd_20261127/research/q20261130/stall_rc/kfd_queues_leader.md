# KFD queue census during a live stall (leader, 2026-11-30 13:53Z, v3-228 r36 wave-1 tail stall)
[FH] /sys/class/kfd/kfd/proc/*/queues: 6 processes with queues, each on exactly ONE GPU (one engine rank per GPU):
6-7 queues per process (P ranks 6-7, D ranks 6); total 38 queues on the node. Each GPU node: num_cp_queues 24.
-> No HW-queue oversubscription on any GPU (<=7 of 24), no second process with queues on the same GPU.
amdgpu params: hws_max_conc_proc -1, sched_policy 0 (HWS), mes 0. dmesg not readable.
Bears on stall_rc hicache_streams.md "Open b) HWS oversubscription time-slicing" (argues against) and "a) another process on the GPU"
(no other process holds queues on the stalled GPUs at this moment).
Script: /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/chain/kfdq_yihou.sh (read-only).

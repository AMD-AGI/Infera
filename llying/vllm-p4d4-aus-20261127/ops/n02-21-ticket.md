# smci355-ccs-aus-n02-21：给管理员的工单（草稿，由用户提交）

管理员有 root 和 BMC，可以自己在节点上看内核日志。只要节点还没重启，`dmesg` 里就有。
如果 journald 开了持久化，重启后 `journalctl -k -b -1` 也还能看到。
所以工单里写清楚时间点、作业、现象和要看什么就行，不需要我们先把日志拿出来。我们自己已经进不去这个节点了：srun、docker 都会卡住。

---

**Subject:** smci355-ccs-aus-n02-21 wedged after a GPU hang (2026-11-29 ~12:55 UTC), now draining; job 37014 stuck in COMPLETING

**Node:** smci355-ccs-aus-n02-21 (8 x MI355X, amdgpu 6.16.13, kernel 6.8.0-138-generic, BootTime 2026-11-05 11:19 UTC)

**Timeline (UTC, 2026-11-29)**
- 12:25: job 37014 (user liyingli) started a vLLM inference server on all 8 GPUs (docker containers, ROCm 10.0). GPUs 4-7 ran one engine with tensor parallel 4: RCCL plus the custom all-reduce over XGMI, HIP graphs. GPUs 0-3 ran another engine; KV moved between them over RDMA on the node's own ionic NICs (loopback).
- ~12:55: the TP4 engine on GPUs 4-7 reported from the ROCm runtime `HW Exception by GPU node-2 ... reason :GPU Hang` (several agents), and the processes aborted.
- 12:55-14:08: the next deployment could not remove the old container: `docker rm -f` hung. After that `docker ps`, `ps` and `srun --jobid=37014` into the node also hung.
- Slurm showed the node MIXED+NOT_RESPONDING. At 18:07:58 it became `draining`, Reason "Job step not running (JobId=37014 StepId=85)". Job 37014 is still in COMPLETING.

**Likely state:** processes stuck in the kernel (D state) in amdgpu / kfd after the GPU hang; the GPU reset either did not happen or did not recover.

**Requests**
1. Before rebooting, please save:
   - `dmesg -T` (amdgpu / kfd messages around 12:50-13:10 UTC: ring timeout, GPU reset, page fault, RAS);
   - `journalctl -k --since "2026-11-29 12:40" --until "2026-11-29 14:30"`;
   - processes in D state, with their stacks (`cat /proc/<pid>/stack`);
   - the BMC SEL for that window;
   - the amdgpu RAS error counts (`/sys/class/drm/card*/device/ras/*_err_count`).

   Please share them with us, or tell us the cause if it is a known issue.
2. Reboot or recover the node and return it to service.
3. Clear job 37014 (COMPLETING).

**Contact:** liyingli

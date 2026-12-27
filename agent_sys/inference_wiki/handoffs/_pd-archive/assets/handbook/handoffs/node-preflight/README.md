# Node preflight and health

Verified launch/runtime checks.

What this node is: the readiness check run on every GPU node before a PD bring-up or a benchmark round, and the health evidence that decides whether a bad number is a result or a broken machine. On GLM-5.2 (MI355X, SGLang + Mooncake RDMA, shared cluster nodes) several runs were spoiled or put in doubt by node state: a run on a GPU that later showed 13.2 M correctable HBM ECC errors was the lowest score of its series and was voided (whether the ECC state caused the low score is not established); a foreign container that re-launched an 8-GPU job every few minutes let a launch start on top of it; a driver-specific SDMA hang froze weight load; one node segfaulted every scheduler while an identical node served.

Bottleneck / architecture it applies to: none in particular. It is a gate in front of every measurement, on any model, any PD shape, any accelerator. The specific checks (rocm-smi / amd-smi, ionic RDMA, amdgpu driver, aiter JIT caches) are ROCm/MI355X examples; the list itself transfers.

Transferability: [agnostic] for the checklist and the rules (two idle readings, ECC as a launch gate, the node is a variable, re-validate only what changed); [specific ROCm/MI355X] for the exact commands, thresholds, the amdgpu 6.16.13 `HSA_ENABLE_SDMA=0` workaround and the ionic RDMA probe details.

## Source and conditions

Original recorded handoff: `node-preflight`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| sdma-hang-amdgpu-6.16.13 | weight load 83 s with HSA_ENABLE_SDMA=0 | 38 s on an amdgpu 6.14.14 node with SDMA on; hang without the env |
| debug-agent-abort | rocm-dbgapi fatal os_queue_packet_id aborted a prefill scheduler |  |
| e1b-foreign-loop | launched into a gap of a foreign 8-GPU loop; killed |  |
| unfailable-health-test | rocm-smi --showproductname used to call a node healthy while allocation hung |  |
| tmpdir-on-nfs | torch.fill_ and Mooncake probe faulted while allocation and RDMA registration succeeded |  |
| redundant-preflight | ~45 min | R05 end-to-end pass 1.5 h earlier on same nodes/GPUs/NIC map |
| repo-preflight-hostlib | run1 all transfer_failed (empty dev); run2 GPU2 45.99, GPU3 45.70 GB/s; pinned probe (one HCA, ionic_4, for all GPUs) gpu2 29.9/28.9, gpu3 27.9/30.0, gpu4 40.4/41.3, gpu5 40.3/41.2 GB/s |  |

## Procedure

Knobs and gates actually used (all in `items/command`):

| Check | Command (ROCm example) | Pass rule used on GLM-5.2 |
|---|---|---|
| Access | `ssh -o BatchMode=yes -o ConnectTimeout=10 <node> true` | answers |
| Docker + docker root | `docker info`; `findmnt <docker-root>`; `systemctl is-active docker` | daemon up, docker root mounted (a rebooted node had docker failed and its nvme docker root unmounted) |
| GPU idle | `rocm-smi --showmeminfo vram` (NOT `--showmemuse`, which is activity %) | every GPU < 400 MiB used, on two consecutive checks 60 s apart (idle baseline ~283-284 MiB/GPU) |
| Generic idle (repo tool) | `check_nodes.sh` | VRAM% <= `GPU_IDLE_VRAM_PCT=2` and GPU% <= `GPU_IDLE_UTIL_PCT=5` per GPU; flags existing prefill/decode/router/etcd containers |
| Foreign load | `docker ps -a`; `rocm-smi --showpids`; `ss -ltn` on your fixed ports | no foreign GPU containers, 0 KFD processes, none of your ports taken |
| HBM ECC | `amd-smi metric --ecc` | 0 correctable and 0 deferred on every GPU, before the round (and after it, if a score looks low) |
| Driver / kernel | `rocm-smi --showdriverversion`; `uname -r` | record per node; amdgpu 6.16.13 nodes need `HSA_ENABLE_SDMA=0` and the ROCm debug agent off (harness knob `DEBUG_AGENT=0`, i.e. no `HSA_TOOLS_LIB=librocm-debug-agent.so.2` / `HSA_ENABLE_DEBUG=1`) in every engine container; label those runs |
| Disk | `df -h <docker-root> <run-dir>` | ~120 GB free on the docker root before an image load (the 66.3 GB image); node-local run dir writable |
| Image | `docker image inspect --format '{{.Id}}' ${IMAGE}`; marker greps in a `--rm --network none` CPU container | expected id per node; every patch marker found in the container on that node |
| JIT caches | count compiled `.so` and lock files in the per-node cache key | the count seen on a known-good warm cache (16 / 14 in this campaign), 0 aiter lock files |
| Real health | allocation + a kernel + a byte-verified transfer | passes; `rocm-smi --showproductname` alone is not a health test |
| RDMA per rail | `preflight.sh` with `HOST_RDMA_LIB` exported, then a pinned-NIC probe per rail | every matched rail byte-verified both directions (see `rdma-preflight-tools`) |

The table is a minimum bar, not a ritual: adapt the commands to your hardware, skip what does not apply, and do not
spend time polishing the checklist itself. The hard lines are the safety/correctness ones: never touch another user's
containers or files without approval, and do not compare a run on a faulty or different-class node as if it were a result.

Procedure (suggested order):

0. When the preflight question is itself costly (a node that misbehaves, a slow probe, a node-class difference), do
   the cheap analysis in `## Open directions` first (logs, ECC counters, driver record, code path of the crash site)
   and run a GPU probe only if it can tell named hypotheses apart.
1. Decide whether a preflight is needed at all: if an end-to-end run of the real engine passed on the same nodes,
   GPUs and NIC map within the last hours and the only change is unrelated to the node/fabric (e.g. a thin image
   layer over a few source files), skip the slow probes and re-validate only what changed.
2. Fast checks on every node: access, docker + docker root mount, disk, driver/kernel record.
3. Foreign-load census: containers, KFD PIDs, port listeners. Never stop or remove another user's container on your
   own; that needs the owner's or your lead's approval (here: foreign containers were only `docker stop`ped, never
   removed, and only after approval). If the node is occupied, move to another node.
4. ECC gate on every GPU. Non-zero uncorrectable/deferred, or a large or growing correctable count -> exclude the node
   (request a new allocation excluding it) and mark any earlier run on that GPU suspect. A small static correctable
   count is a calibration question (no safe threshold was measured): record it and re-read after an outlier score;
   GLM-5.2 practice was the conservative 0/0.
5. GPU-idle gate: two VRAM readings 60 s apart, all GPUs < 400 MiB. After your own teardown of a large pinned host
   pool, expect a long drain (see `vram-teardown`); do not judge a launch "hung" inside its normal bring-up time.
6. Image id + in-container marker check on each node; JIT cache counts and stale locks.
7. Driver-specific env (e.g. `HSA_ENABLE_SDMA=0` on amdgpu 6.16.x) applied to all engine containers on that node
   class, and the node class written into the run label.
8. Health test that can fail: one container that allocates, runs a kernel and checks the result; RDMA byte-verified
   per rail (pinned NICs) between the prefill and decode nodes.
9. Launch. After the round, re-read ECC if the score is an outlier.

Decision rule (guidance): a failed gate is a strong reason to move to another node rather than launch there; if you
launch anyway, record the node state as the variable. A run on a node
that later shows ECC errors, or that ran under a different driver class / DMA mode, is not compared with runs on
other node classes.

## Applicability

A launch gate with no throughput claim, used in the GLM-5.2 PD campaign (2026-09 to 2026-10) on shared multi-tenant nodes with 8 x MI355X (gfx950) and 8 ionic 400 Gb/s RDMA NICs each, amdgpu 6.14.14 and 6.16.13 driver classes, SGLang v0.5.19, v0.5.21 and v0.5.22-based ROCm images and the Mooncake transfer engine. The admitted fix is the amdgpu 6.16.13 workaround: `HSA_ENABLE_SDMA=0` with the ROCm debug agent off (`DEBUG_AGENT=0`) let weight loading and the schedulers start, mechanism not established. The checklist and rules transfer to any model and accelerator; the commands, thresholds (400 MiB on two readings 60 s apart, ~120 GB free for a ~66 GB image) and the SDMA workaround are specific to MI355X, ROCm and that driver class.

## Watch out

1. Enumeration is not health: `rocm-smi --showproductname` cannot fail, and allocation plus RDMA registration also passed on a setup whose first GPU kernel faulted. The health test must allocate, run a kernel, compare the result and byte-verify a transfer per rail.
2. One idle reading is not idle: a foreign loop with short gaps let a launch start on top of it, so gate on every GPU below 400 MiB on two readings 60 s apart with `rocm-smi --showmeminfo vram` (`--showmemuse` is memory activity %). After your own teardown of a large pinned host pool, VRAM release took 30-40 min and was non-monotonic; do not call a launch hung inside that window.
3. A degrading GPU can hide inside a plausible score: a run on a GPU with correctable and deferred HBM ECC errors was the lowest of its series (that the ECC state lowered it is an inference) before the next run died with a memory access fault whose reason line read `DRAM ECC failure / SRAM ECC failure`. Gate on 0 correctable and 0 deferred (`amd-smi metric --ecc`) on every GPU, re-read ECC after an outlier score and read the fault reason before debugging the engine; no safe non-zero threshold was measured.
4. The driver class is a variable: amdgpu 6.16.13 nodes hung in weight load until `HSA_ENABLE_SDMA=0`, which roughly doubled load time, and `DEBUG_AGENT=1` (`HSA_TOOLS_LIB=librocm-debug-agent.so.2`, `HSA_ENABLE_DEBUG=1`) aborted a scheduler with a rocm-dbgapi packet-id error. Label runs by node class and do not compare across classes; keep the debug agent for fault localisation and the SDMA workaround for the nodes that need it.
5. Same software, one bad node: run a solo leg with a wiped JIT cache and the identical run on another node, and move if only the node differs (the segfault node's root cause was never established).
6. Shared nodes change between rounds: foreign containers, foreign listeners on your ports, docker down or its root unmounted after a reboot, a full root disk, and read-only shared mounts on some nodes, so check every time. Never stop or remove another user's container without approval, and never delete outside your own directory.
7. The repo `preflight.sh` reads no config file: export `HOST_RDMA_LIB` or every GPU transfer fails with an empty `dev`. Its automatic HCA selection fails across isolated rails and its network test covers diagonal GPU pairs only, so pin NICs per rail.
8. Environment traps can mimic a broken node: `TMPDIR` on NFS made a pure `torch.fill_` fault (`Failed to unbundle code object`) until a tmpfs `TMPDIR` was used, and a derived service port inside the ephemeral range (32768-60999 here) collided with an outgoing connection (`Address already in use`). Keep fixed service ports below that range.

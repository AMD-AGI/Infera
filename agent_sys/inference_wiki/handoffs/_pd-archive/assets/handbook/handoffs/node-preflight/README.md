# Node preflight and health

## Purpose

What this node is: the readiness check run on every GPU node before a PD bring-up or a benchmark round, and the
health evidence that decides whether a bad number is a result or a broken machine. On GLM-5.2 (MI355X, SGLang +
Mooncake RDMA, shared cluster nodes) several runs were spoiled or put in doubt by node state: a run on a GPU that
later showed 13.2 M correctable HBM ECC errors was the lowest score of its series and was voided (whether the ECC
state caused the low score is not established); a foreign container that re-launched an 8-GPU job every few minutes let a launch start on top of it; a
driver-specific SDMA hang froze weight load; one node segfaulted every scheduler while an identical node served.

Bottleneck / architecture it applies to: none in particular. It is a gate in front of every measurement, on any
model, any PD shape, any accelerator. The specific checks (rocm-smi / amd-smi, ionic RDMA, amdgpu driver, aiter JIT
caches) are ROCm/MI355X examples; the list itself transfers.

Transferability: [agnostic] for the checklist and the rules (two idle readings, ECC as a launch gate, the node is a
variable, re-validate only what changed); [specific ROCm/MI355X] for the exact commands, thresholds, the amdgpu
6.16.13 `HSA_ENABLE_SDMA=0` workaround and the ionic RDMA probe details.

Takeaway for a new model: automate one readiness check and run it before every bring-up, because shared nodes change
under you between rounds. A useful check (1) proves the GPUs are idle with the VRAM metric twice, 60 s apart; (2) find
foreign containers, KFD processes and port listeners; (3) require 0 uncorrectable/deferred ECC on every GPU and treat a large or growing
correctable count as a stop (the conservative rule used here was 0 correctable; 85 ran once, 13.2 M preceded a crash; a
small static count: record it and re-read ECC after an outlier score);
(4) confirm docker, the docker root mount, disk space, the image id and the kernel caches; (5) record the driver /
kernel per node and apply (and label) driver-specific workarounds; (6) exercise allocation + a kernel + a
byte-verified RDMA transfer per rail, because enumeration-only checks cannot fail. Skip the slow probes when a
same-day end-to-end run on the same nodes already passed and only something unrelated changed.

## Tree position

- Parent handoff: `ops` - Operations: bring-up, images, nodes, hygiene.
- Ancestors: `root` (PD-disaggregated AgentX throughput tuning knowledge tree) -> `ops` -> `node-preflight`.
- Child handoffs: none (leaf).
- Sub-items covered inline: none defined in the tree; the checklist items below (GPU idle, foreign load, ECC,
  driver/SDMA, docker/disk/mounts, image + caches, health tests that can fail, RDMA per rail, when to skip) are
  written as subsections of `## Sub-items`.
- Cross-links (tree edges): `uses -> rdma-preflight-tools` (the per-rail byte-verified RDMA probe, pinned-NIC probe,
  rail-id-from-GID, full cross-rank matrix; written in the `tools` handoff).
- Related nodes (not tree edges, for navigation): `vram-teardown` (VRAM release lag after large pinned pools, the
  reason the idle gate waits), `image-provenance` (image id vs tag, per-node re-ID), `jit-cache-warmup` (JIT cache
  keys, aiter locks), `storage-host-limits` (full disks, read-only NFS mounts), `cluster-preemption` (hold jobs,
  burst preemption), `same-node-colocation` (ports / PIDs when both legs share a node), `measurement-discipline`
  (a node change is a variable).

## How to run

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

## Result

Method node: no throughput lever. The table records the incidents that produced each check (GLM-5.2, 2026-09-18 ..
2026-10-22). Run labels: x8d / x8d2 = a decode-expert8 capacity experiment and its rerun; e1b = a same-node v0.5.21
bring-up arm; R05 = a real-acceptance C40 round; r5 = a DCP4 PD round of a sister DCP campaign.

| Label | Date | What happened | Number | Reference | Delta | Status | Evidence |
|---|---|---|---|---|---|---|---|
| x8d (ECC) | 2026-10-13 | A2 died: `Memory access fault by GPU node-5 ... DRAM ECC failure / SRAM ECC failure` on both legs; `amd-smi metric --ecc`: GPU3 (a prefill GPU) UMC correctable 13,198,148, deferred 2, other GPUs 0 | x8d A1 = 20,230 tok/s/chip (lowest decode-expert8 number), flagged suspect | rerun x8d2 on another node: A1 22,511 / A2 23,591 | x8d A1 vs x8d2 A1 -10.1 % (computed; different node, so not attributable to ECC alone) | void | experiment |
| SDMA hang | 2026-10-21 | amdgpu 6.16.13 nodes: every sglang server hung after "Multi-thread loading shards 100%" (31 loader threads on one futex in `c10::hip::memcpy_and_sync`, GPU idle) | with `HSA_ENABLE_SDMA=0`: main model load 83 s | 38 s on an amdgpu 6.14.14 node with SDMA on | load works, +118 % load time (computed) | fixed (workaround; mechanism not established) | experiment |
| debug agent | 2026-10-22 | same 6.16.13 node class: `DEBUG_AGENT=1` -> `rocm-dbgapi: fatal error: os_queue_packet_id ...` aborted a prefill scheduler (r5 A1) | - | - | - | fixed (`DEBUG_AGENT=0`) | experiment |
| e1b (foreign loop) | 2026-10-10 | another user's container re-launched an 8-GPU bench with short gaps; a single idle reading hit a gap and e1b launched on top of it; the pipeline was killed | - | - | - | fixed (two-reading gate, < 400 MiB, 60 s apart) | experiment |
| wrong idle metric | 2026-10-10 | the leader read "VRAM 0 %" from `rocm-smi --showmemuse`, which reports memory activity %, not VRAM | - | - | - | fixed (`--showmeminfo vram`) | experiment |
| foreign port | 2026-10-10 | a foreign listener held the prefill port (and a foreign container used ~270 GB VRAM on all 8 GPUs) | - | - | - | fixed (port re-check before `up`; move the port base) | experiment |
| drain-pool node | 2026-10-12 | a newly granted node ran a foreign container that kept booting sglang servers on GPUs 0-5 in VRAM gaps; image load stopped, job cancelled, resubmitted excluding the node | - | - | - | info | experiment |
| rebooted node | 2026-10-19 | after a reboot: docker.service failed, docker root not mounted, 8 nvme unmounted, / 93 % full; an automatic waiter launched and failed at etcd | - | - | - | info (node not used) | experiment |
| segfault node | 2026-09-22 | one node segfaulted all four schedulers ~1 s into the event loop (`scheduler.py:1894`, native HIP stream-handle read); solo leg and wiped JIT cache still segfaulted; identical run on another node served; kernel, amdgpu, ROCm, rdma and image RootFS DiffIDs identical | 4/4 schedulers segfault | other node: serves | - | open (root cause not established; moved node) | experiment |
| unfailable health test | 2026-09-18 | `rocm-smi --showproductname` (enumeration) was used to call a node healthy while the real allocation hung; it was VRAM release still in flight after a teardown 2 min earlier (release took 33 and 40 min, non-monotonic) | - | - | - | fixed (VRAM gate before launch; no "hung" call inside the first 30 min) | experiment |
| TMPDIR on NFS | 2026-09-23 | a pure `torch.fill_` and the Mooncake probe faulted; allocation and RDMA registration had succeeded; workspace-scoped tmpfs TMPDIR fixed the fill and all 8 directed GPU RDMA transfers | - | - | - | fixed (mechanism open) | experiment |
| redundant preflight | 2026-09-18 | preflight re-run although R05 had passed 1.5 h earlier on the same nodes / GPUs / pinned NIC map with 0 Mooncake failures; only delta was a thin image layer | ~45 min spent; 2 "failures" were probe-invocation artifacts | - | - | info (stood down) | experiment |
| repo preflight run1/run2 | 2026-09-18 | `preflight.sh` without `HOST_RDMA_LIB`: every per-GPU transfer `transfer_failed` with empty `dev`; with it: GPU2 45.99 GB/s, GPU3 45.70 GB/s verified, GPU4 failed (auto HCA selection across isolated rails) | pinned probe: gpu2 29.9/28.9, gpu3 27.9/30.0, gpu4 40.4/41.3, gpu5 40.3/41.2 GB/s (both directions) | - | - | fixed (export `HOST_RDMA_LIB`, pin NICs; the pinned probe pinned one HCA, ionic_4, for all four GPUs - per-HCA coverage of the run's map rested on sysfs GID checks and an earlier task's per-HCA pin runs) | experiment |
| repo tools | 2026-09-23 | `check_nodes.sh` (ssh, docker, idle GPUs, leftover containers), `preflight.sh` (`python3 -m infera.tools.preflight --network --mooncake`, >= 2 nodes), `wait_healthy.py` (inspect + container log on failure), smoke / long-context / gsm8k evals | - | - | - | info | code-read |

Noise band / replicates: not applicable (method). The only throughput numbers here (x8d 20,230 vs x8d2 22,511 /
23,591) are single runs on different nodes; node-to-node spread for identical configs was not measured in that
session, so the -10.1 % is not an estimate of the ECC effect.

## Environment

See `items/env/environment.md`. In short: 8x AMD MI355X (gfx950) nodes, 8 ionic 400 Gb/s RDMA NICs per node (one
per GPU), shared multi-tenant cluster nodes; amdgpu 6.14.14 (kernel 6.8.0-107-generic) and amdgpu 6.16.13
(kernel 6.8.12-<vendor>, Ubuntu 24.04.5) node classes; ${IMAGE} = SGLang v0.5.19 / v0.5.21 / v0.5.22-based ROCm
images + local patches (ROCm 7.2.0 for v0.5.21); Mooncake transfer engine for KV; tools rocm-smi, amd-smi, docker,
ss, the repo's `check_nodes.sh` / `preflight.sh` (`infera.tools.preflight`).

## Watch out

- Enumeration is not health. `rocm-smi --showproductname` cannot fail; allocation + RDMA registration also succeeded
  on a setup whose first kernel faulted. A health test must allocate, run a kernel and byte-verify a transfer.
- One idle reading is not idle: foreign loops have short gaps. Two readings, 60 s apart, with the VRAM metric.
  `rocm-smi --showmemuse` is memory activity %, not VRAM.
- A degrading GPU can hide inside a plausible score: the run on the faulty GPU was the lowest of its series and
  looked like a result (that the ECC state lowered it is an inference; the rerun was on another node). Gate on zero
  correctable/deferred ECC; re-check ECC after an outlier. The campaign itself was not
  consistent (a later checklist gated only on uncorrectable = 0); no safe non-zero threshold was measured.
- A "Memory access fault" (MAF) is not automatically a software bug: here it carried `DRAM ECC failure / SRAM ECC
  failure` in the reason line; read the reason and the ECC counters before debugging the engine.
- The node is a variable. Different driver class, DMA mode (`HSA_ENABLE_SDMA=0`) or debug agent state are a
  comparability break; one comparison in the sister DCP campaign changed node class, driver, debug agent, code sha
  and two knobs at once. Label runs by node class.
- `HSA_ENABLE_SDMA=0` is a workaround for amdgpu 6.16.13 only; its mechanism was not established and it doubled
  weight-load time. Do not carry it to nodes that do not need it without labelling.
- Same software, different node, different outcome (segfault node): do a solo-leg + cache-wipe + other-node
  differential and move on; the root cause stayed open (an untested discriminator was `--disable-overlap-schedule`).
- Shared nodes: foreign containers, foreign listeners on your ports, read-only shared filesystems on some nodes
  (write node-local), rebooted nodes with docker down. Never stop or remove someone else's container without
  approval; never delete outside your own directory.
- Do not over-preflight: a same-day end-to-end pass on the same nodes beats a probe re-validation (~45 min lost).
- The repo `preflight.sh` reads no config file: export `HOST_RDMA_LIB` or every GPU transfer fails with an empty
  `dev`; its auto HCA selection fails across isolated rails while pinned NICs pass. Its network test also covers
  only diagonal GPU pairs (see `rdma-preflight-tools`).
- TMPDIR on NFS made a pure `torch.fill_` fault (HIP "Failed to unbundle code object"); do not diagnose the node
  as broken from that - use a tmpfs TMPDIR.
- Open: the segfault node's root cause; the SDMA hang and the rocm-dbgapi packet-id abort mechanisms; the
  NFS/COMGR mechanism behind the TMPDIR fault.

## Open directions

GLM-5.2 results here are priors, not rules.

- Not tried / not isolated: the segfault node's root cause (candidates never tested: residual KFD state from a killed
  tenant, a co-tenant container, the k8s/flannel stack; next discriminator `--disable-overlap-schedule`, untested);
  the SDMA hang and rocm-dbgapi packet-id abort mechanisms; the NFS TMPDIR fault mechanism; the effect of ECC on the
  score (x8d -10.1 % is a cross-node single-run pair, status void); node-to-node spread for identical configs (never
  measured); a safe non-zero correctable-ECC threshold (85 was used once, 13.2 M crashed; nothing in between).
- Could flip on other hardware/model (inference): the 400 MiB / 60 s idle gate, the ~120 GB disk rule and the
  `HSA_ENABLE_SDMA=0` workaround are tied to MI355X, a 66.3 GB image and amdgpu 6.16.13; a newer driver may not hang
  (then SDMA=0 only costs load time, 83 s vs 38 s here); on exclusive nodes the foreign-load census matters less.
- If preflight keeps failing on a node class: change the node rather than the engine (structural option: move to
  another allocation / node class, see `cluster-preemption`, `storage-host-limits`); for rail-level doubts use the
  full cross-rank matrix in `rdma-preflight-tools`; for slow relaunches see `vram-teardown`.
- Cheap analysis before a GPU probe on a new model/node:
  - Read the crash site with LSP/serena: on GLM-5.2 the segfault landed in `Scheduler.run_event_loop`
    (scheduler.py, overlap-schedule stream-alias redraw reading `schedule_stream.cuda_stream`); a load hang was 31
    threads on a futex in `c10::hip::memcpy_and_sync` (read from a stack dump, no GPU run needed).
  - Read the MAF reason line and `amd-smi metric --ecc` before debugging the engine; a `DRAM/SRAM ECC failure`
    reason makes an engine experiment unnecessary.
  - Search upstream before probing: no GLM-5.2 issue/PR was recorded for these node faults; suggested searches are
    driver/ROCm issues for SDMA hangs on the driver version you have and ROCm release notes for the debug agent
    (`gh search issues` in the ROCm repos). A matching known issue with a fix version decides it without a run.
  - Diff per-node records (kernel, amdgpu, ROCm, rdma, image DiffIDs) first; if they are identical, the solo-leg +
    cache-wipe + other-node differential is the decisive experiment, as on GLM-5.2.

## Sub-items

### GPU idle: two readings, VRAM metric
Gate used from 2026-10-10: all 8 GPUs < 400 MiB on two consecutive checks 60 s apart (idle baseline ~283-284 MiB per
GPU). The repo's `check_nodes.sh` uses VRAM% <= 2 and GPU% <= 5 from the `rocm-smi` summary table. After a large
HiCache round, VRAM held 128-251 GiB with no KFD process and took 10-30 min to drain (release lag: `vram-teardown`); a KFD-PID gate
alone is therefore not enough, and a launch 2 min after a teardown stalled.

### Foreign load and ports
Seen: an 8-GPU bench re-launched every few minutes; a "drain pool" container booting sglang servers in VRAM gaps; a
foreign listener on the prefill port with ~270 GB VRAM used on all GPUs; foreign containers sitting on nodes with
`sleep infinity`. Census: `docker ps -a`, `rocm-smi --showpids`, `ss -ltn` for each fixed port. The fixed ports
used: etcd 24501/24502, router 28100, engines 29101 (prefill) / 29357 (decode), bootstrap 28198, kv-events 25657,
snapshot 28901 - all below the ephemeral range (32768-60999), because a second leg's derived ports once landed in
the first leg's ephemeral range (`Address already in use`). When a foreign listener held the prefill port, the fix
was to move the engine port base (the derived blocks move with it) and re-run the dry run.
On preemptible burst nodes the user had authorized stopping foreign non-system processes that blocked our GPUs; this
was done as `docker stop` (never `rm`) of the foreign containers; after the stop the node read 0 containers, 0 KFD, ~284 MiB VRAM per GPU. Outside
such an explicit instruction, move to another node instead.

### HBM ECC
`amd-smi metric --ecc | grep -iE "GPU|correctable|deferred"`. Require 0 correctable and 0 deferred on every GPU.
x8d: GPU3 13,198,148 correctable + 2 deferred -> MAF with DRAM/SRAM ECC reason on both legs; node released and the
new hold excluded it (that hold then had 4 launch-failure restarts before it landed on a clean node).
Practice was not uniform: the later burst-node prep checklist recorded "ECC uncorrectable 0" as the gate, and one
node with GPU0 correctable ECC 85 (others 0, uncorrectable 0) was used for a round (the job was cancelled
externally after 36 min, before a result). No threshold between 85 and 13.2 M was established; the conservative rule is 0/0.

### Driver class: SDMA hang and debug agent
amdgpu 6.16.13 nodes (kernel 6.8.12-<vendor>): weight load hung in `memcpy_and_sync` (excluded by experiment:
checkpoint sha, cpuset, `SAFETENSORS_FAST_GPU=1`, `enable_multithread_load=false`, loader-like copy tests);
`HSA_ENABLE_SDMA=0` (blit-kernel copies) on both PD legs fixed it. On the same class `DEBUG_AGENT=1`
(`HSA_TOOLS_LIB=librocm-debug-agent.so.2`, `HSA_ENABLE_DEBUG=1`) aborted a prefill scheduler in 2 of 2 perf runs
(`rocm-dbgapi: fatal error: os_queue_packet_id ... is not within [...] in queue_1`); why the packet id was out of
range is not established. Perf runs use `DEBUG_AGENT=0`; keep the agent for fault localisation only (it named the
faulting kernels in earlier MAF hunts). The amdgpu 6.14.14 node ran SDMA on and `DEBUG_AGENT=1`. Results
across the two classes were declared not comparable.

### Docker, mounts, disk
A rebooted node: docker.service failed, containerd activating, docker root not mounted, / 93 % full -> not ready.
Image transfer pre-check: ~120 GB free on the docker root (66.3 GB image). Some nodes mount the shared filesystem
read-only: route all node writes (server logs, caches, tmpfs points, client output) to a node-local root.

### Image and caches
Stream the verified image node-to-node (`docker save | ssh | docker load` with `set -o pipefail`, no tar on shared
storage), confirm the image id on each node, and grep patch markers inside a `--rm` CPU-only container on EACH node
(not inferred from id equality). Check JIT cache `.so` counts and stale aiter locks per cache key (`jit-cache-warmup`).
If `rocm-smi` says "No AMD GPUs specified", the job holds no GPU cgroup.

### Health tests that can fail
Enumeration (`--showproductname`) cannot fail. Allocation and RDMA registration succeeded while the first GPU kernel
faulted (TMPDIR on NFS). Use allocate + kernel + compare, and a byte-verified RDMA write per rail.

### RDMA per rail (link)
Run the repo network + Mooncake preflight with `HOST_RDMA_LIB` exported, then a pinned-NIC probe per rail, both
directions, byte-verified, between the prefill and decode nodes (recommended; the 2026-09-18 probe pinned only one
HCA for all GPUs and relied on earlier per-HCA pin runs for the rest of the map); full method, numbers and the cross-rank matrix are in
`rdma-preflight-tools`.

### Same-node segfault differential
Solo leg on the bad node (co-location exonerated), wiped JIT cache (cache exonerated), identical solo leg on another
node (serves) -> node state is the variable; moved the deliverable with approval. The crash site reading ("a segfault
at a bare `.cuda_stream` read is the signature of an already-corrupted HIP context") is an inference.

### When not to preflight
R05 passed 1.5 h earlier on the same nodes, GPUs 2-5 and pinned NIC map with 0 Mooncake failures; the round only
added a thin image layer. The ordered preflight cost ~45 min and produced two probe-invocation artifacts. Re-validate
only what changed.

## Sources

- pack-up v0521-prefill-kv-bottleneck (2026-10-14), notes "x8d: a hardware fault", REPRODUCE section 1.
- pack-up v0521-runshare-highconc (2026-10-14), REPRODUCE section 2; offloaderv2-burst pack-up ledger poll 2026-10-13.
- pack-up dcp4-pd (2026-10-22), notes sections 1 and 6, REPRODUCE section 0, environment "Hardware".
- pack-up samenode-v0521 (2026-10-10), notes section B, REPRODUCE section 0, poll log.
- pack-up 1p1d-v0521 (2026-10-12), harness RUNBOOK (pre-checks, foreign listener, read-only NFS root).
- pack-up samenode-p4d4 C40 (2026-09-22), README "the result node", HIP IPC limits analysis.
- pack-up c40-realacc (2026-09-18), notes section 5, working process "Preflight".
- pack-up p8d8 agentx-sweep (2026-09-20), notes section 3, image transfer analysis.
- pack-up expert8-pd (2026-09-24), notes "Shared NFS temporary directory".
- v0.5.21 debug ledger polls 2026-10-12, 2026-10-15, 2026-10-19.
- repo bench tools: check_nodes.sh, preflight.sh, tools/wait_healthy.py, eval/smoke.py, eval/long_context.sh.

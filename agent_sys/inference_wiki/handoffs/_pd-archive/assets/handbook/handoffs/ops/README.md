# Operations: bring-up, images, nodes, hygiene

## Purpose

What this node is: the overview of the operations branch of the PD-AgentX tuning tree. It collects everything that is
not a throughput lever but decided whether a throughput experiment produced a valid number at all: moving to a new
engine version, putting both PD legs on one node, knowing which image and which patches actually ran, JIT caches and
bring-up time, node health, GPU memory release after teardown, cluster allocation and preemption, disks and quotas,
shell/harness traps, and not damaging other people's work on shared hosts.

Applies to: any PD-disaggregated deployment benchmarked with long closed-loop runs on shared, scheduler-allocated
GPU nodes. The GLM-5.2 numbers are from MI355X + ROCm + SGLang + Mooncake; the rules are not.

Transferability: **[platform specific, rules agnostic]**. Thresholds, durations, QoS behaviour, driver versions and
file names are specific to the GLM-5.2 campaign platform; the rules (gate on the measured resource, pin identities,
budget time per round, scope every destructive action to what you own) carry over unchanged.

Takeaway for a new model (one paragraph): on GLM-5.2 infrastructure cost more wall time than the experiments it
served. Counted losses: 26 of 34 rounds of one burst campaign lost to preemption; a full node disk took a decode node
out for ~4 days; the engine upgrade needed 27 rounds and 0 of the first 5 full-target rounds passed; one silently
rebuilt image tag cost a ~4x decode ITL regression (second-hand); single shell traps cost ~30 min each. Before the
first tuning run on a new model, set up: (1) a node preflight that gates on per-GPU VRAM with two readings, ECC,
foreign containers, disk and the per-rail RDMA probe; (2) an image identity record (in-image commits + image ID per
node) and a patch delivery path that is checkable (mounted files diffed against the image, or a read-only overlay);
(3) per-image/per-role seeded JIT caches; (4) a run wrapper whose stop is verified by observation and whose next
launch waits for VRAM drain; (5) node-local output with a disk gate; (6) owner-tagged containers and literal-path
deletes only. Budget a round (bring-up + A1 + A2 + drain) at ~3.5 h on a GLM-scale 1P1D stack.

## Tree position

- Parent handoff: `root` - PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X,
  SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs (each has its own handoff; this README only summarizes and orders them):
  - `version-migration` - Engine version migration: relax, then step back.
  - `same-node-colocation` - Same-node P and D containers: PID, port and IPC collisions (its own child:
    `samenode-pid-collision`).
  - `image-provenance` - Image provenance: in-image commits, not tags.
  - `runtime-patch-delivery` - Delivering engine patches: runtime mounts, overlays, kit hooks.
  - `jit-cache-warmup` - JIT caches, graph capture time and warm-up hangs.
  - `node-preflight` - Node preflight and health.
  - `cluster-preemption` - Cluster allocation and preemption.
  - `storage-host-limits` - Disks, quotas and login-host limits.
  - `shell-harness-traps` - Shell and harness traps.
- Sub-items covered inline (section "Sub-items" below):
  - `vram-teardown` - Teardown: VRAM release lag and GPU-idle gates.
  - `shared-host-safety` - Shared-host safety: never touch others' work.
- Cross-links (edges from tree.final.json): none on this node. Related nodes for navigation (not tree edges):
  `run-automation` and `run-supervision` (tools: run wrapper, queue, guards), `live-config-verification`
  (did the knob reach the process), `warm-stack-protocol` (fresh vs warm runs), `campaign-process` (agent-team ops).

## How to run

There is no single knob here. Use the branch as setup guidance before the first tuning run, then as gates around
every round. The gates are a minimum bar that protects the validity of a number and other people's work; polishing
trivia beyond them is a waste of time and tokens. Pick the steps your platform actually needs.

Before a costly ops change (a new gate, a harness rewrite, a GPU reset, a long drain wait you want to shorten), do the
cheap analysis in "Open directions" first: read the gate/stop code, the cited logs and the rocm-smi/dmesg/process
state, and run a GPU experiment only when it separates named hypotheses. `items/command` holds the branch-level diagnostics (subcommands `preflight`, `vram-gate`,
`teardown-timing`, `census`, `owner-rm`, `round-budget`); each child handoff has its own detailed `items/command`.

Decision guide - which child applies when, in this order:

| step | when | child / sub-item | what to do | measured effect on GLM-5.2 (see Result) |
|---|---|---|---|---|
| 1 | every node, before every launch | `node-preflight` + `shared-host-safety` | ssh, docker, disk, driver class, foreign containers / KFD PIDs / ports, HBM ECC 0/0, VRAM idle on two readings 60 s apart, a health test that allocates + runs a kernel + byte-verifies, per-rail RDMA probe | an ECC-degraded GPU produced the lowest run of its series (x8d 20,230, void) before it crashed with a MAF |
| 2 | every relaunch on the same GPUs | `vram-teardown` (inline) | wait until every GPU is back at the idle floor (~284 MiB), two consecutive readings; ceiling not timer | release took 10-40 min in our runs (10-65 min second-hand, teammate) after large pinned HiCache pools; a relaunch 2 min into release jammed and was misdiagnosed as a driver wedge |
| 3 | first image, every image change | `image-provenance` | record in-image sglang/aiter/transfer-engine commits and image ID per node; compare RootFS DiffIDs; have the launcher flag an unexpected image ID | a silently rebuilt tag: decode ITL p50 43.00-46.51 ms vs 9.9-11.8 ms known-good (second-hand) |
| 4 | any engine patch | `runtime-patch-delivery` | bind-mount single files diffed as additive against the exact image file, or a read-only whole-tree overlay (never both on the same file); idempotent loud appliers; verify per rank in the running container | a thin layer took seconds vs a 40-60 min rebuild; single-file mounts over a branch overlay silently revert branch code |
| 5 | every bring-up | `jit-cache-warmup` | key aiter/Triton caches by image ID and role/GPU slot, seed with `cp -an` from a verified complete cache, TMPDIR on tmpfs | re-seeded cache: PD warm-up 61 s vs > 30 min timeout; cold ~45 min vs warm ~15 min bring-up |
| 6 | only if both legs share a node | `same-node-colocation` | make every per-instance identity disjoint: port blocks (stride 256), fixed ports < 30000, PIDs (decode PID offset 30000), identical IPC mode on both legs | decode first try 3/3 with the PID offset vs 0/4 without |
| 7 | before planning on a cluster | `cluster-preemption` | read PreemptMode / PreemptExemptTime / MaxWall; hold = `exec sleep infinity`; job-bound container guard; stop before MaxWall; health-check each engine after any preemption | 26 of 34 rounds lost on a QoS that cancels at 20 min (bring-up 25-35 min) |
| 8 | before the first long run | `storage-host-limits` | node-local output + compact copy-back; disk gate (< 92 %) and watcher (stop at 95 %); drivers detached on the compute node; validate result files before scoring | full decode-node disk: node unreachable ~4 days; a quota hit dropped NUL lines and made two scores unofficial |
| 9 | every harness/config edit | `shell-harness-traps` | assign JSON plainly after sourcing; know `:-` vs `-`; kill by PID, never `pkill -f`; freeze queued configs; judge completion by artifacts | single traps cost ~30 min each (llr16 self-kill, dcpx8 name reuse); a hard-coded duration halved a teammate's reported rate |
| 10 | when upgrading the engine | `version-migration` | E1 relaxed / E2 target pair; restore one hypothesis group at a time; no-model micro-repros with predicted arms; always-on diagnostics | 0 of 5 full-target rounds passed; relaxed e1c 168,389 vs v0.5.19 168,260 (+0.1 %) at C40 |

Procedure per round (the order the GLM-5.2 harness converged on; adapt it, it is guidance):
0. If the round exists to fix an ops problem (slow drain, failed bring-up, suspected bad node), first do the analysis
   step in "Open directions" and name the hypothesis the round should discriminate.
1. `preflight` on both nodes (child `node-preflight`); a FAIL on VRAM, ECC, foreign containers or disk means the
   number would not be valid or would hurt someone else's work, so fix or switch nodes before launching.
2. `vram-gate` on every node the round uses (both legs).
3. Up: prefill first, health, then decode (bring-up budget below); verify image ID and patch markers in the running
   containers.
4. Bench (A1; A2 only if the protocol needs it); supervise by progress counters, not by the driver's status line.
5. Stop by exact container name; verify 0 containers and VRAM draining; save logs; `vram-gate` before the next up.

Decision rule: a run is valid only if every gate passed and no interference was recorded (foreign process, preemption,
disk/quota event, unverified image or patch). Otherwise mark it void and rerun under a new name; do not re-score it.

Time budget (GLM-5.2 1P1D, measured, `X5-harness-bringup-timeouts-vram-gate`, `G06-bringup-drain-timing`): prefill
healthy ~14-15 min (450 GB HiCache registration), decode ~10-12 min later; each 3600 s AgentX bench ~80-85 min wall;
VRAM drain 10-35 min after a HiCache-450 stack. Plan ~3.5 h per A1+A2 round and queue rounds behind idle gates.

## Result

What the branch measured on GLM-5.2 (2026-09-18 .. 2026-10-28). These are costs and fixes, not throughput levers; the
throughput rows are only the cases where an ops defect changed a score. Evidence classes: experiment (our runs),
code-read, second-hand (a teammate's campaign), inference.

Children's headline results:

| child | status | evidence | headline | reference | date |
|---|---|---|---|---|---|
| `version-migration` | method | mixed | relaxed e1c 168,389 tok/s total (21,049/GPU) at C40; full target e2c PASS 164,194 (20,524/GPU) at C44 | v0.5.19 168,260 (21,032/GPU) at C40, other node; +0.1 %, single runs, not like-for-like | 2026-10-10 |
| `same-node-colocation` | fixed | mixed | DECODE_PID_OFFSET=30000: decode first try 3/3, error 201 = 0, KV fail = 0 over full AgentX runs; port stride 256 | default IPC + private PID: decode 0/4 | 2026-10-10 |
| `image-provenance` | info | mixed | tag drift: decode ITL p50 43.00 / 46.09 / 46.51 ms at C32 / C48 / C64 (second-hand) | known-good image 9.9-11.8 ms | before 2026-09-18 |
| `runtime-patch-delivery` | method | mixed | no throughput headline; kit hooks I07 required by llr37 (the best stack, mean of 3 = 48,204 tok/s/chip); thin layer in seconds | full rebuild 40-60 min | 2026-10-24..28 |
| `jit-cache-warmup` | info | experiment | PD warm-up 61 s after re-seeding a partial / locked aiter cache | > 30 min (asyncio.TimeoutError) | 2026-10-15 |
| `node-preflight` | method | mixed | x8d 20,230 on a GPU with 13,198,148 correctable ECC (void); amdgpu 6.16.13 weight-load hang fixed by HSA_ENABLE_SDMA=0 (83 s) | rerun x8d2 on another node A1 22,511; 38 s on an amdgpu 6.14.14 node | 2026-10-13 / 2026-10-21 |
| `cluster-preemption` | info | mixed | 26 of 34 rounds lost; 0 benches on the partition with PreemptExemptTime=1200 | 34 rounds started | 2026-10-16..19 |
| `storage-host-limits` | info | mixed | decode-node disk full: node unreachable ~4 days; NUL-line record loss: ofg4h4 A1 16,905 / A2 17,693 UNOFFICIAL | official reruns ofg4h5 A1 18,192 / A2 18,535 | 2026-10-15..19 |
| `shell-harness-traps` | info | mixed | llr16 stop self-kill (`pkill -f` matched its own shell) ~30 min lost; teammate duration window 15.7k shown vs 30,800 (second-hand) | n/a | 2026-09-18..10-27 |

Inline sub-item results (details in "Sub-items"):

| label | value | reference | date | status | evidence |
|---|---|---|---|---|---|
| VRAM release, P4D4 prefill after stop | ~266 GB still held ~90 s after stop | idle ~298 MB | 2026-09-19 | info | experiment |
| VRAM release, P8D8 (prefill host pool ~1.7 TB) | 33 min, then 40 min | n/a | 2026-09-19 | kept (gate) | experiment |
| VRAM drain after HiCache-450 stack | 20-35 min; 28-35 min | < 5 min after a 154 GB pool | 2026-10-10..12 | info | experiment |
| teardown after a crashed HiCache-450 stack | ~14-30 min; rocminfo hung, new python in D state (flush_workqueue) | rocm-smi (sysfs) still worked | 2026-10-10 | info | experiment |
| teammate: release after HiCache prefill stop | 29 min 44 s (one sample); ~35 min; decode-only stop ~100 s | n/a | 2026-09-23 | info | second-hand |
| teammate: reclaim with HiCache 250-500 GB/rank | 10-65 min; new engine on other GPUs of the node stalled in D state until reclaim finished | < 1 min without HiCache | 2026-10-21 | open | second-hand |
| KFD-PID idle gate | never passes on a node with a monitoring agent holding a KFD handle | VRAM gate < 1 GiB | 2026-10-15 | fixed | experiment |
| idle VRAM baseline | 297,766,912 B (~284 MiB) per MI355X | gate threshold < 400 MiB | 2026-09-22 | info | experiment |
| harness gate on q1 | passed at max = 283 MiB; prefill healthy 15 min, decode +12 min, A1-A4 80-83 min each | n/a | 2026-10-13 | info | code-read + experiment |
| stop of a colleague's 23 h warm decode container (user-authorized) | stopped; the HOLD arrived after the stop completed; not restarted | n/a | 2026-09-18 | info | experiment |
| vendored stop with a generic prefix | could stop unrelated containers; scoped to exact task names | n/a | 2026-09-23 | fixed | code-read |
| foreign containers on nodes we held exclusively (teammate) | 8 GPUs at 263-288 GB VRAM; small-allocation GPU check passed anyway | n/a | 2026-10-21 | info | second-hand |
| shared-node interference (teammate) | points voided by other tenants, an external SIGTERM to decode schedulers, node-level cleanup killing all containers | n/a | 2026-10-20..27 | info | second-hand |
| audited shared-storage cleanup | 938.9 GB -> 189 GB (-79.9 %) | user-approved | 2026-10-27 | info | experiment |
| root-owned leftovers via a narrowly mounted container | 32 targets emptied, 0 Permission denied | n/a | 2026-10-20 | info | experiment |

Noise band and replicates: not applicable to most rows (they are durations, counts and incidents, mostly single
observations). The few throughput rows are single runs and several are on different nodes (x8d vs x8d2, e1c vs the
v0.5.19 reference); they show that an ops defect moved a score, not by how much exactly. All throughput numbers in
this campaign use simulated MTP acceptance (SGLANG_SIMULATE_ACC_LEN); they are not correctness results.

## Environment

See `items/env/environment.md`. In short: nodes with 8x AMD Instinct MI355X, 8 ionic 400 Gb/s RDMA NICs (one rail per
GPU), two driver classes (amdgpu 6.14.14 / kernel 6.8.0 and amdgpu 6.16.13 / kernel 6.8.12), docker, Slurm-allocated
shared nodes on <cluster>, a shared NFS home with quotas and a node-local nvme. ${IMAGE}: SGLang v0.5.19-, v0.5.21-
and v0.5.22-based ROCm images + local patches (ROCm 7.2.0 in the v0.5.21 image), Mooncake transfer engine, aiter,
Triton 3.7.0.

## Watch out

- Container gone and host RAM back is not GPU memory back. After large pinned host pools VRAM release took 10-40 min
  in our runs (10-65 min in a teammate's, second-hand), non-monotonic (one GPU at a time, a plateau, then all at once); new KFD processes on the same node block meanwhile
  (even `rocminfo`). Do not call a node "wedged" during that window and do not GPU-reset it; gate and wait.
- Gate on VRAM, not on KFD PID count (a monitoring agent holds a KFD handle with 0 VRAM) and not on the stop
  script's return code (it printed "cleanup completed with errors" on clean stops).
- One idle reading can fall into the gap of a foreign looping job: require two readings >= 60 s apart.
- An "exclusively" allocated node can still carry someone else's containers; a small test allocation passes anyway.
  Read per-GPU used VRAM and `docker ps`, not only allocation success.
- Stopping another user's container is irreversible (warm state is lost). Ask first, capture evidence first, stop
  (never remove), and report what actually happened.
- Never write a recursive delete whose target is a variable; delete named paths inside your own directory only, after
  a dry run. Cleanup of shared storage is audit-first and the owner's decision.
- Every ops incident that touches a run voids that run. Re-scoring a damaged result (lost records, partial window)
  gives an unofficial number that is not comparable; rerun.
- Mechanisms not established: why VRAM reclaim scales with pinned host memory (hypothesis: driver-side unregistration
  of USERPTR host memory; a GTT smoke freed 150 GB in 0.5 s); the source of the external SIGTERM in the teammate's
  campaign; why one node killed every job after containers outlived a job.
- Second-hand: a teammate notes that a public CI harness waits at most 15 min for AMD GPU memory to drop below 10 %
  and that an ATOM PD stack holding its DRAM pool in a separate transfer-store client process released in seconds.
  Not tested here.

## Open directions

GLM-5.2 ops numbers are priors for one platform, not rules. Not tried or not isolated here:
- Why VRAM reclaim lags (status open, `G04`, `G17`, `X1-r003`): only a correlation with pinned host-pool size (154 GB
  < 5 min vs 450 GB 20-35 min); the USERPTR-unregistration hypothesis is untested; driver-class dependence (amdgpu
  6.14.14 vs 6.16.13) was not measured; no no-HiCache drain was measured by us.
- The page -1 memory access fault that left a GPU busy until `rocm-smi --gpureset` (`G12`, open, once in ~19
  instance-hours); the source of the external SIGTERM (`G17-shared-node-interference`, needs root).
- A separate transfer-store process for the host pool (ATOM PD, second-hand, "released in seconds") was not tried.
Conditions that could flip the conclusions (inference): no large pinned host pool (HiCache off or small), a different
driver/kernel, a dedicated non-preemptible allocation, or a short bring-up all shrink the ~3.5 h round budget and
make the drain/preemption gates cheap; the gates still cost little and are worth keeping.
If ops cost dominates the campaign, consider structurally: HiCache off or smaller for runs where the pool is not
under test (`hicache`), a shape that avoids same-node collisions (`shape-same-vs-cross-node`, `same-node-colocation`),
a partition whose PreemptExemptTime exceeds bring-up (`cluster-preemption`), and unattended guards
(`run-supervision`) instead of more manual gates.
Cheap analysis before spending GPU hours on an ops change:
- Read the gate/stop code first: harness `run.v3` `gpu_idle_gate`, the `wait_gpus_free` script, the teammate
  `wait_nodes_idle.py`, the vendored `stop.sh` (`stop_prefix`), the kit `engine/worker.sh` (LSP/serena or grep).
- Search upstream (inference: driver/ROCm and SGLang issues on slow VRAM release after pinned host memory); the only
  external pointer in the evidence is the InferenceX CI `wait_for_amd_gpu_clean` (15 min cap, second-hand).
- Read `rocm-smi --showmeminfo vram --json` over time, D-state threads (`kfd_process_wq`, ttm kworkers,
  `flush_workqueue`), `docker ps`, KFD PIDs, and the stop log. If VRAM drains in seconds with HiCache off, a
  pool-size sweep is the decisive experiment; if a foreign container or a full disk explains a failure, no
  experiment is needed.

## Mechanism (evidenced)

- VRAM release lag: measured repeatedly (rocm-smi `--showmeminfo vram`, cross-checked); the cause is not established.
  Correlation only: drain < 5 min after a 154 GB pool vs 20-35 min after a 450 GB pool (ours); without HiCache tens
  of seconds (< 1 min) in a teammate's runs (second-hand; we did not measure a no-HiCache drain). During reclaim, kfd_process_wq / ttm kworkers were seen in D state (teammate) and new
  python processes blocked in `flush_workqueue` inside KFD init (ours).
- Everything else in this branch is mechanism-level in the child handoffs (PID collision code paths, blocking ZMQ
  send, aiter PID-based lock, etc.); see each child's "Mechanism" section.

## Sub-items

### vram-teardown - Teardown: VRAM release lag and GPU-idle gates [specific ROCm]

What: after stopping a stack that pinned large host HiCache pools, GPU VRAM stays allocated with no KFD process for
tens of minutes, while containers are gone and host memory has returned. New GPU work on that node blocks until the
driver finishes. A relaunch into that window jams startup.

Observations (all experiment unless marked):
- P4D4, 2026-09-19: prefill GPUs sat at ~266 GB ~90 s after `stop.sh` before dropping to the ~298 MB baseline.
  P8D8 with a ~1.7 TB prefill host pool: 33 min, then 40 min; one GPU at a time, then a ~20 min plateau, then all at
  once (cross-checked with `--showmeminfo vram`). Relaunching 2 min into a release jammed startup with three GPUs
  near-empty; it was misdiagnosed as a driver wedge needing an admin reset; the node released all 8 GPUs on its own.
  N = 1 correlation: one GPU-fault run had been launched 1 min after a loaded decode leg.
- Same-node v0.5.21, 2026-10-10: after a HiCache-450 stack GPUs held ~250-270 GB with no KFD process for 20-35 min
  (after a 154 GB pool: < 5 min); new KFD opens blocked in D state (`flush_workqueue`); once it stayed stuck until the
  allocation boundary. After a crash: host `rocminfo` hung, aiter import blocked in its rocminfo subprocess, a repro
  container became unkillable, VRAM frozen at 146/273/269/9/147/147/147/2 GiB with no KFD PIDs, `rocm-smi` (sysfs)
  still worked; GPU work resumed after ~17 min. A dead decode's VRAM drained only when the prefill container exited
  (one observation).
- Harness era (2026-10-12..13): drain 28-35 min after HiCache 450 (10 min on another node); VRAM showed 49-95 %
  allocated after stop with no KFD process.
- 2026-10-15: on a node with a vendor GPU monitoring agent, a gate counting KFD PIDs never passed (the agent holds a
  KFD handle with 0 VRAM); replaced by a VRAM gate (< 1 GiB on every GPU). GPU0-3 kept 176-285 GB for minutes after a
  stop.
- Idle baseline: each MI355X settles at 297,766,912 B (~284 MiB) used; a first re-poll mid-release showed 41-185 GB.
- Second-hand (teammate): release 10-65 min on the prefill node with 250 GB pinned host pools, a few minutes on
  decode; 29 min 44 s in one sample, ~35 min at a gate, decode-only stops ~100 s; with HiCache 250-500 GB/rank a new
  engine on the other GPUs of the same node stalled in D state with no logs until reclaim finished (~9 min in one
  case); without HiCache tens of seconds. Once in ~19 prefill-instance hours a rank died with a memory access fault at
  page -1 while extending a long cached prefix, after which the GPU stayed busy with no process until
  `rocm-smi --gpureset -d <gpu>` (root cause open).

Knobs / gates that ran:

| gate | rule | where |
|---|---|---|
| `wait_gpus_free` (2026-09) | every GPU <= 1 % VRAM on every node; unreadable = not free; TIMEOUT_S, INTERVAL_S; exit 1 = do not launch | first sweep campaign |
| `gpu_idle_gate` (2026-10) | `rocm-smi --showmeminfo vram --json`, max over GPUs < 400 MiB on 2 consecutive checks 60 s apart, give up after 80 iterations | v0.5.21 harness `run.v3` |
| VRAM gate on agent nodes | < 1 GiB on every GPU (no KFD-PID count) | 2026-10-15 queue |
| teammate `wait_nodes_idle` | every GPU <= 2 % VRAM and <= 5 % util, fail-closed on missing data, never GPU-reset | teammate campaigns (second-hand) |
| debug only | `PP4_HICACHE=0` releases in seconds (teammate kit) | second-hand |

Harness timeouts that ran with this gate (v0.5.21 harness, code read): prefill health up to 180 x 20 s (~60 min),
then a 120 s decode settle, then decode health 120 x 15 s per attempt with up to 3 attempts; stop = `docker stop
--time 300` then `docker kill`, never `rm`. The 2026-09 rule was also: no "is it stuck" judgement in the first 30 min
of a launch. On the agent node (2026-10-15) the queue driver allowed up to 90 min for the drain.

Use `--showmeminfo vram`, not `--showmemuse` (the latter is what the first gate used; the later checklist in
`node-preflight` standardised on the VRAM byte count). Rule: gate every relaunch on the resource that matters (GPU VRAM
on every node of the round) with a ceiling, not a timer; host RAM, container absence, KFD PID count and the stop
script's rc are not evidence of release. Budget teardown proportional to pinned host memory, and disable HiCache for
correctness-only runs where the pool is not under test.

### shared-host-safety - Shared-host safety: never touch others' work [agnostic]

What: GPU nodes were shared, and even exclusively allocated nodes carried other people's containers or looping jobs.
Teardown scripts with generic prefixes, `docker rm`, and cleanup of shared storage can destroy someone else's work
irreversibly.

Observations:
- 2026-09-18 (experiment): with user authorization and an evidence snapshot first, a colleague's 23 h warm decode
  container was gracefully `docker stop`-ped; the leader's HOLD arrived after the stop completed. It was not removed
  and not restarted (a cold restart would re-grab 8 GPUs without recovering the warm state). The report recorded what
  happened, not what was planned.
- 2026-09-22 (experiment): during hardware prep all 8 GPUs of a node were held by another user's vLLM container
  (~285 GB/card); ownership was verified via `docker top` and it was stopped (not removed) with an owner report; a
  sleeping container holding 0 GPU memory was left. This predates the stricter rule; from 2026-10-10 foreign loops and
  unknown containers were not touched and the user was asked.
- 2026-10-12 (experiment): one node ran a foreign drain pool that kept booting sglang servers in VRAM gaps; another
  had a foreign listener on our prefill port. Rule since: `docker ps` for foreign GPU containers and `ss` for port
  conflicts before load/launch; idle gate needs two reads >= 60 s apart.
- 2026-09-23 (code-read): the vendored `stop.sh` contained a stop-by-prefix for a generic preflight prefix that could
  stop unrelated containers; it was scoped to the task's exact names, and every container name carries an owner tag.
- 2026-10-15 (experiment): releasing nodes mid-experiment = kill our driver PIDs by number, harness stop (often rc=1
  with 0 containers and 0 KFD left), `docker rm` of our own named exited containers, then release the allocation.
  Foreign GPU containers on burst nodes were only stopped, never removed, under user authorization.
- 2026-10-23 (experiment): `rm_old` removes our containers only if the name matches our prefixes AND the state is
  exited/created AND (for engine containers) the round's server logs already exist on shared storage; no `-v` (named
  cache volumes kept); dry mode; every decision printed. User-approved.
- 2026-10-20 / 10-27 (experiment): root-owned container output under our own cache dirs on a root-squashed NFS could
  be deleted neither by us nor by host root. A cleanup container (CPU-only, `--network none`, `--pull never`)
  bind-mounted ONLY the literal target dirs, with per-target checks (is a dir, not a symlink, not a mountpoint, path
  contains the owner tag), `find -xdev -mindepth 1 -delete`, dry run first, host `rmdir` of emptied dirs: 32 targets
  emptied, 0 Permission denied. The later audited cleanup took the shared work dir from 938.9 GB to 189 GB: read-only
  `find` audit, classification (regenerable caches / gzip-able raw data / owner's call), validated path lists,
  literal per-path commands. Largest items: 46 aiperf dataset mmap copies of 6.22 GB (~286 GB) and ~130
  `server_metrics_export.json` files (~190 GB; gzip -1 ~22x).
- Second-hand (teammate): twice, nodes Slurm gave exclusively to the job still ran a colleague's earlier containers at
  263-288 GB / 85-95 % VRAM per GPU and ~1.8 TB RAM; the prepare check did only a small allocation and passed.
  Handled with `docker stop` (logs kept). Their own preempted containers also outlived jobs (one decode 12.5 h)
  because Slurm kills steps, not containers. Separately, points were voided by other tenants on decode GPUs, an
  external root SIGTERM to decode schedulers (source not determinable without root), and a node-level cleanup that
  killed all containers; they added a per-point interference check and periodic patrols.

Rules (all from the incidents above; the deletion rules are the user's standing rules, evidence class inference/policy):
1. Prefix every container, file and directory you create with an owner tag; tear down by exact name only.
2. Before using a node: foreign containers, KFD PIDs -> container, per-GPU used VRAM over time, port listeners.
3. Never stop another user's container without explicit approval; capture evidence first; stop, never remove.
4. Remove only your own exited containers, after logs are saved, without `-v`; dry run first.
5. Never delete outside your own directory; never a recursive delete with a variable target; literal, checked paths
   only; when privileges are needed, give the deleting process visibility of nothing but those paths.
6. Record an interference check per measurement point and void points with overlap.

## Sources

- pack-up t2sweep-simacc (2026-09-20), notes §7, task spec "Settle the GPUs".
- pack-up p8d8 agentx-sweep (2026-09-20), notes §3, REPRODUCE §4, `wait_gpus_free` script.
- pack-up 1p1d-samerail c32-c40 (2026-09-18), spec NOTICE and poll log.
- pack-up samenode-p4d4 c40 (2026-09-22), hardware prep §1-2.
- pack-up samenode-v0521 c44 (2026-10-10), working process R003 / R017, poll log, REPRODUCE §0.
- pack-up v0521-1p1d c44 (2026-10-12), notes §3.
- pack-ups v0521-cap-c44c48 (2026-10-13), HANDOFF §6, decode kvcache report, poll 2026-10-12; v0521-hicache-sensitivity
  (2026-10-14) notes §2.
- pack-ups v0521-prefill-kv-bottleneck, v0521-runshare-highconc, v0521-prefill-mem-hicache-policy (2026-10-14).
- pack-up v0521-prefill-complete (2026-10-14), harness research (d) wall time and VRAM gating; harness `run.v3`
  `gpu_idle_gate`.
- pack-ups v0521-offloaderv2 and v0521-offloaderv2-highconc (2026-10-15), incidents / driver issues.
- pack-up expert8-pd (2026-09-24), plan and patches README.
- pack-up ppda-pp4-dpa4-kf (2026-10-23), REPRODUCE and `rm_old` script.
- pack-up llrepro-c104-conc (2026-10-27), NFS cleanup REPORT.
- pack-up llrepro-pp4-dpa4 (2026-10-24), teammate kit README notes and worker script.
- campaign poll ledger, entries 2026-10-20 03:1xZ / 04:2xZ, 2026-10-27.
- teammate campaign notes (second-hand): 1p1d c80 packup REPRODUCE §3, router capacity B4 gate, mix-v0522
  correctness, 2p1d-v0522, InferenceX publish plan §5.5, prefill-car, prefill-opt, 2p1d v0521 and decode-balance
  status logs.
- child handoffs listed in "Tree position" (headline numbers are copied from their summary.json).

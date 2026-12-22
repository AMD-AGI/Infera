# Operations: bring-up, images, nodes, hygiene

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the overview of the operations branch of the PD-AgentX tuning tree. It collects everything that is not a throughput lever but decided whether a throughput experiment produced a valid number at all: moving to a new engine version, putting both PD legs on one node, knowing which image and which patches actually ran, JIT caches and bring-up time, node health, GPU memory release after teardown, cluster allocation and preemption, disks and quotas, shell/harness traps, and not damaging other people's work on shared hosts.

Applies to: any PD-disaggregated deployment benchmarked with long closed-loop runs on shared, scheduler-allocated GPU nodes. The GLM-5.2 numbers are from MI355X + ROCm + SGLang + Mooncake; the rules are not.

Transferability: **[platform specific, rules agnostic]**. Thresholds, durations, QoS behaviour, driver versions and file names are specific to the GLM-5.2 campaign platform; the rules (gate on the measured resource, pin identities, budget time per round, scope every destructive action to what you own) carry over unchanged.

Takeaway for a new model (one paragraph): on GLM-5.2 infrastructure cost more wall time than the experiments it served. Before the first tuning run on a new model, set up: (1) a node preflight that gates on per-GPU VRAM with two readings, ECC, foreign containers, disk and the per-rail RDMA probe; (2) an image identity record (in-image commits + image ID per node) and a patch delivery path that is checkable (mounted files diffed against the image, or a read-only overlay); (3) per-image/per-role seeded JIT caches; (4) a run wrapper whose stop is verified by observation and whose next launch waits for VRAM drain; (5) node-local output with a disk gate; (6) owner-tagged containers and literal-path deletes only. Budget a round (bring-up + A1 + A2 + drain) at ~3.5 h on a GLM-scale 1P1D stack.

## Source and conditions

Original recorded handoff: `ops`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| child version-migration: relaxed e1c at C40 | 168,389 tok/s total (21,049/GPU) | v0.5.19 168,260 (21,032/GPU), other node |
| child same-node-colocation: DECODE_PID_OFFSET=30000 | decode first try 3/3; error 201 = 0; KV fail = 0 | default IPC + private PID: decode 0/4 |
| child image-provenance: silently rebuilt tag | decode ITL p50 43.00 / 46.09 / 46.51 ms (C32/C48/C64) | known-good 9.9-11.8 ms |
| child jit-cache-warmup: re-seed with cp -an | PD warm-up 61 s | > 30 min timeout on a partial / locked cache |
| child cluster-preemption: burst campaign | 26 of 34 rounds lost | 34 rounds started |
| child storage-host-limits: decode node disk full | node unreachable ~4 days |  |
| child shell-harness-traps: llr16 stop self-kill | ~30 min lost |  |
| vram-teardown: P8D8 release after ~1.7 TB host pool | 33 min, then 40 min | P4D4 ~90 s |
| vram-teardown: drain after HiCache-450 stack | 20-35 min (28-35 min in the harness era) | < 5 min after a 154 GB pool |
| vram-teardown: KFD-PID gate | never passes on a node with a monitoring agent | VRAM gate < 1 GiB |
| vram-teardown: idle baseline | 297,766,912 B (~284 MiB) per GPU | gate < 400 MiB x2, 60 s apart |
| shared-host-safety: audited shared-storage cleanup | 189 GB | 938.9 GB |
| shared-host-safety: root-owned leftovers via narrowly mounted container | 32 targets emptied, 0 Permission denied |  |
| shared-host-safety: colleague's 23 h warm decode container stopped | stopped before the HOLD arrived; not restarted |  |

## Procedure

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

## Applicability

Collected on the GLM-5.2 PD campaign on shared, Slurm-allocated nodes with 8 x MI355X (gfx950) and 8 ionic 400 Gb/s RDMA rails each, two driver classes (amdgpu 6.14.14 with kernel 6.8.0, amdgpu 6.16.13 with kernel 6.8.12), docker, a quota-limited shared NFS work area and node-local nvme, running SGLang v0.5.19-, v0.5.21- and v0.5.22-based ROCm images with Mooncake, pinned HiCache host pools of 250-500 GB per prefill rank and 3600 s AgentX closed-loop benches in same-node and cross-node 1P1D shapes. Durations, thresholds, driver versions and scheduler behaviour belong to that platform; the rules (gate on the measured resource, pin identities, budget each round, scope destructive actions to what you own) apply to any long-run PD benchmark on shared nodes.

## Watch out

1. Container gone and host RAM back is not GPU memory back: after large pinned HiCache host pools, VRAM release took 10-40 min, non-monotonic, and new GPU work on that node blocked meanwhile (even rocminfo). Gate the relaunch on per-GPU VRAM, and do not call the node wedged or GPU-reset it during that window.
2. Gate on rocm-smi --showmeminfo vram (bytes) at the idle floor (about 284 MiB per GPU on MI355X) with two readings at least 60 s apart, and treat an unreadable node as busy. A KFD-PID-count gate never passes on a node with a monitoring agent, and the stop script printed cleanup completed with errors on clean stops, so verify stops by the container list.
3. An exclusively allocated node can still carry someone else's containers that hold most of the GPU memory, and a small test allocation passes anyway. Read per-GPU used VRAM and docker ps before launching.
4. Stopping another user's container is irreversible, and a HOLD that arrives after the stop cannot be honoured. Ask first, snapshot the evidence, stop (never remove) and report what actually happened.
5. Tear down by exact owner-tagged container names; a generic stop by prefix can kill other people's work. Remove only your own exited containers after saving their logs, never with -v, and never write a recursive delete with a variable target.
6. Any ops incident inside a measurement window (preemption, disk or quota event, foreign process, unverified image or patch, external SIGTERM) voids the point. Rerun under a new name instead of re-scoring the damaged result.
7. Budget about 3.5 h per A1+A2 round on a GLM-scale 1P1D stack (bring-up 25-35 min, 80-85 min per 3600 s bench, 10-35 min drain) and check it against the allocation lifetime; a 20-min preemption window yields nothing.
8. Why VRAM reclaim scales with pinned host memory is not established (driver-side unregistration of pinned host memory is a hypothesis), so measure the drain for each new pool size rather than assume it.

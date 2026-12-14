# Cluster allocation and preemption

## Purpose

What this node is: the pitfalls of getting and keeping GPU nodes on a shared Slurm cluster long enough to finish a
PD benchmark round, and the tools that came out of them. In the GLM-5.2 AgentX campaign (MI355X, SGLang + Mooncake,
docker-run engines on Slurm hold jobs) allocation and preemption decided more of the schedule than any lever: in one
4-day stretch 26 of 34 rounds were lost to preempted or cancelled nodes, and no round on one preemptible partition
ever reached a benchmark, because that partition cancels jobs at 20 min and a PD bring-up takes 25-35 min (prep +
stack up to ~55 min in another log).

Bottleneck / architecture it applies to: none. It is the operational frame of every measurement, independent of model,
PD shape and accelerator. It matters most when one round is long (here: cold bring-up 25-55 min + a fresh 3600 s
A1 bench + a scored 3600 s A2 bench on the warm stack = ~3.5 h of node time per round; one 3600 s bench ~86-90 min
of wall time).

Transferability: [cluster specific] for the QoS names, the 20-min exempt window, the 24 h MaxWall and the controller
errors; [agnostic] for the rules: read the preemption config before planning; size the experiment unit to the
expected allocation lifetime; a hold job lives exactly as long as its batch script; bind container lifetime to the
allocation; after any preemption trust only per-engine health, never container state; run long drivers on the
compute node.

Takeaway for a new model: before the first round, compute `round_length = bring-up + warm-up + bench(es) + reporting`
and compare it with the measured lifetime distribution of each queue you can use. Put multi-hour scored rounds only
on non-preemptible allocations, and stop them before the MaxWall. Use preemptible capacity only for restartable work
shorter than its exempt window (image staging, cache warm-up, short probes), or for a "short round" protocol (one
concurrency per allocation, lost rounds rerun from the head of a persistent queue). Start every container with
`--init` and a job-bound guard so a lost job does not leave GPU-holding orphans.

## Tree position

- Parent handoff: `ops` - Operations: bring-up, images, nodes, hygiene.
- Ancestors: `root` (PD-disaggregated AgentX throughput tuning knowledge tree) -> `ops` -> `cluster-preemption`.
- Child handoffs: none (leaf).
- Sub-items covered inline: no sub-nodes are defined in the tree; the topics are written as subsections of
  `## Sub-items` (S1 GPUs must be requested explicitly; S2 preemptible QoS and the exempt window; S3 hold scripts and
  MaxWall; S4 dead stacks after preemption; S5 orphaned containers and the job-bound guard; S6 short-round protocol;
  S7 scheduler/controller failure modes; S8 a teammate's cluster (second-hand)).
- Cross-links (tree edges): one edge to an external pool-manager procedure (`skill -> machine-pool`, not part of this
  handbook and not a handoff): acquire / keep / release nodes through one pool manager instead of self-submitted holds.
- Related nodes (not tree edges, for navigation): `node-preflight` (checks after every new allocation),
  `storage-host-limits` (login hosts evict large processes; NFS quota), `shared-host-safety` (never touch others' jobs
  or containers), `warm-stack-protocol` (A1 fresh + A2 warm, the unit the short-round protocol shrinks),
  `jit-cache-warmup` (cache reuse that shortens bring-up).

## How to run

Knobs actually used (all in `items/command` and `items/code/`):

| Knob | Value used | Why |
|---|---|---|
| GPU request on a preemptible QoS | `--gres=gpu:<gpu-type>:8 -c 160` (`--gres=gpu:8` on another partition) | without it the job got `ReqTRES=cpu=1`, `ROCR_VISIBLE_DEVICES=-1` (0 GPUs) |
| Hold batch script | `exec sleep infinity` (`items/code/hold_inf.sh`) | `sleep 86400` / `sleep $HOLD_SECONDS` end the job at 24 h / 8 h regardless of TimeLimit |
| Hold length | `-t 24:00:00`; extend with `scontrol update JobId=<id> TimeLimit=...` | an extension to 36 h was accepted but the job still ended at 1-00:00:24 (24 h QoS MaxWall inferred) |
| Follow-on hold | `--dependency=afterany:<job>` | queue the next hold before the current one ends |
| Reserved (non-preemptible) QoS | `-A <account> -q <reserved-qos> -p <partition> -t 24:00:00` | all scored 3600 s benches went there (or to pool-managed nodes) |
| Preemptible QoS | `-A <account> -p <preemptible-partition> -q <preemptible-qos> -N1 --gres=gpu:8 -c 160 -t 24:00:00` | only image staging, probes and short rounds |
| Container start | `docker run --init ...` with a task-owned name prefix | PID 1 must forward SIGTERM for the guard; prefix scopes every stop |
| Job-bound guard | `job_container_guard.sh start <JOB> <NK>`; `HB_SEC=30 STALE_SEC=90 CHECK_SEC=10` | containers outlive the Slurm job and keep the GPUs |
| Stop before MaxWall | `stop_before_maxwall.sh <key> <HH:MM UTC>` | containers must not outlive the job; a node with orphans became unusable |
| Bad node | `sbatch --exclude=<bad-node>` / `-x <bad-node>` | resubmit away from a node that failed (ECC, prolog, foreign drain loop, docker down) |

Suggested procedure (adapt to your cluster; the steps are a minimum bar, not a checklist to polish; the
safety/correctness items are 4, 7, 8 and "touch only your own jobs and containers"):

0. Cheap analysis first, before spending node hours (see `## Open directions`): read the scheduler config and the
   past lifetime distribution of each queue, and measure bring-up from an existing startup log. These usually decide
   where a round can run without any GPU time.
1. Read the preemption config of every partition/QoS you may use (`scontrol show partition <p>`:
   `PreemptMode`, `PreemptExemptTime`; `sacctmgr show qos <q>`: priority, MaxWall, GrpNodes). Record it.
2. Measure or estimate `round_length` (bring-up incl. image load and JIT, warm-up, each bench, reporting).
   If `round_length > exempt window` on a preemptible pool, that pool did not produce a scored result in GLM-5.2; if
   `round_length > MaxWall - elapsed`, starting the round on this hold is likely to lose it.
3. Submit the hold with explicit GPUs (`--gres`) and `exec sleep infinity`; on start, verify the granted devices
   (`ROCR_VISIBLE_DEVICES`, `nproc`, `rocm-smi`) before any launch, then run `node-preflight`.
4. Start containers with `--init` and the task prefix; arm `job_container_guard.sh start <JOB> <NK>` and/or
   `stop_before_maxwall.sh <key> <HH:MM>` (a time before the allocation ends).
5. Run the round driver on the compute node itself (`setsid nohup`), not from the login host, so login-host evictions
   and controller outages do not kill it.
6. On preemptible capacity use the short-round protocol: one concurrency per allocation (A1 fresh + A2 scored at the
   same C), a persistent queue, and a lost round goes back to the head of the queue under a new run name.
7. After any preemption, node failure or re-allocation of the same node: `docker stop` the leftover task containers
   and do a fresh bring-up. Do not reuse a stack whose containers are "Up": health-check every engine endpoint
   (prefill and decode `/health`, detokenizer heartbeat), not the router or `docker ps`.
8. Mark a round interrupted by preemption invalid (no score); never splice a partial window into a result.
9. At normal end: `job_container_guard.sh disarm`, `docker stop` own containers, release the hold (`scancel` your own
   job only).

Measurement to read: per allocation start/end and end reason (`sacct -j <job> -o JobID,State,Start,End,Elapsed,ExitCode`,
`scontrol show job <job>`), rounds scored vs lost, and the guard log (`SIGTERM received` time vs job end).
Decision rule (guidance): prefer, for scored rounds, queues whose lifetime distribution covers `round_length` with
margin; exclude a node that lost a job to NODE_FAIL / prolog failure / docker failure until it is re-checked.

## Result

Pitfall node: no throughput lever. The table records the incidents (GLM-5.2 campaign, 2026-09-24 .. 2026-10-22).
Run-label glossary: c44e = an identical rerun of a same-node C44 round; pf88 / pf92 = prefill-memory rounds at mem
0.88 / 0.92; ofg<k>h<n> (e.g. ofg2h5..ofg2h22, ofg3h2) = OffloaderV2 (prefill experts in host memory) rounds with offload
group G<k>, h<n> = the n-th attempt of that round; g4xb* / g4xm* = transfer-queue-shard rounds of the g4tune campaign; r5 / r6b = DCP4 PD rounds.
All evidence is experiment (scheduler states, logs) unless marked.

| Label / date | What happened | Number | Reference | Status | Evidence |
|---|---|---|---|---|---|
| burst no-gres, 2026-10-08 and 2026-10-10 | preemptible jobs submitted without `--gres` ran with `ReqTRES=cpu=1`, `ROCR_VISIBLE_DEVICES=-1`; another tenant on GPU0 | 0 GPUs (2 jobs on 10-10, 1 on 10-08) | resubmitted with `--gres=gpu:<gpu-type>:8 -c 160`: 8 GPUs | fixed | experiment |
| burst cancel, 2026-10-10 | two preemptible jobs got 8 idle GPUs but were PREEMPTED at ~20 min, before any engine launched | ~20 min lifetime | - | info (used only for image staging) | experiment |
| burst cancel, 2026-10-12 | two preemptible jobs ended at exactly 00:20:00 elapsed during prefill bring-up (QoS priority 110, PreemptMode cancel); a third granted node ran a foreign GPU drain pool | 2/2 at 20:00 | - | info (validation moved to a reserved node) | experiment |
| c44e (R006), 2026-10-09 | hold batch script `sleep 86400`; `scontrol update TimeLimit=1-03:00:00` accepted; job COMPLETED at 24 h; the round produced only "no MAF through ~8 min of warm-up"; the node then went to another job | 1 round lost | - | fixed (`exec sleep infinity`) | experiment |
| pf92 A2, 2026-10-14 | reserved hold extended to `TimeLimit=36:00:00`, ended NODE_FAIL at RunTime 1-00:00:24 (sacct: Elapsed 1-00:00:23, ExitCode -1:0) | A2 lost | - | info; 24 h MaxWall is inferred from the coincidence, no scheduler message | experiment + inference |
| pf88, 2026-10-14 | a node went NODE_FAIL 16 min into A1 C48; a second node was lost the same session (JobHoldMaxRequeue); replacement holds looped in JobLaunchFailure "1 gpu/resource allocation mismatch"; `sbatch` failed with "refusing to re-forward an already-forwarded request" and "raft propose failed" | 1 round lost | - | info | experiment |
| hold wrapper, 2026-10-15 | a shared hold wrapper slept a fixed `HOLD_SECONDS` (default 8 h) regardless of `sbatch -t`; one submit lacked it and was cancelled | - | - | fixed (`HOLD_SECONDS=86400` with `--export=ALL`) | experiment |
| OffloaderV2 burst campaign, 2026-10-16..19 | 34 rounds, 26 lost. Partition A: 11 holds started, 10 ended at 20:00-20:03 and one at 31:30 (`PreemptMode=CANCEL PreemptExemptTime=1200`, read first-hand); bring-up 25-35 min, so no round on it reached a bench. Partition B: lifetimes 20 min .. 19.5 h, no visible pattern; scored A2 points came from only two allocations (one held 19.5 h and gave the queued points) | 26/34 rounds lost; partition A 0 benches | - | info | experiment |
| partition B on 2026-10-16 | ten allocations in one day with lifetimes 20m, 4h11m, 1h17m, 3h18m, 1h11m, 22m, 37m, 25m, 21m, 20m | 1 scored A2 point (ofg3h2) | round needs ~3.5 h | info | experiment |
| ofg2h9, 2026-10-16 | preempted 6 min into A1 C56; when the node was re-allocated the containers were "Up" and router `/health` 200, but prefill/decode `/health` did not answer, detokenizer heartbeat stopped at the preemption second, GPU use 0 | reuse failed | - | info (always fresh bring-up) | experiment |
| prolog failure, 2026-10-16 and 2026-10-19 | holds PENDING "dispatch confirmation failed (0/1 confirmed): 1 prolog failure" for > 1.5 h; self-submitted reserved holds went to prolog failure and were cancelled; nodes then came from the pool manager's standing target | - | - | info | experiment |
| g4tune, 2026-10-19 | 6 rounds lost to preemption: g4xb1 (bring-up), g4xb2 (A1 warm-up), g4xb3 (7 min into A1), g4xm1 (bring-up), g4xm2 (~22 min into A1), g4xb4 (~66 min into A1); dead engines in "Up" containers were docker-stopped; one granted node had docker.service failed | 6 rounds lost | each 3600 s bench ~86-90 min wall | info | experiment |
| orphan containers, 2026-10-21 | containers outlived the job on a reserved node; afterwards that node killed every job launched on it | node unusable | - | open (cause not established; orphans are a possible cause only) | experiment |
| DCP night, 2026-10-22 | preemptible nodes lost 4 times in 35 min (one handoff) / 5 losses between 03:35 and 06:26Z with holds of 20-90 min (analysis); one had run ~14 h; a full A1+A2 (~2.5-3 h with cold bring-up) does not fit | 4-5 losses | - | info | experiment |
| cluster-wide end, 2026-10-22 | all three jobs of the session, including a non-preemptible reserved one, ended within 30 s at ~07:18Z (sacct COMPLETED, ExitCode -1:0); many other users' jobs ended 07:16-07:21Z; the answering controller changed | 3 jobs lost | - | open (cause not confirmed) | experiment |
| guard verified, 2026-10-22 | `job_container_guard.sh` v4: NODE_FAIL 07:18:38Z -> both servers logged "SIGTERM received" 07:20:13Z and "Finished server process" 07:20:18Z | ~95 s from job loss to stop | STALE_SEC 90 | fixed | experiment |
| teammate cluster, 2026-09-24 | batch-QoS jobs preempted by higher-priority test jobs after the 30-min protection, 5-min notice (EndTime moved 18:50:30 -> 18:55:30); the first 3 started attempts were all preempted during warm-up (the 3rd right after its 30-min protection ended); Restarts=5 (3 external preemptions + 2 voluntary requeues of unused short windows); the 4th started attempt, launched after waiting out the high-priority submissions, completed its 3600 s window | 3 of 4 started attempts lost | - | info | second-hand |

Noise band / replicates: not applicable (incident counts, no throughput comparison). Counts are from the session
ledgers as written; lifetimes are single observations per allocation.

## Environment

See `items/env/environment.md`. In short: shared multi-tenant Slurm cluster (<cluster>) of 8x MI355X nodes; three kinds
of capacity: a reserved non-preemptible QoS (24 h MaxWall inferred), two preemptible burst partitions under one
preemptible QoS (priority 110, PreemptMode CANCEL, PreemptExemptTime 1200 s on partition A), and later a pool-manager
agent that held nodes on standing targets. Engines ran as docker containers (${IMAGE} = SGLang
v0.5.21 / v0.5.22-based ROCm images + local patches) started on held nodes; Slurm tools squeue, sacct, scontrol,
sbatch; a cluster-specific exec-into-job command.

## Watch out

- A preemptible pool whose exempt window (20 min here) is shorter than your bring-up cannot produce a result at all;
  "it sometimes lives for hours" (lifetimes up to 19.5 h were seen) is not a plan.
- `scontrol update TimeLimit` is accepted silently even when the batch script will exit earlier (fixed sleep) or the
  QoS MaxWall is lower (24 h, inferred). The holder script and the MaxWall decide, not TimeLimit.
- A preempted stack looks alive: containers "Up", router `/health` 200. Only per-engine `/health` and heartbeats tell.
- Containers outlive the Slurm job and keep the GPUs; the next allocation on that node (yours or someone else's) finds
  them. Stop only your own (task prefix), never `docker rm` others' containers, never `-v`.
- The guard cannot cover containers without `/bin/sh` (distroless etcd): stop those explicitly.
- Even "non-preemptible" jobs ended in a cluster-wide event (2026-10-22 07:18Z); a scored run is never safe from loss,
  so keep the queue and the rerun naming for reserved nodes too.
- `sacct` end times were once inconsistent with log timestamps on the node (COMPLETED 15:59:27-16:43:45 while logs grew
  to 17:43:40); time base not verified. Use node-side logs for timing.
- Never cancel or touch jobs you did not submit; same-user job names from other sessions exist.
- Teammate-cluster numbers are second-hand.
- Full list in `items/watchout`.

## Open directions

GLM-5.2 numbers here (20-min window, ~3.5 h round, 24 h MaxWall) are priors from one cluster, not rules.
- Not isolated: why the node with orphaned containers killed every later job (open); the cluster-wide end at
  2026-10-22 07:18Z (open); the 24 h reserved MaxWall (inferred from one NODE_FAIL at 1-00:00:24, never read from
  `sacctmgr`); the `sacct` vs node-log time base; the job-bound guard was verified once (~95 s), distroless containers
  are not covered.
- Not tried: shrinking bring-up below the 20-min exempt window. The teammate's levers (shared AITER JIT `.so` bundle,
  weight pre-read, second-hand) and `jit-cache-warmup` (cold capture/JIT 22-35 min) are the candidates; whether they
  reach < 20 min was not measured. Shorter bench windows were not used as a fit: 1800 s windows read ~6 % lower than
  3600 s (`warm-stack-protocol`), so a shorter unit changes comparability.
- When the conclusion could flip [inference]: a smaller model or a cached bring-up shorter than the exempt window;
  a cluster with REQUEUE + notice and a longer protection (teammate: 30 min, 5-min notice, a 4th attempt completed);
  a reserved QoS whose MaxWall is longer than the planned rounds.
- If allocation keeps stalling the campaign: move node acquisition to one pool manager on standing targets
  (edge `skill:machine-pool`; nodes came from it after prolog failures), shorten the unit with A1-only fast rounds
  (`warm-stack-protocol`), and cut bring-up via `jit-cache-warmup`; check every new node with `node-preflight`.
- Cheap analysis before a GPU round: (a) read the config (`scontrol show partition`, `sacctmgr show qos`:
  PreemptMode, PreemptExemptTime, MaxWall); (b) read past lifetimes (`sacct -o JobID,State,Start,End,Elapsed`) per
  queue; (c) take bring-up from an existing startup log; (d) read the hold/guard code paths actually used
  (`items/code/hold_inf.sh`, `job_container_guard.sh` start/disarm, `stop_before_maxwall.sh`, and your own hold
  wrapper: GLM-5.2 lost rounds to a fixed `sleep 86400` and a `HOLD_SECONDS` default). No upstream issue/PR was
  part of the GLM-5.2 evidence for this node. Decisive outcome: if `round_length` exceeds the exempt window and most
  past lifetimes, the queue is unusable for scored rounds and no trial run is needed; if lifetimes cover it with
  margin, run there with the guard armed.

## Mechanism (evidenced)

- Preemption at 20:00: first-hand read of the partition config (`PreemptMode=CANCEL PreemptExemptTime=1200`) plus 10 of
  11 holds ending at 20:00-20:03. Jobs are exempt for their first 1200 s and cancellable afterwards.
- Hold expiry: a Slurm job ends when its batch script exits; raising TimeLimit does not extend a fixed sleep (c44e).
- 24 h end of reserved holds: inferred from the 24 h coincidence (NODE_FAIL at 1-00:00:24); no scheduler message.
- Why the node with orphans killed new jobs, and why the cluster-wide end at 07:18Z happened: not established.

## Sub-items

### S1. GPUs must be requested explicitly
On the preemptible QoS a job without `--gres` was placed with `ReqTRES=cpu=1` and `ROCR_VISIBLE_DEVICES=-1` on a node
where another tenant used GPU0. The hold script should print `ROCR_VISIBLE_DEVICES` and `nproc` at start
(`items/code/hold_inf.sh`) and the first action after a grant is to verify all 8 GPUs are visible and idle.

### S2. Preemptible QoS and the exempt window
Partition A cancelled 10 of 11 holds at 20:00-20:03 (exempt window 1200 s); partition B lifetimes ranged 20 min to
19.5 h with no visible pattern. A round needed ~3.5 h (bring-up up to ~55 min incl. ~6 min prep, plus two 3600 s
benches). Result: 26 of 34 rounds lost over four days; scored points came from two long-lived allocations. Use: image
staging, cache warm-up, sub-20-min probes, and the short-round protocol (S6). Benchmarks of record go to reserved nodes.

### S3. Hold scripts, TimeLimit and MaxWall
`sleep 86400` ended a hold at 24 h despite an accepted TimeLimit raise (one round lost); a wrapper slept
`HOLD_SECONDS` (default 8 h) regardless of `-t`. Fix: `exec sleep infinity` + explicit `-t`; queue the next hold with
`--dependency=afterany:<job>`. Even so the reserved QoS ended jobs at ~24 h (MaxWall inferred): plan so the scored
bench ends well before 24 h, check `RunTime` before arming a handover, and arm `stop_before_maxwall.sh`.

### S4. Dead stacks after preemption
After a preemption the containers can stay "Up" with dead engines (detokenizer heartbeat stops at the preemption
second, engine `/health` silent, router `/health` 200, GPU 0 %). Reuse was tried once and failed. Rule: docker-stop the
leftovers and bring up fresh; health-check each engine before any reuse.

### S5. Orphaned containers and the job-bound guard
Containers outlive the Slurm job. `job_container_guard.sh` (v4) ties them to the job: a host loop inside the job
refreshes a heartbeat file inside each task container via `docker exec` every 30 s while `squeue` (or `sacct` if
squeue is empty) says RUNNING; an in-container watcher SIGTERMs its own PID 1 after 90 s without heartbeat.
Containers need `--init`. Verified once: ~95 s from NODE_FAIL to server stop. `stop_before_maxwall.sh` is the simpler
time-based variant for reserved holds.

### S6. Short-round protocol on preemptible nodes
User-approved for the OffloaderV2 campaign: `chain_cap2 C C` = A1 fresh + A2 scored at ONE concurrency per allocation;
a lost round goes back to the queue head and is rerun under a new name (ofg2h5 ... ofg2h22). Queue at the time:
G2 C56, G3 C64, G2 C64, G4 C64. It still lost most rounds on partition A (window < bring-up); it worked only on
allocations that lived > ~3.5 h.

### S7. Scheduler / controller failure modes seen
QOSGrpNodeLimit pending for hours; JobLaunchFailure "gpu/resource allocation mismatch" -> JobHoldMaxRequeue loops
(hold must be scancelled and resubmitted); "1 prolog failure" pending; NODE_FAIL / NodeDown losses; controller outages
("refusing to re-forward an already-forwarded request", "raft propose failed ... snapshot not found", "not the Raft
leader"); jobs PENDING with Reason=None for hours; a cluster-wide job end. Consequence used: drivers and chains run on
the compute node (`setsid nohup`), independent of the controller and the login host; hold lifetimes and requeue states
are tracked by a periodic poll (a dedicated keeper agent resubmitted lost holds).

### S8. A teammate's cluster (second-hand)
On a different Slurm cluster, batch-QoS jobs were preemptible by higher-priority test/training QoS after a 30-min
protection with a 5-min notice, and PreemptMode REQUEUE re-queued them automatically. The first three started attempts were all
preempted during warm-up (the third right after its protection ended); the scheduler's predicted StartTime/EndTime did
not reflect these preemptions; after one preemption the container had exited but the node's VRAM was released only
~28 min later (18:51:04 -> 19:19:31). After two voluntary requeues, a fourth attempt completed its full 3600 s window. Their mitigations: an allocation-bound watchdog that stops own containers on preemption;
runs interrupted mid-window marked invalid and never reported; a shared bundle of completed AITER JIT `.so` files
(no build locks) installed into a fresh local cache dir so a new node/image does not recompile; weight pre-read
(438,001,945,864 bytes in 398.9 s, counted as preparation, not as a gain); `--exclude` of a node with a reproducible
startup segfault; voluntary requeue of allocations that fell into a known short window instead of loading the model.

## Sources

- pack-up v0521-offloaderv2-burst-c56c64 (2026-10-19), notes §1 "Preemption decided almost everything", README §Question, ledger poll 2026-10-16/17.
- pack-up 1p1d-v0521-agentx-c44 on a reserved node (2026-10-12), working process R006, notes §3; pack-up samenode-v0521 C44 (2026-10-10), REPRODUCE §0, poll, working process R006.
- pack-up v0521-cap-c44c48 (2026-10-13) and v0521-hicache-sensitivity (2026-10-14), working process TB4; pack-up v0521-decode-transfer-kvcap (2026-10-13), working process TB4.
- pack-up v0521-prefill-mem-hicache-policy (2026-10-14), gotchas §5; pack-up v0521-offloaderv2 (2026-10-15), notes §6.
- pack-up v0521-g4tune-xfer (2026-10-20), notes §5, results.csv; pack-up v0521-idxshare-maf-fix (2026-10-21), environment, REPRODUCE §0, stop_before_maxwall script.
- pack-up dcp4-pd (2026-10-22), ANALYSIS §6, HANDOFF r5b, job_container_guard v4; pack-up teammate-dcp-s1s3 (2026-10-22), notes §6.
- v0521 debug ledger (poll) 2026-10-14..10-21; decode-side prefill shapes working process R1 (2026-10-08).
- teammate notes (2026-09-23/24): p8d8-adaptive README and RESULTS, r1r4-4k HISTORY, cross-rank-rca README (second-hand).
- project instructions (2026-10-19/22): node acquisition rules.

# Cluster allocation and preemption

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the pitfalls of getting and keeping GPU nodes on a shared Slurm cluster long enough to finish a PD benchmark round, and the tools that came out of them. In the GLM-5.2 AgentX campaign (MI355X, SGLang + Mooncake, docker-run engines on Slurm hold jobs) allocation and preemption decided more of the schedule than any lever: in one 4-day stretch 26 of 34 rounds were lost to preempted or cancelled nodes, and no round on one preemptible partition ever reached a benchmark, because that partition cancels jobs at 20 min and a PD bring-up takes 25-35 min (prep + stack up to ~55 min in another log).

Bottleneck / architecture it applies to: none. It is the operational frame of every measurement, independent of model, PD shape and accelerator. It matters most when one round is long (here: cold bring-up 25-55 min + a fresh 3600 s A1 bench + a scored 3600 s A2 bench on the warm stack = ~3.5 h of node time per round; one 3600 s bench ~86-90 min of wall time).

Transferability: [cluster specific] for the QoS names, the 20-min exempt window, the 24 h MaxWall and the controller errors; [agnostic] for the rules: read the preemption config before planning; size the experiment unit to the expected allocation lifetime; a hold job lives exactly as long as its batch script; bind container lifetime to the allocation; after any preemption trust only per-engine health, never container state; run long drivers on the compute node.

## Source and conditions

Original recorded handoff: `cluster-preemption`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| burst-no-gres | 0 GPUs (ReqTRES=cpu=1, ROCR_VISIBLE_DEVICES=-1) | resubmit with --gres=gpu:<gpu-type>:8 -c 160 -> 8 GPUs |
| burst-cancel-20min | 2/2 jobs ended at exactly 00:20:00 elapsed in prefill bring-up |  |
| c44e (R006) | round lost: hold 'sleep 86400' ended job at 24 h after TimeLimit raise to 1-03:00:00 was accepted |  |
| pf92 A2 | lost: NODE_FAIL at RunTime 1-00:00:24 after TimeLimit=36:00:00 |  |
| pf88 | lost: NODE_FAIL 16 min into A1 C48 |  |
| hold-wrapper-HOLD_SECONDS | hold sleeps HOLD_SECONDS (default 28800) regardless of -t |  |
| offloaderv2-burst-campaign | 26 of 34 rounds lost; partition A: 10 of 11 holds ended at 20:00-20:03, one at 31:30 | bring-up 25-35 min; round ~3.5 h |
| partition-B-2026-10-16 | 10 allocations: 20m, 4h11m, 1h17m, 3h18m, 1h11m, 22m, 37m, 25m, 21m, 20m; 1 scored A2 point (ofg3h2) | round ~3.5 h |
| dcp-night | preemptible nodes lost 4 times in 35 min / 5 losses 03:35-06:26Z, holds 20-90 min | A1+A2 ~2.5-3 h with cold bring-up |
| job-container-guard-v4 | ~95 s from NODE_FAIL (07:18:38Z) to server SIGTERM (07:20:13Z) | STALE_SEC 90, HB_SEC 30 |
| teammate-cluster | first 3 started attempts preempted in warm-up (30-min protection, 5-min notice, PreemptMode REQUEUE); 4th attempt completed its 3600 s window |  |

## Procedure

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

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.

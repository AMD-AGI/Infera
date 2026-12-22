# Disks, quotas and login-host limits

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the storage and control-host failures that cost runs in the GLM-5.2 PD AgentX campaign, and the rules that stopped them. None of them is a model or engine property; all of them destroyed or corrupted measurements:

- a node-local disk filled up and the decode node was unreachable for about four days (10-15..10-19); - the cluster-wide shared filesystem (and, earlier, a shared home volume) hit 100 % / EDQUOT at least six times (09-19, 10-17, 10-18, 10-19, 10-25; a teammate's shared home on 10-15 and once earlier in 10-13..10-14, second-hand).

Bottleneck / architecture it applies to: none. It is an operations gate in front of every measurement.

Transferability: [agnostic] for the rules (node-local scratch + compact copy-back, disk pre-flight + watcher, treat shared-FS writes as fallible, validate output files before scoring, detach drivers on the machine that runs the work, stream instead of buffering, resolve symlinks before bind mounts); [cluster specific] for the exact limits (4 GB login-host cgroup, 420 TB shared FS, read-only mounts on some nodes, the 92 % / 95 % thresholds we chose).

Takeaway for a new model: budget disk per run before the campaign starts (here ~3.2 GB per AgentX run on the shared FS, mostly one raw metrics file; a 6.22 GB dataset mmap copy per client cache; ~12 GB per per-node cache dir), put hot benchmark output and caches on node-local disk and copy compact results to shared storage, gate every launch on free space on every disk it writes, and run the long driver detached on the compute node. When a shared FS fills, do not trust the round: validate the output files (NUL lines, missing JSON) and re-score only as "unofficial".

## Source and conditions

Original recorded handoff: `storage-host-limits`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| sync_back-cgroup-stall | ~50 min D state, twice |  |
| teammate-home-edquot | orchestration exited; node-local client finished |  |
| decode-node-disk-full | node unreachable ~4 days (10-15..10-19) |  |
| llr21-C80 | 42983 | jsonl scorer reproduces llr14 43,043 and llr19 42,659 exactly |
| nfs-audit | 938.9 GB -> 189 GB after user-approved cleanup |  |

## Procedure

Knobs actually used (all in `items/command`):

| Knob / rule | Value used on GLM-5.2 | What it does |
|---|---|---|
| `WORK_DIR` (run wrapper, last phase) | node-local disk on the control/prefill node, e.g. `${NODE_LOCAL}/work` | AgentX client data, dataset mmap copy, per-run outputs written locally |
| compact copy-back | `rsync -a --exclude 'agentx/tmp/' --max-size=300m "$RD/" ${SHARED_FS}/work/runs/<run>/` | results to shared FS without the dataset copy and without files > 300 MB |
| `NODE_RW_ROOT` (earlier harness) | default `${NODE_LOCAL}/<harness-dir>` on nodes with a read-only shared mount; `NODE_RW_ROOT=` (empty) forces the shared FS | one knob for every node-side write: server logs, AITER/triton/HF caches, tmpfs points, router caches, client output |
| pre-launch disk guard (cross-node chain) | docker root under the nvme mount, `/` and the nvme mount < 92 % on both nodes | the chain script does not start the round |
| disk watcher | every 600 s, >= 95 % on either node -> stop the round | stop before the node fills |
| teammate wait gate (second-hand) | shared home >= 20 GB before a queue step / round start, >= 5 GB before the round tail | wait instead of failing |
| `tee --output-error=warn` (teammate, second-hand) | on the bench log | a full FS no longer kills the bench wrapper under `set -e` |
| driver placement | `setsid nohup bash <chain> <env> <C1> <C2> < /dev/null > <log> 2>&1 &` on the compute node | survives login-host loss |
| streaming copy | `ssh <node> tar -C <dir> -cf - . \| tar -C <dst> -xf -` | replaced `x=$(ssh ... tar \| base64)`, which stalled ~50 min |
| symlink resolution | `INFERENCEX_DIR=$(readlink -f ${WORK}/cache/InferenceX)`, mounted `:ro` | client container sees the benchmark repo |
| re-score from jsonl | `python3 -I jsonl_score.py <profile_export.jsonl> 8` (`items/code/`) | score when the summary JSON was lost; validate first |

Suggested procedure (guidance; adapt to the cluster, and do not spend effort polishing trivia - the steps
that protect data are 3, 6 and the decision rule):

1. Before the campaign (cheap analysis, see `## Open directions`): run one short smoke, measure the per-run
   footprint (run dir size, the biggest files, the client cache size), read the wrapper for every path it writes,
   and decide where each class lives: hot run output, datasets and JIT/HF caches node-local; compact results,
   scripts, env files and ledgers on shared storage.
2. On every node: check which mounts are read-only (`findmnt -no OPTIONS <shared-mount>`), that docker's root is on
   the big local disk, and the free space of `/`, the local scratch and the shared FS. Making the write root one
   knob helped here.
3. Gate the launch on disk (we did not start above 92 %) and run a watcher that stops the round near full (95 %
   here); also check shared-FS free space if anything writes there during the run.
4. Start the driver detached on the compute node (or on a host whose lifetime matches the experiment). Keep the
   login host for tiny commands (`ssh -n` / `BatchMode` to nodes, no recursive greps, no large buffers).
5. Write logs through writers that survive a write error (`tee --output-error=warn`, retry the copy-back, fall back
   to local disk), and scan `docker logs` directly for faults rather than a follower's file that may have died.
6. After the run: validate the output before scoring (no NUL bytes, every line parses, the summary JSON exists).
   If the summary is missing, re-score from the per-request jsonl with a scorer validated on runs that have the
   JSON; label the number "unofficial" when records were lost.
7. Copy compact results to shared storage; compress raw metrics (gzip -1 gave 22x on the raw metrics export).

Decision rule: a round whose driver, log writers or output files were hit by a full disk or a login-host loss is
void or unofficial, never a data point; rerun it. Mitigations are kept if the failure does not recur.

## Applicability

An operations gate with no model or engine effect, observed in the GLM-5.2 PD AgentX campaign on a shared multi-tenant cluster of 8 x MI355X nodes: one 420 TB cluster-wide shared filesystem, an earlier shared 10 TB home volume, node-local NVMe scratch holding the docker root, and login hosts with a ~4 GB per-user memory cgroup, running SGLang v0.5.19, v0.5.21 and v0.5.22-based images with Mooncake and the InferenceX AgentX client (aiperf). The rules transfer; the thresholds (92 % launch gate, 95 % stop, 20 / 5 GB wait gate), quota sizes, mount modes and per-run footprint are specific to that cluster and workload, and `jsonl_score.py` reproduced the official score on two complete runs only.

## Watch out

1. A full shared filesystem does not stop the benchmark client: drivers, tee wrappers and log followers die while the client keeps running and can write a NUL-filled line into `profile_export.jsonl`, so `process_agentic_result` fails with JSONDecodeError and no summary JSON is written. Validate every output file (no NUL bytes, every line parses, summary JSON present) before scoring.
2. A score recomputed after record loss is unofficial and not comparable with an official run, so rerun the round instead of using it. `jsonl_score.py` was validated on runs with complete records (it reproduced llr14 and llr19 exactly), not on a run that lost records.
3. A watcher that reads a log follower's file keeps reporting "0 faults" from the dead file after the follower dies; scan `docker logs <container>` directly.
4. Freeing your own space does not fix a shared cluster-wide quota, because other users refilled the filesystem right after a cleanup. Write hot output, datasets and caches to node-local disk (`WORK_DIR`) and copy compact results back (`rsync --max-size=300m`, without the dataset copy).
5. A full node-local disk can take a node away for days (a decode node was unreachable for about four days); gate every launch on free space on every disk it writes (below 92 % here) and stop the round at 95 %.
6. `setsid nohup` does not survive the loss of the host it runs on, so run drivers on the compute node. Login hosts police memory (~4 GB per user): never hold archives in shell variables (two ~50 min D-state stalls), never `tail` logs with multi-MB single-line progress bars (use `grep -a` or `tail -c`), and keep analysis streaming.
7. Some nodes mount the shared filesystem read-only and mount modes changed during the campaign, so route every node-side write through one root knob (`NODE_RW_ROOT`) and re-check `findmnt` on each node.
8. Containers see only what is mounted: resolve symlinked directories with `readlink -f` before bind-mounting them, and move aside and recreate per-node client caches reused under an old key when they break. Root-owned files written by your containers cannot be deleted as your user, so plan cleanups as audit first, owner decides, delete only named paths you own.

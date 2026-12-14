# Disks, quotas and login-host limits

## Purpose

What this node is: the storage and control-host failures that cost runs in the GLM-5.2 PD AgentX campaign, and the
rules that stopped them. None of them is a model or engine property; all of them destroyed or corrupted measurements:

- a node-local disk filled up and the decode node was unreachable for about four days (10-15..10-19);
- the cluster-wide shared filesystem (and, earlier, a shared home volume) hit 100 % / EDQUOT at least six times
  (09-19, 10-17, 10-18, 10-19, 10-25; a teammate's shared home on 10-15 and once earlier in 10-13..10-14,
  second-hand). Effects: drivers and log writers died while
  the benchmark clients kept running, `profile_export.jsonl` got a NUL-filled line so the official scorer failed, a
  summary JSON was never written, the AgentX client could not copy its dataset at start;
- login hosts police memory per user (~4 GB, kill/evict): a driver that held a log archive in a shell variable sat
  in D state for ~50 min twice, and drivers running on a login host died with it (two rounds lost on 10-12, one A1
  lost on 10-14, cause not established);
- some nodes mounted the shared filesystem read-only, so every node-side write needed a separate root;
- smaller container/caching traps: a symlinked benchmark repo not visible in the client container, and a reused
  per-node client cache that was broken.

Bottleneck / architecture it applies to: none. It is an operations gate in front of every measurement.

Transferability: [agnostic] for the rules (node-local scratch + compact copy-back, disk pre-flight + watcher, treat
shared-FS writes as fallible, validate output files before scoring, detach drivers on the machine that runs the
work, stream instead of buffering, resolve symlinks before bind mounts); [cluster specific] for the exact limits
(4 GB login-host cgroup, 420 TB shared FS, read-only mounts on some nodes, the 92 % / 95 % thresholds we chose).

Takeaway for a new model: budget disk per run before the campaign starts (here ~3.2 GB per AgentX run on the shared
FS, mostly one raw metrics file; a 6.22 GB dataset mmap copy per client cache; ~12 GB per per-node cache dir), put
hot benchmark output and caches on node-local disk and copy compact results to shared storage, gate every launch on
free space on every disk it writes, and run the long driver detached on the compute node. When a shared FS fills,
do not trust the round: validate the output files (NUL lines, missing JSON) and re-score only as "unofficial".

## Tree position

- Parent handoff: `ops` - Operations: bring-up, images, nodes, hygiene.
- Ancestors: `root` (PD-disaggregated AgentX throughput tuning knowledge tree) -> `ops` -> `storage-host-limits`.
- Child handoffs: none (leaf).
- Sub-items covered inline: no inline sub-nodes are defined in the tree; the topics are written as subsections of
  `## Sub-items` (S1 node disk full, S2 shared-FS quota, S3 node-local work dir + compact copy-back, S4 read-only
  shared mounts, S5 login-host memory limits, S6 driver placement, S7 container mounts and reused caches,
  S8 disk budget and cleanup audit).
- Cross-links (tree edges): none.
- Related nodes (not tree edges, for navigation): `node-preflight` (disk / docker-root checks are part of the
  preflight), `run-supervision` (guards and patrols; a watcher reading a dead log file), `run-automation` (run
  wrapper, queue and stop file), `shared-host-safety` (never delete outside your own dir; cleanup was audit-only),
  `cluster-preemption` (hold jobs, lost nodes), `shell-harness-traps`, `analysis-toolkit` (streaming analysis).

## How to run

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

## Result

What happened on GLM-5.2 (all first-hand experiment observations unless marked second-hand). Run labels are internal
round ids (e.g. ofg4h4 = an OffloaderV2 G4 round at C64 on the v0.5.21 same-node stack; llr21 = a run of the last
phase, which reproduced and extended a teammate's 4+4 kit). The other labels (pc40d, q4, wts48, ofg2h3, ofg4b,
ofg4h2, g4xm4, llr14/19/20) are likewise individual tuning rounds or chains; their configs do not matter here, only
what the storage/host event did to them. A1 / A2 = the first (fresh) and second (warm) benchmark window of a round.

| Date | Event | Effect | Mitigation | Status | Evidence |
|---|---|---|---|---|---|
| 2026-09-19 | shared 10 TB home volume `10T 10T 0 100%` (filled by other users) during C128 attempt 1 | every artifact write failed, client tree died; a log follower died and a watcher read its frozen file, reporting `faults=0` from a dead file for ~90 min | resumed at ~700 G free; scan `docker logs` directly | void | experiment |
| 2026-10-10 | benchmark repo cache was a symlink into a tree not mounted in the client container | bench failed after 55 s (`benchmark_lib.sh: No such file`) | `INFERENCEX_DIR=$(readlink -f ...)`, mount `:ro` | fixed | experiment |
| 2026-10-12 17:18 | login host lost | pc40d A2 driver and the q4 chain died; `setsid nohup` was not enough | drivers on the compute node via the scheduler's exec + a local ssh shim | fixed | experiment |
| 2026-10-14 04:47 | login-host driver for wts48 (plain-ssh node) terminated with the bench client | wts48 A1 lost ~50 min into A1 (no JSON); continued with A2 at 05:31. Cause not established | - | void | experiment |
| 2026-10-15 | `run.v3` sync_back held `ssh tar \| base64` in a bash variable on the login host | D state, `wchan mem_cgroup_handle_over_high`, ~50 min, twice (ofg4b stop, ofg4h2 census) | streaming copies (`run.v3s`, `pipeline.v3s`, `chain_cap2ls`); stop capped at 600 s; drivers on the node | fixed | experiment |
| 2026-10-15 | ofg2h3 A1 client: uv `Python installation is missing a _sysconfigdata_ file`, `client-home: Directory nonexistent` | client failed; caches under the reused key were broken | moved `agentx uv-python client-home client-pycache` aside (`*.bad1-20261015`), continued on the live stack | fixed | experiment |
| 10-13..10-14, 10:42 (teammate; exact day not pinned in the log) | shared 10 TB home full (`write /dev/stdout: disk quota exceeded`) | `docker logs -f` followers writing to the shared home, the queue script and the round driver exited; containers (engines, router, client) unaffected; docker json logs not lost | deleted 9 shared-home copies of `server_metrics_export.json` (~3.5 GB each, 32 GB) that had node-local copies, excluded the file from copy-back, round start waits for >= 20 GB free | fixed | second-hand |
| 2026-10-15 07:57 (teammate) | shared 10 TB home (CephFS subvolume, ~99 %) EDQUOT again | queue driver, round scripts, hang watcher exited; the client writing node-local disk finished (exit 0) | `wait_home_space.sh` (>= 20 / 5 GB), `tee --output-error=warn`, copy-back retried every 60 s up to 2 h, fallback logs node-local, sampler buffers on write failure | fixed | second-hand |
| 2026-10-15..10-19 | decode node disk full | node unreachable ~4 days; on return docker.service failed, the nvme scratch was unmounted, `/` had 9.6 G free | cross-node chain refuses to start unless docker root on the nvme mount and `/`, nvme < 92 %; watcher stops the round at 95 % | fixed | experiment |
| 2026-10-17 05:52 | shared FS 420T/420T, avail 0, cluster-wide | writes fail `Disk quota exceeded`; nothing launchable; work paused | asked the user; nothing deleted | info | experiment |
| 2026-10-18 18:18-~19:50 | shared FS EDQUOT during ofg4h4 (C64) | driver and `docker logs -f` writers vanished, clients kept running; A2 bench wrapper failed rc=1 on tee; each `profile_export.jsonl` got one NUL-filled line (A1 line 2473, 398,830 B; A2 line 558, 51,158 B) -> `process_agentic_result` JSONDecodeError, no official score | unofficial rescoring on copies with the NUL line dropped: A1 16,905 / A2 17,693; rerun ofg4h5: A1 18,192 / A2 18,535 (official) | void | experiment |
| 2026-10-19 ~19:35 | shared FS EDQUOT again (417T/420T) | g4xm4 A1 bench FAIL rc=1 (tee); chain and pipeline gone; orphan client container kept running | A2 armed by a node-side waiter | void | experiment |
| 2026-10-25 ~07:30 | shared FS 100 % | llr20 failed at AgentX start (dataset mmap copy `Disk quota exceeded`); llr21 `agentx_conc80.json` not written | removed 18 of our leftover aiperf dataset copies (~119 GB; FS refilled from other users); llr21 re-scored from jsonl = 42,983 (scorer reproduces llr14 43,043 and llr19 42,659 exactly); from llr21r `WORK_DIR` node-local + compact rsync | fixed | experiment |
| 2026-10-27 | admin asked to clean ~1 TB of our shared-FS usage | read-only audit: 938.9 GB measured; runs ~3.2 GB each (mostly `server_metrics_export.json`); 46 dataset mmap copies x 6.22 GB = 286 GB; per-node caches ~12 GB each | the user decided deletions; after cleanup 189 GB | info | experiment |

Noise band / replicates: not applicable (operations events, each observed once or a few times). The ofg4h4 unofficial
scores are NOT comparable with official ones: the NUL block replaced an unknown number of records and A2 ran as a
continuation without the driver. No delta is computed.

## Environment

See `items/env/environment.md`. Placeholder form: a shared multi-tenant <cluster> of 8x MI355X nodes; one shared
cluster-wide filesystem ${SHARED_FS} (420 TB) and, in the first phase, a shared 10 TB home volume; node-local nvme
scratch ${NODE_LOCAL} (8 x 3.5 TB nvme on the nodes seen; 7.3 TB free on one); docker root on the nvme scratch;
memory-policed login hosts (<login-host>, ~4 GB per user, no numpy/torch). Benchmark client: AgentX via InferenceX
(@ `918524ff`) with aiperf; engines: SGLang (v0.5.19/v0.5.21/v0.5.22-based ${IMAGE}) + Mooncake.

## Watch out

- A full shared FS does not stop the benchmark client: drivers, tee wrappers and log followers die, the client keeps
  running and writes corrupted output (a NUL-filled line). A watcher reading a follower file can report "0 faults"
  from a dead file. Validate outputs and scan `docker logs` directly.
- Re-scored numbers after record loss are unofficial and not comparable; rerun the round.
- The shared FS refilled immediately after we freed ~119 GB: freeing your own space does not fix a shared quota.
- `setsid nohup` does not survive the loss of the host it runs on; place drivers on the compute node.
- On plain-ssh nodes whose shared mount was read-only (early phase), the driver had to stay on the login host and
  server logs were only snapshot-copied; later (10-19 onward) the shared mount was writable on the cross-node pair
  and runs wrote to it directly (config comment), until the 10-25 quota hit moved runs back to local disk.
- Never buffer bulk data in shell variables on a memory-policed host; never `tail` an engine log with multi-MB
  single-line progress bars (use `grep -a` / `tail -c`); keep analysis stdlib and streaming (~140 MB RSS).
- Per-node client caches reused under a key can be broken; validate or recreate them.
- Cleanup of shared storage is the user's decision: audit first (read-only `find -printf`), propose a list, delete
  only your own named paths. Root-owned files written by your containers cannot be deleted by your user (the
  approved cleanup script used a throwaway container for that step).
- Many items here are cluster-specific (thresholds, quota sizes, mount modes); the rules transfer, the numbers do not.

## Open directions

GLM-5.2 numbers here are priors from one cluster, not rules. This node is an operations gate, not a tuning lever;
"open" means what was not established, not an untried speedup.
- Not established on GLM-5.2: the cause of the 10-14 wts48 login-host driver loss and of the 10-15 vanished driver;
  how many records the NUL block replaced in ofg4h4 (unofficial A1 16,905 / A2 17,693 stay void); the 92 % / 95 %
  thresholds and the 20 / 5 GB wait gate (second-hand) were chosen, not derived; gzip -1 22x was measured on a
  256 MB prefix only; `jsonl_score.py` was validated on two runs (llr14, llr19), not on a run with lost records.
- Where the rules could change (inference): a cluster with per-user shared quotas instead of one cluster-wide pool
  (freeing your own space would then help); writable shared mounts everywhere (`NODE_RW_ROOT` unnecessary); a
  scheduler-managed driver host (driver placement moot); a client that writes its summary atomically (no
  NUL-line class); a larger per-run footprint (longer runs, more ranks, a bigger raw metrics export) moves the budget.
- If ops losses keep voiding rounds: move to an automated queue with a stop file and resumable chains
  (`run-automation`), a preflight that checks every disk and mount (`node-preflight`), and supervision that reads
  `docker logs` rather than follower files (`run-supervision`); hold nodes per `cluster-preemption`. Cleanup goes
  through `shared-host-safety`.
- Cheap analysis before the first GPU run of a campaign on a new cluster/model: one short smoke run, then
  `du` the run dir and list the biggest files (here `server_metrics_export.json`, the aiperf dataset mmap copy,
  per-node caches); read the run wrapper / chain script for every path it writes and which root each lands on;
  `findmnt` rw/ro and `df` per node; read where the client writes its summary (`process_agentic_result` failed on
  a NUL line here) and re-validate `jsonl_score.py` against a run that has the official JSON. No upstream issue or
  PR was recorded for this node on GLM-5.2. If the footprint fits node-local disk with margin and all writes go
  through one root knob, no further experiment is needed for this node.

## Sub-items

### S1. Node disk full (decode node lost ~4 days)
The decode node was unreachable from 10-15 to 10-19 after a full disk. On its return (boot ~06:26Z 10-19) docker
failed, containerd was activating, the nvme scratch (8 x 3.5 TB) was not mounted, `/` had 9.6 G free; a waiting
launcher started and stopped at `up` (etcd FAIL: docker daemon not running). The other node's `/` was at 87 % the
whole time (not ours). Guard adopted for cross-node rounds (code read of the chain script): before start, on both
nodes, `findmnt -n -o SOURCE <nvme-mount> | grep -q nvme`, `docker info -f '{{.DockerRootDir}}'` under the nvme
mount, and `df --output=pcent` of `/` and the nvme mount < 92 %; a background loop every 600 s re-checks at 95 % and
stops the round; an ssh hiccup (no answer) is not acted on.

### S2. Shared-filesystem quota (EDQUOT) corrupts results
Observed effects, in order of how hard they are to notice: work paused (10-17); driver and log writers die but the
client keeps running (10-18, 10-19); one NUL-filled line in `profile_export.jsonl` -> the official scorer raises
JSONDecodeError and no summary JSON (10-18); summary JSON not written although the run completed (10-25, llr21);
client cannot copy its dataset mmap at start (10-25, llr20). A teammate saw the same class on a shared home volume
(second-hand, 10-15 and once in 10-13..10-14): orchestration under `set -e` exited on the first failed write. Hardening that worked for the
teammate: wait-for-space gate per step, `tee --output-error=warn`, retried copy-back, local fallback logs.

### S3. Node-local work dir + compact copy-back (adopted from 10-25)
The last-phase run wrapper reads `current_run` from `$WORK_DIR`, prints `df -h / <nvme> <shared>` at start, and
after the run copies compact results to the shared FS with `rsync -a --exclude 'agentx/tmp/' --max-size=300m`
when `WORK_DIR` is not already there. The per-node agentx cache (11 GB) was copied once to local disk. The audit
measured ~3.2 GB per run on the shared FS, mostly the raw `server_metrics_export.json` (1.4-3.1 GB each); gzip -1
of a 256 MB prefix gave 268 MB -> 12.1 MB (22x); summaries (`profile_export_aiperf.json/csv`,
`server_metrics_export.csv`) already sit next to it. Tools that stream the raw JSON need a gzip path after
compression.

### S4. Read-only shared mounts on some nodes
Two plain-ssh nodes mounted the shared FS read-only in the early phase. The harness knob `NODE_RW_ROOT` (default a
node-local dir when no scheduler job is set; empty forces the shared FS) redirects server logs, AITER/triton/HF/xdg
caches, tmpfs mount points, router caches and the client output (incl. aiperf runtime, HF and HOME) under one root;
the workspace is bind-mounted `:ro` on those nodes. Copy-back over ssh: census pulls server logs, bench pulls the
client output on success and failure, stop pulls the whole node run dir. Caches stay node-local to keep the node
warm. Rule: check `findmnt` rw/ro per node before staging.

### S5. Login-host memory limits
Login hosts kill/evict above ~4 GB per user and lack numpy/torch. A sync_back that put a base64 tar of the logs into
a bash variable sat in D state (`mem_cgroup_handle_over_high`) for ~50 min twice; replaced by streaming
`ssh tar | tar -x`. Piping an engine log with multi-MB single-line tqdm bars through `tail` caused host memory
pressure that killed a driver; analysis was kept stdlib and streaming (~140 MB RSS). Some login hosts hung:
use a different one, keep commands tiny, script node calls with `ssh -n` / `BatchMode` (a recursive grep on a
login host hung it once).

### S6. Driver placement
Drivers on a login host died with it (10-12: pc40d A2 never ran, q4 chain lost; 10-14: wts48 A1 lost, cause not
established; 10-15: a login-host driver vanished after prefill came up, cause unknown). From 10-13 chains ran ON the
compute node: `<scheduler exec> <job> setsid nohup bash chain ... < /dev/null &` with a local ssh shim that refuses
any host but itself; the cross-node chain refuses to run anywhere but the prefill/control node. Make chains
resumable (A2-only continuation scripts were used after losses).

### S7. Container mounts and reused caches
Resolve symlinks before bind-mounting (`readlink -f`); a symlinked repo was invisible inside the client container.
Per-node client caches (uv python, client-home, pycache) reused under an old key were broken; move them aside and
let the client recreate them. Two TP4 models loading concurrently doubled weight-load time; `docker exec` without
`--privileged` could not py-spy the ranks (decode bench phase).

### S8. Disk budget and cleanup audit
The 10-27 read-only audit (one `find -printf` walk per top dir, `nice 19`, `ionice` idle) found 938.9 GB: runs
174.9 GB (160 dirs), per-node caches ~12 GB each, aiperf dataset mmap copies 46 x 6.22 GB, HF dataset blob copies
46 x 1.72 GB, 4 docker image tars 129 GB, raw metrics ~190 GB. Root-owned container-written files (182.7 GB, all
inside our own dirs) could not be deleted by the user; removing them needs root (the cleanup script ran that step in a
throwaway container). After the user-approved cleanup: 189 GB. Lesson: one dataset copy per cache key and one
image tar per image multiply fast; plan where they live.

## Sources

- pack-up t2sweep-simacc (2026-09-20), notes §2 (C128 attempt 1, shared home full; dead-file watcher).
- pack-up p8d8 agentx-sweep (2026-09-20), REPRODUCE (keep writes off the shared home).
- pack-up v0521-1p1d-agentx-c44 (2026-10-12), working_process R023; pack-up samenode-v0521 agentx-c44
  (2026-10-10), notes §B and harness RUNBOOK v2 §NODE_RW_ROOT.
- pack-up v0521-cap-c44c48 (2026-10-13), notes §3; v0521-hicache-sensitivity (2026-10-14), notes §6;
  v0521-prefill-kv-bottleneck (2026-10-14), harness gotchas; v0521-prefill-mem-hicache-policy (2026-10-14),
  incidents table.
- pack-up v0521-offloaderv2-highconc (2026-10-15), notes §2, §3, §6; v0521-offloaderv2-burst-c56c64 (2026-10-19),
  notes §2 and results.csv.
- pack-up v0521-baseline-xnode-g3g4 (2026-10-22), notes §4, chain_x and config xnode scripts; tune handoff §6.
- pack-up llrepro-ppcomm-c88 (2026-10-25), notes §8, environment, jsonl_score; llrepro-c104-tail (2026-10-28),
  run wrapper; llrepro-c104-conc (2026-10-27), nfs_cleanup REPORT and du_after.
- decode-side prefill-shapes handoff (2026-10-08), §8 traps.
- campaign poll ledger entries 10-17 05:52, 10-18 18:25-21:05, 10-19 06:41 and 19:5x, 10-25 07:5x-12:0x.
- teammate 3P1D campaign status log (2026-10-15 07:57, 10:56) - second-hand.

# Case: the same-node 'RCCL init race' was a PID-namespace collision (ROCr @hsa<pid> socket, CLR same-PID guard)

## Purpose

This is a debugging case from bring-up, not a throughput lever. It applies whenever two GPU engine containers
(prefill and decode legs of one PD deployment, or two prefill instances) run on the **same node** with a shared
host network namespace (`--network host`) and/or `--ipc host`, each in its **own private PID namespace** (the
docker default), and talk to each other through HIP IPC (RCCL P2P channels, Mooncake HIP transport for KV).

Transferability: **[specific: ROCm 7.2.0 ROCr + CLR (hipamd)]** for the two mechanisms; **[agnostic]** for the
method and for the rule "anything keyed by a PID collides across containers that share a network or IPC
namespace but not a PID namespace".

What happened on GLM-5.2 (MI355X x8, one node, prefill GPU0-3 / decode GPU4-7, each leg TP4 with 4 attention-DP
ranks). One leg died at RCCL communicator init with `p2p.cc:256 NCCL WARN hipIpcGetMemHandle failed : invalid
argument` -> `NCCL error: unhandled cuda error`. From 2026-09-22 to 2026-10-10 it was handled as a start-order
"race": a `/health` start gate for leg 2, then a decode retry. Plain RCCL, torch and pynccl probes all passed on the failing
node. The root cause was an identity collision. Both containers start their rank processes at the same low PIDs,
and ROCm uses the bare PID as a node-wide identity in two places:

1. **Export side (default dma-buf IPC).** ROCr binds an abstract unix socket named `"\0hsa<getpid()>"`. Abstract
   sockets live in the network namespace, which is shared (`--network host`). A decode rank whose in-container PID
   equals a prefill rank's PID cannot bind, so `hipIpcGetMemHandle` returns "invalid argument". This was shown by a
   `/proc/net/unix` census, a decode-solo control and a socket-squat micro-test, plus a ROCr source read.
2. **Import side (both IPC modes).** CLR writes the exporter's PID into the IPC handle. `hipIpcOpenMemHandle`
   returns `hipErrorInvalidContext` (201) when that PID equals the importer's own PID (a "same process" guard).
   This was shown by a CLR source read and a two-container PID-1/PID-1 test. So switching to legacy IPC
   (`HSA_ENABLE_IPC_MODE_LEGACY=1`) moves the failure from init to the first KV transfer. It does not fix it.

Fix: make rank PIDs disjoint across the legs. `--pid host` on both engines works (validated) but the cluster's
docker authorization plugin denied it. The fix kept was **`DECODE_PID_OFFSET=30000`**: the decode command is
wrapped so that the container forks and exits 30,000 throwaway subshells before `exec`ing the launcher. Its rank
processes then get PIDs above 30,000, and a bring-up census hard-stops if rank PIDs overlap.

Takeaway for a new model: before co-locating two engines on one node, decide the PID strategy (host PID namespace
or a PID offset). Do not treat a retry-fixable init failure as a race until you have checked identities (PIDs,
ports, socket and shm names) per leg. A failure that a retry fixes can still be a deterministic collision: the
PID layout changes from attempt to attempt.

## Tree position

- Parent handoff: `same-node-colocation` (Same-node P and D containers: PID, port and IPC collisions), under
  `ops` (Operations: bring-up, images, nodes, hygiene), under `root`.
- Child handoffs: none.
- Sub-items covered inline (from this node's evidence, see "Sub-items"): S1 the start-order "race" reading and
  the start gate (2026-09-22); S2 the retracted "GPU swap fixed it"; S3 the probe matrix that passed; S4 the
  `@hsa<pid>` census and socket-squat test (export side); S5 legacy IPC and the CLR same-PID guard 201 (import
  side); S6 `--pid host` validation; S7 the PID-offset workaround and census gate; S8 the teammate kit's
  30,000-PID burn for two prefills and per-instance offsets (second-hand); S9 the open pool-node failure; S10 the
  upstream issue draft; S11 later recurrences fixed by the same offset (DCP4 kit, 2026-10-21).
- Cross-links (edges, from the tree):
  - `related -> debug-loop` (Debug loop for bring-up, crash and regression): this case is its main example of
    differential reference + micro-test with predicted arms.
  - `related -> shape-same-vs-cross-node` (Same-node vs cross-node legs: the KV path decides): the collision
    exists only in the same-node shape.
  - `related -> same-node-hip-ipc` (Same-node KV over HIP IPC/XGMI and its unexplained slowness): the KV path
    whose import hits the 201 guard.
  - `related -> same-node-colocation` (the parent, which also holds the port-stride and fixed-port rules).

## How to run

Knobs (as they ran on GLM-5.2; harness names, see `items/code/decode-pid-offset.patch`):

| knob | value used | meaning |
|---|---|---|
| `DECODE_PID_OFFSET` | `30000` (kept) | wrap the decode command in `bash -c 'i=0; while [ $i -lt K ]; do ( : ); i=$((i+1)); done; exec "$@"'`; costs ~8-13 s per launch |
| `ENGINE_PID_HOST` | `0` (kept); `1` validated on a plain-ssh node | add `docker run --pid host` to BOTH engines |
| `IPC_MODE_LEGACY` | `0` (kept) | `HSA_ENABLE_IPC_MODE_LEGACY=1` on both legs; rejected as a fix (201 at import) |
| census gate | stop before the smoke request when `rank-PID overlap prefill/decode` != none (the harness did this) | `items/code/pidcensus.sh`, run after both legs are up and before the smoke request |
| `NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV` | diagnosis only | RCCL init preamble, to diff a failing and a passing node |

Suggested procedure on a new model / new node (commands in `items/command`; adapt the order to what you see, the
steps are guidance, not a checklist to complete for its own sake):
0. **Analyze before spending node time.** If the deployment is cross-node only, this case does not apply. If two
   engines will share a node, a few minutes of reading usually decide the PID strategy without any GPU run: see
   "Open directions" (code paths, upstream issues, the census). Do the micro-tests in step 3 only when that
   reading leaves the mechanism ambiguous for your ROCm version.
1. **Recognize the signature.** It appears at RCCL init as `hipIpcGetMemHandle failed : invalid argument`
   (`p2p.cc:256`) followed by `unhandled cuda error`. At the first KV transfer it appears as
   `hipIpcOpenMemHandle failed (Error code: 201 - invalid device context)`, then `Failed to send kv chunk`
   (prefill) and `Failed to get kvcache` (decode). Check which rank fails, not only which leg.
2. **Census identities per leg.** Collect the in-container PID of every scheduler rank in both containers
   (`docker exec <c> ls /proc`, or the `[aiter] [pid=N pname=Process-1:k]` lines in the server logs). List the
   `@hsa<pid>` abstract sockets in the host's `/proc/net/unix`. A rank whose PID appears in the other leg's list
   is the one that fails.
3. **Controls.** Run the failing leg solo (other leg down) with an unchanged env: predicted to pass. Run the
   2 MiB socket-squat test (`items/code/ipc_sockname.py`, `control` / `prebind` / `prebind` + legacy): predicted
   rc 0 / 1 / 0. Run the two-container handle test (`items/code/ipc_xcontainer.py`) with both processes as PID 1,
   then with `--pid host` or an offset exporter: predicted 201 / rc 0.
4. **Fix.** Use `--pid host` on both engines if the cluster allows it. Otherwise set a PID offset on the
   second-starting leg (decode here; the teammate's kit offsets the second prefill), with K larger than the
   highest PID the other leg reaches over the whole run (prefill ranks were 670-1420 at bring-up here; K = 30000;
   check `pid_max`). With more than two engines, one disjoint range per engine (0 / 30000 / 60000).
5. **Check at bring-up.** A cheap census (disjoint rank PIDs, each scheduler owning one `@hsa<pid>`) is worth
   running before the smoke request; it is a correctness guard against a failure that otherwise shows up later as
   KV-transfer 201. Only the forked ranks move: `exec` keeps the wrapper's PID.
6. **Decision rule.** Keep the fix if decode comes up on the first try with the other leg up, KV transfer
   failures are 0 and 201 count is 0 over a full benchmark. Do not bank a "fix" that passes once without a census
   (the GPU swap and legacy-on-v0.5.19 both passed once by PID-layout luck). Beyond that, polishing the census or
   the wrapper is not worth time: the checks are a minimum bar.

## Result

No throughput delta is claimed: this is a bring-up fix. The runs below are pass/fail.

Node placeholders: <node-C> and <node-D> = the September same-node nodes; <node-A> = a plain-ssh node where
`--pid host` was allowed; <node-B> = a cluster-managed node where it was denied; <pool-node> = a pool node used in
October.

| # | date | where / image | arm | outcome | status | evidence |
|---|---|---|---|---|---|---|
| 1 | 2026-09-22 | <node-C>, v0.5.19-dev | rounds 7/8: prefill GPU0-3 started first, decode GPU4-7 | prefill leg fails at RCCL init | info | experiment |
| 2 | 2026-09-22 | <node-C> | round 9: GPU sets swapped | both legs clear NCCL init (N=1); all schedulers then segfaulted (a separate node-specific finding) | rejected (retracted) | experiment |
| 3 | 2026-09-22 | <node-D> | round 15: same assignment as 7/8 | decode leg fails | info | experiment |
| 4 | 2026-09-22 | <node-D> | round 16: decode started only after prefill `/health` | both up, 0 NCCL errors | workaround (cause not found) | experiment |
| 5 | 2026-10-09 | <node-B>, v0.5.21 (Stage-1 c44a / c44c) | normal bring-up | decode died at `p2p.cc:256`, a retry came up (c44a: a1 died, a2 up) | info | experiment |
| 6 | 2026-10-10 | <node-A>, v0.5.19 sanity (R011) | default IPC, private PID, prefill up and idle | decode 0/4 (a1-a4), all rank0 | info | experiment |
| 7 | 2026-10-10 | <node-A> (R011 probes) | RCCL 4-proc default / legacy / P2P_DISABLE; torch nccl with the dead rank's full 67-var env; sglang PyNcclCommunicator; + MooncakeTransferEngine | all PASS; RCCL INFO preamble identical to a passing node | info | experiment |
| 8 | 2026-10-10 | <node-A> (R012) | `/proc/net/unix` census | `@hsa688/833/982/1135` = prefill DP0-3; decode rank0 = PID 688 in all 4 failures | info | experiment + code-read |
| 9 | 2026-10-10 | <node-B> (r012 / r013) | PID overlap vs none | a1 rank0 988 = prefill PID -> fail; a2 (688/827/976/1134) no overlap -> pass; r013 no overlap -> pass | info | experiment |
| 10 | 2026-10-10 | <node-A> (R012 test 1) | decode solo, prefill down, default env | pass first try (1/1) | info | experiment |
| 11 | 2026-10-10 | <node-A> (R011 a5) | legacy IPC on decode only | init passes; KV transfer fails (201 x2, 17 x3; `Failed to get kvcache` x66) | rejected | experiment |
| 12 | 2026-10-10 | <node-A> (R013, sanity-v0519-legacy) | legacy IPC on both legs, v0.5.19 | decode first try, KV fail 0, burst 64/64 (17.4 s) | rejected later (passed by PID-layout luck) | experiment |
| 13 | 2026-10-10 | <node-A> GPU7 (R014) | 2 MiB socket-squat test, `--network none` | control rc=0; prebind rc=1 "invalid argument"; prebind + legacy rc=0 (all as predicted) | info | experiment |
| 14 | 2026-10-10 | <node-B> (R016, E2b) | v0.5.21, legacy both legs, ROCm debug agent on | KV transfer 201 at first smoke | info | experiment |
| 15 | 2026-10-10 | <node-A> (R016 matrix) | {v0.5.21, v0.5.19} x {default, legacy} x {agent off, on} x {importer same/other GPU}, no model | 16/16 pass (test processes did not share PIDs) | info | experiment |
| 16 | 2026-10-10 | <node-A> (R017, sanity-v0519-pidhost) | `--pid host` both engines, default IPC | decode first try, KV fail 0, burst 64/64 (16.2 s); 8 schedulers each own one `@hsa<pid>`, 0 collisions | kept (where allowed) | experiment |
| 17 | 2026-10-10 | <node-A> e1a + <node-B> e2b2 (R020) | v0.5.21, legacy both legs, agent off | KV transfer 201 on both nodes; e1a prefill DP0 and decode DP0 both PID 973 | rejected | experiment + code-read |
| 18 | 2026-10-10 | <node-A> (R020 close) | two containers, exporter GPU4 -> importer GPU0 | legacy/private (PID 1 == 1) 201; legacy/host rc=0; default/private 201; default/host rc=0 | info | experiment |
| 19 | 2026-10-10 | <node-B> (R022) | `--pid host` | `authorization denied by plugin ...: --pid=host` | void (policy) | experiment |
| 20 | 2026-10-10 | <node-B> GPU4 -> GPU0 (R022) | pair test: control vs exporter offset K=30000 | control 201; offset (loop 7.9 s, PID 30010) rc=0, data OK both ways | kept | experiment |
| 21 | 2026-10-10 | <node-B> e1c / e2b4 / e2c (R023-R027) | `DECODE_PID_OFFSET=30000`, default IPC, private PID | decode first try 3/3; e1c ranks prefill [968 1112 1258 1413] / decode [30968 31107 31254 31407]; full AgentX runs with 201 = 0 and KV fail = 0 | kept | experiment |
| 22 | 2026-10-24 | teammate's 2P1D kit (second-hand) | prefill instance 1 burns 30,000 PIDs before start | two prefills with `--ipc host` on one node start cleanly (their note) | fixed (second-hand) | second-hand |
| 23 | 2026-10-21 | DCP4 decode kit and decode-only memory probes (two 4-GPU slots per node) | `PID_OFFSET=30000` on the second container (PD harness `DECODE_PID_OFFSET=30000`) | RCCL init `invalid argument` with equal PIDs; did not recur after the offset | fixed (mechanism not confirmed in those probes) | experiment |
| 24 | 2026-10-12..19 | teammate's 3P1D / mixed kits (second-hand) | per-instance offsets `PID_OFFSET` 30000 / 60000 | teammate census: only scheduler processes bind `@hsa<pid>`; instance 1's PID counter reached 34,141 after 12 h, below instance 2's 60000 range | fixed (second-hand) | second-hand |
| 25 | 2026-10-26 | <pool-node> | second 4-GPU RCCL server on GPU4-7 while GPU0-3 busy | `hipIpcGetMemHandle failed: invalid argument`, 4 attempts | open (cause not investigated) | experiment |

Runs with the fix that carried real workload (context only, not an effect of the fix): e1c AgentX C40 168,389 tok/s
total (21,049 per GPU), e2b4 C44 162,774 (20,347 per GPU), e2c C44 164,194 (20,524 per GPU), all with MAF 0,
Traceback 0, KV fail 0 and 201 / hipIpc fail 0 on both legs (one run each, simulated MTP acceptance 3.61).

Noise band / replicates: pass/fail counts are small (0/4 vs 1/1 for the arms on <node-A>; 3/3 first-try passes in
the PID-offset era). Mechanism confidence comes from the source reads plus the micro-tests whose control, trigger
and fix arms were predicted in advance. It does not come from the pass counts.

## Environment

See `items/env/environment.md`. In short: one node with 8 x MI355X (gfx950); host kernel 6.8.0-107-generic,
amdgpu 6.14.14; ROCm 7.2.0 (rocm-core 7.2.0-43, HIP 7.2.26015, ROCr 1.18); RCCL 2.27.7 (0d2c4fd); `${IMAGE}`
= SGLang v0.5.19-dev and then v0.5.21-based ROCm images + local patches, Mooncake faae8dd4 + a port of Mooncake
PR #4340. The HIP/ROCr libraries were byte-identical across the v0.5.19 and v0.5.21 images. Engines ran with
`--network host --ipc host --init` and a private PID namespace per container. KV went over HIP IPC (XGMI), with
`MC_TE_FILTERS=<non-existent device>` giving `Found 0 HCAs`. `pid_max` was 4,194,304 and the ephemeral port range
32768-60999.

## Watch out

- **A "race" that a retry fixes can be a deterministic collision.** Which PIDs the ranks get depends on how many
  processes and threads the container spawned before forking them. Retries, image changes and unrelated env
  changes shift the layout. That made the failure look like timing for ~2.5 weeks (rounds 7/8/15, c44a, c44c).
- **Probes with a different process layout cannot reproduce it.** The RCCL, torch, pynccl and Mooncake probes
  and the 16-cell IPC matrix all passed because their PIDs did not collide. Env bisection cannot find an identity
  collision. Add the production process layout (PIDs, namespaces) as a test axis.
- **Legacy IPC is not a fix.** It removes the export socket, but the CLR import guard still returns 201 on equal
  PIDs. The IPC mode must also match on both legs: legacy on decode only broke KV transfer. v0.5.19 + legacy
  passed by layout luck, v0.5.21 + legacy failed. Some upstream ROCm Dockerfiles set
  `HSA_ENABLE_IPC_MODE_LEGACY=1` (second-hand); do not take that as protection.
- **An N=1 success after a change is not a fix** for a non-deterministic failure (GPU swap, round 9). Repeat it,
  or vary only the suspected variable, and check the census.
- **The offset only moves later forks.** `exec` keeps the wrapper's PID, so the launcher keeps its low PID and
  only the forked rank processes move. Assert rank-PID disjointness at every bring-up. Pick K above the other
  leg's highest rank PID and below `pid_max`. The loop costs ~8-13 s.
- **`--pid host` limits.** It makes PIDs unique for our containers only. Another tenant's container on the same
  node with `--network host` and a private PID namespace could still collide (low odds, not observed). Inside
  the container, `pkill`/`kill` see host processes, and tini is not PID 1. A cluster may forbid it: we did not
  circumvent the policy.
- **Stale runbook text.** A mid-campaign runbook still says "legacy IPC on both legs = default fix". That was
  superseded the same day by the 201 finding. Read the latest working-process entry, not the runbook header.
- **Same class, other resources.** Fixed ports inside the ephemeral range collided across the legs the same day
  (handled by the parent node: fixed ports < 30000, port stride). The teammate's kit names RCCL shared-memory
  segments keyed by PID (with `--ipc host`) as its trigger. That mechanism is second-hand and was not checked by
  us, and the remedy is the same. Mooncake FABRIC mode (`MC_USE_HIP_IPC=0`, `pidfd_getfd` across PID namespaces)
  is a related hazard found by code read and not tested. A later pack-up (DCP4 kit, log read) found aiter's JIT
  build lock is PID-based too: two containers sharing one JIT cache dir "broke stale lock" and clobbered each
  other's builds; remedy there was one JIT dir per GPU slot, not a PID offset.
- **PIDs keep climbing at run time.** Choose offsets with headroom for the first leg's growth over a long run
  (teammate, second-hand: per-instance offsets 30000 / 60000; the 30000-offset instance's PID counter reached
  only 34,141 after 12 h, well below the 60000 band).
  For N > 2 engines on one node, give each a disjoint range (0 / 30000 / 60000).
- **Open.** The <pool-node> failure (row 25) has the same signature. Its cause was not investigated, so it is not
  attributed to PIDs. The 2026-09-22 solo-leg segfault on <node-C> is a separate, unexplained finding: do not
  merge it into this case. The upstream ROCm issue is drafted and **not posted**.
- **Simulated acceptance.** The full AgentX runs used `SGLANG_SIMULATE_ACC_LEN=3.61`. Their output text is not a
  correctness check. Smoke and coherence checks in the sanity rounds ran on short prompts.

## Open directions

GLM-5.2 results here are priors for one ROCm version and one container layout, not rules.

- **Not tried / not isolated.** The <pool-node> failure (row 25, status open) was never censused, so whether it
  is this collision is unknown. The DCP4 recurrence (row 23) was fixed by the offset without a census. The
  teammate's mechanism (RCCL shm names keyed by PID under `--ipc host`) was not checked by us. Mooncake FABRIC
  mode (`MC_USE_HIP_IPC=0`, `pidfd_getfd` across PID namespaces) is a hazard by code read only. The round-16
  start gate (neutral) was never removed in isolation. `--pid host` was validated on v0.5.19 only (N=1), and
  the ROCm issue draft was not posted, so no upstream fix is tracked.
- **When the conclusion could flip.** Both collision points are ROCm 7.2.0 code (ROCr `"\0hsa<pid>"` socket;
  CLR `owners_process_id` guard). A ROCm release that keys identity by a random token or PID-namespace inode
  (the draft's suggestion) would remove the need for an offset (inference). A cross-node-only deployment, a
  runtime with `--pid host` allowed, or engines in separate network/IPC namespaces do not hit it. A long-running
  leg whose PID counter climbs toward the other leg's offset band would collide again (inference; the teammate's
  30000-offset instance grew only ~4,100 PIDs in 12 h, second-hand), so census rank PIDs on long holds.
- **Structural alternative if this stalls.** Move the legs to different nodes: `shape-same-vs-cross-node`
  (cross-node RDMA cannot hit this and was +14-20 % on GLM-5.2), rather than fighting same-node identity; the
  parent `same-node-colocation` holds the port and IPC rules; `same-node-hip-ipc` covers the slow same-node KV path.
- **Cheap analysis before a GPU run.** Read ROCr `Runtime::IPCCreate` (runtime.cpp) for the socket name and CLR
  `hipIpcGetMemHandle` / `hipIpcOpenMemHandle` (hip_memory.cpp) for the same-PID guard in the target ROCm
  version, plus Mooncake's HIP transport choice. Search upstream: ROCm/rocm-systems#10609 (formerly rccl#2188,
  closed "Solved with pid fixes", second-hand) and newer issues for `hipIpcGetMemHandle invalid argument` /
  `hipErrorInvalidContext`. Read a `/proc/net/unix` `@hsa<pid>` census and the `[aiter] [pid=N]` log lines of a
  failing bring-up. If the source no longer keys by bare PID, the offset experiment is unnecessary; if the
  census shows a failing rank's PID in the other leg's list, the offset test (pair test, row 20) is decisive.

## Sub-items

**S1 - the start-order reading and the start gate (2026-09-22).** Starting both 4-GPU legs back-to-back on one
host made one leg die in `ncclCommInitRank`. Rounds 7/8 and 15 had the same GPU assignment, but a different leg
failed. Round 16 started decode only after prefill `/health` and both legs came up with zero NCCL errors. The
harness codified "leg 2 waits on leg 1's `/health`". The pack-up kept the root cause open ("nothing explains why
two concurrent inits collide"). In October the failure also happened with prefill already healthy and idle (4/4 on
<node-A>), so ordering cannot be the cause; c44a/c44c needed decode retries. The gate is harmless, but it is not the fix.

**S2 - retracted: "swapping GPU sets fixed it".** Round 9 swapped the prefill and decode GPU sets and both legs
cleared init. Round 15 on another node with the original assignment failed on the other leg. The round-9 note had
refused to bank an N=1 result; that caution was right.

**S3 - the probe matrix that passed (R011).** With prefill up on GPUs 0-3, every probe on GPUs 4-7 passed: RCCL
4-process init + 64 MiB all_reduce (default, legacy, `NCCL_P2P_DISABLE=1`), torch NCCL with the dead rank's full
67-variable env, sglang's `PyNcclCommunicator` (the failing call), and the same plus `MooncakeTransferEngine`. The
RCCL INFO preamble (RCCL 2.27.7, HIP 7.2.26015, ROCr 1.18, "Dmabuf feature disabled", same topology, 48 channels)
was identical to a passing node. Lesson: when probes pass and production fails, list structural differences
(process layout, PIDs, namespaces), not only env vars.

**S4 - export side: `@hsa<pid>` census and socket-squat test (R012, R014).** Source read (ROCr rocm-7.2.0
`runtime.cpp:1335-1482`, `Runtime::IPCCreate`): default dma-buf IPC creates a per-process fd broker bound to the
abstract socket `"\0hsa<getpid()>"` (`:1452`). A bind failure returns `HSA_STATUS_ERROR` (`:1466-1469`), which
surfaces as HIP "invalid argument". The name is still `"xhsa%i"` + PID on ROCr develop. On <node-A>,
`/proc/net/unix` listed `@hsa688/833/982/1135` = prefill DP0-3, and decode rank0 was PID 688 in all four failures
(only rank0 failed). The micro-test (`items/code/ipc_sockname.py`: hipMalloc 2 MiB + hipIpcGetMemHandle in a
`--network none` container) predicted and reproduced all three arms. A silent wrong-dma-buf in default mode was
judged negligible by code read: it would need name loss, a same-PID re-bind and a bit-identical exported VA.
Collisions fail loudly.

**S5 - import side: legacy IPC and the CLR same-PID guard (R016, R020).** Under legacy IPC there is no socket
(KFD `hsaKmtShareMemory`), so init passed, but KV import failed with 201. The suspects ruled out first-hand were
the ROCm debug agent (201 with the agent off) and the v0.5.21 HIP runtime (libamdhip64, libhsa-runtime64 and
rocm-core byte-identical across images). Source read (CLR rocm-7.2.0 `hip_memory.cpp:3355-3357`): the handle
stores `owners_process_id = getProcessId()`. At `:3381-3382`, `hipIpcOpenMemHandle` returns
`hipErrorInvalidContext` if that PID equals the importer's PID. This is the only 201 return in the function, and
the check is still on develop as of 2026-10-10. In e1a, prefill DP0 and decode DP0 both had PID 973. The
two-container PID-1/PID-1 table (row 18) closed it. Side finding of the same investigation (separate node
`same-node-hip-ipc` and Mooncake PR #4340): HIP opens interior-pointer handles at the allocation base, and
Mooncake faae8dd4 relocated with the registered pointer.

**S6 - `--pid host` (R017).** With PidMode=host on both engines and no legacy env, decode came up first try with
prefill up. The census showed 8 schedulers (host PIDs) each owning exactly one `@hsa<pid>` and 0 namespace-PID
collisions. Shutdown (SIGTERM -> SIGQUIT -> kill_process_tree) behaved the same. Tally on <node-A> (v0.5.19):
default + private PID 0/4, default + `--pid host` 1/1, legacy both legs 1/1.

**S7 - PID offset and census gate (R022-R027).** The cluster's docker authorization plugin denied `--pid=host`.
The decode container now forks K=30000 throwaway subshells before `exec`. Rank schedulers forked later get
PIDs > K (e1c: prefill 968-1413, decode 30968-31407; e2b4: 673-1118 / 30673-31112). The pair test gave control 201
and offset rc=0. The pipeline hard-stops before the smoke request if scheduler rank PIDs overlap or cannot be
found (`items/code/pidcensus.sh`, line `rank-PID overlap prefill/decode: none`). In the PID-offset era decode came
up on the first try in all 3 passes. The decode retry (up to 3 times, prefill not restarted) stayed in the
harness as a backstop.

**S8 - teammate's kit, two prefills on one node (second-hand).** The kit runs two TP4 prefill instances on one
node with `--ipc host`. Its README says two engines started side by side fail in `ncclCommInitRank` with
`HIP failure: 'invalid argument'`, and attributes this to RCCL shared-memory segments named after PIDs. Its
`worker.sh` makes prefill instance 1 burn 30,000 PIDs before `exec` (the same loop as ours). Our mechanism (ROCr
socket, CLR guard) differs from their stated one. Neither was tested in their layout. The remedy covers both.

**S9 - open: pool-node failure (2026-10-26).** A second 4-GPU RCCL server on GPU4-7 failed four times with
`hipIpcGetMemHandle failed: invalid argument` while GPU0-3 were in use. The cause was not
investigated (no census taken).

**S10 - upstream issue draft (not posted).** A ready draft for ROCm/rocm-systems (clr hipamd) documents
`hip_memory.cpp:3355/3381-3382`, a ~60-line ctypes repro (`items/code/ipc_xcontainer.py`) with the 4-row table,
the PD-framework impact and the `--pid host` workaround. It suggests a per-process random token, or the
PID-namespace inode + PID, as the identity, and the same for the ROCr socket name. Upstream rocm-systems#10609
(formerly rccl#2188) has the same signature and was closed "Solved with pid fixes" (second-hand).

**S11 - later recurrence (2026-10-21).** The DCP4 decode kit and its decode-only memory probes (two 4-GPU
slots per node) hit RCCL init `invalid argument` when two containers started ranks with equal PIDs. A
`PID_OFFSET=30000` burn before `exec` fixed it ("did not recur after"); the collision mechanism was not
re-confirmed with a census in those probes. The teammate's 3P1D kit uses one offset per instance (30000,
60000) and reports (second-hand) that only scheduler processes bind `@hsa<pid>`.

## Sources

- pack-up samenode-p4d4 agentx-c40 (2026-09-22): notes "Retracted conclusions" 2, working_process rounds 15-17,
  open questions.
- project handbook snapshot (same-node P4D4, 2026-10-19): "The three same-node fixes".
- pack-up samenode-v0521 agentx-c44 (2026-10-10): working_process R011-R017, R020, R022-R027; notes item 5;
  patches README section 3; environment; REPRODUCE section 2-3; runbook v2 "Same-node IPC"; diag scripts
  (ipc_sockname, ipc_xcontainer, pidoffset_exec, run_pidoffset); harness tools pidcensus, pipeline census gate;
  diag ROCm CLR PID-guard issue draft; log excerpts (e1a 201, e2b3 pid-host denied, e1c/e2b4 key lines).
- pack-up v0521-1p1d agentx-c44 (2026-10-12): working_process R001 side finding (c44a decode retry).
- pack-up llrepro-pp4-dpa4 (2026-10-24): teammate kit README note 4 and engine worker script (second-hand).
- pack-up llrepro-k3-mtp (2026-10-26): notes, pool-node `hipIpcGetMemHandle` failure.
- pack-up dcp4-pd (2026-10-22) notes sections 2-3; pack-up dcp4-decode-gmu (2026-10-23) process step 2.
- teammate's 3P1D result note (section 4.12) and mixed-correctness README (second-hand).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/decode-pid-offset.patch` (unreleased historical overlay, diff or raw log).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/ipc_xcontainer.py.txt`](items/code/ipc_xcontainer.py.txt)

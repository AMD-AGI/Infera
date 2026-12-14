# Same-node P and D containers: PID, port and IPC collisions

## Purpose

This node covers what breaks when two engine containers of one PD deployment run on the **same node**: a prefill
leg and a decode leg (the "same-node 1P1D" shape, e.g. prefill GPU0-3 / decode GPU4-7 of one 8-GPU node), or two
prefill instances on one node. The containers share the host network namespace (`--network host`), usually the
IPC namespace (`--ipc host`), the node's single IP, and the filesystem. Each still has its own private PID
namespace (the docker default). Every identity that a cross-node deployment gets for free (node name, IP, port
block, PID, cache dir) now has to be made unique by hand.

It is a bring-up pitfall, not a throughput lever. No throughput delta is claimed anywhere in this branch. On
GLM-5.2 it cost about 2.5 weeks of misreading (2026-09-22 to 2026-10-10) before the main failure was explained.

Transferability:
- **[agnostic]** for the rule and the checklist: list every per-process / per-instance identity (port blocks,
  ephemeral ports, PIDs, abstract sockets, shm names, cache dirs, harness uniqueness checks), make each one
  disjoint across co-located containers, and assert it at every bring-up.
- **[specific: SGLang]** for the port numbers (`--port + 233` derived block).
- **[specific: ROCm 7.2.0]** for the PID collision points (ROCr `@hsa<pid>` socket, CLR same-PID guard 201);
  details in the child handoff `samenode-pid-collision`.

Takeaway for a new model: if you co-locate legs, apply the whole checklist below before the first launch:
(1) a PID strategy (`--pid host` on both engines, or a PID offset on the second container), (2) an engine port
stride of 256 between instances, (3) every fixed service port below the kernel's ephemeral port range,
(4) the same IPC mode on both legs, (5) one JIT/compile cache dir per role, (6) a harness that accepts two rows
on one node and IP, and mirrors the port stride in every place that derives a URL. If an init failure "goes away
on retry", treat it as an identity collision until a census of PIDs and ports says otherwise. Also note: the
same-node shape itself was later abandoned on GLM-5.2 because its KV path (HIP IPC over XGMI) was much slower in
production than cross-node RDMA (see `shape-same-vs-cross-node`); co-location is still needed for multi-instance
kits (two prefills per node, decode-only probes).

## Tree position

- Parent handoff: `ops` (Operations: bring-up, images, nodes, hygiene), under `root`.
- Child handoffs:
  - `samenode-pid-collision` (Case: the same-node 'RCCL init race' was a PID-namespace collision (ROCr
    @hsa<pid> socket, CLR same-PID guard)).
- Sub-items covered inline (this node has no inline sub-nodes in the tree; the following items come from this
  node's own evidence, see "Sub-items"): C1 harness topology uniqueness check; C2 SGLang derived port block and
  the port stride; C3 the stride mirrored in the benchmark client; C4 fixed ports inside the ephemeral range;
  C5 a teammate's internal-DP-event vs KV-publisher port collision (second-hand); C6 the `/health` start gate;
  C7 per-role JIT cache; C8 node-IP hairpin; C9 shared IPC namespace and NodePort range (watch item).
- Cross-links (edges from the tree):
  - `related -> samenode-pid-collision`: the child; the PID collision case and its fix.
  - `related -> same-node-hip-ipc`: the same-node KV path (Mooncake HIP transport over XGMI), whose import hits
    the CLR 201 guard, and its unexplained slowness.
  - `related -> shape-same-vs-cross-node`: why the same-node shape was dropped for throughput (KV path).
  - Also relevant (not edges): `jit-cache-warmup` (per-role / per-slot JIT caches and stale aiter locks),
    `gpu-nic-numa-selection` (two prefill workers per node: isolated ports/IPC/caches, NIC map),
    `shell-harness-traps`.

## How to run

There is no single knob: co-location usually needs most of the items below. The decision guide says which item
applies when; the procedure gives a suggested order; `items/command` has the port plan, the port preflight, the
hairpin check, the ordered launch and the post-bring-up assertions; the PID fix and its census live in the child
`samenode-pid-collision`. Treat the table and the procedure as a checklist that saves bring-up time, not as a gate:
skip items that cannot apply on your node (e.g. step 6 is moot with `--pid host` on both engines), and do not
spend effort polishing trivia. The items that protect correctness are the PID strategy, the IPC mode and the
zero-error assertions after bring-up.

### Decision guide (which item applies when, in what order)

Plan them before the first co-located launch (a cold launch costs a full JIT / graph-capture warm-up, see
`jit-cache-warmup`); the order below is the order a launch hits them.

| step | applies when | symptom if missing | fix (knob) | evidence on GLM-5.2 | where |
|---|---|---|---|---|---|
| 1 | harness validates topology rows | launcher refuses: `node and data_ip must be unique` | accept two rows with the same node + IP; reject only an exact duplicate `(role, node, ip)` row | experiment | C1 |
| 2 | two SGLang servers on one host | second/first leg dies: `zmq.error.ZMQError: Address already in use (addr='tcp://127.0.0.1:29236')`, or `port_base at 27436 is not available` | `ENGINE_PORT_STRIDE=256` (`--port` of instance i = base + 256*i) | experiment + code-read | C2 |
| 3 | the client / router derives worker URLs itself | client addresses the wrong port for the decode leg | mirror the stride in every URL derivation | code-read | C3 |
| 4 | any fixed port, both legs share the host network namespace | second-starting leg fails deterministically: `scheduler_input_port at 39595 is not available in 30 seconds` | all fixed ports < 30000 (below `ip_local_port_range` 32768-60999 and the reserved 30000-32767), `port_preflight` before launch | experiment | C4 |
| 5 | extra service ports (KV-event publisher, etcd, router) next to engine-internal ranges | `Address already in use` after HTTP health already passed | exclude the engine-internal ranges from the dynamic allocator (`INFERA_NODEPORT_RANGE` exclusion widened to 25000-32767); readiness = etcd registration, not HTTP health | second-hand (teammate experiment; full rerun with the fix not done) | C5 |
| 6 | always (PIDs) | RCCL init `hipIpcGetMemHandle failed : invalid argument` in one leg, or KV transfer `hipIpcOpenMemHandle ... 201` | `docker run --pid host` on both engines, or `DECODE_PID_OFFSET=30000` on the second container; census gate | experiment + code-read | child `samenode-pid-collision` |
| 7 | IPC mode | legacy IPC on one leg only: init passes, KV import fails (201 / 17) | same IPC mode on both legs; legacy IPC is not a fix for step 6 | experiment | child |
| 8 | JIT / compile caches | two containers write one cache dir (first-compile race; later: aiter "broke stale lock" clobbering) | one cache root per role / GPU slot (`AITER_JIT_CACHE_ROOT`) | design rule + log read | C7, `jit-cache-warmup` |
| 9 | start order | (historical) one leg died at RCCL init | `SAME_NODE_START_GATE=health`: harmless, not sufficient; keep a decode retry as backstop | experiment (N=2 refuted it as a fix) | C6 |
| 10 | Mooncake handshake to the node's own primary IP | handshake `Connection refused` on a node whose host firewall blocks hairpin to its primary IP | test a plain socket connect to the advertised `HOST_IP` from the same host before blaming the transfer engine | experiment | C8 |

### Procedure on a new model / new node (suggested order; commands in `items/command`)

0. **Analyse before the first GPU launch** (cheap; see `## Open directions` for the full list): first ask
   whether co-location is needed at all (on GLM-5.2 the same-node shape lost on KV transfer, see
   `shape-same-vs-cross-node`); then read the engine's port derivation and the node's port / PID limits, and
   census the identities of one already-running leg. If the planned ports and PIDs are disjoint on paper, the
   first launch is a confirmation, not a search.
1. **Read the node.** `sysctl net.ipv4.ip_local_port_range`, `cat /proc/sys/kernel/pid_max`, whether the cluster
   allows `--pid host` (try it on a throwaway container; a docker authorization plugin may deny it).
2. **Plan ports.** Pick every fixed port below the ephemeral range and below any reserved / NodePort range. For
   each engine instance i: `--port = ENGINE_PORT_BASE + 256*i`. The engine's derived block is `--port + 233` to
   `--port + 233 + 6 + dp` (DP4: 11 ports); dist-init sits at `--port + 233`. Re-derive this block for a new
   engine version by reading `server_args.py` (`ZMQ_TCP_PORT_DELTA`, `NUM_DERIVED_PORTS`); the numbers here are
   SGLang v0.5.19-v0.5.22 as observed.
3. **Mirror the stride** in every place that builds a worker URL (launcher, benchmark client, router config).
4. **Choose the PID strategy** (child `samenode-pid-collision`): `--pid host` on both engines if allowed;
   otherwise a PID offset (K = 30000) on the second-starting container, one disjoint range per extra instance
   (0 / 30000 / 60000).
5. **Same IPC mode on both legs**; keep the default (dma-buf) mode.
6. **One JIT cache root per role** (or per GPU slot), seeded by copy, never shared live.
7. **Preflight before launch:** every fixed port < 30000 and not listening (`ss -Htln`); `HOST_IP` reachable from
   the same host; GPUs idle.
8. **Launch leg 1, wait for `/health`, launch leg 2** (gate kept as harmless ordering). The October harness then
   settled 120 s (`DECODE_SETTLE_S`) and allowed 3 decode attempts (a1-a3, 60 s apart) without restarting prefill
   as a backstop; with the PID offset in force decode came up on the first try 3/3 (child).
9. **Assert after bring-up:** PID census shows disjoint scheduler rank PIDs (child's `pidcensus.sh`); no
   `Address already in use`, no `hipIpc` error in either log; smoke request moves KV (no `Failed to send kv
   chunk` / `Failed to get kvcache`).
10. **Decision rule (correctness):** treat the co-located stack as good when both legs come up on the first try
    and a full benchmark ends with KV-transfer failures = 0 and `hipIpc*` errors = 0 on both legs. Be wary of a
    configuration that passed once without the census and port preflight: two "fixes" on GLM-5.2 passed once by
    luck.

## Result

No throughput delta: every row is a bring-up pass/fail. Run labels are internal round ids (e.g. "round 6" =
the 6th bring-up round of the September same-node campaign; "R015" = working-process entry 15 of the October
v0.5.21 same-node campaign).

| # | date | item | arm / reference | outcome | status | evidence |
|---|---|---|---|---|---|---|
| 1 | 2026-09-22 | C1 topology check | repo `topology.py` vs relaxed copy | repo rc=1 `node and data_ip must be unique`; relaxed rc=0; exact duplicate row still rc=1; missing decode still rc=1 | fixed | experiment |
| 2 | 2026-09-22 | C2 port block (round 6) | engine ports 29001 / 29002 (stride 1) | prefill died: `zmq.error.ZMQError: Address already in use (addr='tcp://127.0.0.1:29236')`; derived blocks overlapped 9 of 10 ports | fixed by `ENGINE_PORT_STRIDE=256` (29001 / 29257) | experiment + code-read |
| 3 | 2026-09-22 | C2 (round 7) | stride 256 | no ZMQ collision; next failure was the RCCL init one (child) | fixed | experiment |
| 4 | 2026-09-22 | C3 client mirror | `agentx_env.py` re-derives URLs from `ENGINE_PORT_BASE + index` | patched to `+ index * ENGINE_PORT_STRIDE` | fixed | code-read |
| 5 | 2026-09-22 | C6 start gate (round 16) | decode started by hand after prefill `/health` | both legs up, 0 NCCL errors | workaround | experiment |
| 6 | 2026-09-23 | C6 start gate | gate fired automatically (2 bring-ups) | decode still died 2/2; manual decode retry ~9 min and ~17 min after prefill healthy: up 2/2 | not sufficient (later explained by PIDs, child) | experiment |
| 7 | 2026-09-22 | C8 hairpin | plain socket connect to the node's primary IP from the same node | refused on one node (host firewall); 127.0.0.1 and the RoCE IP worked; the planned target node allowed it (node/IP attribution in the note is ambiguous) | info | experiment |
| 8 | 2026-10-10 | C4 ephemeral range (R015) | fixed ports engine 39101/39357 + derived blocks, router 38100, bootstrap 38198, kv-events 35657, snapshot 38901 (all inside 32768-60999) | decode a1, a2 failed deterministically: `scheduler_input_port at 39595 is not available in 30 seconds`; 39595 held by prefill `scheduler_DP0_TP0` as one of ~20 OS-assigned ports | fixed | experiment |
| 9 | 2026-10-10 | C4 interim | `ENGINE_PORT_STRIDE=22000` (decode 61101, derived block 61334-61344 above the range) | decode a4 up | superseded | experiment |
| 10 | 2026-10-10 | C4 final | all fixed ports < 30000: etcd 24501/24502, router 28100, engines 29101/29357, bootstrap 28198, kv-events 25657, snapshot 28901; `port_preflight` (33 ports) | used for all later same-node rounds (e1c / e2b4 / e2c full AgentX runs) | kept | experiment |
| 11 | 2026-09-28 | C5 teammate, extra prefill worker | internal DP event ports 25539-25546 vs external KV publisher 25541 | `Address already in use` after HTTP health passed; fix = allocator exclusion 25000-32767 + pre-load port check + etcd-registration readiness; the fix's layout checks and registration-readiness check passed, the full B6 rerun did not run (allocation preempted) | fixed (not exercised end-to-end, second-hand) | second-hand |
| 12 | 2026-10-20 | C2 teammate 2P1D v0.5.22 | two prefills at 27201 / 27202 | `port_base at 27436 is not available`; fixed with `PREFILL_PORT + 256*i` | fixed (second-hand) | second-hand |
| 13 | 2026-09-22 .. 2026-10-10 | PID collision | see child | `DECODE_PID_OFFSET=30000`: decode first try 3/3, 201 = 0, KV fail = 0 over full AgentX runs | kept | experiment + code-read |
| 14 | 2026-09-22 | C9 `--ipc host` + shared NodePort range | 30000-32767 for both legs | no collision observed; dynamic-port de-confliction not verified | open | code-read |

### Children's headline results

| child | what it established | fix kept | key numbers | status |
|---|---|---|---|---|
| `samenode-pid-collision` | the same-node "RCCL init race" was a PID collision: ROCr binds abstract socket `\0hsa<pid>` (export side, shared network namespace); CLR `hipIpcOpenMemHandle` returns 201 when exporter PID == importer PID (import side) | `DECODE_PID_OFFSET=30000` (where `--pid host` is denied); `--pid host` on both engines validated where allowed | default IPC + private PID: decode 0/4; `--pid host`: 1/1; PID offset: 3/3 first try; socket-squat test control rc=0 / prebind rc=1 / prebind+legacy rc=0 | fixed |

Context only (not an effect of any item here): with all fixes in force, the same-node v0.5.21 P4D4 runs were
e1c AgentX C40 21,049 tok/s per GPU, e2b4 C44 20,347, e2c C44 20,524 (one run each, simulated MTP acceptance 3.61).

Noise band / replicates: pass/fail counts are small (N = 1-4 per arm). Confidence in C2 and C4 comes from the
error strings naming the exact port and a code / `ss` read showing who owned it; it does not come from the counts.

## Environment

See `items/env/environment.md`. In short: one node with 8 x MI355X (gfx950), prefill GPU0-3 / decode GPU4-7,
each leg TP4 with 4 attention-DP ranks, decode EAGLE 5/1/6 with simulated acceptance 3.61; GLM-5.2-MXFP4 at
`${MODEL_DIR}`, fp8_e4m3 KV; `${IMAGE}` = SGLang 0.5.19.dev20260917 (a9fb1c3238) ROCm image + local patches
(September) and SGLang v0.5.21-based ROCm 7.2.0 image + local patches with Mooncake faae8dd4 + a port of Mooncake
PR #4340 (October); a teammate's v0.5.22 2P1D kit (second-hand). Containers ran `--network host --ipc host
--init`, private PID namespace. Node: ephemeral ports 32768-60999, reserved 30000-32767, `pid_max` 4,194,304.

## Watch out

- **Same class, many resources.** Every failure in this branch is one shared-namespace identity collision:
  ports (derived block, ephemeral, publisher), PIDs (abstract socket, same-process guard), cache dirs, harness
  uniqueness checks. Fixing one exposes the next (round 6 port -> round 7 RCCL). Enumerate them all up front.
- **The ephemeral-port collision is deterministic for the life of the first leg** and depends on which ports
  the first leg's process happened to get. An earlier campaign on another node was "lucky" with ports in the
  same range. Read `ip_local_port_range` on every node; do not copy port numbers from a kit run elsewhere.
- **Adjacent example ports are not safe.** An example kit's default 30000/30001 spacing (one apart) was misread as
  safe, although the kit's own launcher warns the second leg can die with `port_base at N is not available`; SGLang
  reserves a block 233 ports above `--port` (more with DP attention), so instances need a stride.
- **Derived values must be changed everywhere.** The launcher and the benchmark client derived the engine URL
  independently; changing one sends traffic to the wrong port.
- **The `/health` start gate is not a fix.** It fired and decode still died (N=2). Two by-hand retries after 9 and
  17 min passed, but "wait N minutes" was never encoded: the distinguishing test (repeat retries at a fixed short
  settle) was not run, and the cause turned out to be PIDs (child). The harness comment in `items/code`
  still says "race": that wording is superseded.
- **HTTP health is not readiness.** A teammate's extra worker passed HTTP health and then died on a port bind
  in a later stage; readiness should include registration (etcd) and a port check before model load.
- **Hairpin.** Per the source note, Mooncake connects to the literal advertised `HOST_IP` for same-host peers (the
  note gives no code location; not re-verified by a code read here); on a node whose host firewall blocks connects
  to its own primary IP, the KV handshake would then fail regardless of transport. The source note
  is ambiguous about which IP was tested on which node; treat it as "check per node".
- **Same-host RDMA between two different NICs passed no traffic** in a perftest on two nodes; same-device
  loopback did. Same-node KV therefore rode HIP IPC (see `same-node-hip-ipc`), not RDMA.
- **Open.** Whether the dynamic allocator de-conflicts its ports between two co-located legs sharing
  `INFERA_NODEPORT_RANGE=30000-32767` was not verified (suggested mitigation if bind errors appear: split the
  range per role, 30000-31383 / 31384-32767; not tried). A pool-node failure with the RCCL signature (child, row
  25 there) was not investigated.
- **Simulated acceptance.** The same-node runs used `SGLANG_SIMULATE_ACC_LEN=3.61`; their output text is not a
  correctness check.

## Open directions

GLM-5.2 results here are priors from one cluster, not rules. Not tried or not isolated:
- C9: dynamic-port de-confliction of two legs sharing `INFERA_NODEPORT_RANGE=30000-32767` not verified; the
  per-role split 30000-31383 / 31384-32767 not tried. C5 (teammate fix) never ran a full benchmark.
- C6: settle time vs chance in the decode retry not isolated (largely moot once PIDs were explained, child).
- C8: which node / IP refused is ambiguous; the Mooncake same-host connect path was not code-read.
- Stride 256 holding while dp < ~16 is an inference, not tested.
Could flip (inference): another engine / version derives a different port block; another `ip_local_port_range`
moves the safe fixed-port window; `--pid host` allowed, or a ROCm / CLR without PID-keyed identities, may make the
PID offset unnecessary (child); where same-node KV is fast, the same-node shape itself may pay again.
If co-location stalls: separate nodes over RDMA rail i <-> i (`shape-same-vs-cross-node`, +14-20 % on GLM-5.2),
or revisit instance count / P:D ratio (`shape-pd-ratio-instances`); same-node KV path: `same-node-hip-ipc`.
Cheap analysis before a GPU launch:
- Code (LSP / serena): SGLang `server_args.py` port derivation (`ZMQ_TCP_PORT_DELTA`, `NUM_DERIVED_PORTS`), harness
  `tools/topology.py:load()` and every URL derivation (`tools/agentx_env.py:load_topology`). Disjoint computed
  blocks below the ephemeral range make a port experiment unnecessary.
- Node: `ip_local_port_range`, `pid_max`, whether `--pid host` is allowed.
- Upstream: ROCm / CLR issues on `hipIpcOpenMemHandle` 201 / same PID (GLM-5.2: issue drafted, not posted, child);
  Mooncake HIP IPC PRs (GLM-5.2: #4340).
- Census: `ss -Htlnp` in each container and the `@hsa<pid>` census in `/proc/net/unix` (child); an `Address
  already in use` on a port owned by the other leg is decisive.

## Sub-items

**C1 - harness topology uniqueness check (2026-09-22).** The launcher's `tools/topology.py:load()` raised on
`node in nodes or data_ip in ips`. One host has one node name and one IP, so a prefill row and a decode row on
the same node could not both load. The patch rejects only an exactly duplicated `(role, node, data_ip)` row and
keeps the row-index numbering, because every port the launcher derives comes from the row index. All harness
changes defaulted to the cross-node behaviour (stride default 1, gate fires only when a node repeats).
Patch: `items/code/samenode-harness.patch`.

**C2 - SGLang derived port block and the port stride (2026-09-22; teammate 2026-10-20).** Code read
(`server_args.py:836,846-861`, v0.5.19-dev): SGLang offsets `--port` by a fixed `ZMQ_TCP_PORT_DELTA` and reserves
`port_base+0..NUM_DERIVED_PORTS-1` (6, or 6 + dp_size on the rust path). The launcher handed out
`ENGINE_PORT_BASE + index`, so the legs got 29001 / 29002 and their blocks overlapped 9 of 10 ports. Fix:
`ENGINE_PORT_STRIDE=256` on the engine port only (prefill 29001, decode 29257). The October log
(R015) shows the layout: engine 39357 -> dist_init 39590, port_base 39591, scheduler_input = port_base + 4 =
39595, i.e. the block starts at `--port + 233`. A teammate hit the same with two prefills at 27201 / 27202 on
v0.5.22 (`port_base at 27436 is not available`; "DP attention occupies 11 ports from `--port + 233` at DP4") and
used stride 256 too (second-hand). Inference, not tested: stride 256 leaves room for `233 + 7 + dp` ports, so it
holds while dp stays below about 16.

**C3 - stride mirrored in the client (2026-09-22).** `tools/agentx_env.py:load_topology` independently rebuilt
each worker URL from `ENGINE_PORT_BASE + index`; it now multiplies by `ENGINE_PORT_STRIDE`.

**C4 - fixed ports inside the ephemeral range (R015, 2026-10-10).** All fixed ports of that campaign lay in
32768-60999. Decode failed twice in a row with `scheduler_input_port at 39595 is not available in 30 seconds`.
Inside the decode container `ss -ltn` showed 39595 LISTEN with no PID (owned outside its PID namespace); inside
the prefill container it belonged to `sglang::scheduler_DP0_TP0`, which held ~20 OS-assigned ports (Mooncake TE /
zmq / torch). The second-starting leg's fixed ports landed on the first leg's ephemeral sockets. Interim fix:
`ENGINE_PORT_STRIDE=22000` (decode 61101, block 61334-61344 above the range). Final fix: every fixed port < 30000
and a `port_preflight` that checks 33 ports are < 30000 and not listening before launch (see `items/command`).

**C5 - teammate: KV publisher port inside the engine's internal range (2026-09-28, second-hand).** Adding a
second prefill worker: SGLang's internal DP event ports 25539-25546 included the external KV publisher port
25541. HTTP health passed first; the router-side publisher then failed with `Address already in use`. The fix
widened the dynamic allocator's exclusion to 25000-32767, added a port-availability check before model load and
required etcd registration for readiness. Per the teammate's note the conflict reproduced reliably before the fix,
and after it the 8 layout checks and the registration-readiness check passed; the full B6 run with the fix did not
run (the allocation was preempted). Second-hand, not checked here.

**C6 - the `/health` start gate (2026-09-22 / 09-23).** Knobs `SAME_NODE_START_GATE=health|off` (default health)
and `ENGINE_START_STAGGER_S` (default 0). It reproduced the by-hand round-16 success, then failed twice
when fired automatically. It stayed in the harness as harmless ordering; the real cause (PIDs) is the child.

**C7 - per-role JIT cache (2026-09-22).** The launcher bind-mounts `${AITER_JIT_CACHE_ROOT}/<image key>`, which
was per machine in every cross-node run. With both legs on one host they would share one dir and could race on
first compile, so the config gives each role its own root. A later pack-up (log read, see child) found aiter's
JIT build lock is PID-based, and two containers sharing one dir "broke stale lock" and clobbered each other's
builds; the remedy there was one JIT dir per GPU slot.

**C8 - node-IP hairpin (2026-09-22).** While debugging a same-host Mooncake handshake `Connection refused`, a
plain socket test showed that on one node a listener on 0.0.0.0 could not be reached via the node's own primary
IP (127.0.0.1 and the RoCE IP worked); the note attributes it to host iptables, not Mooncake. Per the same note,
SGLang advertises the handshake endpoint as `HOST_IP` and Mooncake connects to that literal IP for same-host peers
(stated without a code location; not re-verified here). The note records that the planned target
node allowed the connect. Its attribution is ambiguous: the refusing node is named as a node on which the
same-node deployment later came up, while the IP quoted is the other node's. Treat it as a per-node check.

**C9 - shared IPC namespace and NodePort range (watch item, 2026-09-22).** `--ipc host` shares SysV IPC and
`/dev/shm` between the two containers. Both legs draw dynamic ports from `INFERA_NODEPORT_RANGE=30000-32767`
while their fixed ports are distinct per row. No collision was observed; de-confliction was not verified.

## Sources

- pack-up samenode-p4d4 agentx-c40 (2026-09-22): patches README (three harness diffs), working_process rounds 6, 7
  and 16, analysis "harness_samenode" (topology, per-role AITER cache, shared-IPC watch item), analysis
  "mooncake_samehost" (node-IP hairpin, same-host RDMA perftest), key log excerpts.
- pack-up samenode-triton-idxshare c40-full (2026-09-23): notes "start gate not sufficient", REPRODUCE.
- pack-up samenode-v0521 agentx-c44 (2026-10-10): working_process R015-R017, notes items 5-6, REPRODUCE
  prerequisites, harness `run.v2` (`leg_ports`, `port_preflight`), configs (fixed ports), environment.
- project handbook snapshot (same-node P4D4, 2026-10-19): "The three same-node fixes".
- patch inventory (2026-10-27): I03 and I06.
- teammate notes (second-hand): router-capacity campaign B6 start-up failure (2026-09-28); 2P1D v0.5.22 log
  (2026-10-20, 15:40 entry); config comparison v0.5.19 vs v0.5.21.
- child handoff `samenode-pid-collision`.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/samenode-harness.patch` (unreleased historical overlay, diff or raw log).

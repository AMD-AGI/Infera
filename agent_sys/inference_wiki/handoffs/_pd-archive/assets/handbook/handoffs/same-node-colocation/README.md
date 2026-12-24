# Same-node P and D containers: PID, port and IPC collisions

Successful corrected co-location procedure.

This node covers what breaks when two engine containers of one PD deployment run on the **same node**: a prefill leg and a decode leg (the "same-node 1P1D" shape, e.g. prefill GPU0-3 / decode GPU4-7 of one 8-GPU node), or two prefill instances on one node. The containers share the host network namespace (`--network host`), usually the IPC namespace (`--ipc host`), the node's single IP, and the filesystem. Each still has its own private PID namespace (the docker default). Every identity that a cross-node deployment gets for free (node name, IP, port block, PID, cache dir) now has to be made unique by hand.

It is a bring-up pitfall, not a throughput lever. No throughput delta is claimed anywhere in this branch. On GLM-5.2 it cost about 2.5 weeks of misreading (2026-09-22 to 2026-10-10) before the main failure was explained.

Transferability: - **[agnostic]** for the rule and the checklist: list every per-process / per-instance identity (port blocks, ephemeral ports, PIDs, abstract sockets, shm names, cache dirs, harness uniqueness checks), make each one disjoint across co-located containers, and assert it at every bring-up. - **[specific: SGLang]** for the port numbers (`--port + 233` derived block). - **[specific: ROCm 7.2.0]** for the PID collision points (ROCr `@hsa<pid>` socket, CLR same-PID guard 201); details in the child handoff `samenode-pid-collision`.

## Source and conditions

Original recorded handoff: `same-node-colocation`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| C2 | 9/10 ports overlapped at stride 1; no round-7 ZMQ collision with stride 256 |  |
| C4 | R015 ephemeral collision at 39595; moved fixed ports below 30000, preflighted 33 ports |  |
| PID offset 30000 | Decode first try 3/3 with no 201 or KV failures ([matched pair and controls](../samenode-pid-collision/README.md)) | default IPC + private PID: decode 0/4 |
| C5 teammate extra prefill worker | internal DP event ports 25539-25546 vs KV publisher 25541: Address already in use after HTTP health |  |

## Procedure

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

## Applicability

This is a bring-up procedure with no throughput claim. It was validated on one node with 8 x MI355X (gfx950), prefill GPU0-3 and decode GPU4-7, each leg TP4 with four attention-DP ranks, running GLM-5.2-MXFP4 with decode EAGLE 5/1/6 under simulated acceptance 3.61, on SGLang v0.5.19 and v0.5.21-based ROCm images with Mooncake and containers started with `--network host --ipc host --init` and private PID namespaces. The checklist applies to any co-located PD legs or multi-instance kits; the port arithmetic is SGLang v0.5.19-v0.5.22 and the PID collision points are ROCm 7.2.0. On GLM-5.2 the same-node shape itself was later dropped because its KV path was slower than cross-node RDMA.

## Watch out

1. Every failure was one shared-namespace identity collision: the SGLang port block derived at `--port + 233`, ephemeral and publisher ports, PIDs (ROCr `@hsa<pid>` socket, CLR same-PID guard 201), cache dirs and harness uniqueness checks. Fixing one exposed the next, so enumerate all of them before the first launch.
2. Adjacent engine ports overlap the derived blocks, including an example kit's 30000/30001 spacing. Use a stride of 256 per instance and mirror it in every URL derivation (launcher, benchmark client, router).
3. Fixed ports inside the ephemeral range collide with the first leg's OS-assigned sockets, deterministically for the life of that leg. Read `ip_local_port_range` on every node, keep fixed ports below 30000 and preflight them with `ss`; do not copy port numbers from a kit run elsewhere.
4. The `/health` start gate and decode retries looked like fixes in one or two runs but were not; the cause was PIDs (`samenode-pid-collision`). Census PIDs and ports before calling a failure a race.
5. HTTP health is not readiness: a teammate's extra prefill worker passed health and then failed a port bind. Include registration (etcd) and a port check before model load in readiness.
6. Keep the IPC mode identical on both legs, because legacy IPC on one leg broke KV import (201 / 17). Give each role or GPU slot its own JIT cache dir, because aiter's JIT build lock is PID-based.
7. Check per node that a plain socket connect from the host to its advertised `HOST_IP` works: Mooncake reportedly connects to that literal IP for same-host peers (not re-verified by a code read), and some hosts refuse such hairpin connects. Same-host RDMA between two different NICs passed no traffic, so same-node KV used HIP IPC.
8. Open: whether the dynamic allocator de-conflicts ports between two legs that share `INFERA_NODEPORT_RANGE=30000-32767` was not verified. The same-node runs used simulated acceptance 3.61, so their output text is not a correctness check.

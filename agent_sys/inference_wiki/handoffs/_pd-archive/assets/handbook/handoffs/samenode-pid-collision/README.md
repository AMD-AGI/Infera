# Case: the same-node 'RCCL init race' was a PID-namespace collision (ROCr @hsa<pid> socket, CLR same-PID guard)

Successful process namespace and launch correction.

This is a debugging case from bring-up, not a throughput lever. It applies whenever two GPU engine containers (prefill and decode legs of one PD deployment, or two prefill instances) run on the **same node** with a shared host network namespace (`--network host`) and/or `--ipc host`, each in its **own private PID namespace** (the docker default), and talk to each other through HIP IPC (RCCL P2P channels, Mooncake HIP transport for KV).

Transferability: **[specific: ROCm 7.2.0 ROCr + CLR (hipamd)]** for the two mechanisms; **[agnostic]** for the method and for the rule "anything keyed by a PID collides across containers that share a network or IPC namespace but not a PID namespace".

What happened on GLM-5.2 (MI355X x8, one node, prefill GPU0-3 / decode GPU4-7, each leg TP4 with 4 attention-DP ranks). From 2026-09-22 to 2026-10-10 it was handled as a start-order "race": a `/health` start gate for leg 2, then a decode retry. Plain RCCL, torch and pynccl probes all passed on the failing node. The root cause was an identity collision. Both containers start their rank processes at the same low PIDs, and ROCm uses the bare PID as a node-wide identity in two places:

1. **Export side (default dma-buf IPC).** ROCr binds an abstract unix socket named `"\0hsa<getpid()>"`. Abstract sockets live in the network namespace, which is shared (`--network host`). A decode rank whose in-container PID equals a prefill rank's PID cannot bind, so `hipIpcGetMemHandle` returns "invalid argument". This was shown by a `/proc/net/unix` census, a decode-solo control and a socket-squat micro-test, plus a ROCr source read. 2. **Import side (both IPC modes).** CLR writes the exporter's PID into the IPC handle. `hipIpcOpenMemHandle` returns `hipErrorInvalidContext` (201) when that PID equals the importer's own PID (a "same process" guard). This was shown by a CLR source read and a two-container PID-1/PID-1 test. So switching to legacy IPC (`HSA_ENABLE_IPC_MODE_LEGACY=1`) moves the failure from init to the first KV transfer. It does not fix it.

## Source and conditions

Original recorded handoff: `samenode-pid-collision`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| R011 | Decode launched 0/4 with prefill running and private PIDs; the R012 solo control passed 1/1 |  |
| R022 pair | Error 201 without offset; with offset 30000, rc 0 and data correct in both directions |  |
| e1c, e2b4, e2c | PID offset 30000: first-try launches 3/3, zero error 201 and zero KV failures |  |
| R017 --pid host + default IPC (v0.5.19) | 1/1 pass, burst 64/64 16.2 s, 0 ns-PID collisions | 0/4 |
| teammate 2P1D kit: prefill 1 burns 30,000 PIDs | fixed (their note) |  |

## Procedure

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
   rc 0 / 1 / 0. Run the two-container handle test (`items/code/ipc_xcontainer.py.txt`) with both processes as PID 1,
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

## Applicability

Applies when two GPU engine containers on one node share `--network host` and/or `--ipc host` but keep private PID namespaces and communicate over HIP IPC (RCCL P2P, Mooncake HIP transport); cross-node deployments do not hit it. Validated for GLM-5.2-MXFP4 same-node 1P1D P4D4 (TP4 + DPA4 per leg) on 8 x MI355X with ROCm 7.2.0 (ROCr 1.18, HIP 7.2.26015, RCCL 2.27.7) and SGLang v0.5.19- and v0.5.21-based images: the decode PID offset K = 30000 by a pair test and three first-try full AgentX bring-ups, and `--pid host` once, on v0.5.19, on a node that allows it. Both mechanisms are ROCm 7.2.0 ROCr/CLR code.

## Watch out

1. A failure that a retry fixes can be a deterministic identity collision. Rank PIDs depend on how many processes the container spawned before forking the ranks, so they shift with retries, images and env; that made this look like a start-order race from 2026-09-22 to 2026-10-10.
2. Probes and single passes cannot clear it. RCCL, torch, pynccl and Mooncake probes and an IPC test matrix passed because their PIDs did not collide, and a GPU-set swap and legacy IPC on v0.5.19 each passed once by layout luck; put the production PID layout on the test axis and check the census before banking a fix.
3. `HSA_ENABLE_IPC_MODE_LEGACY=1` is not a fix: it removes the ROCr `"\0hsa<pid>"` export socket, but the CLR same-PID guard (hip_memory.cpp:3381-3382, ROCm 7.2.0) still returns 201 at import. Never set it on one leg only (KV transfer breaks), and treat runbook text that still names "legacy on both legs" as the fix as superseded.
4. The offset moves only later forks (`exec` keeps the wrapper PID). Choose K above the other leg's highest rank PID over the whole run (PIDs keep climbing) and below `pid_max`, give each engine its own range when more than two share a node (0 / 30000 / 60000), and census disjoint scheduler rank PIDs at every bring-up before the smoke request; the wrapper costs ~8-13 s per launch.
5. `--pid host` fixes only your own containers: another tenant's `--network host` container could still collide, in-container `pkill`/`kill` then see host processes, and tini is not PID 1. A cluster may deny it (a cluster-managed node's docker authorization plugin did); do not circumvent the policy.
6. Anything keyed by a PID collides the same way: fixed ports inside the ephemeral range (use fixed ports < 30000), aiter's PID-based JIT build lock when containers share one JIT cache dir (use one JIT dir per GPU slot), RCCL shm names keyed by PID under `--ipc host` (teammate's kit, second-hand) and Mooncake FABRIC mode (`MC_USE_HIP_IPC=0`, `pidfd_getfd` across PID namespaces; code read, untested).
7. Keep the scope. A failure with the same signature on a pool node (a second RCCL server on GPU4-7) was never censused and is not attributed, the September solo-leg segfault is a separate unexplained finding, and the benchmarks with the fix used simulated MTP acceptance (3.61), so their text is not a correctness check.
8. Before a GPU run on a new ROCm version, read ROCr `Runtime::IPCCreate` for the socket name and the CLR `hipIpcOpenMemHandle` PID guard, and search upstream (ROCm/rocm-systems#10609, second-hand); if identity is no longer the bare PID, the offset may be unnecessary.

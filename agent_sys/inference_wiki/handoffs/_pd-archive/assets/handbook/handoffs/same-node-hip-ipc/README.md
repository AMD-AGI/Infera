# Same-node KV over HIP IPC/XGMI and its unexplained slowness

Only correctness-qualified positive effects and the controls needed to interpret them.

What this node is: the KV-cache path between a prefill leg and a decode leg that share ONE 8-GPU MI355X node (prefill GPU0-3, decode GPU4-7, "same-node 1P1D P4D4"), when the KV library is Mooncake. On one host Mooncake does not use the NIC at all: it copies GPU-to-GPU over XGMI through HIP IPC-mapped device memory. This node records (a) how that path is selected and how to force / verify it, (b) the traps that break it (silent RDMA loopback failure, wrong env names, IPC-mode mismatch, interior-registration misplacement fixed by Mooncake PR #4340), and (c) the central open problem: in production the same-node transfer ran at 2.62 GiB/s per Mooncake call (1-4 GiB/s per prefill DP; 4.89 GiB/s median per copy on the GPU) while an idle microbenchmark at the production call geometry ran at 57-63 GB/s, and the cause was never established. Splitting the same engine config across two nodes over RDMA gave +14.4..+16.9 % (+19.2 % with additional prefill changes) at C56 (confounded: node pair, decode NUMA placement, cross-node ISL 4-7 % lower), which is why the campaign left the same-node shape.

Bottleneck / architecture it applies to: any PD deployment where both legs sit on one host and the KV library has an intra-node GPU-IPC transport (Mooncake HipTransport on ROCm here; the same questions apply to CUDA IPC / NVLink transports). It matters when the KV send stage is on the TTFT critical path (here: whole-context KV of p50 ~4.8-5.4 GB per request re-sent every agent turn).

## Source and conditions

Original recorded handoff: `same-node-hip-ipc`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience mooncake-samenode-ipc-kv-transfer-08](../../../../../../graph/routes/mooncake-samenode-ipc.json). The same-node HIP IPC implementation successfully transferred the local device memory using the supported transport. Scope: verified local transfer functionality. Source locator: line:250 (kv-transfer-08).
- [Qualified source experience mooncake-samenode-ipc-kv-transfer-10](../../../../../../graph/routes/mooncake-samenode-ipc.json). The tested interior-region registration path transferred the requested data byte-correctly. Scope: verified isolated registration and copy path. Source locator: line:252 (kv-transfer-10).

## Procedure

Knobs (Mooncake built with USE_HIP; exact names; verify they exist in YOUR build with `strings` on the loaded
`engine*.so` before trusting any of them):

| knob | value used | effect | evidence |
|---|---|---|---|
| `MC_TE_FILTERS` | a non-existent device name (e.g. `no_such_rdma_device`) on BOTH legs | RDMA finds 0 HCAs; only tcp + hip install; same-host KV goes over HIP IPC/XGMI | experiment (census) |
| `MC_DISABLE_HIP` | leave UNSET | if set, hip priority becomes 0 and same-host KV is forced onto RDMA | code-read (multi_transport.cpp) |
| `MC_USE_HIP_IPC` | leave default (IPC mode) | `=0` (fabric/VMM mode) segfaulted `register_memory` at every size, 4 MiB-117 GiB, and stranded ~263 GiB VRAM | experiment |
| `MOONCAKE_PROTOCOL` | leave default (`rdma`) | GPU segments are advertised under every installed transport (`rdma,hip`) regardless | experiment |
| `HSA_ENABLE_IPC_MODE_LEGACY` | identical on both legs (both set or both unset) | mixed modes -> `hipIpcOpenMemHandle` err 201/17, KV transfer fails | experiment (n=1); why the handle formats clash is inference, not established |
| `MC_HIP_NUM_STREAMS` / `MC_HIP_NUM_EVENTS` | default 64 / 64 | copy stream/event pool per device | code-read |
| `MC_HIP_STREAM_PRIORITY=high` | only with the local patch `items/code/M02-*.patch` (draft upstream Mooncake PR #5005) | copy streams at the highest HIP stream priority | microbench only; the name is not read by upstream faae8dd4 (code-read: setting it there is a no-op) |
| `GPU_MAX_HW_QUEUES=16` + `MC_HIP_NUM_STREAMS=8` | env-only alternative to M02 | fewer copy streams on more HW queues | microbench only |
| Mooncake with PR #4340 | on BOTH legs (72-byte handle payload) | correct relocation of interior-registered buffers | experiment (byte-exact pair test) |
| `MC_LOG_LEVEL=TRACE` | diagnostic | prints the per-transfer route (`selectTransport route`) | code-read; not used in production |

Procedure (suggested order; `items/command` has the commands). The checks below are a minimum bar meant to save
GPU hours, not a checklist to polish; adapt them to your build. The hazards that do need care are the
correctness/safety ones (both legs on a #4340-compatible build, matching IPC mode, no forced same-host RDMA).
0. Analyse before a costly run (see `## Open directions`, last bullet): read the transport-selection and
   copy-stream code in the loaded build, search upstream issues/PRs, and read the transfer metrics/logs you
   already have. Run a GPU experiment only when it can tell named hypotheses apart.
1. Pick the transport deliberately. On one host with Mooncake+HIP, the intended path is HIP IPC/XGMI:
   set `MC_TE_FILTERS` to a non-existent device on both legs; do not set `MC_DISABLE_HIP`, `MC_USE_HIP_IPC=0`.
2. Make both legs run the same Mooncake build with PR #4340 (wire format changes; an old peer rejects the
   72-byte form). Verify the loaded `.so` hash inside each running container, not the source tree.
3. Keep IPC-mode and PID settings identical on both legs (see `same-node-colocation`).
4. At bring-up, a quick census of the startup logs per leg is cheap insurance. What we looked for: 4x
   `Found 0 HCAs`, `HIP transport installed` = 4, rdma installs 0, `Invalid argument` 0, `hipIpc... failed` 0,
   OOM/Traceback 0. The routing decision itself is not logged by default (not even at GLOG_v=5).
5. Before the first real run on a new build, a byte-exact transfer test is worth it (correctness): a two-process
   TransferEngine pair test that registers per-layer buffers AND one interior sub-region (a view at a non-zero
   offset of a larger tensor) and checks the bytes. rc=0 does not mean correct.
6. Measure under production load, not only at bring-up: sglang stage `transfer_kv` p50/p90 from the metrics
   export, plus per-call Mooncake rate and queue wait from sender-side logging (bytes / wall per
   `batch_transfer_sync` call, wait in the sender queue). Optionally the LD_PRELOAD shim
   (`items/code/T07-*.patch`) to split call wall into host enqueue / sync / GPU span.
7. Microbench the exact production call geometry (blocks per call x block size) on an idle node and with
   loads in SEPARATE processes (GEMM, H2D, D2H, RCCL all-reduce); an in-process Python load thread confounds
   GIL contention with hardware contention.
8. Run the cross-node control: the same engine config with the legs on two nodes over RDMA (rail i <-> i),
   same concurrency, and compare score, TTFT, transfer_kv and per-call GiB/s.

Decision rule: if same-node transfer_kv p50 is several times the cross-node one and the score is outside the
same-node noise band (here +/-3 %), use the cross-node shape. Keep a copy-path lever (M02 priority streams,
HW-queue env) only after an end-to-end A/B outside the noise band; microbench gains alone did not justify it.

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.

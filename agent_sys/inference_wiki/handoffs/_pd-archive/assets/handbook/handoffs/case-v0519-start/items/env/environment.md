# Environment — Phase 1 (v0.5.19 start, 2026-09-18..09-23)

Placeholders: `<prefill-node>`, `<decode-node>` (cross-node runs), `<node-A>` (same-node runs), `${IMAGE}`,
`${MODEL_DIR}`, `${WORK}`, `${KIT_DIR}`.

## Hardware

| item | value |
|---|---|
| GPU | AMD Instinct MI355X (gfx950), 8 per node, 288 GiB HBM each |
| host | 2-socket AMD EPYC (64 cores per socket), ~2.7 TiB RAM |
| RDMA | 8 x 400 Gb/s RoCE NICs per node (`ionic_0..7`), one per GPU; GPUs 0-3 + NICs 0-3 on NUMA0, 4-7 on NUMA1; MTU 9000, RoCE active_mtu 4096 |
| rails | IPv6-only (ULA), physically isolated: NIC_k on one node reaches only NIC_k on another; rail id = 2nd hextet of the GID (not in NIC index order) |
| measured rail bandwidth | 41.1 GB/s NUMA-local, ~31 GB/s cross-NUMA (byte-verified Mooncake WRITE); an earlier fleet survey measured a 48.7 GB/s ceiling (2 QPs, 1 MiB messages) |
| management NIC | separate Ethernet NIC carries the host IP (no IPv4 on the rails) |

Shapes used:

| shape | GPUs | layout |
|---|---|---|
| cross-node 1P1D P4D4 | devices 2,3,4,5 on `<prefill-node>` and on `<decode-node>` (avoided a GPU held by a foreign pod and a dead NIC on one node) | TP4 / DP4 / EP1 + DP attention on both legs |
| cross-node 1P1D P8D8 | all 8 GPUs on two other nodes | TP8 / DP8 / EP1 + DP attention on both legs |
| same-node 1P1D P4D4 | one 8-GPU `<node-A>`: prefill 0-3, decode 4-7 | TP4 / DP4 + DP attention both legs; KV over HIP IPC (XGMI) |
| synthetic 8-expert | GPUs 0-3 on two nodes | TP4 / DP4 / DPA / EP4, MTP off |

## Software

| component | version |
|---|---|
| serving image | `${IMAGE}` (SGLang v0.5.19-based ROCm image + local patches) |
| base image | `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260917` (public) |
| sglang | `0.5.19.dev20260917+ga9fb1c3238` + the repo's DSA patch set (cut against the 20260916 nightly, applied with `--fuzz=0`) |
| aiter | source install, git `4ad998328` (`v0.1.21.dev0-48-g4ad998328-dirty`, dirty in the base image) |
| ROCm | 7.2.0 (base image), host amdgpu driver 6.14.14 |
| OS | Ubuntu 24.04.4, kernel 6.8.0 |
| image layer added 09-18 | NextN shared-experts fusion fix (fork commit `4350d37c5b`) and sglang PR #37152 (ROCm HiCache JIT copy widening, OPEN upstream, ROCm CI red). The T2 sweep (t2f/t2e) and C32/C40 ran the base without this layer; T1, P8D8 and the same-node runs ran with it |
| router / launcher | Infera PD bench harness (bench/glm5p2_pd) + Infera router with the DP-rank-affinity patch (Infera commit 99fa0406 ported) |
| transfer | Mooncake transfer engine (as shipped in the base), `--disaggregation-transfer-backend mooncake` |
| benchmark | InferenceX AgentX (pinned InferenceX commit `918524ff94045b3f091115f1051c22a8588edf2b`), aiperf client |

Containers: `docker run --network host --ipc host --device /dev/kfd /dev/dri /dev/infiniband`, `--cap-add IPC_LOCK`,
`--ulimit memlock=-1:-1`, host `libionic.so` bind-mounted read-only, AITER JIT cache bind-mounted per image id
(`${WORK}/aiter-jit/<image-id>`; per role on a shared host).

## Model

GLM-5.2-MXFP4 at `${MODEL_DIR}`: MoE (256 routed experts + shared expert), DSA sparse attention (indexer top-2048),
MLA-style 576 B fp8 KV row, NextN MTP draft. `--kv-cache-dtype fp8_e4m3`. Served name `glm5.2-mxfp4`,
`--reasoning-parser glm45 --tool-call-parser glm47`.

## Workload

AgentX closed-loop agentic trace. Full mode: 3600 s profiling + warmup 10 requests per lane. Fast mode: 1200 s +
warmup 1 per lane. Concurrency = number of lanes (`CONC=<n>`). Score: tok/s/chip = (input incl. cached + output)
tokens / wall / all P+D GPUs.

## Not captured

NIC firmware/driver version; per-GPU HBM temperature/clocks (only VRAM occupancy sampled).

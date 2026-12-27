# Environment (placeholder form)

| Item | Value |
|---|---|
| Hardware | 8 x AMD Instinct MI355X (gfx950) per node; prefill and decode legs either on one `<tuning-node>` (same-node, GPUs 0-3 / 4-7) or `<prefill-node> -> <decode-node>` (cross-node, Mooncake RDMA over per-GPU ionic rails) |
| Control | interactive zsh on a control machine -> `<login-host>` of `<cluster>` -> compute nodes by plain ssh or the cluster's remote-exec shim; NFS share mounted on login hosts and nodes (`${WORK}`, `${KIT_DIR}`) |
| Harness | bash scripts: layered config files (base -> full -> per-round overlay -> per-run site env), `engine.sh` renders one `docker run` per leg, router container, AgentX client container (node-side, writes to NFS), 3-5 s /metrics samplers, chain/queue/guard drivers |
| Image | `${IMAGE}` = SGLang-based ROCm image + local patches; across the campaign v0.5.19 (2026-09), v0.5.21 (2026-10-08 base, ROCm 7.2.0), v0.5.22 overlay (DCP rounds) |
| KV transfer | Mooncake RDMA (`--disaggregation-ib-device` per-GPU JSON map, `MC_TE_FILTERS` NIC list, `MC_GID_INDEX=1`) |
| Workload | AgentX agentic multi-turn trace, A1 fresh + A2 scored, ~3600 s windows; simulated MTP acceptance `SGLANG_SIMULATE_ACC_LEN` for perf runs |
| Local reproduction of the traps (this handoff) | GNU bash 5.1.16, zsh 5.8.1, procps-ng 3.3.17 (`pgrep`), x86_64 Linux; `items/code/selftest.sh` 14/14 pass (2026-10-29) |
| Upstream items referenced | Infera PR #218 (pipefail/SIGPIPE in the Mooncake build artifact check), ready for review 2026-10-27 |

# Environment (placeholder form) — case-dcp-decode-leg, 2026-10-21..23

| item | value |
|---|---|
| nodes | cross-node rows: <prefill-node> GPU0-3 (prefill) -> <decode-node> GPU0-3 (decode), plain ssh from <login-host>; same-node rows: one node <node-A>, prefill GPU0-3, decode GPU4-7 |
| GPU | 8 x AMD MI355X (288 GB HBM) per node, 4 used per leg |
| OS / driver | Linux 6.8.0, amdgpu 6.14.14 (one same-node precursor on amdgpu 6.16.13 with `HSA_ENABLE_SDMA=0`) |
| RDMA | 8 x ionic NICs per node, rails isolated (ionic_i reaches only ionic_i on the peer), `MC_GID_INDEX=1`; cross-node DCP rounds register ionic_0..3 on both legs |
| image | `${IMAGE}` = SGLang v0.5.22-dev ROCm image + Mooncake rebuild + local patches, same image on both legs (the reference g3x1 used a v0.5.21-based image) |
| SGLang | DSA-DCP overlay (upstream main fda84f80b7 + sglang PR #44322 + local DCP-PD commits) mounted over the installed package; server reports `0.5.22.dev20261020+geae134d61f`; same-node teammate-config runs used an earlier revision of a DCP overlay |
| Mooncake | faae8dd4 + port of Mooncake PR #4340; cross-node DCP rounds (dcpx3 onward) add dest-local-rail, dest-pinned-HCA and IB-timeout patches (`MC_ENABLE_DEST_LOCAL_RAIL`, `MC_IB_TIMEOUT`) |
| model | GLM-5.2-MXFP4 at `${MODEL_DIR}` (MoE, DSA sparse attention on MLA, NextN MTP layer) |
| KV / attention | `--kv-cache-dtype fp8_e4m3`, `--dsa-prefill-backend triton --dsa-decode-backend triton` |
| speculative | EAGLE 5 steps / topk 1 / 6 draft tokens, `SGLANG_SIMULATE_ACC_LEN=3.61` (simulated acceptance) |
| transfer | `--disaggregation-transfer-backend mooncake`, RDMA cross-node; HIP IPC same-node |
| bench | AgentX closed-loop agentic bench (InferenceX scoring), 3600 s profiling (same-node teammate-config runs 1800 s), C40-C80, warm-up then scored window; score = total tok/s / 8 GPUs |
| workspace | `${WORK}` (harness), run dirs `${RUN_DIR}`, kit / patched files `${KIT_DIR}`; prefill HiCache is a host-memory pool (260 GB/rank), no disk dir |

Secrets needed (no values): node login, docker on both nodes, model read access.

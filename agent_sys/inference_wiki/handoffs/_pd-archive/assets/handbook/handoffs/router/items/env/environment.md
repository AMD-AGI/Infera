# Environment (placeholder form)

## Our runs (router recipe in the 37k-48k stacks; R2 A/B; decode radix + session pinning; DP-rank affinity)
- Hardware: two 8x MI355X nodes. Cross-node `<prefill-node>` -> `<decode-node>`; KV over Mooncake RDMA (per-GPU rails).
- Shapes:
  - 2026-09-18: 1P1D P4D4, TP4/DPA4 on both legs, per-GPU NIC pinning + router DP-rank affinity (SGLang v0.5.21-based
    image).
  - 2026-10-23..28: 4+4 PP4xTP1 prefill (one DP rank, HiCache) + TP4/DPA4 EAGLE decode; router DP-rank affinity off.
- Router: Infera Rust router in the same image, launched as
  `python3 -m infera.server --router-backend rust --discovery-backend etcd --request-transport http --kv-event-transport zmq ...`.
  The startup `Config` line of the best-stack family shows:
  - `router_policy: "kv-aware"`, `session_affinity: Prefill` (TTL 3600), `pd_prefill_guard_release: Completion`,
    `decode_input_demand: On`;
  - overlap weights 20.0 / 2.0;
  - `breaker_failure_threshold: 3`, `request_max_retries: 1`.
- Image: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches, Infera router included).
- Workload: AgentX (InferenceX 918524ff), closed loop, 3600 s scoring window; simulated acceptance
  `SGLANG_SIMULATE_ACC_LEN=3.61`. Score = total tok/s per GPU over all P+D GPUs.

## Teammate campaigns (second-hand)
- Shapes:
  - P8D8 (TP8/DPA8 both legs, 4K chunk);
  - P8D4 (1P TP8 + 1D TP4);
  - 3P1D (3x TP4 prefill + TP8/DPA8 decode, SGLang v0.5.21);
  - aggregated TP4 (C48).
- Same GPU type, on `<cluster>` and a second cluster.
- AIPerf client with session headers from the correlation id.

## Upstream components as written in the sources
- Infera router:
  - PR #185 (R1 guard release); PR #186 then #188 (session affinity; #188 binds by `x-session-id` and adds
    `--decode-input-demand`); PR #213 (decode request weight);
  - commits 99fa0406 (DP-rank affinity; shipped as [a patch on release v0.2.11](../code/pd-dp-rank-affinity.patch)), 850d555 (failed-session
    probe); code-reads on 19a6c1d2 (legacy decode cost) and 68f06e29 (`disagg.rs` affinity path).
- Dynamo source read: 71eb001e, ff3ac59e (no Dynamo deployment on this hardware).
- SGLang v0.5.19 / v0.5.21 / v0.5.22 (ROCm builds); Mooncake transfer engine (with the teammate's cross-rank patches in
  the later stacks).

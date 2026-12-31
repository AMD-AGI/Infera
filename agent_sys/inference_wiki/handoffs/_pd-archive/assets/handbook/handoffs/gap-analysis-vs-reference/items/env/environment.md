# Environment (placeholder form)

## Reproduction of the reference kit (llr1, 2026-10-23)
- Hardware: two 8x MI355X nodes, cross-node 4+4: prefill `<prefill-node>` GPU4-7, decode `<decode-node>` GPU4-7;
  KV over Mooncake RDMA on all 8 RDMA NICs (`RDMA_DEVICES=ionic_0..ionic_7`, `MC_GID_INDEX=1`,
  `MOONCAKE_DISABLE_HIP_DMABUF=0`).
- Image: `${IMAGE}` = SGLang v0.5.22-based ROCm image rebuilt from Infera fdbafb60 `deploy/docker/Dockerfile.sglang`
  with default build ARGs (sglang 0.5.22.dev20261018+g8dee3f6bdb); the same image ID loaded on both nodes.
- Kit: `${KIT_DIR}` (a reference PD example kit: Infera release v0.3.1 + [the shipped kit patch](../code/sglang_2p1d_glm5.2.reference-kit.patch),
  derived from Infera 06796e13) + its PP4 diff + a patched model file (`deepseek_v2.py` from the image + a two-hunk
  diff); the PP4 diff and the model patch are not shipped.
- Prefill: one PP4 x TP1 instance (`PREFILL_WORKERS=1`, `PP4_CHUNK=8192`), MTP (EAGLE) with simulated acceptance.
- Decode: TP4 with DP-attention 4, EAGLE 5/1/6, mem fraction 0.92, max running / graph bs 256.
- Router: Infera Rust router, kv-aware policy, `--decode-input-demand on` (R2), session affinity prefill, guard release
  completion (hard-coded in the kit).
- Model: `${MODEL_DIR}` (GLM-5.2 MXFP4).

## Our own stack in the gap analysis (ppda1, 2026-10-23)
- Same nodes, GPU0-3; per-GPU RDMA rails.
- Image: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; sglang overlay 93034eba91; Mooncake with a local
  destination-pinning patch). Our harness, router without R2, `INFERA_PD_DP_RANK_AFFINITY=false`.
- Decode mem fraction 0.95, max running 96 / graph bs 64, `disaggregation_decode_extra_slots` 48.

## Workload and measurement (both)
- AgentX via InferenceX 918524ff, C80, 3600 s scoring window, 10 warm-up requests per lane,
  `SGLANG_SIMULATE_ACC_LEN=3.61`; score = total tok/s per GPU over 8 GPUs.
- Server metrics: AIPerf server-metrics export (cumulative Prometheus histograms incl. warm-up) and 5 s `/metrics` samples.

## Teammate comparisons (second-hand)
- Cross-cluster P8D8 C80 (2026-09-22): 16 MI355X on `<cluster>` vs ours, TP8/DP8/EP1 DPA, prefill HiCache ratio 1.5;
  SGLang nightly 0916 (ge7f7447333) vs 0917 (ga9fb1c3238).
- B4 recipe on our cluster (2026-10-09): `<node-A>` (P) -> `<node-B>` (D) VMs, P8D8 C80; SGLang 0916 + Infera 83e0f6c8 +
  overlay + tracing + decode radix patches + Mooncake fixes (destination-pinned rail, fixed HCA, ACK timeout).

## Upstream components as written in the sources
- Infera fdbafb60 (image Dockerfile), 06796e13 (kit; shipped as a patch on release v0.3.1), PR #188 (R2 router), 83e0f6c8.
- SGLang 0.5.22.dev20261018+g8dee3f6bdb; SGLang v0.5.22 overlay 93034eba91; Mooncake transfer engine; InferenceX 918524ff;
  ATOM 661ef766 and Infera PR #209 (ATOM kit; comparison only).

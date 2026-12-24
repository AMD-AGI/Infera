# Environment (placeholder form)

The pitfall was observed across the whole campaign (2026-09-18 .. 2026-10-28); the rows in the README come from
these setups.

## Hardware
- AMD MI355X (gfx950), 8 GPUs per node, ionic 400 Gb/s RDMA NICs (one rail per GPU).
- Cross-node PD: <prefill-node> -> <decode-node>, Mooncake RDMA. Same-node PD: one <tuning-node>, prefill GPU0-3,
  decode GPU4-7, KV over HIP IPC / XGMI.
- Real-acceptance measurement: a separate single <tuning-node>, one TP4/DP4 server (no PD), no simulation.

## Software
- ${IMAGE} = SGLang ROCm images + local patches, three generations:
  - v0.5.19-based (sglang 0.5.19.dev20260917, upstream commit `a9fb1c3238`) - rows 1-4, 11;
  - v0.5.21-based (upstream commit `11b1fb21de`) - rows 5, 6;
  - v0.5.22-based (teammate kit image and the DCP overlay) - rows 7-10, 12, 13. The code read in the README
    (`environ.py:528-533`, `speculative/spec_utils.py:404-484`, `speculative/eagle_utils.py:809-830`,
    `arg_groups/speculative_hook.py:28-62`) is from the v0.5.22-based overlay source; the v0.5.19 image has the
    same simulation logic at `spec_utils.py:401-434`.
- Mooncake transfer engine (RDMA / HIP); ROCm version as baked into each image (not restated here).
- Model: GLM-5.2 MXFP4 at ${MODEL_DIR}; KV fp8_e4m3; MTP draft = the NextN layer (bf16, or online FP8 experts in the
  later stacks).
- Benchmark: InferenceX AgentX closed-loop agentic-coding replay (teammate kit pin `918524ff`), 3600 s; score =
  total tok/s per GPU.
- Correctness tools: router smoke, InferenceX GSM8K (`run_eval`), a 23-test suite (smoke x6, needle 8k-256k x 3
  depths, 5-fact 100k), a 3-probe coherence gate.

## Engine settings relevant to this node
- Decode MTP: EAGLE K5 `--speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`
  or K3 `3 / 1 / 4`.
- Decode env for perf runs: `SGLANG_SIMULATE_ACC_LEN=3.61` (K5) or `2.99` (K3),
  `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.
- Prefill: simulation envs NOT set (the prefill also ran EAGLE in the later stacks).
- Correctness runs: the same engine config with the three envs removed (verified by dryrun diff).

# Environment (placeholder form)

## Hardware
- One 8-GPU AMD Instinct MI355X (gfx950, 288 GiB HBM per GPU) server per round, 2x AMD EPYC 9575F, 2.7 TiB RAM,
  Ubuntu 24.04, ionic 400G RDMA NICs (not used for KV in these same-node runs).
- Same-node 1P1D P4D4: prefill GPU0-3, decode GPU4-7 on one `<tuning-node>`; KV transfer through Mooncake on the same node.
- Rounds: pc48 / pc48b / pc48e on `<node-A>` (sequential, same node), q1 reference on `<node-B>`, pc64 on `<node-C>`.

## Software
- `${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches; sglang `0.5.21.dev20261008+g11b1fb21de`
  (upstream main at 2026-10-08). Contains sglang PR #40703 (prefill_complete; merged 2026-10-03, not in tag v0.5.21) and
  PR #41395 (Mooncake early-send wait event); lacks #43442, #43407, #43719. ROCm 7.2 in the image [second-hand].
- Mooncake transfer engine (in `${IMAGE}`), runtime overlays on both legs (diagnostic Mooncake `conn.py` logging, a
  non-blocking KV-events publisher, an MLA config fix) + for pc48b / pc64 the `pd_disaggregation_hook.py` validation fix
  (`items/code/`).
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), 256 experts, DSA sparse attention, MLA KV.

## Engine shape (all rounds)
- Each leg TP4, attention DP4 (`--dp-size 4 --enable-dp-attention`, rewritten by SGLang to `attn_dp_size=4`), EP1.
- Decode: EAGLE MTP 5/1/6 with `SGLANG_SIMULATE_ACC_LEN=3.61`, max_running 96, mem fraction 0.96 (q1: 0.95),
  max_total_num_tokens 2,816,896 (pc48b).
- Prefill: mem fraction 0.88, max_running 64, chunk 32768, HiCache 370 GB `write_back` (q1: 450 GB `write_through`),
  2,433,088 device KV tokens (pc48b).
- PD timeouts: `SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800`, `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800`.

## Client / workload
- InferenceX AgentX agentic-coding trace replay (trace set cc-traces-weka-062126, 393 entries) driven by AIPerf,
  `DURATION=3600`, CONC 48 / 64 closed-loop lanes.
- Score = total (input incl. cached + output) tok/s divided by all 8 P+D GPUs.

## Teammate stack (second-hand)
- 2P1D on a different MI355X cluster, same v0.5.21 base, prefill HiCache `write_back`, shortest-prefill-first scheduling,
  C176 / C192; per-request KV about 6.7 GB.

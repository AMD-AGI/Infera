# Environment (placeholder form)

## Hardware
- 8-GPU AMD Instinct MI355X servers (gfx950, 288 GiB HBM per GPU), ionic 400G RDMA NICs.
- Runshare rounds (pc40c, pc40d, tb56, tb56n) and X1: same-node 1P1D P4D4 on one `<tuning-node>` per round (prefill
  GPU0-3, decode GPU4-7), KV through Mooncake inside the node. pc40c / pc40d / X1 on `<node-A>`; tb56 and tb56n
  back-to-back on `<node-B>` (the A/B is same-node).
- CLIP knob (llr13 / llr14): cross-node 4+4, `<prefill-node>` -> `<decode-node>`, KV over Mooncake RDMA.

## Software
- Runshare rounds: `${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches; sglang
  `0.5.21.dev20261008+g11b1fb21de`; Mooncake transfer engine in the image; decode-only runtime overlay of
  `srt/disaggregation/decode.py` (base md5 bd1e5fe7...) for the patched arms (`items/code/`).
- CLIP knob: SGLang v0.5.22-based ROCm image + local patches (the 4+4 PP4 + DPA4 campaign).
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), MoE, DSA sparse attention, MLA KV, EAGLE MTP head.

## Engine shape (runshare rounds)
- Each leg TP4 with attention DP4 (`--dp-size 4 --enable-dp-attention`).
- Decode: EAGLE 5/1/6 with `SGLANG_SIMULATE_ACC_LEN=3.61`; tb56/tb56n: decode mem 0.95, max_running 96; allocation
  policy `early`, `num_reserved_decode_tokens` 512, CLIP 4096 (all defaults).
- Both legs: KV cache dtype fp8_e4m3, triton DSA backends, chunked prefill 32768.
- Prefill: no speculative args in the tb56/tb56n rendered command (both arms); tb56/tb56n mem 0.88, max_running 64,
  HiCache `write_through`, `--hicache-ratio 1.5` (3,649,664 host tokens per rank); pc40c/pc40d e2g recipe
  with HiCache 450 GB; `optimistic_prefill_attempts` 0.
- Runshare env on decode: `LOCAL_DECODE_RUNNING_KV_SHARE=0.5`, v2 also `LOCAL_RUNSHARE_MAX_WAIT_S=5` (renamed here).

## Client / workload
- InferenceX AgentX agentic-coding trace replay driven by AIPerf, 3600 s windows, closed-loop CONC 40 / 44 / 56 / 64
  (runshare era) and 80 (CLIP knob); mean ISL ~129-149k tokens.
- Score = total (input incl. cached + output) tok/s divided by all P+D GPUs.
- Functional smoke for the cap: 64 prompts of ~231k tokens (200k words), 16 in parallel.

## Teammate stacks (second-hand)
- 2P1D on a different MI355X cluster, same v0.5.21 base, prefill HiCache write_back + shortest-prefill-first, C176/C192.

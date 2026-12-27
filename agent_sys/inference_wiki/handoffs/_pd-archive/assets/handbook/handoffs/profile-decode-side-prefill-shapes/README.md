# Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2)

Completed diagnostic/reproduction procedure and selected observed outputs.

A worked kernel profile of the **extend-shaped forwards that an MTP/EAGLE decode leg runs** — target verify (`TARGET_VERIFY`, draft_tokens per request) and the draft model's extend (`DRAFT_EXTEND_V2`) — captured in the deployment's exact parallel layout, with **every hot kernel tied to its operator and tensor shapes**. On GLM-5.2 the live decode leg resolved `speculative_attention_mode=prefill`, so these forwards go through the **prefill** attention backend: kernels tuned for 1-token decode never see them. "Decode-side prefill" is our name for that.

Five pieces, all reusable for a new model:

1. **Shape recorder** (`items/code/shape_capture.py.txt`): one armed iteration of nn.Module hooks, attention-backend wrappers, a Triton `JITFunction.run` launch recorder and named-helper wrappers, tagged with runner + ForwardBatch mode. 2. **Hot-ops table**: graph-ON time ranking (deployment mode) joined with an eager twin's launching op + Input Dims and the recorder's Triton args on (phase, kernel name) (`kernel_shapes.py`, `join_hot_shapes.py`). 3. **Replay-gate patch**: the bench's "graph ON" ran eager after an sglang upgrade until the renamed gate was set; proven by the engine's own `graph_execution_counts`. 4. **Phase-2 handoff**: the profile was turned into a flashinfer-bench workset (13 definitions / 80 workloads) over a batch distribution, with a per-operator share table (see handoff:workset-glm52-decode). 5. **Findings**: structure facts (indexer on 21/78 layers, MoE sees G = 4T rows, draft MoE bf16 vs target MXFP4, only the indexer depends on context) and the ranking that fed the KF campaigns.

## Source and conditions

Original recorded handoff: `profile-decode-side-prefill-shapes`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| smoke1 | exit 0; one iteration captured: draft DECODE x4 (bs4/4 tok) -> TARGET_VERIFY (bs4/24 tok) -> DRAFT_EXTEND_V2 (bs4/24 tok) |  |
| p1_bs16_isl110k_off | graph-OFF trace with Input Dims (profiler steps 8-9) + module shapes (step 12) |  |
| p1g2_bs16_isl110k_on | TARGET_VERIFY 33,080 us/iter; DRAFT_EXTEND_V2 1,518 us/iter | deployment ITL p50 13.3 ms |
| p2_bs16_isl240k_off | indexer logits f32[24,240064], block table i32[24,3751]; all other shapes identical to p1 | p1: f32[24,110080], i32[24,1720] |
| p3_bs16_isl110k_off_triton | Triton launch args + module params; draft MTP MoE bf16 w13 [257,1024,6144] |  |
| p4_bs24_isl110k_off_triton | T=36, G=144; indexer out i32[36,2048] | p3 T=24 G=96 |
| p5_bs16_isl110k_off_fn | aiter_paged_mqa_logits q fp8[24,32,128], weights f32[24,32], block table i32[24,1720], out f32[24,110080] |  |
| phase-2 sweep bs_graph 8/10/12/14 (s8..s14) + c12 context control | t_iter median 52.55 / 56.64 / 61.46 / 63.18 ms; E[t_iter] 59.36 ms -> TPOT 16.44 ms at 3.61 (assumed batch model) | phase-1 bs4 iteration 38.4 ms kernel time |

## Procedure

The commands are in `items/command` (placeholder form, faithful to what ran). Procedure:

**0. Cheap analysis first (no GPU).**
- Read the live decode server's `server-info` JSON: TP/DP/EP, spec config (steps / draft tokens / topk), KV dtype,
  page size, attention backends, captured decode graph bs list, `max_total_num_tokens`. The bench must copy these.
- Code-read (LSP/serena go-to-definition) where verify and draft-extend dispatch their attention: on GLM-5.2,
  sglang `a9fb1c3238` `deepseek_v2.py:dispatch_attn_forward_method` sends TARGET_VERIFY and DRAFT_EXTEND_V2 to the
  prefill backend when the mode is `prefill`; PD `PREBUILT` runs no forward. If your model's mode is `decode`, the
  verify kernels are the decode backend's and the "prefill" part of this handoff does not apply.
- Code-read the DP graph-replay gate the bench must set (grep `can_run_decode_cuda_graph` / `can_run_dp_cuda_graph`)
  and the DP padding rule (`dp_attention.py:DpPaddingMode.get_default_mode_in_cuda_graph` -> MAX_LEN): every rank
  pads to the max rank batch, and bs snaps up to the captured graph list.
- From the live decode log at the target concurrency: per-rank running requests (GLM-5.2: mode 3, p50 4, p90 6,
  max 15) and context per request. Pick B = p50, ISL = request p50; plan a p90-batch and a 2x-context variant.

**1. Port the bench and add the recorder** (`items/code`): port fixes for the image's sglang (no-arg
`initialize_*_config()`, `get_model().is_startup_weight_load_overlap`), the replay-gate line, and the recorder armed
at `--shape-capture-step N` on `--shape-capture-ranks 0`. Run the bench's unit tests (60/60 passed here).

**2. Smoke** (graph off, 4 steps, shape step 2): check one iteration's forwards are as expected —
here draft DECODE x4 (bs 4 / 4 tokens) -> TARGET_VERIFY (bs 4 / 24 tokens) -> DRAFT_EXTEND_V2 (bs 4 / 24 tokens,
extend 6 each).

**3. Eager shape twin(s)** (`--disable-cuda-graph`, profiler window with `record_shapes`, recorder on one later
step). Separate runs were used for module shapes (p1), Triton args + params (p3) and helper functions (p5) because
the recorder grew during the work; one run with everything armed is enough on a new model.

**4. Graph-ON ranking run** at the same B and C (profiler window of 5 iterations mid-run; recorder off).
**Gate**: `graph_execution_counts` for target / draft / draft_extend == measured iterations (30/30/30 here), every
step `target_graph=True`; `exit_code` 0; no Traceback (`grep -a`).

**5. Join**: `kernel_shapes.py` on the eager trace (kernel -> phase from the innermost `step[...]` / `draft_extend` /
`draft` annotation -> innermost host `cpu_op` with Input Dims), then `join_hot_shapes.py ON OFF shapes.jsonl
--on-iters 5 --off-iters 2`. Phase shares that survive replay come from DeviceTimer.

**6. One-axis variants**: 2x context (here ISL 240,000) and p90 batch (B = 6/rank) to learn which shapes scale with
what. Summarise module shapes per mode with `summarize_shapes.py` (layer ranges show which layers run which op).

**7. Hand off**: state T/G/C, the per-operator table with calls/iteration, the communication share, what could not
be seen, and the batch support the numbers are valid at. Phase 2 (`items/command` step 6) measured the
distribution's support points with an eager window inside each graph-ON run and generated a workset.

**Decision rules.** Keep a point only if the gate passes. Use the ranking to order kernel work; do not quote it as
latency. Re-measure at the live batch before scoring kernels (shares moved by 1-7 points between bs 4 and the
weighted 8-14 distribution: indexer +7.3, comm +3.4, MoE -2.8, o_proj -2.3, sparse MLA +1.3).

## Applicability

1. Confirm DP replay in the actual forward mode. Count target, draft and extend launches separately before joining the graph timing and eager shape runs.
2. Dispatcher shape recording misses direct device launches. Match the graph bucket and live dispatch, then collect shape arguments at the wrapper for uncovered kernels.

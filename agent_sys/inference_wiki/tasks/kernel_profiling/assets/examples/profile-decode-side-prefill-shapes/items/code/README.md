# items/code — what each file is, why, how

All files are copies from the GLM-5.2 decode-side-prefill shapes work (2026-10-08). Logic is unchanged; only
personal file-name suffixes were removed (the originals had a user suffix on every file and output name, e.g.
`shapes_rank_0_<suffix>.jsonl`; here `shapes_rank_0.jsonl`). They plug into the in-process decode bench
(tool 3, `sglang_decode_internal_bench_and_profiling`, fork base commit bce29162; see handoff:tool-inprocess-step-bench).

| file | what | why | how |
|---|---|---|---|
| `topology.graph-gate.patch` | sets `batch.can_run_decode_cuda_graph` (and `can_run_dp_prefill_cuda_graph=False`) in the bench's `prepare_dp_metadata` | sglang a9fb1c3238 renamed the DP replay gate; the bench still set the old `can_run_dp_cuda_graph`, so "graph ON" captured graphs and never replayed them (`graph_execution_counts` 0/0/0, exit 0) | apply to `bench/topology.py`; afterwards check `graph_execution_counts == MAX_STEPS` for target/draft/draft_extend in `rank_0*.json` |
| `profile_decode.port-and-shapes.patch` | port of the bench to that sglang (no-arg `initialize_*_config()`, `get_model().is_startup_weight_load_overlap`) + arming the shape recorder at one measured iteration | the published bench targeted an older sglang; shape capture must be armed after warmup and disarmed after exactly one iteration | apply to `bench/profile_decode.py`; flags `--shape-capture-step N --shape-capture-ranks 0` |
| `shape_capture.py` | opt-in recorder: nn.Module pre/post hooks (args, outputs, direct params once), attention-backend `forward/forward_extend/forward_decode` wrappers, Triton `JITFunction.run` launch args + grid, wrappers on named module-global helpers (`FUNCTION_TARGETS`, here the DSA indexer helpers) | `record_shapes` on the torch profiler only sees ops that go through the aten dispatcher; Triton / Gluon / TileLang launches and helper functions are invisible to it | drop next to `profile_decode.py`; graph OFF only (no Python runs in a replay); output `shapes_rank_<r>.jsonl` with a `meta` first line |
| `kernel_shapes.py` | per graph-OFF trace: kernel -> phase (innermost `step[...]`/`draft_extend`/`draft` annotation) -> innermost host `cpu_op` + Input Dims | gives the launching op and dims per kernel | `python3 kernel_shapes.py TRACE.json.gz --iterations N --out FILE.md` (stdlib) |
| `join_hot_shapes.py` | rank kernels by graph-ON time, join graph-OFF op/dims and recorder Triton args on (phase, kernel name) | time must come from the deployment mode (graph ON), shapes from eager | `python3 join_hot_shapes.py ON.trace.json.gz OFF.trace.json.gz shapes_rank_0.jsonl --on-iters 5 --off-iters 2 --out hot_ops.md` |

| `summarize_shapes.py` | collapses the recorder jsonl into per-mode module tables: unique (mode, module pattern, in, out) rows with the layer indices that produced them; skips the model / decoder-layer wrapper classes (`SKIP_CLASSES`) | layer ranges show which layers run which op (e.g. the indexer on 21 of 78 layers) | `python3 summarize_shapes.py shapes_rank_0.jsonl --out modules.md` (stdlib) |

Verified 2026-11-02 (no GPU): both patches apply cleanly (`git apply --check`) to the tool's commit bce29162
(`sglang_decode_internal_bench_and_profiling/bench/{profile_decode,topology}.py`); re-running the shipped
`join_hot_shapes.py` on the original p1g2 (ON) / p1 (OFF) traces and p3 recorder output reproduced the hot-ops table
(TARGET_VERIFY 33,080 us/iter, DRAFT_EXTEND_V2 1,518 us/iter, same top rows); `summarize_shapes.py` ran on the smoke
recorder output. Layout assumed by `items/command`: `shape_capture.py` next to `bench/profile_decode.py`, the three
analysis scripts in `${KIT_DIR}/analysis/`.

Not copied (described in the README instead): the phase-2
`analyze_sweep` / `gen_workset` scripts (see handoff:workset-glm52-decode), the node launch scripts (container +
run-point; their flags are reproduced in `items/command`).

Unit tests of the fork: 60/60 passed (bench tests, recorded 2026-10-08); the recorder itself has no dedicated test.

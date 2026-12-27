Title: feat(vllm): DeepSeek-V4.1-Flash vLLM 1P1D example on MI355X (vLLM main + upstream PRs), image, and the infera changes it needs

# Description

Adds a runnable kit for **DeepSeek-V4.1-Flash (MXFP4) served with vLLM, PD-disaggregated as one prefill and one decode engine** (1P1D), each DP2 × TP1 on two MI355X GPUs, KV over Mooncake RDMA, a UMBP host-DRAM KV tier on the prefill, DSpark speculative decoding (2 tokens), fronted by the infera router. The recipe is tuned for InferenceX's AgentX benchmark at concurrency 1152 on the four GPUs.

The engine is **vLLM main plus upstream PRs**: the image rebuilds the nightly's vLLM from `vllm-project/vllm` at a pinned commit and cherry-picks the commits listed in `vllm-prs.txt`, each checked to be on its PR's head. Nothing is patched at run time.

- `examples/vllm_1p1d_dsv41_flash`: the kit (cluster wrappers, `engine/`), smoke / accuracy gate, golden-acceptance switch, InferenceX AgentX client.
- `deploy/docker/Dockerfile.vllm-main.dsv41` + `Dockerfile.vllm.dsv41`: the image (vLLM from source + PR commits, then the infera layer).
- infera: router listen backlog, idle upstream connection timeout, hyper 1.12.0, vLLM DP engine load balancing, THP off for the vLLM child, serial Mooncake legs for the Python router.

The image runs vLLM PRs that are not merged yet; the numbers are measured with InferenceX's own client and scoring as a reference for vLLM PD on MI355X.

## Type of change

- [ ] Documentation change (change only to the documentation, either a fix or a new content)
- [x] Bug fix (non-breaking change which fixes an issue)
- [x] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [x] Infra/Build change
- [ ] Code refactoring

## Changes

**infera**

- Rust router, `--listen-backlog` (default 4096, `INFERA_ROUTER_LISTEN_BACKLOG`): the HTTP listener binds with an explicit accept backlog. `TcpListener::bind` listens with 128, and AgentX opens ~1,000 client connections within a second at its warm-up phase switch; the kernel reset those whose SYN cookies failed.
- Rust router, idle upstream connections leave the pool after `INFERA_UPSTREAM_POOL_IDLE_S` (default 4 s), below uvicorn's 5 s keep-alive: reusing a connection the engine is closing failed the request before the engine saw it (#247's change; Rust test).
- Rust router, hyper 1.10.1 → 1.12.0: 1.10's HTTP/1 dispatcher could leave a streamed body's chunked terminator unsent (hyperium/hyper#4143, fixed in 1.11.1); 1 of 8,490 requests in an AgentX warm-up waited forever for `[DONE]`, which aborts the run.
- vLLM engine, `INFERA_VLLM_DP_ENGINE_LB=1` (opt-in): a DP engine registers as one worker, so vLLM's own DP balancer picks the rank (the content of the closed #250; `tests/unit/engine/test_vllm_dp_identity.py`). This recipe does not use it: the router picks the decode rank by input demand.
- vLLM engine, `INFERA_VLLM_THP_DISABLE=1`: `prctl(PR_SET_THP_DISABLE)` in the vLLM child before exec, so the engine and its workers fault no transparent huge pages (THP faults drive compaction, which migrates pinned host pages and makes KFD evict the GPU queues).
- vLLM engine, `gem_mooncake`: the `canonical_kv` opt-in (vLLM main has the same key since; kept for the older nightly base).
- Python router, `INFERA_VLLM_MOONCAKE_SERIAL=1` for the vLLM Mooncake protocol (the Rust router has `--vllm-mooncake-serial`, which the kit uses; `tests/unit/router/test_vllm_mooncake_protocol.py`).

**Image**

- `Dockerfile.vllm-main.dsv41`: the vLLM ROCm nightly `nightly-44d15cc43` (kept: ROCm, torch, aiter 0.1.31.post1, Mooncake, MORI with UMBP, FlyDSL) with its vLLM replaced by a git checkout of `44d15cc43` (the same commit), the Rust frontend and the gfx950 extensions built from it, amd-kernels at the tag vLLM pins; then the `vllm-prs.txt` commits, each of which must be on its PR's head and apply cleanly (`<merge>@m2` takes a PR's merge of main as its net change). `/opt/vllm/VLLM_BUILD_INFO` lists them.
- `Dockerfile.vllm.dsv41`: the infera layer on that base (or, with `VLLM_SOURCE=nightly`, on the older plain nightly with the kit's anchor patches): the GEM KV allocator, the UMBP pool shim, infera from this tree, the Rust router, and a self-check (again with GPUs after the build).
- `native/hip_gem_alloc.c`: the GEM allocator of `deploy/docker/gem/hip_gem_alloc.c` (#256) plus HIP IPC for GEM buffers (the exporter's dma-buf fd through `pidfd_getfd`, mapped by HIP VMM), which the UMBP standalone server needs to map a GEM prefill KV cache. It stays a separate file so the GLM-5.2 image (#256) is unchanged; the two can become one once that image is validated with it.
- `native/umbp_vmm_pool.c`: an LD_PRELOAD shim for the UMBP standalone server that backs its DRAM pool with HIP VMM host memory instead of `hipHostRegister`ed pages, which KFD tracks as userptr (any page migration under them evicts the server's GPU queues until the whole pool is revalidated).

**vLLM PRs** (`vllm-prs.txt`, 30 commits on `44d15cc43`). Measured: A/B on two GPUs (one engine, same GPUs, image / image + PR / image) unless it says full P/D run.

| PR | what | switch | measured |
|---|---|---|---|
| vllm-project/vllm#63998 | Mooncake sends the KV of a prefill that finishes `STOPPED` | always | needed for P/D |
| vllm-project/vllm#69230 | Model Runner V2: profile the spec-decode verify step's logits | always | decode no longer OOMs after start-up |
| vllm-project/vllm#72384 | UVA buffers in HIP VMM host memory | `VLLM_ROCM_UVA_HIP_VMM=1` | throughput unchanged (stability change) |
| vllm-project/vllm#72388 (on #71277) | MoE dispatch as an MXFP4 all-gather, DeepSeek-V4.1 a4w4 window | `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1` | prefill +16.9%, decode c512 +4.5%; GSM8K unchanged |
| vllm-project/vllm#72389 | the DSpark draft MoE keeps its shipped activation precision | with the a4w4 opt-in | no throughput change |
| vllm-project/vllm#72385 | MoE combine as an FP8 exchange (lossy) | `VLLM_MOE_AG_RS_FP8_COMBINE=1` | prefill +5.3%, decode c512 +1.2%; GSM8K unchanged |
| vllm-project/vllm#74895 | decode: FP8 combine overlapped with GEMM2 in column blocks | `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2` | +2.3% at the recipe's decode batch |
| vllm-project/vllm#72394 (with #70331) | prefill MoE: AG → experts → RS split into overlapped slices | `VLLM_ROCM_MOE_SPLIT_AG_RS=1` | full P/D run without it: −3.0% (different nodes) |
| vllm-project/vllm#72397 (with #72396, on #73258) | shortest-prefill-first admission that sees UMBP hits ahead of admission | `--scheduling-policy shortest_prefill_first` | full P/D run: +3.6%, TTFT p90 17.8 → 7.8 s (different nodes) |

**Example** (`examples/vllm_1p1d_dsv41_flash`)

- `cluster/`: one wrapper per site / RDMA registration mode (`cluster.crusoe.sh`, `cluster.gem.sh`, `cluster.peermem.sh`) and `preflight_rdma.sh` to pick one.
- `engine/leg.sh` carries the recipe: InferenceX's c384 vLLM point for DeepSeek-V4.1-Flash split into two legs, plus (`RECIPE=agentx`, default) DSpark 2, eager prefill with a 32k batch, 8k long-prefill chunks and shortest-prefill-first, decode `FULL_DECODE_ONLY` graphs up to 2304 tokens and 512 sequences, the PR switches above, and the decode's aiter fused-MoE table with three a4w4 buckets on a neighbour's row (`engine/dmoe_table.py`, written from the image's own table at start).
- The router runs kv-aware with `--vllm-mooncake-serial` and `--kv-default-thinking`: the DeepSeek-V4.1 encoder (#271) defaults to SGLang's non-thinking render, while vLLM's `deepseek_v41` renderer opens a chat that sets no thinking with a `Reasoning Effort: 75` system line and closes it with `<think>`. Without the flag a two-turn probe found 0 prefix hits in 16 prefill picks (the render-parity probe only asks SGLang workers, so nothing else shows it).
- `engine/smoke.sh`, `accuracy.sh` (GSM8K 200, needles 16k / 64k / 128k), `golden.sh`, `agentx.sh`; README with the recipe, results and notes; `PATCHES.md` with the status of every change the kit carried.

## Results (crusoe MI355X, amdgpu 6.16.13, AgentX c1152)

RESULTS_PENDING

## Validation

| item | result |
|---|---|
| image build (`build_image.sh`, this branch at 6457dfdf4) | `/opt/vllm` tree identical to a local replay of `vllm-prs.txt` on `44d15cc43` (30 commits); self-check incl. GPU: VERIFY OK |
| `pre-commit run --all-files` (Python 3.10, as CI; cargo-fmt in the Rust row) | pass |
| `pytest -m "not slow and not integration"` (Python 3.10, as CI) | 3,373 passed, 729 skipped |
| Rust: `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked` | clean; 519 passed |
| bring-up, `smoke`, `accuracy` gate, kv-aware two-turn check (main's DeepSeek-V4.1 router encoder against vLLM) | GATE_PENDING |
| AgentX c1152 | RESULTS_PENDING |

AI assistance was used to write this change and description.

# Checklist:

- [x] The functionality is complete
- [x] I have commented my code, particularly in hard-to-understand areas
- [x] I have made corresponding changes to the documentation
- [x] My changes generate no new warnings
- [x] I have added tests that prove my fix is effective or that my feature works
- [x] New and existing unit tests pass locally with my changes

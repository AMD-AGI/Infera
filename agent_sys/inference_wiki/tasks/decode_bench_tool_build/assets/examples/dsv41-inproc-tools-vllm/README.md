# DeepSeek-V4.1 Flash vLLM full speculative decode tools

## Purpose

Run Tool 3 through the actual vLLM target and DSpark draft forwards and CUDA graphs using real weights. Tool 2 captures per-operator graph work from that engine, including the full speculative step.

## Result

The GPU measurement used vLLM revision 9c1d45c21 on MI355X, DP2/TP1, DSpark K=5 and synthetic acceptance length 3.51. At one matched shape (224 requests per DP rank, ISL 173000), the same-fill Tool 3 step p50 was 108.14 ms versus served iteration median 104.27 ms (+3.71%). The different-fill comparison was 104.30 ms (-0.03%). Tool 2 full-step time was 103.38 ms with per-op rollup ratio 0.935. Five unprofiled points pass target/draft graph and acceptance gates. See [measurements](items/result/summary.json) and [CPU replay](items/result/replay_20261214.txt).

## How to run

Run `WORK=/path/to/owned/wiki-artifact-run MODE=replay bash items/command` in a Python environment with pytest to replay three CPU suites, verify stored graph points, and regenerate client-side comparison data. Set MODE=gpu, MODEL_DIR and IMAGE to run the actual decode and server reference; a compatible image with the pinned vLLM build and idle MI355X devices is required. `create_container.sh` refuses an image whose `docker image inspect -f '{{.Id}}'` differs from `PINNED_DIGEST`; that ID is the config digest on the classic image store and the manifest digest on the containerd store, so record the ID your node reports before overriding `PINNED_DIGEST` for a rebuild.

## Interface

[Tool 3](items/codes/dsv41_inproc_tools_vllm.packup_20261214/kit/vllm_inproc/tool3_spec_step/README.md) exposes batch, ISL, OSL, KV initialization and speculative settings. [Tool 2](items/codes/dsv41_inproc_tools_vllm.packup_20261214/kit/vllm_inproc/tool2_perop/PARITY_tool2_vllm.md) measures operator work in the actual engine. The kit and CPU tests are included.

## Boundary

Single-shape same-fill serving equivalence, synthetic acceptance and synthetic context. The original serving iteration log and Tool 2 point directories were omitted from the source packup; stored summaries identify this boundary. The GPU aggregate command was assembled from successful constituent steps. The separately stored profiled point is a graph-gate rejection control. No optimization gain or complete multi-shape native-text equivalence is claimed.

Source: private knowledge snapshot PR 22, revision `3a34d35b9e25c3e924d498ea5180d4f61a4cc046`, Handoff `dsv41-inproc-tools-vllm`; local paths and owner-specific launcher defaults made portable.

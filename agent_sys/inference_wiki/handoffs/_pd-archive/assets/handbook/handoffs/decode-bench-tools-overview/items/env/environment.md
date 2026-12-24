# Environment (per tool, as recorded in the child handoffs)

| item | tool 1: fake-input decode | tool 2: per-op micro-bench (teammate, 2nd) | tool 3: in-process whole-step bench |
|---|---|---|---|
| hardware | MI355X (gfx950), single node, 4 or 8 GPUs | MI355X, 288 GB HBM, 256 MB MALL, single node | MI355X (gfx950), single node, 4 or 8 GPUs |
| SGLang | fork `402df1e1e453e1e85ec0f5ac4052d36598cc691a` | `0.5.18.dev20260825+g0c7ff19e3b` (2026-09-03 reports); AKLR CI on the upstream SGLang ROCm v0.5.22 image | fork `402df1e1e453e1e85ec0f5ac4052d36598cc691a`; port to `a9fb1c3238` (v0.5.19-based) |
| AITER | `2c71811b32c8ce2e1266aedaec199df7d90f597d` | `757caae5+dirty` (2026-09-03); the AKLR repo can ship its own aiter (check the Versions table) | `2c71811b32c8ce2e1266aedaec199df7d90f597d` |
| torch / triton / ROCm | from `${IMAGE}` (built on the upstream `v0.5.18-rocm720-mi35x` SGLang image) | torch `2.11.0+rocm7.2`, triton `3.7.0`, ROCm `7.2.26015` (2026-09-03) | torch 2.9.1+rocm7.2.0, triton 3.7.0, FlyDSL 0.3.2, ROCm 7.2 |
| model | GLM-5.2-MXFP4, fp8_e4m3 KV, EAGLE 5 / topk 1 / 6 draft tokens, `${MODEL_DIR}` | same model, real weights | same model, real weights |
| acceptance | `SGLANG_SIMULATE_ACC_LEN=3.61` (method match-expected, token mode real-draft-token) | `SGLANG_SIMULATE_ACC_LEN=3.61` for MTP runs | `--accept-length 3.61` (sets the same env before import) |
| launch | `docker` container of `${IMAGE}`, HTTP server + benchmark client | plain python, one process per TP rank inside `${IMAGE}` | plain python3 (`torch.multiprocessing.spawn`), never torchrun, inside a digest-pinned container |

None of the three was run on the later v0.5.22-based overlay stack used for the PD-AgentX best results.

# Code for the EP4 expert-placement lever

Byte-identical copies from the phase-3 pack-up (sha256 equal to the pack-up; comments inside name campaign nodes and
the original author tag, kept unchanged so the hashes match).

| file | sha256 | what / why / how |
|---|---|---|
| `a4hist-vs-1106.diff` | `c8a98fd230bd3766640757a2842f5e5cd5af7fc9c6bb906c743a2066c2a189dc` | Histogram logger (overlay `kf2-a4hist-1106`), additions only, on the image file `.../kernels/ops/moe/mxfp4_compact_a4_moe.py`: a graph-capturable device ring of per-call 256-expert routed-row counts per MoE layer, dumped by global rank 0 from a daemon thread every `SGLANG_YIHOU_KF2_A4_HIST_PERIOD` s to `<dir>/a4hist_rank0_<time>.npz`. On only when `SGLANG_YIHOU_KF2_A4_HIST` is set. |
| `epperm-ep4-vs-1106.diff` | `f0bb088cace9f7abf238acfb3dff199b28c8459225b900400dd07088d431a121` | EP placement hook (overlay `kf2-epperm-ep4-r1`) on the image file `.../srt/rocm_muse_spark/model.py`: loads the perm json, maps loader expert ids logical -> physical (stacked loader via the inverse perm, per-expert loader via perm), and remaps `topk_ids = perm[topk_ids]` after `route()`. Default off (`SGLANG_YIHOU_KF2_EP_PERM` unset). |
| `ep4_analyze.py` | `78bb645e1b84eb67aaa229443fa4837760aa8b8bf396e6f41ff866b049350fd7` | Offline fit/evaluate: merge dumps, skip warm-up calls, LPT per layer on mean compact-A4 blocks (64 slots per rank), time model 4.3 us per block, report identity vs fitted wait; `--perm` evaluates a given table. Writes `ep4_balance.json`, `perm_ep4.json`. |
| `ep_trace_cmp.py` | `649b956162f1ac5ef5bc5a0e2143173be09b7ec80d3ead93d78ef2e34bdfb8cd` | In-server check from 4 rank traces: per-(step, layer) `_expert_a4` time per rank -> spread and wait; `muse_finalize_allreduce` median per rank; VERIFY window median. |

Full overlay files, the fitted `perm_ep4.json` (sha256 `0b024c86b6fcaa86be1b8f71257aae05240dc97a9bea8b3c6db5a9a5d67d8b39`),
the identity table and the GPU tests (`test_epperm_ep4.py`, `test_hist_1106.py`) are in the pack-up
`patches/kf2-epperm-ep4-r1/` and `patches/kf2-a4hist-1106/` (see `items/env/environment.md`). They are model- and
image-specific and not copied here.

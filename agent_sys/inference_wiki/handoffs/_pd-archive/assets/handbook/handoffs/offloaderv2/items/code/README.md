# Code items

## 0001-offloader-keep-is_shuffled.patch (the is_shuffled fix; upstream sglang PR #45484)
- What: `_CpuParamOffloader.create_device_tensor` copies `is_shuffled=True` from the pinned host parameter onto the
  device tensor it creates on each onload.
- Why: `.to("cuda")` returns a fresh tensor without the Parameter's Python attributes. During forward,
  `functional_call` substitutes that tensor for `layer.w13_weight` / `layer.w2_weight`; MoE apply paths (mxfp4, fp8,
  quark W4A8 MXFP4 MoE) and aiter `fused_moe` choose the preshuffled kernel family from `is_shuffled`. Offloaded layers
  would otherwise run a kernel family that does not match the preshuffled data (code read; never run unpatched).
- How: deployed as a read-only bind mount of the patched file over `srt/utils/offloader.py` in the PREFILL container
  only (sglang 0.5.21 image; hunk line numbers from that file). Upstream PR #45484 adds a CPU-only unit test
  (`test/registered/unit/utils/test_offloader.py`) that mocks `_move_param_to_cpu` (no pinning without an accelerator)
  and `Tensor.to("cuda")` with a CPU copy that drops attributes; it fails on upstream main and passes with the fix.
- Scope: `cpu` mode only. `shm_cpu` / `sharded_gpu` lose the flag via `_move_param_to_meta` too; not fixed, not run.
- For a new model: list every attribute your kernels read off weights (`grep -rn "getattr(.*weight\|hasattr(layer\."`)
  and carry all of them, not only `is_shuffled`.

## h2d_bench.py (the H2D gate microbenchmark)
- What: pinned host -> device copy bandwidth per GPU with a buffer the size of one offloaded layer per GPU (1.21 GB,
  8 reps): each GPU alone; all GPUs concurrent; all concurrent H2D + D2H; all concurrent with a 64 GiB extra pinned
  host allocation present (a scaled-down stand-in for a HiCache pinned pool).
- Run inside the serving image with the prefill GPUs visible: `python3 h2d_bench.py out.json`.
- GLM-5.2 host result (GB/s per GPU): alone 45.2-46.0; concurrent 34.6-46.3; concurrent H2D+D2H 17.8-19.0;
  with 64 GiB extra pinned 29.9-31.2. Set SZ to your bytes per offloaded layer per GPU.

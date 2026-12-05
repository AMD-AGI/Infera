# Indexer port to the AKLR v0.5.23 image: step (1) top-k source vendoring (CPU only, NOT published; forge2 12-05)

Status: lead 12-05: CPU vendoring only; no GPU iterations, no flydsl swap, nothing published, until the user decides.

- `vendor_topk10.py` -> `vendor_kf10/`: sglang 5d521f0d2a (1.0) `jit/csrc/deepseek_v4/topk_v2.cuh` + `include/sgl_kernel/
  deepseek_v4/topk_impl.cuh` + the transitive closure of their `<sgl_kernel/...>` includes (12 headers: bits.h, math.cuh,
  ptx/barrier.cuh, ptx/utils.cuh, runtime.cuh, tensor.h, tile.cuh, type.cuh, utils.cuh, utils.h, vec.cuh, warp.cuh).
  Written twice: `include/sgl_kernel/...` unchanged (the checkout's text-patch anchors need the original text) and
  `include/sgl_kernel_kf10/...` with includes renamed, so the generated source (after the same rename) can never pick up
  a 0.5.23 header of the same name. 0.5.23's load_jit accepts extra_include_paths; its generated wrapper includes only
  tvm-ffi headers (compile/spec.py), so no sgl_kernel header of the image enters the TU.
- Remaining work for a full indexer port (not started, needs a decision + a GPU node): (a) point the four JIT build sites
  (indexer_decode.py _topk_short_module / short2tab, candidate_blocks_hip.py topk2tab / wide / long) at vendor_kf10 and
  rename includes in the generated text; (b) private copy of 1.0's dsv4/topk.py (+ candidate_table, SGLANG_TOPK_V2_MODE,
  occupancy) because candidate_blocks_hip.py also calls the image's plan_topk_v2 / topk_transform_paged_v2, which differ
  in 0.5.23; (c) sglang.kernels.arch compat; (d) shim max_kv_len -> max_context_len fallback; (e) the Forge rowgroup
  kernel (flydsl 0.4.2 style) converted to the image's flydsl 0.4.0, or flydsl 0.4.2 shipped in D.

## Upstreaming TODO (security review flag, lead 12-05; not exploitable in our runs: /tmp is a per-run yihou dir)
The Forge indexer checkout writes generated JIT sources to predictable shared paths and reuses an existing file
without checking it: candidate_blocks_hip.py `tempfile.gettempdir()/sglang_topk2tab/topk2tab_<digest>.cuh` (and the
same pattern in `_topk_wide_module` / `_topk_long_module` and indexer_decode.py `sglang_topk_short*`), in the round-3
checkout 7a52496 and the ported copies (test_ck2, test_ck3, the overlay6_0523_idx* arm dirs). The port's own helper
`_kfov_kf10.write_source` (`<tmp>/kfov_kf10_jit/<stem>_<digest>.cuh`) has the same pattern. Before any of this goes
upstream (sglang PR): use a user-owned 0700 cache dir with an ownership/permission check, and either hash-verify the
existing file against the digest or always rewrite it atomically (write tmp + os.replace) before load_jit.

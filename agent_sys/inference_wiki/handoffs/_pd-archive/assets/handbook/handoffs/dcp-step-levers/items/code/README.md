# Code item: keep-kv-b-bf16.patch (SGLang, local commit 636cc68dd0; upstream draft #46828)

- What: an opt-in env `SGLANG_DSA_DCP_KEEP_KV_B_BF16` (default off). When set on a DCP rank (`attn_dcp_size > 1`), the
  gfx950 loader skips the per-tensor FP8 (e4m3fn) conversion of GLM's BF16 `kv_b_proj`. DCP1 legs (e.g. a PD prefill),
  other architectures and non-BF16 weights keep the existing policy. A CPU unit test covers the policy matrix.
- Why: `--dcp-replicate-q-proj` (default True with the a2a merge backend) prepares full-head Q weights only from a
  BF16/FP16 `w_kc`. With the FP8 conversion it prepared 0 of 78 target layers, so every layer kept a per-layer Q
  all-gather over the DCP group. With the env, the startup log reads `prepared full-head Q weights for 78 MLA layers`.
- Effect on GLM-5.2 (decodebench T10, 34K, two pairs with GPU halves swapped): -0.4 / -1.6 / -1.7 / -1.7 ms/step at
  N = 8/16/24/32 (~-3 %); weights +0.34 GB/GPU, KV -0.28 %. Mixed AgentX C40 26,152 vs 26,277 tok/s/GPU (neutral).
- Costs not visible in the weight delta: the full-head `q_b` and `w_kc` copies are allocated after KV sizing
  (code estimate 5.86 GiB/GPU for 79 layers; observed 5.29 GiB in the pool-end -> capture window); q-rep also turns
  off the fused bmm + rope + KV-write kernel (code read).
- Split-indexer commits (a78ff55a8b, a04c3f8e0c, 6ffb90ae6b, 0347a6d47e, a6ea78e322, 93034eba91, ~1,360 diff lines) are
  not copied here. Upstream, sglang PR #42618 implemented the same direction (local top-k + all-gather + global merge)
  and was closed in favour of #44322; the long-context timing was contributed there and no competing PR was filed
  (status as of 2026-10-27).
- For a new model: port the idea, not the lines. List every place where a weight dtype/quantization conversion can
  disable an optimized parallel path, and log how many layers each path actually prepared.

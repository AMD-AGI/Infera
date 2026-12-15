Hi @Fangzhou-Ai @vgokhale, following up on my comment of 12-07.

I rebased this PR onto main (`c2f0c639c`) and addressed the four findings of the review on a branch: https://github.com/llying-001/aiter/tree/llying/sparse-mla-fused-q-rope. The rebased commit `a2a670858` keeps Fangzhou as the author; four commits follow it:

- **F1** (`4a96ee008`): `_check_q_rope_fusion` now requires `q_scale` to be one contiguous float32 element on q's device and raises otherwise; `sparse_mla_fwd` passes it to the kernel as is (no `.to`, `.contiguous` or `.reshape`). A CPU test, `test_q_scale_is_checked_not_converted`, covers the check.
- **F2** (`c1f631f4f`): `test_sparse_mla_fused_q_rope` compares the fused mode with `reference()` (PyTorch only: RoPE and cast of q, attention with the sink over the dequantized cache, and the inverse-RoPE epilogue for the non-bf16 output modes). There is no `sparse_mla_fwd` call on the reference side. Against an f32 reference the old inputs made attention nearly one-hot, where e4m3 probability rounding plus MXFP8 output rounding could exceed the tolerance, so the inputs changed: data std 2 → 1, top-k cache 8 → 0.5, and `q_scale` 1 → 2⁻⁴ so that `1 / q_scale` and its fold into the score scale are covered.
- **F3** (`58c369883`): `q_norm_eps` and `q_raw_norm` are removed rather than tested; nothing calls them (the vLLM integration uses the RoPE-only path).
- **F4** (`cee731e16`): `qcs_stride` is in `_sparse_mla_fp8_repr`'s key list. `APPLY_Q_NORM` is gone with F3.

Tests on MI355X (gfx950), the vLLM ROCm nightly image of vLLM main `44d15cc43`, with the branch's `sparse_mla.py` and `sparse_mla_fp8.py` over the image's aiter and the branch's `op_tests`:

```
$ python3 -m pytest -q op_tests/triton_tests/attention/test_sparse_mla.py -k "fused_q_rope or fp8 or q_scale"
125 passed, 62 deselected
```

@Fangzhou-Ai, could you pull these commits into this PR, or give us push access to its branch? If we have not heard back by <DATE: 2 business days after posting>, we will open a new PR from this branch that supersedes #7997 and keeps your authorship of the original commit.

- With `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, DeepSeek-V4.1's target MoE runs a4w4 as before. Its DSpark or MTP draft MoE keeps the default a8w4 path (`use_mxfp4_w4a4_dsv4=False`, SEPARATED a4w4 weight shuffle not applied).

  The new test, with `config.py` from the base commit (899943466f) vs. this branch:

  ```
  pytest -q tests/kernels/moe/test_rocm_aiter_moe.py -k target_model_only
  # base config.py
  FAILED tests/kernels/moe/test_rocm_aiter_moe.py::test_aiter_moe_a4w4_dsv4_target_model_only[dspark_head-False]
  FAILED tests/kernels/moe/test_rocm_aiter_moe.py::test_aiter_moe_a4w4_dsv4_target_model_only[eagle_head-False]
  E           assert True is False
  2 failed, 2 passed, 121 deselected, 6 warnings in 2.91s
  # this branch
  4 passed, 121 deselected, 6 warnings in 2.75s
  ```

- At 31cb515a80 (this head), the new test no longer skips on `rocm_aiter_ops.fused_moe_supports_quant_dtype_a()`, a helper that is not on main (the test failed there with `AttributeError`; the opt-in does not depend on it). In the vLLM ROCm nightly image of main 44d15cc43 (one MI355X), with this PR's files mounted over the installed package:

  ```
  python3 -m pytest -p no:cacheprovider -q -rfEs "tests/kernels/moe/test_rocm_aiter_moe.py::test_aiter_moe_a4w4_dsv4_target_model_only"
  # this PR
  4 passed, 3 warnings in 0.68s
  # image as shipped
  2 failed, 2 passed, 3 warnings in 0.64s   (dspark_head-False, eagle_head-False)
  ```

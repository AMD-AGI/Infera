@khluu @Harry-Chen could you review the `.buildkite` part as code owners? It is four lines: `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py` is added to the source dependencies and the commands of the MI355 "FP4 and INT4 MoE Kernels" step (`test_areas/kernels.yaml` and its `test-amd.yaml` mirror), so the file's gfx950 tests run in CI. The step passed in build #111625.

@shen-shanshan since your approval, the MXFP4 dispatch became opt-in per model (only GLM-5.x sets `allow_mxfp4_dispatch`), the prepare/finalize check uses `isinstance`, and main is merged, including #69616 (the `naive_dp_ep.py` conflict is resolved by keeping both helpers). Could you take another look?

The one failing step, CPU-Qwen4Exp Model Tests, fails on main too (build #111618 at d19a47c93c).

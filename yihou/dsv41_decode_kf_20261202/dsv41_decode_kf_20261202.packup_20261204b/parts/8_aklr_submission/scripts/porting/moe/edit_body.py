import pathlib
p = pathlib.Path("/var/tmp/yihou/aklr_pr/moe/PR_BODY.md")
s = p.read_text()
SCHEMA = "fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384/c670e72552835ecb.json"


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)


rep("""> **Draft.** The route extension, the Points and their unit tests are in; the kernel (`kernel.sources` of the new
> schema) is not yet. It is a port of a KernelForge result on SGLang 1.0 / AITER `581579ab` to this repository's
> FlyDSL kernel ABI and to the 0.5.23 image, and lands on this branch before the PR leaves draft. Nothing below was
> run on a GPU (see **Not run**).""",
"""> **Draft.** The route extension, the Points, their unit tests and the kernel are in. The kernel is a port of a
> KernelForge result on SGLang 1.0 / AITER `581579ab` to this repository's FlyDSL kernel ABI. It was compiled for
> gfx950 on a CPU (FlyDSL compile-only), never run: nothing below ran on a GPU (see **Not run**).""")

rep("""- **New `fused_moe@1.0` schema** (`fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384/cf850291411807e6.json`),
  kernel-less in this revision, at the 21 decode row counts""",
f"""- **New `fused_moe@1.0` schema** (`{SCHEMA}`)
  with its FlyDSL kernel, at the 21 decode row counts""")

rep("""- **Kernel (pending on this branch)**: KernelForge's DeepSeek-V4.1 EP4 A8W4 decode path: one FlyDSL prologue
  (routing sort in LDS, `out` zeroing and the MXFP8 activation quant in one launch), FlyDSL stage 1 with
  per-row tiles (t32x64 k-split 2 at 24-48 rows, t32x128 3 waves at 72-528, t64x256 / t64x128 at 576-960) reading
  A scales by token, an XCD-padded grid, a per-M-block w1 cache policy and a uniform w1 descriptor; FlyDSL stage 2
  with an XCD-chunked tile order, per-row BN/BK and a neighbour-aware w2 cache policy (`mxfp4_moe_gemm2_bpol`).
  It is carried as a FlyDSL kernel with AITER's FlyDSL MoE modules vendored beside it, as
  `fused_moe_interleave_..._model_dim4096_n_experts32_..._global_experts256/bf632f3d14712f5c.json` does.""",
"""- **Kernel** (`kernel.py::run`, `requires: {"flydsl": ">=0.4.0"}`, no AITER import): KernelForge's DeepSeek-V4.1
  EP4 A8W4 decode path in three FlyDSL launches: a prologue (routing sort in LDS, `out` zeroing and the MXFP8
  activation quant by token in one launch, `compile_dsv41_sort_zero`); stage 1 with per-row tiles (t32x64 k-split 2
  at 24-48 rows, t32x128 3 waves at 72-528, t64x256 / t64x128 at 576-960) reading A scales by token, an
  XCD-padded grid, a per-M-block w1 cache policy and a uniform w1 descriptor; stage 2 (AITER's `gemm2_a4w4_port`)
  with an XCD-chunked tile order, per-row BN/BK and, on five rows, a neighbour-aware w2 cache policy
  (`mxfp4_moe_gemm2_bpol`). `kernel.py` holds the per-row plan: the AITER `fused_moe` dispatch of the KernelForge
  tree for these rows (its tuned rows of `dsv41_fp8fp4_tuned_fmoe.csv` with the KernelForge overrides), written as
  tables, and the launch sequence of `fused_moe_2stages` for them. The other 17 sources are AITER `581579ab` FlyDSL
  modules (the three KernelForge edited as KernelForge left them) vendored beside it with relative imports, as
  `fused_moe_interleave_..._model_dim4096_n_experts32_..._global_experts256/bf632f3d14712f5c.json` does, plus
  `aiter_stubs.py` for the four AITER names they read. Edits to them for the source audit (SA1, SA3), each
  checked to leave every compiled code object byte-identical (see **Kernels**): the unused stage-2 builder of
  `mixed_moe_gemm_2stage_common.py` and the unused body of `mxfp4_gemm2.py` dropped; stage 1's per-iteration state,
  rebound with `nonlocal`, held in one namespace; a `global` flag in `kernels_common.py` a dict entry; one
  `ndarray.tolist()` in `tensor_shim.py` a comprehension. AITER's environment switches the copied modules read
  (`MXFP4_G2_*`, `AITER_FLYDSL_KERNARG_PRELOAD*`, `AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE`) are left as AITER reads
  them; KernelForge ran with their defaults.""")

rep("""- The route now serves an expert-parallel call; with no kernel committed for its Points every such call falls back
  to SGLang inside the route (`fallback_reason`), so this revision changes no served kernel.""",
"""- The route now takes an expert-parallel call. Until CI writes the measurements of the new schema, dispatch serves
  none of its Points and every such call falls back to SGLang inside the route (`fallback_reason`).
- The kernel reads `w1`, `w2` and their scales in the layout AITER `581579ab`'s `fused_moe` reads (the KernelForge
  incumbent), which is the layout this contract's `gate_up_interleaved` variant names; that SGLang 0.5.23 hands this
  layout at EP4 is read from the code (the route's rank-local call already relies on it), not run.
- 528 rows run bucket 512's tiles and 24 rows bucket 64's, as the KernelForge dispatch does; rows the schema does not
  list stay on SGLang.""")

rep("""**Environment**: head `82bbe0408`, base `61fb0fce4` (main, 2026-12-04); CPU only (Python 3.12, torch 2.15.0+cpu,
no FlyDSL, no SGLang, no AITER).""",
"""**Environment**: head: this branch (route `82bbe0408` + kernel commit), base `61fb0fce4` (main, 2026-12-04); CPU
only (Python 3.12, torch 2.15.0+cpu; FlyDSL 0.4.2 and, in a second environment, 0.4.0, both compile-only; no
SGLang, no AITER).""")

rep("""### Kernels

Not in this revision. KernelForge evidence for the kernel this branch will carry (not `aklr validate`; the
production AITER `fused_moe` on SGLang 1.0.0.dev20261201 / AITER `581579ab` as the incumbent, cold rotated
weights, CUDA-graph replay, MI355X): geomean speedup **1.156x** over 1-20 requests a rank and **1.140x** over
20-40, every case correct at the 30 dB SNR gate. Whether `aklr validate --base origin/main` against this
contract's baseline in the 0.5.23 image reproduces this is not measured.""",
"""### Kernels

```text
$ python -m aklr validate --validators audit --base upstream/main <the schema>
audit: passed, findings: 0
```

`bench` (accuracy, speedup): not run (no GPU). KernelForge evidence for this kernel (not `aklr validate`; the
production AITER `fused_moe` on SGLang 1.0.0.dev20261201 / AITER `581579ab` as the incumbent, cold rotated
weights, CUDA-graph replay, MI355X): geomean speedup **1.156x** over 1-20 requests a rank and **1.140x** over
20-40, every case correct at the 30 dB SNR gate. Whether `aklr validate --base origin/main` against this
contract's baseline in the 0.5.23 image reproduces this is not measured.

Compile-only (`COMPILE_ONLY=1 ARCH=gfx950`, CPU placeholder tensors, `torch.cuda.current_stream` stubbed in the
harness): `run` built every launch at all 21 Points on FlyDSL 0.4.2 and on 0.4.0 (19 distinct gfx950 code objects:
2 prologue variants per row family, 6 stage-1, 12 stage-2 kernels). The code objects built from the audited sources
are byte-identical to those built from the unedited vendored modules (sha256 of each `gpu.binary`, 0.4.2). This
shows the kernel compiles and that the audit edits change no kernel; it shows nothing about results or speed.""")

rep("""`pytest tests/plugins/sglang tests/plugins/aiter`: **433 passed, 50 skipped** (CPU). `pytest tests/core`: 734
passed, 294 skipped, 28 failed, every failure `ModuleNotFoundError: No module named 'flydsl'` (FlyDSL is not
installed on the CPU machine; no test touches this change).""",
"""`pytest tests/plugins/aiter tests/plugins/sglang tests/core` (CPU, FlyDSL 0.4.2 installed): **1198 passed, 343
skipped**.""")

rep("""(ruff check/format, tests layout, tests scope, book lint). CI: not run""",
"""(ruff check/format, tests layout, tests scope, book lint); on the kernel commit's schema file: all hooks passed
(it is 494 KiB, under `check-added-large-files`' 500). CI: not run""")

rep("""- **The kernel**: `kernel.sources` of `cf850291411807e6.json` (port of the KernelForge DeepSeek-V4.1 EP4 A8W4
  path to the FlyDSL kernel ABI, vendored AITER FlyDSL modules, FlyDSL 0.4.0 of the image). Then, on MI355X:""",
"""- **The kernel on a GPU**: accuracy against `FusedMoeReference` and speedup against `FusedMoeBaseline` at the 21
  Points; the kernel has only been compiled. On MI355X:""")

rep("""changes outcome (no kernel for the Points).""",
"""changes outcome until CI has measured the schema's Points; after that, the EP4 decode calls at those rows run
this kernel where its measured speedup clears `AKLR_MIN_SPEEDUP`.""")

rep("""If wrong: wrong tokens from the kernel (validation's accuracy check and GSM8K would show it);""",
"""If wrong: wrong tokens from the kernel (validation's accuracy check and GSM8K would show it; neither has run);""")
p.write_text(s)
print("ok")

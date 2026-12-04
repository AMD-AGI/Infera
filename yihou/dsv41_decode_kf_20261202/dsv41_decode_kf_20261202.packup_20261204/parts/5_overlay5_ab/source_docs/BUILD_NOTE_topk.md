# topk overlay (aiter main 826369e9a router top-k only) -- node build note

Goal: in the image container (lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201, aiter 581579ab, sglang 5d521f0d2a)
run the DSv4.1 MoE router top-k on main's kernel
`aiter::topk_gating_kernel_opt_vwave<hip_bfloat16, hip_bfloat16, 384, 1, true, 0, false>` (arm-C profile: 317 -> 203
us/step at B32 L128k vs the image's `topk_gating_kernel_opt<..., 384, true, 0>`), every other aiter op from the image.
Not allowed any more: `PYTHONPATH=/cache/aiter_main` (arm C), which replaced all of aiter.

## Files (ab_overlay5/)
- `_ov_topk.py` -- the shim (OP "topk", MODULE "aiter"; `load_entry()`, `patch(m, E, hit)`); docstring = contract.
- `build_topk_main.sh` -- run INSIDE the image container; writes only `$DST` (/cache/...) and `$OUT` (/out/...); deletes nothing.
- `topk_main_manifest.sha256` -- sha256 of the 138 main files staged (csrc/include/**, csrc/kernels/topk_gating_kernels.cu,
  csrc/kernels/topk_gating/*, csrc/pybind/moe_topk_pybind.cu, 3rdparty/ck_helper/**) at 826369e9a.
- `smoke_topk_main.py` -- optional GPU smoke (image vs main on decode row counts: ids, weights, kernel names, us/call).
- `test_ov_topk.py` -- CPU unit test (stubs; passes on the dev host).
- `ref/aiter_main_826369e9a`, `ref/aiter_img_581579ab` -- shallow clones used for the diff (copy the first to NFS as MAIN_SRC).

## Node steps
1. Stage `ref/aiter_main_826369e9a` (only the 138 manifest files, 2.6 MB, are read) and this dir to NFS.
2. In the running image container (GPU not required for the build):
   `MAIN_SRC=<nfs>/aiter_main_826369e9a OV=<nfs>/ab_overlay5 DST=/cache/aiter_topk_main OUT=/out/topk_main_build SMOKE=1 bash <nfs>/ab_overlay5/build_topk_main.sh`
   Output: `/cache/aiter_topk_main/jit/module_moe_topk_kfmain.so`; log `$OUT/build_topk_main.log`; `SHIM_LOAD_OK` line =
   ABI/arch checks passed; with SMOKE=1 `$OUT/smoke_topk_main.json` (`all_main_vwave`, `all_ids_set`, `all_ids_exact`).
3. tool3 / server run: put ab_overlay5 on PYTHONPATH with a sitecustomize that does
   `_ENTRY["topk"] = _ov_topk.load_entry()` and `_SITES["aiter"] = ("topk", lambda m: _ov_topk.patch(m, _ENTRY["topk"], _hit))`,
   `KFOV_OPS=...,topk`, optionally `KFOV_TOPK_SO=<path>` (default above), `KFOV_TOPK_CHECK=1` (eager-only compare).
   Expect hit `topk` > 0 and `topk_orig_e128` (the 128-expert MoE stays on the image kernel) in kfov_<pid>.json.
   Profile check: kernel table shows `topk_gating_kernel_opt_vwave<...384, 1, true, 0, false>` 40 calls/step and no
   `topk_gating_kernel_opt<..., 384, ...>`.

## How the build isolates main
The image's own `aiter.jit.core.build_module` builds `module_moe_topk` sources under the new name
`module_moe_topk_kfmain` (-DAITER_EXTENSION_NAME => `PyInit_module_moe_topk_kfmain`) with
`AITER_META_DIR=$DST/meta` (core.py:883-890: AITER_CSRC_DIR = $AITER_META_DIR/csrc, so sources AND -I csrc/include are
main's), `AITER_JIT_DIR=$DST/jit` (artifact + build tree), `CK_DIR=<image CK>`, `GPU_ARCHS=gfx950`, `ENABLE_CK=1`.
Same hipcc flags and pybind11 setup as the image's modules (torch_exclude=True like the image's module_moe_topk), so the
pybind11 internals key should equal module_aiter_core's; the script and the shim both check it. These env vars exist only
in the build process; the runtime never sets them. The shim dlopens the .so by path (ExtensionFileLoader), registers it in
sys.modules only as `_kfov_module_moe_topk_kfmain`, and calls it exactly as the image's compile_ops(develop=True) wrapper
does: `_set_current_hip_stream(current raw stream)` then `topk_gating(torch_to_aiter_pybind(...) x4, renorm, scale,
score_func, num_shared, num_valid_rows)`, with the image core's aiter_tensor_t objects.

## API / ABI differences 581579ab -> 826369e9a (first-hand diff of the two clones)
Identical (byte for byte): `csrc/kernels/topk_gating_kernels.cu` (C++ entry `aiter::topk_gating`, params struct fill),
`csrc/include/moe_topk_op.h`, `csrc/pybind/moe_topk_pybind.cu`, the `MOE_TOPK_PYBIND` macro in rocm_ops.hpp (same
argument names/defaults), `csrc/include/aiter_tensor.h` (struct aiter_tensor_t layout), `enum AiterDtype`,
`aiter_stream.h`, `csrc/kernels/topk_gating/topk_sqrtsoftplus.cu`, the `module_moe_topk` entry of
optCompilerConfig.json, `3rdparty/ck_helper`, `ck_tile_shim.h`, and the `topk_gating_kernel_opt` signature.
Different:
- `csrc/include/topk_gating_kernels.cuh` (518 diff lines; commits after 11-07: #7922, #8056 wave32/gfx1250 vwave,
  #8258 gfx950 384-expert sqrtsoftplus via vwave WPT=1, #7338 readlane/DPP): new `topk_gating_kernel_opt_vwave`
  (same 11 launch arguments as `_opt`), and in `topk_gating_launch` a gfx950 branch: SF==SQRTSOFTPLUS && E==384 &&
  topk<=8 -> vwave<.., 384, 1, renorm, SF, false> for EVERY row count (no T gate; earlier branches are E=64/128 opt_n
  or wave32-only). E=64/128/256 keep the register kernel.
- `csrc/include/aiter_hip_common.h`: `__syncwarp` shim for HIP < 7 (inactive on the rocm10 image), gfx1250 A0 asm
  opt-in (irrelevant on gfx950). `aiter_opus_plus.h`: new MX fp8 helpers (not used by topk, not inspected further).
- CK submodule pin: image 96afae1, main 39483cc. The build uses the image's CK (only ck_tile/core.hpp via
  aiter_hip_common.h); if it fails to compile, point CK_DIR_OVERRIDE at a 39483cc CK checkout.
- Python `aiter/ops/topk.py` (+271/-119: plugin route, topk_decode_gate FlyDSL backends): NOT used; the shim keeps the
  image's Python semantics and calls only main's C++ binding.

## Unverified (needs the node)
- The build itself (no GPU / ROCm on the dev host); that the pybind11 ABI keys match; that main's header compiles
  against the image CK.
- Numerical equality of vwave vs the image kernel on real router logits (PR #8258 claims same tie order and checked
  ids + fp32 weight bits -- second-hand); smoke_topk_main.py and KFOV_TOPK_CHECK=1 measure it.
- That the 317 -> 203 us/step holds with only this kernel swapped (arm C swapped all of aiter). PR #8258's own table
  shows the gain under eager profiling and ~equal times under its graph-mode measurement (second-hand).
- torch.compile: the shim is a plain Python call (no torch_compile_guard custom op like the image's topk_gating_fwd);
  fine for graph-captured decode, would graph-break inside a torch.compile region.

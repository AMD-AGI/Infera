# How the Forge overlay integrates into an SGLang 0.5.23 D engine (no AKLR)

Everything here is read from the overlay sources in `nfs_overlays/overlay6_0523_idx/` (module docstrings of
`ab_overlay6/sitecustomize.py`, `_compat_0523.py`, `_ov_*.py`, `_kfov_kf10.py`, `build_topk_0523.sh`) and the chain code
`../e2e/kit_20261205-085319/pd/chain_env.sh`. Authors: forge2 (overlay), aklr-node (chain), 12-04/12-05.

## 1. Mechanism in one paragraph
The overlay is a directory mounted read-only into the D container at `/kfov6` plus a `.pth` file mounted into the image's
site-packages (`/opt/venv/lib/python3.12/site-packages/zz_kfov6_0523.pth`). Python executes the `.pth` line at start-up in
every interpreter: it `setdefault`s the KFOV_* env (so processes spawned with a reduced env still see them) and puts
`/kfov6` (and, for the idx arm, `/kfov6_flydsl`) first on `sys.path`. That makes `/kfov6/sitecustomize.py` the
sitecustomize of every Python process in the container. sitecustomize installs a meta-path finder that activates the overlay
lazily when sglang is first imported, loads each selected Forge checkout ("entry") under the image's own module names, and
monkey-patches exactly one call site per op with a shim (`_ov_<op>.py`) that routes covered shapes to the Forge kernel and
everything else to the original function. Nothing in the image is modified on disk; P engines get nothing.

## 2. Files (all verbatim in `nfs_overlays/`, md5 per arm in `OVERLAY_FILES.md`)
| file | role |
|---|---|
| `zz_kfov6_0523.pth` | one line: setdefault KFOV_OPS / KFOV_COMPAT / KFOV_FLYDSL_EXPECT / KFOV_REPORT / KFOV_TOPK_SO / KFOV_DUMP_S; `sys.path.insert(0, "/kfov6")` (+ `"/kfov6_flydsl"`) |
| `env.txt` | the same KFOV_* as `K=V` lines; chain_env.sh adds them to D's docker env |
| `mounts.txt` | `<src rel to overlay dir or abs>:<container path>` per line; chain_env.sh turns each into a D-only `-v ...:ro` |
| `ab_overlay6/sitecustomize.py` (981dfb4d) | activation, entry loading, isolation checks, counters, KFOV_REPORT dumps |
| `ab_overlay6/_compat_0523.py` | adds names missing in 0.5.23 / aiter 285579b6 (never replaces existing ones); flydsl version check |
| `ab_overlay6/_ov_{mhc,smla,gemm,indexer,topk,moe}.py` | one shim per op: covered-shape predicate, launch, hit keys |
| `ab_overlay6/_kfov_kf10.py`, `kf10_topk.py`, `kf10_vendor/` | private sglang-1.0 (5d521f0d2a) top-k JIT stack for the indexer checkout (14 headers incl. `source_location.h`) |
| `ab_overlay6/root/src/<run>/` | the Forge checkouts (entry .py + editable modules + COMMIT + EDITABLE_SOURCES.json); `root/rebuild_report.json` = expected HEADs (blob-chain check) |
| `ab_overlay6/tools/rebuild_src.py`, `import_closure.py` | rebuild `root/src` from the Forge patches; static import-closure check that fixes the load order |
| `build_topk_0523.sh` + `ab_overlay6/build_topk_main.sh` | builds `module_moe_topk_kfmain.so` from aiter main 826369e9a (`aiter_main_826369e9a_topk/`, here in `../kernels/topk/`) inside the arm image |
| `smoke_idx_0523_run.sh` (83675811), `ab_overlay6/smoke_idx_0523.py` (85f7624c), `ab_overlay6/smoke_topk_path_0523.py` (91eff55d), `ab_overlay6/smoke_kfov5.py` | the 1-GPU gate (steps a-d) |
| `summarize.py` | per-process kfov report summary (used by run_ab.sh) |
| `ab_overlay6/HITS_EXPECTED.md`, `check_hits.py` | expected hit keys per op (written for the 1.0-image tool3 A/B) |
| `GATE_READY` | forge2's marker that the dir passed static checks after the 07:43Z gate failure (text in the file) |

## 3. Activation (and the namespace-package bug)
- Trigger: sitecustomize's meta-path Finder watches imports. Activation runs right after the top-level `sglang` package
  executes, OR (ab_overlay5q fix, 12-04) before the FIRST `sglang.*` submodule executes. Reason (sitecustomize docstring):
  with cwd `/sgl-workspace` and `sys.path[0] = cwd` (as `python3 -m sglang.launch_server` in the image),
  `find_spec("sglang")` returns the repo-root namespace package `/sgl-workspace/sglang` with loader None, so a hook on the
  top-level module never fires; the image installs sglang editable via its own meta-path finder. In alk12 the recorded
  trigger was `sglang.srt.arg_groups` (kfov_30450.json `trigger`).
- On activation: (1) `_compat_0523.apply()` if `KFOV_COMPAT=0523`; (2) entries load in a FIXED order
  mhc -> indexer -> smla -> gemm -> moe -> topk (mhc first because the smla/indexer entries' imports reach mhc's editable
  modules; derived by `tools/import_closure.py`); (3) each entry's COMMIT must equal the HEAD in `root/rebuild_report.json`
  (`KFOV_EXPECT_COMMIT=0` disables); (4) isolation is enforced after loading: every module under a checkout must be one of
  that op's editable modules, each op's editable modules must resolve to its own checkout, each checkout finder must answer
  only for its own modules (alk12: `isolation ok, finders_probed 64, problems []`). Any violation raises -> the engine dies
  (by design: no silent mixed arm). No try/except around activation or patching.
- An unknown op name in KFOV_OPS fails activation. Empty/unset KFOV_OPS = no-op.
- `_compat_0523.apply()` adds (alk12 kfov report `compat`): flydsl 0.4.2 from `/kfov6_flydsl` (checked against
  `KFOV_FLYDSL_EXPECT`), `sglang.srt.utils.device` (alias of `sglang.srt.utils.common`),
  `aiter.ops.triton.utils.gemm_config_utils.clamp_num_buffers`, `aiter.utility.graph_alloc.capture_scoped_cache`, and a
  placeholder for the gfx1250-only `_pa_decode_sparse_fp8` (raises if launched).
- First-hand activation evidence: `../results/nfs_v3158/crsuse2-m2m-v3-158/pd/all.r1{1,2}.overlay.md` (9 of 44 processes
  activated = all `launch_server.py` ranks; entries mhc 3391e7d, indexer 7a52496, smla 5385992, gemm 02f7f9d, topk aiter main).

## 4. Per-op routing, coverage and fallback
| op (KFOV_OPS name) | patched call site (image sglang 0.5.23) | covered (Forge route) | fallback ("orig") | hit keys |
|---|---|---|---|---|
| mhc | `sglang.kernels.ops.layernorm.mhc_boundary_hip.hc_boundary_fused_deferred` and `.rmsnorm_with_sinkhorn` | x / pre_prev present, 1 <= M <= 256, H == 64*_NUM_SLICES, sinkhorn 20, hc_eps 1e-6, hc_mult 4 (+ the K2 fused launch on that y) | the checkout's original function | mhc_boundary, mhc_norm, mhc_norm_rowxcd |
| smla | `sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd` | h == 64, gfx950 trailer V4 cache, no pinned split count, extra (compressed) cache, n below the single-split threshold; n in the commit's tables -> per-row-count launch (`smla_n<n>`); n in {180,192,240} -> generic call (`smla_gen_n<n>`) | the image function body, which **still runs the commit's kernel modules** (installed under the image names) with aiter's default heuristic | smla_n*, smla_gen_n*, smla_orig_{untuned,big,swa_only,is_commit}[_n*] |
| gemm | `sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear` | plain [N, K] weight (weight_preshuffled False), no bias, 1 <= M <= 256 | the image function | gemm (no orig key counted in alk11/12) |
| topk | attribute `aiter.topk_gating` (read at every call by `biased_topk_jit_kernel_impl`) | bf16 gating [R, 384], bf16 bias [384], topk <= 8, no shared experts, sqrtsoftplus, renorm, gfx950 -> aiter main 826369e9a `topk_gating_kernel_opt_vwave<bf16,bf16,384,1,true,SQRTSOFTPLUS,false>` from `$KFOV_TOPK_SO` | the image `aiter.topk_gating` (e.g. the 128-expert gate: `topk_orig_e128`) | topk, topk_orig_<reason> |
| indexer (idx) | `sglang.srt.layers.attention.dsv4.low_ratio_backend_hip.low_ratio_index_topk_hip_decode` (+ radix module rebind) | target-verify, 6 draft tokens, 6*B rows: source layer via the commit's entry chain (`idx_source`), plain/reindex/page8 via the production body with the commit's module code (`idx_plain`, `idx_reindex`, `idx_page8`) | production body under a guard that disables the commit's 6-row grouping; still the commit's module code (`idx_orig_<reason>`); prefill `_extend` always guarded (`idx_extend`) | idx_* |
| moe | `aiter.fused_moe.fused_moe` | not usable on 0.5.23 (`_compat_0523.unportable()`: aiter.presorted_moe / moe_mxfp4_aux missing in 285579b6); requesting it fails the run | - | - |

Counters are incremented in Python, so they count eager calls and CUDA-graph capture forwards, not graph replays.

## 5. Indexer on 0.5.23 specifics (forge2 port, `local_sources/port0523/idx_port/README.md`)
- The round-3 checkout needs sglang 1.0's `topk_v2.cuh`/`topk_impl.cuh`; 0.5.23's differ (2 of 7 text-patch sites per
  table). Solution: vendor 1.0's files twice (`include_orig/sgl_kernel/` verbatim for the checkout's text-patch anchors,
  `include/sgl_kernel_kf10/` with includes renamed) and rename `<sgl_kernel/` -> `<sgl_kernel_kf10/` in every generated
  source, so no 0.5.23 header can enter the TU. `source_location.h` was missing in the first vendoring (gate_idx/gate_idx2
  FAIL `cuda_0.o`), added 07:46Z (14 headers total incl. `deepseek_v4/topk_impl.cuh`, `ptx/barrier.cuh`, `ptx/utils.cuh`).
- The Forge rowgroup mqa-logits kernel is flydsl-0.4.2 style -> flydsl 0.4.2 (PyPI wheel, unpacked) mounted at
  `/kfov6_flydsl`, first on sys.path; `KFOV_FLYDSL_EXPECT=0.4.2` makes activation fail if another flydsl is found.
  Wheel: `flydsl-0.4.2-cp312-cp312-manylinux_2_27_x86_64.whl`, sha256 fa9adf07...816bf (`../LARGE_FILES.md`).
- aiter 581579ab's mqa common module is shipped privately as `pa_mqa_logits_fp4_common_kf.py` inside the checkout.
- Security TODO before any upstream use (port README): JIT sources are written to predictable shared temp paths and an
  existing file is reused unchecked (`candidate_blocks_hip.py`, `indexer_decode.py`, `_kfov_kf10.write_source`).

## 6. How to add the overlay to any 0.5.23 D engine (no AKLR, no kit)
Assume an overlay dir `$OV` = a copy of `nfs_overlays/overlay6_0523_idx/` plus `flydsl042/` (the unpacked 0.4.2 wheel; see
`../LARGE_FILES.md`) and the kernel tree `aiter_main_826369e9a_topk/` (= `../kernels/topk/aiter_main_826369e9a_topk/`).
1. Build the top-k module once per image (one-off container of the SAME image, GPU visible for the smoke):
   `docker run --rm --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -v $OV:/ovl --entrypoint bash <image> /ovl/build_topk_0523.sh /ovl/topk`
   -> `$OV/topk/module_moe_topk_kfmain.so` (exit 0 only with SHIM_LOAD_OK). The script seeds the JIT dir with the image's
   prebuilt aiter modules first (fix for the alk6 failure).
2. Gate on 1 GPU (strongly recommended; alk9/alk7 died at D startup without step d):
   `OVL=$OV IMG=<image> GPU=0 OUT=<out dir> bash $OV/smoke_idx_0523_run.sh` -> last line `GATE_PASS`.
3. Start the D engine with, in addition to its normal flags (nothing else changes):
   - mounts (read-only): `$OV/ab_overlay6:/kfov6`, `$OV/flydsl042:/kfov6_flydsl`, `$OV/topk:/kfov5_topk`,
     `$OV/zz_kfov6_0523.pth:/opt/venv/lib/python3.12/site-packages/zz_kfov6_0523.pth`, and a writable dir for
     `KFOV_REPORT` (the chain uses the run dir's `d0/` mounted at `/yihou/run`, so reports land in `d0/kfov/`);
   - env: the lines of `$OV/env.txt` (`KFOV_OPS=smla,mhc,gemm,topk,indexer KFOV_COMPAT=0523 KFOV_FLYDSL_EXPECT=0.4.2
     KFOV_REPORT=/yihou/run/kfov KFOV_TOPK_SO=/kfov5_topk/module_moe_topk_kfmain.so KFOV_DUMP_S=60`).
   For the 3-op arm use `nfs_overlays/overlay6_0523_notopk/` (only `/kfov6` and the .pth; `KFOV_OPS=smla,mhc,gemm`).
4. Verify after start: `python3 -I summarize.py <run>/d0/kfov` (activated launch_server ranks, entries with HEADs, compat,
   isolation ok) and `../scripts/kfov_hits_table.py <run>/d0/kfov` (kf vs orig counts).
The `.pth` site-packages path is image-specific (`/opt/venv/lib/python3.12/site-packages` in the 0.5.23 image).

## 7. KFOV_* environment (from the sources)
| var | meaning |
|---|---|
| KFOV_OPS | comma list of ops to enable (mhc, smla, gemm, topk, indexer/idx, moe); unknown name = activation error; empty = no-op |
| KFOV_COMPAT | `0523` enables `_compat_0523.apply()` (unset = 1.0-image behaviour) |
| KFOV_FLYDSL_EXPECT | required flydsl version first on sys.path (`0.4.2` for the idx arm) |
| KFOV_TOPK_SO | path of the built `module_moe_topk_kfmain.so` |
| KFOV_REPORT | dir for `kfov_<pid>.json` (activation/new-key/exit report) and `kfov_state_<pid>.json` (periodic dump) |
| KFOV_DUMP_S | state dump period in s (default 60) |
| KFOV_ROOT, KFOV_EXPECT_JSON, KFOV_EXPECT_COMMIT | checkout root, expected-HEAD json, HEAD check on/off |
| KFOV_KF10_VENDOR | override of the vendored 1.0 top-k header dir |
| KFOV_IDX_SOURCE | `0` keeps production's source-layer chain (ablation); default 1 |
| KFOV_SMLA_STRICT_WIDTH, KFOV_TOPK_CHECK, KFOV_MOE_CHECK, KFOV_MOE_ROWS, KFOV_GEMM_DETAIL, KFOV_FLYDSL_CACHE_DIR | debug / ablation switches (see the shim docstrings) |

## 8. Where each source came from
- `local_sources/ab_overlay6/` = forge2's working copy `yihou/dsv41_decode_kf_20261202/forge/ab_overlay6` at 11:2xZ
  (includes unit tests `test_ov_*.py`, `_it/` iteration fixtures, `_moe_fake_pkg/`; `__pycache__` excluded).
- `local_sources/ab_overlay5q/` = the activation-fix version (12-04).
- `local_sources/port0523/` = `forge/port0523` scripts + `idx_port/` (vendoring, port script `port_idx_checkout.py`,
  check scripts); the `dry_*` output dirs and `ovl_0523/` (duplicate of nfs overlay6_0523) are not copied.
- `local_sources/forge2_flydsl042/` = `/var/tmp/yihou/forge2_flydsl042/` smoke scripts (the overlay trees and the wheels
  there are referenced in `../LARGE_FILES.md`).
- `nfs_overlays/<dir>/` = `/shared_nfs/yihou/aklr_node_20261204/<dir>/` (excluded: `flydsl042/` of the idx dir, the aiter
  topk tree (moved to `../kernels/topk/`), `*.so`, `__pycache__`). NOTE: `nfs_overlays/overlay6_0523_idxoff/flydsl042/`
  (254 MB, partial: `.so` excluded) was copied by mistake; see `../LARGE_FILES.md`.

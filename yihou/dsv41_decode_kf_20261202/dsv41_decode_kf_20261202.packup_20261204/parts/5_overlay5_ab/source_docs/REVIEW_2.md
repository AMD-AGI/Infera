# REVIEW_2: adversarial review of ab_overlay5, process and runtime hazards

Scope: import order, meta-path finder conflicts, CUDA-graph capture compatibility, topk main build isolation, and
whether arm A stays untouched. Read-only review of every file in ab_overlay5 (the `_it/`, `_recon_*`, `ref/` and
`root_r2/_work` scratch only where relevant), plus the files the overlay depends on: kit/round2/ab_seq_v2.sh,
measure/common/lib.sh, measure/tool3_nt/scripts/{create_container,run_decode}.sh, measure/presets/{t3_nt_d.args,
dsv41_nt_d.env}, the image aiter clone ref/aiter_img_581579ab, and the image sglang copy research/sgl5d5/python.
No GPU here: nothing was executed except greps, diffs and one json read. UNVERIFIED marks every claim that needs the node.

## Verdict on the five lenses (first-hand unless marked)
- Arm A untouched: yes for code. ab_seq_v2.sh:13 sets `PREFIX=""` for A, so there is no PYTHONPATH and no KFOV_*.
  The container env (lib.sh:28-31, dsv41_nt_d.env) carries neither, and sitecustomize.py:341 is a no-op without
  KFOV_OPS. The arms do share mutable state inside one container: /cache/home, so the FlyDSL disk cache, and the
  Triton cache. See D1.
- Finder conflicts: each entry's `_CheckoutModules` answers only for its own tuple of names (e.g.
  root_r2/src/dsv41_mhc_boundary_decode/mhc_decode.py:35-41, same in the other four). They are inserted at
  sys.meta_path[0], ahead of the overlay Finder, so they never get wrapped. The moe finder is removed
  (_ov_moe.py:128). The overlay Finder (sitecustomize.py:316-334) forwards only site names, and before `_READY` it
  patches nothing (line 313). I found no conflict in the code.
- Load order: mhc first is consistent with the static edges. The `_MHC_BINDERS` list matches the only two module-level
  from-importers in the image sglang copy: deepseek_v4_gfx95_dense.py:13 and deepseek_v4_fused_mhc.py:35 (grep). The
  research/sgl5d5 copy has no `sglang/__init__.py` and no `sglang/srt/__init__.py`, so tools/import_closure.py could not
  see them. That gap fails loudly (the entry refuses), never silently.
- CUDA graph: I found no host sync or capture-unsafe allocation in a covered path. Read: _ov_mhc.py:64-127,
  _ov_smla.py:240-273, _ov_gemm.py:279-291 plus the checkout's split counters, _ov_moe.py:270-288 plus the commit sort,
  _ov_topk.py:157-168 and 193-208. Details under "Checked, no defect".
- topk build isolation: the env overrides are honoured as the build note says (image core.py:883-890, 907-911,
  923-928). aiter_tensor.h and moe_topk_pybind.cu are byte-identical between main and image (diff run here). See D6
  for one inaccurate claim.

## Defects (most severe first)

### D1 (medium; mechanism UNVERIFIED): the FlyDSL disk cache is shared between arm A and arm X
- Where: measure/common/lib.sh:29 sets `HOME=/cache/home` for the container, so FlyDSL's default runtime cache
  (`~/.flydsl/cache`, per the image's .claude/skills/flydsl-kernel-authoring/SKILL.md:865) is the same directory for
  every run in yihou-dsv41-t3ab5. RUNPLAN step 5 interleaves the arms (`8:2:X` before `32:2:A`, `32:3:A`, `40:2:A`), so
  X writes the cache before most A runs read it.
- Why it matters: the moe checkout edits FlyDSL kernel modules (mixed_moe_gemm_2stage, mxfp4_gemm2) and the helper
  module mixed_moe_gemm_2stage_common. The diff against the image shows new compile parameters (pad_gx_xcd,
  clamp_gy_local, pad_min_tokens, a_scale_by_token, b_nt bit semantics). The indexer checkout edits the FlyDSL
  pa_mqa_logits_fp4(_rowgroup) modules. Per the image comment (aiter/ops/flydsl/kernels/mxfp4_gemm1.py:1673-1676), the
  disk-cache key hashes the launcher source, its dependency sources and the closure scalars. The SKILL note (:947) says
  edits to "non-closure helpers" do not invalidate the key. Two outcomes are possible: A loads a binary that X
  compiled from the commit's helper code, or X loads the image's binary. Either one silently shrinks the measured
  delta. RUNPLAN §8 already lists "whether the FlyDSL disk cache keys on IR is unknown" as a risk, but the plan has no
  mitigation.
- Fix: in sitecustomize `_setup()`, before anything imports flydsl, give X its own cache, e.g.
  `os.environ.setdefault("FLYDSL_RUNTIME_CACHE_DIR", "/cache/flydsl_kfov5_" + "-".join(sorted(_OPS)))`. Verify the
  variable name against the image's flydsl first; it is UNVERIFIED for this flydsl version. Alternatively run all A
  arms in a fresh container or with their own HOME. The Triton cache (TRITON_CACHE_DIR=/cache/triton) is keyed on
  source and constexprs and needs nothing.

### D2 (medium): the isolation scan can abort every X run on a lazy module
- Where: sitecustomize.py:163-164 calls `getattr(mod, "__file__", None)` for every value in sys.modules.
- Why: a module with a module-level `__getattr__`, or a non-module object placed in sys.modules, can run arbitrary code
  here or raise something other than AttributeError. The scan runs inside `import sglang`, so any such exception kills
  the whole X run. This fails loudly, not silently, but the CPU test only had fake packages, and this scan is new in
  overlay5. Overlay4 had no whole-sys.modules scan.
- Fix: `f = vars(mod).get("__file__") if isinstance(mod, types.ModuleType) else None`. This does not trigger
  `__getattr__`.
- Same function, line 155-156: `_under()` uses `os.path.abspath`, while the entries resolve `_ROOT` with
  `Path.resolve()` (e.g. mhc_decode.py:26), and module `__file__` is then the resolved path. If any component of
  `/kit/ab_overlay5/root_r2/src` is a symlink, check (2) raises a false violation. Inside the container `/kit` is a bind
  mount, so this is probably not hit (UNVERIFIED). Fix: `os.path.realpath` on both sides.

### D3 (medium, run plan): a failed X run is not counted as an error
- Where: kit/round2/ab_seq_v2.sh:24-29. `rc` is printed, but FAILS is only incremented for arms A and C. When the
  overlay fails loudly at activation as designed, the runner still ends with `AB_DONE r5 errors=0`.
- Mitigation that exists: when activation fails, sitecustomize writes no kfov json (`_report` only runs after
  `_verify_isolation`, sitecustomize.py:281-287). RUNPLAN step 5's check_hits loop would then FAIL with "no
  kfov_*.json". The ablation step 6 has no check_hits call, and its arm dirs do not match the `abr5_b*_*_moe-*` glob.
- Fix (RUNPLAN only; ab_seq_v2.sh stays unedited): after each sequence, grep `rc=` in ab_r5.log / ab_r5x.log and treat
  any nonzero rc as a failed item. In step 6, run `check_hits.py --ops <arm>` on every non-A dir.

### D4 (low; UNVERIFIED): sitecustomize shadows any image sitecustomize in X only
- Where: putting ab_overlay5 first on PYTHONPATH for X only (ab_seq_v2.sh:19) makes this file `sitecustomize`. If the
  image's Python has its own sitecustomize (Ubuntu ships one in the stdlib dir; conda/ROCm images sometimes add env
  setup there), A runs it and X does not. That is an arm asymmetry unrelated to the kernels.
- Check on the node: `docker exec yihou-dsv41-t3ab5 python3 -c "import sitecustomize as s; print(s.__file__)"` with no
  PYTHONPATH. If one exists and does more than the apport hook, chain-load it at the top of this sitecustomize
  (exec it by path).

### D5 (low; UNVERIFIED): the wrapper Loader is now applied to the `aiter` package and `aiter.fused_moe`
- Where: sitecustomize.py:302-314 (Loader) and 236-241 (new sites `"aiter"` for topk, `"aiter.fused_moe"` for moe).
  With topk or moe enabled, every import of these modules gets `__loader__` / `__spec__.loader` set to a wrapper that
  only has create_module and exec_module. It has no get_resource_reader, get_source, get_code, is_package or
  get_filename.
- Why: overlay4 used the same wrapper on GPU, but only for sglang modules. For the aiter package root, any
  `importlib.resources.files("aiter")`, `pkgutil.get_data("aiter", ...)` or loader-based source lookup in aiter or
  flydsl now sees the wrapper. Python's resource adapters may fall back to `spec.origin`; I did not trace that path.
- Fix: add `def __getattr__(self, n): return getattr(self.inner, n)` to Loader. That delegates everything except the
  two overridden methods. No behaviour change otherwise.

### D6 (low): build_topk_main.sh writes outside $DST / $OUT, contrary to its header
- Where: build_topk_main.sh:5 says "nothing outside $DST and $OUT is written". Steps 1 and 4 (lines 31-38 and 92-97)
  import the image's aiter.jit.core with the default env. At import, core.py:936-939 runs
  `os.makedirs(get_user_jit_dir()/build)` in the image's aiter/jit dir. If that dir is not writable,
  core.py:931-934 instead runs `shutil.copytree(this_dir, ~/.aiter/jit)`, i.e. into /cache/home (HOME is not overridden
  in those two steps). A normal A run does the same, so this is harmless for the measurement; only the header is
  inaccurate.
- Fix: correct the comment, or prefix steps 1 and 4 with `HOME="$DST/home"`.
- Related, not a defect: line 27 `exec > >(tee -a ...)` appends to `$OUT/build_topk_main.log` across re-runs. Read
  the newest `== ... build_topk_main:` block, not the first.

### D7 (low; UNVERIFIED): the smoke's gemm reference probably runs the checkout, not the image
- Where: smoke_kfov5.py:62 and 70 use `aiter.gemm_a8w8_blockscale` as the reference in the X process. In the image,
  `_blockscale_triton(..., group32=True)` (aiter/ops/gemm_op_a8w8.py:1081-1105) imports gemm_a8w8_blockscale_group32
  lazily, and that module imports `aiter.ops.triton.gemm.basic.gemm_afp8wfp8` at module level (group32.py:7). After
  activation, that name resolves to the gemm checkout through its finder. So on the group32 route the "reference" is
  the commit's plain kernel. For (N, K, M) on the entry's `json` route (_ov_gemm.py:259-267), the SNR then compares the
  checkout with itself. I did not verify which route gemm_a8w8_blockscale takes for these uint8 per-32 scales on
  gfx950.
- Fix: compute the reference in a process without KFOV_OPS and compare saved tensors, or use a torch dequant matmul
  reference. Label the printed gate "vs checkout plain kernel" if it is kept.

### D8 (low): the moe `_Swap` relies on single-threaded forward execution
- Where: _ov_moe.py:153-172 and 277-278. For the duration of a covered call, `sys.modules` and the parent-package
  attributes for four aiter names point at the checkout. Any other thread that imports or touches
  `aiter.fused_moe` / `aiter.ops.flydsl.kernels.{mixed_moe_gemm_2stage*,mxfp4_gemm2}` in that window gets the
  checkout. Examples: an overlap-scheduler thread, or a FlyDSL or Triton background compile.
- Evidence it is probably not hit: tool3's PARITY_tool3.md:70 lists "no overlap" among the injected defaults. The
  shim's own docstring already flags the risk. UNVERIFIED for the nightly tool3 port.
- Fix (if needed): take a module-level `threading.RLock` in `_Swap`.

## Checked, no defect found (first-hand reads)
- CUDA graph, per op:
  - mhc: only torch.empty, `.contiguous().float()` and Triton launches. The `_kfov_y` pointer check is host-side.
  - smla: reshape/view, production `_uniform_indptr`, launches. The entry's `_INDPTR` cache skips caching while
    capturing (sparse_mla_decode.py:96-100).
  - gemm: split counters come from `_split_counters` with `capture_scoped_cache` / `ROUTES_INSIDE_CAPTURE`
    (checkout gemm_afp8wfp8.py:37-50). The ring split path drops to SPLITS=1 when no counter is available inside capture
    (:676-680).
  - moe: `_dsv41_sort_zero` / `_dsv41_flydsl_moe_sorting` allocate per call with torch.empty (checkout fused_moe.py,
    diff lines 2674+). `classify` reads only metadata, and `swiglu_limit` is a Python float (moe_runner/aiter.py:72,
    231), so `float()` does not sync.
  - topk: `_cuda_getCurrentRawStream` returns the capture stream. `torch_to_aiter_pybind` is host-only.
  - Common to all: both CHECK paths return early while capturing. `_hit` → `_report` does host file I/O only, which
    capture allows. tool3 captures only the local batch (PARITY_tool3.md:70, profile_decode.py:135-136), so the B-keyed
    expectations in check_hits.py are sound, including the ROW_XCD set, which equals mhc_decode.py:86 and :449.
- topk lazy dlopen: the first covered call happens in sglang's pre-capture warmup, not inside capture. This is the
  usual runner order, UNVERIFIED for the nightly runner. A failure there raises; it is not silent.
- topk symbol interposition between the image's module_moe_topk.so and the kfmain .so: COMMON_HIPCC_FLAGS includes
  `-fvisibility=hidden` (image jit/utils/cpp_extension.py:371). smoke_topk_main.py calls the image first, then main, and
  requires a vwave kernel name (lines 65-77), so interposition would be caught. The image sglang sets RTLD_GLOBAL only
  for its cute/sgl_kernel runtime libs (grep).
- topk call site: the only `topk_gating` imports in the image sglang are call-time `from aiter import topk_gating`
  (moe/topk.py:1280, 1670), so patching the package attribute covers them.
- Import edges: gemm's editable module is imported at module level only by gemm_a8w8_blockscale_group32.py:7, which
  the image imports lazily inside a function (gemm_op_a8w8.py:1093). So no earlier entry pulls gemm's module in. This
  agrees with the integrator's static scan.
- sync_kit_nt.sh uses `rsync -a` without --delete, so step 1's ordering (overlay tar first, then the kit sync) cannot
  wipe ab_overlay5 or the aiter-main dir.
- The RUNPLAN tar list excludes `_it/`, `ref/`, `_recon_*` and `root_r2/_work`. Only root_r2/src (with py3.13
  `__pycache__`, harmless on a read-only /kit) and the listed files ship.

## Not reviewed / out of lens
Numerical correctness of the shims (eps, `topk_length` arguments dropped by the smla shim's covered route,
_ov_smla.py:240-267), the indexer row-grouping semantics, and the per-op speedup claims.

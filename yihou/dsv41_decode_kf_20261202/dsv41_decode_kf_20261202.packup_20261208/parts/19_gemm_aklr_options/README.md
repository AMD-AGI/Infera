# Part 19: GEMM -> AKLR options (forge2, CPU only, 2026-12-08 ~05:07-05:43Z)

**Status: done (CPU work).** The GPU number for option a is part 18 (`forge_ps`). The b2 opt-out is used by part 20.
Source workspace (left in place, read-only here): `/var/tmp/yihou/aklr_pr/gemm/work_bshuf/` on the dev host
`smc300x-ccs-aus-a16-19`. File mtimes 05:07-05:43Z (`ls -la` at pack time).

## Problem
On sglang 0.5.23 + PR #515 every aiter-route MXFP8 linear weight is preshuffled at load
(`SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE`), and the AKLR `mxfp8_linear` route declines a preshuffled weight with
`out_of_contract` (`aklr/plugins/sglang/layers/mxfp8_linear/api.py` l.25-42 at AKLR 7cf8a017, `weight_preshuffled`).
So PR #511's 112 served GEMM keys are never reached in e2e (part 20 RUNPLAN "GEMM" bullet). Two ways out were built:

| option | idea | diff | AKLR worktree / branch (base 600448ee5) |
|---|---|---|---|
| a (`b_shuffled`) | serve the preshuffled weight: same kernel, only B addressing reads aiter's `shuffle_weight(w,(16,16))` layout (`_B_SHUF = True`); new layout variant in the contract + 5 `mxfp8_linear_b_shuffled_n*_k*` schemas | `patches/a_bshuf.diff` (14 files: api.py, baseline.py, contract.py, 5 new + 5 re-rendered schema JSONs, tests/plugins/sglang/cases.py) | `/var/tmp/yihou/aklr_pr/gemm/AKLR_bshuf`, branch `dsv41-decode-gemm-bshuf` (uncommitted) |
| b2 (per-(N,K) opt-out) | keep the 5 schema (N,K) weights unshuffled: an `around` route on sglang 0.5.23 `aiter_preshuffle_supported(n, k)` answers False for those (N,K) while the contract is enabled | `patches/b2_optout.diff` (api.py +33, new `tests/plugins/sglang/layers/test_mxfp8_linear_preshuffle_route.py` +59) | `/var/tmp/yihou/aklr_pr/gemm/AKLR_optout`, branch `dsv41-decode-gemm-optout` (uncommitted) |

`git -C <worktree> diff HEAD | sha256sum` equals the sha256 of `a_bshuf.diff` (cdcd9d43...) and `b2_optout.diff`
(02502d85...) at pack time. b2 was later committed for part 20 as local commit `4db3492a` (parent 600448ee5, "never
pushed") in `/var/tmp/yihou/aklr_force_20261208/aklr_force_wt`; `git diff 600448ee5 4db3492a` equals `b2_optout.diff`
except `index` lines (checked at pack time). Part 18's bench arm for option a: `patches/bench_forge_ps.diff` (bench kit
README / bench_gemmps.py / summarize.py / SOURCES.sha256 / new `forge_src/aklr_bshuf/kernel.py`), applied in part 18's `kit/`.

## Checks (CPU)
- Addressing test `tests/test_bshuf_addressing_v2.py` (usage in its docstring: `python3 test_bshuf_addressing_v2.py
  <kernel_bshuf.py> [aiter shuffle.py ...]`): for every (N,K), every ring/ragged config, panel, K step and 16-byte granule,
  the byte the b_shuffled kernel reads from `shuffle_weight(w,(16,16))` equals the byte the row-major kernel reads from w;
  the offset expression is parsed from the kernel source. Positive: `results/v2_pos.log` "checked 247726080 byte reads
  against 3 encodings; failures: 0", RC=0. Negative control (`tests/negctl_vs_kernel_bshuf.diff`: one constant 256 -> 128
  in both kernels): `results/v2_neg.log` "failures: 22", RC=1. v1 test (`tests/test_bshuf_addressing.py`) kept for history.
- Kernel sources (`tests/kernel_sources.sha256`): `kernel_orig.py` 00f2c329... = the `kernel/sources[0]/content` of PR
  #511 schema `mxfp8_linear_n1792_k5120/8356fa1a82d26774.json` at 600448ee5 (checked at pack time);
  `kernel_bshuf.py` 1b32d2b5... = part 18 `kit/forge_src/aklr_bshuf/kernel.py`. Edit: `patches/kernel_orig_to_bshuf.diff`
  (made by `tools/make_bshuf_kernel.py`); schemas by `tools/gen_bshuf_schemas.py` (+ `fix_gen.py`, `fix_gen2.py`); the bench
  arm by `tools/add_forge_ps.py`.
- AKLR `audit` validator: `audits/audit_bshuf/report.md` passed (head 600448ee5), `audits/audit_optout/report.md` passed
  (head 600448ee5), `audits/audit_rebase/report.md` passed (head ad13f2983).

## Rebase check of PR #511 onto AKLR main
Worktree `/var/tmp/yihou/aklr_pr/gemm/AKLR_rebase`, branch `scratch-rebase-dsv41-gemm`. The PR branch
`dsv41-decode-gemm` (head 600448ee5, merge-base with main 61fb0fce4) was **50 commits behind** main `fce3cd8ad`
(`git rev-list --count 600448ee5..fce3cd8ad` = 50 at pack time). Rebased with **no conflicts**; rebased heads
`92825d4e78ad` and `ad13f29835199` (same subjects as bdd656697 and 600448ee5); audit passed on ad13f2983. Nothing was pushed
(scratch branch; the PR still points at 600448ee5 as far as this kit knows).

## Option a on GPU (part 18 g2) and the open question
`forge_ps`/`aklr_port` = 0.846 over 129 rows, every row < 1.00, i.e. ~15% slower than the identical row-major kernel
(part 18 README table, SUMMARY.md l.150); `forge_ps`/`aiter_ps` = 0.852 (l.149). **Cause unresolved.**
What the offline ISA shows (`tools/compile_isa.py`, gfx950 target, (1792,5120) ring kernel at M 6 and 156, B_SHUF 0 vs 1;
`isa/*.amdgcn`, `isa/*.ttgir`, opcode lists `isa/ops_m{6,156}_s{0,1}.txt`): the same number of `global_load*` (18 / 36),
MFMA (40 / 160) and `ds_*` (160 / 320) instructions; total instruction count 941 -> 986 (M6) and 2186 -> 2210 (M156),
the difference being address ALU (`v_add_u32` +8 / +32, `v_or_b32` -6 / -26, ...) and `s_nop` / `s_waitcnt` (+18/+13 at
M6; counts computed at pack time from the ops files). The suspected cause is the global-memory access pattern of the
shuffled layout (per 16 rows x 32 K a 512-byte block, so a panel's loads stride differently), not instruction count; this
is NOT measured. Next measurement: GPU counter profiling (rocprofv3, e.g. TCC hit/miss, TA busy, fetch size) of
`aklr_port` vs `forge_ps` at one (N,K,M).

Large file by reference: the Triton cache used for the ISA dump, `/var/tmp/yihou/aklr_pr/gemm/work_bshuf/isa/cache/`
(4 kernel dirs incl. `.hsaco`/`.llir`/`.source`, 3,794,788 bytes; isa/ total > 4 MB), per-file sha256 in
`isa/cache_files.sha256`. Its 4 `.amdgcn` files equal the 4 copied top-level `.amdgcn` files (sha256, checked at pack time).

## Addendum (2026-12-08 13:15Z): forge2's own packup
`forge2_packup/` is a verbatim copy of forge2's packup (built with experiment-result-packup; SHA256SUMS inside). It adds what
this part lacked: the direct-to-LDS B loads (buffer_load_dwordx4 ... lds, 120 at M6 / 320 at M156, equal for B_SHUF 0/1;
VGPR 106/148, occupancy 4/3, scratch 0 equal), the per-load footprint analysis (notes.md), full kernel_orig.py /
kernel_bshuf.py, REPRODUCE.md and environment.md. NOTE: tests/test_bshuf_addressing.py (v1) here hangs (re.S catastrophic
backtracking); run test_bshuf_addressing_v2.py.

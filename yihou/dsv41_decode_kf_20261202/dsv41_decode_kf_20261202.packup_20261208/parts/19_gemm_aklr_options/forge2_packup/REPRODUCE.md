# Reproduce (CPU parts; the GPU bench step is listed last)

```bash
G=/var/tmp/yihou/aklr_pr/gemm; P=<this packup dir>; S=$P/scripts
# 0 worktrees from the PR clone (base 600448ee5)
git -C $G/AKLR worktree add -b dsv41-decode-gemm-bshuf  $G/AKLR_bshuf  600448ee5
git -C $G/AKLR worktree add -b dsv41-decode-gemm-optout $G/AKLR_optout 600448ee5

# A1 the b_shuffled kernel from the PR kernel (identical kernel.py in all 5 PR schemas; patches/kernel_orig.py)
python3 $S/make_bshuf_kernel.py $P/patches/kernel_orig.py /tmp/kernel_bshuf.py   # == patches/kernel_bshuf.py (sha 1b32d2b5...)
# A2 contract/baseline/api/tests edits + generated schemas: apply the diff (it already contains the 5 new schemas)
git -C $G/AKLR_bshuf apply $P/patches/a_bshuf.diff
#    (how the schemas were generated: PYTHONPATH=$G/AKLR_bshuf python3 $S/gen_bshuf_schemas.py $G/AKLR_bshuf /tmp/kernel_bshuf.py,
#     run after the contract.py edit, before the schema dirs exist)
# A3 tests
cd $G/AKLR_bshuf && PYTHONPATH=$PWD python3 -m aklr validate --validators audit --under aklr/plugins/sglang/layers/mxfp8_linear --out /tmp/audit_bshuf
PYTHONPATH=$PWD python3 -m pytest -q tests/core/contract tests/core/runtime tests/plugins/sglang      # 678 passed, 350 skipped
PYTHONPATH=$G/AKLR_bshuf PYTHONUNBUFFERED=1 python3 $S/test_bshuf_addressing_v2.py $P/patches/kernel_bshuf.py \
  git:/home/yihou/dev/git.16-19/aiter:285579b6:aiter/ops/shuffle.py \
  /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/img_src/aiter/aiter/ops/shuffle.py   # ~5 min, rc 0
#    negative control: sed 's#((b_col % 32) // 16) \* 256#((b_col % 32) // 16) * 128#' kernel_bshuf.py > negctl.py; same cmd -> rc 1

# B2 opt-out
git -C $G/AKLR_optout apply $P/patches/b2_optout.diff
cd $G/AKLR_optout && PYTHONPATH=$PWD python3 -m pytest -q tests/plugins/sglang/layers/test_mxfp8_linear_preshuffle_route.py  # 12 passed

# R rebase check (scratch worktree; no push)
git -C $G/AKLR fetch upstream && git -C $G/AKLR worktree add -b scratch-rebase-dsv41-gemm $G/AKLR_rebase 600448ee5
git -C $G/AKLR_rebase rebase upstream/main          # at fce3cd8ad: no conflicts
git -C $G/AKLR_rebase apply --check $P/patches/a_bshuf.diff && git -C $G/AKLR_rebase apply --check $P/patches/b2_optout.diff

# I offline ISA (venv with triton 3.8 gluon + AMD backend; no GPU needed)
mkdir -p /tmp/isa && TRITON_CACHE_DIR=/tmp/isa/cache HOME=/tmp/isa $G/venv/bin/python $S/compile_isa.py $P/patches/kernel_bshuf.py /tmp/isa 1792 5120 6 156
bash $S/isa_compare.sh /tmp/isa 6 156                 # compare with results/isa/isa_compare.out

# G GPU bench (leader ran it): bench kit + patches/bench_forge_ps.diff (adds arm forge_ps + forge_src/aklr_bshuf/kernel.py)
#   BENCH_ARGS="--arms forge,aiter_ps,aiter_plain,aklr_port,forge_ps --max-m 256" per the kit README (launch_oai.sh / run_in_ctr.sh)
```

# Notes: gotchas and wrong turns (what / why / how / context)

N1 build_topk_main.sh bug 1 (AITER_JIT_DIR scope)
- What: build try 1 failed: `RuntimeError: [aiter] build [module_aiter_core] under /cache/aiter_topk_main/jit/build/... failed`
  (results/node_logs/n182_topk_build.out).
- Why: line 58 sets AITER_JIT_DIR=$JIT for the whole python call, so `import aiter` itself looks for module_aiter_core in $JIT and
  tries to JIT-build it from the topk-only meta csrc (team-polls 02:34:51Z, forge2).
- How (node workaround, used): seed $DST/jit with copies of the image's /sgl-workspace/aiter/aiter/jit/*.so first
  (scripts/node_n182/yihou_n182_topk2.sh). Script fix (seed, or scope AITER_JIT_DIR to the build call) was a TODO; the copy in
  scripts/overlay5/build_topk_main.sh is the UNFIXED original.
- Context: 2nd try log is 2.8 MB, not copied (LARGE_FILES.md).

N2 build_topk_main.sh bug 2 (pipefail + grep -q)
- What: after a good build, step 4 exits 6 "no PyInit_module_moe_topk_kfmain".
- Why: line 90 `nm -D --defined-only ... | grep -q PyInit_$MD` under `set -euo pipefail`: grep -q exits on first match, nm gets
  SIGPIPE (141), pipeline is false -> false negative.
- How: yihou_n182_topk3.sh uses `grep -c` instead, then SHIM_LOAD_OK + smoke (ids exact, weights bit-identical over 104 row
  counts; eager 11.6-12.1 -> 9.4-9.7 us/call). Unfixed in the script copy here.

N3 Review fixes applied before the run (RUNPLAN "Lead amendments")
- D2: isolation scan read lazy `__getattr__` modules -> now reads vars(mod)["__file__"], realpath both sides.
- D1/F1: FlyDSL disk cache shared by both arms -> overlay runs use FLYDSL_RUNTIME_CACHE_DIR=/cache/flydsl_kfov5
  (KFOV_FLYDSL_CACHE_DIR override); arm A keeps the default cache.
- D3: ab_seq_v2.sh does not count failed X runs -> every `rc=` line checked by hand (all 16 r5 runs rc=0).
- F2/F6 kept as caveats: gemm/mhc route draft rows (M=5B) and other untuned M to commit code.
- Other open review items (F3-F5, F7-F9, D4-D8) were not fixed; see source_docs/REVIEW_{1,2}.md.

N4 Hit counters count eager + capture calls, never CUDA-graph replays; moe_orig_rows R was not recorded (team-polls 03:10Z).
   Rank-0 dicts in ab_table_r5.md are one pid sample; check_hits.json sums 5 report files (4 ranks + launcher).

N5 Mission line 160 first said B32 -5.73 % (A n=3); final table with A n=4 is -5.69 %. Use -5.69 %.

N6 Overlay activation is cwd-dependent (found later, in the e2e part): in a PD D server started with cwd=/sgl-workspace,
   `sglang` resolves as a namespace package and the overlay5 top-level hook never fires (fixed in ab_overlay5q). tool3 ran from
   another cwd and the r5 hits prove activation there. Not an issue for r5 numbers; relevant if overlay5 is reused in serving.

N7 tool3 gain vs serving gain: later c320 e2e with overlay5q on D showed larger step gains (-9.1 % / -11.1 % in bins 1-20/21-40)
   than tool3's -5.2..-7.7 %; cause UNKNOWN (mission.md ~07:15Z). Out of this part's scope; recorded for context only.

N8 Node scripts reference $R/forge/ab_overlay5/src (yihou_n182_src.sh, an on-node rebuild) while the run used the NFS stage
   round2/ab_overlay5_stage/root_r2/src; yihou_n182_ov5.sh diffed the two (its output is not logged in this part: GAP).

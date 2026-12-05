# notes - top traps of 2026-12-04 / 12-05 (what / why / how / context)

Each item cites the part note that holds the evidence. Observations only; no mechanism is claimed beyond the cited code
reads and logs.

## Kernel integration (0.5.23 image)
1. **AKLR main #515 changes the GEMM path of every AKLR arm.** What: AKLR sets `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE` by
   default on DSv4.1-Flash -> aiter preshuffled MXFP8 GEMM, our #511 route returns OUT_OF_CONTRACT, 0 GEMM served in rid 6.
   How: knob `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` (not exercised), or a PR that accepts preshuffled weights.
   Context: "AKLR off" is therefore not native. Evidence: part 13 README section 4, `parts/13_aklr_closing/results/preshuffle_evidence.txt`.
2. **Shim fallbacks must use the image's signature.** What: `_ov_topk.py` fallback passed 9 args (aiter-main
   `num_valid_rows`) to image aiter 285579b6 `topk_gating` (3-8 args) -> D died at startup in alk9 and alk7. How: fixed
   08:51Z 12-05 (md5 65510dac); gate step (d) `smoke_topk_path_0523.py` exercises the production call path. Part 12 notes,
   part 13 notes incident 5.
3. **Namespace-package activation.** sitecustomize hooks must fire on the first `sglang.*` submodule (from cwd
   `/sgl-workspace`, `sglang` resolves to a namespace package). Fix from ab_overlay5q kept in ab_overlay6. Part 12 notes.
4. **Vendored JIT headers need the full include closure** (`source_location.h` missed -> gate_idx GATE_FAIL 07:43:56Z).
5. **In-arm top-k build needs a seeded aiter JIT dir** (alk6 rc=2). `build_topk_0523.sh` copies the image's prebuilt modules.
6. **kfov counters are capture-time counts, not replays.** Use them to prove routing, not to weight time (mission 10:40:42Z).
7. **smla / indexer "orig" routes still run Forge module code** (the checkout replaces image modules by name). Part 12 caveat 5.
8. **The NFS `_ov_smla.py` was edited after alk12 ran** (10:39Z, md5 6d5b4889). The as-run copy is not preserved exactly;
   `parts/12_forge_overlay_e2e_0523/integration/OVERLAY_FILES.md` lists what is kept.

## Runs and nodes
9. **One run id per arm attempt.** `combined.sh` refuses a run id whose NFS run dir exists (stale nax1 tag on v3-221 cost
   15:23-15:41Z on 12-04). Part 13 notes incident 2.
10. **Wait for the weights copy.** aln4 started before `.complete` and stopped "model incomplete" (12-05 03:53Z); combined.sh
    now waits. Part 13 notes incident 3.
11. **Arm failures must be reported, not discovered.** alk9/alk7 deaths were found by the lead ~1 h later; the pool then
    refused an extension. Part 13 notes incident 4, part 15.
12. **gpu-burn only on GPUs 6,7.** All-8 burns happened on v3-136 (12-04 14:36Z) and v3-158 (12-05 07:41Z). Part 13 notes
    incident 1, part 15.
13. **Forge data staging is a manual step that cost 6.5 h.** MoE/indexer sat in WAIT_DATA 09:36Z-16:05Z on 12-04 because
    `r3_node_prep.sh` was not run; the kit's `launch_all.sh` now runs it. Part 14 README section 6, part 15.
14. **openai node verification needs free docker disk** (job 37626 failed 3x on docker_free 69G; node excluded 24 h). Part 15.
15. **One crusoe node at a time** (user rule from 12-04 after the batch). Part 15.

## Interpretation
16. Single runs everywhere; no replicate. alk11 vs alk12 is confounded (flydsl 0.4.2 + shim files) - the indexer/top-k
    e2e share is unknown. Measurement that answers it: the clean idx-off/idx-on pair (both flydsl 0.4.2), >= 2 interleaved
    repeats each.

## Scratch written outside this kit by the packup agents (left in place; nothing deleted)
| path | size | written by | content kept in the kit |
|---|---|---|---|
| `/tmp/yihou_p12_big.txt` | 63 lines | part 12 agent | `parts/12_forge_overlay_e2e_0523/results/refs/big_files_sizes.txt` |
| `/var/tmp/yihou/r3final_src_3548397.tar` | 2,375,680 B | part 14 agent | `parts/14_forge_r3_final/kernel_src_r3_heads/` |
| `/tmp/yihou_dummy_ignore` | 289 B | top-level assembler (redirected generator stdout by mistake) | the slim counts in `VERIFY_REPORT.md` |
Inside the kit: `parts/12_forge_overlay_e2e_0523/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/` (~254 MB, partial,
accidental duplicate of the referenced NFS tree) - excluded from `GIT_SLIM_FILES.txt`; deleting it needs the user's OK.

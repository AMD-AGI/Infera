# GEMM -> AKLR: option a (b_shuffled kernel), fallback b2 (per-shape preshuffle opt-out), rebase, ISA read — forge2, 2026-12-08

**Why.** AKLR main #515 preshuffles the dense MXFP8 weights (`shuffle_weight(w, (16, 16))` when n%16==0 && k%32==0).
PR #511 (600448ee5, our DSv4.1 decode GEMM schemas) declines `weight_preshuffled` with OUT_OF_CONTRACT, so it serves
0 calls on current main. Context: `yihou/dsv41_decode_kf_20261202/research/q20261205/gemm_to_aklr.md` (infera.dsv41).
Two ways out were built CPU-side (leader task, 12-08 ~05:00Z); the leader ran the GPU bench (g2, n04-29).

**Results at a glance**

| item | status | evidence |
|---|---|---|
| (a) b_shuffled variant: Forge GEMM kernel reading the (16,16)-shuffled B directly (B addressing only) | correct on GPU (129/129 rows pass the contract check), but **~15% slower**: forge_ps/aklr_port geomean 0.846, 0/129 rows >= 1.0; forge_ps/aiter_ps 0.852 | results/g2_bench/SUMMARY.md |
| (a) CPU address test vs aiter shuffle_weight (image 285579b6 + img_src) and AKLR Preshuffle(16,16) | 247,726,080 byte reads, 0 failures; negative control 22 failures | results/address_test/ |
| (a) AKLR audit (10 schemas) / pytest | passed, 0 findings / 678 passed, 350 skipped | results/audits/bshuf |
| (b2) per-shape opt-out: AKLR route makes `aiter_preshuffle_supported` False for our 5 (N,K) only | CPU tests 12 passed; sglang+runtime 224 passed, 52 skipped; audit passed; **not GPU-run** | results/audits/optout |
| rebase of PR branch onto upstream/main fce3cd8ad | 50 commits behind (not 46); **no conflicts**; audit passed; both diffs `git apply --check` OK on it | results/rebase_log.txt, results/audits/rebase |
| why (a) is slower | **open**. Offline gfx950 ISA of B_SHUF 0 vs 1 is nearly identical (same loads/VGPRs/occupancy) | results/isa/, notes.md |

Leader decision (12-08): stop polishing option a, do not push; hold b2, the rebase report and the option-a diff.
Other g2 numbers (leader's run): aiter plain/ps 0.851; ours(forge 02f7f9d)/aiter_ps 0.943 overall, 1.021 on served rows
(22/66 >= 1.05); aklr_port/aiter_ps 1.007.

**Navigate:** REPRODUCE.md (steps), environment.md, patches/ (3 diffs + kernel sources), scripts/, results/, notes.md.

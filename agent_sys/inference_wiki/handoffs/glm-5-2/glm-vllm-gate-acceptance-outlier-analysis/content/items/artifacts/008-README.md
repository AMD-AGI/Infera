454: ## Re-analysis of a21 + 13 gates: **Triton top-k's "real acceptance 1.2% lower" is a statistical artifact of the gate**—the difference comes entirely from the number of responses that run away to the cap (11-24 18:05)
455: 
456: | Side (a21, node-001) | Where Triton top-k is used | Real acceptance | Responses at the cap | Generated tokens |
457: |---|---|---|---|---|
458: | A1 | Target-model layers only (`VPD_TOPK_SCOPE=target`) | 3.392 | 1 (probe #119) | 149,019 |
459: | B1 | Draft layer only (MTP layer 78) | 3.436 | 2 (#100, #119) | 161,710 |
460: | **A2 (= A1 repeated)** | Target-model layers only | **3.519** | 4 (#12, #100, #119, longctx #55) | 174,044 |
461: 
462: - A1 / A2 have the same config on the same node, real acceptance 3.392 vs 3.519, a 3.7% difference, far larger than the 1.2% being investigated. `scripts/gate_mix.py` (generation length of each request in each gate):
463:   **The gate is not bit-for-bit reproducible even at temperature 0** (between any two gates, about 260 of the 264 requests differ in length; batch composition / DP assignment differ), and each time 1–4 responses run away to the cap
464:   (probe 16,383 tokens, longctx 8,191, repetition loops); a single one accounts for about 10% of all generation, and the draft hits almost everything on a loop. The 6 gates without Triton all have exactly 2
465:   (#119 + one other, different each time: #139 / #135 / #45 / #182 / #135 / #135), while the 4 with Triton on all layers have only one, #119—that is the "1.2% lower".
466: - **Fit split by runaway or not** (`scripts/gate_accept_fit.py`, 13 gates, drafts = other tokens / a_group + tokens at the cap / a_cap, least squares, per-gate fit error < 0.3%;
467:   `results/gate-accept/`):
468: 
469:   | Group | Gates | Real acceptance after removing runaway responses | Per gate |
470:   |---|---|---|---|
471:   | Off (aiter / vLLM built-in) | 6 | **3.352** | 3.342–3.366 |
472:   | Triton all layers (a11 / a14 / a16 / a18) | 4 | **3.356** | 3.348–3.368 |
473:   | Triton target layers only (A1 / A2) | 2 | 3.334 | 3.335 / 3.334 |
474:   | Triton draft layer only (B1) | 1 | 3.324 | — |
475:   | Responses that run away to the cap | — | 3.970 | — |
476: 
477:   **Per-token acceptance with Triton on all layers is the same as with it off (3.356 vs 3.352)**. The two groups with only some layers enabled are 0.5–0.8% lower (3 gates, few samples; all layers is not lower, which makes no physical sense), so for now they are treated as fluctuation;
478:   a21 B2 and a23 will add more data points. The number of runaway responses (12 in total over the 6 off gates, 4 over the 4 Triton-all-layers gates, 5 over the 2 target-only gates) is itself random, and it is not an accuracy metric either.
479: - **Conclusion**: the earlier basis for "Triton top-k lowers real acceptance and stays out of the recommended config" does not hold. **The combination run a22 uses the third version of Triton top-k (all layers)**; a23's shadow comparison
480:   (row-by-row exactness comparison on production logits) supplies the direct evidence. From now on, real acceptance of gates should be compared only after removing runaway responses (`gate_accept_fit.py`), or the gate should give the probe a smaller max_tokens.
481: - Code read (`scripts/vpd_triton_topk_decode.py`): the est / collect / select thresholds, the equal-value mode and the whole-row fallback are all exact; the lengths are the same
482:   `seq_lens.reshape(-1)` that aiter uses (during target-model verification, 4 rows per request, each row with its own length). The only definite behavioral difference: on the normal path, when the k-th largest value has ties,
483:   which ones are taken follows candidate arrival order (nondeterministic), whereas aiter / vLLM built-in are deterministic. The earlier exactness checks were all on synthetic data.
484: - **a23 (gate only, shadow comparison on production data, as direct evidence of exactness)**: the overlay adds `VPD_TOPK_SHADOW=1` (off by default): after Triton, every decode top-k also runs the vLLM built-in (exact reference)
485:   and aiter, and compares the selected values (sorted and compared one by one, = whether exact), the float bits (distinguishing ±0), the index sets, the tied rows and the positions of tied elements; these are all on-device operators, recorded along with the call into the
486:   FULL CUDA graph; the counters are printed to the decode log every 15 s by a reader thread on a side stream (`[vpd-topk-shadow]`), and the reader thread only starts after 120 s without Python calls (graph capture finished).
487:   The length / k-th largest value / mis-selection count of the first inexact row are written to a ring buffer and printed together. The 1-GPU unit test `scripts/test_topk_shadow.py` (inject one wrong index → val_bad 1, sample row number
488:   and length correct; an all-0 tied row → only the set differs; after CUDA graph capture, two replays count +2; aiter comparison) passes on node-001. On synthetic tied rows, the tied elements Triton picks have an
489:   average position of 0.004·L (row start), vLLM built-in 0.049·L. Config `once/score-a23-B.env` (decode `--gpu-memory-utilization 0.92` leaves room for the comparison's temporary tensors).
490: - **Shadow-comparison result (a25 S side = a23 after fixing the reader thread, <allocation>, node-002, 11-24 21:05; `results/a25/S/shadow-lines.txt`): Triton top-k is exact row by row on production logits**.
491:   Totals over the 4 decode ranks for the whole gate:
492: 
493:   | | Target-model layers | Draft layer |
494:   |---|---|---|
495:   | Rows compared (of which length ≥ 2,048) | 7,158,144 (1,958,880) | 345,224 (93,276) |
496:   | Triton-selected values differ from vLLM built-in (inexact) / float bits differ / wrong count / duplicate or out of range | **0 / 0 / 0 / 0** | **0 / 0 / 0 / 0** |
497:   | Rows with ties at the k-th largest | 1,308 (0.07% of rows ≥ 2,048) | 13 |
498:   | Selection differs only on tied elements: Triton vs built-in / aiter vs built-in / Triton vs aiter | 733 / 790 / 591 | 7 / 9 / 8 |
499: 
500:   The three implementations differ from each other only in which tied elements they pick, at frequencies of the same order (the aiter currently in use and the vLLM built-in actually differ the most); 0 rows have a k-th largest of 0 (gate contexts about 14k).
501:   This gate itself is clean (real acceptance 3.481, 4 runaway responses). **The Triton top-k correctness issue is hereby closed.**
502: - Refit over 15 gates (adding a22 B, a21 B2; `results/gate-accept/fit-1124-1915.txt`): off 3.366, Triton all layers 3.358, target layers only 3.350, draft layer only 3.341,
503:   between-group difference ≤ 0.7%, per gate ±0.4%; the conclusion is unchanged.

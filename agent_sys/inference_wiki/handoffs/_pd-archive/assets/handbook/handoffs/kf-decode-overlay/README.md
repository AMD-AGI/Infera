# GLM-5.2 kernel overlay dispatch and qualification procedure

Successful overlay engagement/dispatch and measured operator-gate procedure. Serving timing alone does not establish effective optimization.

A set of model-specific decode kernels (sparse MLA attention, DSA indexer logits + top-k, MXFP4 MoE) generated with a kernel-generation tool by a kernel team (KF = the kernel team's generated fused decode kernels), dropped into an unmodified SGLang decode server through a **runtime overlay**: a `sitecustomize.py` placed first on `PYTHONPATH` installs a post-import hook that monkey-patches four call sites when their modules are imported. Each kernel has its own env switch, is gated on the shapes and the forward mode it was validated for (everything else calls the original), runs a one-time numeric CHECK against the original, and disables itself (falls back to the original) if it ever raises. Mounted on the **decode leg only**.

It applies when the decode leg is the binding stage and the decode GPU is ~100 % busy inside the step (here: the EAGLE TARGET_VERIFY forward of a DSA + MoE + MTP model on MI355X / gfx950). It does not help when the decode is waiting on KV transfer, admission or the router.

Transferability: **[specific gfx950 / GLM-5.2 kernels, agnostic pattern]**. The kernels themselves do not transfer to a new model; the integration pattern, the engagement checks and the traps do (see [the integration overview](../kf-overlay-integration/README.md)).

## Source and conditions

Original recorded handoff: `kf-decode-overlay`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

The retained procedure demonstrates overlay dispatch and operator qualification. An independent serving benefit was not established.


## Procedure

Knobs (decode leg only; see `items/command` for the full sequence). The real overlay prefixes every env name, the
module name and the log prefix with its owner's name; that prefix is shown here as `<OWNER>_` / `<owner>` (desensitized).

| knob | value | effect |
|---|---|---|
| decode container mount | `${KIT_DIR}/kf_overlay:/kf_overlay:ro` | overlay dir with `sitecustomize.py` + `<owner>_kf/` |
| `PYTHONPATH` | `/kf_overlay` (first) | loads the overlay's `sitecustomize.py` in every python process; it first `exec`s the distribution's sitecustomize it shadows |
| `<OWNER>_KF_SPARSE` | `1` | `triton_sparse_mla_fwd` -> KF sparse MLA (TARGET_VERIFY only, rows <= 512, 64 heads, d_v 512) |
| `<OWNER>_KF_INDEXER` | `1` | `dsa_indexer.aiter_paged_mqa_logits` and `DSATopKBackend.topk_transform` -> KF (TARGET_VERIFY only, rows <= 128, page 64, top-k 2048, PAGED) |
| `<OWNER>_KF_MOE` | `1` | `AiterRunnerCore.run` -> KF MXFP4 MoE (M 97..455, hidden 6144, 257 experts, top-k 9, silu, per-1x32) |
| `SGLANG_OPT_USE_TOPK_V2` | `false` on the decode | required for the KF top-k to engage (its gate needs `not should_use_topk_v2()`) |
| `<OWNER>_KF_FUSED_INDEXER` | `1` (optional) | `Gfx950FusedIndexer.run` (rows <= 48) -> KF; needs the module-path alias (`items/code/`) on images older than upstream 693d333 |
| `<OWNER>_KF_DCP_SPARSE` / `_DCP_INDEXER` | leave `0` | DCP-decode variants; measured slower (-5 %) |
| `<OWNER>_KF_CHECK` | `1` (default) | one CHECK vs the original per patched kernel, on the first eligible call outside graph capture |

Suggested procedure (one variable vs a stated reference). The steps are guidance, not a checklist to complete
line by line; skip what does not apply, but keep the forward-mode gate, the engagement check and the correctness
caveat, which protect against GPU faults and silent no-op runs.

0. Analyze before spending GPU hours (kernel work and 3600 s runs are costly): confirm the decode is the binding stage
   and step-bound ([bottleneck localization](../bottleneck-localization/README.md)), and do the cheap reads in "Open directions" below (code path, upstream
   PRs, trace). Run an experiment only when it can tell named hypotheses apart (e.g. "the hot op is served by the
   patched function at the live row counts" vs "a built-in fast path or row cap pre-empts it").
1. Profile the decode step (`decode-step-anatomy`): which ops dominate, at which shapes. For an EAGLE/MTP decode
   the verify rows are `(num_draft_tokens) x running requests per rank` (GLM-5.2 K5: 6 x bs; K3: 4 x bs).
2. Convert the live per-rank running-request distribution of the reference run (scheduler log lines) into verify-row
   buckets; this tells which shapes a kernel needs to cover (GLM-5.2 llr7: rows <= 48 33.3 %, 49-128 65.2 %,
   > 128 1.6 % of decode log lines).
3. Validate each candidate kernel at those shapes against the original (exact or SNR) on **real dumped inputs**, not
   only synthetic ones, and for **every forward mode that reaches the same entry point** (decode, target verify,
   draft extend); gate everything else to the original (safety: an ungated mode faulted the GPU).
4. Mount the overlay on the decode only, set `PYTHONPATH` and one switch at a time (or the validated set), and keep
   the other envs as in the reference (a dryrun + token diff of the launch command is a cheap way to see it).
5. Engagement check after start, per rank: `installed: [...]`, `patched <fn>` per target, per-shape `rows=N -> KF|orig`,
   `CHECK ...` values, and zero `RAISED` / `PATCH FAILED`; check the effective value of the envs the gates read
   (`docker exec <ctr> env`, server-args line). If no KF decision line appears for a target, the run is a replicate,
   not a test.
6. Run the full benchmark (here AgentX, 3600 s) and read: score, qps, TPOT, **decode step p50**, running requests per
   rank, prealloc waits, ISL mean (closed-loop mix drift).
7. Decision: keep if the decode step p50 falls and the score / qps rise beyond the noise band (C80 ~ +-0.9 %);
   reject if step p50 does not fall even when the kernel is faster in isolation (llr42). The kernels are not all
   bit-exact, so a real-acceptance correctness check is needed before calling the stack deliverable (owed here).
   If several kernel tweaks in a row land inside the noise band, step back to "Open directions" rather than
   tuning the next kernel.

## Applicability

Exercised on the GLM-5.2-MXFP4 PD decode leg on MI355X (gfx950): TP4/DP4 DP-attention or DCP4 decode with EAGLE MTP (K5 = 5/1/6, later K3 = 3/1/4) under simulated acceptance, SGLang v0.5.22-based ROCm images (the overlay was written against v0.5.21 call signatures), cross-node PP4 x TP1 prefill and same-node TP4/DP4 rounds, AgentX 3600 s. The kernels are specific to GLM-5.2 shapes on gfx950 and gated to them (TARGET_VERIFY sparse MLA rows <= 512, indexer rows <= 128 with page 64 and top-k 2048, MoE M 97..455); the integration pattern and the engagement checks transfer. The qualified scope is overlay engagement, dispatch and the operator gate; no serving gain and no real-acceptance correctness was established.

## Watch out

1. No correctness claim. Every throughput number used simulated MTP acceptance and no real-acceptance run with the overlay exists; the one-time CHECK matched sparse MLA and the top-k index sets exactly but indexer logits and MoE only approximately, and the overlay was part of the best throughput stack that garbled under real acceptance (second-hand; the bisect could neither clear nor blame it).
2. Gate on forward mode, not only on shape. `_get_topk_paged` is reached by DECODE, TARGET_VERIFY and DRAFT_EXTEND_V2, and a non-verify call (rows=82) into the KF top-k faulted the GPU; record the mode from the caller (thread-local) and send every unvalidated mode to the original.
3. Silent bypasses produced runs that tested nothing: `SGLANG_OPT_USE_TOPK_V2=true` routes every top-k to the original, the built-in gfx950 fused indexer serves verify rows <= 48 before the patched functions, a hook on a module path absent from the image never fires (fixed by `items/code/module-path-alias.patch`), the KF indexer stops at 128 rows, and a DCP decode never reaches the non-DCP kernels. After every start grep `installed`, `patched`, `rows=N -> KF|orig`, `CHECK`, `RAISED` and `PATCH FAILED` per rank; a target without a KF decision line makes the run a replicate.
4. Kernel speedups did not carry to e2e. An exact fused-indexer kernel that was faster in isolation did not lower decode step p50 (llr42), and DCP indexer kernels faster on synthetic inputs lost e2e because real inputs exceeded the 8,192-candidate selector cap (slow exact fallback) and some rows differed; validate on real dumped inputs and decide on step p50 in the real run.
5. Shapes drift. The candidates were validated on K5 verify rows (T = 6 x bs, bs 8-14), while the deployed per-rank batch was mostly smaller and the final stack moved to K3 (T = 4 x bs); re-validate after any MTP depth, concurrency or batch-cap change.
6. Read the side effects with the score. A decode with the overlay, custom all-reduce and memory fraction 0.95 aborted with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (the overlay's share was not measured; the DCP sparse launcher keeps grow-only split-K buffers), TTFT rose with the overlay in every A/B (cause not established) and the closed-loop ISL mix drifted, so read qps, TPOT and decode step p50 next to the score.
7. Check environment interactions by code read. The overlay's `sitecustomize.py` must `exec` the distribution's sitecustomize it shadows; `SGLANG_DSA_FUSE_TOPK=0` also disables the KF top-k gate and upstream PR #36714 reports a much slower MI355X decode with it off; `SGLANG_OPT_USE_TOPK_V2` is not read on the DCP split-indexer path, and aiter's `TOPK_FORCE_PATH=one` is a no-op because this SGLang never calls aiter `top_k_per_row`.
8. As an overlay it is not upstreamable and not allowed in an InferenceX-style publication (upstream image only); the upstream path is to re-implement the winning kernels in aiter with tests.

# Custom decode kernel overlay (sparse MLA, indexer logits/top-k, MoE)

## Purpose

A set of model-specific decode kernels (sparse MLA attention, DSA indexer logits + top-k, MXFP4 MoE) generated with
a kernel-generation tool by a kernel team (KF = the kernel team's generated fused decode kernels), dropped into an unmodified SGLang decode server through
a **runtime overlay**: a `sitecustomize.py` placed first on `PYTHONPATH` installs a post-import hook that monkey-patches
four call sites when their modules are imported. Each kernel has its own env switch, is gated on the shapes and the
forward mode it was validated for (everything else calls the original), runs a one-time numeric CHECK against the
original, and disables itself (falls back to the original) if it ever raises. Mounted on the **decode leg only**.

It applies when the decode leg is the binding stage and the decode GPU is ~100 % busy inside the step (here: the
EAGLE TARGET_VERIFY forward of a DSA + MoE + MTP model on MI355X / gfx950). It does not help when the decode is
waiting on KV transfer, admission or the router.

Transferability: **[specific gfx950 / GLM-5.2 kernels, agnostic pattern]**. The kernels themselves do not transfer to
a new model; the integration pattern, the engagement checks and the traps do (see the tool node `kernel-overlay-tool`).

Takeaway for a new model: once topology and config are settled and the decode is step-bound, fast kernels for the
model's hot decode ops at the **actual verify row counts** were the largest single lever on GLM-5.2: +18.9 % on our
PP4 + DPA4 stack (ppda1 -> ppda2, TPOT 20.0 -> 14.2 ms) and +8.0 % on the reproduced teammate kit (llr3 -> llr5,
decode step p50 70.1 -> 55.3 ms), single runs each, simulated acceptance, **no end-to-end correctness run with the
kernels**. But a kernel only helps on the calls that actually reach it: five silent bypasses (an unrelated default env,
a built-in fast path that pre-empts small batches, a renamed module, the kernel's own row cap, a DCP decode path) and
one GPU fault (a kernel reached from a forward mode it was never validated for) occurred. Log every per-shape decision, map it to the live batch-size
distribution, and judge each kernel by the decode step p50 of a real run, not by its microbenchmark.

## Tree position

- Parent handoff: `kernels` (Kernels and kernel configs). Ancestors: `kernels` -> `root`.
- Child handoffs: none.
- Sub-items covered inline (section "Sub-items"):
  - `topk-v2-gating` - SGLANG_OPT_USE_TOPK_V2 decides which top-k kernel runs.
  - `fused-indexer` - Fused DSA decode indexer (gfx950, rows <= 48).
- Cross-links (edges from tree.final.json):
  - `informed-by -> decode-step-anatomy` (which ops dominate a decode step; that node `feeds -> kf-decode-overlay`).
  - `uses -> kernel-overlay-tool` (the sitecustomize import-hook mechanism; that node is `used-by -> kf-decode-overlay`).
  - `verified-by -> live-config-verification` (assert the knob reached the process and the path engaged).
- Incoming: `case-llrepro-48k` `exercised -> kf-decode-overlay` (the overlay is part of the best stack llr37,
  48,204 mean of 3 at C104; that stack garbles under real acceptance, see Watch out).

## How to run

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
   and step-bound (`decode-bound-diagnosis`), and do the cheap reads in "Open directions" below (code path, upstream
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

## Result

All throughput numbers: AgentX closed-loop, 3600 s, score = total tok/s per GPU (tok/s/chip), **simulated MTP
acceptance** (3.61 at K5, 2.99 at K3) - no correctness claim. One run per row unless stated. Noise: C80 cross-node
run-to-run ~ +-0.9 % (3 runs each of two configs); same-node C56 run/node spread ~3 %.

Main overlay (sparse MLA + indexer + MoE):

| run | change | reference | value | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| ppda2 | ppda1 + overlay (SPARSE/INDEXER/MOE; our harness, TOPK_V2=false) | ppda1 34,288 | 40,780; TPOT 20.0 -> 14.2 ms; qps 2.372 -> 2.684; ISL 114.7k -> 120.6k; TTFT p50 4.12 -> 4.79 s, p90 22.95 -> 18.25 s | +18.9 % | 80 | PP4xTP1 prefill -> TP4/DP4 DPA decode (mem 0.95, max-running 96, graph max bs 64), cross-node, K5 | 2026-10-23 | kept | experiment |
| llr5 | llr3 + overlay (teammate kit, TOPK_V2=true -> KF top-k bypassed) | llr3 37,743 | 40,777; qps 2.574 -> 2.707; TPOT 19.8 -> 16.5 ms; step p50 70.1 -> 55.3 ms; ISL 116.4k -> 119.6k | +8.0 % | 80 | PP4xTP1 -> TP4/DP4 DPA, EAGLE 5/1/6, cross-node | 2026-10-24 | kept | experiment |
| llr7 | llr6 (llr5 + decode custom AR) + decode TOPK_V2=false (KF top-k engages) | llr6 40,937 | 41,679; qps 2.721 -> 2.744; TPOT 15.7 -> 15.4 ms; step p50 52.9 -> 50.5 ms; ISL +1.0 % | +1.8 % | 80 | same as llr5 | 2026-10-24 | kept | experiment |
| kfa1/kfa2 vs kfb1/kfb2 | overlay off vs on, 4 runs each, two nodes crossed | off 24,190 / 25,336 / 24,267 / 24,991 | on 25,529 / 25,763 / 25,850 / 26,180; TPOT mean 14.7-15.3 -> 11.2-11.3 ms (-24 %), p90 -32 %; TTFT p50 +1.0..1.8 s | +1..+8 % | 56 | same-node TP4/DP4 DPA prefill + DPA decode (HIP IPC) | 2026-10-23 | kept | experiment (kernel-team pack-up) |
| ppdc1 same-node DCP | overlay on a DCP4 decode | off 27,062 / 27,051, TPOT 19.44 / 19.26 | on 27,077 / 27,033, TPOT 19.38 / 19.26 | ~0 | 56 | DCP4 decode | 2026-10-23 | neutral (kernels not on the DCP path) | experiment |
| kda1 vs kdc1 | DCP variants (DCP_SPARSE + DCP_INDEXER) | 27.06k, TPOT 19.44 / 19.26 | 25.6k, TPOT 21.33 / 21.13 | -5 % | 56 | DCP4 decode, same-node | 2026-10-23..25 | rejected | experiment |
| kde1 / kdg1 | DCP indexer only / DCP sparse only | DCP base TPOT 19.44 / 19.26 | indexer only TPOT 21.51; sparse only TPOT 18.92 / 18.82 (other node) | indexer is the regression; sparse -2.5 % TPOT within node spread | 56 | DCP4 decode | 2026-10-23..25 | rejected / neutral | experiment |

Kernel level (kernel-team pack-up, CUDA-graph replay, T = 6 x bs, bs 8-14): sparse MLA 3.13-3.48x, indexer
2.77-3.65x (identical top-k sets), MoE 1.09-1.13x (46-52 dB vs production). Live CHECK lines in llr7 (per rank, first
eligible call): `sparse_mla rows=384 snr 100.00 dB maxabs=0`; `moe M=432 snr 51.33-52.36 dB`;
`indexer_logits rows=120 maxabs 4.8e-07..9.5e-07 exact=False`; `indexer_topk rows=120 identical index sets 120/120`.
Zero `RAISED` in ppda2. Engagement in the same-node DPA runs (bs mean 4.6-5.4/rank): sparse MLA KF at every verify
row count seen (6..144); MoE KF for M 120..432 (M <= 96 and >= 480 stay original); indexer KF only at rows 60..120.

Per-kernel attribution of the e2e gain was **not measured** (the post-KF decode-step profile was dropped deliberately:
no suitable machine and no validated method). The kernel-team note infers that at small bs most of the TPOT gain must
come from sparse MLA + MoE (inference, not measured). Why ppda2 (+18.9 %) gained more than llr5 (+8.0 %) is **not
established**; known differences: different base (ppda1 used an equal-split router and was 34,288), our harness had
TOPK_V2=false so the KF top-k was live in ppda2 but not in llr5, different decode memory settings.

Sub-item results are in "Sub-items" below; all rows are also in `items/result/runs.csv`.

## Environment

- 2 nodes x 8 AMD Instinct MI355X (gfx950, 288 GB HBM); cross-node runs `<prefill-node> -> <decode-node>` used 4 GPUs
  per node, KV over Mooncake RDMA; same-node runs used one `<tuning-node>` (prefill GPU0-3, decode GPU4-7, HIP IPC).
- `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches (llr series: sglang `0.5.22.dev20261018+g8dee3f6bdb`;
  ppda/DCP series: SGLang DCP branch overlay commit `93034eba91` on a v0.5.22 base); aiter and Mooncake as in the image.
- Overlay written for sglang v0.5.21 (`11bfd868`) call signatures and applied unchanged on the v0.5.22 images (the MoE
  gate also checks the v0.5.22-only fields `output` and `fp8_activations`).
- Model GLM-5.2 MXFP4 (`${MODEL_DIR}`): 78 layers, DSA sparse attention (index top-k 2048, index page 64; indexer on
  21 layers per the decode-step anatomy node), MoE weight tensor with 257 experts, top-k 9, hidden 6144, EAGLE MTP.
- Details: `items/env/environment.md`.

## Watch out

- **No correctness claim.** All numbers use simulated acceptance; no real-acceptance / GSM8K run with the overlay was
  done in these rounds. CHECKs are one call per kernel at warm-up: sparse MLA bit-identical, top-k identical sets, but
  indexer logits not bit-exact (maxabs ~1e-6) and MoE only ~51-52 dB SNR. The overlay is in the 48k stack (llr35/llr37)
  that garbles under real acceptance (second-hand, teammate): the teammate's bisect round 1 could not clear or blame it
  (removing it was tested with the main cause, prefill PP comm overlap, still on); round 2 includes a no-KF variant,
  with no result in the sources at the time of writing.
- **Forward-mode envelope.** The indexer entry `_get_topk_paged` is also reached by DECODE and DRAFT_EXTEND_V2; a
  non-verify rows=82 call into the KF top-k faulted the GPU (2026-10-23; recorded only in the overlay source comment,
  no log in the pack-ups). The overlay wraps the callers to record the
  forward mode in a thread-local and sends non-verify calls to the original. Gate on mode, not only on shape.
- **Silent bypasses** (each looked like a run but tested nothing): (1) `SGLANG_OPT_USE_TOPK_V2=true` in the kit
  routed every top-k to the original (`v2=True -> orig`); (2) the built-in gfx950 fused indexer serves verify rows
  <= 48 and returns before the patched functions (33.3 % of llr7 decode log lines); (3) the fused-indexer hook targeted
  a module path absent in the image (llr22 = no-op); (4) KF indexer cap 128 rows (rows >= 132 original); (5) on a DCP
  decode none of the non-DCP kernels is on the path.
- **Kernel speedup != e2e.** Fused indexer 1.36x op -> -1.5 % e2e (llr42, step p50 42.4 -> 43.1 ms); DCP indexer
  2.0-2.7x on synthetic inputs -> -5 % e2e because real inputs overflowed the selector's 8,192-candidate cap (slow
  exact fallback 1.8-2.5 ms vs 0.5 ms) and 1-3 rows per call differed in 11/24 calls.
- **Validated shapes vs deployed shapes.** Candidates were validated on K5 verify rows (T = 6 x bs, bs 8-14); the final
  stack is K3 (T = 4 x bs) and runs mostly at small bs. Re-validate after any MTP-depth or batch change. A planning note for K3 (not measured,
  unverified) expected the built-in fused path (rows <= 48) to cover bs <= 12 and the KF indexer's 6-row grouped
  variant to apply only when bs is a multiple of 3 (single-row KF otherwise).
- **Memory.** llr8 = llr7 (overlay + custom AR) + decode mem 0.95 aborted with `HSA_STATUS_ERROR_OUT_OF_RESOURCES`
  (2.22 GB free after graph capture vs 10.46 GB in llr7); whether the overlay contributes is not measured.
- TTFT p50 rose with the overlay in every A/B (e.g. same-node +1.0..1.8 s; ppda2 4.12 -> 4.79 s); cause not
  established (observation: faster decode moved queueing upstream in llr5-7).
- Closed-loop mix drift: ISL mean rose 2.8-5.1 % with the overlay; read qps, TPOT, step p50 together with the score.
- The overlay `sitecustomize.py` shadows the distribution's sitecustomize; it must `exec` it first or image-level
  site setup silently disappears.
- Not upstreamable as an overlay, and not allowed in an InferenceX-style publication (upstream image only). The
  upstream path is to re-implement the winning kernels in aiter with tests.
- Do not "fix" the top-k path with `SGLANG_DSA_FUSE_TOPK=0` (also disables the KF top-k gate; ~2.92x TPOT on MI355X
  per upstream PR #36714).
- Full list: `items/watchout`.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- Per-kernel attribution of the +8.0 / +18.9 % (post-KF decode-step profile dropped); why ppda2 gained more than llr5;
  the TTFT p50 rise with the overlay; whether the overlay contributes to llr8's out-of-resources abort.
- Real-acceptance correctness with the overlay (the 48k stack garbles; the teammate's no-KF bisect variant has no result).
- K3 re-validation: kernels were validated on K5 rows (6 x bs, bs 8-14), the stack runs K3 (4 x bs) at small bs.
- Indexer rows > 128 stay original (KF cap); fused-indexer build B (1.40x) never run e2e; TOPK_V2=true (+8.6 % aggregated,
  second-hand) vs the KF top-k never compared on the PD decode; FlyDSL sparse MLA and AITER fused DSA top-k ports not run.
Could flip on another model / hardware (inference): a decode that is not step-bound (waiting on KV transfer, admission,
router) gains nothing; a DCP decode bypasses these kernels (ppdc1 ~0, DCP variants -5 %); a different verify-row
distribution moves load between the built-in fused path (rows <= 48), KF (60-120) and the original (> 128); an image
with its own fast path or a renamed module silently disables a hook (llr22).
If the lever stalls, consider structural options: decode layout `decode-dpa-vs-dcp`, MTP depth `mtp-depth`, deployment
shape / P:D `shape-pd-ratio-instances`, decode caps `decode-max-running-graph-bs`, upstream kernels via
`aiter-gemm-retune` / `dsa-backend-choice` / `moe-kernel-roofline`.
Cheap analysis before a GPU run on a new model:
- Code read (LSP/serena): `Indexer.forward_cuda` and `Indexer._get_topk_paged`, `Gfx950FusedIndexer` (`MAX_ROWS`),
  `DSATopKBackend.topk_transform` / `should_use_topk_v2`, `triton_sparse_mla_fwd`, `AiterRunnerCore.run`,
  `DeepseekSparseAttnBackend.forward_decode`: which fast path or row cap pre-empts a hook, and which forward modes reach it.
- Upstream: search sglang/aiter issues/PRs for the model's DSA/MoE decode kernels (GLM-5.2 examples: PR #36714 fused
  top-k, #30506 ROCm TOPK_V2 default, upstream 693d333 fused-indexer module move).
- Trace/log: decode-step profile (op shares), per-rank running requests -> row buckets, the overlay's `rows=N -> KF|orig`.
- Decisive vs unnecessary: if the patched ops are a small share of step time or the live rows fall outside the kernel's
  gate, skip the run (fused-indexer arithmetic ~1.4 % < ~3 % spread was consistent with llr42 -1.5 %); if they dominate and are reached,
  the A/B is worth its GPU hours.

## Mechanism (evidenced)

- Code read (overlay `__init__.py`): `_Finder` (a `sys.meta_path` finder) wraps the loader of each target module; after
  the real `exec_module` it calls the patch functions, each wrapped so a failure logs `PATCH FAILED` and leaves the
  original in place. A patched function computes `ok = <shape and mode gate>`, logs `rows=N -> KF|orig` once per
  (ok, rows), calls the original if not ok, else runs KF under `_guard` (exception -> log `RAISED`, disable that kernel,
  run the original). The first eligible call not under graph capture also runs the original and logs the CHECK.
- Forward mode: `DeepseekSparseAttnBackend.forward_{extend,decode}` and `Indexer._get_topk_paged` are wrapped to set a
  thread-local flag `forward_mode.is_target_verify()`; the sparse and indexer gates require it.
- Decode step shortened: llr3 -> llr5 decode step p50 70.1 -> 55.3 ms with the decode GPU at 99-100 % busy
  (experiment). Which kernel contributed how much: not measured.

## Sub-items

### topk-v2-gating - SGLANG_OPT_USE_TOPK_V2 decides which top-k kernel runs [specific]

- What: `SGLANG_OPT_USE_TOPK_V2` switches the DSA PAGED and RAGGED top-k to the v2 kernel (`dsa_topk_backend.py:55-143`);
  without an explicit value the overlay image forces it False on HIP (`model_hook.py:433-436`, code read; an older
  note cites upstream #30506 for the ROCm default). The KF top-k
  gate requires `not should_use_topk_v2()` (plus `SGLANG_DSA_FUSE_TOPK` on, sgl-kernel backend, PAGED, top-k 2048,
  rows <= 128, `page_table_1` present, TARGET_VERIFY).
- GLM-5.2 measurements:

| run / source | change | reference | value | delta | conc | date | status | evidence |
|---|---|---|---|---|---|---|---|---|
| llr7 | decode TOPK_V2=false (via `DECODE_ENV_EXTRA`, appended after kit defaults so it overrides; verified with `docker exec ... env`); prefill kept true | llr6 40,937 | 41,679; step p50 52.9 -> 50.5 ms | +1.8 % | 80 | 2026-10-24 | kept | experiment |
| teammate, aggregated (not PD) TP4 v0.5.22, same node | TOPK_V2=true (on top of a custom-AR fix) | 31,931 | 34,662; ITL p90 -15 %; GSM8K 0.980, 0 garbled; long-context needle 64/64 | +8.6 % | 48 | 2026-10-20 | open (second-hand; conflicts with KF top-k) | second-hand |
| older harness (v0.5.19) | "add TOPK_V2=false" as an optimization | - | already the committed default (`config.sh:93`) | no-op | - | 2026-09-18 | neutral | code-read |
| DCP decode with split-indexer knobs | TOPK_V2 A/B planned | - | flag never read on that path (rows <= 48 fused gfx950; > 48 split path uses `fast_topk_v2`); A/B cancelled | inert | - | 2026-10-22 | info | code-read |
| `TOPK_FORCE_PATH=one` (aiter single-block top-k) | - | - | aiter reads it but this sglang never calls aiter `top_k_per_row` | no-op, not run | - | 2026-10-26 | rejected | code-read |

- Lesson: a kernel overlay can be silently disabled by an unrelated default env; the same flag can be inert on another
  path. Before an A/B, code-read that the flag is reached on the configured path; after start, assert the live value
  and grep the per-shape decision. An older note called v2 "garbage on gfx950"; the teammate's later GSM8K 0.967-0.98
  contradicts it - re-test inherited "disabled" flags on each image.

### fused-indexer - Fused DSA decode indexer (gfx950, rows <= 48) [arch:DSA, gfx950]

- What (code read on the image): `Indexer.forward_cuda` sends DECODE / TARGET_VERIFY calls with 1 <= rows <= 48
  (`MAX_ROWS = 48  # bs 8 x num_draft_tokens 6`, `fused_decode.py:31`; no env knob found) through `Gfx950FusedIndexer`
  (4 own HIP kernels: `dual_gemv_kernel`, `qk_rope_hadamard_quant_kernel`, `logits_hist_m`, `k_scatter`) and returns at
  `dsa_indexer.py:2033-2045` before `_get_topk_paged`; so the KF indexer patches cannot fire there. Enabled by default
  when shape / weights / runtime qualify (`:464-469`); whether `--enable-dsa-fused-indexer false` turns it off is
  UNVERIFIED. It has no DCP awareness; it is not used for DRAFT_EXTEND_V2.
- GLM-5.2 measurements:

| run / source | change | reference | value | delta | conc | date | status | evidence |
|---|---|---|---|---|---|---|---|---|
| e2b4 -> e2c (v0.5.21, same-node P4D4) | built-in fused indexer ON (default) vs OFF | 162,774 total tok/s | 164,194; TTFT p50 5.41 -> 4.63 s; ITL p50 14.0 -> 14.7 ms; decode KV cap 2,773,376 -> 2,762,176 tok/rank (-0.4 %) | +0.9 % | 44 | 2026-10-10 | kept (single samples) | experiment |
| llr22 | + `<OWNER>_KF_FUSED_INDEXER=1` | llr21r 43,716 | 43,497 - hook target module absent in the image, 0 `fused_indexer rows` lines -> treated as a replicate | - | 80 | 2026-10-25 | void | experiment |
| kfb3 vs kfc1 (same-node DPA) | + KF fused indexer (fused-indexer build A) | TPOT 11.17 / 11.29, 25.5-25.6k | TPOT 11.25 / 11.25, 25.2-25.4k | no measurable change | 56 | 2026-10-23..25 | neutral | experiment |
| llr42 | llr37 + KF fused indexer with module-path alias; smoke: `patched Gfx950FusedIndexer.run` x4, rows 4..48 -> KF, CHECK rows=48 identical 48/48 on all ranks | C104 mean 48,408 | 47,674; qps 3.211 -> 3.196; step p50 42.4 -> 43.1 ms; TPOT 15.0 -> 15.2 | -1.5 % | 104 | 2026-10-27 | rejected | experiment |
| kernel level | KF fused indexer | 0.1036 ms/call | 0.0762 ms (1.36x, fused-indexer build A); KF best: fused-indexer build B (1.40x, not run e2e); exact on driver inputs | - | - | 2026-10-25 | kept as a kernel result | experiment |
| upstream PR #36714 table (MI355X, GLM-5.2 MXFP4, 1P1D TP2) | `SGLANG_DSA_FUSE_TOPK=0` (unfused top-k + separate Triton page-table transform) | p50 TPOT 7.94 ms | 23.16 ms (accept length 3.12 both) | +192 % TPOT (2.92x) | - | 2026-09-19 | rejected | official source |
| older v0.5.18 stack (issue register) | real-MTP GSM8K, TP4/EP4 C8 | fused indexer: all 4 decode ranks faulted after 10-13 min | `--no-enable-dsa-fused-indexer`: 1,319/1,319 | - | 8 | 2026-09-19 | info | second-hand |

- Arithmetic from the kernel team (inference): ~0.027 ms/call x 21 indexer layers ~ 0.57 ms per ~40 ms iteration
  (~1.4 %), below the ~3 % run spread - consistent with the neutral / negative e2e results; llr42's step p50 rose.
- On the decode leg `index_share` and `SGLANG_DSA_FUSE_TOPK` are disjoint switches (code read, v0.5.19): disabling
  index_share does not disable fused top-k.
- At PD batch sizes with a DCP decode (~27 running, verify rows 162 > 48) the verify step takes the standard path; a PD
  trace confirmed unfused verify at 144 rows.
- Lesson: a fast path with a row cap pre-empts whatever you patch below it; log the path taken per bucket. An exact,
  faster kernel can still lose e2e; judge by step p50 in the real run.

### Other kernel-integration TODOs seen (not run, second-hand)

- FlyDSL DSA sparse MLA backend (`--dsa-prefill-backend flydsl --dsa-decode-backend flydsl`) needs AITER PR #11 plus
  SGLang PRs #31, #40, #41 (TP8 head padding); without #40/#41 TP8 paths silently fall back. `AITER_USE_FLYDSL_MOE_SORTING=1`
  affects only MoE sorting, not DSA attention.
- AITER fused DSA top-k + page-table transform (`--dsa-topk-backend aiter`): must cover decode, target verify, draft
  extend and PAGED prefill; the old 1.82-2.22x is kernel-level only.

## Sources

- pack-up ppda-pp4-dpa4-kf (2026-10-23): README result table, opt.readme (ppda2 row), results/summary.tsv, prep_ppda2 script.
- pack-up llrepro-kf-ar-topk (2026-10-24): README results + addendum, notes §1-§2, site envs llr5/llr7, kf_overlay
  (`sitecustomize.py`, `__init__.py`), results/llr (decode key lines, bneck, rowbuckets).
- kernel-team pack-ups kf-decode-kernels-e2e (2026-10-23) and kf-dcp-and-fused-indexer (2026-10-25): README tables.
- pack-up llrepro-atomdyn-tune (2026-10-25): code-read "KF (verified)".
- pack-up llrepro-ppcomm-c88 (2026-10-25) notes §6 (llr22); pack-up llrepro-garblefree-sweep (2026-10-28) README (llr42)
  and kfov_fused/module_path_alias.diff; optimization ledger rows A-5, A-7, A-22, A-42.
- patch inventory (2026-10-27): INDEX §0 and §K01, config_findings §A.
- pack-up dcp4-pd (2026-10-22) notes §12 and indexer_shard_option §8-9; DSA top-k indexer bug analysis §6.2-6.4
  (2026-09-19); v0.5.21 same-node C44 pack-up notes §C; teammate mixed v0.5.22 correctness README.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/module-path-alias.patch` (unreleased historical overlay, diff or raw log).
- `items/code/overlay-dispatcher.patch` (unreleased historical overlay, diff or raw log).

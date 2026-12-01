# DSv4.1-Flash on MI355X: PD profile -> hot ops -> mHC operator workset -> KernelForge (pack-up 2026-11-25)

Kernel-teammate work of the DSv4.1-Flash vLLM PD project, 2026-11-20 .. 2026-11-25 (UTC).
Workspace: `infera.dsv41/yihou/dsv41_kf_20261120` (branch `dev/yihou/dsv41`). Spec: `spec/mission.md` (task as revised
by the user 2026-11-20 ~09:45Z), project log `spec/CLAUDE.md`, starting context `spec/HANDOFF.md`.

## Goal (from the spec)
1. Profile an Infera + vLLM PD deployment of DeepSeek-V4.1-Flash on MI355X under AgentX, both roles.
2. Hot-op distribution per role (% GPU time, shapes) -> select ops -> operator workset from the live run -> KernelForge.
3. Optimise mHC (hc pre/post, Sinkhorn, fused seam + RMSNorm) on BOTH prefill and decode; show where mHC ranks.

## Step E summary (decode top-4 KernelForge, 2026-11-26, closed; read this first)
DeepSeek-V4.1-Flash decode on MI355X (openai n02-21, image infera-vllm-dsv41:0007cd8087f1-nightly-9c1d45c2). Forge
rounds 1+2 on MoE (stage 1+2), MXFP8 GEMM (wq_b, wo_b), indexer (pa_mqa_logits + radix_topk), sparse MLA. Numbers below
are independent re-measures (same-session stock vs candidate, graph replay, the workset's own correctness gate); Forge
scores are search scores only. Whole-step numbers are main's tool-3 A/B (shape A, interleaved rounds, step p50).

| op | best final | per-op gain (independent) | whole-step A/B | status |
|---|---|---|---|---|
| indexer | 4707282 (kept) / f50972b (latest) | 4707282 1.258x; f50972b 1.337x | kept pair -1.16 % (103.82 -> 102.61 ms); 0445826 vs 4707282 +0.04 % (null) | 4707282 KEPT; f50972b not A/B'd (< 1.5x bar) |
| sparse MLA | aa2a608 | 1.19-1.36x per case | in the kept pair | KEPT |
| MoE (stage 1+2) | 38b7969 | 1.08-1.12x T1128-1530, 1.29x T1692 | 488c3ad: no gain | not A/B'd (< 1.5x bar) |
| GEMM wo_b | 67d82c2 | cold 1.16x T1338 / 1.08x T1530 (engram +4 %) | - | not A/B'd (< 1.5x bar) |
| GEMM wq_b | 65d5a8f / da32733 | cold 0.96-1.03x (warm 1.21x was cache) | da32733 -0.19 % (unresolved) | dropped |

- Goal ">= 2x per op" (user, 11-26) was not reached by any op. User rule 11-27: per-op gains below 1.5x are not sent
  to e2e A/B any more; f50972b / 38b7969 / 67d82c2 were withdrawn from the next-node A/B queue on that basis.
- Lesson: GEMM worksets that replay one weight copy time a cache-warm kernel; rotate >= 4 weight copies
  (`scripts/kf/decode_top4/debug/ws_kernel_profile.py --rotate`) before trusting a GEMM gain (ledger finding
  kf-gemm-workset-cache-warm-20261126).
- Where: overlays `overlays/` (install: `overlays/README.md`), Forge state `forge_bundles/`, worksets (definitions,
  workloads, operators; no data) `scripts/kf/decode_top4/ws/`, builders `scripts/kf/decode_top4/build/`, re-measure logs
  `results/decode_top4/remeasure_20261126/`, commands `REPRODUCE.md` §7. Details: the "Step E" sections at the end.

## Result at a glance
| step | outcome | evidence |
|---|---|---|
| Profile, prefill | PD 2P2D prefill engines (kfp-a2), Mooncake TCP on crusoe. mHC = 4.5% of GPU kernel time (6.4% ex-NCCL), bucket #7 | `results/hot_ops.md`, `results/kfp-a2-*` |
| Profile, decode | Same-node PD decode moved no KV on crusoe (Mooncake TCP -1, RDMA setup crash), so decode = colocated proxy with the PD decode attention path (user choice 11-22). mHC = 2.4% (3.6% ex-NCCL), #6 | `results/hot_ops.md`, `results/kfp-b-*` |
| Answer "is mHC hot?" | No. Hot: NCCL (incl. peer wait), MoE mxfp4, sparse-MLA attention, GEMM, MX quant. End-to-end ceiling of any mHC win ~ its share | `results/hot_ops.md` §0 |
| mHC workset | 4 operators {bf16 FFN seam, MXFP8 attention seam} x {decode T 180-384, prefill T 1280-16384}, live shapes, real layer-20 hc weights, reference = vLLM torch mHC | `workset/`, `results/workset_validation_*` |
| Forge round 1 (11-23/24) | INVALID: workset outside the engine checkout -> driver timed the baseline against itself; KEEPs of 1.01-1.02x were noise | `notes.md` N3 |
| Forge round 2 (11-24, 4.5 h, crusoe oai) | 4 finals, all pass correctness under the workset's own scripts. Ratios vs the v1 workset baseline 2.3-4.2x are mostly the harness pack copy (N4). Kernel-only gain vs the zero-copy baseline (ws4, measured 11-25 on another node, approximate): bf16 decode 1.2-1.3x; mxfp8 decode ~1.3x; mxfp8 prefill 1.45 / 1.69 / 1.03x; bf16 prefill 1.58x at T4121 only | `results/verify_*_20261124/`, `results/workset_validation_zc_ws4-11250530/` |
| Forge round 3 (11-25, running at pack time) | zero-copy workset (ws4), fresh, 5.5 h from 05:13Z on crusoe 310683 | `spec/CLAUDE.md` tail |

Step E (decode top-4) is summarised above. mHC phase - not done: merged module for the vLLM integration (plan drafted; the e2e A/B belongs to the PD leader).

## Navigation
- `REPRODUCE.md` ordered commands; `environment.md` hardware/software pins; `notes.md` traps and wrong turns.
- `scripts/pd/` the Infera+vLLM PD kit (port of llying's pd_run_v3 stack, cluster-aware), `scripts/kf/` profiler, staging,
  workset and Forge scripts, `scripts/configs/`, `scripts/debug/`.
- `workset/build/` the workset generator (real hc weights `*.pt` are NOT copied, 2 MB each — see REPRODUCE step 4),
  `workset/mhc_ws4_codes/` the generated zero-copy workset (without `data/`).
- `results/` tables, rollups, live mHC shapes, workset validations, independent Forge re-measurements.
- Logs are not included (ask the owner); raw traces live on NFS (environment.md §Paths).

## Update 2026-11-25 09:45Z (since the 05:15Z pack-up)
| step | outcome | evidence |
|---|---|---|
| Zero-copy workset ws4 validated on a second node (v3-001) | all 4 ops pass; timings match v3-246 pre-degradation | `results/workset_validation_zc_ws4_v3001-11250645/` |
| Round 3 attempt A, v3-246 (310683) | void: all GPUs ~400x slower from ~05:33Z | `results/round3_incidents/crsuse2-m2m-v3-246/` (burn g4 samples) |
| Round 3 attempt B, v3-001 (310862) | void: same slowdown at 08:27Z; also wrong anchors under concurrent starts | `results/round3_incidents/crsuse2-m2m-v3-001/` |
| Round 3 attempt C, v3-140 (311081), running at this update | prior-round briefs (`scripts/kf/forge/prior/`), staggered starts, anchors checked (0.0192/0.2322/0.017/0.1902 ms) | NFS `forge/runs/` |
| vLLM integration plan (draft) | call path, candidate anatomy, merge/overlay steps, hand-off to the PD leader | `research/mhc_vllm_integration_plan.md` |
Finals of round 3 are not in this pack-up yet (campaigns end ~11:25Z).

## Round 3 final (2026-11-25 11:15Z, crusoe v3-140, node released)
Independent re-measure of the four finals (workset run_correctness + run_performance, graph replay; all pass correctness).
Kernel-only numbers are against the zero-copy baseline WITHOUT its harness Triton tail launch (13-20% of decode run(),
`results/tail_share_20261125/`), i.e. the part vLLM executes:

| op | final | vs ws4 (incl. tail) | kernel-only at live shapes | evidence |
|---|---|---|---|---|
| bf16 decode | b9bab23 | 1.29-1.32x | ~1.0-1.08x (T180-384) | `results/verify_r3fin_bd_20261125/` |
| MXFP8 decode | 2622958 | 1.38-1.50x | 1.03-1.11x (T180-384) | `results/verify_r3fin_md_20261125/` |
| bf16 prefill | 50bcc69 | 1.32 / 1.59 / 1.00x | T16384 (live step) 1.00x | `results/verify_r3fin_bp_20261125/` |
| MXFP8 prefill | 3ba92f5 | 1.21 / 1.61 / 1.02x | T16384 (live step) 1.02x | `results/verify_r3fin_mp_20261125/` |

Answer: with mHC at 4.5% (prefill) / 2.4% (decode) of GPU kernel time and kernel-only gains of 0-11% at live shapes,
the end-to-end upside of these candidates is below run-to-run noise. Integration plan (hand-off form):
`research/mhc_vllm_integration_plan.md`. Notes N12 below.

## Security note (2026-11-25)
The archived candidate files under `results/verify_*/impl/*.py` and the ws4 baseline write their small Triton packing
kernels to `tempfile.gettempdir()/mhc_ws_tail_kernels/` and import an existing file there without ownership or content
checks — unsafe on a shared host. They are kept unchanged as the exact code that was measured; do not run them outside a
private container. The generator was fixed in commit 4b736ea35 (`workset/build/baseline_zero_copy.py.txt`: per-uid 0700
dir, ownership/mode check, bytes compared with the embedded source before import).

## Update 2026-11-25 12:30Z
- User decisions ~11:50Z: round-3 gains not enough -> Forge round 4 with target >= 2x on the HIP kernel itself; crusoe
  machine priority reversed (dsv4.1 e2e first, kf hands a node over after its current round).
- Round 4 running on crusoe v3-193 (job 311461, oai) from 11:59Z, 8 h, staggered starts; anchors 0.0184 / 0.2194 /
  0.0174 ms (mxfp8_d / mxfp8_p / bf16_d) match the ws4 validation. Briefs: `scripts/kf/forge/prior/program_<op>.md`
  (goal >= 2x; `run()`, `_pack*` and the packing Triton kernels declared off-limits; round-3 finals as references).
- Workset generator hardened (commit 4b736ea35, see Security note).
- Disk cleanup of superseded crusoe NFS state (old runs, pd/logs, old worksets); the round-3 final state is kept in NFS
  `forge/runs_round3_v3-140_20261125/`.

## Update 2026-11-25 13:15Z
- Machines: held crusoe job 311461 (v3-193, oai) from 12:00Z; released burst 311460 (v3-212) and the agentx request at
  12:00Z (one-node policy). Earlier today: 310683 (v3-246) and 310862 (v3-001) excluded after slowdowns, 311081 (v3-140)
  released 11:14Z.
- Round 4 in progress (Forge scores, include the harness tail): mxfp8_d 1.43x, mxfp8_p 1.29x, bf16_p 1.19x, bf16_d 1.00x.
- `scripts/debug/tail_share.py` now times a candidate file too (kernel-only comparison, decode and prefill shapes).
- Crusoe NFS cleanup done (12 superseded paths, ~7 GB; listed in coordination/team-polls.md / chat); in-use Forge caches
  kept until round 4 ends.

## Update 2026-11-25 14:15Z
- Round 4 progress (Forge, incl. tail): mxfp8_d 1.45x, mxfp8_p 1.29x, bf16_p 1.28x, bf16_d 1.11x. Kernel-only mid-check
  `results/r4mid_20261125/SUMMARY.md`: mxfp8_d 1.20-1.27x; bf16_p 1.01x at the live T16384.
- Both decode candidates again touch the packing (brief cannot change mid-campaign); review uses the kernel-only check.
- `scripts/debug/tail_share.py` writes its module under a mkdtemp 0700 dir (commit b3a948705).

## Update 2026-11-25 15:20Z
- User ~15:11Z: wrap up round 4, pack results for the e2e A/B, then wait for e2e's next hot op. `engine/.stop` touched on
  all 4 campaigns at 15:13Z (each stops after its current round).
- Forge scores at stop request (incl. harness tail): mxfp8_d 1.449x, mxfp8_p 1.298x, bf16_d 1.130x, bf16_p 1.277x.
  Independent finals (correctness, graph replay, kernel-only vs baseline without the tail) follow when the loops end.
- Machines: only crusoe 311461 (v3-193, oai) held; released after the final re-measure.

## Round 4 final (2026-11-25 16:10Z, crusoe v3-193, stopped at the user's wrap-up, node released)
All four campaigns ended rc=0 after `.stop`; finals re-measured independently (all pass correctness) and kernel-only
(harness tail skipped on both sides, same GPU). Table and caveats: `results/r4fin_20261125/SUMMARY.md`.

| op | final | kernel-only at live shapes |
|---|---|---|
| bf16 decode | 1fcd9fd | 1.12-1.29x (T180-384) |
| MXFP8 decode | 1d58a52 | 1.20-1.29x |
| bf16 prefill | 444f153 | 1.01x at T16384 |
| MXFP8 prefill | 005083d | 1.00x at T16384 |

The 2x goal was not reached. All four finals also move dispatch into the harness `run()`; the integration plan
(`research/mhc_vllm_integration_plan.md`, "Candidates to integrate") says to move it behind `mega_mhc` and re-measure
before the e2e A/B (PD leader's call). kf now waits for e2e's next hot-op assignment.
Security note (round 4): `results/verify_r4fin_*/impl/*.py` carry the same unsafe temp-dir loader as the earlier archived
candidates (005083d adds a second one, `mhc_ws_seam_kernels`). Kept unchanged as the measured code; run only in a private
container. The integration plan requires shipping any Triton path as a package file.

## Step E (decode top-4 KernelForge), started 2026-11-26 ~03:00Z — in progress
Assignment from main (plan step E): worksets + Forge for moe_stage1_a8w4_decode (~21% of the decode step),
mxfp8_block32_gemm_decode (~12%), moe_stage2_a4w4_decode (~12%), indexer_topk_mxfp4_decode (~5%); shapes per decode rank
T = 1128/1338/1368/1530/1692 (main's `stepD_top4_20261125/{REPORT.md,workset_spec.yaml}`).
- Machine: openai smci355-ccs-aus-n02-21, job 36943 (main's, all 8 GPUs lent). n03-33 was lost 18:31Z 11-25 while this
  session waited ~10 h on a permission prompt (notes: never chain an rm of a fetched file; stream with ssh | tar x).
- Image: `infera-vllm-dsv41:0007cd8087f1-nightly-9c1d45c2` rebuilt on n02-21 from `git archive 0007cd808`
  (INFERA_VERSION 0.3.4.dev59, GPU self-check OK, vllm 0.34.0rc1.dev897+g9c1d45c21); saved to
  `/perf_apps/yihou/dsv41_vllm_pd_20261119/images/infera-vllm-dsv41_0007cd8087f1-nightly-9c1d45c2.tar`. Its vLLM
  patches touch only the Mooncake connector, so aiter/vLLM kernel code equals the 9c1d45c2 base.
- Model copied to n02-21 `/data/yihou/dsv41_kf_20261120/models/DeepSeek-V4.1-Flash` (from /perf_apps/data/models).
- Input capture (tool 2's call records stop at `vllm::moe_forward_shared`): `scripts/kf/decode_top4/kf_capture.py`
  wraps tool 2 `profile_decode.py --export-only` and saves, on rank 0, the real args (processed weights included) of
  aiter `_fused_moe_impl` (layer 3, M = 2T) + its nested stage-1/stage-2/sorting calls, the MXFP8 block-32 GEMMs and
  wo_a BMM (first call per weight shape), and the MXFP4 indexer calls; launcher `n02_capture.sh`.

### Step E update 2026-11-26 04:45Z
- Worksets (codes without data: `scripts/kf/decode_top4/ws/`; generators `scripts/kf/decode_top4/build/make_ws_*.py`),
  all built from the live capture (cap1: kf_capture.py over tool 2 --export-only, shape A, T 1128-1692) and validated on
  n02-21 with the workset's own instruments against independent torch references:
  | operator | cases | reference SNR (gate) | graph baseline per call |
  |---|---|---|---|
  | moe_experts_a8w4_decode (stage 1+2 merged) | T 1128-1692 | 48.8-49.2 dB (40) | 0.675-0.754 ms (= in-model per call) |
  | mxfp8_block32_gemm_decode | wq_b, wo_b, wo_a, wqkv_a, shared w13/w2 @T1338 + wq_b/wo_b @T1692 | 55.6 dB (45) | 0.024-0.089 ms |
  | indexer_topk_mxfp4_decode (layer 2, c2, top-512) | T 1128-1692 | 143.7 dB (40) | 0.587-0.832 ms (incl. harness gather+sort) |
- Reference facts found on the way: aiter's MX-fp8 activation quant uses shared exponent ceil(log2(amax/448)) (100% byte
  match; floor(log2 amax)-8 gives 84.6%); vLLM replaces MXFP8 linear weights by their (16,16) preshuffled copy in place;
  the indexer K page layout is documented in aiter's k_norm_rope_mxfp4_cache docstring.
- Editable surface: each campaign checkout has a copy of the image's aiter/ops/flydsl (+ the indexer's Triton/Gluon
  files); the entry imports them from the checkout (verified: a deliberate edit in the copy dropped MoE SNR to 25 dB).
- Campaigns (Forge, Hyperloom AKLR @7d51b4af, AKLR KB main @766a200e, 8 h each) on openai n02-21 job 36943 (main's, lent):
  GPU0 MoE from 04:03Z (anchor 0.7023 ms), GPU1 GEMM from 04:13Z (Forge per-case times ~9 us above the workset's own),
  GPU2 indexer from 04:20Z (anchor 0.6914 ms).
- 05:07Z campaign 4 `sparse_mla_fp8_decode` (step-D reserve, ~4.3%) on GPU3, 8 h: aiter sparse_mla_fwd (fp8 caches, fp8
  dots, sink, inverse RoPE + MXFP8 out), cases c2 x T1128-1692 + c1/c0 @T1338 from capture cap3; KV pool = compacted
  random-valid fp8 of the referenced pages. Correctness in the MXFP8 code domain: production 20.6-24.6 dB (29.1 dB
  dequantized), gate 18 dB. Graph baseline 0.046-0.118 ms (= tool2 per call at T1338). Builders `build/sparse_mla/`,
  `build/make_ws_sparse_mla.py`.
### Step E update 2026-11-26 06:05Z
- mHC round-4 overlay for main's A/B: `scripts/kf/decode_top4/build/mhc_overlay/build_md_overlay.py` (stock module +
  the MXFP8 final's performance patches; its harness-format packed stores dropped). ws4: 1.18-1.25x per call, pass. In
  vLLM tool 3 at shape A: no change - shape A's T=1344 dispatches mid2048, the fork covers mid256/mid384 only (N14).
  bf16_d (same variant limit) not built.
- 4th campaign sparse_mla_fp8_decode (step-D reserve, ~4.3%) on GPU 3 from 05:07Z; workset built from a second capture
  (cap3, sparse_mla_fwd at layers 0/3/21); MXFP8-code-domain SNR 20.6-24.6 dB vs torch ref (29 dB dequantized), gate 18.
- aiter's mxscale bpreshuffle tuner (--mxscale_table, 9 N/K x 5 M, 1x32) running on GPU 5 -> tuned CSV as a second GEMM
  baseline (every decode mxfp8 GEMM shape is untuned on gfx950 in the image).
### Step E update 2026-11-26 06:40Z
- GEMM evaluation table (10 vLLM MXFP8 ops x 5 T, per-case GPU kernel + graph time; backend switches with M):
  `results/decode_top4/gemm_full_dispatch.md`. mHC T-range trap: notes N14. Forge KEEP-threshold trap: notes N15.
- Forge (scores, not yet independently re-measured): MoE KEEP 1.016x at iter 7 (6 earlier candidates 0.96-0.99x);
  GEMM 1.008x (candidates at 1.019-1.028x reverted below Forge's noise keep bar ~1.04x); indexer none (0.77-1.004x);
  sparse MLA restarted fresh 06:17Z with --snr-threshold 18 after a void first run (05:07-06:15Z, every candidate
  REVERT_VALIDATION against Forge's default 30 dB; N15). aiter mxscale tuner on GPU 5 still running (no CSV yet).
### Step E update 2026-11-26 07:45Z (independent re-measures; logs `results/decode_top4/remeasure_20261126/`)
Stock and candidate in the same session/GPU with the workset's own scripts (`scripts/kf/decode_top4/n02_remeasure.sh`):
| op | Forge KEEP (Forge score) | re-measure (graph replay) | verdict |
|---|---|---|---|
| indexer top-k | b185abe (1.070x) | 1.040-1.079x per T, sum 1.062x; pass 143.6 dB | confirmed -> overlay |
| MoE experts | 1e4cda0 (1.016x) | T1128-1530 0.99-1.00x, T1692 1.19x; sum 1.033x | T1692 only, not shipped |
| MXFP8 GEMMs | ab3d43e (1.046x on 8 cases) | 50 cases (10 ops x 5 T): sum 1.008x, per case 0.92-1.19x | mixed, not shipped |
Indexer overlay: `overlays/indexer_topk_b185abe__radix_topk_one_block.py` (sha256 bc7f61e4...6b20) over
aiter/ops/flydsl/kernels/topk/radix_topk_one_block.py (stock sha256 37360c50...2806); handed to main for one combined
tool-3 A/B. Forge's MoE/GEMM scores come from a Forge-prepared driver (prepass commit), not the workset scripts.
Sparse-MLA first run void (Forge default --snr-threshold 30 vs workset gate 18; notes N15). User 11-26: campaign target
>= 2x on every case, now in all four briefs for the next fresh round (no live steering parameter in Forge).
### Step E update 2026-11-26 08:45Z (second wave of re-measures; logs `results/decode_top4/remeasure_20261126/`)
| op | Forge KEEP (Forge score) | independent re-measure (graph replay, stock vs cand same GPU) | status |
|---|---|---|---|
| indexer | de75215 (1.167x) | 1.171-1.189x at all 5 T, sum 1.180x; pass 143.6 dB | overlay `overlays/indexer_de75215/` (3 files) |
| sparse MLA | cf7a767 (1.109x) | 1.099-1.124x (T1692 capture defect excluded); output identical to stock (code + dequant domain) | overlay `overlays/sparse_mla_cf7a767/` (2 files) |
| MoE | 488c3ad (1.042x) | 1.007-1.025x at T<=1530, 1.202x at T1692 | optional overlay `overlays/moe_488c3ad/` |
| GEMM | 910ebbc (1.084x) | 50 cases: sum 1.022x, per case 0.976-1.108x | held until campaign end |
Overlay files mirror their target path under /usr/local/lib/python3.12/dist-packages/; main runs a combined tool-3 A/B/C
(stock / indexer+sparse MLA / + MoE) on n02-21 GPUs 6,7. Forge-prepass finding: Forge replaced the workset's protected
driver with its own in the MoE and GEMM checkouts, so their Forge scores are not the workset's measurement (ledger
finding kf-forge-prepass-driver-20261126). aiter mxscale tuner: first run (45 shapes) aborted on per-task timeouts,
rerun on wq_b / wo_b / wqkv_a x 5 M.

### Step E update 2026-11-26 09:40Z
- sparse_mla Forge iter 8 dc440814 (Forge 1.201x). Independent re-measure on GPU 4
  (`results/decode_top4/remeasure_20261126/rm_smla2.log`):
  - graph ratio vs stock per case: C2 T1128 1.128, T1338 1.171, T1368 1.166, T1530 1.161; C1 1.132; C0 1.291
  - sum over these cases 1.180x; the T1692 case (1.453) is the known capture defect, excluded
  - correctness 20.6 dB, output identical to stock (smla_check: dequant / scale / data domain unchanged)
- dc440814 changes 3 aiter files: gluon `sparse_mla.py` a237ae28, `sparse_mla_fp8.py` db42bc18, and host
  `attention/sparse_mla.py` be1bf700 (passes an `OUT_W4` flag; must be mounted with the kernel files).
- Overlay `overlays/sparse_mla_dc44081` handed to main; supersedes cf7a767 for the next A/B (cf7a767 left unchanged
  while main's A/B/C runs).
- Campaign Forge bests at 09:40Z: MoE 1.042 (10 results), GEMM 1.084 (16), indexer 1.167 (12), sparse_mla 1.201 (8).
- mxscale tuner, 2 rows (`results/decode_top4/mxscale_top3_tuned_partial.csv`): M1338 wq_b 76.7 us (same kernel as the
  heuristic), wo_b 72.5 us vs 73 us in the workset; no gain so far.
- 09:46Z: indexer Forge iter 13 656b7f4 (Forge 1.199x) re-measured: graph 1.197-1.225x per case, sum 1.208x (de75215: 1.180x),
  pass 143.6 dB. Overlay `overlays/indexer_656b7f4` (radix_topk_one_block.py 3cdc117d = same as de75215, gluon
  pa_mqa_logits_mxfp4.py 3d98633a, host attention/pa_mqa_logits_mxfp4.py 7bec7de1); supersedes indexer_de75215.
- 09:50Z: main's tool-3 A/B/C (shape A, 4 interleaved rounds; main's README results_20261126_overlays_abc): B = indexer
  de75215 + sparse_mla cf7a767 gives -1.10% decode step p50 vs stock (4/4 rounds; profile pa_mqa_logits -0.22,
  radix_topk -0.41, sparse_mla -0.21 ms/step); C (+ MoE 488c3ad) no resolvable gain, MoE 488c3ad dropped. Next A/B:
  stock vs indexer_656b7f4 + sparse_mla_dc44081.
- 10:47Z: mxscale tuner run 2 finished (`results/decode_top4/mxscale_top3_tuned.csv`, 15 rows). No tuned time is below the
  in-model per-call time from ws_gemm_full (e.g. wq_b M1338 76.7 us GEMM-only vs 73.7 us incl. quant). No A/B arm.
- 11:17Z: main's tool-3 A/B2 (results_20261126_overlays_ab2, 4 alternating rounds, all engagement gates pass):
  B2 = indexer_656b7f4 + sparse_mla_dc44081 gives -1.01 % step p50 vs stock (faster in 4/4 rounds, ranges do not
  overlap). Kernel time per step: pa_mqa_logits -0.25, radix_topk -0.41, sparse_mla -0.46 ms (sum -1.12 ms vs a
  step delta of -1.05 ms). B (de75215 + cf7a767, other session) was -1.10 %; the sessions were not interleaved.
- 12:07Z: Forge round 1 ended (rc=0) for MoE (final 488c3ad), GEMM (181d43b; 1.006x on the 50 production cases) and
  indexer. Indexer final 4707282 re-measured 1.244-1.277x per case, sum 1.258x, pass 143.6 dB; overlay
  `overlays/indexer_4707282` (3 files) handed to main. sparse_mla d9cc81d re-measured +3-4% per case over dc44081
  (campaign still running; final hand-off after its end).

### Step E, Forge round 2 (2026-11-26 12:27Z, main's OK at ~12:25Z)
- n02-21 (job 36943, lent by main, nothing released) GPUs 0-2, staggered fresh starts, until ~18:20Z; GPUs 6,7 stay main's.
  - GPU0 `moe_experts_a8w4_decode` from stock, 5.5 h, `--snr-threshold 40`.
  - GPU1 `mxfp8_gemm_wq_b_decode`: new workset `ws_gemm_wq_b` = attn.wq_b x all five shape-A T (built by
    `make_ws_gemm.py OUT --family 1` + e2e-flow `forge_export.py`; data = the ws_gemm_full capture). Reason: round 1's
    8-case GEMM mix kept candidates that lost on other M of the same op (181d43b: 1.106x on 8 cases, 1.006x on 50).
    5.4 h, `--snr-threshold 45`. wo_b family (`ws_gemm_wo_b`, prepped 12:35Z) follows on GPU3 after the sparse MLA campaign ends (main OK).
  - GPU2 `indexer_topk_mxfp4_decode` from stock, 5.2 h, `--snr-threshold 40`.
- All briefs carry the user's goal (>=2x on every case, structural changes; say the floor arithmetic if 2x is impossible).
- Round-1 run dirs moved (mv, no delete) to `/data/yihou/dsv41_kf_20261120/forge/runs_r1/`.
- 12:44Z: round 2 MoE baseline 0.7405 ms (round 1 anchor 0.7023): Forge's task preparation rewrote the protected
  driver again on its 2nd attempt (attempt 1 rejected for creating protected files), as in round 1 (notes N13). Forge
  scores stay search scores; hand-offs use the independent re-measure. GEMM wq_b started on GPU1 at ~12:36Z.
- 13:07Z: sparse MLA campaign ended (rc=0). Final aa2a608 re-measured: valid cases 1.190-1.356x (C2 1.195/1.201/1.203/1.212,
  C1 1.190, C0 1.356), output identical to stock (smla_check). Overlay `overlays/sparse_mla_aa2a608` (gluon sparse_mla.py
  df10bb60, sparse_mla_fp8.py 2fcfde5a, host attention/sparse_mla.py 2ee4344b) handed to main for A/B3 with
  indexer_4707282. GPU3 now runs the round-2 wo_b GEMM family campaign.
- 13:15Z: round 2 MoE and indexer are NOT from stock in effect: Forge's knowledge-base warm-start applied the round-1
  experience, so iteration 1 starts at best 1.040 (MoE) / 1.256 (indexer) and continues from the round-1 bests (main
  agreed to keep them). The GEMM wq_b / wo_b family campaigns are new operator ids and start at 1.0. GPU3 runs wo_b
  (`ws_gemm_wo_b`) since ~13:05Z. Main's A/B3 (stock vs indexer_4707282 + sparse_mla_aa2a608) runs on ROCR 6,7.
- 13:45Z: round 2 GEMM wq_b first KEEP 0bec39d re-measured 1.04-1.10x at T1128-1530, 0.999x at T1692 (sum 1.046x); held, campaign continues.
- 14:19Z: first GEMM wins that hold on every T (per-family worksets). wq_b da32733: 1.05-1.18x on its 5 T (sum 1.119x); on
  the 50 production cases no regression beyond engram T1692 0.976 and side gains on shexp_w2 / w13; diff = 2 aiter files
  (mxscale_preshuffle) -> overlay `overlays/gemm_wq_b_da32733` offered to main. wo_b dcf0447: 1.05-1.16x on its 5 T but
  engram 0.93-0.97x on all T in the 50-case check (8-wave kernel edit) -> held.
- 14:24Z: indexer round 2 6a094d3 re-measured 1.275-1.295x per T (sum 1.282x vs 4707282 1.258x); held for the campaign final.
- 14:44Z: indexer round 2 12a5f06 re-measured 1.284-1.306x per T (sum 1.298x); held for the final.
- 14:55Z (read from main's results_20261126_overlays_ab3/README.md): A/B3 = indexer_4707282 + sparse_mla_aa2a608 gives
  -1.16 % step p50 vs stock (4 alternating rounds, faster every round, ranges do not overlap; all hash/cache/kernel-name
  gates pass). Kernel time: pa_mqa_logits -0.22, radix_topk -0.49, sparse_mla -0.59 ms/step (sum -1.29 ms; step -1.21 ms).
- 15:00Z: main's verdict: both overlays kept (tool-3 whole-step, -1.16 % step p50). Ledger e2e_accepted.
- 15:04Z: MoE round 2 146ab8e re-measured 1.025-1.044x at T1128-1530, 1.202x at T1692 (round 1 488c3ad 1.007-1.025x); reported to main, held.
- 15:18Z: GEMM wq_b round 2 455a08e: 1.09-1.21x on wq_b (sum 1.156x) but 50-case check shows wo_b T1128-1368 0.965-0.975x and wo_a T1338 0.953x (one run each); held for the finals.
- 15:34Z: MoE 73e87a5 re-measured 1.027-1.045x at T1128-1530 (= 146ab8e), 1.257x at T1692; held.
- 16:17Z: indexer round 2 0445826 re-measured 1.277-1.316x (sum 1.303x), 5 aiter files (adds topk_per_row_decode.py and host topk_per_row.py) -> overlay `overlays/indexer_0445826` sent for main's A/B5. GEMM wo_b round-2 best still regresses engram (0.94-0.96x) -> held.
- 16:18Z: main's A/B4: + wq_b da32733 gave -0.19 % step p50 (faster in 4/6 rounds). A/B5 (kept pair vs aa2a608 + indexer_0445826 + wq_b_da32733, 6 rounds) runs until ~18:40Z.
- 16:21Z: WHY wq_b da32733 was null in-model (first-hand): per-kernel profile of the GEMM kernel at S1 T1338 —
  stock 66.8 us with one weight copy, 73.1-74.6 us with 4-8 rotated copies; da32733 58.0 us with one copy, 75.0 us with 8.
  Main's in-model times are 73.7 (stock) / 74.4 (da32733) us, i.e. the cold regime. The GEMM worksets replay one 42 MB
  weight set and so time a cache-warm kernel; the measured 1.12x exists only there. Script
  `scripts/kf/decode_top4/debug/ws_kernel_profile.py` (--rotate N). Lesson for GEMM worksets: rotate >= 4 weight copies
  (or flush) in the timed loop; re-check any GEMM candidate cold before hand-off.
- 16:25Z: MoE round 2 336195d re-measured 1.08-1.10x at T1128-1530, 1.25x at T1692 (sum 1.127x); overlay `overlays/moe_336195d` (4 aiter files) + stage-1 kernel t64x256x256 (needs aiter's tuned MoE config row for in-model selection).
- 16:40Z: cold-weights checks (`debug/ws_kernel_profile.py --rotate`): wq_b 455a08e keeps only 1.03-1.05x cold. wo_b 67d82c2
  keeps 1.16x (T1338) / 1.08x (T1530) cold (wo_b moves from bmm_a8w8_mxscale to the edited 8-wave kernel), but the same
  edit makes the engram GEMM ~4% slower cold (2 calls/step). Net by arithmetic ~-0.4 ms/step (not measured in-model).
  Overlay `overlays/gemm_wo_b_67d82c2` (7 aiter files) packed for the next node's A/B.
- 17:27Z: indexer round-2 FINAL f50972b re-measured 1.329-1.344x per T (sum 1.337x; 0445826 in A/B5 was 1.303x), pass 143.6 dB; overlay `overlays/indexer_f50972b` (5 files) packed for the next node.
- 17:38Z: MoE round 2 38b7969 re-measured 1.08-1.12x at T1128-1530, 1.29x at T1692 (sum 1.143x); overlay `overlays/moe_38b7969` (+ stage-1 t64x256x256 config row) supersedes 336195d.

### Step E round 2 — final packup (2026-11-26 18:40Z, n02-21 job 36943 ends ~19:00Z)
All four round-2 campaigns ended rc=0. Independent re-measures (graph replay vs stock, same session) decide; Forge scores
are search scores. Overlays under `overlays/` mirror target paths under dist-packages.

| op | final | Forge | independent re-measure | status |
|---|---|---|---|---|
| indexer | f50972b | 1.342 | 1.329-1.344x per T (sum 1.337x), 143.6 dB | `overlays/indexer_f50972b` (5 files) -> next node A/B. 0445826 (1.303x) in main's A/B5; kept pair = 4707282 + sparse_mla_aa2a608 (-1.16 % step) |
| MoE | 38b7969 | 1.131 | 1.08-1.12x T1128-1530, 1.29x T1692 (sum 1.143x), 48.8 dB | `overlays/moe_38b7969` (4 files) + stage-1 t64x256x256 tuned-config row -> next node A/B |
| GEMM wo_b | 67d82c2 | 1.147 (warm) | cold 1.16x T1338 / 1.08x T1530; engram +4 % cold | `overlays/gemm_wo_b_67d82c2` (7 files), net ~-0.4 ms/step by arithmetic -> next node A/B |
| GEMM wq_b | 65d5a8f | 1.212 (warm) | cold 1.03x T1338 / 0.96x T1530 | no hand-off; da32733 in A/B4 = -0.19 % (not resolved, not kept) |

Key lesson (ledger finding kf-gemm-workset-cache-warm-20261126): the GEMM worksets replay one weight copy and time a
cache-warm kernel; rotate >= 4 weight copies (debug/ws_kernel_profile.py --rotate) before trusting a GEMM gain.
Forge state: `forge_bundles/*.bundle` (git bundles of every round-1/2 engine checkout, verified) + `*.forge_tail.log`.
Re-measure logs: `results/decode_top4/remeasure_20261126/` (41 files). Node data (captures 43 GB under
/data/yihou/dsv41_kf_20261120/work) stays on n02-21; worksets are rebuildable from the capture scripts.
- (read from main's results_20261126_overlays_ab5/README.md) A/B5 = kept pair (indexer_4707282 + sparse_mla_aa2a608) vs
  sparse_mla_aa2a608 + indexer_0445826, 6 rounds: step p50 +0.04 % (t = 0.39), no difference resolved. Kernel time:
  radix_topk -0.08 ms/step (k512 -0.11, k2048 +0.03), pa_mqa_logits +0.008. The workset gap 1.303x vs 1.258x did not
  carry to the step; f50972b (1.337x) is the next indexer candidate, with the same caveat.

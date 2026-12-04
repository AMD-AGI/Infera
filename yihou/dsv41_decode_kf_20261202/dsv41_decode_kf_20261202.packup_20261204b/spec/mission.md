# Mission: DSv4.1-Flash decode kernel optimisation at medium concurrency (SGLang PD, MI355X) -> AKLR submission

Re-read every 20 min (cron). User request 2026-12-02 (verbatim intent, translated):

## FIRST PRINCIPLE (user 2026-12-02 ~09:40Z)
- Scope = DECODE TPOT in the PD-disaggregated deployment only. Kernels/overlays go on the D engine only; P, TTFT, router,
  throughput are out of scope except as context. Do nothing unrelated to D-side decode TPOT.

- Machines are scarce: plan GPU time; no low-priority e2e runs. E2E only for (a) the one calibprof D profile, (b) final
  validation of integrated kernels. Everything else offline (tool3/tool2/worksets).
- E2E D profiling MUST use jiejing's calibrated rocprofiler-sdk fork (jiejingzhangamd/rocm-systems; KB task
  calibprof_server_profile).

- TARGET (user 2026-12-03): decode step -30%+ (adjusted from -33%/interactivity +50%); KF on 5 ops: dense FP8 GEMM, sparse MLA,
  mHC boundary chain, routed MoE, DSA indexer. Collectives: research workflow first (ideas for MI355X).

- Machine time counts against a monthly quota (user 12-03): hold the minimum number of nodes, release as soon as a node's
  real work ends, no idle holding; plan GPU work before requesting.

- Collectives line DEFERRED (user 12-03 ~12:10Z): note only; revisit after the Forge work stops. Ideas in
  research/collectives/IDEAS.md.

- Forge KEEPs/results must be synced to crusoe NFS continuously (every 10 min / each KEEP), never only on node-local disk
  (user 12-03).

## Goal
- Workload: "medium concurrency". Optimise DECODE-side core kernels to cut decode TPOT and raise interactivity by >= 50%.
  Final KPI: submission to AKLR (AMD-AGI/AKLR), reported upward.
- Baseline (fixed): SGLang 1.0 nightly native image, conc=320 (run v226nq: 187,900 tok/s/GPU, ITL/TPOT p50 9.8 ms, D TP4 DPA4 EP4,
  DSPARK block 5, accept len ~3.51). Distributions: ../dsv41_sglang_pd_20261127/research/nightly_why/ttft_tput/dist_out.md.

## Leverage
1. Batch size per D rank < 40, two bins: 20-40 and 0-20. Tune workgroups/waves so every CU on every XCD works (occupancy),
   and HBM aggregate access improves.
2. ISL/OSL bins likewise (two bins as data suggests), capped at P90: forge only below P90; above P90 route to the original kernel.
   Determine which ops' shapes depend on ISL/OSL.
3. AKLR has a native dispatch methodology and a kernel-forge knowledge base.

## Order of work
1. Understand, research, analyse, plan.
2. With the two in-process SGLang tools (tool2 per-op, tool3 spec step) per dist_out.md: bench + profiling, plus the e2e deployment
   profile (re-run e2e if needed). Select top-4 hot ops + fusable ops; cross-validate the three tools (ops AND shapes).
3. Tune GEMM configs; compare before/after.
4. Per-op worksets; aklr kernel forge skill + agent_sys precedents; parallel KF for the top-4 (crusoe: fill the other 3 GPUs with
   the gpu-burn skill to avoid reclaim). Target 2x per op inside the shape range.
5. Plug back in; e2e validation.

## MUST (always)
- Use agent_sys skills / KB actively. Re-inject this mission every 20 min.
- Agent team: leader polls teammates every 20 min; first sighting of a problem = record only; intervene if unresolved next poll.
  During bench/serving runs one watchdog teammate checks service + bench every 10 min.
- Follow the user-level CLAUDE.md strictly; changes need an interactive question to the user.
- Research -> plan -> sub-workspace (all temp experiments inside) -> CLAUDE.md (back up old) -> work.
- Docker containers, not host. Use LSP + serena. Never delete a file whose path lacks "yihou". English in files, Chinese to the user.
- CUDA graph capture can take ~30 min; watch the build dir for progress. Use existing debug skills.
- After each test round clean disk garbage; create files under yihou subdirs (e.g. /shared_nfs/yihou), never in HOME.

## Log (append, newest last)
- 2026-12-02 ~09:00Z: phase started; research (KB prior work, AKLR, op shapes) in progress.
- 2026-12-02 ~09:30Z: user: (1) in parallel, request one more node and measure existing AKLR assets e2e (speedup) -> teammate aklr-e2e
  (aklr_e2e/); (2) AKLR submission later, only keep it feasible in principle; focus on performance. AKLR research done
  (research/aklr_report.md: exact-size dispatch, DSv4 routes gated to sglang 0.5.23, MoE route declines EP).
- 2026-12-02 ~09:50Z: research done (research/decode_op_shapes.md: verify 6B rows, draft 5B; only DSA indexer depends on L).
  PLAN.md written; root CLAUDE.md rewritten (backup CLAUDE.sglpd-parity.20261202-0820.md.bak). Teammate "measure" launched
  (port tool2/tool3 to nightly, e2e profile c320, grid B{8..40} x L{32k,128k,300k} -> measure/HOT_OPS.md).
- 2026-12-02 09:31Z: aklr-e2e n633ak (existing AKLR assets, 3 portable routes) c320 = 187,894.8 tok/s/GPU, TPOT p50 9.95 ms
  (cross-node v226nq 187,917.9 / 9.80); same-node baseline n633ab running. n06-33 goes to measure afterwards (openai queue stuck).
- 2026-12-02 ~09:45Z: user: stop the same-node AKLR baseline n633ab; prioritise the main project. n06-33 handed to measure.
- 2026-12-02 09:57Z: aklr-e2e done (aklr_e2e/RESULT.md): existing AKLR assets on D give TPOT p50 9.95 vs 9.98 ms same node (no measurable gain). n06-33 released by aklr-e2e (handover failed); measure waits on openai 37267 / crusoe 377338.
- 2026-12-02 10:00Z [FH] correction: baseline D accept len 3.51 is SIMULATED (s3_pd_lib8.sh:107 SGLANG_SIMULATE_ACC_LEN=3.51, match-expected), not measured -> TPOT is proportional to D step time; interactivity +50% == step time -33%. Keep the same env in every A/B.
- 2026-12-02 ~10:10Z: user: stop bringing up AKLR; it is unrelated to current work (no gain measured). Baseline = nightly native image, period. AKLR returns only at the final submission step. aklr-e2e track closed.
- 2026-12-02 11:35Z: user: stop polling while waiting for nodes; the pool will notify on grant. 20-min cron paused (re-create when work resumes).
- 2026-12-02 ~11:45Z: user: nodes unavailable short-term; push no-GPU items. Workflow wf_702fbb14-f1a: GEMM tune list, per-op roofline, workset template (+ adversarial reviews, PREP_SUMMARY.md) -> prep/.
- 2026-12-02 13:10Z: prep workflow done (prep/PREP_SUMMARY.md: step floor realistic 18.7-19.2 ms @B32 vs 33.3 measured; MoE weight-bound ~9.5 ms cannot 2x; top-4@2x alone likely < -33%, ~14.6 ms unattributed). Node granted: crusoe v3-200 job 377723 (burst-p2, to 20:52Z) -> measure. 20-min cron resumed.
- 2026-12-02 14:47Z: [FH] crusoe v3-200 e2e v200mp c320 = 187,697.8 tok/s/GPU, ITL p50 9.85 ms (repro of v226nq); D profile missed -> rerun with auto trigger. tool3 KV-capacity bug fixed (hybrid-SWA available_size), revalidating.
- 2026-12-02 ~15:00Z: user: e2e profiling must use jiejing's calibrated rocprofiler fork; machines scarce - no low-priority e2e. v200m2 (torch-profiler rerun) stopped; plan: fork build + tool3 retry on v3-200, then ONE calibprof e2e on D.
- 2026-12-02 ~15:05Z: user (agreed with their lead): gpu-burn on otherwise-idle GPUs of held crusoe nodes is APPROVED as a short-term workaround (pool manager informed).
- 2026-12-02 15:12Z: v200m2 stopped; tool3 t3s4 on GPU0-3, burn 4-6, GPU7 for calibprof smoke. Fork branch diag/rocm72-capture-node-map-v35 @ ae7c95f4 (superset of ROCm10-validated 8bc27cb0; image ROCm 10.0.0 TheRock). ETA build 15:40, smoke 15:50, calib e2e 16:00-16:50, table ~17:00.
- 2026-12-02 ~15:15Z: user: gpu-burn uses CPU - burn at most the last two idle GPUs (6,7); last three only if the pool manager says util is insufficient.
- 2026-12-02 15:32Z [FH]: tool3 ported to nightly and parity-checked: B=32/rank L=128k step ~35.7 ms vs D log 34.6 ms (~3%). Grid next; calibprof build in progress.
- 2026-12-02 15:38Z: calibprof fork ae7c95f4 built; smoke on GPU7 window PASS (G1-G5, causality 0/170), capture PASS (ROCm10 wheels: fork SDK bind-mounted ro over wheel SDK, ROCPROFILER_REGISTER_LIBRARY unset). tool3 grid 3/15, ETA 16:00; calib e2e after, table ~17:00.
- 2026-12-02 16:00Z: tool3 grid 15/15 rc=0 (B 8-40 x L 32k/128k/300k). Calibprof e2e v200cp launched 15:59:52 (8 GPUs; window at scored min>=3, D running>=20 all ranks).
- 2026-12-02 16:33Z: calib e2e v200cp failed (hook not loaded in SGLang 1.0 rank processes: reduced child env; trigger dir root-owned). Relaunch after .pth hook fix with a pre-client gate.
- 2026-12-02 17:20Z [FH]: HOT_OPS.md v1 (calib e2e + tool3): step GPU-bound (~99% busy). Top-4: MoE experts 34-36%, collectives 17-20%, dense FP8 GEMM 13%, sparse MLA 8% (mHC 6%). Only indexer depends on L. tool2 cross-check pending.
- 2026-12-02 17:45Z: step 2 done (HOT_OPS.md: calib e2e + tool3 + tool2@ISL4k cross-checked; disagreement: MoE at B8 tool2 11.05 vs tool3 7.94 ms = balanced vs model routing). Step 3 GEMM retune started on v3-200 (offline A/B with tool3, no e2e).
- 2026-12-02 18:35Z [FH]: step 3 GEMM retune: no step win (tool3 A/B B8..B32 -0.05..-0.47%, B40 +1.0%); shipped tiles within 1.00-1.09x of reduced-space best -> dense FP8 GEMMs go to KF; only draft wq_a gained 1.46-2.34x (<0.1% of step). Shape export running; v3-200 extension requested (+10 h).
- 2026-12-02 19:10Z: step 2-3 artefacts checkpointed (measure/, NFS /shared_nfs/yihou/dsv41_decode_kf/node_v3200_final); v3-200 cleaned; pool asked to cut job 377723 and refile a burst-p2 request for the KF step. Awaiting user decision on KF scope / collectives / target.
- 2026-12-02 19:15Z: v3-200 job 377723 cut (early release, cleaned). New request r-1203030649-d20f (crusoe burst-p2 x1, to 12:30 CST) queued as Spur 378278 for the KF step. No nodes held.
- 2026-12-02 ~20:55Z: node granted for KF: crusoe v3-200 Spur job 378285 (r-1203030649-d20f, to 04:30Z). User decision on scope still pending -> started the uncontested ops: teammate 'forge' builds worksets + parallel KF for dense FP8 GEMMs (GPU0), sparse MLA (GPU1), mHC boundary fusion (GPU2); MoE excluded (bandwidth floor); collectives not KF (awaiting user).
- 2026-12-02 21:30Z: v3-200 (job 378285) released unused (KF setup not ready in 40 min). No nodes held. forge preparing a launch-ready KF kit; node re-request when ready.
- 2026-12-02 22:12Z: forge stopped (silent ~75 min); forge2 builds a launch-ready KF kit CPU-side (forge/kit/). No nodes held.
- 2026-12-03 00:10Z: forge2 still stalled (no change since 22:25Z); waiting for the user (permission prompt check + pending decisions). No nodes held. 20-min cron paused.
- 2026-12-03 03:46Z: forge2 alive again: 3 worksets rebuilt + CPU-tested (tests/test_kit_cpu.py 0 failures, 21 buckets x 2 bins); writing node scripts + CHECKLIST. KB option A by default.
- 2026-12-03 04:00Z: forge2 kit node scripts done + dry-run tested (finding: Hyperloom --gpu N pins HIP_VISIBLE_DEVICES=N for children -> possible cause of N10). Node requested: crusoe burst-p2 r-1203115620-1c4f (10 h).
- 2026-12-03 ~04:20Z: KF kit READY (forge/kit, CHECKLIST.md; one command launch_all.sh <job>, MAX_HOURS=8, KB option A). Waiting for node r-1203115620-1c4f.
- 2026-12-03 ~04:25Z: user asked 8 questions (MoE/topk/indexer not chosen, 3 vs 4 ops, bottleneck table, decisions, why Hyperloom) and asked an openai node in parallel -> r-1203115939-2684 (first of crusoe/openai wins).
- 2026-12-03 ~04:40Z: user: (a) 5 ops incl. MoE + indexer; (b) workflow on collective-comm optimisation ideas (ATOM/vLLM/SGLang/InferenceX PRs, NV B300 quant, GLM-5.2/Kimi-K3); (c) target -30%+; (d) asked what KB option A vs B means.
- 2026-12-03 ~04:30Z: pool filed 2 more crusoe KF requests per user (oai r-1203122342-f542, agentx r-1203122342-34d1) besides burst-p2 r-1203115620-1c4f + openai r-1203115939-2684. Plan: keep first TWO grants (node1: GEMM/smla/mHC + remeasure; node2: capture + MoE/indexer), release the rest.
- 2026-12-03 05:26Z: node 1 granted: crusoe v3-233 Spur job 379261 (r-1203122342-f542, oai) -> forge2 launches the 5-op KF kit (MAX_HOURS=8, KB A).
- 2026-12-03 05:33Z: node 2 granted: crusoe v3-121 Spur job 379260 (r-1203122342-34d1, agentx; nightly image present). Split: v3-121 = capture (GPU0-3) -> MoE (4) + indexer (5) + remeasure (6); v3-233 = GEMM/smla/mHC (0-2) + remeasure (3). Other 2 requests released by the pool.
- 2026-12-03 05:45Z: v3-121 capture started 05:40:54Z (393 AgentX texts); v3-233 smla campaign started 05:42:24Z (anchor PASS 1.02); GEMM (M bin 0.83) and mHC (0.82-0.88) anchors FAIL (workset faster than tool2 per-op) -> 10-min kernel-level check vs calib per-kernel medians, then start.
- 2026-12-03 06:15Z: user: one node is enough -> after the v3-121 capture finishes and is copied to NFS, release v3-121 (r-1203122342-34d1); MoE GPU4 + indexer GPU5 move to v3-233.
- 2026-12-03 06:57Z [FH, capture]: real AgentX text routing touches ~40-55% of uniform-routing local experts (B40: 44 vs 96) -> MoE BW-floor claim withdrawn pending check; MoE campaign started on v3-233 GPU4 06:55Z with captured routing (21 cases) + uniform anchor set. Indexer chains compacted (12 GB -> 0.38 GB) to NFS.
- 2026-12-03 07:15Z: capture DONE 07:00Z (440 routing files, 63 compacted indexer chains 53 GB on NFS kfcap_v3121/); v3-121 cleaned and RELEASED (r-1203122342-34d1). Now one node: v3-233 (GEMM/smla/mHC/MoE + indexer next on GPU5). [FH] MoE incumbent skips untouched experts but reaches only 49-61% of 8 TB/s on real routing (70-78% uniform).
- 2026-12-03 07:18Z: CORRECTION: the 07:08Z MoE bandwidth table + anchor were INVALID (rolled cold copies lost the is_shuffled attr -> copies >=1 ran another kernel variant); MoE v4 restarted 07:12:21Z. Indexer campaign started 07:11Z (27 chains). First re-measures: mHC 1.15x/1.19x, smla 1.09x/1.05x (pack-only).
- 2026-12-03 07:58Z [FH]: MoE v4 anchor PASS (1.00/1.01); corrected table = invalid one within 3% (real routing 49-61% of 8 TB/s, uniform 71-79%). Indexer correctness PASS (27 chains exact replay), perf crashed 07:14 (GPU5 idle ~40 min, forge2 miss), fixed, restarted 07:55Z. Best re-measured: mHC 1.14/1.27x, smla 1.11/1.12x, GEMM 1.03/1.03x (pack-only).
- 2026-12-03 08:41Z: indexer crash missed again (07:56-08:35 idle); fixed (unordered top-k rows), Forge since 08:40Z. Best re-measured: mHC 1.22/1.29x, smla 1.13/1.28x, GEMM 1.03/1.03x; MoE 2 iters 0 keep. forge2 told to run a crash/stall monitor.
- 2026-12-03 08:52Z [FH]: GEMM incumbent efficiency falls with M at fixed weight bytes (wo_b 3.9 TB/s @M6 -> 1.3 TB/s @M240; 31.3 us vs ~4-8 us fp8 compute) -> 2x room is bin M compute/tile path; steered Forge GEMM via forge-say. forge2 crash Monitor running (60 s).
- 2026-12-03 09:50Z: MoE re-measure guard failure repeated (atomic stage-2 non-determinism) -> guard set to sealed gate 30 dB (approved). First valid MoE re-measure 63e9d2a 1.025/1.037x (agrees with Forge 1.019). GEMM steering consumed. Best: mHC 1.26/1.29x, smla 1.18/1.28x, GEMM 1.04/1.05x.
- 2026-12-03 09:53Z: KF plateau: best re-measured mHC 1.26/1.29, smla 1.18/1.28, indexer 1.05/1.10, GEMM 1.04/1.05 (steering: 4 iters all reverted), MoE 1.03/1.04; est. step saving ~3%. Asked user whether to start the collectives line now.
- 10:53Z: KF best re-measured: mHC 1.34/1.38, smla 1.22/1.28, indexer 1.09/1.14, GEMM 1.05/1.08, MoE 1.04/1.06 (all pack-only). smla unstuck.
- 2026-12-03 ~12:12Z: user: (1) after round 1 ends, pack+deliver to NFS, then continue with a 2nd Forge round; (2) give Forge the researched implementations as references; (3) use tool3 for quick offline A/B; (4) focus on ops, collectives deferred.
- 2026-12-03 ~12:20Z: user: offline tool3 test becomes A/B/C: A production (aiter 581579ab), B round-1 best Forge commits, C upstream aiter main drop-in. forge2 prepares C on CPU now; run after the pack on v3-233 (job ends 14:56Z) or first on the round-2 node.
- 2026-12-03 ~12:25Z: user: feed deepseek-ai/DeepSelect (DSA TopK kernels, main e90f113) to the indexer Forge -> at round-2 start; forge2 stages a clone on NFS; add to indexer brief.
- 12:33Z: round-2 briefs ready (research/round2_refs/*_FORGE_BRIEF.md, DeepSelect added to indexer); A/B/C arm C = aiter main 826369e9a.
- 12:50Z: live KEEP sync to NFS running (forge_status_campaigns/live/<op>/). Arm C prepared: aiter main 826369e9a + flydsl 0.5.5 overlay, 10 JIT modules prebuilt, no API break on the gfx950 DSv4 decode path (static); C includes DSv4.1 MXFP8 FlyDSL dense path (#8975), Mega-MHC (#8840), MegaMoEV2 DSv4.1 commits. A/B/C runs 13:40-14:30Z; v3-233 clean by 14:45Z.
- 13:13Z: best re-measured: mHC 1.485/1.488, smla 1.39/1.49, indexer 1.12/1.16, MoE 1.06/1.06, GEMM 1.05/1.09 (pack-only). Wrap-up 13:36Z then A/B/C.
- 13:33Z: [FH] first E2E candidate: mHC bd6b9b8 bin S 1.58x (min 1.375) / M 1.487x. mHC+GEMM campaigns ended (8 h). Arm B = mHC bd6b9b8 + smla 84a287a + GEMM 264bf67. Round-2 job 380625 queued (starts after 379261 ends ~14:53Z).
- 13:52Z: ROUND 1 DONE. Final sealed re-measure: mHC bd6b9b8 1.580/1.487 (E2E-candidate), smla 711a545 1.423/1.490, indexer 894edf9 1.146/1.201, MoE 9b32018 1.065/1.076, GEMM 264bf67 1.052/1.090. Pack on NFS forge_status_campaigns/final_20261203 + workspace forge/final_20261203. A/B/C restarted 13:50 (MR=1024 fix), partial by 14:30Z.
- 14:13Z: [FH] tool3 A/B/C (single runs, L128k): B8 A 21.15 / B (mHC+smla+GEMM) 20.46 (-3.25%) / C aiter main 21.06 (-0.42%); B32 A 33.20 / B 32.25 (-2.87%, smla not engaged at 192 rows). C runs API-clean.
- 14:28Z: [FH] A/B/C final (L128k step p50): B8 A 21.150/B 20.464 (-3.25%)/C 21.061 (-0.42%); B32 33.200/32.221 (-2.95%)/32.991 (-0.63%); B40 37.223/36.076 (-3.08%)/36.960 (-0.71%); B-arm repeat spread ~0.15%. A-vs-C kernel profile moves to round-2 node.
- 14:37Z: v3-233 cleaned (14:34Z); A/B/C final on NFS t3_abc_20261203 (B32 A 33.284 2 runs, B -3.19%, C -0.88%). Asked pool to end 379261 early keeping round-2 job 380625.
- 14:40Z: v3-233 job 379261 cancelled early (clean); round-2 job 380625 pending/eligible on request r-1203122342-f542 (to 12-04 00:10Z). No node held now.
- 14:42Z: ROUND 2 node granted: v3-233 again, Spur job 380625 (to 00:10Z). forge2 launching.
- 15:05Z: round 2 running on job 380625 (status forge_status_consolidated): GEMM/smla/mHC from round-1 best (anchor override as round 1), re-measure GPU3, A-vs-C profile prep on 4-7, MoE/indexer after data stage; sync + brief poster up.
- 15:47Z: round 2: all 5 campaigns started (MoE 15:38, indexer ~15:45); A-vs-C kernel profile arm C invalid (fell back to image aiter) - redo pending; A profile: MoE 35.9%, collective 16.9%, gemm 13.5%, smla 8.2%, mHC 6.4%.
- 16:34Z: [FH] round 2: mHC bfe88b5 cumulative S 1.601x / M 1.510x (both bins >=1.5x -> E2E candidate; min cases 1.40/1.44). GEMM beb5d72 1.060/1.091 (noise). Hung rocprofv3 preflight child killed in indexer (recurring Forge issue).
- 17:10Z: round 2 increments small after ~2 h (mHC +1.1/+1.5%, smla +0.9/0, GEMM +0.5/0); MoE/indexer still iter 1.
- 17:36Z: [FH] round 2: mHC 2c9e395 1.632/1.612 (+3.1/+8.4% over r2 start; min 1.47/1.56), GEMM c211cd8 1.078/1.114, MoE 2e9af7b 1.090/1.070, smla 1.436/1.493. Indexer fix verified (engine 1.8 MB, data symlink), Forge fresh since 17:21.
- 18:13Z: [FH] round 2 best cum.: mHC 8ddff47 1.665/1.626, MoE a2191e2 1.127/1.098, GEMM 1.078 (c211cd8)/1.144 (a98d5cc), smla 1.436/1.493; indexer 0 iters.
- 18:33Z: [FH] round 2 best cum.: mHC 2341a20 1.695/1.672 (min 1.53/1.59), MoE 7bd1e42 1.137/1.125, indexer e07b5bd 1.203/1.295 (first KEEP after fix), smla 50e98d4 1.447/1.492, GEMM 1.078/1.144.
- 19:09Z: smla 7b5c3b4 bin M 1.533x (first >=1.5x, min 1.48); E2E candidates now mHC (both bins) + smla (bin M).
- 19:49Z: round 2 best cum.: mHC 1.704/1.672, smla 1.450/1.533, indexer 1.203/1.295, MoE 1.139/1.126, GEMM 1.096/1.145.
- 20:09Z: round 2 best cum.: mHC d661643 1.721/1.704 (min 1.57/1.61), smla 1.450/1.536, GEMM 2ccd53e 1.110/1.152, MoE 1.139/1.126, indexer 1.203/1.295.
- 20:33Z: [FH] round 2 best cum.: mHC c790892 1.732/1.723 (min 1.61/1.61), smla 1.449/1.536, indexer 6a40c05 1.203/1.301, MoE 8edb015 1.144/1.139, GEMM 812f667 1.113/1.153. Campaigns end ~23:04-23:21Z; end-of-round plan requested (C redo + tool3 A/B of r2 bests + pack + clean by 00:00Z).
- 21:49Z: round 2 best cum.: mHC 0b7b7ff 1.760/1.742, smla 1.450/1.536, indexer 607d64c 1.227/1.322, GEMM 2893918 1.130/1.163, MoE 1.144/1.139. Wrap-up 22:58Z.
- 22:49Z: round 2 best cum. (S/M): mHC 1.781/1.749, smla 1.450/1.536, indexer 1.227/1.322, GEMM 1.143/1.165, MoE 1.151/1.142. Wrap-up starting 22:58Z.
- 23:14Z: ROUND 2 campaigns ended (GEMM/smla/mHC FORGE_EXIT rc=0; MoE/indexer stopped 23:13-14). Final best re-measured cum. vs production: mHC e1e5921 M 1.749 (S-best d472ea3 1.781), smla 7c59eef M 1.536 (S c1ecc27 1.450), indexer 607d64c 1.322/1.227, GEMM 950c607 1.165/1.143, MoE 97b6aa9 1.142/1.151. tool3 A/B (overlay4) + C redo running.
- 23:33Z: [FH] A-vs-C kernel profile redo VALID (C 39 aiter_main imports): only clear kernel change = moe_router_topk vwave (-114 us/step); MoE expert kernels unchanged (MegaMoEV2 NOT reached without sglang changes); no flydsl-only kernel change; total C +0.6% (collectives +263 us, source unknown). Single pair.

## 2026-12-03 23:50Z round-2 closed, v3-233 released
- Node clean (no yihou containers, /mnt/m2m_nobackup/yihou gone); r-1203122342-f542 released.
- tool3 A/B round-2 (A prod vs overlay4 mHC e1e5921 + smla 7c59eef + GEMM 950c607), L128k step p50:
  B8 21.143 -> 20.099 (-4.94%); B32 33.315 -> 31.797 (-4.56%, n=2); B40 37.074 -> 35.329 (-4.71%).
  smla overlay hit counted only at B8 (smla_n48=228); not at B32/B40 in the rank-0 sample. One B32 A repeat rc=137.
- Results: NFS t3_abc_20261203/r2_ab, forge_status_consolidated/ab_table_abr2.md.
- forge2 CLEAN 23:47:20Z. Pack: NFS forge_status_consolidated/final_r2_20261203 (28 MB). smla overlay plan covers rows <= 120 only
  (B8 = 48 rows); B32/B40 ran without smla in the A/B. Left on node (not ours): dsv41_llying_repro, gpu-stress-scratch.

## 2026-12-04 ~01:40Z user decision: integrate all 5 ops into tool3, gate e2e at >=10% step
- upstream aiter main: only the op with a local win (MoE router topk_gating vwave, 317->203 us/step); nothing else.
- Integrate mHC, smla, GEMM, MoE, indexer (+ aiter-main topk) into the in-process tool3 overlay (ab_overlay5) and A/B
  the decode step. If step gain >= 10% -> c320 AgentX e2e. Else stop and report to the user for a decision.
- Node requested: r-1204093707-ceb6 (crusoe oai x1, 8 h). Overlay5 written offline meanwhile.
- 02:50Z overlay5 done (workflow wf_77e4d3a1-037, 9 agents): shims for moe/indexer/smla/mhc/gemm/topk + sitecustomize +
  RUNPLAN + 2 reviews (no blocking defect; lead fixed D1 FlyDSL cache split, D2 isolation scan). topk main built on node,
  smoke exact. Handed to forge2 for smoke + A/B r5 on v3-182. Integrator left logs in /tmp/yihou_ov5_test_ov_*.log and
  /tmp/yihou_gd.diff (outside the workspace; left in place).
- 2026-12-04 ~03:55Z r5 A/B (v3-182, t3n182 native image, L128k OSL256, X = moe,indexer,smla,mhc,gemm,topk), step p50:
  B8 21.245 -> 19.613 (-7.68%); B32 33.387 (n=3) -> 31.475 (n=2) (-5.73%); B40 37.251 -> 35.318 (-5.19%). Below 10% bar.
  LOO B32 shares (1 run each): moe ~0.6%, indexer ~0.7%, smla ~2.1%; mhc/gemm/topk pending.
- User 03:40Z: gain "barely acceptable" -> approved c320 AgentX e2e (X overlay5 on D only vs A native, same node). forge2 preparing.
  User Qs: meaning of A/X, why per-B deltas, hit counts vs architecture (agent deriving expected counts -> HITS_EXPECTED.md).
- r5 final (NFS t3_abc_20261203/v3182_r5): B32 A n=4 33.373, X n=2 31.475 (-5.69%). LOO B32 (ms saved by the op = LOO - X):
  moe 0.189, indexer 0.222, smla 0.708, mhc 0.734, gemm 0.561, topk 0.124 (sum 2.54 > total 1.90: not additive). 
- 04:29Z e2e k5x182 X: all 8 GPUs busy (100/100/21/19/100x4).
- 2026-12-04T04:49:43Z e2e k5x182 X done 04:48Z: TPOT p50 10.02 / p90 10.86 ms, ITL same, TTFT p50 1.08 s, qps 11.61, 1 error. Refs (other nodes, native): v226nq 9.80/10.61, n633ab 9.98/10.89. Same-node A pending; overlay activation in D ranks not yet verified.
- 05:00Z X k5x182 (overlay activation in D NOT proven: topk shim never called, no hit dump): 187,579.8 tok/s/GPU, ITL 10.02/10.86,
  D step bins 1-20 / 21-40 = 23.62 / 35.18 ms (v226nq 23.53 / 34.55). X result treated as INVALID for the overlay question.
  A k5a182 running since 04:53. Next: overlay copy with periodic live hit dump, prove all 6 ops hit in serving, then X2.
- 05:46Z same-node e2e A k5a182 (native): 188,194.2 tok/s/GPU, ITL 9.93/10.77, D step bins 1-20/21-40/41-64 = 23.46/34.93/40.07,
  overall 32.95, accept 3.510. X k5x182 (overlay NOT active): +0.7%/+0.7%/+0.5% step — i.e. node noise between two native runs.
  dbg3 (D-only, argv fixed) running since 05:41.
- ~05:58Z ROOT CAUSE (forge2, first-hand): D container cwd=/sgl-workspace -> sys.path[0]='' makes 'sglang' resolve to the repo
  root /sgl-workspace/sglang as a NAMESPACE package (loader None) -> overlay's top-level 'sglang' hook never fires; submodules
  still resolve via the editable finder. tool3 ran from another cwd, so it worked. Same for A (sglang/__init__.py never runs in D
  in either arm). Fix: ab_overlay5q activates on the first sglang.* submodule when sglang is a namespace. Then D-only check, X2.
- 2026-12-04T06:10:59Z dbg4 (ab_overlay5q, D-only, cwd /sgl-workspace) PASSED: rank dumps show all 6 ops hit in serving (topk 1480, moe_R24..R192, smla_n6..n48, mhc ~3.6k, gemm ~10.5k, indexer). X2 launch ordered; pool deadline 06:16Z (only burn running at 06:08).
- 2026-12-04T06:57:05Z X2 k5q182 (overlay5q ACTIVE on D, verified by dbg4) done: ITL p50 8.68 / p90 10.56 ms (A 9.93/10.77), TTFT p50 1.050, qps 11.832, 1 error. Step bins pending from forge2. Cleanup + release in progress.
- ~07:15Z FINAL e2e (v3-182, c320, same commands; X2 = overlay5q verified active on D only):
  tok/s/GPU X2 192,909 vs A 188,194 (+2.5%); intvty p50 115.27 vs 100.73 (+14.4%); ITL p50 8.68 vs 9.93 ms; TTFT p50 1.050 vs 1.068 s.
  D step median by running bin: 1-20 21.32 vs 23.46 (-9.1%); 21-40 31.06 vs 34.93 (-11.1%); 41-64 39.91 vs 40.07 (-0.4%,
  outside overlay coverage); overall 29.53 vs 32.95 (-10.4%); accept 3.509/3.510. X1 (overlay inactive) = A within ~1%.
  Serving gain > tool3's -5.7..-7.7%: cause UNKNOWN (measure: per-kernel D trace X2 vs A, or tool3 at serving context lengths).
- Node cleaned by forge2 (literal paths), r-1204093707-ceb6 released.

## 2026-12-04 ~08:00Z user: pack up, handoff/task -> KB PR, AKLR, round 3
- Packup dsv41_decode_kf_20261202.packup_20261204 (101 MB, verified, F1-F14 fixed); slim 31 MB committed+pushed 626535bab
  (dev/yihou/dsv41); full copy on NFS packup_backup_20261204; NFS-only large assets pulled to assets_backup_20261204 (2.9 GB, untracked).
- In progress: 5 KB handoffs (wf wye30ciuy -> kb_handoffs_20261204), AKLR/aiter/sglang submission research (wf w29sy8pqc -> research/aklr_submit).
- Round 3 Forge on all 5 ops from round-2 HEADs: forge2 kit_r3/ab_overlay6, MAX_HOURS 10; node r-1204165418-94dd pending.
- AKLR PR not submitted yet; sglang/aiter PR need under research.
- 2026-12-04T09:20:02Z AKLR/aiter/sglang research done: research/aklr_submit/PLAN.md (no op serves via AKLR on 1.0 nightly today; sglang PRs optional; 4 aiter + 4 sglang + K0-K6 AKLR PRs mapped; user questions open). Round-3 node v3-194 job 383145 granted (lease to 20:54Z), forge2 launching.
- ~10:00Z user: (1) AKLR draft PRs first, then adapt to the newest AKLR-supported image and test there; (2) only AKLR PRs unless an
  extra PR is strictly required; (3) one PR per op; (4) open the issue. Done: AMD-AGI/AKLR#509 opened; fork dorado269/AKLR; wf wnqfq2a4s
  ports 5 ops to 0.5.23-image AKLR packages (/var/tmp/yihou/aklr_pr). Disk: /home/yihou hit 100%: assets_backup moved to
  /var/tmp/yihou/dsv41_decode_kf_assets_backup_20261204 (sizes verified) and deleted from home with user OK, nfs_mirror deleted (user OK).
  KB handoff fix truncated files on full disk; restore-from-v0 + atomic writes rerun (wf woiai0we4). Garbage analysis agent running.
- 2026-12-04T10:00:31Z KB: 5 handoffs restored from v0 after the disk-full truncation, fixed, desensitized, sealed, backed up -> promoted -> release PRs dorado269/infera_knowledge #16 (kf-campaign) #17 (bench-tool) #18 (calibprof) #19 (gemm-retune) #20 (worksets; routing.pt not shipped, referenced by sha256).
- 2026-12-04T10:06:19Z AKLR test node requested r-1204180557-e919 (crusoe oai, 10 h) for 0.5.23-image adaptation/validation; teammate aklr-node preparing the node kit (/var/tmp/yihou/aklr_node/kit).
- 2026-12-04T10:34:58Z user: AKLR e2e = exact c320 2P1D AgentX config, only the image differs (aklr-node re-briefed). AKLR draft PRs opened: #510 (mHC), #511 (GEMM); smla/moe/indexer blocked by review (cross-call state; moe ships no kernel; indexer sglang import + scope) -> fix wf wxkzydpgc.
- 2026-12-04T10:40:10Z user-approved deletes done (script /var/tmp/yihou/del_20261204.sh, 9 literal paths, ~2.0 GB; 3 review passes: exist/yihou/under-workspace, no kit_r3/overlay6/live-process refs, second copies verified on NFS or remote git). /home/yihou still 99% (1.5 GB free): something else keeps writing.
- 2026-12-04T11:10:46Z AKLR drafts: #510 mhc, #511 gemm, #512 smla (703629d65), #513 moe (091875f20, FlyDSL kernel shipped, no aiter PR needed), #514 indexer (d37381b04, aiter top-k, 8 layers). All CPU-checked only; GPU validate + c320 e2e on the agentx node (pending).
- 2026-12-04T11:15:02Z user: AKLR test = ONE combined pass (all 5 merged locally, one validate, one c320 A/B all-off vs all-on) + per-op serving proof; per-op runs only on problems; keep it re-runnable for round-3 Forge bests.
- 2026-12-04T13:03:05Z AKLR node v3-218 (job 383368, agentx) granted but docker broken (containerd content store /var/lib/containerd missing: pull + run fail). Nothing changed on node. Asked pool to exclude, release, re-request.
- 2026-12-04T13:32:49Z AKLR node granted: crusoe v3-136 job 383698 (agentx) to 23:03Z; docker OK; aklr-node launching prep + combined pass.
- 14:40Z AKLR on v3-136: native smoke of the c320 PD chain on the 0.5.23 AKLR image SERVES (nax2, fastokens flag removed; final: pip install
  fastokens==0.3.7 via PD_PRE, flag unchanged = forced diff #6). aklr validate (bench, 2 rounds, aklr-node): mhc 1.67-1.98x (one round 8/11
  accuracy), gemm 1.00-1.75x, indexer plain 1.7-6.0x / source 3.4-7.4x / reindex 1.23-1.48x, moe 0.97-1.13x; smla baseline platform_fault
  (kv_cache_layout kwarg) -> fix agent on #512. Next: validate 4-op merge (write-back) then c320 A/B off/on (aklr-node owns the node).
- 2026-12-04T14:45:01Z AKLR c320 A/B relaunched 14:44:28Z (alf2 off -> aln2 on), 4 ops (no smla); fixes: git safe.directory for contract ids; measured schemas from validate report mounted on D (AKLR_MEASURED_DIR). 4-op validate passed.
- 2026-12-04T15:08:59Z smla #512 fixed (185aab284: baseline accepts kv_cache_layout; CPU checks pass; GPU bench pending). Next node run: all 5 ops.
- 2026-12-04T15:11:16Z alf2 root cause (corrected): broken env-prefix block in go_cru_aklr.sh made P/D run the 11-11 image -> ImportError; not an overlay mismatch. Kit fixed (chain_env.sh, stop on startup death, CPU dry-run all OK) kit_20261204-151018. Node re-requested r-1204231049-2b9d (agentx 8 h).
- 2026-12-04T15:19:01Z AKLR node granted: crusoe v3-221 job 383883 (agentx, wall 8 h). aklr-node launching prep + combined (5-op).
- 2026-12-04T15:28:14Z user: after this batch (v3-194 Forge r3 + v3-221 AKLR) at most ONE crusoe node at a time; openai DCPT may be used alongside.
- 2026-12-04T15:41:33Z v3-221: 5-op validate PASSED 15:22:16Z (rc=0). Smoke stopped 15:23 on stale tag nax1 (old NFS run dir) -> idle 15:23-15:41; lead relaunched combined 'smoke ab' rid 3 at 15:41 (nax3 up).
- 2026-12-04T15:51:02Z v3-221: native smoke nax3 OK on the AKLR 0.5.23 image WITH fastokens 0.3.7 (15:50:07Z); c320 A/B arm off alf3 started 15:50Z.

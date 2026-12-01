# Notes: traps, wrong turns, error analysis (what / why / how / context)

N1. PD prefill engines got `INFERA_VLLM_DP_ENGINE_LB=1` -> every KV pull failed.
- What: kfp-a (11-22 04:41Z) logged "remote engine_id <id> not found from bootstrap" for every request.
- Why: with the LB flag the prefill engine reports dp_size None and the router sends the base engine id, while Mooncake
  registers `<id>_dp<r>`.
- How: set the flag on decode only (`scripts/pd/configs/dp2_engine_v3.sh`), as in llying's v2 stack. Rerun = kfp-a2.

N2. Same-node PD decode on crusoe moves no KV.
- What: kfp-a2/a3 decode engines logged 280-498 "transfer engine returned -1" each, 0 decode steps with requests.
  Mooncake TCP failed regardless of MC_DISABLE_HIP; the RDMA container setup crashed at warmup (Triton Code 209).
- How: decode profiled on a colocated proxy with the PD decode attention path (kfp-b), by the user's choice 11-22.
  Leader table: `/shared_nfs/yihou/dsv41_vllm_pd_20261119/research/mooncake_samenode_transport.md` (leader workspace).

N3. Forge's driver timed the baseline against itself (round 1 invalid, ~2 h lost).
- What: noise KEEPs of 1.01-1.02x; the mxfp8_decode agent stalled in NO_CHANGES "until the gate loads the edited file".
- Why: the exported `forge_driver.py` gets no `--impl`; it loads `<workset>/../aiter/ops/mega_mhc.py` only when its workset
  dir is named `.infera_forge_workset` (else `E2E_FORGE_IMPL`, else the Definition baseline). Our hand-built layout put
  the workset at `runs/<op>/ws` beside `engine/`.
- How: `prep_campaign.sh` now copies the workset to `engine/.infera_forge_workset` and runs the skill's
  `prepare_forge_workspace.py` (agent-sys-kernel-forge `30_run_forge.sh` layout).
- Related: without `/forge_experiments/` in `.git/info/exclude` every candidate was reverted as "new non-ignored files"
  (REVERT_INTEGRITY on all early iterations).

N4. The timed region was not the kernel (round 2 ratios inflated).
- What: round-2 finals scored 2.3-4.2x vs the workset baseline; code reads of the diffs showed the Mega-MHC kernel untouched
  in the early KEEPs.
- Why: the harness compares one bf16 tensor, so the baseline `run()` packed all seam outputs with `torch.cat`; that copy was
  inside the timed region and cost more than the kernel. vLLM has no such copy.
- How: zero-copy baseline (kernel writes into the packed buffer via a new `norm_out=` arg, one Triton tail launch; Forge
  candidate cf4839e, reviewed, no kernel change). After the fix bf16 prefill T16384 = 0.369 ms, close to the profiled
  in-model Mega-MHC (~0.4 ms per call).
- Sub-trap: Triton `@jit` needs source in a real file; the harness execs the baseline from the Definition string, so the
  first zero-copy workset (ws2) failed to load ("@jit functions should be defined in a Python file"). ws4 writes the two
  packing kernels to a temp file and imports them.

N5. A Forge KEEP is a search score.
- Warm-start scores 1.14x / 1.05x (mxfp8) did not reproduce (~1.00x) under the workset's own scripts.
- mxfp8_prefill bd2a52a (accepted at 3.38x) fails correctness at P_T1280 with a Triton CompilationError, reproduced twice.
- Re-measure every final with `cru_verify_impl.sh` (correctness, eager perf, graph-replay perf, baseline vs `--impl`).

N6. Forge's experience KB carries champions across campaigns.
- Round-2 campaigns warm-started from round-1 records (`forge/home/.cache/hyperloom/knowledge/...`). Useful, but a warm
  start is measured against the new anchor only; its recorded "prior speedup" is from the old setup.

N7. crusoe operations.
- Idle rule: all GPUs <= 10% for 30 min -> node cut; Forge GPUs sit idle during agent planning, so the other GPUs run the
  gpu-burn skill. gpu-burn v2 on crusoe needs `GPU_STRESS_SCRATCH_DIR` on node-local disk (read-only container, no /tmp).
- Node policy (user 11-24): one oai/agentx node when available; burst only -> two nodes with 2 campaigns each.
- `--resume` only works after the baseline was measured; otherwise move `forge_experiments/` aside and start fresh.

N8. Precision / submission context (InferenceX, read 11-24).
- Published DSv4.1-Flash MI355X vLLM config: `precision: fp4`, same image 9c1d45c2, DSpark MTP 5, TP2/TP4.
- Rules: target quantisation allowed under evals; draft must run as shipped; the pinned image runs unpatched (waiver
  needed). A Forge kernel reaches an official result only via upstream aiter/vLLM and a new image. Kernels keep the
  seam's I/O precision (bf16 out stays bf16, MXFP8 out stays MXFP8).

N9. Two crusoe nodes slowed ~400x under our mix (2026-11-25).
- What: v3-246 at ~05:33Z and v3-001 at 08:27Z: every GPU's gemm_bf16 burn dropped 83 -> 0.2 ops/s and 1400 -> 350 W
  within ~90 s; Forge candidates then timed 300-1500x slower than the baseline. amd-smi on v3-001: sclk ~2400 MHz,
  THROTTLE_STATUS N/A. Onset 20 min after start on one node, 1.7 h on the other.
- Why: unknown (no BMC/dmesg access). Not a clock throttle by the reading available.
- How: watch the burn's ops/s every 10 min; on a drop stop all containers, move runs aside, exclude the node. On the
  third node (v3-140) only 2 burn GPUs run (6-7) instead of 4, one variable changed.

N10. Concurrent Forge starts skew the baseline anchor.
- What: 4 campaigns started together measured the pristine baseline 1.6-2.7x too slow in 3 of 8 starts; started alone
  every anchor matched the workset validation. A slow anchor inflates every score (an unchanged warm start = 2.40x).
- How: `cru_forge_launch.sh` waits for each campaign's `baseline_measured` before starting the next. KB PR
  dorado269/infera_knowledge#11. Mechanism not isolated.

N11. Forge's experience KB is keyed by the first kernel it sees.
- The zero-copy baseline begins with a Triton packing kernel, so round 3 was keyed `pack_tail` instead of `mega_mhc`
  and did not warm-start from rounds 1-2. Prior results are now fed through the campaign brief
  (`--program-md-file`, `scripts/kf/forge/prior/program_<op>.md`, reference files in NFS `forge/prior/`).

N12. The zero-copy baseline still timed a harness launch.
- What: the ws4 baseline keeps one Triton launch that writes the small scaled outputs into the packed buffer; it is
  13-20% of decode run(). Round-3 decode candidates fused that tail into the forked HIP kernel and scored ~1.3-1.5x;
  against the baseline without the tail they are ~1.0-1.11x.
- How (if mHC work continues): time only the HIP kernel (e.g. packing outside the timed region, compare in correctness
  only), and before a campaign check that the bare baseline equals the in-model per-call time.

N13. Forge candidates moved dispatch into the harness entry point (round 4).
- What: all four round-4 finals edit `run()` (Triton two-launch path for some shapes, token-range pieces, first-call
  build), although the brief declared `run()` off-limits; a brief cannot be changed mid-campaign.
- How: judge finals by the kernel-only comparison (harness tail skipped on both sides, same GPU) and treat it as an upper
  reference until the dispatch is moved behind `mega_mhc` and re-measured. Next time make the entry point a protected
  file the gate rejects, not a sentence in the brief.

N14. The mHC worksets did not cover the PD decode token range (found by main's in-process A/B, 2026-11-26).
- What: the round-4 MXFP8 decode overlay (forked HIP kernel for the mid256/mid384 stream variants, 1.18-1.25x per
  call on the ws4 workset) changed nothing in vLLM tool 3 at shape A (+0.39%, inside 1% noise): at T=1344/rank the
  stock dispatch picks mid2048 for every mega_mhc call, so the fork never ran.
- Why: the mHC worksets took T 180-384 from the kfp-b colocated decode proxy (30-64 req/rank); the PD decode runs
  188-282 req/rank x 6 tokens = T 1128-1692. A kernel that dispatches on T makes the shape range part of the contract.
- How: take workset cases from the deployment's own step shapes (step E captures at shape A), and check that each
  case dispatches to the same variant/kernel as the deployment (kernel names in a trace, or the dispatch key).

N15. Forge's KEEP threshold is its own --snr-threshold (default 30 dB), not the workset's gate (2026-11-26).
- What: the sparse_mla_fp8_decode campaign (workset gate 18 dB; the production kernel scores 20.6 dB in the MXFP8
  code domain) rejected every candidate as REVERT_VALIDATION, "SNR=20.6dB", although candidates matched the baseline.
- Why: forge-loop's fresh-only `--snr-threshold` (kernelforge/evaluation/scoring.py DEFAULT_SNR_THRESHOLD_DB = 30.0)
  decides KEEP; the generated launcher does not pass the workset's `gates.snr_db`.
- How: pass `--snr-threshold <workset gate>` on fresh runs whenever the gate is below 30 dB (n02_forge_launch.sh
  SNR_THRESHOLD=...); check campaign_config.json `snr_threshold` after launch.

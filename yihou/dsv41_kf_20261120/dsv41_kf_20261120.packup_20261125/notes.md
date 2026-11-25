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

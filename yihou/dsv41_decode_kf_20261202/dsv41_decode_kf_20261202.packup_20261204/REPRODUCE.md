# REPRODUCE: end-to-end path (top level)

Each part has its own self-contained REPRODUCE.md. This file gives the order, the dependencies between parts, and the
shared prerequisites. `$PK` stands for this folder:
`/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204`.

## 0. Shared prerequisites (once)
1. Access and credentials: see `secrets.md`.
   - crusoe spur login (`~/.claude/skills/machine-pool/scripts/spur_remote.sh`).
   - The Forge gateway env file.
   - openai login, needed only for the 12-02 AKLR run.
2. Request machines through the machine-pool skill. Start only on "granted".
   - Each GPU step below needs 1 crusoe MI355X node (8 GPUs), except part 3's capture, which used a second node for about 1.5 h.
   - Hold the minimum number of nodes and release when the real work ends.
   - Burn only idle GPUs 6,7 (see `notes.md` T5).
3. Image: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201@sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`.
   Containers are named `yihou-dsv41-*`. Runtime dirs go under `/mnt/m2m_nobackup/yihou/...` and never on NFS.
4. Model: `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` (48 safetensors), copied node-local per part.
5. NFS bases (read the part docs for the exact subpaths):
   - `/shared_nfs/yihou/dsv41_decode_kf/` holds this task's kit, Forge status/packs, kfcap and refs.
   - `/shared_nfs/yihou/dsv41_vllm_pd_20261119/` holds the e2e launch chain, run dirs, ledger, Engram overlay and GEM allocator.
6. Keep `SGLANG_SIMULATE_ACC_LEN=3.51` (e2e) and `--accept-length 3.51` (tool3) identical in every A/B (`notes.md` T7).
7. e2e client side (every AgentX run; details and copy status: `environment.md` "Client side", `ASSETS.md` S15):
   - client container image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` (digest not recorded: GAP);
   - client venv `/shared_nfs/yihou/dsv41_vllm_pd_20261119/venv-agentx` (`python -m infx.bench agentic`; freeze.txt copy in
     `parts/6_e2e_c320/results/client_env/`);
   - InferenceX harness `/shared_nfs/yihou/dsv41_vllm_pd_20261119/stage/inferencex-e2e` (client PYTHONPATH);
   - HF offline cache `/shared_nfs/yihou/dsv41_vllm_pd_20261119/hf_home`: dataset `semianalysisai/cc-traces-weka-062126`
     revision 23f152f6f0f9399a85901b89a6458def0ef16729 (`WEKA_LOADER_OVERRIDE=semianalysis_cc_traces_weka_062126`), tokenizer
     snapshot `models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6`.
   - GEM allocator `ws/gem_main_r10`: sources in `parts/6_e2e_c320/scripts/nightly_base/gem_main_r10_src/` (built .so NFS-only).

## 1. Measure: tools and baseline (part 1)
Follow `parts/1_measure/REPRODUCE.md`.
1. Stage the ported tool3/tool2 kit (sec. 1).
2. tool3 parity point B32/L128k, then the B x L grid (sec. 2).
3. tool2 per-op roll-up and shape export (sec. 3).
4. Optionally, the e2e baseline c320 and the calibrated D profile.
Expected:
- tool3 B32/L128k step about 33.3 ms, versus the D log's 34.6 ms.
- e2e about 187.7k tok/s/GPU, with ITL p50 about 9.85 ms.
Parts 2-5 use the tool3 kit from this step.

## 2. GEMM retune (part 2, optional; result was rejected)
Follow `parts/2_gemm_tune/REPRODUCE.md` secs. 1-7. Expected tool3 delta: within -0.5% to +1.0%.
The parts after this one do not depend on it.

## 3. Capture + Forge round 1 (part 3)
Follow `parts/3_forge_r1/REPRODUCE.md`.
1. Rebuild and CPU-check the kit (sec. 1).
2. Capture job (sec. 2).
   - Produces `kfcap_v3121/` (MoE routing.pt + 63 indexer chains, 56.4 GB).
   - The existing NFS copy can be reused instead (`LARGE_FILES.md`).
3. Campaigns, 8 h (sec. 3), then wrap-up (sec. 4).
4. Offline tool3 A/B/C (sec. 5).
Patches for re-applying the round-1 bests without re-running Forge are in `parts/3_forge_r1/patches/`.

## 4. Forge round 2 (part 4)
Follow `parts/4_forge_r2/REPRODUCE.md`.
- A1: rebuild an engine base and apply the round-2 series from `parts/4_forge_r2/patches/`. CPU is enough for this step.
- A2: sealed re-measure.
- A3: tool3 overlay4 A/B.
- A4: A-vs-C profile.
- B: to re-run the campaigns themselves (8 h). This needs the round-1 pack as BEST_FROM, plus kfcap.

## 5. overlay5 + tool3 A/B (part 5)
Follow `parts/5_overlay5_ab/REPRODUCE.md` steps 1-8.
1. Stage.
2. Container.
3. Overlay.
4. **Build topk**, applying the two workarounds in its notes N1/N2. The `.so` from the run is lost.
5. Smokes and `check_hits`.
6. r5 A/B + LOO.
7. Table.
8. Literal-path cleanup.

Expected B8/B32/B40 deltas: -7.68 / -5.69 / -5.19%.

## 6. c320 AgentX e2e (part 6)
Follow `parts/6_e2e_c320/REPRODUCE.md` sec. B.
1. Stage the model, the X kit = ab_overlay5 tree + overlay5q `sitecustomize.py`, the topk `.so`, and `zz_kfov5.pth` (B1).
2. Run arm A (native), then arm X2 (overlay5q), on the same node (B2).
3. **Mandatory:** the activation check (B3). Every D rank must have a kfov dump with all 6 ops hit before an X number counts
   (`notes.md` T1).
4. Get the numbers (B4) with `decode_steps*.py` on the D logs.

Expected:
- D step median overall: 32.95 -> 29.53 ms (-10.4%).
- Bins 1-20 / 21-40: -9.1 / -11.1%.

Section A covers the 12-02 AKLR e2e on openai. It is a null result; repeat it only if AKLR is revisited.

## 7. After every node round
- Copy the results to NFS (stream with `tar`, never scp+rm).
- Delete only the literal node dirs and containers you created.
- Release the node.
- Never replace a script that is currently running (`notes.md` T4).

# REPRODUCE - packup 20261205 (index; the commands live in each part's REPRODUCE.md)

Paths below are relative to this kit root unless absolute. Crusoe NFS (`/shared_nfs/...`) is not mounted on the workstation;
read it with `~/.claude/skills/machine-pool/scripts/spur_remote.sh '<cmd>'` and fetch by streaming
(`spur_remote.sh 'tar -C <dir> -cf - <rel>' | tar -xf - -C <dest>`). GPU work needs a crusoe MI355X node held through the
machine-pool skill (user rules: one crusoe node at a time; gpu-burn on GPUs 6,7 only; delete only inside yihou dirs).

## A. Zero to the alk12 number (Forge 5-op overlay without AKLR, c320, 0.5.23 image) - expected 198,910 tok/s/GPU, TPOT p50 8.05 ms
Full text: `parts/12_forge_overlay_e2e_0523/REPRODUCE.md` (sections 0-6). Short form (`P12=parts/12_forge_overlay_e2e_0523`):
1. **Stage on NFS** (no node): kit `$P12/e2e/kit_20261205-085319/` -> `/shared_nfs/yihou/aklr_node_20261204/`
   (+ `KIT_LATEST`), GEM overlay `$P12/e2e/gem_0523/`, overlay dir `$P12/integration/nfs_overlays/overlay6_0523_idx/` + top-k source
   `$P12/kernels/topk/aiter_main_826369e9a_topk/` + flydsl 0.4.2 wheel unpacked as `flydsl042/` (wheel sha256 in part 12
   LARGE_FILES.md). Weights `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash`; dataset cache
   `/shared_nfs/yihou/dsv41_vllm_pd_20261119/hf_home` (rev 23f152f6...); client kit `$P12/e2e/client_kit_nfs_ws_scripts_kit/`.
2. **Node prep** (from the kit dir `$P12/e2e/kit_20261205-085319/`): `bash launch.sh <JOB> node_prep.sh`; wait for `/mnt/m2m_nobackup/yihou/aklr_node/models/DeepSeek-V4.1-Flash/.complete`.
3. **Gate + arm**: `bash launch.sh <JOB> after_alk11.sh <JOB>` (gate `smoke_idx_0523_run.sh` must end `GATE_PASS`, then
   `OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx combined.sh <job> overlay <new rid>`). Use an unused run id.
4. **Read**: `$RES/pd/all.r<rid>.overlay.md` (synced to `/shared_nfs/yihou/aklr_node_20261204/results/<host>/pd/`);
   per-op coverage `python3 -I parts/12_forge_overlay_e2e_0523/scripts/kfov_hits_table.py <run dir>/d0/kfov <tag>`;
   deltas `python3 -I parts/12_forge_overlay_e2e_0523/scripts/arm_deltas.py` (values transcribed into the script from the pd tables; edit `V` for new runs).
5. **Controls on the same node** (needed for any delta): native `pd/run_ab.sh <job> native 320 <rid> native`; AKLR off/on/main
   `combined.sh <job> "validate ab" <rid>` (part 13 REPRODUCE sections 1-2). The 12-05 order was alf6 -> aln6 -> alm6 -> nax10 ->
   alk11 -> alk12, one run each; replicate interleaved arms if a spread is wanted (not done).
6. **How the overlay plugs into any 0.5.23 D engine** (activation, KFOV_* env, per-op routing and fallback):
   `parts/12_forge_overlay_e2e_0523/integration/INTEGRATION.md`.
7. **Rebuild the kernels from scratch** instead of using `$P12/kernels/src_as_overlaid/`: part 12 REPRODUCE section 7 and part 14
   REPRODUCE section A (base + KEEP patches, blob-chain check, `SHA256SUMS`).

Known trap before running: `_ov_topk.py` must be md5 65510dac or later (the 9-argument fallback killed alk9/alk7 at D startup);
`_ov_smla.py` changed after alk12 ran (6d5b4889 buckets `smla_orig_big`); see `notes.md`.

## B. Index of the parts' REPRODUCE
| part | file | what it reproduces |
|---|---|---|
| 12 | `parts/12_forge_overlay_e2e_0523/REPRODUCE.md` | section A above; kernel rebuild (section 7) |
| 13 | `parts/13_aklr_closing/REPRODUCE.md` | AKLR PR branches from `patches/<op>/` (base 61fb0fce4), merge + bundle, `aklr validate`, c320 A/B off/on/main (rid 6), native/overlay arms, offline summaries (validate table, #515 preshuffle evidence), AKLR export (rid 5) |
| 14 | `parts/14_forge_r3_final/REPRODUCE.md` | round-3 kernel at a HEAD (copied tree, rebuild, git am), sealed re-measure, round 3 end to end with the kit fix, the staged round-3 tool3 A/B (not run), NFS refresh |
| 15 | `parts/15_ops_incidents_20261205/README.md` | record only (pool extract command in its sources line) |
| earlier | `../dsv41_decode_kf_20261202.packup_20261204b/REPRODUCE.md`, `../dsv41_decode_kf_20261202.packup_20261204/REPRODUCE.md` | AKLR node kit build and the 6 image-forced differences (04b part 9), Forge round 3 start (04b part 10), the 1.0-nightly c320 chain and tools (04 parts 1-6) |

## C. Research notes of 12-05 (outside this kit)
`../research/q20261205/{gemm_to_aklr,aklr_vs_forge_gap,indexer_topk_contribution}.md` - file-based analyses; they reproduce from
the copied results in parts 12 and 13 (paths inside each note).

# REPRODUCE part 12 - from zero to the alk12 number (Forge 5-op overlay, c320, AKLR 0.5.23 image)

All commands as they ran on 12-05 (scripts verbatim under `e2e/kit_20261205-085319/` and `integration/nfs_overlays/`).
`$P12` = this part dir. Paths on crusoe NFS are as on 12-05; if NFS copies are gone, restore them from this part
(and the large files listed in `LARGE_FILES.md`).

## 0. Access and secrets (names only)
- Crusoe/Spur access from the workstation: `~/.claude/skills/machine-pool/scripts/spur_remote.sh` (ssh to a spur login node;
  ssh keys of user yihou; see machine-pool skill). Node request via the machine-pool pool manager (agentx QOS was used).
- Docker Hub: anonymous pulls (env.sh `pull_image` retries with an empty DOCKER_CONFIG under $LOC). No token used.
- HF: none at run time (HF_HUB_OFFLINE=1; dataset/tokenizer from the NFS hf_home cache).
- No AKLR/GitHub token is needed for the overlay arms. (AKLR arms clone from a local bundle staged by stage_src.sh.)

## 1. Stage on NFS (no node needed)
```bash
# kit: the exact snapshot used on v3-158 (launch.sh copies $NFS/$(cat $NFS/KIT_LATEST) node-local per launch)
NFS=/shared_nfs/yihou/aklr_node_20261204
#   kit_20261205-085319/  <- $P12/e2e/kit_20261205-085319/ ; echo kit_20261205-085319 > $NFS/KIT_LATEST
#   gem_0523/             <- $P12/e2e/gem_0523/
#   overlay6_0523_idx/    <- $P12/integration/nfs_overlays/overlay6_0523_idx/
#                            + aiter_main_826369e9a_topk/ <- $P12/kernels/topk/aiter_main_826369e9a_topk/
#                            + flydsl042/ = flydsl-0.4.2 wheel unpacked (pip download flydsl==0.4.2 for cp312 manylinux_2_27_x86_64,
#                              sha256 fa9adf075ae9dca48cffee8bc7b5ecde2d060b8a6dbf1d8152867f56766816bf; `unzip -d flydsl042`)
#                            + topk/ (empty dir; the arm builds the .so into its node-local copy)
#   overlay6_0523_notopk/ <- $P12/integration/nfs_overlays/overlay6_0523_notopk/ (+ aiter_main_826369e9a_topk/ as above)
# client kit: /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/scripts/kit (copy in $P12/e2e/client_kit_nfs_ws_scripts_kit/)
# dataset/tokenizer cache: /shared_nfs/yihou/dsv41_vllm_pd_20261119/hf_home (dataset rev 23f152f6...)
# weights: /shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash
```
Ownership rule: write only under `/shared_nfs/yihou/...` and node-local `/mnt/m2m_nobackup/yihou/...`; delete nothing.

## 2. Node: prep (image pull, weights to NVMe, image stack record) - ~03:50Z on 12-05
```bash
cd <kit dir on the workstation, e.g. /var/tmp/yihou/aklr_node/kit>   # same files as e2e/kit_20261205-085319
bash launch.sh <JOB> node_prep.sh            # -> $LOC/results/prep/{image_digest.txt,image_stack.txt,stage_model.log}
```
Wait until `/mnt/m2m_nobackup/yihou/aklr_node/models/DeepSeek-V4.1-Flash/.complete` exists.

## 3. (Optional, the controls) native and AKLR arms on the same node
```bash
bash launch.sh <JOB> pd/run_ab.sh <JOB> native 320 10 native        # nax10 (what after_alk9.sh ran)
# AKLR off/on(/main): needs the AKLR validate step first (packup_20261204b part 9 REPRODUCE); on 12-05:
bash launch.sh <JOB> combined.sh <JOB> "validate ab" 6               # alf6, aln6 (+ alm6 when main schemas were served)
```

## 4. The Forge 3-op arm (alk11)
```bash
OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_notopk bash launch.sh <JOB> combined.sh <JOB> overlay 11
```
(Reconstructed from `results/nfs_v3158/.../logs/combined_20261205-085145.log` "combined pass steps=[overlay] runid=11" and
launch.sh's OVL_DIR pass-through; the exact lead command line is not recorded in a file.)

## 5. Gate, then the Forge 5-op arm (alk12) - as `after_alk11.sh` did
```bash
# after_alk11.sh <job>: waits for the alk11 pass, copies overlay6_0523_idx node-local to $LOC/overlay/gate_idx5, runs
#   OVL=<copy> IMG=<0.5.23 image> GPU=0 OUT=$RES/gate_idx5 bash <copy>/smoke_idx_0523_run.sh   -> last line GATE_PASS
# (steps a topk build, b smoke_kfov5, c smoke_idx_0523, d smoke_topk_path_0523), then
#   OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx bash combined.sh <job> overlay 12
bash launch.sh <JOB> after_alk11.sh <JOB>
```
Run ids must be unused on NFS (`combined.sh` refuses if `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-alk<rid>-...` exists);
pick a new rid (and tag) for any rerun.

What one overlay arm does (go_cru_aklr.sh + chain_env.sh): copy OVL_DIR to `$LOC/overlay/<tag>`; if `build_topk_0523.sh` is
present, build `topk/module_moe_topk_kfmain.so` in a one-off container of the image (log `<run>/overlay_topk_build.log`);
start P0/P1/D0 + sgl-router with the flags in `e2e/E2E.md`, D with the overlay mounts/env; health + smoke; AgentX c320 fast
1200 s; stop; `run_ab.sh` then writes `pd/all.r<rid>.overlay.md` (compare.py + decode_steps_b20.py + kfov summarize.py).
Per arm ~47 min wall on 12-05 (alk12 09:40:12Z -> 10:27:47Z, incl. the in-arm topk build and ~6 min engine boot).

## 6. Read the result
- `$RES/pd/all.r12.overlay.md` (synced to `$NFS/results/<host>/pd/`): tok/s/GPU, TPOT/ITL, intvty, TTFT, D step bins, kfov.
- 4/5-way tables: `after_alk9.sh` built `all.5way.md`; `all.r1x.4way.md` are the overlay-only compare outputs.
- Per-op coverage with the last state dump: `python3 -I $P12/scripts/kfov_hits_table.py <run dir>/d0/kfov alk12`.
- Expected (12-05, single run): alk12 198,910 tok/s/GPU, TPOT p50/p90 8.05/9.39 ms, D step 21-40 median 28.17 ms.

## 7. Rebuilding the kernels from scratch (instead of using `kernels/src_as_overlaid/`)
1. Rebuild the Forge base workspace (kit_r3 `make_ws.py build` + engine checkout, data kfcap_v3121 - packup_20261204b part 10),
   check `git rev-parse HEAD^{tree}` equals the base tree in `kernels/r3_final_pack/README.md`, then
   `git am kernels/r3_final_pack/patches/<run>/*.patch` -> HEADs 3391e7d / 5385992 / 02f7f9d / 7a52496 / 43cfc93.
2. `python3 integration/nfs_overlays/overlay6_0523_idx/ab_overlay6/tools/rebuild_src.py` writes `root/src/` + `rebuild_report.json`
   (blob-chain check; see its docstring for arguments).
3. Indexer only: `integration/local_sources/port0523/idx_port/port_idx_checkout.py` ports the 7a52496 checkout to 0.5.23
   (see `idx_port/README.md`); vendoring by `vendor_topk10.py` (+ the source_location.h fix, `GATE_READY`).
4. Compare with `kernels/SHA256SUMS`.

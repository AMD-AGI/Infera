# Reproduce - Forge round 3 final

Environment, image, secrets: as in `../../../dsv41_decode_kf_20261202.packup_20261204b/parts/10_forge_r3/REPRODUCE.md`
(image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, digest sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d;
versions in `results/nfs_forge_status_r3/setup.txt`; Forge gateway env file `~/.yihou_forge.env` on the crusoe NFS home,
names only; never copy its values).

## A. Get the round-3 kernel at a HEAD (no GPU)
Option 1 - use the copied tree: `kernel_src_r3_heads/remeasure_final/<op>/<HEAD sha>/src/` is the exact checkout the final
sealed re-measure ran (EDITABLE_SOURCES.json lists the editable files; `.infera_forge_workset/` is the sealed harness).

Option 2 - rebuild from base + patches (what the overlay does), with blob-chain checks:
```bash
# base engine files = kit_r3 stage output (kit/stage/engine_<op>; built by kit_r3 build/make_ws.py, see kit CHECKLIST.md)
python3 scripts/ab_overlay6_tools/rebuild_src.py <kit_stage_dir> results/final_r3_20261204/patches <new_out_dir> round-3
```
Option 3 - git: on a rebuilt base whose `git rev-parse HEAD^{tree}` equals the base tree in
`results/final_r3_20261204/README.md`: `git am results/final_r3_20261204/patches/<op>/*.patch` (bundles need the exact base SHA).

## B. Re-run the sealed re-measure of a HEAD (needs a GPU node)
The re-measure is the kit's `node/` remeasure role (GPU 3 in-run; one GPU per op in the final pass, `r3_end.sh`).
Inputs per HEAD as copied in `kernel_src_r3_heads/.../` (base1/cand/base2 interleaved; compare.json). Command lines are
in the kit (`forge/kit_r3/node/`, copy in 04b part 10 `scripts/kit_r3/node/`); the final pass is `round3/r3_end.sh`.

## C. Re-run round 3 end to end
04b part 10 REPRODUCE.md section B, with the kit fix in `patches/kit_r3_04b_to_20261205.diff` applied (current
`forge/kit_r3`): `launch_all.sh` now runs `round3/r3_node_prep.sh`, `r3_brief_say.sh` and `r3_reap_rocprof.sh` itself.
Stop / final re-measure / pack / clean: `round3/r3_end.sh` (armed 16:09Z with STOP_AT 1955, HARD_DEADLINE 2035, r3_end.log).

## D. Run the staged round-3 tool3 A/B (not run yet)
On an openai node host, from a node-local copy of the script:
```bash
TAG=r3a GPUS=0,1,2,3 STOP_HHMM=<HHMM UTC> bash r3_t3ab_oai.sh     # scripts/kit_r3_changed/round3/r3_t3ab_oai.sh
```
Needs `/perf_apps/yihou/dsv41_decode_kf/round3_oai/` (openai storage; kit_t3.tgz, ab_seq_v2.sh, ab_table.py, ab_overlay6_r3
with the prebuilt root, aiter_main_826369e9a_topk.tar). On crusoe the equivalent is `round3/r3_t3ab.sh` (04b part 10 C).

## Refresh from NFS (read-only; what this part did)
```bash
S=~/.claude/skills/machine-pool/scripts/spur_remote.sh; D=/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3
$S "cd $D && tar -cf - STATUS.md brief_say.log final_*.log pack.log r3_end.log r3_node_prep.log setup.txt dsv41_*/ remeasure remeasure_final 2>/dev/null" | tar -xf - -C results/nfs_forge_status_r3
$S "cd $D/final_r3_20261204 && tar -cf - README.md big_files_not_copied.txt bundles patches 2>/dev/null" | tar -xf - -C results/final_r3_20261204
# HEAD sources: members remeasure_final/* of forge_results.tgz, re-tarred on the login node with python tarfile (stdout), minus data/routing.pt
```

# REPRODUCE / how to resume - part 9 (AKLR test node)

Kit: scripts/kit/ (= /var/tmp/yihou/aklr_node/kit, = NFS kit_20261204-154141). Every node-side script sources env.sh
(image digest, NFS/LOC paths, docker flags). "HERE" = the a16-19 workstation (repo checkout); "node" = a granted crusoe
MI355X node reached via `~/.claude/skills/machine-pool/scripts/spur_remote.sh 'spur exec <job> -- ...'`.

## Prerequisites
- A granted crusoe node (agentx partition used; 8x MI355X, docker working - see notes.md v3-218), via the machine-pool skill.
- Local AKLR mirror /var/tmp/yihou/aklr_node/mirror with upstream AMD-AGI/AKLR main + fork dorado269/AKLR branches
  dsv41-decode-{mhc,gemm,smla,moe,indexer} (heads in results/kit_snapshots/src/aklr_20261204-151243.heads).
- Model on NFS /shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash (staged to node NVMe by node_prep.sh, 510 GB in 192 s on v3-221).
- PD chain bits on NFS: /shared_nfs/yihou/dsv41_vllm_pd_20261119 (runs/, triton_cache_warm) and /shared_nfs/yihou/aklr_node_20261204/gem_0523.
- Secrets: none in this kit. Docker Hub pulls are anonymous (env.sh pull_image retries with an empty DOCKER_CONFIG);
  pushing branches to the AKLR fork needs the user's GitHub credentials (gh / ssh, not recorded here).

## Steps (HERE unless noted)
1. (optional, after branch changes) `bash scripts/kit/merge_all.sh` -> new worktree + `local/dsv41-all-<stamp>`, CPU checks.
2. `bash scripts/kit/stage_src.sh` -> NFS src/aklr_<stamp>.bundle + src/LATEST + kit_<stamp> + KIT_LATEST
   (`stage_src.sh kit-only` for a kit-only refresh; new names only, never overwrites a running kit).
3. `bash scripts/kit/launch.sh <job> node_prep.sh` -> pulls the image (records digest/stack/flags), stages weights.
4. `bash scripts/kit/launch.sh <job> combined.sh <job> "validate smoke ab" <runid>`
   - runid must be unused on NFS (combined.sh refuses otherwise: tags nax<rid>, alf<rid>, aln<rid>, alm<rid>).
   - validate: `validate_op.sh all pr 0,...,7 stack` -> results/validate/all.pr.<stamp>/ (validation-report/report.md, RESULT,
     measured schemas that D later mounts as AKLR_MEASURED_DIR).
   - smoke: pd/run_ab.sh native, conc 0 -> run dir s16-nax<rid>-..., smoke.json must contain "choices".
   - ab: pd/run_ab.sh all 320 <rid> "off on" -> results/pd/all.r<rid>.off-on.md.
   Partial re-runs: steps "smoke ab" (validate already done; uses validate/all.pr.latest) or "ab" alone; ARMS="on off" for
   a reversed replicate.
5. Watch: `bash scripts/kit/status.sh <job>`; results are synced to /shared_nfs/yihou/aklr_node_20261204/results/<host>/.
6. Summaries: `python3 -I scripts/summarize_validate.py <report.md>...` (per-op table, as results/validate_summary.md).

## Exact commands used for the evidence here
- v3-221 (job 383883): `launch.sh 383883 node_prep.sh`; `launch.sh 383883 combined.sh 383883 "validate smoke ab" 1`
  (validate PASSED; smoke stopped on stale tag nax1); lead relaunch `combined.sh 383883 "smoke ab" 3` at 15:41:11Z.
- v3-136 (job 383698): combined runid 1 (validate rc=1, smoke nax1 fastokens death), per-op validates (lead, 14:07Z,
  MODES=pr lanes 0-3/4-5), `combined ... smoke 2`, `combined ... ab 1`, `combined ... ab 2` (see combined.log there).

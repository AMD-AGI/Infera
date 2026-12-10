# Reproduce part 25

**Audit (CPU).** Run the scripts in `results/audit_20261210/` against the D logs. The D logs are on crusoe NFS:
`/shared_nfs/yihou/aklr_node_20261204/runs/<run>/d0/server.log`; extracts are in `dlines/`.
```bash
python3 -I results/audit_20261210/scripts/per_running.py ...   # see AUDIT.md header for the exact argument lines
```

**Phase 0 (GPU).** This needs a held crusoe node, granted by the pool, and image cff45eca on the node.
```bash
K=scripts/kit_force_v3b          # staged identically on NFS as /shared_nfs/yihou/aklr_node_20261204/gap_20261210d/kit_force_v3b
bash $K/launch.sh <job> node_prep.sh
bash $K/launch.sh <job> p0/p0_run.sh      # ~3 min on GPUs 0-3; marker PHASE0_DONE in logs/p0_run_<stamp>.log
```

**rid 18 (in progress).**
```bash
GAP_ARMS="on ovl2 ovl4 ovl3" ROUNDS=2 bash $K/launch.sh <job> gap_pass.sh <job> 18
ON_END='python3 ~/.claude/skills/machine-pool/scripts/pool.py release <request-id>' bash $K/wait_gap.sh <job> 18
```

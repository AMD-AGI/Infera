# Environment (placeholder form)

## Cluster and capacity classes
- <cluster>: shared multi-tenant Slurm cluster of 8x AMD Instinct MI355X nodes (8 ionic 400 Gb/s RDMA NICs per node).
  Nodes were obtained as Slurm hold jobs; engines were then started with `docker run` on the held node.
- Capacity classes used in the campaign:
  - `<reserved-qos>` (non-preemptible): `-A <account> -q <reserved-qos> -p <partition> -t 24:00:00`. Jobs ended at
    ~24 h even after a TimeLimit raise (24 h MaxWall inferred). Often PENDING on QOSGrpNodeLimit.
  - `<preemptible-qos>` on `<preemptible-partition-A>`: priority 110, `PreemptMode=CANCEL PreemptExemptTime=1200`
    (read first-hand); jobs cancelled at 20:00-20:03 elapsed. Needs explicit `--gres=gpu:<gpu-type>:8 -c 160`.
  - `<preemptible-qos>` on `<preemptible-partition-B>`: lifetimes 20 min .. 19.5 h, no visible pattern;
    `sbatch -A <account> -p <preemptible-partition-B> -q <preemptible-qos> -N1 --gres=gpu:8 -c 160 -t 24:00:00`.
  - Later (2026-10-19 on): a pool-manager agent acquired and held nodes on standing targets;
    tuning runs requested nodes from it instead of self-submitting holds.
- Burst nodes' docker-authz denied docker-socket mounts into containers (the guard design follows from this).
- A teammate's runs (second-hand) were on a different Slurm cluster whose batch QoS was preemptible by higher-priority
  test/training QoS after a 30-min protection, 5-min notice, PreemptMode REQUEUE.

## Software
- Slurm client tools: `sbatch`, `squeue`, `sacct`, `scontrol`, `scancel`, `sinfo`; a cluster-specific exec-into-job
  command (equivalent: `srun --jobid=<JOB> --overlap`).
- docker (engines started with `--init`), `setsid`/`nohup` for node-side drivers.
- ${IMAGE}: SGLang v0.5.21-based (sglang 0.5.21.dev) and v0.5.22-based ROCm images + local patches; Mooncake transfer
  engine for KV. Bring-up of one 1P1D P4D4 stack: 25-35 min (one log: ~6 min prep + ~55 min stack).
- Benchmark unit: A1 (fresh stack, 3600 s) + A2 (warm stack, 3600 s, scored); one 3600 s bench ~86-90 min wall;
  one full round ~3.5 h of node time (~2.5-3 h for A1+A2 with cold bring-up in the DCP campaign).

## Paths (placeholders)
- ${WORK}: your own shared work directory (guard event logs in ${WORK}/guard/).
- ${RUN_DIR}: per-round output on node-local disk.
- Container names: a task-owned literal prefix (`${PREFIX_BASE}<key>-`), used to scope every stop.

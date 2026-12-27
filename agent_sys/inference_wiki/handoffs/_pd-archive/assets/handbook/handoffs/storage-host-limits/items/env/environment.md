# Environment (placeholder form)

## Hardware and storage
- GPU nodes: 8x AMD Instinct MI355X per node, shared multi-tenant <cluster>, allocated as hold jobs or reached by
  plain ssh from a <login-host>. PD shapes: same-node (<tuning-node>) and cross-node (<prefill-node> -> <decode-node>).
- Node-local scratch ${NODE_LOCAL}: nvme (8 x 3.5 TB nvme devices seen on one node; 7.3 TB free on another), docker
  root placed under it. Root filesystem `/` small by comparison (9.6 G free on the node that had filled).
- Shared storage:
  - ${SHARED_FS}: one cluster-wide filesystem, 420 TB, used by many users; hit 100 % / EDQUOT on 10-17, 10-18, 10-19
    and 10-25 (2026). Mounted read-only on two plain-ssh nodes in the early phase; writable on the cross-node pair
    from 10-19 (harness config comment).
  - A shared 10 TB home volume (CephFS per a teammate's notes) used in the first phase and by a teammate; hit
    100 % on 09-19 and 99 % / EDQUOT on 10-15.
- Login hosts: per-user memory cgroup (~4 GB, kill/evict; observed throttling `mem_cgroup_handle_over_high`), no
  numpy/torch/pydantic; some hung intermittently; remote commands refused on some of them.

## Software
- Engines: ${IMAGE} (SGLang v0.5.19 / v0.5.21 / v0.5.22-based ROCm images + local patches) + Mooncake transfer engine.
- Benchmark client: AgentX through InferenceX (@ `918524ff`) using aiperf; per-run outputs include
  `profile_export.jsonl` (per request), `profile_export_aiperf.json/csv`, `server_metrics_export.json` (raw, 1.4-3.1 GB),
  `profile_export_aiperf_timeslices.*`, and the summary `agentx_conc<C>.json` produced by `process_agentic_result`.
- Client caches per node key: aiperf dataset mmap (`dataset.dat`, 6.22 GB), HF hub blob of the trace dataset
  (1.72 GB) plus an arrow copy, uv python, client-home, pycache.
- Tools: `df`, `findmnt`, `docker info`, `rsync`, `tar`, `setsid`, `nohup`, `find -printf`, gzip.

## Paths (placeholders)
- ${WORK}: your work directory on shared storage (scripts, env files, ledgers, compact results).
- ${NODE_LOCAL}: node-local nvme scratch (hot run output, caches, datasets).
- ${SHARED_FS}: the shared filesystem mount.
- ${RUN_DIR}: one run's directory.

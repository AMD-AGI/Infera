# Code items: allocation and container-lifetime tools

Desensitized copies of the three tools that came out of the allocation/preemption incidents. They are the
"lever" of this node: they do not change throughput, they stop node time and nodes from being lost.

| File | What | Why (incident) | How to use |
|---|---|---|---|
| `hold_inf.sh` | Slurm batch script that holds a node with `exec sleep infinity` and prints the granted GPUs | A hold script with `sleep 86400` ended its job at 24 h although `scontrol update TimeLimit=1-03:00:00` had been accepted; a round (c44e) was lost (2026-10-09). A wrapper with `sleep $HOLD_SECONDS` (default 28800 = 8 h) had the same trap (2026-10-15). | `sbatch ... -t 24:00:00 hold_inf.sh`; extend later with `scontrol update JobId=<id> TimeLimit=...` (the QoS MaxWall still caps it, see README); queue the follow-on hold with `--dependency=afterany:<job>`. Check the `ROCR=` line: `-1` means no GPUs were granted. |
| `stop_before_maxwall.sh` | Sleeps until a UTC time, then `docker stop -t 30` every container with your task prefix | Containers outlived a job on a node that afterwards killed every job launched on it (cause not established) (2026-10-21). | Start detached on the node right after bring-up with a time safely before the allocation end: `setsid nohup ./stop_before_maxwall.sh 001 23:30 &`. |
| `job_container_guard.sh` (v4) | Binds container lifetime to the Slurm job: host loop refreshes an in-container heartbeat while `squeue`/`sacct` says RUNNING; an in-container watcher SIGTERMs its own PID 1 after `STALE_SEC` (90 s) without heartbeat | Preemptible nodes were lost 4-5 times in one night (2026-10-22); containers outlived the job and kept the GPUs. | Start containers with `docker run --init`; `start <JOB> <NK>` inside the job; `status` to see heartbeat ages; `disarm` at normal end; `test-stale` to simulate a job loss. Verified once in the wild: NODE_FAIL at 07:18:38Z -> servers got SIGTERM at 07:20:13Z (~95 s). |

Design notes for `job_container_guard.sh` (from its header, code-read):
- No docker socket inside containers (the burst nodes' docker-authz denied socket mounts), so the watcher can only
  signal its own PID 1; the host loop uses `docker exec` from outside.
- A scheduler hiccup must not stop anything: an empty `squeue` falls back to `sacct`; an empty/failed `sacct` is
  treated as alive. Only a terminal state (CANCELLED, COMPLETED, FAILED, TIMEOUT, NODE_FAIL, PREEMPTED, ...) stops the
  heartbeat.
- `STALE_SEC >= 2 * HB_SEC` is enforced. Only names with the literal task prefix are touched; never `docker rm`.
- Containers without `/bin/sh` (distroless etcd) cannot be guarded; they are logged as UNGUARDED and must be stopped
  by hand or by `stop_before_maxwall.sh`.

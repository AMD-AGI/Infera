# items/code - what each file is, why it exists, how to use it
All files are desensitized copies of scripts that ran on the GLM-5.2 campaign (host names, paths, user tags and
container names replaced by placeholders: `${WORK}`, `${KIT_DIR}`, `${DECODE_NODE}`, `${CTR}`), except
`overlay_sitecustomize_skeleton.py`, which is a skeleton written for this handoff. Logic is unchanged unless noted.
(`__pycache__/` in this directory is a byte-compile artefact of the syntax check, not part of the deliverable.)

| file | sub-item | what | how |
|---|---|---|---|
| `node_probe1s.sh` | node-probes | 1-s NIC hw counters per rail (tx/rx RDMA bytes, retx, ack timeout), per-core CPU over the window, rocm-smi use/power every 10 s, `top -H` threads > 30 % | `node_probe1s.sh <outprefix> 120` on BOTH nodes during the steady scored window; read-only |
| `rdmactr.sh` | node-probes / transfer-instrumentation | snapshot of 11 ionic hw counters per rail (bytes, out-of-sequence, dup requests, seq errors, retx, ack timeouts, retry exceeded, ECN/CNP) | take at t0/t1 on both nodes; use deltas |
| `pdbal.py` | node-probes | per-role / per-DP means of scheduler gauges (running, queue, prefill inflight/bootstrap, decode transfer/prealloc, token usage, gen throughput) from a `/metrics` sampler TSV `ts role dp metric value` | `python3 -I pdbal.py <tsv> <t0_epoch> <t1_epoch>` |
| `xferprobe.sh` | transfer-instrumentation | rdmactr at t0/t1 on both nodes + N py-spy dumps (`--native`) of the prefill schedulers + `top -H` + decode py-spy | run during profiling; count active `transfer_worker` threads per scheduler across dumps |
| `xsum.py` | transfer-instrumentation | aggregates the log-only per-call transfer stats lines (`win calls blocks bytes t_xfer dcp_calls t_dcp pack_calls t_pack` + size histogram) per DP/PP rank and total: GB, GB/s over the window, GB/s while in transfer, ms per call, pack share | `python3 -I xsum.py <prefill-0.log> <HH:MM:SS> [end]`; set `XTAG` to the log tag your patch prints |
| `hipxfer_trace.c` | transfer-instrumentation | LD_PRELOAD shim on `hipMemcpyAsync` (kind Default, >= 64 KiB), `hipEventRecord`, `hipEventSynchronize`: one line per transfer batch with wall / host enqueue / gap / sync wait / GPU span / per-copy GPU sum and max | `hipcc -shared -fPIC -o libhipxfer.so hipxfer_trace.c -ldl -lpthread` (build line is an assumption; the pack-up kept only the source), mount, `LD_PRELOAD=.../libhipxfer.so HIPXFER_DIR=...` on the prefill only. Raise `MAXC`; drop `OVERFLOW` lines before computing ratios |
| `overlay_sitecustomize_skeleton.py` | kf-overlay-integration | skeleton of the decode-only kernel overlay: chained sitecustomize, post-import hook, shape/mode gate, one-time self-check, fail-safe, per-rank `installed` line, module-path aliases + double-patch guard | mount read-only into the decode container, `PYTHONPATH=<overlay>`, per-kernel env switch; grep every rank's log for `installed` and the per-decision lines |
| `run_point.sh` | run-automation | one run point: wait both nodes idle -> remove only our exited containers (name-prefix guarded, no `-v`) -> df -> kit `up.sh` -> kit `agentx.sh` -> save every container's docker logs -> docker stop -> compact copy -> `RUN_POINT_DONE` | `run_point.sh <site.env> <run-id>`; one site.env per run, header = "reference + ONE change" |
| `queue_runs.sh` | run-automation | runs site files back-to-back with a guard each; a `STOP_QUEUE` file brakes before the next launch | `queue_runs.sh <prev-tag> <tag>:<site> ...` under `setsid nohup` on the node |
| `guard_run.sh` | run-supervision | arms at "Phase profiling (profiling) started"; every 60 s stops OUR AgentX client if decode logged no `Decode batch` in 300 s or any `HSA_STATUS_ERROR / Memory access fault / Fatal Python error` in 90 s | started by `queue_runs.sh` per run; the wrapper then saves logs and stops the stack |

Not copied (described in the README): the per-shard sender statistics patch in the Mooncake connector (four timing
points, per-minute lines), the GPU-memory byte-verified RDMA probe and the pinned-NIC probe (they wrap the
platform's own preflight module), the RCA counter/gate scripts (teammate's), the engine-internal decode bench and
its kernel/module table generators, the 5-s `/metrics` sampler, the counter-based hang watch (teammate's), the
warm-up py-spy watcher and the launcher patches (role-scoped extra args / env / mounts).

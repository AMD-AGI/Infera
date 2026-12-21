# items/code: the PID-offset launcher change and the three diagnostic tools
The three diagnostic scripts were sanitized after the GLM-5.2 run of 2026-10-10.
The launcher patch is an excerpt with omitted context and abbreviated hunk headers.
Port its changes to the local launcher manually. Do not pass it to `git apply`.
## decode-pid-offset.patch (the lever)
- What: a hunk of the engine launcher (`engine.sh`). (a) `ENGINE_PID_HOST=1` adds `--pid host`. It is refused
  when running inside a managed cluster allocation (`CLUSTER_JOB` set; the original keyed on its job variable),
  because the cluster's docker authorization plugin denies it. (b) `IPC_MODE_LEGACY=1` adds
  `HSA_ENABLE_IPC_MODE_LEGACY=1`. It was kept off: it does not avoid the CLR 201 guard. (c)
  `DECODE_PID_OFFSET=K` wraps the decode command so the container forks and exits K subshells before `exec`.
- Why: the decode rank processes must not share a namespace PID with any prefill rank. Otherwise ROCr's
  `"\0hsa<pid>"` socket bind fails at export, and CLR's same-PID guard returns 201 at import.
- How: set `DECODE_PID_OFFSET=30000` for the leg that starts second. The knobs come from one shared config, so
  both legs always get the same `IPC_MODE_LEGACY`. The image ENTRYPOINT ends in `exec "$@"`, so the wrapper runs
  under it and under `--init`. `exec` keeps the wrapper's PID: only later forks (the rank schedulers) move.
  Cost ~8-13 s per launch.
## pidcensus.sh (bring-up gate)
- What: read-only census run on the node. It prints the namespace PID of every process in `<prefix>-prefill-0`
  and `<prefix>-decode-0` (via `docker exec`), the `@hsa<pid>` abstract sockets in the host netns
  (`/proc/net/unix`), the scheduler rank PIDs per leg, and the verdict line
  `rank-PID overlap prefill/decode: none` (or FAIL).
- Why/How: the pipeline greps for that line and hard-stops before the smoke request if it is missing. Namespace
  PIDs are read from inside the containers because `/proc/<hostpid>` is not visible under a cluster job-exec
  wrapper.
## ipc_sockname.py (export-side micro-test)
- What: hipMalloc 2 MiB + `hipIpcGetMemHandle` in one container (`--network none`). Mode `prebind` first binds
  `"\0hsa<own pid>"`, as a colliding process in another container would.
- Predicted and observed: control rc=0; prebind rc=1 "invalid argument"; prebind + `HSA_ENABLE_IPC_MODE_LEGACY=1`
  rc=0.
## ipc_xcontainer.py.txt (import-side micro-test, the ~60-line repro of the upstream issue draft)
- What: exporter `exp <dir>` (hipMalloc 64 MiB, fill 0x5A, handle to file, wait) and importer `imp <dir>`
  (`hipIpcOpenMemHandle`, verify, write 0xA5, close), in two containers, no PyTorch.
- Observed table (MI355X, ROCm 7.2.0): legacy/private PID (1 == 1) -> 201; legacy/`--pid host` -> rc=0;
  default/private (1 == 1) -> 201; default/`--pid host` -> rc=0; default/private with the exporter offset by
  K=30000 -> rc=0, data correct both ways.

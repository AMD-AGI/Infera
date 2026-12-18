# Shell and harness traps

Completed diagnostic/reproduction procedure and selected observed outputs.

This node is a **pitfall catalogue** for the bash harness that drives PD-disaggregated benchmark rounds (layered config files -> rendered `docker run` per leg -> router -> AgentX client -> metrics samplers -> orchestrator/queue/guard scripts driven over ssh or a cluster remote-exec shim). It applies to any campaign that runs many hour-long rounds unattended, whatever the model. Transferability: **[agnostic]** (bash/zsh/procps semantics); the concrete file names and incidents are **[specific]** to the GLM-5.2 harness.

None of these traps changes model throughput by itself. They cost node-hours and, worse, they **silently change what was measured**: a JSON knob loses its last character, an empty "off" value becomes the default "on" value, an override set before `source` is wiped, a queued run starts from the wrong parent, a server-side rate is averaged over a window that is half idle, or a checker reports "0\n0" and aborts a healthy deployment. Over the GLM-5.2 campaign (2026-09-18 -> 2026-10-28) they were hit repeatedly; the recorded losses include ~30 min of node time (stop that killed its own shell), 30 min (round-name reuse), 70 min unnoticed (driver died on a transport error after A1), a client that died at 89 % of a 1-hour window, and a published prefill compute rate halved (15.7k instead of 30.8k tok/s, teammate run).

## Source and conditions

Original recorded handoff: `shell-harness-traps`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| RDMA map (1p1d samerail) |  |  |
| realacc C40 simulation switch |  |  |
| P8D8 override cleared |  |  |
| P8D8 grep -c checker |  |  |
| same-node C40 zsh :r |  |  |
| triton-idxshare full window | 3613.6 | previous attempt died at 89 % of window |
| 2P1D duration window (teammate) | 30800 | 15.7k shown (wrong window) |
| DCP chain after transport error |  |  |
| dcpx1 NCCL_DEBUG |  |  |
| dcpx8 round-name reuse |  |  |
| llr16 stop self-kill |  |  |
| llr34 queue race |  |  |
| Infera #218 (I05c) pipefail |  |  |

## Procedure

There is no knob to turn. The checks below are a minimum bar that saves node-hours, not a ritual: apply the ones
that fit your harness, adapt them, and do not spend tokens polishing trivia. `items/command` collects the diagnostic
commands; `items/code/shell_guards.sh` has tested helpers and `items/code/selftest.sh` reproduces every trap
(14/14 pass on bash 5.1.16, re-run 2026-10-29 for this handoff).

Suggested procedure:

0. **Analyse before you spend a GPU round.** A round costs ~1 h of two nodes, so when a round looks wrong (odd
   number, failed gate, "FAIL" status), first classify it from artifacts that are already on disk: the rendered
   dryrun / tokdiff, `docker inspect` argv/env, the `server_args` log line, the chain log (STOP lines), the client
   exit code and result JSON. If those show a harness trap (value not received, wrong parent, half-idle window,
   checker false positive), fix the harness and, where possible, regenerate from the existing data instead of
   rerunning (the 2P1D rate was regenerated over the client window). See `## Open directions`.
1. **Render, do not read.** Source the final config chain in a clean shell (`set -a; source ...; set +a`) and print
   every structured value (`RDMA_DEVICE` JSON map, `JSON_MODEL_OVERRIDE_ARGS`, simulation switch, durations) between
   brackets so an empty value is visible: `echo "SIMACC=[${DECODE_SIMULATE_ACC_LEN-UNSET}]"`.
2. **Dryrun + tokdiff against the parent round.** Render both legs' `docker run` argv and env, then diff token by
   token. Every difference should be the one intended variable (this protects attribution). This is what catches inherited debug env
   (`NCCL_DEBUG=INFO`), cleared overrides, dropped mounts and stale header comments.
3. **Audit the live process** after bring-up: `docker inspect` argv/env, `/get_server_info`, the `server_args` log line.
4. **Process control by PID / container name only.** No `pkill -f` / `pgrep -f` with a pattern that appears in your
   own command line (including the remote `bash -c '...'` string and the ssh command line).
5. **Immutable executables.** Run long drivers from a timestamped copy with `setsid nohup ... < /dev/null &` on a
   node that survives control-host loss; to change a running driver write a new file and relaunch; copy a config
   before a live chain could re-source it; freeze a queued run's site file at queue time.
6. **Remote exec.** `ssh -n` (or `< /dev/null`) inside loops and piped sessions; ssh keepalives
   (`-o ServerAliveInterval=30 -o ServerAliveCountMax=1000`) for hour-long channels; after an ambiguous
   "transport error" verify state before relaunching; launches must be idempotent (check-then-start).
7. **Checkers before gates.** Try each automated checker on a known-positive and a known-negative input before letting
   it stop a run: `grep -c` exit codes, `pipefail` + early-exit consumers, word-bounded fatal patterns, TSV last rows,
   window derivation from the client's own timestamps.

Decision rule (correctness of attribution, so worth keeping): explain any rendered argv/env difference beyond the
intended variable before launching; treat a round whose result cannot be confirmed from client exit code + result
JSON as VOID rather than FAIL/PASS.

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.

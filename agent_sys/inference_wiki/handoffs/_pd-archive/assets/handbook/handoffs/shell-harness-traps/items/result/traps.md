# All recorded shell/harness traps (GLM-5.2 campaign, 2026-09-18 -> 2026-10-28)

Group: A config layering / expansion, B process control, C mutable scripts/configs/queues, D remote exec / drivers,
E checkers / log reading. Evidence: exp = observed in a run; code = code read; 2nd = teammate (second-hand).

| # | Date | Grp | Trap | Symptom / cost | Fix | Evidence |
|---|---|---|---|---|---|---|
| 1 | 2026-09-18 | A | bare `}` inside `${RDMA_DEVICE:=...}` | per-GPU JSON map missing its last character; one debugging cycle | explicit `if [[ -z ]]` assignment | exp |
| 2 | 2026-09-18 | A | `MC_TE_FILTERS` defaulting to `$RDMA_DEVICE` | would hand the transport engine a JSON blob where it expects a NIC list | set the NIC list plainly | code |
| 3 | 2026-09-18 | A | `${DECODE_SIMULATE_ACC_LEN-3.61}` vs `:-` | with `:-` an empty "real acceptance" value restores simulated 3.61 | single dash; print `SIMACC=[${DECODE_SIMULATE_ACC_LEN-UNSET}]`, must be `[]` | code |
| 4 | 2026-09-18 | A | `${DSA_TOPK_BACKEND:-aiter}` | clearing it before sourcing yields `aiter` again | clear after the source line | code |
| 5 | 2026-09-19 | A | base config `JSON_MODEL_OVERRIDE_ARGS=""` (plain assignment) | override set before `source` reached the engine empty; hit twice | assign after source; verify by sourcing | exp |
| 6 | 2026-09-23 | A | inherited shell default on a JSON value | extra trailing brace; model launch failed before loading | assign after sourcing | exp |
| 7 | 2026-10-19 | A | `AGENTX_DURATION=3600` hard-coded over a 1800 s window | server-side prefill new-compute 15.7k shown, real 30.8k tok/s | `${AGENTX_DURATION:-3600}`; regenerate over the client window | 2nd |
| 8 | 2026-10-22 | A | `NCCL_DEBUG=INFO` inherited from base | ~24k NCCL INFO lines in DCP decode graph capture (dcpx1); round stopped, rerun | remove; diff env not only argv | exp |
| 9 | 2026-10-22 | A | inherited `PD_DP_RANK_AFFINITY=0` | broke the cross-node dryrun check | overlay clears it before the base | exp |
| 10 | 2026-10-22 | A | env file header comment from the previous round | misleading description | trust the rendered dryrun | exp |
| 11 | 2026-09-22 | A | zsh `:r` in `-v $M:$M:ro` | model path cut to `.../GLM-5` + `o`; router HFValidationError | `-v "${M}:${M}:ro"` | exp |
| 12 | 2026-09-22/23 | B | `pkill -f launch.sh` from a `bash -c` holding the pattern | killed its own shell (twice) | kill by PID / container | exp |
| 13 | 2026-10-14 | B | stop helper `pgrep -f`'d its own pattern (pc64 stop) | killed itself first | container-based stop or `[c]ont_bench` | exp |
| 14 | 2026-10-20/21 | B | `pgrep -f` guard inside `bash -c` | matches its own command line | anchor the pattern | exp |
| 15 | 2026-10-24 | B | `pkill -f "guard_llr.sh llr16"` inside `ssh bash -c '...; docker stop ...'` | shell killed before docker stop; llr16 ran on ~30 min; llr18 cleanup also self-matched (2026-10-25) | explicit PIDs | exp |
| 16 | 2026-10-10 | C | editing a running bash pipeline | waiter crashed (syntax error line 32) | new file + mv / relaunch | exp |
| 17 | 2026-10-12 | C | editing a running pipeline | A1 sampler killed | new file + mv | exp |
| 18 | 2026-10-08 | C | `git rebase` replaced a running NFS script | "Stale file handle"; stop step skipped, containers left | copy script to `/tmp` first | 2nd |
| 19 | 2026-10-12 | C | `mv` over an NFS script running on another node | "Stale file handle"; launch interrupted | never replace an in-use script | 2nd |
| 20 | 2026-10-13 | C | config re-sourced by a live chain (engine.sh, audit) | (avoided) | new node variant made as a copy; overlays append idempotently | exp |
| 21 | 2026-10-26 | C | queue launches next site within 30 s of DONE; site edited after launch | llr34 ran on the llr32 base instead of llr33 | freeze site at queue time; STOP_QUEUE file | exp |
| 22 | 2026-10-22 | C | round name reused while stopped containers exist | STOP at `up`; 30 min lost | unique suffix (dcpx8b, dcpx8c) | exp |
| 23 | 2026-10-13 | C | node/IP/job/ports/image ids/log names hard-coded in chains | retarget = new env file + copied chains; unknown node exits 2; one MODEL for both legs | one per-run env file | code |
| 24 | 2026-10-12 | D | driver on a login host that died | driver died before launching the client | `setsid nohup ... < /dev/null &` on the compute node | exp |
| 25 | 2026-10-21/22 | D | remote-exec "transport error" | drivers / docker-stop wrappers died, clients ran on; chain stopped after A1 unnoticed 70 min; status.tsv FAIL for running benches | retry, accept only clean `State.Running=false`; judge by client exit code + JSON | exp |
| 26 | 2026-10-22 | D | retry loop after the result JSON existed (pd_seq) | would launch a second bench | break if JSON present | exp |
| 27 | 2026-10-21 | D | "transport error" but the command ran | risk of double launch | verify state before relaunching | exp |
| 28 | 2026-10-21 | D | apostrophe inside a single-quoted ssh command | quoting broken | escape or heredoc | exp |
| 29 | 2026-10-21 | D | login host memory eviction (~4 GB); recursive grep over NFS | user evicted / login host hung | short polling commands on login hosts | exp |
| 30 | 2026-10-12/23 | D | ssh inside `while read` / piped session | eats the following input; a decode row never started (teammate) | `ssh -n` or `< /dev/null` | exp + 2nd |
| 31 | 2026-09-23 | D | long ssh channel carrying `docker run` output | client died at 89 % of window, no aggregate (`--rm`, no exit code, not OOM) | ServerAliveInterval=30, CountMax=1000; next run completed 3,613.6 s | exp (one observation) |
| 32 | 2026-10-12 | D | forgotten `DRY_RUN=1` | real stack launched, ~20 min | DRY_RUN mode in launch.sh; recheck before costly commands | 2nd |
| 33 | 2026-10-12 | D | 8 GB engine tmpfs, TP8 decode compile | decode failed to start | `ENGINE_TMPFS_SIZE=32g` | 2nd |
| 34 | 2026-10-12 | D | cache dirs created by container root | user mkdir failed; ~6 min | chown after seeding the cache | 2nd |
| 35 | 2026-09-19 | E | `grep -c ... \|\| echo 0` | `0\n0`, healthy deployment aborted | `; true` + `\| tail -1` | exp |
| 36 | 2026-09-19 | E | metrics merge | all-zero 3 s scrape overwrote a good one | keep non-zero / latest valid | exp |
| 37 | 2026-09-19 | E | sampler after a SyntaxError | header-only CSV shipped | test sampler before the run | exp |
| 38 | 2026-10-27 | E | `pipefail` + early-exit consumer (Infera #218, I05c) | valid Mooncake artifact rejected (SIGPIPE) | fix: 11 real-ELF cases pass; unpatched 9 failed / 2 controls passed; full image not rebuilt | exp |
| 39 | 2026-09-18 | E | `docker logs --tail 300 \| grep -c 'Decode batch'` | read 0: window was all /metrics polling | grep whole log / since timestamp | exp |
| 40 | 2026-09-18 | E | `Traceback\|CRITICAL\|fault` | 51 hits, all inside `default` | word-bounded patterns | exp |
| 41 | 2026-09-18 | E | `error` in AgentX console | 24 hits were `errors=0` fields; 12 startup errors were optional import probes | match signatures, not words | exp |
| 42 | 2026-09-18 | E | `stop.sh` "cleanup completed with errors" | printed even on clean teardowns | verify containers and rocm-smi | exp |
| 43 | 2026-10-10 | E | benign pre-stop error treated as fatal; empty `docker inspect` over the shim | "STOP at pre-stop"; decode "exited" false negative | judge by running containers; retry inspect | exp |
| 44 | 2026-10-10 | E | census STOP on "Traceback 0/4" | was `health_generate` TimeoutError during bring-up | gate on non-health-check Tracebacks | exp |
| 45 | 2026-10-22 | E | mounts TSV without trailing newline | last row silently dropped | `read ... \|\| [[ -n $a ]]`; end files with newline | exp |
| 46 | 2026-10-22 | E | prefill MTP vs live audit / agentx_env checks | checks failed until taught to expect EAGLE on prefill | update audits with the shape | exp |
| 47 | 2026-10-22 | E | orchestrator reading only status.tsv | missed a chain STOP (no fail line) | watch the chain log for STOP | exp |
| 48 | 2026-10-24 | E | guard v1 armed during warm-up | stopped llr9b (decode logs no batch lines during max_tokens=1 warm-up) | v2 arms after profiling starts | exp |

Rows 2, 9, 10, 18-19, 28-29, 32-34, 48 come from the same sources as the atoms (opened for this handoff) but
are details beyond the atom summaries.

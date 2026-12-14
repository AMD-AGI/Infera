# Shell and harness traps

## Purpose

This node is a **pitfall catalogue** for the bash harness that drives PD-disaggregated benchmark rounds
(layered config files -> rendered `docker run` per leg -> router -> AgentX client -> metrics samplers ->
orchestrator/queue/guard scripts driven over ssh or a cluster remote-exec shim). It applies to any campaign
that runs many hour-long rounds unattended, whatever the model. Transferability: **[agnostic]** (bash/zsh/procps
semantics); the concrete file names and incidents are **[specific]** to the GLM-5.2 harness.

None of these traps changes model throughput by itself. They cost node-hours and, worse, they **silently change
what was measured**: a JSON knob loses its last character, an empty "off" value becomes the default "on" value,
an override set before `source` is wiped, a queued run starts from the wrong parent, a server-side rate is averaged
over a window that is half idle, or a checker reports "0\n0" and aborts a healthy deployment. Over the GLM-5.2
campaign (2026-09-18 -> 2026-10-28) they were hit repeatedly; the recorded losses include ~30 min of node time
(stop that killed its own shell), 30 min (round-name reuse), 70 min unnoticed (driver died on a transport error
after A1), a client that died at 89 % of a 1-hour window, and a published prefill compute rate halved
(15.7k instead of 30.8k tok/s, teammate run).

Takeaway for a new model: **the setting written in a config file is not the setting the engine received, and
the status line a driver printed is not the state of the run.** Verify by sourcing the final config and reading
values back, by diffing the rendered launch command token-by-token against the parent round (dryrun + tokdiff),
by inspecting the live container argv/env, and by judging completion from artifacts (client exit code, result
JSON), never from a driver's log line. Kill by PID, run drivers from immutable copies, freeze queued configs.

## Tree position

- Parent handoff: `ops` - Operations: bring-up, images, nodes, hygiene.
- Ancestors: `root` - PD-disaggregated AgentX throughput tuning knowledge tree.
- Child handoffs: none (leaf).
- Inline sub-nodes: none in the tree; this handoff groups its 27 unique evidence atoms into five subsections
  (A config layering and parameter expansion, B process control, C mutable scripts/configs/queues,
  D remote exec and long-lived drivers, E checkers and log reading).
- Tree edges: none recorded for this node in tree.final.
- Related nodes (not tree edges, for navigation): `live-config-verification` (prove the knob reached the process),
  `one-variable-discipline` (dryrun + token diff + ledger), `run-supervision` (guards, patrols),
  `shared-host-safety` (delete/stop rules), `storage-host-limits` (login-host and NFS limits),
  `agent-team-ops` (orchestrators: disk check -> launch -> A1 -> stop).

## How to run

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

## Result

These are incidents, not throughput levers. Each row: what happened on GLM-5.2, measured cost, fix, evidence class.
Full table (48 rows from the 27 unique atoms and their sources): `items/result/traps.md`.

| Label (date) | Trap | Measured effect / cost | Fix | Status | Evidence |
|---|---|---|---|---|---|
| RDMA map (2026-09-18) | bare `}` inside `${RDMA_DEVICE:=...}` | per-GPU JSON map lost its last character; one debugging cycle | explicit `if [[ -z ${RDMA_DEVICE:-} ]]` assignment | fixed | experiment |
| expert8 bring-up (2026-09-23) | inherited shell default on `JSON_MODEL_OVERRIDE_ARGS` | extra trailing brace; model launch failed before loading | assign JSON after sourcing | fixed | experiment |
| realacc C40 (2026-09-18) | `${X:-3.61}` vs `${X-3.61}` | with `:-` an empty "real acceptance" value silently restores simulated 3.61 | single dash + self-check prints `SIMACC=[]` | info | code-read |
| P8D8 sweep (2026-09-19) | base config assigns `JSON_MODEL_OVERRIDE_ARGS=""` unconditionally | index_share=false set before `source` reached the engine empty; hit twice | assign after the `source` line; verify by sourcing | fixed | experiment |
| P8D8 orchestrator (2026-09-19) | `grep -c ... \|\| echo 0` | value `0\n0` aborted a healthy deployment | `; true` and `\| tail -1` | fixed | experiment |
| same-node C40 (2026-09-22) | zsh `:r` modifier in `-v $M:$M:ro` | model path cut to `.../GLM-5` + `o`; router died (HFValidationError) | quote `-v "${M}:${M}:ro"` | fixed | experiment |
| same-node C40 (2026-09-22/23) | `pkill -f launch.sh` from a `bash -c` holding the pattern | killed its own shell, twice | kill by PID / container | info | experiment |
| triton-idxshare full (2026-09-23) | ssh channel carrying `docker run` output | client died at 89 % of window, no aggregate | `ServerAliveInterval=30 ServerAliveCountMax=1000`; next run completed 3,613.6 s | fixed (one observation) | experiment |
| v0.5.21 C44 (2026-10-10/12) | editing a running bash pipeline; login host died | waiter crashed (syntax error line 32); a driver died before launching the client | new file + mv / relaunch; `setsid nohup ... < /dev/null &` on the node | fixed | experiment |
| prefill-mem rounds (2026-10-13/14) | config re-sourced by a live chain; self-matching stop helper | edit avoided by copy; stop helper killed itself | version configs by copy; container-based stop | info | experiment |
| teammate 2P1D (2026-10-19) | `AGENTX_DURATION=3600` hard-coded over a 1800 s warm window | server-side prefill new-compute 15.7k shown instead of 30.8k tok/s | `${AGENTX_DURATION:-3600}`, regenerate over the client window | fixed | second-hand (teammate) |
| DCP rounds (2026-10-21/22) | remote-exec "transport error" | drivers died, clients kept running; a chain stopped after A1 unnoticed 70 min; `status.tsv` FAIL rows for running benches; a retry loop would have launched a 2nd bench after the result JSON existed | retry until clean "not running"; judge by client exit code + JSON; break if JSON present | fixed | experiment |
| dcpx1 (2026-10-22) | `NCCL_DEBUG=INFO` inherited from base config | ~24k NCCL INFO lines during decode graph capture; round stopped, rerun | remove debug env; diff env, not only argv | fixed | experiment |
| dcpx8 (2026-10-22) | round name reused while stopped containers exist | harness STOPPED at `up`; 30 min lost | unique rerun suffix (dcpx8b, dcpx8c); orchestrator watches chain log for STOP | fixed | experiment |
| llr16 (2026-10-24) | `pkill -f '<pattern>'` inside `ssh bash -c '...<pattern>...; docker stop ...'` | shell killed before `docker stop`; ~30 min lost | stop by PID | fixed | experiment |
| llr34 (2026-10-26) | site file edited after the queue launched it (launch within 30 s of the previous run's DONE) | llr34 ran on the llr32 base, not llr33 (still one variable vs llr32) | freeze site at queue time; record actual parent; STOP file before next launch | info | experiment |
| Infera PR #218 "I05c" (2026-10-27) | `set -o pipefail` + early-exiting consumer | valid Mooncake build artifact rejected (SIGPIPE) | fixed check: 11 real-ELF cases pass; unpatched 9 failed / 2 controls passed; full image not rebuilt | fixed (ready for review) | experiment |

Run labels: llr16/llr32/llr33/llr34 are runs of the throughput campaign queue (llr37 = the later best stack);
dcpx1/dcpx8 = cross-node DCP4-decode rounds; "I05c" = item id in the patch inventory. Noise band and replicate
count do not apply (no throughput deltas are claimed here); most incidents are single observations.

## Environment

See `items/env/environment.md`. Harness: bash scripts on NFS (`${KIT_DIR}`), launched from a control/login host
(zsh interactive shell) into compute nodes via plain ssh or a cluster remote-exec shim; one `docker run` per leg
with `${IMAGE}` (SGLang v0.5.19/v0.5.21/v0.5.22-based ROCm images + local patches over the campaign), Mooncake
RDMA KV transfer, AgentX client in a node-side container writing to NFS. Trap reproductions in `items/code`
ran on GNU bash 5.1.16, zsh 5.8.1, procps-ng 3.3.17 pgrep.

## Watch out

- **Parameter expansion.** Never put JSON (any `}`) inside `${VAR:=...}` / `${VAR:-...}`; know `:-` (empty -> default)
  vs `-` (empty stays empty) when a harness uses empty as "off"; a plain assignment in an inherited config wipes
  anything set before `source`; a hard-coded value in a shared config overrides the caller (use `${VAR:-x}`).
- **zsh.** Unquoted `$M:...` in zsh applies history modifiers (`:r`, `:h`, `:t`); quote every variable in mounts.
- **Self-matching kills.** `pkill -f` / `pgrep -f` match every process whose command line contains the pattern,
  including your own `bash -c`, the ssh carrying it and the orchestrator that wrote it. The `[c]ont_bench`
  bracket trick only helps if the plain string appears in no ancestor command line (checked here: a sibling
  command in the same parent string made it match again).
- **Mutable executables.** bash reads scripts incrementally: editing, `mv`-replacing over NFS, or `git rebase` of a
  running script breaks it (syntax error, read EOF, "Stale file handle"; cleanup then never runs). Configs re-sourced
  mid-run by a live chain are just as live. A queued site file is read at launch time, not at queue time.
- **Remote exec.** An ssh inside `while read` or a piped session eats the following input (use `-n`); a
  "transport error" does not mean the command did not run; hour-long channels need keepalives; client containers
  run with `--rm` leave no exit status for a post-mortem; a login host can die and take un-detached drivers with it;
  login hosts evict users above ~4 GB and a recursive grep over NFS hung one.
- **Checkers.** `grep -c` prints 0 and exits 1; `pipefail` + `grep -q`/`head` gives exit 141 on valid input;
  `fault` matches `default`, `error` matches `errors=0`; a tail window of 300 lines can be all `/metrics` polling
  (decode liveness read 0); startup "errors" were optional import probes; `stop.sh` prints "cleanup completed with
  errors" on clean teardowns; an empty `docker inspect` over the shim read as "exited"; `health_generate`
  TimeoutError Tracebacks during bring-up tripped a census gate; a TSV without a trailing newline drops its last
  row; an all-zero scrape overwrote a good one in a metrics merge; a sampler shipped a header-only CSV after a
  SyntaxError.
- **Harness state.** Stopped (not removed) containers block a round name; node, IP, job, ports, image ids and log
  names were hard-coded in chain copies (retargeting a round = new env file + copied chains); a `DRY_RUN` mode
  forgotten once launched a real stack (~20 min, teammate); 8 GB engine tmpfs filled during TP8 decode compile
  (`ENGINE_TMPFS_SIZE=32g`, teammate); container-root-created cache dirs blocked the user (teammate).
- **Evidence limits.** Every incident is a single observation unless stated; the ssh keepalive "fix" is one
  completed run after one failure, not a diagnosis (the dropped channel was suspected, not shown). Teammate items
  are second-hand. None of these traps was shown to affect a published throughput number other than the teammate's
  2P1D duration window (corrected and regenerated) and the llr34 parent (still one variable vs its actual parent).

## Open directions

- **Not isolated.** The client death at 89 % of the window: the dropped ssh channel was suspected, not shown; the
  keepalive "fix" is one completed run. The remote-exec "transport error" was worked around (retry, judge by
  artifacts), its cause was not found. Infera PR #218 (I05c) passed 11 CPU cases but the full image was not rebuilt.
  A `pgrep -f` guard reporting "running" for a gone process is an inference, not observed.
- **Could flip elsewhere.** The traps are bash/zsh/procps/ssh semantics, so they carry over to any shell harness;
  the concrete costs depend on this harness (layered `source`d configs, NFS scripts, a cluster exec shim). A
  harness that does not build launches from layered shell defaults, or a cluster without the shim, would meet a
  different subset (inference).
- **If trap-fixing stalls** (the same class keeps recurring): rely on the structural checks rather than more ad hoc
  fixes: `live-config-verification` (prove the knob reached the process), `one-variable-discipline` (dryrun +
  tokdiff + ledger), `run-supervision` (artifact-based guards). Moving configs out of shell defaults is an untried
  option (inference).
- **Cheap analysis before a rerun** on a new model: read the harness code path that sets the value (here the base
  config's unconditional `JSON_MODEL_OVERRIDE_ARGS=""`, the overlay -> base `source` order, the queue launcher's
  30 s window, the retry loop that must break when the result JSON exists); search the harness repo's PRs/issues
  (GLM-5.2 example: Infera #218 for pipefail/SIGPIPE in the Mooncake build check); read the rendered dryrun,
  `docker inspect`, `/get_server_info`, the chain log and the client window timestamps. If these show the value
  never reached the engine or the window was mis-derived, the rerun's question changes (fix first, or regenerate
  from the data you have); if they match the parent except for the intended variable, the result stands and no
  rerun is needed for harness reasons.

## Sub-items

### A. Config layering and parameter expansion

- **Brace inside `${VAR:=...}`** (2026-09-18 RDMA map; 2026-09-23 expert8). bash ends the expansion at the first
  unquoted `}`: `: ${R:={"0":"ionic_2","1":"ionic_3"}}` yields `{0:ionic_2,1:ionic_3` (reproduced here).
  The harness fix: `if [[ -z "${RDMA_DEVICE:-}" ]]; then RDMA_DEVICE='{"0":"ionic_2",...}'; fi`. A related layering
  trap in the same config: `MC_TE_FILTERS` defaulted to `$RDMA_DEVICE`, which would have handed the transport engine
  the JSON blob where it expects a device list; set it plainly to the NIC list.
- **`:-` vs `-`.** `DECODE_SIMULATE_ACC_LEN="${DECODE_SIMULATE_ACC_LEN-3.61}"`: unset -> 3.61 (simulation on);
  `DECODE_SIMULATE_ACC_LEN=` (empty) -> engine skips the simulated-acceptance env block (real acceptance). With `:-`
  the empty value silently restores 3.61 and a correctness run becomes a timing run. Conversely
  `${DSA_TOPK_BACKEND:-aiter}` restores `aiter` when the caller clears it before sourcing; clear it after.
- **Plain assignments clear overrides.** The base config assigned `JSON_MODEL_OVERRIDE_ARGS=""` unconditionally, so
  `{"index_share_for_mtp_iteration":false}` set before the `source` reached the engine empty. Hit twice; caught only
  by sourcing and reading back, not by reading the file. Rule: overlay files assign such values after their `source`
  line, and overlays append flags idempotently because they are sourced more than once.
- **Hard-coded values in shared configs** (teammate, second-hand). `AGENTX_DURATION=3600` overrode a 1800 s warm
  window; the server-side table averaged 60 min with the second half idle and showed prefill new-compute 15.7k
  instead of 30.8k tok/s. Fixed to `${AGENTX_DURATION:-3600}` and regenerated over the client window. Same session:
  a -13.6 % throughput gap (24,958 vs 28,900) came almost entirely from shorter mean input (105.1k vs 122.6k) at equal
  request rate (3.77 vs 3.74/s) - check the mix before blaming the stack.
- **Inherited debug env.** Base config set decode `NCCL_DEBUG=INFO`; DCP graph capture logged ~24k lines (dcpx1);
  removed. An inherited `PD_DP_RANK_AFFINITY=0` broke the cross-node dryrun check; the overlay clears it before the base.
- **Stale comments.** An env file header described the previous round; trust the rendered dryrun.
- **zsh history modifiers.** `-v $M:$M:ro` in zsh: `:r` stripped the "extension" of the model path. Quote always.

### B. Process control

- `pkill -f launch.sh` from a `bash -c` whose command line contained `launch.sh` killed itself (twice, 2026-09-22/23).
- A stop helper that `pgrep -f`'d its own pattern killed itself first (2026-10-14, pc64 stop); fix: container-based
  stop or a bracketed pattern (`[c]ont_bench`).
- `pkill -f "guard_llr.sh llr16"` inside `ssh bash -c '...; docker stop ...'` killed the shell before `docker stop`;
  llr16 kept running ~30 min (2026-10-24). llr18 cleanup matched its own `bash -c` too. Later practice: resolve and
  kill explicit PIDs, or stop by exact container name.
- A `pgrep -f` guard inside `bash -c` matches its own command line (2026-10-20/21); anchor the pattern or check by
  container name. (Inference: such a guard can report "running" for a process that is gone.)

### C. Mutable scripts, configs and queues

- Editing a running bash pipeline in place crashed it (2026-10-10 waiter: syntax error line 32; 2026-10-12 A1 sampler
  killed). Fix: write a new file and `mv`, or better, relaunch from a new copy.
- Teammate (second-hand): `run_unattended.sh` replaced on NFS by a `git rebase` mid-run -> "Stale file handle", the
  stop step never ran and containers were left; a `mv` over an NFS script running on another node did the same.
  Fix: copy the script to node-local `/tmp` before executing.
- A live chain re-sources its config chain (engine.sh, audit); a new node variant was made as a copy of the config
  rather than an edit because chains were live on the original.
- Queue race: the run queue launches the next site within 30 s of the previous run's DONE marker; a site file edited
  after that runs the old content (llr34 ran on the llr32 base). A `STOP_QUEUE` file stops the queue before the next
  launch. Record each run's actual parent from what ran.
- Round names: stopped containers of a previous attempt block reuse of the name (dcpx8 -> dcpx8b -> dcpx8c).
- Retargeting a round to another node needed a new env file (node, IP, job, round) plus copies of chain drivers,
  because chains sourced their env file and hard-coded log names, container greps and literal engine ports; an
  unknown node exits 2 from the image-id case; `MODEL` is set once in the base, so per-leg `--model-path` was not
  supported (code read of the harness).

### D. Remote exec and long-lived drivers

- A login host died (2026-10-12) and took a driver with it before it launched the client: drivers now run on the
  compute node with `setsid nohup ... < /dev/null &`, the client in a node-side container writing to NFS.
- Remote-exec "transport error" (2026-10-21/22): drivers, chain drivers and `docker stop` wrappers died while client
  containers kept running; drivers now retry and accept only a clean "not running" (`State.Running=false`).
  The command may have run even when the error is printed: verify before relaunching (idempotent launches).
- An ssh inside a `while read` loop or a piped interactive session reads stdin and swallows the following commands
  (a teammate's preflight loop only checked the first node and the decode row was never started); use `ssh -n`.
- An apostrophe inside a single-quoted ssh command string breaks quoting.
- Long ssh channels: add `ServerAliveInterval=30 ServerAliveCountMax=1000`; keep client exit status (no `--rm`).
- Login hosts evict users above ~4 GB; a recursive grep over the NFS share hung a login host: poll with short commands.

### E. Checkers and log reading

- `grep -c` prints `0` and exits 1, so `$(grep -c X f || echo 0)` is `0\n0`; an orchestrator aborted a healthy
  deployment on it. Fix: `$(grep -c X f; true)` and `| tail -1`.
- `set -o pipefail` with an early-exiting consumer (`grep -q`, `head`) returns 141 on valid input: Infera PR #218
  fixes the Mooncake build artifact check (11 real-ELF cases pass; unpatched 9 failed / 2 controls passed).
- Word boundaries: 51 hits for `Traceback|CRITICAL|fault` were all inside `default`; 24 `error` hits in the AgentX
  console were `errors=0` field names; 12 startup errors were optional import probes.
- `docker logs --tail 300 | grep -c 'Decode batch'` read 0 because the window was all `/metrics` polling; AgentX
  warm-up requests are max_tokens=1, so decode batch lines start only at profiling (a guard armed during warm-up
  stopped a healthy run; v2 arms after profiling starts).
- `stop.sh` prints "cleanup completed with errors" on clean teardowns: verify containers and `rocm-smi` instead; a
  benign pre-stop error must not be fatal (judge by running containers).
- Gates must match failure signatures precisely: a census STOP on "Traceback 0/4" was `health_generate`
  TimeoutError during bring-up; prefill MTP failed the live audit until the audit expected EAGLE on prefill.
- Status files lie by omission: `status.tsv` showed FAIL for a running bench and had no line when the chain STOPPED;
  watch the chain log for STOP. A retry loop must stop if the result JSON already exists (pd_seq double-bench bug).
- Data plumbing: a mounts TSV without a trailing newline silently drops its last row; an all-zero 3 s scrape
  overwrote a good one in a metrics merge; a sampler shipped a header-only CSV after a SyntaxError.

## Sources

- pack-up 1p1d-samerail-c32-c40 (2026-09-18), notes §1 (RDMA map), §5 (log grep), §7 (simulation switch)
- pack-up agentx-c40-realacc (2026-09-18), notes §1/§10, REPRODUCE §3 (SIMACC self-check)
- pack-up mtp-garbled-decode-rootcause (2026-09-18), notes §8
- pack-up agentx-t2sweep-simacc (2026-09-20), scripts config base/full (comments on brace and source order)
- pack-up p8d8 agentx-sweep (2026-09-20), notes §6/§9, REPRODUCE §3, analysis config_design §MTP
- pack-up expert8-pd (2026-09-24), notes "JSON source-order failure"
- pack-ups samenode-p4d4 agentx-c40 (2026-09-22) and samenode-triton-idxshare c40-full (2026-09-23), notes, REPRODUCE §5, working_process round 3
- pack-up samenode-v0521 C44 (2026-10-10), analysis poll and working_process R016/R020
- pack-up v0521-1p1d C44 (2026-10-12), notes §3, working_process R056
- pack-ups v0521-prefill-kv-bottleneck / prefill-complete / prefill-mem-hicache-policy (2026-10-14), notes "Harness gotchas", gotchas §6, research res_harness (b)/(e)
- pack-ups v0521-g4tune-xfer (2026-10-20) notes §5, v0521-baseline-xnode-g3g4 (2026-10-22) notes §8
- pack-up dcp4-pd (2026-10-22), notes §4/§5; pack-ups dcpx-xnode-dcp4decode (2026-10-22) notes §4, REPRODUCE §2; dcpx-pack-fix-best (2026-10-23); ppdc-pp4-dcp4 (2026-10-23) notes
- pack-ups llrepro-atomdyn-tune (2026-10-25) notes §8, llrepro-k3-fp8-gemm-mem (2026-10-27) notes, llrepro-c104-tail (2026-10-28) queue script
- patch inventory (2026-10-27), PR status table row I05c (Infera #218)
- debug ledger (poll log) entries 2026-10-14, 2026-10-22, 2026-10-24, 2026-10-25
- teammate notes: P8D4 alignment result (2026-10-08), R2 4k validation report (2026-09-24), 3P1D TP4/TP8 review and handoff (2026-10-12), 2P1D status log (2026-10-19), prefill custom-AR readme (2026-10-23)

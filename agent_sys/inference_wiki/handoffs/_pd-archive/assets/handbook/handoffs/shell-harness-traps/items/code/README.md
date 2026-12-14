# items/code - tested helpers for the shell traps

What: `shell_guards.sh` (sourceable bash helpers) and `selftest.sh` (reproduces each trap, then checks the helper).
Why: every helper corresponds to a trap that cost node time or silently changed what was measured on GLM-5.2
(see README "Sub-items"). They are written for this handoff, not copied from the GLM-5.2 harness, which fixed the
same traps inline.
How: `source shell_guards.sh` in the harness; run `bash selftest.sh` once on the target hosts (bash >= 4.3,
procps pgrep, /proc). Result on GNU bash 5.1.16 / procps-ng 3.3.17, 2026-10-29: 14 pass, 0 fail.

| Helper | Trap it avoids |
|---|---|
| `set_default_json VAR '<json>'` | bare `}` inside `${VAR:=...}` drops the last character |
| `count_matches PATTERN FILE` | `grep -c ... \|\| echo 0` yields `0\n0` |
| `grep_fatal FILE` | `fault` inside `default`, `errors=0`, health_generate Tracebacks during bring-up |
| `pids_of_cmd PATTERN` | `pgrep -f` / `pkill -f` matching your own shell and its ancestors (inspect, then kill explicit PIDs) |
| `run_from_copy SCRIPT DIR ARGS` | editing / replacing a running script; driver death with the control host |
| `read_tsv FILE` | last TSV row without trailing newline silently dropped |
| `contains_text PATTERN CMD ...` | `pipefail` + early-exiting `grep -q` returns 141 on valid input |

Limits: `pids_of_cmd` excludes the caller's ancestors and its direct transient subshells; other processes whose
command line contains the pattern (e.g. an editor, a sibling orchestrator) are still listed - inspect before killing.

# jsonl_score.py - re-score an AgentX run from the per-request jsonl

What: recomputes the AgentX throughput score when the summary `agentx_conc<C>.json` was not written (here: the
shared filesystem hit its quota at the end of run llr21, 2026-10-25). Score = sum of input + output tokens of
profiling-phase, non-cancelled records / (last request_end - first request_start) / n_gpus. Also prints TTFT p50/p90,
mean ISL, the record count and the number of unparsable lines (e.g. NUL-filled lines from a quota hit).

Why: an EDQUOT event can drop the summary JSON while the per-request jsonl survives; without a re-scorer the run is
lost.

How: `python3 -I jsonl_score.py ${RUN_DIR}/.../profile_export.jsonl 8`. Validate it first on runs that have the
official JSON: on GLM-5.2 it reproduced llr14 43,043 and llr19 42,659 exactly; llr21 was then recomputed as 42,983.
If `bad lines` > 0, records were lost: the number is UNOFFICIAL and not comparable (rerun). The official scorer of
the benchmark may differ in details for other workloads; re-validate per benchmark version.

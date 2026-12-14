# items/code - what each file is, why it exists, how to use it

Desensitized copies of scripts that ran in the GLM-5.2 campaign (paths, hosts and user tags removed; logic unchanged).

| file | origin | what | how |
|---|---|---|---|
| `dtrace_graph_launch.py` | a teammate (second-hand tool) | per `hipGraphLaunch` kernel count / kernel ms / span for draft, verify, draft_extend (3 launches per step), eager kernels, GPU busy, top kernels per graph | `python3 -I dtrace_graph_launch.py TRACE.json.gz 25` — run FIRST on every decode trace; "launches with 0" > 0 = graph interior not recorded |
| `dtrace_cat.py` | a teammate (second-hand tool) | verify-graph ms/step by category (MoE GEMM, MoE misc, aiter all-reduce, NCCL, sparse MLA, indexer, dense GEMM, norm, other) per DP-rank trace + one verify launch's kernel sequence | `python3 -I dtrace_cat.py rank0.json.gz rank1.json.gz ...`; produced the 55.6 ms step breakdown; rewrite CATS for a new model |
| `trace_step_breakdown.py` | leader | kernels attributed to `step[VERIFY/DRAFT/DECODE/EXTEND]` CPU spans via launch correlation; regex categories with `--cat` overrides; uncategorized-top list; GPU-annotation cross-check | `python3 -I trace_step_breakdown.py TRACE.json.gz --top 15`; validated 23.57 vs 23.58 ms; produced the DCP4 70.6 ms verify breakdown |
| `kineto_gaps.py` | leader | every GPU idle gap > 1 ms with the CPU launch of the gap-ending kernel, previous sync, enclosing annotations; launch->start latency | `python3 -I kineto_gaps.py TRACE.json.gz`; found "gap A" (8.5-10 ms/step) on the v0.5.21 fresh stack |
| `node_probe1s.sh` | leader | 1-s NIC hw counters per rail, per-core CPU, rocm-smi every 10 s, `top -H` | `node_probe1s.sh <outprefix> 120` on both nodes in the steady window |

Not copied (see the linked handoffs): `/metrics` sampler + Little's-law residence (pdx:bottleneck-localization), log
parsers `bneck` / `decode_stats_dcp` / `step_quantiles` (pdx:analysis-toolkit), `hipxfer_trace.c` LD_PRELOAD shim and
`xferprobe.sh` / `xsum.py` (pdx:tools), the teammate's `prefill_pp_critical.py` PP ring tool and `dp_comm_bench.py`
(a teammate's clone; described in the README), the llr7r analysis scripts (step anatomy, PP stage busy, sync stacks).

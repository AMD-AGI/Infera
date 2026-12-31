# DeepSeek-V4.1 Flash vLLM shortest-prefill-first and connector lookahead at C896

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:scheduling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Compare prefill queue ordering and connector lookahead at C896.

## Run and environment

DeepSeek-V4.1 Flash vLLM on MI355X, same-node C896 B/020 and B/040. The reported timing used simulated acceptance 3.26. The k01 native gate was separate.

Original run identities: `B/020 cr-020-k01-spfla-c896-1202T1105`, `B/040 baseline rerun`.

## Results

B/020 k01 661,359 tok/s/GPU, TTFT p50/p90 2.21/5.03 s versus B/040 658,755 tok/s/GPU, 2.43/9.73 s (p90 −48.3%).

Comparison: Same-node B/020 vs B/040. The Handoff covers the retained B-series comparison.

Validation: Separate k01 GATE reported GSM8K .975, needles all correct and lookahead known=128–228 (LOG lines 306). B/020 GATE=0 carried prior qualified configuration; actual run rc=0.

### Retained output and validation examples

- [001-compare.txt](content/items/artifacts/001-compare.txt)
- [004-steplog.txt](content/items/artifacts/004-steplog.txt)
- [005-summary.txt](content/items/artifacts/005-summary.txt)
- [007-compare.txt](content/items/artifacts/007-compare.txt)
- [010-steplog.txt](content/items/artifacts/010-steplog.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [015-004-k01-gate.sh](content/items/artifacts/015-004-k01-gate.sh)

## Reproduction

Compare B/020 and B/040 on the same node. Examine lookahead engagement, median and p90 TTFT, slow steps and KFD counters. Check the separate k01 native probe.

The k01 arm (014-k01-pspf-la.sh) mounts p_spf through EXTRA_INSTR and sets VPD_P_SPF=1 VPD_P_SPF_LOOKAHEAD=1. 016-p_spf.pth and 017-p_spf.py are the source revision's files from the run's work tree, committed before the k01 gate and unchanged since. The p_spf.pth file imports the module when Python starts, and the module patches the scheduler and the UMBP connector only when VPD_P_SPF=1. p_spf.py records its differences from vllm#66705.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [dsv41-decode-workspace-e06b/001-c30-dmnbt-np.sh](../dsv41-decode-workspace-e06b/content/items/artifacts/001-c30-dmnbt-np.sh)
- [014-k01-pspf-la.sh](content/items/artifacts/014-k01-pspf-la.sh)
- [015-004-k01-gate.sh](content/items/artifacts/015-004-k01-gate.sh)
- [016-p_spf.pth](content/items/artifacts/016-p_spf.pth)
- [017-p_spf.py](content/items/artifacts/017-p_spf.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [dsv41-decode-workspace-e06b/001-c30-dmnbt-np.sh](../dsv41-decode-workspace-e06b/content/items/artifacts/001-c30-dmnbt-np.sh) (line 4) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [014-k01-pspf-la.sh](content/items/artifacts/014-k01-pspf-la.sh) (line 7) |
| `WIKI_PATH_003` | `source ${WIKI_PATH_003}` | [015-004-k01-gate.sh](content/items/artifacts/015-004-k01-gate.sh) (line 2) |

## Limitations

The score difference is small relative to historical variability. The observed change is in tail latency.

Detailed A/050 raw directory and separate burst gate result file are absent; B/020 and B/040 original run summaries/compare/step metrics survive. Reconstruct B comparison only and retain A/050 as source-qualified corroboration.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-compare.txt](content/items/artifacts/001-compare.txt)
- [002-kfd-evictions.txt](content/items/artifacts/002-kfd-evictions.txt)
- [003-slow-steps.txt](content/items/artifacts/003-slow-steps.txt)
- [004-steplog.txt](content/items/artifacts/004-steplog.txt)
- [005-summary.txt](content/items/artifacts/005-summary.txt)
- [007-compare.txt](content/items/artifacts/007-compare.txt)
- [008-kfd-evictions.txt](content/items/artifacts/008-kfd-evictions.txt)
- [009-slow-steps.txt](content/items/artifacts/009-slow-steps.txt)
- [010-steplog.txt](content/items/artifacts/010-steplog.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [dsv41-decode-workspace-e06b/001-c30-dmnbt-np.sh](../dsv41-decode-workspace-e06b/content/items/artifacts/001-c30-dmnbt-np.sh)
- [014-k01-pspf-la.sh](content/items/artifacts/014-k01-pspf-la.sh)
- [015-004-k01-gate.sh](content/items/artifacts/015-004-k01-gate.sh)
- [016-p_spf.pth](content/items/artifacts/016-p_spf.pth)
- [017-p_spf.py](content/items/artifacts/017-p_spf.py)

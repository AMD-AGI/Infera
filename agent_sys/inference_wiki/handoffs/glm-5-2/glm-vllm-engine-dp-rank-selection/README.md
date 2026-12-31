# GLM-5.2 vLLM engine-side decode DP rank selection versus router selection

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:load-balance` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `parallel:dp` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Historical record: compare router-selected decode ranks with vLLM engine rank selection under the unmerged Infera #250 switch. It cannot be rebuilt from the Wiki alone.

## Run and environment

GLM-5.2 vLLM v0.34, MI355X P4D4 DP4 decode, Nov 23, C104, 3600s. Original route-based rank selection vs vLLM local engine rank balancing. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a2`, `a3`, `f1`, `f2`, `m14`, `J3`.

## Results

a2→a3 same-node C104: busiest/mean rank running p50 1.28→1.13, busiest running p50 18→16, FULL step median 48→47ms, ITL p50 16.2→15.6ms (−3.7%), p90 17.9→17.0ms. Fitted busiest-rank imbalance 2.95→1.86ms/step. Whole score 51,572→52,144 (+1.1%) within noise. Costs in the same pair: the share of samples with a decode rank above 95% KV rose from 42% to 53%, decode waiting rose slightly and TTFT p90 rose from 7.59 to 9.27 s. U28 additional f1 measured request-balance improvement (1.19/1.40) but net score −0.8% with 4% less KV.

Comparison: Exact a3 = a2 + INFERA_VLLM_DP_ENGINE_LB=1, same node and unchanged arithmetic; no new numeric gate per original policy. f1/f2/J3 confirm rank-balance effect on earlier configs; full score results mixed and m14 cross-node.

Validation: a2 independent real gate smoke 6/6 GSM8K 197/200 needle 32/32 long 31/32 AL 3.455. U28 Python 3058/3054 passed and vLLM 0.34 in-container DP identity tests 4/4, verified routing header behavior. a3 3600s full score, 12,590 completed /11 dropped, original routing-only gate inheritance. Source explicitly defaults knob off for mixed E2E behavior.

## Reproduction

This is a historical record that cannot be rebuilt from the Wiki alone. The a3 arm set INFERA_VLLM_DP_ENGINE_LB=1, which exists only in the unmerged Infera #250 patch; #250 was closed on 11-30 and its commit was reverted in the experiment records, so current Infera ignores the variable. [infera-250-dp-engine-lb.args.py.diff](content/items/code/infera-250-dp-engine-lb.args.py.diff) is the patch's `infera/engine/vllm/args.py` change (derived from Infera 4885756d5), which `git apply` applies cleanly to Infera main 62b540553e1590f81da5bea01d5e9548c1be81a6: with the variable set to 1, a vLLM DP engine registers as one worker, so the router sends no rank header and vLLM's own DP balancer picks each request's rank. To study request-count balance on current Infera without the patch, compare router rank selection with --decode-input-demand on and --decode-request-weight W against W=0, matching busiest-to-mean occupancy, busiest-rank requests, FULL-step median and ITL tails.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher. The retained launcher 002-p4d4-a3-dplb.sh records the historical run; it is not a runnable reproduction on current Infera.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}} # run_once.sbatch does not export R` | [002-p4d4-a3-dplb.sh](content/items/artifacts/002-p4d4-a3-dplb.sh) (line 6) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [002-p4d4-a3-dplb.sh](content/items/artifacts/002-p4d4-a3-dplb.sh) (line 8) |

## Limitations

The later U28 runs had different KV capacity. Treat them as separate routing checks. Infera #250 (U28) was closed unmerged on 11-30 and its commit was reverted in the experiment records; current Infera has no INFERA_VLLM_DP_ENGINE_LB. In the source's later C152 stage F, router rank selection by booked input tokens plus --decode-request-weight matched engine selection.

Infera #250 switch patch, closed unmerged: its `infera/engine/vllm/args.py` change is shipped as content/items/code/infera-250-dp-engine-lb.args.py.diff (the C152 reproduction delta and the shared DeepSeek-V4.1 runtime diff carry the same change); its unit test of `_dp_identity` (the four in-container DP identity cases of the validation) is not shipped.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-p4d4-a3-dplb.sh](content/items/artifacts/002-p4d4-a3-dplb.sh) (engine image: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md))
- [003-gate.txt](content/items/artifacts/003-gate.txt)
- [004-score.txt](content/items/artifacts/004-score.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-samples_summary.txt](content/items/artifacts/006-samples_summary.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/007-score.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/007-score.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/008-steplog_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/008-steplog_summary.txt)
- [011-samples_summary.txt](content/items/artifacts/011-samples_summary.txt)
- [012-dp_imbalance.py](content/items/artifacts/012-dp_imbalance.py)

# GLM-5.2 vLLM KV-weighted decode engine rank selection

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:load-balance` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `parallel:dp` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Historical record: check KV-weighted engine rank selection under the measured decode load. It needed the unmerged Infera #250 switch and cannot be rebuilt from the Wiki alone.

## Run and environment

GLM-5.2 vLLM v0.34 P4D4 DP4 D, MI355X, C104 3600s Nov 23. Actual context-aware overlay enabled in engine rank selector; retained in later qualified configs. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a3`, `a4-gate`, `a5`.

## Results

a3→a5 actual KV distribution and residence improvement: context fitted imbalance 0.83→0.43ms, rank KV>95% sample share 53%→47%, D waiting p50/p90 4/11→3/10, preemptions 20→10, TTFT p90 9.27→7.92s. Request-count imbalance worsened 1.02→1.45ms, total step model 1.86→1.87 and FULL median 47ms unchanged. Full score 52,144→52,784 +1.2% within noise. These are observed results of the tested W14 + GEMM-table bundle, not an independent W14 effect estimate.

Comparison: Same-node a3 request-count engine LB versus a5 engine KV-aware W14 plus gated a4 BF16 table. W14 active log confirms, scripts/test_dplb_kv.py passes. Source explicitly no isolated table vs W14 full comparison.

Validation: a2 previous actual gate, a4 GEMM-table gate smoke 6/6 GSM8K 195/200 needle 32/32 long 31/32 AL 3.461. Overlay routing unit tests pass in image; no separate numeric gate for routing-only a5. a5 complete 12,701/5 dropped on 3600s. Later a7 same underlying W14+table stack native gate 197/200 and real AL 3.477. Failed a4 full score excluded.

## Reproduction

This is a historical record that cannot be rebuilt from the Wiki alone. a3 and a5 both set INFERA_VLLM_DP_ENGINE_LB=1 from the unmerged Infera #250 patch (closed on 11-30; the DP-rank selection Handoff ships its `infera/engine/vllm/args.py` change as [a diff for Infera main](../glm-vllm-engine-dp-rank-selection/content/items/code/infera-250-dp-engine-lb.args.py.diff)), and the W14 weight acts only inside vLLM's own DP balancer (retained overlay generator 004; later vLLM fork #7, also closed). On current Infera without that patch the router pins the decode rank and the weight has no effect; compare router rank selection with --decode-input-demand on and --decode-request-weight W instead, reading rank-level context and request skew, preemptions and p90 TTFT as a3 and a5 did, with the a4 model gate as a separate check.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher. The retained launcher 002-p4d4-a5-dplbkv.sh records the historical run; it is not a runnable reproduction on current Infera.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}} # run_once.sbatch does not export R` | [002-p4d4-a5-dplbkv.sh](content/items/artifacts/002-p4d4-a5-dplbkv.sh) (line 6) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [002-p4d4-a5-dplbkv.sh](content/items/artifacts/002-p4d4-a5-dplbkv.sh) (line 8) |

## Limitations

The GEMM table also changed. Improved KV balance coincided with worse request-count balance. The KV weight needs engine-side rank selection from the unmerged Infera #250; #250 and vLLM fork #7 were closed on 11-30. In the source's later C152 stage F, router rank selection by booked input tokens plus --decode-request-weight matched engine selection with KV weight 14.

Infera #250 switch patch, closed unmerged: its `infera/engine/vllm/args.py` change is shipped in handoffs/glm-5-2/glm-vllm-engine-dp-rank-selection as content/items/code/infera-250-dp-engine-lb.args.py.diff, a diff for Infera main; its unit test of `_dp_identity` is not shipped.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-p4d4-a5-dplbkv.sh](content/items/artifacts/002-p4d4-a5-dplbkv.sh) (engine image: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md))
- [003-a5-extra.env](content/items/artifacts/003-a5-extra.env)
- [004-make_dplb_kv_overlay.py](content/items/artifacts/004-make_dplb_kv_overlay.py)
- [005-test_dplb_kv.py](content/items/artifacts/005-test_dplb_kv.py)
- [006-glm52_decode_bf16_tuned_gemm.csv](content/items/artifacts/006-glm52_decode_bf16_tuned_gemm.csv)
- [007-score.txt](content/items/artifacts/007-score.txt)
- [008-steplog_summary.txt](content/items/artifacts/008-steplog_summary.txt)
- [009-gate.txt](content/items/artifacts/009-gate.txt)
- [010-lb-kv-active.txt](content/items/artifacts/010-lb-kv-active.txt)
- [011-score.txt](content/items/artifacts/011-score.txt)
- [glm-vllm-activation-cap-2048/004-health.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/004-health.txt)
- [013-samples_summary.txt](content/items/artifacts/013-samples_summary.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [016-gate.txt](content/items/artifacts/016-gate.txt)

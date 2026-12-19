# Historical decode GEMM configuration harvesting and merge procedure

**Tags** `agent_sys_type:handoff` `kind:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:exact-m` `method:gemm-tuning` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:bf16-gemm` `main-kernel:fp8-gemm` `main_propose:analysis` `main_propose:analysis`

**Primary evidence** [Published evidence projection](../../../tasks/gemm_retune/assets/examples/gemm-retune-decode/README.md)

**Producing task** [gemm_retune](../../../tasks/gemm_retune/README.md)

## Purpose

An example of the `gemm_tuned_configs` handoff (task package `gemm_retune`): the complete decode-side GEMM retune done on GLM-5.2, written as a recipe for a new model. It covers the procedure (harvest -> tune -> check -> mount -> verify -> A/B), the two tuned csvs and what the tuner chose, the e2e A/B, a code read of how aiter merges and looks up tuned rows, and the traps.

What the method is: aiter's BF16 `a16w16` GEMM dispatcher (`aiter/tuned_gemm.py`) looks every GEMM up in a tuned table and, on a miss, runs a default (`torch` solution 0 for these shapes) and logs one line per (process, shape): `shape is M:.., N:.., K:.. ... not found tuned config in ..., will use default config! using <lib> solution:<idx>`. Those lines, taken from the decode engine log of a real benchmark run, are exactly the shapes worth tuning. They are tuned offline with aiter's own tuner in the same image, and the result is mounted as a data file into `aiter/configs/model_configs/`. No engine change.

When it applies: any model served through SGLang/aiter on ROCm whose decode leg logs fallback lines. Decode is the good case for exact-M tuning: M = per-rank batch x verify tokens plus the captured graph batch sizes, a small and stable set at a fixed operating point (75 and 49 rows here). Prefill (M = arbitrary chunk length, thousands of shapes) needs bucketed tuning: see `handoff:gemm-retune-prefill-bucketed`.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/gemm_retune/assets/examples/gemm-retune-decode/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../../tasks/gemm_retune/assets/examples/gemm-retune-decode/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/gemm_retune/assets/examples/gemm-retune-decode/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/gemm_retune/assets/examples/gemm-retune-decode/README.md)

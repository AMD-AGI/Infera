# Sizing brief

Fill every row before projecting. Ask the user for missing rows rather than assuming them.

| Item | Value |
|---|---|
| Question, in one sentence | |
| Model: Hugging Face id and weight dtype | |
| InferaSim preset (`INFERASIM_MODEL`), from `projection/configs/models/megatron/` | |
| Serving engine: vLLM, SGLang or ATOM | |
| Target GPU (`--gpu-arch`) and HBM per GPU (`--hbm-capacity-gb`) | |
| GPU limit: GPUs per node and nodes | |
| Traffic: prompt and output tokens, or a trace file | |
| Load: concurrency, or request rate and arrival model | |
| Prefix-cache hit rate, measured or replayed from a trace | |
| Latency targets: TTFT ms, TPOT ms, and the percentile that matters | |
| Objective, such as throughput per GPU or minimum TTFT | |
| GPU hours available to confirm the shortlist | |
| Data handling: is the workload confidential? | |

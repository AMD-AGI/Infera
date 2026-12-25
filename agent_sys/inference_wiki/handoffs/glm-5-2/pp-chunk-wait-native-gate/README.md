# PP producer-event repair and corrected GLM serving stack

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:pp` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-smoke/README.md).

## Purpose

PP producer-event repair and corrected GLM serving stack.

## Run and environment

GLM-5.2-MXFP4 SGLang v0.5.22-derived llr35/llr37 PP4 prefill → DPA4 decode, chunk 8192, native gates include PP async and communication overlap. Historical paired C104 scored run uses native-correctness evidence separately from simulated MTP score.

## Results

Without the producer event, prompts spanning chunks garble even at concurrency 1. Patch v3 restores native 200q .980 and zero garbles, 13.9k needle/math 16/16 and 15/16, 26k 8/8 each. Whole llr35+v3 including HiCache, PP overlap, async and CAR: smoke 6/6, full 1319 GSM8K .972 with 0 garbles/0 bad starts in the 10-27 run, 16k needles 64/64 and math 63/64, 100k 16/16 each. A 10-28 rerun of the same uncapped suite on this stack, with the E1 eviction change present but never executed, had full 1319 GSM8K .963 with 4 garbles and 5 bad starts. Separately llr37+v3 C104 score 48,360 tok/s/GPU matches historical reference mean 48,408.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Apply the original v3 pp-chunk-wait patch: producer forward-stream event is installed before nonfinal chunk RDMA reads, including PP path and early cached-prefix sends. Verify code engagement, then test one-chunk and multichunk prompts under async and overlap separately, followed by full configuration native smoke, GSM8K and long-prefix needle/math probes. Preserve actual historical configuration and compare scored run independently.

## Limitations

Correctness repair and corrected deployment, not an isolated throughput uplift. Earlier unpatched score variants were corrupt under real acceptance; no native score is inferred from synthetic throughput. Bad starts are a pre-existing low-frequency condition of this stack that v3 does not fix: the source calls the 10-27 zero luck, estimates about 0.4% uncapped (6/200 at the capped-pool gate) and finds data supporting, but not proving, a link to decode custom all-reduce.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/native-v3-proof.txt)
- [Source artifact 2](content/items/code/pp-chunk-wait.patch)
- [Source artifact 3](content/items/result/source/corrected-c104-score.json)

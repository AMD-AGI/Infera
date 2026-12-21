# OffloaderV2 shuffled-weight metadata correctness regression

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:inprocess` `method:expert-offload` `model:glm-5-2` `moe:routed` `scope:di` `stage:p`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-smoke/README.md).

## Purpose

OffloaderV2 shuffled-weight metadata correctness regression.

## Run and environment

SGLang PR #45484 tested head 43dec26b032c08f4e9eee0c772db9f44d3afc275. One allocated MI355X, PyTorch 2.9.1+rocm7.2.0.git7e1940d4, HIP 7.2.26015. Independent CPU regression on the matching production code.

## Results

Patched CPU 3 passed and 2 subtests; restoring the unpatched implementation causes both positive attribute tests to fail. Unmocked pinned-host onload/forward GPU test 1 passed and 3 subtests, validates true/false/absent metadata, two cycles and restoration of host parameter. Historical full-model native gate evidence is in offloaderv2-capacity-gates.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Use the original PR diff and registered tests. From the pinned SGLang checkout run PYTHONPATH=python python3 -m pytest -q -p no:cacheprovider test/registered/model_loading/test_offloader_shuffled_weights.py on allocated MI355X; compare CPU test test/registered/unit/utils/test_offloader.py with patched and incumbent code in isolated checkouts.

## Limitations

Correctness/enablement of weight metadata contract. The actual tests establish onload attribute preservation, not isolated end-to-end throughput or full-model kernel equivalence of the latest PR head.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/cpu-regression.txt)
- [Source artifact 2](content/items/result/source/S06-gpu-comment.md)
- [Source artifact 3](content/items/result/source/s06-torch214-test.log)
- [Source artifact 4](content/items/result/source/s06-torch214-baseline.log)
- [Source artifact 5](content/items/result/source/s06-gpu-tests.log)
- [Source artifact 6](content/items/code/S06-offloader-keep-is_shuffled.pr45484.patch)

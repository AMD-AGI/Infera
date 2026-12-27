# GLM-5.2 long-context standalone fake decode benchmark

Recorded historical evidence; no additional experiments were run during publication.

## Result

Final r09 synthetic measurement completed 128/128 requests, 989.50 output tok/s on the 8-GPU instance. Recorded three fake-only fixes preserve first rejection proposal, index-K storage/allocation consistency, and physical slot domain. Actual raw benchmark scalar metrics retained.

[Structured result](items/result/summary.json)

## Environment

GLM-5.2 TP8/EP1 standalone fake-prefill decode, fixed ISL 289652/OSL 774, C16, synthetic KV and simulated MTP acceptance. Eight MI355X GPUs.

## Reproduce

Reproduce using the original pinned SGLang/image and fake-D working set. Follow the source prepare_workspace and original patch/repro procedure, preserve the exact request lengths, concurrency and MTP mode. Verify benchmark completion and effective shape; compare only matched synthetic decode runs.

## Limitations

Fake KV input and synthetic acceptance cannot establish semantic inference, real PD transport correctness, or actual prefill time. Source comparison with variable-length aggregated AgentX differs in workload and GPU topology; no causal speedup claimed. Source code licensing for the separate archive not independently established; use digest-backed original patches/scripts.

## Evidence

- [fake-decode-result.txt](items/result/source/fake-decode-result.txt)
- [r09-actual-metrics.json](items/result/source/r09-actual-metrics.json)
- [benchmark-command.txt](items/result/source/benchmark-command.txt)
- [fake-only-fixes.txt](items/result/source/fake-only-fixes.txt)
- [prepare_workspace.py.source.md](items/code/prepare_workspace.py.source.md)

[Source manifest](../SOURCE.json)

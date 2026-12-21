# GLM-5.2 DCP sparse MLA validated synthetic operator benchmark

## Purpose

Integrated iter5 serving-image synthetic operator suite, SNR >=30 dB, LSE error <=0.05. Production-input qualification is a separate requirement.

A complete KernelForge (KF) campaign result for the sparse-MLA attention kernel of a **decode-context-parallel (DCP4)** decode leg: GLM-5.2-MXFP4 on MI355X (gfx950), SGLang DCP branch (sglang 93034eba91, v0.5.22 base), decode TP4 EP4 DP1 `--dcp-size 4`. In this layout every rank holds all running requests, the 64 query heads are all-gathered over the DCP group, and each rank attends only to the ~512 of the 2048 top-k slots it owns, returning an LSE so the caller can merge the four partials. The function is `triton_sparse_mla_decode_splitk(..., return_lse=True, lengths=...)`, called from `DeepseekSparseAttnBackend._forward_triton_dcp` once per layer (78) per TARGET_VERIFY with T = 6 x running requests rows.

The handoff covers the chain an engineer or agent repeats for a new model: why the non-DCP kernel work did not apply -> task from metrics-derived synthetic shapes -> 11-iteration campaign (4 kept, 5 orchestration errors, 2 interrupted) -> best 1.691x on the KF driver -> kernel A/B in the serving image + a sweep over every captured row count -> overlay hook -> e2e A/B (bundled with the DCP indexer, then alone) -> what the result does and does not show.

Transferability: [arch:MLA] [arch:DSA] [arch:DCP] [arch:MTP] for the kernel content (any MLA decode whose attention is split over owned KV slots with LSE merge, many short query rows, all heads on one program); [agnostic] for the method: expected-gain arithmetic before the campaign, row-coverage sweep, isolated single-kernel e2e arms, and the traps.

## Environment

Original recorded handoff: `kf-campaign-dcp-sparse`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| KF iter5 (integrated) | 1.639143 | pristine 1.0 |
| serving-image A/B iter5 weighted | 0.038455 | 0.063548 ms |

## How to run

Use the [recorded command](items/command) with the retained environment and input artifacts. Confirm the current engine and kernel revisions, then rerun the measurement and applicable numerical gate within the recorded operating scope.

## Watch out

1. Verify that the DCP decode path calls the split-K sparse kernel. A DPA-specific hook can stay idle.
2. Recreate local slot ownership and rows for all running requests. Record the integrated revision separately from later Forge candidates.

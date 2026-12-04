## Summary

`paged_mxfp4_mqa_logits` on gfx950 can return wrong logits and block maxima when other GEMM kernels execute on the same GPU at the same time. The cause is one packed instruction form, `v_pk_fma_f32 ... op_sel:[0,1,0]`. This PR stops this kernel from emitting that form: the packed head fold stays only in the body of a KV loop that is not unrolled.

## Motivation

- A bad launch drops one head's `w * relu(q.k)` term from 16 adjacent columns of a 64-column KV tile, in a few rows.
- It shows in the vLLM DSv4.1 MXFP4 indexer candidate-source prefill (varlen, `calc_block_scores=True`, 32 heads, fewer than 512 rows per request); found through the test in vllm-project/vllm#65555.

### Mechanism

The fault is not in the kernel logic. It is a property of one instruction form on gfx950 (MI355X), and a 20-line Triton kernel without aiter shows it.

**Victim.** `v_pk_fma_f32`, `v_pk_mul_f32` and `v_pk_add_f32` when `op_sel` starts with `[0,1` (the low half reads src0 from the low register and src1 from the high register) and src1 is a VGPR pair.

- Only the low-half result is wrong, and always in all of lanes 48..63 of the wave.
- The wrong value is the result with src1 = 0: fma gives the addend, mul gives 0, add gives src0.
- No `op_sel`, `op_sel:[1,0,..]`, `op_sel:[1,1,..]`, `op_sel:[0,0,1]`, `op_sel_hi` only, and an SGPR-pair src1 gave 0 bad launches (80K to 250K launches each).
- The compiler emits `op_sel:[0,1,0]` for this kernel's head folds outside the body of a non-unrolled KV loop (12 instructions in the 32-head varlen block-score build). The folds in the loop body have no `op_sel`.

**Trigger.** Some GEMM kernels that execute on the same GPU at the same time.

- hipBLASLt bf16 and fp16 GEMM: 10 of 17 solutions tested, for example `torch.matmul` of bf16 `[64,4096] @ [4096,4096]`. fp32 at the same shape does not trigger it.
- The aiter CK `gemm_a8w8_blockscale_bpreshuffle` and CK 2-stage `fused_moe` also trigger it.
- VRAM use, GPU power, clock, host-to-device copies, RCCL all-reduce and a load on a different GPU do not trigger it.
- What these kernels have in common is not known.

**Condition.** The two must overlap in time on one GPU.

| Condition (old kernel) | Bad launches |
|---|---|
| Nothing else on the GPU | 0 in more than 10M |
| A second process that loops the bf16 matmul on the same GPU | 82% to 89% |
| The same process, second thread and stream that replays a CUDA graph of the matmul | 295,467 / 314,520 |
| The same process, one stream, matmul then MQA launch | 0 / 1,130,220 |
| The second process on a different GPU | 0 / 310,600 |
| A vLLM DSv4.1 server that serves requests on the same GPU | 0.25% to 1.5% |

- The rate follows the fraction of time that the trigger kernel executes (1% duty: 0.55%, 10%: about 6.4%).
- The rate is not stable: the same two-process load sometimes gave 0.6% to 1.7%.

**Minimal reproducer** (torch and triton only). Victim: one wave executes

```
v_pk_fma_f32 v[2:3], v[4:5], v[6:7], v[8:9] op_sel:[0,1,0]
```

through `tl.inline_asm_elementwise(..., pack=2)` on integer-valued inputs, and the host compares the result bitwise with the exact value. Trigger: a second process that loops `torch.matmul` on bf16 `x[64,4096] @ W[4096,4096]` on the same GPU.

| Kernel | Trigger process | Bad launches |
|---|---|---|
| `op_sel:[0,1,0]` | on | 162,483 / 344,128 |
| `op_sel:[0,1,0]` | off | 0 / 444,928 |
| no `op_sel` | on | 0 / 515,712 |

**Scope.** This PR changes one kernel. The same form is in other gfx950 code (other aiter Triton, CK and FlyDSL kernels, PyTorch and BLAS kernels); for example the Triton `_mla_decode_fwd_reduce_kernel` and `_gemm_a8w8_blockscale_preshuffle_kernel` also give wrong results with the trigger process and correct results without it. Why the hardware or the compiler output behaves this way is not located. That needs a fix in the compiler or below.

## Changes

- `Program.emit` passes the fold mode to `_row_logits`: packed in the body of a non-unrolled KV loop, unpacked in the emit after the loop and in unrolled bodies.
- All `FOLD_ASM=0` builds change. The launcher and the configs do not change. Good launches are bitwise equal to the old build.

## Performance

MI355X, shared GPU, new/old median time per launch, noise about +/-3%.

| Hardware | Workload/configuration | Change |
|----------|------------------------|--------|
| MI355X | varlen prefill + block scores, 32 heads, 448 rows, ctx 299K | +1.1% |
| MI355X | same, ctx 64K / 2K | +1.0% / +1.6% |
| MI355X | preshuffled decode [64,1], ctx 128K | -6.6% |
| MI355X | unshuffled 64 heads [64,1], ctx 64K | -6.2% |

## Testing

MI355X, Triton `3.8.0+git669b31ac`. The trigger is a second process that loops the bf16 matmul on the same GPU.

- `pytest op_tests/triton_tests/attention/test_pa_mqa_logits_mxfp4.py` with the trigger process: new kernel 25 runs, 0 failures; old kernel 12 runs, 35 failures.
- Varlen block-score launch (32 heads, 400 rows) compared with the plain launch: old kernel 40% to 90% bad with the trigger, new kernel 0 in more than 1.7M launches with the trigger kernels and with a vLLM server on the same GPU.
- Without the trigger the old kernel and the new kernel do not fail.

- [ ] Unit tests added or updated
- [x] Performance benchmarks run
- [ ] Tested on MI250X
- [ ] Tested on MI300X

## Documentation

- [x] No documentation change is needed.

## Dependencies

- [x] No new third-party dependencies added

## Breaking Changes

None.

## PR Self-Review

### Reviewed revision

747ca8d4ba5774da1eecfe936243b359d305bd78

### Behavior and intent

The kernel no longer emits `v_pk_fma_f32` with `op_sel:[0,1,0]` for the head fold. On gfx950 that form returns a wrong low-half result when some GEMM kernels execute on the same GPU at the same time.

### Validation and unverified scope

`pytest op_tests/triton_tests/attention/test_pa_mqa_logits_mxfp4.py` on MI355X while a second process looped a bf16 `torch.matmul` on the same GPU: new kernel 25 runs with 0 failures, old kernel 35 failures in 12 runs. Repeated varlen block-score launches with that process: 0 bad in more than 1.7M launches with the new kernel. Unverified: the aiter CI Triton build, gather launch timing, the hardware cause, and other kernels that contain the same form.

### PR-specific question

No op test changes. The error occurs only while a trigger kernel executes on the same GPU at the same time, and the CI runner executes one test at a time, so a repeat test passes there with and without this change. The existing tests in `test_pa_mqa_logits_mxfp4.py` cover the changed builds for bitwise results.

### Changed op tests

None


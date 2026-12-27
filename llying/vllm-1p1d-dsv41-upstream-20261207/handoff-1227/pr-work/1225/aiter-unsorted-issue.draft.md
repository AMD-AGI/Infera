Title: [Issue]: gfx950: MXFP4 MoE rows tuned to `_unsorted` stage 1 (#9360) fault in stage 2 on DeepSeek-V4.1-Flash (HSA_STATUS_ERROR_MEMORY_FAULT)

### Problem

With aiter 0.1.32 (vLLM ROCm nightly `22b45754a`, FlyDSL 0.5.5, MI355X), DeepSeek-V4.1-Flash dies with a GPU memory fault at small MoE batches. The faulting kernel is always

```
gemm2_a4w4_port_hmax8192_imax1152_bm16_bn256_bk128_nt_atomic_bhoist_apf_spart4x2_bf16lds_v2_biasabi7   grid=[61440, 1, 1] workgroup=[256, 1, 1]
```

It follows the rows that #9360 tuned to an `_unsorted` stage 1 (a4w4, model_dim 5120, inter_dim 1152, gfx950, 256 CUs):

| experts / top-k | token buckets with `_unsorted` | seen to fault |
|---|---|---|
| 128 / 3 (DSpark draft) | 1, 2, 4 | bucket 4, while vLLM captures the draft's CUDA graphs (2 of 2 starts) |
| 384 / 6 (target) | 1, 2, 4 | a prefill with buckets 2 and 4 in use, on 64k and 128k prompts (2 of 2 servers) |

Replacing the six rows by the bucket-8 row of the same shape (through `AITER_CONFIG_FMOE`) removes the fault: 114 of 114 draft graphs capture, and 64k / 128k needle prompts answer 32/32. aiter 0.1.31.post1, whose table has no `_unsorted` rows for these shapes, does not fault.

### Not known

- Which of the two target buckets faults on the prefill; both kernels were in use.
- Whether stage 2 alone is at fault or the routes the unsorted stage 1 hands it. I have no aiter-only reproducer yet.

### Setup

vLLM `serve`, DP2 / TP1, `--moe-backend aiter`, `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`; the draft fault was also seen on the stock nightly without any vLLM change.

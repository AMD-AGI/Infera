# Diagnose duplicate VRAM charges in a GLM-5.2 P8D8 deployment

## Purpose

Preserve the November 16, 2026 SGLang/Mooncake GLM-5.2-MXFP4 experiment
and the independent allocator control. The two-node deployment had one
TP1 × PP8 prefill pool and one TP8 / DP8-attention decode pool, 16 MI355X
GPUs in total. The successful arm exercised all eight Pensando ionic
rails on amdgpu-dkms 6.16.13.

Ordinary HIP allocation charged the KFD total through `kfd.vram_used`.
DMA-BUF registration pinned the same buffer and charged
`vram_pin_size`. The tested path omitted credit in `kfd.vram_pinned`.
Registration left the physical bytes almost unchanged while the
effective HIP allocation budget shrank. The allocator workaround uses
a GEM buffer exported as a DMA-BUF and imported into HIP. Its first
one-page registration pins the buffer and charges it once. The full
Mooncake registration reuses the same buffer and file descriptor.
[Linux accounting fix](https://github.com/torvalds/linux/commit/9131cc85d0dedd8ba4cae60dbe5985d081551f30)

## How to run

Run `./items/command verify` from this directory on a CPU. The verifier
checks the four headroom and process outcomes, recorded gate and request
counts, and traffic on every rail. The [numbers and raw excerpts](items/result/)
preserve the exact scored and counter evidence independently of the reported
denominator.

On one idle allocated GPU, the archived quick probe needs compatible HIP,
libibverbs and a GPU DMA-BUF-capable NIC. Choose its HIP-visible ordinal and
local NIC. The default probes 4 GiB per arm with headroom search disabled.

```bash
./items/command probe "$GPU_ORDINAL" "$RDMA_NIC"
```

The affected KFD case should charge about 8 GiB in total, including
4 GiB at registration. The GEM case should charge about 4 GiB with
negligible additional charge at full registration. The probe uses a
0.5 GiB tolerance and tests stream creation, a later 2 MiB allocation,
and a GEM GPU copy. A driver that charges ordinary buffers once has a
separate expected signature. Use [the replay guide](REPRODUCE.md) to
adapt these checks for serving.

## Result

The independent one-GPU comparison measured the largest accepted fresh
HIP allocation from an initial 287.25 GiB of headroom. It used the same
driver family as the serving deployment.

| Allocation and registration | 40 GiB headroom | 150 GiB headroom | Later HIP requests at 150 GiB |
| --- | ---: | ---: | --- |
| KFD + DMA-BUF | 207.25 GiB | 0 GiB | Stream creation failed, process exit 139 |
| GEM + DMA-BUF | 247.0 GiB | 137.0 GiB | Stream and 2 MiB allocation succeeded |

The C208 run completed **17,594 requests** and dropped **52** in a
one-hour window. TTFT p50/p90 was 8.10/16.37 s and ITL p50/p90 was
11.3/13.6 ms. Prefill TX and decode RX increased on each of the eight
rails. The enclosing counter snapshots include startup and gate time.
Throughput attribution to allocator alone would require a matched
throughput comparison. This run demonstrates that registration and
steady serving succeeded with the GEM path.

The milestone gate used real acceptance. It recorded smoke 6/6, GSM8K
probe 195/200 with zero garbles and bad starts, long-context needle
32/32, long-context GSM8K 31/32, and measured mean acceptance 3.62.
The scoring window used the harness's simulated acceptance setting.
[Gate](items/result/c208-gate.txt) · [Score and queue excerpt](items/result/c208-score.txt) · [Eight-rail counters](items/result/c208-ionic.txt)

## Environment

The experiment used SGLang 0.5.22, the Infera Mooncake overlays, two
8×MI355X nodes, ionic 400G VFs and amdgpu-dkms 6.16.13. In the serving
run, prefill used PP8 layer allocation `10,10,10,10,10,10,10,8`,
memory fraction 0.88 and a 250 GB HiCache pool per rank. Decode used
memory fraction 0.95. The environment record lists the retained build,
trace and dataset information. [Environment](items/env/environment.md)

## Watch out

- The historical row reports 54,468 tok/s/GPU. The pinned scoring wrapper
  wrote `PREFILL_TP=4` and omitted PP metadata. The aggregation code could
  have divided by 12 instead of the 16 physical GPUs. The original runtime
  environment and aggregate JSON are unavailable. Keep the archived number
  labeled with an unresolved denominator and use the verified request
  counts and rail use when comparing this run.
- The device identity override is necessary for multiple imported GEM
  buffers. Reporting each buffer as GPU 0 had concentrated traffic on one
  rail. Provider ABI failures also caused a TCP fallback in the original
  bring-up. Verify active provider, transport, and interval counter deltas.
- Capture driver-reported and physical memory side by side. Reset or reallocate
  resources between independent probes. Run the low-pressure quick probe
  on idle resources. The 150 GiB stress tests are historical evidence.
- This edition does not include the site-specific staging shell, launcher
  patches, historical image tar, exact model snapshot or trace payload.
  The original source seal attests structural completeness of its own file
  tree. Public playback checks the selected evidence packaged here.

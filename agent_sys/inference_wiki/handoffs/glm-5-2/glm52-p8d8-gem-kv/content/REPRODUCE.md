# Verify the archive and reproduce the allocator mechanism

## Archived measurements

Run `./items/command verify` from the content directory with Python 3.
The argument only reads the included results. Check the
[provenance](items/result/PROVENANCE.md) for the two counters and scope
of the original case.

## GPU diagnostic

Read the driver revision and the site's NIC list. Use the original
archived [quick probe](items/code/kfd_pin_repro.py) through the wrapper.
The wrapper runs each allocation type in a separate process. Choose an
idle GPU on a compatible allocation and a single NIC rather than starting
with the historical high-pressure headroom tests.

```bash
./items/command probe "$GPU_ORDINAL" "$RDMA_NIC" 4
```

A fresh HIP stream and a small allocation after registration distinguish
an accounting limit from a large allocator call merely reporting success.
Compare the GPU identity and address type for both registrations. The
probe rejects peer-memory registration of imported GEM buffers. This check
does not launch a model.

## Serving replay boundary

Use a current site-approved P/D deployment and supported allocator hook.
This archive keeps the historical
[allocator](items/code/hip_gem_alloc.c) and
[adapter](items/code/mooncake_utils.py) for inspection against their
original environment. The public
[vLLM single-node GLM-5.2 example](../../../../../../examples/vllm_p4d4_glm5.2/README.md)
describes a supported engine integration and provider check. It runs a
different topology and engine. This historical SGLang P8D8 configuration
requires its original or equivalently validated engine and fabric setup
for an exact deployment replay.

For an applicable P8D8 rerun, verify one controlled registration per
leg, confirm matching GPU identities and the active rails, then hold
model revision, per-leg flags, harness revision and score window fixed.
Use a short completion and a longer needle check during optimization.
Before reporting a milestone, run the strict real-acceptance gate and
record a complete scorer configuration. Put `PREFILL_PP_SIZE=8`
and the observed physical 8+8 partition in the archived settings. Verify
`num_gpus=16` in the aggregate output. Keep the raw aggregate
throughput and GPU count alongside their derived per-GPU score.

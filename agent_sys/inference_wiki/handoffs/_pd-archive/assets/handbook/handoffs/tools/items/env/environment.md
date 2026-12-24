# Environment (placeholder form)

The tools were built and used from 2026-09-18 (first preflight) to 2026-10-28 (C104 runs), on the stacks below.

## Hardware
- Two nodes <prefill-node> and <decode-node> (also same-node rounds on one node, GPUs 0-3 prefill / 4-7 decode),
  each 8x AMD MI355X (gfx950, 288 GiB HBM), 2 NUMA domains (GPUs 0-3 + NICs ionic_0-3 on NUMA0, GPUs 4-7 +
  ionic_4-7 on NUMA1).
- Fabric: 8 isolated 400 Gb/s RoCE v2 rails per node (ionic NICs; ionic_i reaches only the peer's ionic_i),
  GID index 1; a 200 Gb/s frontend NIC. NIC counters in `/sys/class/infiniband/ionic_N/ports/1/hw_counters`.
- Measured: pinned GPU-memory RDMA 38-42 GB/s per GPU NUMA-local, 27.5-31 GB/s cross-NUMA; CPU-DRAM RDMA 7-12 GB/s.

## Software
- ${IMAGE}: SGLang v0.5.21-based and v0.5.22-based ROCm images + local patches (the DCP rounds used SGLang overlay
  commit 93034eba91 on both legs); Mooncake transfer engine (RDMA cross-node, HIP transport same-node); aiter;
  ROCm HIP runtime (`libamdhip64.so.6/.7`, resolved by the copy shim).
- Model: GLM-5.2 MXFP4 at ${MODEL_DIR} (MoE + DSA sparse attention + MLA + MTP/EAGLE).
- Client: InferenceX AgentX closed-loop agentic replay on aiperf (3600 s profiling after warm-up).
- Tool runtime: bash, python3 stdlib (`python3 -I`), py-spy (in the serving containers), rocm-smi, docker, ssh;
  the teammate's hang capture also used rocgdb. The copy shim needs a HIP C compiler (hipcc) to build.
- Platform preflight module (Mooncake perf helpers) for the pinned / byte-verified probes; host `libionic.so`
  GPUDirect provider must be bind-mounted into the probe container.

## Paths (placeholders)
- ${WORK}: campaign workspace (site env files, logs of the wrapper / guard / queue, probes, ledger).
- ${KIT_DIR}: the reproduced teammate kit (engine/up.sh, engine/agentx/agentx.sh).
- ${RUN_DIR}: one run (agentx/ outputs, logs/ of every container).
- Container names: ${CTR}-prefill-*, ${CTR}-decode-*, ${CTR}-agentx (the guard and wrapper only touch this prefix).

## Correctness
- All throughput numbers quoted here were measured with `SGLANG_SIMULATE_ACC_LEN` (3.61, later 2.99): simulated MTP
  acceptance, which waives correctness. The tools do not check output correctness.

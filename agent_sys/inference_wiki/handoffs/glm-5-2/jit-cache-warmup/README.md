# JIT caches, graph capture time and warm-up hangs

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This is a pitfall node about bring-up, not a throughput lever. On the ROCm stack used for GLM-5.2 (SGLang + aiter + Triton on MI355X), every engine launch compiles kernels just in time (aiter `.so` modules, Triton `.hsaco` kernels) and captures CUDA graphs. A PD bring-up with CUDA-graph capture typically took 22-35 min; in one same-node setup a cold-cache bring-up was ~45 min against ~15 min warm. That cost is paid on every fresh round, so cache handling decides how many experiments fit in a node hold. It also makes failures look alike: a JIT compile, a deadlocked build lock, dead scheduler processes and a slow weight load all look like "warm-up is hanging".

What went wrong, and the rules that came out of it:

- A stack killed during an aiter build left a lock file. A later warm-up blocked on it (py-spy) until it was stopped; an earlier attempt on the same cache had timed out after 30 min (cause not measured). - Two containers sharing one aiter cache directory clobbered each other's builds. aiter's lock is PID-based, and containers have private PID namespaces (log read; reported in another campaign's notes, second-hand here). - The cache is keyed by the local docker image ID. `docker load` of the same tar gave different IDs on different nodes, so a "seeded" cache was silently cold. - The Triton cache was container-private (cold on every bring-up) until it was bind-mounted. - `TMPDIR` on shared NFS made HIP fail to unbundle code objects (SIGSEGV even in `torch.fill_`).

Correctness-qualified positive experimental effect in its recorded scope.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/README.md)

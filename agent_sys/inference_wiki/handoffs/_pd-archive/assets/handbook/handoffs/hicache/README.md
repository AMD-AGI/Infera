# Prefill HiCache (host KV tier)

Only correctness-qualified positive effects and the controls needed to interpret them.

This branch is about the **host-memory KV tier on the prefill leg** (SGLang HiCache: device KV pool = L1, pinned host DRAM pool = L2). It applies to PD-disaggregated serving of an agentic, multi-turn workload with long shared prefixes (AgentX: mean input ~120-150k tokens per request, >99 % of the score is input tokens), where the prefill's prefix cache decides how many tokens are recomputed. It sits under `prefill-kv-capacity`: once the device pool is full, the host tier is the next capacity step.

Transferability: **[agnostic]** for the idea, the measurement method and the write-policy / eviction findings (any SGLang HiCache deployment); **[specific ROCm / SGLang]** for the host-pool registration and GTT traps (`hicache-host-pool`); **[arch:DSA]** for the extra indexer host pool (+~23 % over `--hicache-size`) that sparse- attention models with an indexer carry on top of the KV pool.

Takeaway for a new model (what GLM-5.2 taught, in order of weight):

1. Turn the host tier on and keep it large enough: shrinking it from 450 to 50 GB/rank cost -9.1 % (lost host hits became recomputed prefill tokens, +21.6 %), with node/build confounded. But host hits are a small share (2-6 % of tokens at C40-C52), and size gains saturate (274 > 450 GB on a synthetic model; on the final stack 300 GB + E1 was no better than 250 GB + E1, single run, teammate). 2. Budget host memory for **every** pinned pool, per process, times ranks, against the node / benchmark limit (pinned memory is unswappable; GTT on ROCm is MemTotal/2 node-wide; the InferenceX AgentX DRAM budget is 1,499 GB per 4-GPU server). The best measured size (500 GB/rank, +3.2 %) was not deployable for this reason. 3. Do not rely on a size flag or a hit ratio: read the allocated pool from the server log and the HiCache counters (host used / backup / load-back / evicted / dropped) and the computed-token count.

## Source and conditions

Original recorded handoff: `hicache`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience hicache-host-register-chunks-hierarchical-cache-12](../../../../../../graph/routes/hicache-host-register-chunks.json). On the 450 GB/rank host pool, SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512 allowed one registration. The pool reached near-full occupancy with zero prefill memory access faults. Source locator: line:226 (hierarchical-cache-12).

## Procedure

Knobs (prefill leg only; decode HiCache was never used: the launcher rejects decode HiCache together with MTP):

| Knob | Values tried | Final stack (llr37 = our best stack run, 2026-10-27) | Notes |
|---|---|---|---|
| `--enable-hierarchical-cache` | on / off | on | harness `PREFILL_HICACHE=1` |
| `--hicache-size N` | 50, 250, 260, 274, 300, 360, 370, 450, 500 | 250 (per PP rank) | GB **per process/rank**, KV only; overrides `--hicache-ratio` |
| `--hicache-ratio` | 1.5 | 1.5 (still on the command line, overridden by size) | host pool = ratio x device pool when no size is given |
| `--hicache-write-policy` | write_through, write_through_selective, write_back | write_back | see `hicache-write-policy` |
| `--hicache-io-backend` | kernel, direct | kernel | direct collapsed the prefill on MI355X |
| `--hicache-mem-layout` | page_first, page_first_direct | page_first | page_first_direct is forced by `direct` |
| `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB` | 256 (default), 512 | 512 | must exceed one rank's pool on ROCm (see `hicache-host-pool`) |
| `HSA_USERPTR_FOR_PAGED_MEM=0` + PR #42553 | GTT allocation path | used on the 10-20/10-21 stacks at 260 GB/rank | GTT capped at MemTotal/2 node-wide |
| `SGLANG_EVICT_HEADROOM_TOKENS` | 0, 524288 | 0 (E1 came after llr37; teammate) | needs the child's local patch; child `hicache-evict-headroom` |

Suggested procedure for a new model (a guide, not a checklist to complete; `items/command` has the commands). Size
sweeps and policy A/Bs cost hours each (pinning + teardown scale with pool size), so start with the cheap analysis:

0. **Analyse before spending GPU hours** (details in "Open directions"): read the host-pool and write-path code of
   the engine you run, search upstream for the HiCache PRs/issues of that version, and read the HiCache counters
   and a scheduler trace of the current stack. Run an experiment when it can tell two named hypotheses apart
   (e.g. "lost host hits" vs "eviction stall on the scheduler thread").
1. **Is there prefix reuse to keep?** Run the workload once with HiCache off and read the server prefix-hit split
   and computed prompt tokens. Agentic multi-turn traces have a theoretical hit of ~0.95-0.97; if the device tier
   alone already holds it (GPU hit near theoretical, host tier never loads back), the host tier will not pay.
2. **Budget host memory before choosing a size.** Per rank pinned = `--hicache-size` x (1 + auxiliary pools). For
   GLM-5.2 the DSA indexer pool adds 22.9-23 % (10,296 B/token indexer vs 44,928 B/token KV on a 78-layer DP-attention
   rank: 103.13 GB next to a 450 GB KV pool; the teammate saw the same ~23 % on PP4 ranks). Multiply by
   ranks per node and compare to (a) free host RAM minus the other processes, (b) the pinned-allocation cap of the
   allocator (GTT = MemTotal/2 node-wide on ROCm), (c) the benchmark's DRAM rule. Keep a margin: the per-rank budget
   check inside SGLang is snapshotted per rank and does not protect the node total (code read).
3. **Make the pool registrable.** On ROCm with the mmap + `hipHostRegister` path, set
   `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB` larger than one rank's pool in GiB, or use the GTT path. Validate by
   driving `cpu_kv_usage` past the old chunk boundary in a real run (a short run that never fills the pool proves
   nothing).
4. **Start with `kernel` IO + `page_first` and `write_through`** (the safe default on MI355X), confirm the tier is
   exercised (backup and load-back counters non-zero, `dropped` 0) and that a host-read-back correctness probe
   passes (a teammate's 16-probe HiCache check: fill > device pool, re-ask, first tokens equal).
5. **Find the operating point first, then A/B `write_back`** at a concurrency where the prefill is the limit (it
   path is gated consistently for all host pools (see Watch out).
6. **If `write_back` and the device pool is full: read the eviction counters** (evictions per step, average ms per
   eviction) and the scheduler-thread blocking calls -> child `hicache-evict-headroom`.
7. **Size sweep last**, at the scoring concurrency, with the counters: host used vs total, host-hit tokens, computed
   tokens, beat time. Keep the smallest size within noise of the best and inside the budget.
8. Open: measure HiCache load-back time per prefill stage (PP) before considering an asynchronous CPU tier
   (`async-cpu-tier`).

Decision rule used on GLM-5.2 (a prior; adapt the band to your own replicates): a HiCache change was kept when the
score moved outside the run-to-run band (>= ~1.3-1.6 % on the 4+4 stacks, single runs) and the counters moved the
expected way (fewer computed tokens or a faster beat). Two conditions are hard because they protect correctness
and the deployment: it has to fit the host-memory budget, and a host-read-back correctness check has to pass. If
several size / policy tweaks in a row land inside the noise band, stop tweaking this lever and re-diagnose the
binding stage (see "Open directions").

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.

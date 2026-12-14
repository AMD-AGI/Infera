# DSv4.1-Flash SGLang PD (2P1D, MI355X) — old sgl gateway vs Infera Rust router 0.3.4, c768 AgentX — packup 2026-12-10

**Goal (lead brief, user 2026-12-10):** reach about the old-gateway best (E1b 339,481.3 tok/s/GPU, 12-02) with the Infera Rust router
(`amd-infera==0.3.4`), with `--router-tokenize on` and the #262 token prefix cache; >= ~300k is the bar for a new InferenceX PR.
**Where/when:** openai cluster, `smci355-ccs-aus-n01-29` (8x MI355X), slurm job 38001; runs 2026-12-10 14:41-16:34Z.

## Result (c768, AgentX FAST 1200 s, same node, same derived image, same engine commands)

| arm | router | tok/s/GPU | TTFT p50/p90/p95 s | ITL p50/p90 ms | P hit (last 1200 s) | ok / err |
|---|---|---:|---|---|---|---|
| e1bsgl | sgl gateway, cache_aware + `--max-tree-size 1073741824`, p2c least_requests | **337,706.9** | 1.61 / 2.45 / 4.87 | 18.15 / 19.73 | 0.9570 | 26,465 / 5 |
| inf1b | Infera 0.3.4 kv-aware 20/2, session affinity prefill, guard completion, decode demand on (w 1e6), router-tokenize on | **325,578.5** | 1.64 / 3.32 / 7.41 | 17.95 / 19.46 | 0.9560 | 25,191 / 6 |

Infera is -3.6% vs the same-node old gateway, above the 300k bar. Not measured: c896 / c1024 (inf1c3 lost to a preemption on n01-33, then a missed grant; see notes.md addendum), replicates.

## CI (InferenceX PR #5589, run 49083567384 attempt 3, mi355x-amds; relayed by the lead)
| conc | tok/s/GPU | cache hit overall | TTFT p50 s | TPOT p50 ms |
|---|---:|---:|---:|---:|
| 768 | 297,895 | 0.532 | 12.6 | 14.9 |
| 896 | 278,676 | 0.523 | 19.0 | 14.1 |
| 1024 | 272,613 | 0.525 | 22.8 | 14.0 |

Three canary failures and their fixes, and the cache-hit metric caveat (OPEN): notes.md "Addendum 2026-12-14".

## Findings (first-hand)
1. With DSv4.1 and 0.3.4, `--router-tokenize on` forwards nothing (`infera_router_tokenize_forward_total{decision="fallback",reason="native_encoder"}`),
   and the token prefix cache is documented as unused by the DSv4 encoder (config.rs). Both are inert here.
2. Router render probe: parity 0 on all workers. The engine prompt starts `<｜System｜>Reasoning Eff…` (engine env
   `SGLANG_DSV41_REASONING_EFFORT=high`); the router renders `<｜User｜>` first. So kv-aware cannot score prefixes; prefill
   affinity comes from session affinity only.
3. Session affinity: 22,814 picks "hit", 4,132 "new", 0 expired/invalid, 0 capacity-reached (cap 65,536, TTL 3600 s). No analogue of
   the old 2^26-char tree cap was hit.
4. The TTFT tail gap sits in each session's first request: new sessions TTFT p90 20.6 vs 8.8 s, p95 52.0 vs 21.9 s; continuing
   p90 2.53 vs 2.16 s (analysis/ttft_split_inf1b_e1bsgl.txt). OPEN hypothesis: Infera places new sessions by load only
   (finding 2), the old gateway by prefix match. Not tested.

## Navigate
REPRODUCE.md (steps) · environment.md · scripts/ (launchers as run) · results/<arm>/ (cfg = resolved engine/router commands, bench =
InferenceX result + metrics, stages.txt.gz = 15 s engine metric samples, router_prom.txt) · results/ledger_rows.csv (incl. E1/E1b refs)
· analysis/ (TTFT split, steady-window hit) · logs_excerpt/ · notes.md (fixes, incidents, gotchas). Full logs: see notes.md "Logs".

## Addendum 2026-12-14: Infera #271 encoder PR

See `results/pr271_20261214/README.md`. Covers the slim version, the SGLang 1.0 adaptation, the two review rounds, and the squash to `bbe9d54fd`. No runs.

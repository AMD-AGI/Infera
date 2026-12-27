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

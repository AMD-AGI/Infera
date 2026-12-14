# Decodebench per-cell medians (GLM-5.2-MXFP4, DCP4 TP4/EP4, EAGLE 5/1/6, sim acceptance 3.61, CUDA graph)

Method: two identical 4-GPU mixed (non-PD) servers on one 8 x MI355X node, one per GPU half; 32 distinct prompts of the
stated length primed (max_tokens 1, so the prefix is fully cached); then waves of the first N prompts with `ignore_eos`;
metric = median of `1000 x running x accept / gen tok/s` over TP0 decode log lines with running == N inside the wave
window (8-18 lines per cell). "A"/"B" = the two pairs with GPU halves swapped. Accept length 3.55-3.67 in all sim cells.
Max-running 80, graph max bs 64, mem 0.85, `HSA_ENABLE_SDMA=0` (amdgpu 6.16 node) unless noted.

## Custom all-reduce ON vs OFF (34K, 2026-10-21)
| N | ON A (GPUs 0-3) | ON B (4-7) | OFF A (4-7) | OFF B (0-3) | ON - OFF |
|---|---|---|---|---|---|
| 8 | 33.0 | 33.1 | 37.0 | 36.8 | -3.9 ms (-11 %) |
| 16 | 43.4 | 43.8 | 47.1 | 47.1 | -3.5 ms (-7 %) |
| 24 | 52.7 | 53.3 | 56.8 | 56.7 | -3.8 ms (-7 %) |
| 32 | 58.9 | 59.4 | 62.7 | 62.8 | -3.6 ms (-6 %) |

## T7 split indexer (torch merge) vs replicated reference (34K, 2026-10-21)
| N | split A | split B | ref A | ref B |
|---|---|---|---|---|
| 8 | 33.6 | 33.4 | 33.2 | 33.3 |
| 16 | 49.3 | 49.8 | 43.6 | 43.4 |
| 24 | 58.7 | 59.6 | 53.0 | 53.0 |
| 32 | 65.5 | 65.9 | 59.2 | 59.2 |
At N = 8 the verify rows (48) are served by the gfx950 fused indexer, so the split hook does not run.

## T9 split (torch, owned pages once per forward, `6ffb90ae6b`) vs reference
| ctx | N | split A | split B | ref A | ref B |
|---|---|---|---|---|---|
| 150K | 8 | 35.2 | 35.1 | 35.0 | 35.0 |
| 150K | 16 | 50.5 | 51.1 | 49.1 | 49.0 |
| 150K | 24 | 60.6 | 61.0 | 61.0 | 60.7 |
| 34K | 16 | - | 49.1 | - | 43.6 |
| 34K | 32 | - | 65.1 | - | 59.0 |

## T10 `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1` (q-rep 78 layers) vs reference (34K, `636cc68dd0`)
| N | kvb A | kvb B | ref A | ref B |
|---|---|---|---|---|
| 8 | 33.0 | 32.8 | 33.3 | 33.4 |
| 16 | 42.1 | 42.3 | 43.8 | 43.8 |
| 24 | 51.3 | 51.4 | 53.2 | 53.0 |
| 32 | 57.7 | 57.5 | 59.3 | 59.3 |
Capacity: weights 102.57 vs 102.23 GB/GPU; max_total_num_tokens 8,869,376 vs 8,894,208. Sim-off gate: check PASS and
40/40 concurrent in both arms.

## T11 `index_share_for_mtp_iteration` true vs false (34K, sim OFF, real draft)
| N | true A | true B | false A | false B |
|---|---|---|---|---|
| 8 | 32.7 | 32.9 | 33.0 | 33.1 |
| 16 | 43.2 | 43.4 | 43.4 | 43.3 |
| 24 | 52.9 | 53.2 | 53.5 | 53.2 |
| 32 | 59.2 | 59.5 | 59.7 | 59.3 |

## T12 split + Triton pack + sort merge (`0347a6d47e`), all arms with kv_b BF16; three pairs
| ctx | N | ref P1 | ref P3 | torch P1 | torch P2 | triton P2 | triton P3 |
|---|---|---|---|---|---|---|---|
| 34K | 8 | 32.9 | 32.8 | 33.2 | 33.2 | 33.2 | 32.7 |
| 34K | 16 | 42.0 | 42.2 | 47.5 | 46.8 | 44.6 | 44.2 |
| 34K | 24 | 51.0 | 51.3 | 57.0 | 57.0 | 53.9 | 53.7 |
| 34K | 32 | 57.7 | 58.1 | 63.7 | 63.5 | 60.3 | 60.1 |
| 150K | 8 | 34.4 | 34.6 | 34.7 | 34.8 | 34.8 | 34.2 |
| 150K | 16 | 47.7 | 47.6 | 49.5 | 49.4 | 46.3 | 46.7 |
| 150K | 24 | 59.1 | 59.0 | 59.5 | 59.0 | 56.3 | 56.0 |
Merge kernel 102 us/layer (eager trace, N 24, 150K).

## T15 split + Triton radix-select merge (`93034eba91`) vs reference, both with kv_b BF16
| ctx | N | rdx A | rdx B | ref A | ref B |
|---|---|---|---|---|---|
| 34K | 8 | 33.0 | 33.3 | 33.0 | 32.9 |
| 34K | 16 | 43.0 | 43.5 | 42.0 | 42.2 |
| 34K | 24 | 52.2 | 52.6 | 51.7 | 51.1 |
| 34K | 32 | 58.6 | 58.8 | 58.1 | 57.6 |
| 150K | 8 | 34.5 | 34.6 | 34.6 | 34.4 |
| 150K | 16 | 45.0 | 44.8 | 47.6 | 47.9 |
| 150K | 24 | 54.9 | 54.8 | 59.0 | 59.0 |
Merge kernel 46 us/layer. Sim-off gate: check PASS, 40/40 concurrent.

## T16 radix merge vs reference at ~200K (cached 199,936 tokens per request), waves x 1200 tokens
| N | rdx A | rdx B | ref A | ref B | delta |
|---|---|---|---|---|---|
| 16 | 45.7 | 45.7 | 50.1 | 50.1 | -4.4 |
| 24 | 56.0 | 56.0 | 62.7 | 62.6 | -6.6 |
| 32 | 63.3 | 63.3 | 72.4 | 72.5 | -9.1..-9.2 (-13 %) |

## T18 (amdgpu 6.14 node, no SDMA override, one pair each, halves NOT swapped, ~180K cached 179,968 tokens)
| A/B | N 16 | N 24 | N 32 |
|---|---|---|---|
| kv_b BF16 + split + Triton: ON / OFF (EP4) | 45.0 / 50.0 (-5.0) | 54.8 / 62.3 (-7.5) | 61.7 / 71.2 (-9.5, -13 %) |
| MoE EP4 / EP1 (both ON) | 45.1 / 42.2 (-2.9 for EP1) | 54.7 / 52.9 (-1.8) | 61.6 / 59.8 (-1.8) |
KV: ON 8,869,120 vs OFF 8,893,952; EP4 8,869,120 vs EP1 8,933,888 tokens.

## Reference: the long-context cost itself (custom AR on, no split)
131K vs 34K: 34.8 vs 33.0 / 47.8 vs 43.6 / 59.8 vs 53.0 ms at N = 8/16/24 (+5 / +10 / +13 %).

## All-gather microbench used for the split break-even (4 ranks, `[2, rows, 2048]` int32, RCCL)
| rows | all-gather graph (us) | all-gather eager (us) | merge torch.topk (us) | x21 layers (ms) |
|---|---|---|---|---|
| 40 | 31 | 36 | 84 | 2.4 |
| 80 | 44 | 50-54 | 57-63 | 2.1-2.3 |
| 120 | 56 | 61 | 59 | 2.4 |
| 160 | 70 | 75 | 62 | 2.8 |
| 240 | 94 | 98 | 69 | 3.4 |
| 320 | 120 | 124 | 84 | 4.3 |
| 400 | 145 | 150 | 95 | 5.0 |
Two runs agreed within ~2 %.

## PD decode step by running count (TP0, AgentX C40, p50 / p90 ms)
| running | r4 A2 (custom AR on, no kv_b / split) | r5b A1 (+ kv_b BF16 + split Triton; other node/driver/sha) |
|---|---|---|
| 9-16 | 50.7 / 61.2 | 47.4 / 55.2 |
| 17-24 | 67.0 / 73.5 | 57.3 / 65.3 |
| 25-32 | 76.4 / 81.3 | 66.6 / 76.4 |
| all | 65.0 / 78.1 | 53.1 / 68.1 |
DPA4 decode reference: ~37 / ~48 ms per DP rank (almost all steps at 1-8 running per DP). PD decode context at C40
(client-side model): ~20.5-21.1 requests, ~179-182K tokens per request, at the profiled instant mean 216K, max ~697K.

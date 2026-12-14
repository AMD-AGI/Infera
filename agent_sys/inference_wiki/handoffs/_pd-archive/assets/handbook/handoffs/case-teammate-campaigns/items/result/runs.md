# All measured rows (teammate campaigns, second-hand unless labelled 'ours')

Values are AgentX total tok/s/GPU unless the label says out (output tok/s/GPU), node tok/s, GSM8K or ms. Simulated acceptance; mostly n=1.

| label | value | reference | delta % | date | status | note |
|---|---|---|---|---|---|---|
| T1 cross-rank Mooncake fix v3 vs base (P8D8 C80 1200 s, node tok/s) | 270759 | 256452 | 5.6 | 2026-10-06 | kept | transfer failures 51 -> 0; client errors 54 -> 0; ITL mean 12.02 -> 12.58 ms; 20 residual ACK timeouts; single run each |
| T1 v4 MC_IB_TIMEOUT=20 (node tok/s) | 264555 | 256452 |  | 2026-10-08 | info | 18 ACK timeouts; 0 failures |
| T2 teammate P8D8 C80 aligned vs ours | 20517.14 | 19513.23 | 5.14 | 2026-09-22 | info | different cluster and nightly; single runs |
| T2 unaligned 1200 s vs aligned 3600 s | 20517.14 | 16891.12 | 21.47 | 2026-09-22 | info | measurement settings alone |
| T2 B4 rebuilt on our cluster (out tok/s/GPU) | 171.43 | 171.95 | -0.3 | 2026-10-09 | info | cross-cluster reproduction |
| T3 C80 -> C112 | 18203.5 | 20115.59 | -9.51 | 2026-09-22 | rejected | P queue 5.6 -> 22.4 s |
| T3 chunk 4096 -> 8192 per rank | 19681.15 | 20602.16 | -4.47 | 2026-09-23 | rejected | per-chunk window doubled |
| T3 R1 guard release A0 -> G0 | 21264.18 | 20166.3 | 5.44 | 2026-09-23 | kept | same node same process; TTFT p90 -29.86 % |
| T3 P KV 3.14M -> 3.40M/rank (out) | 161.86 | 161.66 | 0.12 | 2026-09-24 | neutral | cross-node |
| T3 R4 effective-work score (out) | 115.87 | 168.7 | -31.32 | 2026-09-24 | rejected | misses 4.55 -> 10.92 % |
| T3 prefill session affinity (out) | 172.33 | 168.7 | 2.15 | 2026-09-28 | kept | decode node differed |
| T3 Dynamo-style P score B1 (out) | 168.11 | 172.33 | -2.45 | 2026-09-28 | rejected |  |
| T3 decode radix B2 (out) | 170.53 | 172.33 | -1.04 | 2026-09-28 | neutral | TTFT p90 -12.2 % |
| T3 decode radix + D affinity B3 (out) | 175.75 | 170.53 | 3.06 | 2026-09-28 | neutral | output length +2.93 % confound |
| T3 Triton DSA RB -> B4 | 22755.73 | 21480.65 | 5.94 | 2026-09-28 | kept | P and D switched together |
| T3 decode radix under MTP, P4D4 C40 (node tok/s) | 171279 | 166229 | 3.0 | 2026-09-24 | neutral | not adopted |
| T3 decode HiCache, P4D4 C40 (node tok/s) | 163539 | 171279 | -4.5 | 2026-10-06 | rejected | ITL +6.2 % |
| T4 P8D8 -> P8D4 untuned | 19258.92 | 22521.42 | -14.5 | 2026-10-09 | info | decode KV-bound |
| T4 P8D4 tuning (P-only affinity, graph 64, decode mem 0.90) | 21081 | 19259 | 9.5 | 2026-10-10 | kept | two changes |
| T4 P8D4 + R2 | 23051 | 21081 | 9.3 | 2026-10-10 | kept | node change confounded |
| T4 R2 at P8D8 C80 (out) | 154.79 | 156.37 | -1.01 | 2026-09-24 | neutral | decode KV slack |
| T4 R2 decode hit credit 0.5 | 22927 | 23051 | -0.5 | 2026-10-12 | neutral |  |
| T5 3P1D R1 C144 | 19308 | 19503 | -1.0 | 2026-10-13 | kept | noise; TTFT -6..-8 % |
| T5 3P1D prefill session affinity C144 | 21639 | 19308 | 12.1 | 2026-10-13 | kept | cache share 88 -> 94 % |
| T5 3P1D R2 C144 | 22340 | 21639 | 3.2 | 2026-10-13 | kept |  |
| T5 prefill mem 0.88 + HiCache 400/200 GB C160 | 22279 | 21161 | 5.3 | 2026-10-14 | kept | flat at C144 |
| T5 decode tokenizer workers 4 C144 | 25269 | 22238 | 13.6 | 2026-10-14 | kept | decode frontend CPU-bound |
| T5 decode mem 0.92 C176 | 30291 | 30562 | -0.9 | 2026-10-15 | neutral |  |
| T5 decode mem 0.92 C192 vs C176 | 31829 | 30562 | 4.1 | 2026-10-15 | kept | concurrency changed too |
| T5 2P1D t5b C176 vs 3P1D | 28900 | 30562 | -5.4 | 2026-10-14 | info | prefill-bound |
| T6 2P1D write_back a1-wt2 -> a1-wb C176 | 30659 | 25695 | 19.3 | 2026-10-20 | kept |  |
| T6 shortest-prefill-first a1-spf C176 | 35377 | 30659 | 15.4 | 2026-10-20 | kept | TTFT max 685 s; later found to rely on uninitialised draft KV |
| T6 SPF C192 vs C176 | 33698 | 35377 | -4.7 | 2026-10-20 | rejected |  |
| T6 prefill_complete C192 | 32339 | 33698 | -4.0 | 2026-10-20 | rejected |  |
| T6 prefill MTP a4 cold -> a5-pmtp C176 | 34582 | 33793 | 2.3 | 2026-10-21 | fixed | -0.8 % vs warm 34,862 |
| T7 agg a3 C48 vs external B300 | 31605 | 42047 | -24.8 | 2026-10-15 | info | external reference |
| T7 agg write_back + mem 0.92 C64 | 31221 | 30027 | 4.0 | 2026-10-16 | kept |  |
| T7 agg delayer 20 | 29810 | 31221 | -4.5 | 2026-10-16 | rejected |  |
| T7 agg delayer 120 + mem 0.90 | 32228 | 31221 | 3.2 | 2026-10-16 | kept | partly noise |
| T7 agg TP8/DP8 C128 | 23366 | 31221 | -25.2 | 2026-10-16 | rejected |  |
| T7 DP spec prefill coordination a7d | 29307 | 32228 | -9.1 | 2026-10-17 | rejected |  |
| T7 delayer piggyback same node | 31004 | 31605 | -1.9 | 2026-10-20 | rejected | cross-node looked +6.6 % |
| T7 index_share true vs false C48 | 32675 | 33098 | -1.3 | 2026-10-20 | neutral |  |
| T7 TOPK_V2 true C48 | 34662 | 31931 | 8.6 | 2026-10-20 | kept | GSM8K 0.980 |
| T7 custom AR garble fix (GSM8K 200q correct) | 0.985 | 0.745 |  | 2026-10-20 | fixed | 59 -> 0 garbled |
| T8 2P1D fused v0.5.22 C176 | 35637 | 35377 | 0.7 | 2026-10-21 | info |  |
| T8 1P(TP4)+1D(TP8) C64 vs 2P1D C64 | 23241 | 18202 | 27.7 | 2026-10-21 | kept |  |
| T8 PP4 chunk 16384 -> 8192 C88 | 29071 | 28202 | 3.1 | 2026-10-21 | kept |  |
| T8 PP4 + prefill MTP C64 vs TP4/DPA cold | 27253 | 23241 | 17.3 | 2026-10-22 | kept | two variables |
| T8 2P(PP4)+1D C176 | 38392 | 35637 | 7.7 | 2026-10-22 | kept | C192 36,781 |
| T8 4+4 C80 (8 GPUs) vs 2P1D C176 (16 GPUs) | 37310 | 35637 | 4.7 | 2026-10-22 | kept | 4+4 C64 32,532; shape, PP4 and prefill MTP changed together |
| ours llr1 reproduction of 4+4 C80 | 37392 | 37310 | 0.2 | 2026-10-24 | info | our run on the teammate kit |
| T8 decode request weight 1P1D C88 | 27186 | 26462 | 2.7 | 2026-10-23 | kept | interactivity p90 +43 % |
| T8 decode request weight 4+8 C88 | 31088 | 29071 | 6.9 | 2026-10-23 | kept |  |
| T8 PD decode custom AR 4+4 C80 | 37400 | 37310 | 0.2 | 2026-10-23 | neutral | correct |
| T8 DCP4 plan A 4+4 C80 | 30903 | 37310 | -17.2 | 2026-10-23 | rejected |  |
| T8 pp-async-batch-depth 1 4+8 C112 | 32235 | 30071 | 7.2 | 2026-10-24 | fixed | needs v3 patch for long prompts |
| T8 PP layer split 19/19/20/20 | 29758 | 30071 | -1.0 | 2026-10-24 | rejected |  |
| T9 llr37 + v3 patch vs our llr37 mean | 48360 | 48408 | -0.1 | 2026-10-27 | fixed | long-context correctness restored; reference = our two runs (48,713 / 48,103) on our node pair, value on the teammate's node pair |
| T9 E1 eviction headroom 512K | 49807 | 48360 | 3.0 | 2026-10-27 | kept |  |
| T9 E1 replicate | 49631 | 48360 | 2.6 | 2026-10-28 | kept | mean of two +2.8 % |
| T9 HC300 + E1 | 49583 | 48360 | 2.5 | 2026-10-28 | neutral | no gain over E1 |
| T9 HC500 + E1 | 50574 | 48360 | 4.6 | 2026-10-28 | info | beyond the host DRAM budget used |
| T9 Triton sparse MLA > 2 GiB (ms per layer) | 5.12 | 3.71 | 38.0 | 2026-10-27 | open | microbench |

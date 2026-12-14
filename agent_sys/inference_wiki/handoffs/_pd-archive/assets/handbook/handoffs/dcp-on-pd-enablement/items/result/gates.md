# DCP-on-PD gates and first perf point (GLM-5.2, same-node 1P1D P4D4, 2026-10-21/22)

Prefill: TP4 + DPA4, DCP1, no EAGLE (mode N), mem 0.85, HiCache on. Mode N sends 0 draft entries, so no GPU gate below exercises the sharded-draft relayout. Decode: TP4/EP4 + DCP4, EAGLE 5/1/6, triton DSA, fp8 KV.

| Label | Mode | Acceptance | Requests | Result | Status |
|---|---|---|---|---|---|
| CPU unit tests | CPU | - | - | 27 passed, 18 subtests (T1, T2 fail-first) | fixed |
| pdBe-r1 (branch ae529c96bf) | eager | sim off, real draft | 5 | math 29 x2; passkey 8K/34K/96K PASS; prefill pack buffers 4 x 351.0 MB per DP rank; decode KV 9,764,096 | fixed |
| pdBe-r5g (branch 93034eba91) | CUDA graph | sim off | 5 | PASS, real accept length 2.85 (mode N; no mixed comparison) | fixed |
| Sharded-draft relayout on GPU (mode S, prefill with EAGLE) | - | - | - | never run (CPU T1/T2 only) | open |
| 40-concurrent sim-off, GSM8K, real-acceptance vs mixed | - | - | - | not done | open |
| pdE2-r1 (DP2 x DCP2 decode) | eager | sim off | 40 | 0/40 garbled | info |
| pdE2-r2 / r5 / r6 (DP2 x DCP2 decode) | graph | sim off | 200 / 240 / 320 | 3 / 13 / 27 garbled | open (unbisected) |
| pdBeperf-r4 A2 | graph, custom AR on | sim 3.61 | AgentX C40, 3600 s | 18,321 tok/s/chip, TPOT mean 19.7 ms (non-DCP PD baseline 22,114, TPOT 12.1 ms; -17.2 %) | single run; not a one-variable A/B (debug agent on, index_share false); perf verdict in parent |

Upstream reference (second-hand, PR #44322, mixed TP4/EP4, MI355X): main with triton forced = math "Comments", passkey
garbled; after #44322 = 29, passkey 3/3, GSM8K 0.953 (= no DCP), MTP accept length 3.47 (no DCP 3.11).

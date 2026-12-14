# Prefill HiCache runs (GLM-5.2, MI355X, AgentX 3600 s, simulated acceptance)

Score = total tok/s per GPU. A1 = fresh stack, A2 = warm stack after `flush_cache` (scored). Single runs unless noted.

## Host size, same-node 1P1D P4D4, SGLang 0.5.21 (first-hand)

| run | node / build | HiCache /rank | host tokens /rank | stack | CONC | score | qps | mean ISL | TTFT mean / p95 s | TPOT ms | GPU hit | CPU hit | computed prompt tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hc50 A2 | node-B / build 2 | 50 GB | 1,112,896 | warm | 40 | 20,112 | 1.119 | 142,664 | 8.41 / 30.92 | 11.87 | 0.930 | 0.000 | 46.53 M |
| hc50 A1 | node-B / build 2 | 50 GB | 1,112,896 | fresh | 40 | 17,733 | 1.044 | 134,925 | 9.26 / 33.71 | 14.25 | 0.939 | absent | 47.02 M |
| e2g A2 (ref) | node-A / build 1 | 450 GB | 10,016,064 | warm | 40 | 22,114 | 1.181 | 148,711 | 5.30 / 19.21 | 12.05 | 0.926 | 0.021 | 38.26 M |
| e2g A1 (ref) | node-A / build 1 | 450 GB | 10,016,064 | fresh | 40 | 19,640 | 1.100 | 141,791 | 7.61 / 28.70 | 14.33 | 0.941 | 0.017 | 36.59 M |
| k1 A2 | node-A / build 1 | 360 GB | 8,012,864 | warm | 44 | 21,342 | 1.186 | 142,958 | 8.55 / 28.87 | 12.4 | 0.859 | 0.074 | 48.21 M |
| k1 A1 | node-A / build 1 | 360 GB | 8,012,864 | fresh | 44 | 20,729 | 1.163 | 141,612 | 7.40 / 27.03 | 15.07 | 0.912 | 0.036 | 47.25 M |
| X1 (C44 ref for k1) | node-A / build 1 | 450 GB | 10,016,064 | warm | 44 | 21,773 | 1.207 | - | - | - | - | - | - |
| e1c r2 | node-A / build 1 | ratio 1.5 = 153.81 GB | 3,423,488 | fresh, decode mem 0.85 | 40 | 21,048 | 1.152 | 145,211 | 5.14 / 17.62 | 13.34 | 0.944 | 0.014 | 38.21 M |

hc50 vs e2g: A2 -9.05 %, A1 -9.71 %; differs also in node, image build, cache location and a foreign container.

## Host size, other shapes

| run | shape / version | HiCache /rank | CONC | score | reference | delta | evidence |
|---|---|---|---|---|---|---|---|
| armA S154 | 8-expert synthetic model, v0.5.19, same-node P4D4 | 154 GB | 56 | 23,892 | - | - | experiment |
| r001-hc274 | same | 274 GB | 56 | 26,462 | 23,892 | +10.76 % | experiment |
| r001-hc450chunk512 | same | 450 GB | 56 | 26,071 | 23,892 | +9.1 % (computed) | experiment |
| HiCache off (phase A) | 1P1D P8D8, 1200 s, another cluster | off | 80 | 15,518.71 | - | - | second-hand |
| HiCache on (phase B) | same, ratio 1.5 = 211.84 GB KV + 48.55 GB indexer | ratio 1.5 | 80 | 16,891.12 | 15,518.71 | output +0.99 %, TTFT p90 -25.9 % | second-hand |
| HC500 | 4+4, v0.5.22-based, llr37-v3 | 500 GB | 104 | 49,909 | 48,360 | +3.2 % | second-hand |
| HC500+E1 | same | 500 GB | 104 | 50,574 | 48,360 | +4.6 % | second-hand |
| HC300+E1 | same | 300 GB | 104 | 49,583 | 49,807 (E1 at 250 GB) | -0.4 % | second-hand |

## Write policy and IO backend

| run | change | shape | CONC | score | reference | delta | status | evidence |
|---|---|---|---|---|---|---|---|---|
| a1-wb | write_through -> write_back (prefill restart only) | 2P1D, v0.5.21, another cluster | 176 | 30,659 | a1-wt2 25,695 | +19.3 % | kept | second-hand |
| ppdc1 | write_back | cross-node PP4 prefill + DCP4 decode, HiCache 260 GB/rank | 56 | 27,426 | - | - | reference | experiment |
| ppdc3 | ppdc1 with write_through | same | 56 | 27,457 | 27,426 | +0.1 % | neutral | experiment |
| wts48 A2 | write_through -> write_through_selective | same-node P4D4, HiCache 450 GB, prefill mem 0.88 | 48 | 21,226 | q1 A3 22,306 | -4.8 % | rejected | experiment |
| wts64 | wts48 stack at C64 | same | 64 | 8,681 | 21,226 (C48) | collapse | rejected | experiment |
| llr16 | io kernel -> direct, layout page_first -> page_first_direct | 4+4, HiCache 250 GB/rank write_back | 80 | stopped early | llr14 prefill PP0 ~2.0 batch/s | PP0 0.21 batch/s | rejected | experiment |

a1-wb details (teammate): completed requests 12,439 -> 14,192, cache share 93.0 % -> 95.3 %, new compute
28.9k -> 22.9k tok/s, prefill queue 16.5 -> 10.9 s, decode waiting for transfer 10.06 -> 8.28 per rank, full chunk
1,699 / 1,654 -> 1,942 / 1,847 ms. wts64: qps 0.572, ISL 120,479, TTFT 107.15 / 307.53 s, GPU hit 0.428, CPU hit
0.185, warm-up alone 5,354 s.

## Tier hit split vs concurrency

| setup | point | GPU hit | CPU (host) hit | overall |
|---|---|---|---|---|
| P8D8 v0.5.19, ratio 1.5 | C80 / C256 | 94.25 % / 34.41 % | 0.56 % / 31.45 % | 94.81 % / 65.85 % |
| same-node P4D4 v0.5.21, 450 GB | C48 (G4) | 0.925 | 0.018 | - |
| same | C64 (G2 / G3 / G4) | 0.837 / 0.773 / 0.737 | 0.073 / 0.131 / 0.165 | - |

## Host pool registration (first-hand)

| config | pool /rank | registrations | result |
|---|---|---|---|
| c44d, default CHUNK_GB=256 | 450 GB (~419 GiB) | 2 | prefill MAF once slots >= 6,118,144 were used |
| no-model repro, CHUNK_GB=256 | ~420 GiB | 2 | read at boundary-4096 OK, boundary+4096 MAF rc 134 |
| CHUNK_GB=512 (repro + e2b4 / e2c in service) | 450 GB | 1 | reads at 0/200/300/419.999 GiB correct; pool to ~100 %, MAF 0 |
| PR #42553 GTT smoke | 150 GB | hipHostMalloc | alloc 5.31 s, D2H/H2D OK, free 0.52 s |

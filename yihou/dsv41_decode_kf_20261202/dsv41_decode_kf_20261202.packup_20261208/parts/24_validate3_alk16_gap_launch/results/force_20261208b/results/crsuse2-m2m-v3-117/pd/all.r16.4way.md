# force pass v2 r16 on crsuse2-m2m-v3-117, c320, arms in order: on (aln16) / forces (afs16) / force (afo16) / overlay (alk16)
arm=overlay (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx4

| metric | overlay |
|---|---|
| tok/s/GPU | 193,607.15 |
| out tok/s/GPU | 1,443.23 |
| TPOT p50 ms | 8.67 |
| TPOT p90 ms | 10.52 |
| ITL p50 ms | 8.67 |
| ITL p90 ms | 10.52 |
| intvty p50 | 89.89 |
| TTFT p50 s | 1.11 |
| TTFT p90 s | 1.90 |
| qps mean | 11.88 |
| OSL mean | 973.75 |
| duration s | 1,228.97 |

## D decode step by #running-req bin (bins 1-20, 21-40, 41-64 are the target) and accept length
s16-alk16-2p1d4-stickyp2-mr1024-m085d084: window 14:14:49+1200.0s lines=4281 running mean=23.6 gen_tput/rank mean=2834 accept mean=3.508 step_ms median=28.81
   running   1-20   n=1399 step_ms median= 21.82 mean= 88.53 accept mean=3.508
   running  21-40   n=2767 step_ms median= 30.14 mean= 30.57 accept mean=3.508
   running  41-64   n= 115 step_ms median= 39.72 mean= 44.01 accept mean=3.509


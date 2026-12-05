# AKLR e2e native run 10, c320, AKLR image, arms: native
arm=native (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric | native |
|---|---|
| tok/s/GPU | 189,254.00 |
| out tok/s/GPU | 1,418.79 |
| TPOT p50 ms | 9.94 |
| TPOT p90 ms | 11.13 |
| ITL p50 ms | 9.94 |
| ITL p90 ms | 11.13 |
| intvty p50 | 84.30 |
| TTFT p50 s | 1.00 |
| TTFT p90 s | 1.69 |
| qps mean | 11.68 |
| OSL mean | 972.76 |
| duration s | 1,227.10 |

s16-nax10-2p1d4-stickyp2-mr1024-m085d084: window 08:11:49+1200.0s lines=3954 running mean=25.1 gen_tput/rank mean=2745 accept mean=3.504 step_ms median=32.05
   running   1-20   n=1337 step_ms median= 22.86 mean= 86.95
   running  21-40   n=2483 step_ms median= 34.06 mean= 34.04
   running  41-64   n= 134 step_ms median= 39.95 mean= 40.05

## AKLR serving on D, arm native (AKLR_TRACE, distinct points per process)
## /n/s16-nax10-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 0

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|

| served schema | contract | language | origin | served points |
|---|---|---|---|---|

main (non-PR) schemas served: 0

| plugin target | results |
|---|---|

PR contracts with NO served point: none

# AKLR e2e native run 3, c0, AKLR image, arms: native
arm=native (no AKLR) img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric |  |
|---|
| tok/s/GPU |  |
| out tok/s/GPU |  |
| TPOT p50 ms |  |
| TPOT p90 ms |  |
| ITL p50 ms |  |
| ITL p90 ms |  |
| intvty p50 |  |
| TTFT p50 s |  |
| TTFT p90 s |  |
| qps mean |  |
| OSL mean |  |
| duration s |  |

Traceback (most recent call last):
  File "/k/decode_steps_b20.py", line 9, in <module>
    client = open(f"{run}-c320/bench/client.log", errors="replace").read()
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/n/s16-nax3-2p1d4-stickyp2-mr1024-m085d084-c320/bench/client.log'

## AKLR serving on D, arm native (AKLR_TRACE, distinct points per process)
## /n/s16-nax3-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 0

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|

| served schema | contract | language | origin | served points |
|---|---|---|---|---|

main (non-PR) schemas served: 0

| plugin target | results |
|---|---|

PR contracts with NO served point: none

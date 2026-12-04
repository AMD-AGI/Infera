# AKLR e2e all run 1, c320, AKLR image, arms: off on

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
FileNotFoundError: [Errno 2] No such file or directory: '/n/s16-alf1-2p1d4-stickyp2-mr1024-m085d084-c320/bench/client.log'

## AKLR serving on D, arm off (AKLR_TRACE, distinct points per process)
Traceback (most recent call last):
  File "/k/trace_summary.py", line 62, in <module>
    main(sys.argv[1], arg(2), set(arg(3)))
  File "/k/trace_summary.py", line 21, in main
    for line in open(path, errors="replace"):
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/n/s16-alf1-2p1d4-stickyp2-mr1024-m085d084/d0/server.log'

## AKLR serving on D, arm on (AKLR_TRACE, distinct points per process)
Traceback (most recent call last):
  File "/k/trace_summary.py", line 62, in <module>
    main(sys.argv[1], arg(2), set(arg(3)))
  File "/k/trace_summary.py", line 21, in main
    for line in open(path, errors="replace"):
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/n/s16-aln1-2p1d4-stickyp2-mr1024-m085d084/d0/server.log'

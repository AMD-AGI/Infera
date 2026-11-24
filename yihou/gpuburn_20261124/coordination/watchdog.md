# Watchdog log (every 10 min while GPUs busy)

- 2026-11-24T11:44:45Z check1: containers 8/8 up (20 s); busy 100% x8; power 1399-1401 W; container cpu 0.20-0.29%; pool: job 309042 RUNNING, pool gpu_use=0% (pool sample likely pre-burn, recheck); no anomaly
- 2026-11-24T11:52:07Z STOP: leader reports crusoe test finished and node released; watchdog ended after 1 check (no anomaly; pool gpu_use=0% watch item not rechecked)
- 2026-11-24T12:31:12Z phase2 check1 (job 309095, crsuse2-m2m-v3-182): containers 8/8 up (~1 min, image rocm/sgl-dev:v0.5.23-rocm724-mi35x-20261111); busy 100% x8; power 772-1401 W (GPU5 772 W, GPU7 1065 W lowest; containers ~1 min old, recheck); container cpu 0.06-0.19%; pool: RUNNING, pool gpu_use=0% (same as phase 1; recheck); pool manager notes openai squeue failing since 12:30:28Z (not this job); no anomaly
- 2026-11-24T12:50:36Z STOP: leader reports crusoe phase-2 test finished and node released; watchdog ended after 1 check (no anomaly; GPU5 772 W low-power and pool gpu_use=0% watch items not rechecked)

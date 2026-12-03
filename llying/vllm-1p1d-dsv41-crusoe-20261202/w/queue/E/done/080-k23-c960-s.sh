# Screen: k23 (k11 + decode max-num-seqs 512 + 6 GiB allocator cushion + decode GMU 0.945) @ c960. Root cause of the k15/k18/k20
# OOMs (analysis/d-runtime-memory-growth.zh-CN.md): with max-num-seqs 512 vLLM's post-capture sampler warm-up caches only ~3.2 GiB
# of free blocks; the DSpark verify step samples reqs x (k+1) rows, and each new row maximum maps a new segment until device free
# = 0 MB and ROCr cannot allocate scratch for an RCCL ncclDevKernel_Generic_1 launch. Pass = the whole run with torch reserved
# flat (steplog-d M rows) and free >= ~3 GiB; "[d_alloc_cushion] ... cushion 6.00 GiB" on both decode ranks. No numerics change.
# Stop / re-plan if reserved still grows ~2 min into the ramp. No AgentX retry (a repeat would fail the same way).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k23-k11-dmns512-cushion.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-080-k23-c960-s-1203T1607 start=2026-12-03T16:07:37Z min=87

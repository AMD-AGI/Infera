# k29 (12-04, crusoe) = k24 (k23 + k=2) + k27's prefill change (max-num-batched-tokens 32768 + prefill GMU 0.93).
# E/130 (k27 vs k23, c960, v3-030): P full step 32k 448 ms = 13.7 us/token vs 16.0 (-15%) with larger context, free >= 4.9 GiB
# whole run (no OOM), cache hit 0.981 unchanged; end to end flat at c960 (decode-bound), TTFT p50 +0.2 s (longer steps).
# Its value is P headroom at concurrencies where P queues -> test at c1024+ on top of the best D config.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
P_ARGS_X+=(--max-num-batched-tokens 32768)
export PREFILL_GMU=0.93

# k13 (12-03, crusoe) = k10 + decode GMU 0.95 -> 0.96 (as k06, now on k10). k06 gave nothing at c928 with c30 (decode KV p90
# 0.91, decode bound by step compute). With k10 @ c960 (A/130) decode KV is the next limit: usage avg 0.84, p90 0.97,
# ~7 requests waiting per rank. 0.96 adds ~2.9 GiB (+3%) decode KV; k08's graphs took +1.26 GiB, so check the whole run
# for HSA_STATUS_ERROR_OUT_OF_RESOURCES / OOM (b06's 0.97 failed after ~70 min with the old 16k decode batch).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k10-k09-k08.sh
export DECODE_GMU=0.96

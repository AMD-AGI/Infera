# One variable vs 010: prefill sparse MLA applies Q RoPE + fp8 cast itself (k02; vllm#67800 + aiter#7997).
# Unit test 12-02 v3-117: PASS, 8.7-10.6 ms per 16k-token P step (~3.5%). Gate run in burst1/005 before this.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k02-psmla-rope.sh EST_MIN=180
export ARM
# rc=0 node=crsuse2-m2m-v3-221 job=377248 run=cr-030-k02-psmla-rope-c896-1202T1254 start=2026-12-02T12:54:14Z min=107

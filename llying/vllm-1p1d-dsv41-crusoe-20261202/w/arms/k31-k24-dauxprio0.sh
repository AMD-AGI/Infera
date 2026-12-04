# k31 (12-04, crusoe) = k24 with the decode aux (shared-expert) stream back at normal priority (drops D AUX_STREAM_PRIORITY=1,
# from c1-dshexp / a02). analysis/d-step-breakdown #2: in the k93 trace the shared expert starts together with the router's
# gate GEMM and the router (critical path) stretches 21 -> 59 us per layer (~1.5 ms per step); a normal-priority aux
# stream should yield to the main stream's router. Env only, bit-exact. Unknown: whether HIP graph replay keeps the
# capture streams' priorities at all (then no change). Judge: steplog-d decode-only intercept vs k24 on the same node.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == AUX_STREAM_PRIORITY=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")

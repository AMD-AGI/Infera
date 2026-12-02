# k90 (12-02, crusoe, diagnostic only, never scored) = c30 with VLLM_LOGGING_LEVEL=DEBUG on both legs: the profiling run
# prints the memory breakdown (weights / non-torch / torch peak / cudagraph) so the ~29 GiB "non-torch" share of P and D
# can be attributed (vllm-feature-survey #2b; each GiB returned to D KV is ~+1.2% D KV tokens).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/c30-dmnbt-np.sh
P_ENV_X+=(VLLM_LOGGING_LEVEL=DEBUG)
D_ENV_X+=(VLLM_LOGGING_LEVEL=DEBUG)

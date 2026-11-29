# c2 (11-29, AUS) = c1 + prefill without CUDA graphs (cudagraph_mode NONE). r1-capacity only dropped prefill's FULL
# decode graphs; its PIECEWISE graphs are still captured and take 11.0-12.2 GiB per rank (a01 up log) out of the
# 75.9 GiB KV budget. Prefill steps are ~16k tokens and run eager anyway, so the graphs buy nothing there; the memory
# goes to the prefix cache (+~15% KV per rank). Single variable vs c1 (R22 had changed 32k steps and no-graph together).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c1-dshexp.sh
P_ARGS_X=(--compilation-config '{"cudagraph_mode":"NONE"}')

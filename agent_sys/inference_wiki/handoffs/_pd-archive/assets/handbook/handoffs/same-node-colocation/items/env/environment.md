# Environment (same-node PD bring-ups 2026-09-22 .. 2026-10-10; teammate notes 2026-09-28 and 2026-10-20)

| item | value |
|---|---|
| shape | same-node 1P1D P4D4: one <tuning-node>, prefill GPU0-3 / decode GPU4-7; each leg TP4 with 4 attention-DP ranks (DPA); decode EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`. Teammate (second-hand): two TP4 prefill instances on one node (2P1D, v0.5.22) and an extra prefill worker in a multi-node layout |
| GPU | 8 x MI355X (gfx950) per node |
| host | kernel 6.8.0-107-generic, amdgpu 6.14.14; `net.ipv4.ip_local_port_range` 32768-60999 (reserved 30000-32767); `kernel.pid_max` 4,194,304 |
| ROCm / RCCL | ROCm 7.2.0 (HIP 7.2.26015, ROCr 1.18); RCCL 2.27.7 (0d2c4fd) |
| image | `${IMAGE}`: September = SGLang 0.5.19.dev20260917 (a9fb1c3238) ROCm image + local patches; October = SGLang v0.5.21-based ROCm 7.2.0 image + local patches, Mooncake faae8dd4 + a port of Mooncake PR #4340; teammate = SGLang v0.5.22-based image |
| model | GLM-5.2-MXFP4 at `${MODEL_DIR}`, fp8_e4m3 KV, mem fraction 0.85 (September) |
| containers | `--network host --ipc host --init`, private PID namespace per container (default); one bind-mounted JIT cache root per role |
| KV path | Mooncake HIP transport over XGMI (same host); handshake to the advertised `HOST_IP` |
| harness | vendored copy of the repo's PD bench harness with three same-node diffs (`items/code/samenode-harness.patch`), later lineage adds `DECODE_PID_OFFSET`, `port_preflight`, census gate |
| ports kept (October) | etcd 24501/24502, router 28100, engines 29101 / 29357 (stride 256), bootstrap 28198, kv-events 25657, snapshot 28901 |
| fix in force (October) | `ENGINE_PORT_STRIDE=256`, fixed ports < 30000, `DECODE_PID_OFFSET=30000`, `ENGINE_PID_HOST=0`, `IPC_MODE_LEGACY=0`, `SAME_NODE_START_GATE=health` |

Secrets / access needed (no values): docker on the node; `docker exec` and read access to the host's `/proc/net/unix`
and `ss` output for the census and the port preflight.

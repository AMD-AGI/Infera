# Environment (same-node PD rounds 2026-09-22 and 2026-10-09 .. 2026-10-10; teammate kit note 2026-10-24; pool node 2026-10-26)

| item | value |
|---|---|
| shape | same-node 1P1D P4D4: one node, prefill GPU0-3, decode GPU4-7 (rounds 7/8 and 9 also tried the swap); each leg TP4 with 4 attention-DP ranks (DPA); decode EAGLE 5/1/6 with `SGLANG_SIMULATE_ACC_LEN=3.61` |
| nodes | <node-C>, <node-D> (September); <node-A> (plain ssh, `--pid host` allowed); <node-B> (cluster-managed, docker authorization plugin denies `--pid=host`); <pool-node> (October, open failure) |
| GPU | 8 x MI355X (gfx950) per node |
| host | Ubuntu 24.04 host, kernel 6.8.0-107-generic, amdgpu 6.14.14; `pid_max` = 4,194,304; ephemeral ports 32768-60999 (reserved 30000-32767) |
| ROCm | 7.2.0 (rocm-core 7.2.0-43), HIP 7.2.26015, ROCr (hsa-rocr) 1.18; HIP/ROCr libraries byte-identical between the v0.5.19 and v0.5.21 images |
| RCCL | 2.27.7 (0d2c4fd) |
| image | `${IMAGE}`: September = SGLang 0.5.19.dev20260917 (a9fb1c3238) ROCm image + local patches; October = SGLang v0.5.21 ROCm 7.2.0 base (upstream release image, mi35x) + local patches, rebuilt with Mooncake faae8dd4 + a port of Mooncake PR #4340 |
| model | GLM-5.2-MXFP4 at `${MODEL_DIR}`, fp8_e4m3 KV |
| container flags | `--network host --ipc host --shm-size 32g --device /dev/kfd --device /dev/dri --device /dev/infiniband --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --init`; private PID namespace per container (default) |
| per-role env | `HIP_VISIBLE_DEVICES` 0-3 / 4-7; `HSA_NO_SCRATCH_RECLAIM` prefill 0 / decode 1 |
| KV path | Mooncake HIP transport over XGMI (`MC_TE_FILTERS=<non-existent device>` -> `Found 0 HCAs`; do not use `MC_DISABLE_HIP`) |
| fix in force | `DECODE_PID_OFFSET=30000`, `ENGINE_PID_HOST=0`, `IPC_MODE_LEGACY=0`, `DEBUG_AGENT=0`; fixed ports < 30000 |
| micro-tests | no-model ctypes tests (`items/code/ipc_sockname.py`, `items/code/ipc_xcontainer.py.txt`), one GPU per container, same `${IMAGE}` |
| teammate kit (second-hand) | 2P1D: two TP4 prefill instances on one node with `--ipc host`; prefill instance 1 burns 30,000 PIDs |

Secrets / access needed (no values): docker on the node; permission to run `docker exec` and to read the host's
`/proc/net/unix` (for the census).

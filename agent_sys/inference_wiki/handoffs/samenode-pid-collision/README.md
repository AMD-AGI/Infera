# Case: the same-node 'RCCL init race' was a PID-namespace collision (ROCr @hsa<pid> socket, CLR same-PID guard)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/README.md)

## Purpose

This is a debugging case from bring-up, not a throughput lever. It applies whenever two GPU engine containers (prefill and decode legs of one PD deployment, or two prefill instances) run on the **same node** with a shared host network namespace (`--network host`) and/or `--ipc host`, each in its **own private PID namespace** (the docker default), and talk to each other through HIP IPC (RCCL P2P channels, Mooncake HIP transport for KV).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/README.md)

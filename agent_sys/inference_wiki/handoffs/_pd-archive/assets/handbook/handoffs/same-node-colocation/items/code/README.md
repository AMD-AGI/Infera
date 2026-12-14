# items/code

## samenode-harness.patch

What: the three harness diffs that made a cross-node PD bench harness launch both legs on one node
(2026-09-22). Paths are relative to the harness root (`launch.sh`, `tools/topology.py`, `tools/agentx_env.py`).

- `tools/topology.py`: `load()` used to reject two rows that share a node or an IP. It now rejects only an exactly
  duplicated `(role, node, data_ip)` row. The row index numbering is unchanged, because every port is derived
  from it.
- `launch.sh`: (a) `ENGINE_PORT_STRIDE` (default 1) multiplies the row index for the engine `--port` only, so the
  two legs' SGLang-derived port blocks (`--port + 233 ...`) do not overlap; 256 was used. (b) the same-node start
  gate: before starting a row whose node already has a started leg, wait for that leg's `/health`
  (`SAME_NODE_START_GATE=health|off`, `ENGINE_START_STAGGER_S`).
- `tools/agentx_env.py`: mirrors `ENGINE_PORT_STRIDE` in the benchmark client's URL derivation.

Why: each was one observed same-node failure (topology refusal, `zmq.error.ZMQError: Address already in use`,
wrong client port). Every change is a no-op for a cross-node topology (stride default 1, gate fires only when a
node repeats).

How: `git apply` at the harness root, then set `ENGINE_PORT_STRIDE=256` in the run config.

Caveat: the code comment above the start gate calls the RCCL init failure "a RACE, not a config error". That
reading was later superseded: the failure was a PID-namespace collision (child handoff `samenode-pid-collision`,
which carries the PID-offset patch and the census script). The gate is harmless but not the fix. The later
October lineage added `port_preflight` (all fixed ports < 30000 and free; shown in `items/command`).

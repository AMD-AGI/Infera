# Code in the operations branch

This parent handoff carries no patch of its own. The branch-level gates are shell functions in `items/command`:

- `vram_gate` - what: block until every GPU of every node of the round is at the idle VRAM floor on two consecutive
  reads >= 60 s apart; unreadable = not idle. Why: after large pinned host pools VRAM release took 10-40 min (10-65 min second-hand) and a
  relaunch into that window jammed startup (sub-item `vram-teardown`). How: derived from the v0.5.21 harness
  `gpu_idle_gate` (`rocm-smi --showmeminfo vram --json`, max < 400 MiB, 80 iterations) and the earlier
  `wait_gpus_free` (fail-closed on unreadable nodes).
- `owner_rm` - what: remove only own exited/created containers whose server logs are already saved, without `-v`,
  dry by default. Why: shared nodes; removal is irreversible (sub-item `shared-host-safety`). How: desensitized from the
  user-approved `rm_old` script of 2026-10-23 (name-prefix, state and saved-log guards; prints every decision).
- `teardown_timing` - what: stop by exact names and log per-GPU VRAM every 30 s until drained, so the drain time of a
  new model/pool size is measured rather than assumed.

Code that IS a lever or a fix lives in the child handoffs: `version-migration` (KV-metrics non-blocking send,
absorb-BMM config), `same-node-colocation` (same-node harness patch), `image-provenance` (in-image marker verifier),
`runtime-patch-delivery` (mount diff classifier, idempotent applier, kit hooks), `cluster-preemption` (hold script,
job-bound container guard, stop before MaxWall), `storage-host-limits` (score recomputation from the per-request
export), `shell-harness-traps` (shell guards + self-test).

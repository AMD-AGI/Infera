# Team polls (leader, every 20 min)

## 2026-11-24T11:45Z
- researcher: survey.md done (tools, wheel sizes, ROCr spin root cause, smi semantics). Downloaded source snapshots in research/src_dl (1.3 MB) — fine. No issue.
- leader: MI300X done (results/cpu_matrix.txt, mi300x_local.txt); skill scripts tested locally; crusoe request r-1124193804-045b waiting for grant.
## 2026-11-24T11:40:29Z
- mission check: steps 1,2 done; 3 waiting (crusoe job 309040 PENDING); 4 drafted (skill/gpu-burn), GREEN test running.
- researcher: finished, idle. No issue.
- skilltester: running (no yihou-gpuburn containers alive at poll time). No issue recorded yet.
- 2026-11-24T11:42:24Z skilltester done: all steps PASS; 11 doc/status critiques -> fixed (status filtered to burn containers + per-GPU busy/power/vram + KFD PIDs; SKILL.md isolation/stop/sample/verify sections).
## 2026-11-24T11:52:47Z final: all 4 mission steps done; crusoe node released 11:53Z; skill installed ~/.claude/skills/gpu-burn; commit 1cb5fbc42. Timers removed.
## 2026-11-24T12:27:22Z phase 2: 5 loads pass on MI300X (slim+sglang); crusoe r-1124202624-82b6 requested; no teammates active.
## 2026-11-24T12:28:03Z poll: on path (MI300X done, MI355X pending job). No active teammates; watchdog to be spawned at grant.
## 2026-11-24T12:55:31Z phase 2 DONE: MI300X+MI355X pass; node released; skill installed; commit 2d26266eb. researcher: per-kernel wakeup question pending.
## 2026-11-24T12:59:53Z closed: researcher §5 tested (scratch limit: no effect); watchdog2 items explained; timers removed.

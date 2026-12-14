# Patches (desensitized copies; base = local SGLang DSA DCP/PD branch at sglang ab7a898b77)

Only change vs the originals: the author tag in the comments was removed (`# gmu:`), and the counter attribute was
renamed from an author-prefixed name to `_gmu_it`. The code is otherwise byte-identical.

| File | What | Why | How to apply |
|---|---|---|---|
| `01-memlog.metrics_reporter.patch` | Appends `mem: dev_free X alloc X rsv X peak_alloc X peak_rsv X` (GiB) to each "Decode batch" log line (`managers/scheduler_components/metrics_reporter.py`) | Shows allocator reserve vs live tensors vs device free per decode step; this is the diagnostic that found the reserve growth | `git apply` on ab7a898b77. The line is printed by TP0 only. For a new model, log on every rank |
| `02-ec-tp0only.metrics_reporter.patch` | Same file, on top of 01: `empty_cache()` when free < 6 GiB at the TP0-only log point | Historical step. It FAILED alone (S2k: TP0 recovered, ranks 1-2 aborted). It was kept only because 03 was built on top of it, so the measured S2n/S2m builds contain it | Apply after 01. Not needed for a new model |
| `03-ec2-allrank.decode.patch` | In both disagg-decode event loops (`disaggregation/decode.py`, after `self.process_decode_queue()`): every 8th iteration, if `torch.cuda.mem_get_info()[0] < 6 GiB`, call `torch.cuda.empty_cache()` | Returns cached-but-free blocks on every rank so the higher static fraction survives load (S2n at 0.88) | `git apply` on ab7a898b77 (hunks at lines 3074 / 3121). On sglang e9b22a0818 the same two hunks apply at lines 3049 / 3096. That port was never run |

Verify after mounting: `grep -c "gmu: release" .../srt/disaggregation/decode.py` should print 2.

Upstream form (not done): make it a server arg or env switch, make the threshold and period configurable, drop the
`getattr` counter, log each firing and its duration, and find the root cause first (sglang issue #46831).

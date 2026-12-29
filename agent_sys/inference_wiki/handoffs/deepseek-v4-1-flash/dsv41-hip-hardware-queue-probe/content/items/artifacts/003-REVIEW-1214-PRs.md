518: ### 10.13 E7 results and HIP runtime queue assignment (node-002 job <allocation>, GPU 1,2 / 3,4, 00:33–00:57; analysis 01:10)
519: 
520: Directory `logs/prab/cr-E7-010-aba5-72394-trigger-1215T0033`; all requests completed, no Traceback in the server logs.
521: 
522: | | prefill1 | decode512 | prefill1c (after decode512) |
523: |---|---|---|---|
524: | GPU 1,2: #72394 + no split when unequal | **100,406** (no gain from the first workload on) | 24,086 | 101,909 |
525: | GPU 3,4: #72394 + split threshold 6 tokens | **126,066** | 19,179 | **99,164** (gain gone) |
526: 
527: (tok/s; E5 without the PR about 100.6k–104.8k, with the PR in the fast state about 125.7k.)
528: 
529: Measured:
530: - The "no split when unequal" group did not have a single step with unequal token counts on the two GPUs during prefill1 (00:44:43–00:47:19); the first one appeared at 00:47:39 (in decode512). So in prefill1 it ran exactly the same code as the unmodified PR, yet reached only 100.4k; every 2048 splits took 67 s (E5: 53 s in the fast state, 66 s in the slow state). **The slow state can exist before the server runs its first workload; decode does not have to run first.**
531: - The "threshold 6" group had unsplit steps right at the start of prefill1 (1 and 128 tokens on the two GPUs, communication on the main stream), and was still at 126.1k afterwards. "The same communicator used on two streams in succession" is not the trigger condition.
532: - Threshold 6 makes decode512 20% slower (19.2k vs 24.1k): steps of 700–3800 tokens in decode are split too.
533: - The compute and communication stream handles did not change across decode512, and `SAME STREAM` never appeared. **PyTorch stream-pool rotation is ruled out.**
534: - KFD queue sampling (`scripts/kfd_queues.sh`, every 15 s, `…-kfdq.txt`): each process stayed at 5 compute queues on its own GPU, SDMA queues went from 1 to 2, and there were no other processes. **"Queues exceed the hardware slots and are time-shared by the hardware scheduler" is ruled out.**
535: 
536: HIP runtime (HIP 7.16.26385 in the image, TheRock build):
537: - Probe (`scripts/hip_queue_probe.py`, node-001 GPU 7, 01:02, before the E8 servers started; log `logs/probe/hip_queue_probe-node-001-1215T0102.log`, in the materials bundle it is `cluster-a-w-up/logs/probe/…log.txt`). Runtime logging was turned on during the run with `hipExtSetLoggingParams` / `hipExtEnableLogging`; measured:
538:   - Dynamic queue mode 1 (log `Selected queue (mode=1)`), at most 4 hardware queues per priority.
539:   - A priority -1 stream is counted under normal priority (`with high priority: 0`) and shares those 4 queues with the normal streams: **this runtime ignores stream priority by default**.
540:   - The 4 normal queues have IDs 2, 4, 6, 8; the runtime computes the pipe as "ID modulo 4", so only pipes 0 and 2 are used, two queues per pipe.
541:     - (12-15 02:13 correction) This item holds only for the probe. The probe container had rocprofiler queue interception on (see 10.15); in the formal runs (E9–E11, with `ROCPROFILER_REGISTER_ENABLED=0` set) the 4 normal queues have IDs 1–4, all 4 pipes are used, and dedicated queues start at 5. The analysis in 10.17 uses the formal-run IDs.
542:   - `hipExtStreamCreateWithCUMask` (all CUs) creates a separate queue (ID 10) that does not join the shared pool.
543:   - From the 5th stream on, streams start sharing queues; an idle stream releases its queue (`releaseQueue`) and picks one again at its next submission.
544: - CLR source (`ROCm/rocm-systems` develop branch, `rocdevice.cpp`, `rocvirtual.cpp`, `flags.hpp`; not checked line by line against the image version):
545:   - Defaults `GPU_MAX_HW_QUEUES=4`, `DEBUG_HIP_DYNAMIC_QUEUES=1`, `DEBUG_HIP_IGNORE_STREAM_PRIORITY=true`.
546:   - As long as there are more than 4 normal-priority streams, a stream releases its queue when idle (in the async signal callback) and acquires one again at its next submission: first an unused queue; if there is none, the one with the smallest "backlog packets×16 + user count", and on a tie the one with the lower pipe number. Queues used by CUDA graphs stay fixed and are not released.
547: - External sources: PyTorch PR [#188316](https://github.com/pytorch/pytorch/pull/188316) (closed, not merged) describes the same problem: on ROCm each priority has at most 4 hardware queues, extra streams share queues, the assignment differs per process, and streams that should overlap are silently serialized. CLR PR [#17585](https://github.com/ROCm/rocm-systems/pull/17585) (draft) points out that two queues on the same pipe also slow each other down.
548: 
549: Inferred (unverified):
550: - Whether the #72394 communication stream and compute stream get different queues (or different pipes) depends on the runtime's queue state at that moment, which may differ per process and per rank. decode512 runs CUDA graphs for the first time, which may change this state. This can explain three things at once: in E6, DP0 of the same server stayed serialized while DP1 overlapped first and serialized later; in E7, one group was slow from the start and the other only after decode; in E4 and E5, the gain disappeared after decode.
551: - The original E8 and E9 interventions (a new stream, a high-priority stream) both still sit in the same 4-queue pool, so by the mechanism above they are not expected to change the result. Under default settings E9's high-priority stream amounts to no change, so it was replaced before it started (10.14). E8 had already started at 01:05 and is run to completion as originally planned; it can test this inference: if the new-stream group still keeps the gain after decode, the mechanism above is incomplete.
552: 
572: ### 10.15 E8 and E11 results: #72394 has no gain when RCCL and expert compute are on the same hardware queue; with dynamic queues off, the gain remains after decode (analysis 01:43)
573: 
574: **E8** (node-001 job <allocation>, GPU 4,5 / 6,7, 01:05–01:28, `logs/prab/cr-E8-010-aba5-72394-stream-1215T0105`), measured (total throughput tok/s, segment b only; all requests completed, no Traceback in either group's server logs):
575: 
576: | | prefill1 | decode512 | prefill1c (after decode512) |
577: |---|---|---|---|
578: | GPU 4,5: communication stream is a newly created stream outside the stream pool (v3, `LYL_DIAG_COMM_STREAM=new`) | 127,015 | 23,828 | 101,132 |
579: | GPU 6,7: unmodified PR + v3 (control) | 129,247 | 23,590 | 101,165 |
580: 
581: - Both groups lost the gain after decode512; the new stream did not help. The logs confirm that the communication stream kinds of the two groups are new / pool respectively.
582: - KFD sampling (`logs/prab/cr-E8-…-kfdq.txt`): the 4 server processes had 5 compute queues each throughout; the new stream did not take up an extra hardware queue.
583: 
584: **E11** (node-002 job <allocation>, GPU 1,2 / 3,4, 01:14–01:40, `logs/prab/cr-E11-010-aba5-72394-static-recipe-1215T0114`), measured (all requests completed, no Traceback in either group):
585: 
586: | | prefill1 | prefill1b | decode512 | prefill1c (after decode512) |
587: |---|---|---|---|---|
588: | GPU 1,2: #72394 alone + `DEBUG_HIP_DYNAMIC_QUEUES=0` (each stream keeps the hardware queue it got at creation) | 129,684 | 130,847 | 23,863 | **131,790** |
589: | GPU 3,4: #72394 in the production prefill config (default dynamic queues) | 128,162 | 131,480 | 24,900 | 132,622 |
590: 
591: Queue snapshots (`python3 scripts/qsnap_analyze.py …/p{1,2}/b/server.log`; one layer's submissions recorded every 2048 splits, alternating between the two ranks):
592: - GPU 1,2: 20 snapshots, all "separate" from prefill1 to prefill1c: expert compute and other kernels all on queue 2 (pipe 2), RCCL all on queue 4 (pipe 0), the same on both ranks and unchanged throughout.
593: - GPU 3,4: all 19 snapshots are "same queue": DP1's RCCL and other kernels all on queue 1, DP0's all on queue 2 (6 RCCL kernels and about 30 other kernels per layer).
594: - DP0 on GPU 3,4 re-selected a queue once during decode512 (01:34:12); the runtime log reads `Selected queue (mode=1): … refCount: 63, depth: 0, metric: 63, pipe: 2`: the selected queue was referenced by 63 streams at that moment. CLR's selection takes the queue with the smallest metric, so the metrics of the other 3 queues were all at least 63.
595: - Each packet in a snapshot carries "the number of packets submitted but not yet read by the GPU": about 1,900–3,500 on the compute queue and about 360–630 on the RCCL queue; the CPU runs far ahead of the GPU. A snapshot shows which queue a packet was submitted to, not when it executed.
596: - KFD sampling: the 4 processes had 5 compute queues each throughout, the same as with dynamic queues.
597: 
598: Compared with another machine (for reference only, not a same-machine comparison): E5 on node-001, production config without #72394, prefill1 is 139.5k / 139.3k; with #72394 in the fast state it is 148.9k. E11 GPU 3,4 is at 128k–133k throughout, below the level without the PR. The same-machine baseline is measured by E12.
599: 
600: The probe log (`logs/probe/hip_queue_probe-node-001-1215T0102.log`) adds two points:
601: - Measured: torch's high-priority stream (priority −1) got a normal-priority hardware queue (queue 4), and the runtime always reported 0 high-priority hardware queues. That is, under default settings stream priority has no effect on this runtime. #72381 (high priority for the auxiliary stream) amounts to no change on this image, consistent with "no gain measured" in 10.1.
602: - The probe container did not set `ROCPROFILER_REGISTER_ENABLED=0`; rocprofiler intercepted the hardware queues, and the log states explicitly that the CU mask and the priority were not preserved. So the CU-mask stream step in the probe does not represent the formal runs (all formal runs set this variable). The high-priority item above is CLR's own count during queue selection, above the interception layer, and is not affected.
603: 
604: Inferred (unverified):
605: - Whether #72394 has a gain depends on whether the RCCL kernels and the expert compute are submitted to the same hardware queue: kernels in one queue execute in order, so there is no overlap. E11 is the first direct observation of this correspondence: the separate group is fast, the same-queue group is slow. The case of being separate first and later merged onto one queue within the same process has to be checked with E9 GPU g2,g3 (unmodified PR + queue snapshots).
606: - refCount 63 means many streams hang off the 4 hardware queues (possibly from CUDA graphs and the torch stream pool). When the communication stream re-selects a queue after going idle, which one it gets depends mostly on the counts at that moment, and it may happen to pick the queue the compute stream is on. The production config adds components such as FP8 combine and has more streams, which may be why it collides from the start.
607: - `DEBUG_HIP_DYNAMIC_QUEUES=0` is a debug variable and not suitable for a PR. In static mode streams get queues in creation order, which can collide just as well; E11 did not collide, possibly because the startup order is fixed, possibly by chance. The PR needs a code-level way to give the communication stream a queue of its own: E10 GPU g2,g3 (CU-mask stream, for which the runtime creates a separate queue) and E9 GPU g0,g1 (high priority + making the priority take effect) test exactly these two candidates.
608: - Static mode may also change the performance without the PR (the other streams' queues are fixed too), so how much of the 130k on E11 GPU 1,2 comes from this setting itself depends on E12.
609: 
627: ### 10.17 E10 results: different queues alone are not enough; they must be on different pipes (analysis 02:06)
628: 
629: **E10 rerun** (node-002 job <allocation>, GPU 1,2 / 3,4, 01:40–02:04, `logs/prab/cr-E10-020-aba5-72394-hwq16-cumask-rerun-1215T0140`), measured (segment b only; all requests completed, no Traceback in either group; the logs confirm that the first group's communication stream is a stream-pool stream and the second group's is a CU-mask stream):
630: 
631: | | prefill1 | decode512 | prefill1c |
632: |---|---|---|---|
633: | GPU 1,2: #72394 alone + `GPU_MAX_HW_QUEUES=16` | 113,091 | **16,203** (ITL median 102.4 ms) | 113,868 |
634: | GPU 3,4: #72394 alone + CU-mask stream (all CUs) as the communication stream | 114,587 | 23,486 (ITL median 66.1 ms) | 114,915 |
635: 
636: Queue snapshots (15 per group, alternating between the two ranks, unchanged throughout from prefill1 to prefill1c):
637: 
638: | | DP0 | DP1 |
639: |---|---|---|
640: | GPU 1,2 (16 queues) | compute queue 1 (pipe 1), RCCL queue 15 (pipe 3): separate | compute queue 11 (pipe 3), RCCL queue 15 (pipe 3): **different queues, same pipe** |
641: | GPU 3,4 (CU mask) | compute queue 1 (pipe 1), RCCL queue 5 (pipe 1): **different queues, same pipe** | compute queue 3 (pipe 3), RCCL queue 5 (pipe 1): separate |
642: 
643: - KFD sampling: the two processes on GPU 1,2 went from 9 to 17 compute queues during startup (01:41–01:47, before the workload ran) and stayed there; GPU 3,4 had 5, becoming 6 after the CU-mask stream was created.
644: - Neither setting dropped after decode512, but both reached only about 114k.
645: - `GPU_MAX_HW_QUEUES=16` made decode512 about 31% slower (the other groups 23.5k–23.9k), so it cannot be used.
646: 
647: E10 and E11 together (all measured with #72394 alone, segment b only; pipe = queue ID modulo 4, consistent with `virtual_pipe_id` in the runtime log):
648: 
649: | Relationship of RCCL and expert compute | Run | prefill1 |
650: |---|---|---|
651: | Both ranks on different pipes | E11 GPU 1,2 (static queues) | 129,684 (prefill1c 131,790) |
652: | One rank on different pipes, the other rank on the same pipe with different queues | E10, both groups | 113,091 / 114,587 |
653: | Both ranks on the same queue (production config) | E11 GPU 3,4 | 128,162 (same-machine baseline for the production config awaits E13) |
654: | Reference: without the PR | E5 segment a (node-001) | 100.6k–104.8k |
655: 
656: Inferred (unverified):
657: - Two queues on the same pipe cannot dispatch to the GPU at the same time, so the effect lies between "separate" and "same queue" (CLR PR #17585 describes same-pipe queues slowing each other down). Under DP2 the two ranks must align on the collective communication every step, and one slow rank slows down the whole step, so both E10 groups reach only about 114k.
658: - With the default of 4 hardware queues per priority, the 4 consecutively numbered queues fall exactly on the 4 pipes, so "different queues" equals "different pipes" and the only failure mode is "same queue". Same pipe with different queues occurs only when there are more than 4 queues (16 queues, or the extra queue created for a CU-mask stream).
659: - So neither candidate fix is a guarantee: the CU-mask stream has its own queue but is not guaranteed to be on a different pipe from the compute stream; 16 queues also slow down decode. The HIP API cannot specify a pipe. The best option so far is static queues: with the default 4 queues, two streams that are not on the same queue are always on different pipes. Whether it avoids a collision every time depends on the E12 and E13 snapshots.
660: 
661: ### 10.18 E9 results: within the same process, RCCL is moved onto the compute queue during decode512, and the gain disappears with it (analysis 02:12)
662: 
663: **E9** (node-001 job <allocation>, GPU 4,5 / 6,7, 01:48–02:10, `logs/prab/cr-E9-010-aba5-72394-prio-qsnap-1215T0148`), measured (segment b only; all requests completed, no Traceback in either group):
664: 
665: | | prefill1 | decode512 | prefill1c |
666: |---|---|---|---|
667: | GPU 4,5: high-priority communication stream + `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0` (makes the priority take effect) | 115,168 | 23,385 | 115,592 |
668: | GPU 6,7: unmodified PR (default dynamic queues) + queue snapshots | **129,510** | 23,755 | **102,298** |
669: 
670: Queue snapshots:
671: - GPU 6,7 (unmodified PR):
672:   - During prefill1 and at the very start of decode512 (up to 02:02:54, 6 in total), both ranks had RCCL on queue 1 (pipe 1) and compute on queue 2 (pipe 2): separate.
673:   - From 02:03:36 on (8 in total, to the end of prefill1c), both ranks had RCCL and compute on queue 2.
674:   - prefill1 ended at 02:02:15, and decode512 ran from 02:02:31 to 02:06:30. The queue switch happened during decode512 (between 02:02:54 and 02:03:36); the moment of the switch is not inside a snapshot window.
675: - GPU 4,5 (high priority): the communication stream got a separate high-priority queue (queue 5, priority 3 in the log), unchanged throughout. DP0 compute is on queue 1 (pipe 1), the same pipe as queue 5; DP1 compute is on queue 3 (pipe 3): separate. This is exactly the same as the CU-mask group of E10 (compute 1 / 3, communication 5).
676: - KFD sampling: GPU 4,5 had 5 compute queues per process, 6 after the high-priority stream was created; GPU 6,7 had 5 throughout.
677: 
678: Conclusion (measured):
679: - Within the same process, "RCCL and compute separate → fast; RCCL moved onto the compute queue during decode512 → slow" was observed directly this time; the inference in 10.13 is confirmed.
680: - Creating a separate dedicated queue (high priority, CU mask) prevents the queue switch in both cases, but this queue (ID 5) is on pipe 1 and, on both machines (E9, E10), shares a pipe with DP0's compute queue (ID 1), so it reaches only about 115k.
681: 
682: Inferred (unverified): the dedicated queue gets the next ID after the 4 queues in the pool (5), and which queue the compute stream gets in dynamic mode depends on the state at that moment (here DP0 got 1 on both machines). With the "create a separate queue" approach the HIP API cannot specify the pipe, so it cannot guarantee avoiding a collision.
683: 
684: Addendum (02:13, measured, DP0 of E11 GPU 3,4, PID 10060):
685: - All 537 dispatch packets of this rank are on the same hardware queue (HWq 0x78b225400000, ID 2); both RCCL and the expert compute are on it.
686: - The event at 01:34:12: first the async callback thread (tid 0x67172) released this queue (`releaseQueue refCount … (62)`); 49 µs later the submission thread (tid 0xe935f) re-selected a queue and picked the same one again (`Selected queue (mode=1): … refCount: 63, depth: 0, metric: 63, pipe: 2`).
687: - When the runtime selected the queue it recorded this queue's backlog (depth) as 0, yet in the snapshots before and after, about 2,700–3,500 packets on it had been submitted but not yet read by the GPU.
688: 
689: Inferred: the "backlog" the runtime uses for queue selection does not reflect the work actually queued on the GPU, so picking the busiest compute queue is not surprising. I have not verified how the runtime computes this value internally. This can serve as material for an issue report to ROCm.
690: 

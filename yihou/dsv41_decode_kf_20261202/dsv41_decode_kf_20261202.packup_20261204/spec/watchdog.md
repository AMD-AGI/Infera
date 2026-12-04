2026-12-02T08:33:04Z [watchdog aklr-e2e n06-33 job37266] start: RUNNING 11m; p0/p1/d0 up 3m (rt not yet), booting, 0 errors
2026-12-02T08:43:06Z [watchdog n633ak job37266] RUNNING 21m; p0/p1/d0/rt/c320-client up; 0 errors in p0/p1/d0; smoke OK 08:35:50; bench warmup returned 264/668 sent 348 errors=0; P queue-req 14-16 (pending ~7M tok)
2026-12-02T09:12:05Z [watchdog n633ak job37266] RUNNING 50m; all containers up; 0 errors in server logs; bench profile done (aiperf profile_export_aiperf.json written), process_agentic_result running; D now idle-ish (running-req 1-2, accept len 3.48-3.62). NOTE: watchdog gap 08:43-09:12 was my loop stalling, not the node.
2026-12-02T09:16:30Z [watchdog n633ak job37266] DONE: c320 bench/inferencex_result.json + exit_code.txt written, validate 0/14233 errors, n633ak containers gone. Stopped watching n633ak.
2026-12-02T09:25:31Z [watchdog n633ab job37266] RUNNING 1h04m; p0/p1/d0/rt/c320-client up 7-11m; 0 errors; smoke OK 09:17:52 (aklr lines 0 as expected for baseline); warmup returned 289/668 sent 348 errors=0; P queue-req 12-16
2026-12-02T09:35:41Z [watchdog n633ab job37266] all 5 containers up, 0 errors, bench in profiling
2026-12-02T09:55:21Z [watchdog n633ab job37266] FINAL: stopped by user (no inferencex_result.json); all n633ab containers gone by 09:55Z. n06-33 watch ended.
2026-12-02T13:17:16Z [watchdog measure v3-200 job377723] RUNNING 9m; inproc-nt + 4 gpu-stress (g4-g7) up; util 20/52/23/55/100x4 avg 69%; iterations/t3s2_b8_l8k runtime.log loading shards, 0 errors
2026-12-02T13:27:23Z [watchdog measure v3-200 job377723] (logged late) RUNNING; GPU util 0/0/0/0/100x4 avg 50; t3s2_b8_l8k runtime.log Traceback 13:19 line 697 RuntimeError KV capacity insufficient (available_tokens_before_prefill 28160 < reserved 67584); MISSED ALERT - my loop stalled
2026-12-02T13:50:20Z [watchdog measure v3-200 job377723] RUNNING 42m; inproc-nt up but only 'sleep infinity' inside (no bench process); GPUs 0-3 at 0% since 13:19, burn on 4-7 at 100%, avg 50%; no newer iteration dir; ALERT sent
2026-12-02T13:50:47Z [watchdog measure v3-200 job377723] 377723 RUNNING 42:26 crsuse2-m2m-v3-200; ctr=1 benchproc=0; util= 0 0 0 0 0 0 0 0 avg=0; latest=t3s2_b8_l8k/ RT age=1873s err=24 FLAGS: GPU0-3-IDLE NO-BENCH-PROC
2026-12-02T13:57:24Z [watchdog measure v3-200 job377723] 377723 RUNNING 49:03 crsuse2-m2m-v3-200; ctr=4 benchproc=0; util= 0 0 0 0 0 0 0 0 avg=0; latest=t3s2_b8_l8k/ RT age=2270s err=24 FLAGS: GPU0-3-IDLE NO-BENCH-PROC ALL-IDLE(max=0%,pool-release-in-30min)
2026-12-02T14:02:25Z [watchdog measure v3-200 job377723] 377723 RUNNING 54:04 crsuse2-m2m-v3-200; ctr=6 benchproc=0; util= 100 100 100 100 0 0 0 0 avg=50; latest=t3s2_b8_l8k/ RT age=2571s err=24 FLAGS: NO-BENCH-PROC
2026-12-02T14:07:27Z [watchdog measure v3-200 job377723] 377723 RUNNING 59:06 crsuse2-m2m-v3-200; ctr=6 benchproc=0; util= 100 100 100 22 0 0 0 0 avg=40.25; latest=t3s2_b8_l8k/ RT age=2873s err=24 FLAGS: NO-BENCH-PROC
2026-12-02T14:12:28Z [watchdog measure v3-200 job377723] 377723 RUNNING 1:04:07 crsuse2-m2m-v3-200; ctr=6 benchproc=0; util= 100 100 100 100 0 0 0 0 avg=50; latest=t3s2_b8_l8k/ RT age=3174s err=24 FLAGS: NO-BENCH-PROC
2026-12-02T14:17:30Z [watchdog measure v3-200 job377723] 377723 RUNNING 1:09:09 crsuse2-m2m-v3-200; ctr=6 benchproc=0; util= 6 8 31 33 100 100 100 100 avg=59.75; latest=t3s2_b8_l8k/ RT age=3476s err=24 FLAGS: NO-BENCH-PROC
2026-12-02T14:22:31Z [watchdog measure v3-200 job377723] 377723 RUNNING 1:14:10 crsuse2-m2m-v3-200; ctr=6 benchproc=0; util= 100 100 100 100 100 100 100 100 avg=100; latest=t3s2_b8_l8k/ RT age=3777s err=24 FLAGS: NO-BENCH-PROC
2026-12-02T14:50:14Z [watch-script v3-200] ctr=5 util=[0 0 0 0 100 100 100 100 ] avg=50 latest=t3s3_b8_l8k tracebacks=8
2026-12-02T14:55:15Z [watch-script v3-200] ctr=6 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t3s3_b8_l8k tracebacks=8
2026-12-02T15:00:17Z [watch-script v3-200] probe failed rc=1
2026-12-02T15:05:19Z [watch-script v3-200] ctr=3 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t3p_b32_l128k tracebacks=8
2026-12-02T15:10:20Z [watch-script v3-200] probe failed rc=1
2026-12-02T15:15:22Z [watch-script v3-200] probe failed rc=1
2026-12-02T15:21:03Z [watch-script v3-200] probe failed rc=1
2026-12-02T15:26:05Z [watch-script v3-200] probe failed rc=1
2026-12-02T15:31:06Z [watch-script v3-200] probe failed rc=1
2026-12-02T15:32:19Z [watch-script v3-200] ctr=3 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t3p_b32_l128k tracebacks=0
2026-12-02T15:33:10Z [watch-script v3-200] ctr=3 util=[28 0 12 54 0 0 100 100 ] avg=36 latest=t3g_b8_l32k tracebacks=0
2026-12-02T15:38:12Z [watch-script v3-200] ctr=4 util=[2 2 2 2 1 1 100 1 ] avg=13 latest=t3g_b40_l32k tracebacks=WARNING: AMD GPU device(s) is/are in a low-power state. Check power control/runtime_status
2026-12-02T15:43:14Z [watch-script v3-200] ctr=4 util=[33 4 0 0 0 0 100 0 ] avg=17 latest=t3g_b24_l128k tracebacks=0
2026-12-02T15:48:15Z [watch-script v3-200] ctr=5 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t3g_b16_l300k tracebacks=0
2026-12-02T15:53:17Z [watch-script v3-200] ctr=5 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t3g_b40_l300k tracebacks=0
2026-12-02T15:58:18Z [watch-script v3-200] ctr=5 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t3g_b40_l300k tracebacks=0
2026-12-02T16:03:23Z [watch-script v3-200] ctr=4 util=[0 0 0 0 8 8 8 8 ] avg=4 latest=t3g_b40_l300k tracebacks=0
2026-12-02T16:08:24Z [watch-script v3-200] ctr=6 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t3g_b40_l300k tracebacks=0
2026-12-02T16:13:26Z [watch-script v3-200] ctr=6 util=[5 100 100 100 0 0 0 0 ] avg=38 latest=t3g_b40_l300k tracebacks=0
2026-12-02T16:18:27Z [watch-script v3-200] ctr=6 util=[100 100 0 0 0 0 0 0 ] avg=25 latest=t3g_b40_l300k tracebacks=0
2026-12-02T16:23:29Z [watch-script v3-200] ctr=6 util=[100 100 92 95 100 100 100 100 ] avg=98 latest=t3g_b40_l300k tracebacks=0
2026-12-02T16:28:30Z [watch-script v3-200] ctr=6 util=[100 100 100 100 100 100 100 100 ] avg=100 latest=t3g_b40_l300k tracebacks=0
2026-12-02T16:33:41Z [watch-script v3-200] ctr=2 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t3g_b40_l300k tracebacks=0
2026-12-02T16:38:43Z [watch-script v3-200] ctr=4 util=[0 0 0 0 0 1 1 1 ] avg=0 latest=t2m_l32k tracebacks=0
2026-12-02T16:43:45Z [watch-script v3-200] ctr=6 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t2m_l32k tracebacks=0
2026-12-02T16:48:46Z [watch-script v3-200] ctr=6 util=[100 100 100 100 0 0 0 0 ] avg=50 latest=t2m_l32k tracebacks=0
2026-12-02T16:53:48Z [watch-script v3-200] ctr=6 util=[100 100 100 100 0 0 0 0 ] avg=50 latest=t2m_l32k tracebacks=0
2026-12-02T16:58:49Z [watch-script v3-200] ctr=6 util=[96 96 71 63 100 100 100 100 ] avg=90 latest=t2m_l32k tracebacks=0
2026-12-02T17:03:56Z [watch-script v3-200] ctr=5 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t2m_l32k tracebacks=0
2026-12-02T17:08:57Z [watch-script v3-200] ctr=1 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t2m_l32k tracebacks=0
2026-12-02T17:13:59Z [watch-script v3-200] ctr=1 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t2m_l32k tracebacks=0
2026-12-02T17:19:01Z [watch-script v3-200] ctr=3 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t2m2_l32k tracebacks=12
2026-12-02T17:24:02Z [watch-script v3-200] ctr=3 util=[91 90 90 91 0 0 100 100 ] avg=70 latest=t2m4_l4k tracebacks=21
2026-12-02T17:29:03Z [watch-script v3-200] ctr=4 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t2m4_l4k tracebacks=30
2026-12-02T17:34:09Z [watch-script v3-200] ctr=3 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t2m4_l4k tracebacks=30
2026-12-02T17:39:10Z [watch-script v3-200] ctr=3 util=[0 1 0 0 0 0 0 0 ] avg=0 latest=t2m4_l4k tracebacks=30
2026-12-02T17:44:12Z [watch-script v3-200] ctr=3 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t2m4_l4k tracebacks=30
2026-12-02T17:45:36Z [watch-script v3-200] ctr=3 util=[75 77 83 80 14 33 39 14 ] avg=51 latest=t2m4_l4k tracebacks=30
2026-12-02T17:50:57Z [watch-script v3-200] ctr=3 util=[0 0 0 0 0 0 0 0 ] avg=0 latest=t2m4_l4k tracebacks=30
2026-12-02T17:56:19Z [watch-script v3-200] ctr=6 util=[65 59 73 79 0 0 100 100 ] avg=59 latest=t3abA1_b16_l128k tracebacks=0
2026-12-02T18:01:41Z [watch-script v3-200] ctr=6 util=[36 68 26 62 0 0 100 100 ] avg=49 latest=t3abA1_b40_l128k tracebacks=0
2026-12-02T18:07:03Z [watch-script v3-200] ctr=6 util=[9 10 11 9 0 0 100 100 ] avg=29 latest=t3abB2_b16_l128k tracebacks=0
2026-12-02T18:12:25Z [watch-script v3-200] ctr=6 util=[100 100 100 100 0 0 100 100 ] avg=75 latest=t3abB2_b40_l128k tracebacks=0
2026-12-02T18:15:53Z [watch-script v3-200] ctr=6 util=[40 40 41 38 0 0 100 100 ] avg=44 latest=t3abPA_b8_l128k tracebacks=0
2026-12-02T18:21:15Z [watch-script v3-200] ctr=6 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t3abPB_b32_l128k tracebacks=0
2026-12-02T18:26:37Z [watch-script v3-200] ctr=6 util=[0 0 0 0 0 0 100 100 ] avg=25 latest=t3abPB_b32_l128k tracebacks=0
2026-12-02T18:31:58Z [watch-script v3-200] ctr=6 util=[2 0 0 0 0 0 100 100 ] avg=25 latest=t2x_l4k tracebacks=0
2026-12-02T18:37:20Z [watch-script v3-200] ctr=6 util=[100 100 100 100 0 0 100 100 ] avg=75 latest=t2x3_l4k tracebacks=0
2026-12-02T18:42:42Z [watch-script v3-200] ctr=6 util=[39 25 33 48 0 0 100 100 ] avg=43 latest=t2wsc2_l4k tracebacks=0
2026-12-02T18:46:10Z [watch-script v3-200] ctr=6 util=[58 28 37 23 0 0 100 100 ] avg=43 latest=t2wsc2_l4k tracebacks=36
2026-12-02T18:51:32Z [watch-script v3-200] ctr=6 util=[100 99 100 100 0 0 100 100 ] avg=74 latest=t2wsc3_l4k tracebacks=30
2026-12-02T18:56:55Z [watch-script v3-200] ctr=4 util=[0 3 1 3 0 0 0 0 ] avg=0 latest=t2xr1_l4k tracebacks=0
2026-12-02T19:02:17Z [watch-script v3-200] ctr=7 util=[47 49 74 58 0 100 100 100 ] avg=66 latest=t2xr5_l4k tracebacks=0
2026-12-02T19:07:39Z [watch-script v3-200] ctr=0 util=[0 0 0 0 0 0 0 0 ] avg=0 latest= tracebacks=WARNING: AMD GPU device(s) is/are in a low-power state. Check power control/runtime_status

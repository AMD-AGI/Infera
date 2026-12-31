677: During profiling:
678: 
679: - Ranks with a higher Prefill queue: 2, 7;
680: - Ranks with a higher Decode transfer queue: 2, 7;
681: - Ranks with higher Decode running: 4, 7;
682: - The 29 timeouts are spread across all ranks.
683: 
684: Rank affinity confirmed to be on:
685: 
686: - `PD_DP_RANK_AFFINITY=1`
687: - Router live env: `INFERA_PD_DP_RANK_AFFINITY=true`
688: - rank i → GPU i → ionic_i
689: - destination affinity on
690: 
691: Therefore the queue skew is a workload/routing/key-locality difference, not affinity having been left off by mistake.

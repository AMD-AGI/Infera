677: profiling 中：
678: 
679: - Prefill queue 较高 rank：2、7；
680: - Decode transfer queue 较高 rank：2、7；
681: - Decode running 较高 rank：4、7；
682: - 29 个 timeout 遍布全部 rank。
683: 
684: Rank affinity 确认开启：
685: 
686: - `PD_DP_RANK_AFFINITY=1`
687: - Router live env：`INFERA_PD_DP_RANK_AFFINITY=true`
688: - rank i → GPU i → ionic_i
689: - destination affinity on
690: 
691: 因此 queue skew 是 workload/routing/key-locality 差异，而不是 affinity 忘记开启。

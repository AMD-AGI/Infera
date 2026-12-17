Agreed, done in 6baf1b57: the packing now only happens when the gather would run one tensor at a time, i.e. through the AITER custom all-gather.

- `DeviceCommunicatorBase.all_gatherv_is_per_tensor(sizes)` is False by default; `CudaCommunicator` answers with the same check `all_gatherv` uses (`_can_use_aiter_ag_rs`, equal sizes normalized to None).
- `AgRsAll2AllManager.dispatch_packed` returns None when it does not hold, without calling the pack kernel, so PIECEWISE / eager steps, mixed or chunked-prefill steps and uneven DP sizes keep the four grouped RCCL gathers.
- On GLM-5.2 DP4, a probe in `prepare` counts every MXFP4 layer packing during the FULL graph captures (300 of 300 over the 4 ranks) and none in eager steps (0 of 300).

For 4 ranks with equal sizes you are right about RCCL. Timing the gather alone (MI355X, GLM-5.2 rows, 104 tokens per rank, in a graph): four grouped RCCL gathers take 26.8 µs, one packed RCCL gather 21.3 µs plus 4.6 µs for pack and unpack. At 8 ranks it would still help RCCL (42.4 µs vs 12.9 + 5.3 µs), but that is not validated end to end, so it stays out of this PR. The numbers are in the description.

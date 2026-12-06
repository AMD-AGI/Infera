# GEMM preshuffle bench summary

- image: `FAKE`
- image_id: `None`
- host: `None`
- device: `None`
- gcn_arch: `None`
- torch: `None`
- hip: `None`
- amd_aiter_version: `None`
- aiter_file: `None`
- bpreshuffle_csv: `None`
- group32_csv: `None`
- aiter_plain_gemm_afp8wfp8_file: `None`
- forge_gemm_afp8wfp8_file: `None`
- forge_commit: `None`
- compat_added: `None`
- trials: `3`
- arms: `['forge', 'aiter_ps', 'aiter_plain']`

## Aggregates (geomean of per-row speedup; rows with every arm accurate)

| (N,K) | set | pair | rows | geomean | min (M) | max (M) | rows >= 1.05 | rows < 1.00 |
|---|---|---|---|---|---|---|---|---|
| 1792,5120 | schema rows | forge/aiter_ps | 1 | 1.136 | 1.136 (6) | 1.136 (6) | 1 | 0 |
| 1792,5120 | schema rows | forge/aiter_plain | 1 | 1.182 | 1.182 (6) | 1.182 (6) | 1 | 0 |
| 1792,5120 | schema rows | aiter_plain/aiter_ps | 1 | 0.962 | 0.962 (6) | 0.962 (6) | 0 | 1 |
| 1792,5120 | traced served | forge/aiter_ps | 1 | 1.136 | 1.136 (6) | 1.136 (6) | 1 | 0 |
| 1792,5120 | traced served | forge/aiter_plain | 1 | 1.182 | 1.182 (6) | 1.182 (6) | 1 | 0 |
| 1792,5120 | traced served | aiter_plain/aiter_ps | 1 | 0.962 | 0.962 (6) | 0.962 (6) | 0 | 1 |
| 1792,5120 | all rows M<=256 | forge/aiter_ps | 2 | 1.027 | 0.929 (84) | 1.136 (6) | 1 | 1 |
| 1792,5120 | all rows M<=256 | forge/aiter_plain | 2 | 1.162 | 1.143 (84) | 1.182 (6) | 2 | 0 |
| 1792,5120 | all rows M<=256 | aiter_plain/aiter_ps | 2 | 0.884 | 0.812 (84) | 0.962 (6) | 0 | 2 |
| 1792,5120 | all rows | forge/aiter_ps | 2 | 1.027 | 0.929 (84) | 1.136 (6) | 1 | 1 |
| 1792,5120 | all rows | forge/aiter_plain | 2 | 1.162 | 1.143 (84) | 1.182 (6) | 2 | 0 |
| 1792,5120 | all rows | aiter_plain/aiter_ps | 2 | 0.884 | 0.812 (84) | 0.962 (6) | 0 | 2 |
| all 5 | all rows | aiter_plain/aiter_ps | 2 | 0.884 | 0.812 | 0.962 | 0 | 2 |
| all 5 | all rows | forge/aiter_plain | 2 | 1.162 | 1.143 | 1.182 | 2 | 0 |
| all 5 | all rows | forge/aiter_ps | 2 | 1.027 | 0.929 | 1.136 | 1 | 1 |
| all 5 | all rows M<=256 | aiter_plain/aiter_ps | 2 | 0.884 | 0.812 | 0.962 | 0 | 2 |
| all 5 | all rows M<=256 | forge/aiter_plain | 2 | 1.162 | 1.143 | 1.182 | 2 | 0 |
| all 5 | all rows M<=256 | forge/aiter_ps | 2 | 1.027 | 0.929 | 1.136 | 1 | 1 |
| all 5 | schema rows | aiter_plain/aiter_ps | 1 | 0.962 | 0.962 | 0.962 | 0 | 1 |
| all 5 | schema rows | forge/aiter_plain | 1 | 1.182 | 1.182 | 1.182 | 1 | 0 |
| all 5 | schema rows | forge/aiter_ps | 1 | 1.136 | 1.136 | 1.136 | 1 | 0 |
| all 5 | traced served | aiter_plain/aiter_ps | 1 | 0.962 | 0.962 | 0.962 | 0 | 1 |
| all 5 | traced served | forge/aiter_plain | 1 | 1.182 | 1.182 | 1.182 | 1 | 0 |
| all 5 | traced served | forge/aiter_ps | 1 | 1.136 | 1.136 | 1.136 | 1 | 0 |

## Per row

| N,K | M | schema | trace | forge path | forge us | aiter_ps us | aiter_plain us | forge/ps | forge/plain | plain/ps | ps tuned row | min SNR dB (f/ps/pl) | checks | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1792,5120 | 6 | y | served | ring | 4.40 | 5.00 | 5.20 | 1.136 | 1.182 | 0.962 | bmm | 60.0/60.0/60.0 | forge:ok,aiter_ps:ok,aiter_plain:ok | - |
| 1792,5120 | 84 | - | no_workload | ring | 7.00 | 6.50 | 8.00 | 0.929 | 1.143 | 0.812 | bmm | 60.0/60.0/60.0 | forge:ok,aiter_ps:ok,aiter_plain:ok | - |

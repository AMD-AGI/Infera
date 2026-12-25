# Qualified write-back copy quota in the historical PP4/DPA4 C104 stack

Recorded historical evidence; no additional experiments were run during publication.

## Result

E1 reference c104-1027T2133 scored 49,807 total tok/s/GPU; repeat c104-1028T0204 scored 49,631. E10 c104-1029T1152 scored 51,374 (+3.3% vs reference mean 49,719). Per-stage mean eviction ms changed 456/308/355/331 to 358/195/259/225. Independent copy verification was byte-identical at quota 1–64; 6.5 GB copy 278→125 ms. E10 capped-pool native gate PASS with smoke 6/6 (required by the recorded gate script), probe accuracy .985, 0 garbles, four bad starts, and two 64/64 needle passes; long-prefix math 62/64 and 63/64. Source baseline had the same low-frequency bad-start limitation.

[Structured result](items/result/summary.json)

## Environment

GLM-5.2-MXFP4 on two 4-GPU serving legs (MI355X): PP4 prefill and TP4/DP4 DPA decode, C104, 3600-second AgentX scored windows. SGLang image v0522-fdbafb60, paired-node image digest recorded only as prefix 509b8427. K3 MTP, synthetic AL 2.99 during scoring; native gates used real output.

## Reproduce

Start from the corrected historical llr37 configuration with the PP chunk-wait v3 and E1 headroom. Apply the exact two-file HiCache backup quota patch in the matching host-pool source. Set SGLANG_HICACHE_BACKUP_BLOCK_QUOTA=16 (incumbent 2). Validate bytes and untouched sentinels on the actual write-back call, then force the eviction path with the documented capped-pool gate. Use the archived gate_pass2.py against the original format of the quick_correct output; deploy matched independent scored windows on the target allocated nodes. See the original source excerpts and strictly retain C104/3600 s and paired topology when comparing.

## Limitations

Historical v0.5.22 serving result with one E10 candidate and two E1 controls, synthetic acceptance, applicable capped-pool native gate. Score windows are not native semantic evals. E1 earlier capped strict no-garble gate failed with four garbles also present in no-E1 control; the original source attributes this to a shared baseline race. Raw execution gate log and scoring JSON are not present in this source checkout; actual recorded summaries and gate code are retained. No claim of whole-stack strict correctness or current-main speedup.

## Evidence

- [run-llr37-v3-evict512k-c104.txt](items/result/source/run-llr37-v3-evict512k-c104.txt)
- [run-llr37-v3-evict512k-r2-c104.txt](items/result/source/run-llr37-v3-evict512k-r2-c104.txt)
- [run-llr37-v3-evict512k-bq16-c104.txt](items/result/source/run-llr37-v3-evict512k-bq16-c104.txt)
- [E10-gate-and-comparison.txt](items/result/source/E10-gate-and-comparison.txt)
- [hicache-backup-quota.patch](items/code/hicache-backup-quota.patch)
- [gate_pass2.py](items/code/gate_pass2.py)

[Source manifest](../SOURCE.json)

# PP producer-event repair and corrected GLM serving stack

Recorded historical evidence; no additional experiments were run during publication.

## Result

Without the producer event, prompts spanning chunks garble even at concurrency 1. Patch v3 restores native 200q .980 and zero garbles, 13.9k needle/math16/16 and15/16, 26k8/8 each. Whole llr35+v3 including HiCache, PP overlap, async and CAR: smoke6/6, full1319 GSM8K .972/zero garbles/zero bad starts, 16k needles64/64 and math63/64, 100k 16/16 each. Separately llr37+v3 C104 score 48,360 tok/s/GPU matches historical reference mean48,408.

[Structured result](items/result/summary.json)

## Environment

GLM-5.2-MXFP4 SGLang v0.5.22-derived llr35/llr37 PP4 prefill → DPA4 decode, chunk8192, native gates include PP async and communication overlap. Historical paired C104 scored run uses native-correctness evidence separately from simulated MTP score.

## Reproduce

Apply the original v3 pp-chunk-wait patch: producer forward-stream event is installed before nonfinal chunk RDMA reads, including PP path and early cached-prefix sends. Verify code engagement, then test one-chunk and multichunk prompts under async and overlap separately, followed by full configuration native smoke, GSM8K and long-prefix needle/math probes. Preserve actual historical configuration and compare scored run independently.

## Limitations

Correctness repair and corrected deployment, not an isolated throughput uplift. Earlier unpatched score variants were corrupt under real acceptance; no native score is inferred from synthetic throughput. The later low-frequency bad-start problem remains a separate baseline condition.

## Evidence

- [native-v3-proof.txt](items/result/source/native-v3-proof.txt)
- [pp-chunk-wait.patch](items/code/pp-chunk-wait.patch)
- [corrected-c104-score.json](items/result/source/corrected-c104-score.json)

[Source manifest](../SOURCE.json)

# Kimi-K3 kernel/page-first host-cache restore measurement

Recorded historical evidence; no additional experiments were run during publication.

## Result

Host-hit wave duration from direct io 103.1 s to kernel/page_first 5.8 s; device-hit control 6.4/5.7 s. Real r4 GSM8K .9636/.9629, host-reload needle 3/3. The verified transfer function is the relevant scope.

[Structured result](items/result/summary.json)

## Environment

Kimi-K3 TP8/DCP8 MLA/KDA on MI355X. Dummy host-hit microbench of 11 requests, each with 400k cached tokens; independent real model r4 uses kernel/page_first HiCache and native output gates.

## Reproduce

Measure host and device replay separately with the archived mb_extend method. Replace direct/page_first_direct with --hicache-io-backend kernel and --hicache-mem-layout page_first; use the same host-backed working set, inspect scheduler/transfer traces and native host reload needle. Confirm actual DCP page layout.

## Limitations

Dummy microbenchmark plus independent r4 native host-restore gate. Full r4 C44 later hung near full GPU memory, and no high-load E2E performance or stability claim is made. Distinguish transfer launch overhead from host-tier capacity and allocator pressure.

## Evidence

- [host-restore-gate.txt](items/result/source/host-restore-gate.txt)
- [host-transfer-investigation.txt](items/result/source/host-transfer-investigation.txt)
- [mb_extend.py.txt](items/code/mb_extend.py.txt)
- [hicache_needle.py.txt](items/code/hicache_needle.py.txt)

[Source manifest](../SOURCE.json)

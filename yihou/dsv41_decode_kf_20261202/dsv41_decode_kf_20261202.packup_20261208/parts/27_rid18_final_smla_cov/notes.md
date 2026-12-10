# Notes, part 27

**Bench OOM at a production-size pool.**
- What: the bench draws inputs plus the baseline binding, about 2 copies of the pool. A 49 GB pool needed ~100 GB plus workspace and hit OOM at 197 GB held.
- Why the smaller pool is valid: n_extra_pages is any_size in the contract. Any pool past 2 GiB exercises the same 64-bit gather path, so a smaller one measures the same code.
- How: use 60000 pages (9 GB).

**run_smla_cov.sh checks its kit hashes relative to its own dir.** Copy the whole kit dir node-local before running; copying the script alone fails with "STOP: kit hashes". The results dir must be new, because the script refuses to reuse one.

**Small rows are launch-bound.** Rows 6-60 were not_qualified. The kernel is not slower there; #512's run() adds 2x arange plus zeros per call, and inv_rope adds a separate launch. Cutting the helper launches (lean) lifts every row to >= 1.05.
- Fusing the inverse RoPE into the epilogue is the next lever. This is an estimate, not measured.
- Row 6 sits exactly at 1.05.

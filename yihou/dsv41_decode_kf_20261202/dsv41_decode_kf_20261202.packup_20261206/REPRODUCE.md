# Reproduce (packup 20261206)

Only part 16 contains a GPU experiment; part 17 is a record. Order:
1. Get an openai (smci355) MI355X node through the pool (machine-pool skill; `secrets.md`).
2. Follow `parts/16_r3_tool3_openai/REPRODUCE.md`: section 1 (A/B, `parts/16_r3_tool3_openai/scripts/r3_t3ab_oai.sh`), section 2 (LOO B32 L128k
   via `parts/16_r3_tool3_openai/scripts/ab_seq_v3.sh` in the A/B container), section 3 (recompute the tables from this kit on CPU).
3. Release the node; delete node-local dirs only with the user's OK (`parts/16_r3_tool3_openai/scripts/r3_oai_clean.NOT_RUN.sh`).

Inputs outside this kit (absolute paths, sha256 in part 16 README section 3):
- `/perf_apps/yihou/dsv41_decode_kf/round3_oai/{kit_t3.tgz, aiter_main_826369e9a_topk.tar, ab_overlay6_r3/}` (openai
  shared mount; also mounted on the workstation). The tool3 kit and the top-k tarball also exist inside packup_20261204 /
  20261204b (same sha256); the overlay's round-3 sources are packup_20261205 part 14 `results/final_r3_20261204/`.
- Model `/perf_apps/data/models/DeepSeek-V4.1-Flash` (copied node-local by the runner).
- Image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201@sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`.

Verify this kit: `python3 -I scripts/check_refs.py .` (dangling backticked paths), `bash scripts/secret_scan.sh .`,
`python3 -I scripts/make_git_slim.py .` (rewrites `GIT_SLIM_FILES.txt`).

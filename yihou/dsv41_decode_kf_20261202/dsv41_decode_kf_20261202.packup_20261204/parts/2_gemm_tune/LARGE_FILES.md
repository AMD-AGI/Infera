# Large files (not copied)

No file of this part exceeds 4 MB, and no log exceeds 1 MB; everything found was copied (part total ~9.3 MB, largest files are the
16 torch-profiler traces `results/local/ab/t3abP*/profile/*.trace.json.gz`, 336-350 KB each).

External large dependencies (not files of this part, listed for reproduction):
| Asset | Location | Size / hash | Why it matters |
|---|---|---|---|
| DeepSeek-V4.1-Flash weights | node-local `/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash` on crusoe v3-200 (job 377723, released 2026-12-02 19:15Z; node cleaned) | not measured here | tool3 A/B loads the real model; source copy owned by other parts / dsv41_sglang_pd_20261127 packup |
| Docker image | registry `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` | digest sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d | baseline; aiter 581579ab tiles shipped inside |

## Source trees read by step 1 (added 2026-12-04, F13)
- `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/prep/aiter_src` (263 MB, ROCm/aiter git checkout at 581579ab51ca26ddd4a08a6aa6aa983a78aaf276, not copied): listed with origin and staging steps in `../3_forge_r1/LARGE_FILES.md` and `../3_forge_r1/REPRODUCE.md` sec. 1.0.

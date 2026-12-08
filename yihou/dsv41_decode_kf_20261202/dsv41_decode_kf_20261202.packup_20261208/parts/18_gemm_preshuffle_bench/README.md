# Part 18: GEMM preshuffle bench on the 0.5.23 image (openai n04-29, 2026-12-08)

**Status: done.** Node released (pool request r-1208130528-df9f, job 37811: granted 05:07:10Z, released 05:39:41Z;
`/home/yihou/machine-pool/grants/r-1208130528-df9f.json` history, copied in `../../notes.md` N2).

## What and why
User 2026-12-08 (`mission.md` 05:05:40Z line): "push GEMM -> AKLR". On sglang 0.5.23 with PR #515, every aiter-route
MXFP8 linear weight is preshuffled into aiter's (16,16) tiles at load, so the incumbent AKLR has to beat is aiter's
**preshuffled** GEMM (`aiter_ps`), not plain aiter. This bench measures, per DSv4.1-Flash decode linear (N,K) and every
M <= 256 in `kit/inputs/rows.json`, five arms with AKLR's own bench protocol (kit `README.md`, `kit/bench_gemmps.py`
docstring):

| arm | kernel | weight |
|---|---|---|
| `forge` | Forge round-3 GEMM 02f7f9d (split-K rows included) | row-major |
| `aiter_ps` | aiter `gemm_a8w8_blockscale(..., isBpreshuffled=True)` (what 0.5.23 + #515 runs) | `shuffle_weight(w,(16,16))` |
| `aiter_plain` | aiter plain group32 path (= AKLR `Mxfp8LinearBaseline`) | row-major |
| `aklr_port` | AKLR PR #511 schema kernel (split-1 port of 02f7f9d), AKLR 600448ee5 | row-major |
| `forge_ps` | option a (part 19): `aklr_port` source with `_B_SHUF = True` (only weight addressing differs) | `shuffle_weight(w,(16,16))` |

Ratio = geomean over trials of opponent_ms / candidate_ms (> 1 = candidate faster); 3 trials.

## Runs
| run | start / end (UTC) | args | result | source |
|---|---|---|---|---|
| g1 | 05:31:39Z / 05:33:42Z | `--max-m 256 --arms forge,aiter_ps,aiter_plain,aklr_port,forge_ps`, GPUs 0-4 | **timing failed for every arm and row**: `RuntimeError: cannot attribute the replays of a graph with queues rocprofiler-sdk does not intercept` | `results/results_oai_20261208/results_g1/SUMMARY.md` (empty aggregate table, per-row errors), `results_g1/lanes/n1792_k5120.log` |
| g2 | 05:34:51Z / 05:37:38Z | same | complete, 5 lanes rc=0 | `results/results_oai_20261208/results_g2/ctr.log`, `SUMMARY.md` |

g1 cause: the AKLR kernel tracer (`aklr.core.utils.testing`) must be imported before the process's first kernel. The fix
(g1 -> g2, only difference between the two staged kits) imports it at the top of `main()`:
`patches/g1_to_g2_tracer_import_fix.diff` (diff of `/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_20261208-053131/kit/bench_gemmps.py`
sha256 a5ac839a... vs `.../gemmps_kit_20261208-053447/kit/bench_gemmps.py` sha256 fe160c20...; the kit in `kit/` is the
g2 kit, same sha256 fe160c20...).

## Result (g2, `results/results_oai_20261208/results_g2/SUMMARY.md`, aggregates over all 5 (N,K), M <= 256)
| pair | rows | geomean | rows >= 1.05 | rows < 1.00 | SUMMARY.md line |
|---|---|---|---|---|---|
| aiter_plain / aiter_ps | 181 | **0.851** | 1 | 174 | 145 |
| forge / aiter_plain | 181 | **1.108** | 105 | 34 | 147 |
| forge / aiter_plain, traced served rows | 66 | **1.235** | 63 | 2 | 165 |
| forge / aiter_ps | 181 | **0.943** | 32 | 113 | 148 |
| forge / aiter_ps, schema rows | 118 | 0.938 | 22 | 70 | 160 |
| forge / aiter_ps, traced served rows | 66 | **1.021** | **22** (of 66) | 19 | 166 |
| aklr_port / aiter_ps | 129 | **1.007** | 33 | 52 | 146 |
| aklr_port / aiter_ps, traced served rows | 66 | 1.020 | 22 | 19 | 164 |
| forge_ps / aiter_ps | 129 | **0.852** | 0 | 122 | 149 |
| forge_ps / aklr_port | 129 | 0.846 | 0 | 129 | 150 |

Reading (from the table only): aiter's preshuffled GEMM is faster than plain aiter on 174 of 181 rows (geomean 0.851,
i.e. plain takes ~1.18x the time). Forge beats plain aiter (1.108; 1.235 on served rows) but not the preshuffled
incumbent overall (0.943; 1.021 on served rows, 22/66 served rows >= 1.05). Option a (`forge_ps`) as written loses to
both `aiter_ps` (0.852) and its own row-major twin `aklr_port` (0.846, all 129 rows < 1.00); part 19 has the CPU
analysis. `aklr_port` / `forge_ps` have 129 rows, not 181: the 52 M values without a config in PR #511 record
`KeyError: <M>` (per-row table, e.g. SUMMARY.md l.212, l.353).

Per-(N,K) aggregates: SUMMARY.md l.21-144. Stack: header of SUMMARY.md (image `lmsysorg/sglang@sha256:cff45eca...` =
`v0.5.23-rocm10-mi35x`, image Id `sha256:11714c79...`, aiter 0.1.26.dev144+g285579b62, torch 2.11.0+rocm10.0.0,
HIP 7.15.26333, MI355X gfx950, Forge commit 02f7f9d) and `results_g2/env.txt` (triton 3.8.0, flydsl 0.4.0).

## Files
| path | what |
|---|---|
| `kit/` | the bench kit as run in g2 (= `yihou/dsv41_decode_kf_20261202/forge/gemm_preshuffle_bench/` at pack time, without `results_oai_20261208/`); its own `README.md` explains protocol, files, dry run |
| `kit/forge_src/aklr_bshuf/kernel.py` | the option-a kernel (sha256 1b32d2b5..., = forge2's `work_bshuf/kernel_bshuf.py`, part 19) |
| `results/results_oai_20261208/results_g{1,2}/` | `SUMMARY.md`, `ctr.log`, `env.txt`, `dryrun_in_ctr.log`, `summarize.err`, `lanes/*.jsonl` + `*.log` |
| `patches/g1_to_g2_tracer_import_fix.diff` | the 12-08 tracer import-order fix |
| `patches/kit_since_44084a898.diff` | all tracked kit changes since commit 44084a898 (forge_ps arm, pairs, fix); the new untracked `forge_src/aklr_bshuf/` is in `kit/` (`patches/kit_git_status_at_pack.txt`) |

Copies outside this kit (source of g1/g2, NFS-free): `/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_20261208-053131/`
(g1: `kit/`, `aklr_600448ee5.tgz`, `results_g1/`) and `/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_20261208-053447/` (g2;
`aklr_600448ee5.tgz` 17,720,487 bytes, sha256 4d91d1d4385e8e5ab3664a2aa4ae261b3b7bf2722285d55da55d43950e75f315 in its
`aklr.sha256`, AKLR commit 600448ee5dc79c5fb99b5b1c206a2d9787ee1651). SUMMARY.md sha256 equal in both places
(g1 f24d5ccb..., g2 5d30be0c..., checked at pack time).

## Reproduce
On the dev host: `bash kit/stage_perf_apps.sh /var/tmp/yihou/aklr_pr/gemm/AKLR` (needs an AKLR checkout holding
600448ee5; prints `KITN=`). On an openai node (pool grant), from a node-local copy of `kit/launch_oai.sh`:
`TAG=g3 KITN=<staged dir> GPUS=0,1,2,3,4 BENCH_ARGS="--max-m 256 --arms forge,aiter_ps,aiter_plain,aklr_port,forge_ps" bash launch_oai_copy.sh`
(container `yihou-dsv41-gemmps`, ~3 min for 5 lanes in g2). Summary: `results_$TAG/SUMMARY.md`.
CPU-only check: `bash kit/dryrun.sh`.

# GEMM preshuffle bench kit (option (c) of research/q20261205/gemm_to_aklr.md)

Prepared 2026-12-06 (CPU only). **Not run on a GPU yet.** It answers one question: on the AKLR 0.5.23 image, is our
Forge GEMM on the plain weight faster than aiter's preshuffled MXFP8 GEMM (the path SGLang 0.5.23 takes once AKLR main
#515 sets `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1`), at the AKLR schema rows and at the rows the D engine calls?

## Arms (per (N, K, M))

| arm | call | weight |
|---|---|---|
| `forge` | Forge `dsv41_mxfp8_gemm_decode` 02f7f9d `entry(xq, xs, w, ws)` (`forge_src/`, round-3 HEAD, blob chain 3862d8f / d05b51b / 717322c) | plain [N, K] |
| `aiter_ps` | `aiter.gemm_a8w8_blockscale(x, shuffle_weight(w, (16, 16)), xs, ws, dtype=bf16, isBpreshuffled=True)`; image aiter, its mxscale bpreshuffle tuned csv | (16,16)-shuffled, shuffled once per trial outside the timing (load-time in SGLang) |
| `aiter_plain` | same with `isBpreshuffled=False` (= AKLR `Mxfp8LinearBaseline`, PR #511) | plain |
| `aklr_port` (opt-in) | AKLR PR #511 schema `kernel.py::run` (split-1 port of 02f7f9d); rows without a config record an error | plain |
| `forge_ps` (opt-in) | option a (12-08): the b_shuffled variant of the `aklr_port` kernel, `forge_src/aklr_bshuf/kernel.py` (`_B_SHUF = True`, only the weight addressing differs); same configs as `aklr_port` | `shuffle_weight(w, (16, 16))` |

Scales are passed as uint8 views of the ue8m0 bytes, as AKLR's baseline does.

## Rows (`inputs/rows.json`, made by `tools/make_rows.py`)

423 rows over the 5 (N, K): the 118 workloads of the 5 schemas at AKLR PR #511 head 600448ee5 (`inputs/schemas/`), plus
every M the D engine traced for those (N, K) (`inputs/trace_points.txt`: AKLR_TRACE lines of D, c320 2P1D, 0.5.23 image,
AKLR head c5d8d2ae, runs alf3/aln3/alm3; counts = warmup/capture trace lines, not replays). Per (N, K): 1792x5120 51
(schema 16, traced-served 13), 4608x5120 93 (26, 12), 5120x2304 93 (38, 21), 5120x8192 93 (6, 3), 32768x1280 93 (32, 17);
M 5..1536. `BENCH_ARGS="--max-m 256"` keeps 181 rows (decode rows; the overlay routes only M <= 256 to Forge);
`--only schema|served` narrows further.

## Protocol (same as `aklr validate bench`, AKLR 600448ee5 `aklr/core/validation/validators/bench`)

- Inputs: `ContractWorkload.draw(f"trial {t}", device)` of the schema; the extended schema keeps the schema name, so the
  schema rows get the same draws as the AKLR bench.
- 3 trials per row. Per trial: each arm's output is checked against the contract Reference (fp32 dequantized torch matmul,
  one bf16 rounding) with the contract bound (`GEMM_BF16_SNR`, 45 dB), plus SNR dB and max abs error; then the arms are
  timed in a seeded random order with `aklr.core.utils.testing.bench_cudagraph(fn, rep=20)` (= `OpBaseline.profile`:
  CUDA graph, L2 + MALL flushed before every call, flush kernels taken out via AKLR's rocprofiler-sdk kernel tracer,
  median over calls), one retry on a non-finite reading.
- Ratio per pair = AKLR `Comparison.speedup` = exp(mean over trials of log(opponent_ms / candidate_ms)); > 1 means the
  candidate (left) is faster. Pairs: forge/aiter_ps, forge/aiter_plain, aiter_plain/aiter_ps (+ aklr_port/aiter_ps,
  forge_ps/aiter_ps, forge_ps/aklr_port).
- Import isolation: aiter's plain group32 path calls `aiter.ops.triton.gemm.basic.gemm_afp8wfp8`, the module the Forge
  entry replaces with its checkout copy. The runner imports the image modules first (aiter_plain binds them), removes the
  two names from `sys.modules`, applies `_compat_0523.apply({"gemm"})` (adds the two aiter names the checkout needs on
  aiter 285579b6, as the alk12 overlay did) and loads the Forge entry; the header records the file each arm resolves to
  and the run stops if aiter_plain would run the Forge copy.
- Difference from the 12-05 AKLR validate report (E6 of gemm_to_aklr.md): that run pip-installed the AKLR CI "stack"
  aiter (a6c759b1) over the image; this kit uses the image's own aiter (what the served D engine runs), no install.

## How to run on an openai node

Rules: work only under `yihou` dirs (`/perf_apps/yihou/...`, `/data/yihou/...`); container `yihou-dsv41-gemmps`;
GPUs 0-4 (GPUs 6,7 are not needed and the launcher refuses them); nothing is deleted; the container runs with `--rm`.

1. On the dev host (CPU): `bash stage_perf_apps.sh` -> prints `KITN=/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_<stamp>`
   (new dir each time; contains `kit/` and `aklr_600448ee5.tgz`).
2. On the node host (held openai node), from a node-local copy of the launcher (never run it from NFS):

```bash
mkdir -p /data/yihou/dsv41_gemmps
cp $KITN/kit/launch_oai.sh /data/yihou/dsv41_gemmps/launch_oai_g1.sh
TAG=g1 KITN=$KITN GPUS=0,1,2,3,4 DETACH=1 bash /data/yihou/dsv41_gemmps/launch_oai_g1.sh
# progress: tail -f /data/yihou/dsv41_gemmps/g1/out/ctr.log /data/yihou/dsv41_gemmps/g1/out/lanes/*.log
```

The launcher copies the kit to `/data/yihou/dsv41_gemmps/$TAG` (refuses an existing dir or container), pulls
`lmsysorg/sglang@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`
(= `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45...`) if absent and checks its repo digest, records the GPU state,
then runs:

```bash
docker run -d --rm --name yihou-dsv41-gemmps --label owner=yihou --label yihou.kit=gemmps \
  --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  --shm-size 16g -v $R/kit:/kit:ro -v $R/aklr_src:/w/aklr_src:ro -v $R/out:/out -v $R/cache:/cache \
  -e HOME=/cache/home -e ROCR_VISIBLE_DEVICES=0,1,2,3,4 -e LANE_GPUS=0,1,2,3,4 -e BENCH_ARGS= -e DEADLINE_MIN=0 \
  -e GEMMPS_IMAGE=... -e GEMMPS_IMAGE_ID=... -e GEMMPS_HOST=... \
  --entrypoint bash lmsysorg/sglang@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 /kit/run_in_ctr.sh
```

`run_in_ctr.sh` logs versions (`/out/env.txt`), repeats the CPU dry run inside the image (`/out/dryrun_in_ctr.log`;
stops on failure), runs one lane per (N, K) on its own GPU (heaviest first: 32768x1280 on GPU 0), then writes
`/out/SUMMARY.md`. Without `DETACH=1` the launcher waits and copies `out/` to `$KITN/results_$TAG`; with it, copy by hand
after the container is gone (`mkdir -p $KITN/results_$TAG && cp -r /data/yihou/dsv41_gemmps/$TAG/out/. $KITN/results_$TAG/`).
A lane is restartable: rows already complete in its JSONL are skipped (start a new TAG, copy the old `out/lanes/*.jsonl`
into the new `out/lanes/` first).

## Expected runtime (estimate, not measured)

Per arm-trial clock ~0.5-1 s (5 eager calls, ~80-call graph capture at a 20 ms budget incl. the 1 GiB flush, 10 replays,
profiler session); 3 arms x 3 trials -> ~5-10 s per row; 93 rows -> ~8-16 min per lane, plus first-call compiles (Forge
Gluon/Triton configs, aiter group32 Triton configs, FlyDSL bmm/mxfp8 kernels; unknown, guessed 5-15 min per lane), plus
the image pull if the node lacks it. Wall ~25-45 min with 5 lanes in parallel; **~100-200 GPU-minutes** (5 GPUs). With
`--max-m 256` roughly half. `DEADLINE_MIN` caps each lane.

## Output schema

`out/lanes/n<N>_k<K>.jsonl`, one JSON per line:
- `kind=header`: n, k, arms, trials, rows, device, gcn_arch, torch, hip, image, image_id, host, amd_aiter_version,
  aiter_file, bpreshuffle_csv, group32_csv, aiter_plain_gemm_afp8wfp8_file, forge_gemm_afp8wfp8_file, forge_commit,
  compat_added, skipped_done.
- `kind=row`: n, k, m, in_schema, trace ({reason: trace lines}), forge_path (ragged|ring|row|json),
  aiter_ps_row (tuned csv row {kernelId, kernelName, libtype, us} or null = untuned), aiter_ps_w_scale_block,
  aiter_plain_row, aiter_log (aiter log lines at the first aiter_ps call), trials [{trial, order, ms{arm}, check{arm:
  {passed, detail, finite, snr_db, max_abs_err}}}], median_us{arm}, all_passed{arm}, ratios{"c/o": {speedup,
  ratio_clamped}}, errors{arm}, secs, complete.
- `kind=stop` (deadline) / `kind=end`.
`out/SUMMARY.md`: per (N, K) and over all 5, geomean / min / max / count >= 1.05 / count < 1.00 of each pair over
schema rows, traced-served rows, M <= 256, all rows (only rows where both arms passed every check); then a per-row table.

## Files

| file | what |
|---|---|
| `bench_gemmps.py` | the runner (one lane = one (N, K)); `--dry-run` = CPU plumbing check |
| `run_in_ctr.sh` | in-container driver (lanes, caches, summary) |
| `launch_oai.sh` | node-host launcher (stage to /data/yihou, pull, docker run, wait, copy back) |
| `stage_perf_apps.sh` | dev-host staging to a new /perf_apps/yihou dir |
| `summarize.py` | lanes -> SUMMARY.md |
| `dryrun.sh` | CPU dry run on the dev host (logs in `dryrun/`) |
| `tools/make_rows.py` | rows.json from the schemas and trace points |
| `inputs/` | schemas (PR #511 600448ee5), trace points, rows.json, SOURCES.sha256 |
| `forge_src/` | Forge 02f7f9d tree (from /perf_apps/yihou/dsv41_decode_kf/round3_oai/ab_overlay6_r3/root/src) + `_compat_0523.py` (forge/ab_overlay6) |

## Dry run (2026-12-06, dev host, CPU torch 2.15.0+cpu, AKLR checkout 600448ee5)

`bash dryrun.sh` -> `dryrun/dryrun_*.log`, rc 0: `bash -n` on all 4 scripts; Python parse of 3 files; ruff F/E9 clean;
SOURCES.sha256 OK; per (N, K): extended schema parses with all rows, schema rows keep their JSON, draw at the smallest M on
CPU, Reference runs, `check(ref, ref)` passes and a perturbed output fails, the (16,16) shuffle emulation round-trips and
matches the byte-offset formula of gemm_to_aklr.md E4; summarize.py on synthetic lanes. Not covered (needs the image +
GPU): aiter / Forge / FlyDSL imports and compiles, the import-isolation asserts, the kernel tracer build, timings.

## Open questions

- Does the image's aiter equal 285579b6 and carry `model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`?
  (header `amd_aiter_version`, `bpreshuffle_csv`, per-row `aiter_ps_row` answer it).
- Plain-aiter numbers here use the image aiter, the 12-05 AKLR report used stack aiter a6c759b1: the forge/aiter_plain
  ratios may differ from E6 for that reason alone.
- "Ours" = Forge 02f7f9d (with split-K rows); the AKLR-served kernel is the split-1 port. Add `--arms
  forge,aiter_ps,aiter_plain,aklr_port` if the port's own margin is needed.
- Option a (b_shuffled kernel on the preshuffled weight, AKLR worktree /var/tmp/yihou/aklr_pr/gemm/AKLR_bshuf):
  `BENCH_ARGS="--arms aiter_ps,aklr_port,forge_ps"` gives forge_ps/aiter_ps (does it beat what SGLang runs with #515's
  preshuffle on) and forge_ps/aklr_port (cost of reading the shuffled layout; ~1.0 expected only if the addressing is free).

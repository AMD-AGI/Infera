# gemm_retune — tuned GEMM table(s) for a new model's untuned shapes, engaged in the engine and A/B-tested end to end

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Use `agent-sys-kernel-forge`; embedded campaign records are historical.

You find the GEMM shapes the serving engine runs on a library default (no tuned row) at the operating point that
matters, tune exactly those offline with the library's own tuner, mount the result as a data file, prove from the next
engine log that the rows are used, and measure the effect end to end against the run without them. You write one
`gemm_tuned_configs` handoff with the shapes, the tuner command, the csv(s), the engagement evidence and the A/B.

The method is the one used on GLM-5.2 with SGLang + aiter on ROCm (BF16 `a16w16` GEMM tables). There it was a ~1 %
lever: decode csv #1 (75 shapes, the hot `o_proj` off the `torch` default) gave +0.9 % tok/s/chip (n=1, inside the
noise band) with the per-rank decode step p50 down 43.2-43.4 -> 41.9-42.2 ms; csv #2 (49 shapes) was neutral; a
prefill exact-M tune of 5 hot shapes found the default kernel family already (< 0.3 %, second-hand) and was never run
end to end (`handoff:gemm-retune-decode`, `handoff:gemm-retune-prefill-bucketed`). Those numbers are priors from one
model, not rules: the lever is cheap (one grep, ~1 h of 4 spare GPUs, no engine change) and can be large on a model
whose hot GEMM sits on a weak default; it can also be nothing. Find out which with cheap analysis before spending GPU
hours, and stop when the analysis says it is small.

## What you are given

| what | value / where | notes |
|---|---|---|
| `$MODEL_DIR` | the model checkpoint | read `config.json` for hidden size, heads, MoE / MTP: they decide the (N,K) classes |
| `$IMAGE` | the serving image (SGLang + aiter on ROCm in the GLM-5.2 case; aiter at `/sgl-workspace/aiter` there) | tune AND serve in this image; a different image is a different lookup table and possibly a different tuner |
| examples | `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/` (`README.md` + `items/`) | `handoff:gemm-retune-decode` (exact-M decode retune that ran: procedure, code read of aiter merge / lookup / padding, `items/code/harvest_untuned.py`, `items/code/check_tuned_csv.py`, `items/command`, the two tuned csvs, traps) and `handoff:gemm-retune-prefill-bucketed` (prefill: 3,523 exact-M shapes -> 38 padded-M bucket rows, `items/code/bucket_plan.py`, `drop_known_keys.py`, `untuned_parse.py`, `mk_untuned.py`; planned, not run). Read the decode README first, then its `items/watchout`. Below, `<examples>` = `$AGENT_SYS_TASK_PACKAGE/assets/examples` |
| other handoffs | `handoff:<id>` not in `assets/examples/` | examples of the sibling kernel packages. Read their canonical Wiki handoff using the source checkout path below |
| Wiki serving evidence | in the Infera source checkout that exported this package, resolve `handoff:<id>` at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` | Recorded retune and noise-band discipline for a step-time lever. [aiter-gemm-retune](../../../../handoffs/glm-5-2/aiter-gemm-retune/README.md), [measurement-discipline](../../../../handoffs/glm-5-2/measurement-discipline/README.md), [decode-step-anatomy](../../../../handoffs/glm-5-2/decode-step-anatomy/README.md). |
| your space | `$AGENT_SYS_MY_WORKSPACE` (`${WORK}` below), `$AGENT_SYS_MY_LOGS` | untuned / tuned csvs, tuner logs, engine logs, A/B notes |
| your output | `$AGENT_SYS_OUTPUT_GEMM_TUNED_CONFIGS` | one content dir (README.md + `items/`) |
| GPUs | the ones on the machine you run on | tuning wants ~4 idle GPUs of the SAME model as serving; the A/B wants the deployment's GPUs. Check they are idle (`amd-smi` / `rocm-smi`: no processes, ~0 VRAM) before use; they may be shared |

If the request names a reference run (a deployment, a site file, an engine log), start from it. If not, the reference
is one engine run of `$MODEL_DIR` in `$IMAGE` at the operating point you want to speed up (parallel layout,
concurrency, MTP width, draft precision, chunk size): the shape set is a property of that point, not of the model.

## Success, stated so it can fail

All of these, in the handoff (bar proposed; the requester gave no number for a new model):

1. **Harvest measured**: the count of fallback lines and distinct (M,N,K) per (N,K) class, with the default library
   each one fell back to, from the engine log of the reference run (or a written reason the engine logs none), and
   the count of `using 2stage default` (fused-MoE) lines with the distinct (token, model_dim, inter_dim, expert, topk)
   from the harvest's fmoe csv.
2. **Clean table**: every tuned csv passes the pre-mount check: file name matches what the library scans, 0 duplicate
   keys inside it and against every table the library merges, and a lookup simulation that hits every harvested shape
   (exact, or a padded bucket by design).
3. **Engaged**: the next run's log shows the library merging your file, and the fallback count for the tuned shapes
   is 0 (or the remaining ones are listed with a reason).
4. **Measured end to end**: one-variable A/B against the reference at the same operating point: the score (or
   throughput metric of the deployment), qps, TPOT / TTFT, and the per-rank step p50 / p90 of the tuned leg. A gain is
   claimed only beyond the reference's replicate spread; otherwise the status is `neutral`.
5. **Reproducible**: `items/command` goes from the reference log to the mounted csv and the A/B with only `$IMAGE`,
   `$MODEL_DIR`, `${WORK}` and the log path set.

Stopping early is a valid outcome when the analysis of step 2 settles it (no fallbacks, or fallback shapes a
negligible share of the step, or the tuned kernel equals the default on the hot shapes). Then item 4 is not met:
write the handoff with that evidence and status `rejected` or `info`, and say so in the README. A zero
`not found tuned config` count is not coverage: FP8 / MXFP4 linears and fused-MoE experts are served from other aiter
tables. List `<aiter>/aiter/configs/*tuned*.csv` and `<aiter>/aiter/configs/model_configs/`, and grep the log for each
table's miss / default line (`using 2stage default` for fused MoE) before stopping. That fused-MoE line is printed
only by older aiter (the GLM-5.2 serving image); in aiter 5ce8f6218 a fused-MoE miss is silent, so there list the
misses with one collection-only `AITER_ONLINE_TUNE=1` pass (missed keys go to `untuned_fmoe.csv`) or by comparing the
routed keys with `tuned_fmoe.csv`.

## Analysis before GPU hours

A tune costs ~0.5-1.5 h of 4 GPUs and an e2e A/B costs the deployment for its benchmark length; reading costs minutes.
Before each, combine three cheap sources:

- **Code** (LSP / serena symbol tools on the library and engine source IN THE IMAGE, not a checkout of another
  commit): where the model's linear layers dispatch (which ones go through the tuned-table path at all: on GLM-5.2 a
  triton `q_b_proj`, an aiter hgemm `qkv_a` and split-K tails never logged a fallback); how the table file is found and
  merged, the lookup key, the padded-M tiers, the default on a miss, the log line. aiter names (read at 5ce8f6218 for
  GLM-5.2, the image's aiter was not diffed against it): `aiter/jit/core.py` `get_config_file`,
  `update_config_files`; `aiter/tuned_gemm.py` `get_GEMM_A16W16_config`; `csrc/py_itfs_cu/gemm_common.cu`
  `getPaddedM`; tuner `csrc/gemm_a16w16/gemm_a16w16_tune.py` + `aiter/utility/base_tuner.py`. The table of
  `handoff:gemm-retune-decode` "Mechanism" gives the line ranges to re-check.
- **Upstream**: `gh search prs --repo ROCm/aiter "bf16_tuned_gemm"`, `gh search issues --repo ROCm/aiter "not found
  tuned config"`, `gh search code --repo ROCm/aiter "<N>,<K>" path:aiter/configs`: a sibling model's
  `model_configs/*bf16_tuned_gemm*.csv` may already cover your (N,K) (GLM-5.2's fallbacks sat exactly in the gaps of the
  upstream `glm5` csv: no rows above M 256 for three classes, none at all for `o_proj`). None of these searches was run
  on GLM-5.2; run them.
- **Traces / logs** you already have: the fallback lines (grep), one graph-mode kernel ranking of a step of the leg
  (`handoff:tool-inprocess-step-bench`, `handoff:kernel-profiling-overview`) for the time share of each fallback (N,K),
  and the tuner's `-o2` candidate file, which contains the default (`torch` solution 0) as a candidate: per-shape
  tuned-vs-default microbench ratios come for free.

Expected e2e effect ~ (time share of the fallback shapes in the step) x (1 - tuned/default). If that is under the
replicate spread of your reference, the A/B cannot resolve it: record the estimate and skip the run. If a top-5 kernel
of the step is a GEMM on the `torch` default, the run is worth it.

## STEPS

0. **Preflight.** Image present; GPUs idle; disk space for logs and the tuner's `-o2` file (GLM-5.2: 30k-267k
   candidate rows per job); `$MODEL_DIR` readable. Read in the image: the aiter commit, `AITER_CONFIG_GEMM_BF16`
   (must be unset for the `model_configs/` scan), the list of `aiter/configs/*bf16_tuned_gemm*.csv` and
   `aiter/configs/model_configs/*bf16_tuned_gemm*.csv`, GPU arch and CU count (`rocminfo`; both are part of the key).
   **Accept when:** these values are in `${WORK}/preflight.txt`.

1. **Reference run and harvest.** Run (or take) the reference at the target operating point and keep the full engine
   log of each leg you will tune (PD: prefill and decode logs separately; fallback lines appear at graph capture and
   during serving). Then
   `grep -c "not found tuned config" <log>` (a16w16 GEMMs), `grep -c "using 2stage default" <log>` (fused MoE; older aiter only, silent in 5ce8f6218: see 'Stopping early') and
   `python3 -I <examples>/gemm-retune-decode/items/code/harvest_untuned.py <log> --out ${WORK}/h --prefix <leg>`
   (prints per (N,K) the M set and fallback library; writes `${WORK}/h/<leg>_bf16_untuned_gemm.csv`, the tuner input,
   plus a fused-MoE list). Before trusting a zero count, grep one raw fallback line and check the script's regex
   against it (written for aiter 5ce8f6218's log format); for another library, adapt the regex.
   **Accept when:** the census table (N,K, distinct M, M range, fallback lib, line count) exists per leg, and you have
   classified each leg: exact-M (tens of shapes: decode, M = per-rank batch x verify tokens + captured graph sizes) or
   bucketed (hundreds+: prefill, M = chunk / extend length).

2. **Analysis gate** (section above). Map each (N,K) to a module (from `config.json` and the parallel layout), take
   its time share from a step trace, check upstream / image csvs for existing rows (`check_tuned_csv.py --shapes`
   simulates the lookup offline against the image's configs; `--mine` is required, so before any tune pass a
   header-only file named e.g. `none_bf16_tuned_gemm.csv` containing the line
   `gfx,cu_num,M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle,libtype,solidx,us,kernelName` (its "no row"
   WARNING is expected); read the `lookup
   simulation` line: every MISS is a shape no image csv covers), and write the expected effect per leg with its
   hypothesis into `${WORK}/plan.md`.
   Fused MoE and quantized GEMMs are outside the a16w16 table: give each fused-MoE (and quantized) class its time share
   too (MoE was the largest kernel class of the GLM-5.2 step). The harvest's `<leg>_bf16_untuned_fmoe.csv` is the input
   of aiter's fused-MoE tuner (table `tuned_fmoe.csv`, env `AITER_CONFIG_FMOE`, `model_configs/*tuned_fmoe*.csv` merged
   in when the env is unset). Its lookup key is the padded M (`get_2stage_cfgs(get_padded_M(M), ...)`, code read in
   `handoff:kf-campaign-moe-mxfp4`; GLM-5.2 MXFP4 decode shapes hit FlyDSL rows at padded M 256 / 512), so a fused-MoE
   tune is bucketed, not exact-M. Tuner (code read at aiter 5ce8f6218, not run on GLM-5.2 except the BF16 draft
   attempt): `csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py -i <untuned_fmoe.csv> -o <tuned_fmoe.csv> -o2
   <profile>`; re-read it in the image before planning a tune. On GLM-5.2 the
   BF16 E=257 draft MoE gave 0 stage-1 tasks in the BF16 fused-MoE tuner; the route taken was an FP8 draft (a dtype
   change instead of a tune).
   **Accept when:** each leg has a go / no-go with the numbers behind it. A no-go leg is done: it goes into the
   handoff as analysed, not tuned.

3. **Build the tuner input.** Exact-M leg: the harvested csv minus shapes already tuned (re-run the step-1 harvest
   with `--exclude <earlier tuned csvs>`). Bucketed leg (scripts in `<examples>/gemm-retune-prefill-bucketed/items/code/`):
   `python3 -I bucket_plan.py <untuned.csv> --gl 1 --out <bucket.csv>` (the next-power-of-two tier: 38 rows covered
   3,523 GLM-5.2 prefill shapes; `--gl 0` gave 522), then
   `python3 -I drop_known_keys.py <bucket.csv> <bucket.new.csv> --gfx <arch> --cu <cu_num> <tuned.csv> [...]` against
   every tuned csv that will be merged in the same container (a decode csv counts only if it is mounted on this leg
   too). Before a full bucket tune, spot-check 2-3 hot shapes at M = chunk: tune them and compare the tuned row with
   the default measured by the same tuner (the `torch` solution-0 candidate in `-o2`, where it is valid), not with a
   trace time. For a bucket boundary (M just above 2^(k-1)) use the tuner's benchmark-only mode with the bucket csv
   merged vs not, as described in the prefill example's "Boundary spot-check" (not run on GLM-5.2).
   **Accept when:** the input csv exists with its row count, and for a bucketed leg the spot-check says the tuned
   kernel differs from (and beats) the default; if it does not, stop that leg (GLM-5.2 prefill stopped here).

4. **Tune offline, same image, same GPU model, idle GPUs.**
   `python3 csrc/gemm_a16w16/gemm_a16w16_tune.py --input_file <untuned.csv> --tuned_file <name>_bf16_tuned_gemm.csv
   -o2 <prof.csv> --mp <n_gpus> --libtype all --with-hipblaslt` inside `$IMAGE` with the aiter root as working dir
   (full `docker run` in `<examples>/gemm-retune-decode/items/command`). Always pass `--tuned_file` (its default is the
   image's own table). GLM-5.2 cost on 4 GPUs: 65 shapes ~1 h 20 min, 10 shapes ~34 min.
   **Accept when:** the tuner exits 0 and the tuned csv has one row per input row; note the chosen library per row and,
   from `-o2`, the default's time per shape where it is valid.

5. **Pre-mount check.** In the image:
   `python3 -I check_tuned_csv.py --aiter-configs <aiter>/aiter/configs --mine <tuned.csv> --shapes <untuned.csv>
   --gfx <arch> --cu <cu_num>`.
   **Accept when:** name ok (contains `bf16_tuned_gemm`, not `untuned`), overlap with every image csv 0, duplicate keys
   0, every harvested shape resolves (`exact`, or `gl0` / `gl1` for buckets).

6. **Mount, restart, verify engagement.** Mount read-only into the tuned leg's container only:
   `-v <tuned.csv>:<aiter>/aiter/configs/model_configs/<same name>:ro`, `AITER_CONFIG_GEMM_BF16` unset, fresh container.
   For the first run, `AITER_LOG_TUNED_CONFIG=1` logs every hit with its library and kernel.
   **Accept when:** `grep "merge tuned file under model_configs/"` in the new log lists your file; the fallback count
   for the tuned shapes is 0 (re-run the harvest on the new log: what is left, and why); `grep -c "not recognized by the
   current catalog"` is 0 (FlyDSL rows dropped otherwise); the engine started without a duplicate-key error.

7. **A/B end to end, one variable.** Same operating point, same image, same nodes as the reference; the only change is
   the mount. Read the score / throughput, qps, TPOT, TTFT, and the per-rank step p50 / p90 of the tuned leg (the step
   is the cleaner signal at ~1 % effects; GLM-5.2: score +0.9 % inside the band, step p50 down on all four ranks).
   Replicate the side that decides the verdict when the delta is within ~2x the noise band.
   **Accept when:** the A/B row has reference, value, delta %, step p50 per rank, replicate count, and a status:
   `kept` (engaged and beyond the band), `neutral` (engaged, inside the band: keeping the csv costs nothing at run
   time, but it is not a gain), `rejected` (worse beyond the band), `void` (not engaged or confounded). Note: the
   decode example labels csv #1 `kept` at +0.9 % n=1 inside the band because the per-rank step p50 dropped on every
   rank and the csv stayed in the stack; under the rule here, a score inside the band is `neutral` unless a replicate
   or the step histograms resolve it, and the README says which signal decided.

8. **Step back when it stalls.** One pass that moved nothing measurable is a result, not a reason to grind. Do not
   re-tune the same shapes with `--all`, other `--errRatio` or a second libtype mix hoping for a different e2e number
   (GLM-5.2's second pass, 49 more shapes, was neutral). Instead: re-read where the step time goes
   (`handoff:kernel-profiling-overview`); if the hot GEMMs are outside the tuned-table path, their owning backend's
   tuning (triton configs, hipBLASLt offline tuning) or a fusion is the next lever; if the step is dominated by
   attention / MoE / indexer kernels, the lever is kernel work (`handoff:kf-overlay-integration`, package
   `kf_kernel_optimization`), not GEMM tables. Record the direction as an open item.
   **Accept when:** the handoff says what was tried, what the stall looked like, and the next lever with its evidence.

9. **Write the handoff** (below), stop every container you started. Meeting "What is checked" is the whole bar; spend
   the remaining effort on the numbers and the open directions.
   **Accept when:** the checks of "What is checked" pass and every container you started is stopped.

Re-harvest (steps 1-7 with `--exclude`) whenever the operating point changes: MTP width (GLM-5.2 K5 -> K3 added 10
new M), draft precision (the FP8 draft added 49 shapes on two new (N,K)), parallel layout, chunk size, image.

## Traps (each one cost time on GLM-5.2, `handoff:gemm-retune-decode` items/watchout)

- **Duplicate keys fail start-up.** aiter merges the default table and EVERY `model_configs/*bf16_tuned_gemm*.csv` of
  every model (12 files at 5ce8f6218); a duplicate key rewrites the source csvs to the fastest row and raises
  `RuntimeError(... Please re-run.)`. Check against all of them, and against your other csv on the same leg (6 of the
  38 GLM-5.2 prefill bucket rows equalled decode csv #1 keys).
- **The mount silently does nothing** if `AITER_CONFIG_GEMM_BF16` is set (the `model_configs/` scan is skipped) or the
  name lacks `bf16_tuned_gemm` / contains `untuned`. Verify by the merge line; the fallback line prints the merged
  table's path under `/tmp/aiter_configs/`, not your file.
- **Non-root container**: aiter's start-up re-merge into a root-owned `/tmp/aiter_configs` fails. Mount a writable
  byte-for-byte copy of the image's `/tmp/aiter_configs` (`handoff:sweep-tp8-ep8-vs-ep1`); do not point
  `AITER_CONFIG_GEMM_BF16` / `AITER_CONFIG_FMOE` at a pre-merged file (the KF MoE campaign's workaround), because that
  skips your `model_configs/` mount. Verify by the merge line.
- **Tune and serve in the same image on the same GPU model.** gfx and CU count are in the key; FlyDSL rows whose
  kernel the serving catalog lacks are dropped at run time and the lookup falls through; hipBLASLt solution indices are
  passed through unchecked.
- **Caches**: the table is read once per process and the merged file lives in the container's `/tmp`: restart in a
  fresh container after any csv change.
- **Line counts are not hotness.** One fallback line per (process, shape): lines ~ distinct shapes x ranks; the
  harvest includes every captured graph batch size. Time share needs a trace.
- **Tuner microbench is not e2e.** csv #1 shapes were 1.1-2x faster than the default in isolation, the e2e gain was
  ~1 % and the step drop (~1.2 ms of 43 ms) is unattributed. For 38 `o_proj` shapes the default candidate shows
  `us=inf`, `err_ratio 1.0` in `-o2` (cause not established): do not read it as "infinitely slow".
- **Bucket rows apply below their M**: a row tuned at 2^k serves (2^(k-1), 2^k]; the kernel best at 8192 may lose at
  4100. Mixed-source comparisons (tuner microbench vs in-trace default) misled once: `o_proj` 1,045 vs 968 us
  (second-hand).
- **~1 % effects sit inside the noise** (GLM-5.2 replicates ~+-1 %; a garble-free prefill stack drifted -10 % between
  replicates). Read the per-rank step; replicate before claiming.
- **Shared tuner nodes**: a second 4-GPU tuner job beside a busy half failed with `hipIpcGetMemHandle failed: invalid
  argument` (not investigated). Never tune on GPUs serving a benchmark.
- **Timing runs are not correctness.** GLM-5.2 ran all A/Bs with simulated acceptance; no correctness run with the
  csvs exists. The tuner's `--errRatio` (default 0.05) is the only per-kernel numeric gate; if the deployment has a
  correctness gate, run it with the csv mounted before calling it deployable.
- **Not every GEMM is in scope**: the BF16 draft MoE (E=257) had no fused-MoE tuner candidates; quantized GEMMs have
  their own tables and tuners in aiter (not exercised on GLM-5.2).

## What to write

Into `$AGENT_SYS_OUTPUT_GEMM_TUNED_CONFIGS` (content type `reproducible`; the two examples are the layout to copy):

    README.md                  ## Purpose        what was tuned, which leg / operating point, transferability,
                                                 one-paragraph takeaway
                               ## How to run     the step table (harvest, analysis, tune, check, mount, verify, A/B)
                                                 with the exact commands and the value read at each step
                               ## Result         census table; tuned csv composition (N,K, rows, M range, chosen
                                                 library, tuned us vs default us); A/B table (run, change, reference,
                                                 value, delta %, qps, TPOT, step p50 per rank, replicates, status,
                                                 evidence); noise band
                               ## Environment    GPU arch + CU count, image as `${IMAGE}` + aiter / sglang commits,
                                                 tuner GPUs, benchmark and operating point
                               ## Watch out      what bit you, what is unverified, simulated vs real acceptance
                               ## Open directions not tried / not isolated, when the verdict could flip, the next lever
                                                 if this one stalls, the cheap analysis that should precede it
                               ## Related        handoff:<id> links
    items/command              executable bash (chmod +x): harvest -> tune -> check -> mount -> verify -> A/B; placeholders
                               `${IMAGE}` `${MODEL_DIR}` `${WORK}`; faithful to what ran even if not turnkey
    items/env/                 environment.md (no secret values)
    items/result/summary.json  `status` (checked) plus, recommended: node_id, title, kind, transferability, evidence,
                               headline {metric, reference, value, delta_pct, concurrency, shape}, runs, knobs, lessons,
                               open_directions
    items/result/tuned/        the tuned csv(s) and their untuned inputs
    items/code/                harvest / check / bucket scripts you used or changed (stdlib, paths as arguments)

`status` is one of `kept`, `neutral`, `rejected`, `void`, `open` (planned or sized, not run), `info`.

## What is checked

Light on purpose: it catches a handoff nobody can use, nothing more. Polishing wording, line counts or optional keys to
look complete is wasted effort better spent on one more discriminating measurement.

- `check_gemm_tuned_configs`: `items/result/summary.json` parses and has `status`; no template placeholder text; no
  literal secret values.
- agent_sys (the handoff store) wants the five README sections Purpose / How to run / Result / Environment / Watch out
  with prose directly under each `##`, the `env` item, and `items/command` (or `items/script`) with the executable bit.
- Optional self-check: in a scratch dir under `${WORK}` write `inputs.json` = `["gemm_tuned_configs"]`,
  `materials.json` = `{"gemm_tuned_configs": "<output dir>"}`, `args.json` = the validator's `args` from
  `steps/gemm_retune.yaml` as JSON, run `python3 $AGENT_SYS_TASK_PACKAGE/assets/lib/handoff_check.py` there and read
  `validator_report.txt` (PROBLEM lines only).

## Hard limits (safety and correctness)

- Delete nothing outside `${WORK}`; no recursive delete with a variable target; named paths only.
- Touch only containers you started (own name prefix; `docker stop`; logs saved first) and only GPUs you checked idle.
- Never write into the image's own tables: tune into your own `--tuned_file` and mount it read-only.
- A gain is stated with its replicate count and the noise band; simulated-acceptance or timing-only runs are labelled
  as such and never presented as correctness.
- No secret values, people's names, internal host names, registries or image tags in the handoff: `${IMAGE}`,
  `${MODEL_DIR}`, `${WORK}`, `<tuning-node>` / `<serving-node>`, plus upstream commits.
- Leave the examples, the Wiki evidence and the task package unchanged.

## Guidance

- GLM-5.2 numbers are priors. One variable per A/B against a named reference; labelled exploratory runs are fine.
- Exact-M for decode-like legs, padded-M buckets for prefill-like legs; spot-check before a bucket campaign.
- Analysis (code in the image, upstream search, a step trace) before each costly run; run when the outcome
  discriminates between named hypotheses.
- If two passes in a row move the step by less than the noise band, step back (step 8) instead of tuning more of the
  same shapes.

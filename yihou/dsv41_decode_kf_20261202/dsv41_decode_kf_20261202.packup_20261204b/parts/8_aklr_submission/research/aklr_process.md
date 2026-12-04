# How a kernel gets INTO AKLR: submission recipe, and blockers for SGLang 1.0 nightly

Date: 2026-12-04. Read-only research (no GPU, no git writes, no PR).

Sources and their revisions:
- `C` = `research/aklr_clone` at main `7ce3f9485b79` (2026-12-02, #455). Paths below are relative to it unless prefixed.
- `F` = `forge/src/aklr` at main `3e4ed9850885` (2026-12-02, #382). NOTE: the task brief says forge's AKLR is at
  `7ce3f948`; it is actually 3 commits newer (`git log 7ce3f94..HEAD`: #464 revert of the Muse Spark 1.0 op,
  #436 Soft Entry 1.03, #382 `AKLR_AITER_PLUGIN=capture`).
- `GH` = `github.com/AMD-AGI/AKLR` (remote of both clones: `git config remote.origin.url`), main at `61fb0fce43f8`
  (2026-12-04T08:13Z, #500) when read via `gh api`. Both local clones are behind GH main (e.g. #469 merged 12-04).
- `H` = `forge/src/hyperloom` branch `AKLR` at `7d51b4af1` (2026-11-17).
- Prior report: `research/aklr_report.md` (12-02); prior e2e: `aklr_e2e/RESULT.md` (12-02).

Tags: [code] read in a clone; [gh] read via `gh`; [run] measured by us earlier (cited file); UNVERIFIED = not checked.

---

## 0. Summary

1. Three kinds of contribution, each with its own evidence bar ([code] `.github/pull_request_template.md:1-10`,
   `harness/skills/open-pr/SKILL.md:19-23`):
   - **contract** (schema JSON with empty `kernel.sources`): `python -m aklr export check`; no GPU run.
   - **kernel** (schema JSON with sources): `aklr validate --base origin/main --validators audit,bench` on MI355X,
     each kernel file >= 1 workload correct and >= 1.05x over `baseline.py` ([code] `docs/acceptance_criteria.md:9,12-21`);
     CI GPU run needs the `ci:gpu` label.
   - **code** (new op package, new/extended route): unit tests + CI `aiter-test`/`sglang-test`/`vllm-test` green on
     the head; a new route or a route that "handles more cases" (a new serving configuration counts) must report
     **>= 2% end-to-end**, ops off (`AKLR_DISABLE=<contract ids>`) vs on, same everything else
     ([code] `docs/acceptance_criteria.md:25-46`).
2. A kernel serves only after: PR merged -> main CI re-measures -> bot PR on `aklr-perf/main` writes
   `accuracy/speedup/microseconds` -> that bot PR merges ([code] `docs/ops_tutorial.md:214-221`).
3. **SGLang 1.0 nightly is outside AKLR's CI.** CI's `sglang-test` runs in `stack.json`'s
   `lmsysorg/sglang:v0.5.23-rocm10-mi35x` (unchanged on GH main 12-04 [gh]); every DSv4/DSv4.1 route is pinned
   `versions=("0.5.23",)`; the only SGLang-1.0-targeted op (Muse Spark) was **reverted** (#464) because its
   baseline could not bind in the CI image. Routes for a dev build are allowed only as "the development build a
   model's image ships", tested on that image, not by CI ([code] `aklr/plugins/README.md:168`). Details and the
   per-asset blockers in section 5.

---

## 1. Where things live (what files a submission adds)

Op = one package, five parts ([code] `aklr/plugins/README.md:17-42`, `docs/sglang_plugin_tutorial.md:47-61`,
`docs/ops_tutorial.md:235+`):

| File | Content | Rule (cite) |
|---|---|---|
| `contract.py` | `OpContract` (`<name>@<major>.<minor>`): inputs/outputs, axes (`axis(..., is_var, any_size)`), attrs, `error_bounds`; listed in the file's `CONTRACTS` | `docs/ops_tutorial.md:235-...`; axis semantics `aklr/core/contract/spec/_points.py:62-87` (per aklr_report.md:73-82) |
| `reference.py` | the math, float32/float64 | `aklr/plugins/aiter/README.md` "Reference and baseline" (`:213+`) |
| `baseline.py` | `OpBaseline.baseline(...)`: exactly what the engine calls today, "nothing reimplemented"; imports the engine inside the method; raises `NotImplementedError` where the engine does not serve -> bench `baseline_unbound` | `aklr/plugins/aiter/README.md:244-258` |
| `api.py` | `@api(<CONTRACT>) def op(...): ...` and, for a plugin, the `@sglang_route(...)` | `docs/sglang_plugin_tutorial.md:63-90` |
| `impls/<language>/<scenario name>/<uuid16>.json` | schema: contract narrowed to one scenario + `workloads` + `kernel` | `aklr/plugins/aiter/README.md:125-212` |
| `tests/plugins/sglang/cases.py` | a small Point in `SMALL_POINTS` (feeds the shared tests); no unit test for kernel/reference/baseline | `docs/sglang_plugin_tutorial.md:92-108` |

Placement:
- An op that one aiter call covers: `aklr/plugins/aiter/provider/<op>/` + `selector.py` (`@selector("<aiter op>")`),
  reached only through aiter's plugin interface `aiter.plugin` ([code] `aklr/plugins/README.md:44-52`).
- An op that replaces an SGLang function: `aklr/plugins/sglang/{models,layers}/<pkg>/`, package name = `op_type`,
  unique across `aklr/plugins` ([code] `aklr/plugins/README.md:22-29,71`).
- Monokernel spec: `aklr/plugins/sglang/monokernels/<model>/spec.py`, releases in `SPECS`
  ([code] `aklr/plugins/README.md:73-100`, `aklr/plugins/sglang/monokernels/__init__.py:26-34`).

### 1.1 Schema JSON (kernel file)

- Exactly `OpContract.schema_text` output: key order, 2-space indent, final newline; keys `schema_version` (5),
  `name`, `contract_id`, `description`, `op_type`, `axes`, `attrs`, `inputs`, `outputs`, `workloads`,
  `layout_variants`, `compare` (`determinism`), `kernel` ([code] `aklr/plugins/aiter/README.md:159-180`).
- Only `kernel.sources`, `kernel.requires`, `kernel.author` are hand-written; everything else is derived and checked
  by `export check` ([code] `:180-183`). `kernel.targets` = `{arch: gfx950, hardware: MI355X}`
  (per aklr_report.md:265-267).
- File name = 16 hex of `sha256(sorted_key_json([name, authored_parts]))`; `export check` names the expected path
  ([code] `:127-129`).
- `accuracy`, `speedup`, `microseconds` in workloads: only CI writes them; a hand-written or stale one is
  `perf_edited` ([code] `:148-150`, `docs/ops_tutorial.md:216-218`).
- Kernel ABI: entry `kernel.py::run(*, <kernel_call_keys>) -> None` writing preallocated outputs; languages
  flydsl/hip/hsaco/triton; audit SA0-SA5 (no cross-call state, read-only inputs untouched, no sync/`.item()`/env
  reads in launch code, signature+docstring, imports only `aklr.core.jit` of aklr) ([code]
  `aklr/plugins/aiter/README.md:262-431`; summary in aklr_report.md:265-271).

### 1.2 Workload list (which Points are served)

- Generate it, do not hand-write: run the model with `AKLR_EXPORT=1 AKLR_EXPORT_DIR=<abs path outside checkout>`,
  then `python -m aklr export --to <outside>`; it writes one kernel-less schema per scenario listing every called
  Point no committed file serves ([code] `aklr/plugins/aiter/README.md:131-157`). Decode shows its CUDA graph
  capture sizes (a replay is not counted) ([code] `:135-137`).
- Dispatch serves exact Points only (except `any_size` axes); a Point not listed falls back `no_workload`
  ([code] `docs/ops_tutorial.md:221-233`; aklr_report.md:16-22,106-108). Ranged "open top" = open PR #430 [gh]
  (OPEN, updated 2026-12-04) / RFC #406 (OPEN) [gh].
- Contract PRs must state where workloads came from: "the model, its serving config, the AKLR_EXPORT run"
  ([code] `.github/pull_request_template.md:36-37`).

---

## 2. Step-by-step recipe

A. New kernel for an existing scenario/contract (lowest bar; no e2e required):
1. Find/produce the kernel-less schema (from `aklr export`, or an existing definition such as open #286).
2. Optional KernelForge path: `python harness/scripts/forge_task prepare --schema-file <file> --run-dir $RUN`
   -> `$RUN/forge_loop.sh ...` -> `forge-ablate/finalize`, `driver.py --stress` PASS -> `forge_task publish $RUN`
   ([code] `harness/scripts/forge_task/README.md:110-130`). `find()` by name searches
   `aklr/plugins/aiter/provider/*/impls/*/<name>/*.json` only ([code] `harness/scripts/forge_task/schema.py:54-68`);
   `load()` accepts any `.../impls/<language>/<name>/<uuid>.json` (`:71-76`), so an SGLang-plugin schema
   via `--schema-file` may load; whether `publish` writes back to an `aklr/plugins/sglang/...` path is UNVERIFIED
   (README `:120` says it writes "into `aklr/plugins/aiter/`").
3. Fill `kernel.sources`, copy into `impls/`, rename to the uuid `python -m aklr export check` names.
4. `python -m aklr validate --base origin/main --validators audit,bench <schema paths>` on MI355X, with the
   `stack.json` aiter `a6c759b1` installed over the image (`AITER_USE_SYSTEM_TRITON=1 pip install "amd-aiter @
   git+https://github.com/ROCm/aiter.git@<commit>"`) ([code] `CONTRIBUTING.md:36-44`). Without `--base` a new kernel
   is held to Retain 0.99 not Entry 1.05 and can pass locally yet fail CI ([code] `harness/skills/open-pr/SKILL.md:32-35`).
   #436 (merged, in F) admits a kernel the base already holds down to "Soft Entry" 1.03 [gh title].
5. PR: kernel-only (do not mix with code, else it waits for code review/CI) ([code]
   `harness/skills/open-pr/SKILL.md:24-26`, template `:9-10`).

B. New op + new SGLang route (our case for any DSv4.1 decode path not already routed):
1. Package (section 1) + route `@sglang_route("<sglang target>", versions=(...))` with the target's exact
   parameters; route returns exactly what the target returns, does the steps the op does not cover, returns a
   `FallbackReason` for unsupported setups, imports sglang only inside functions ([code] `aklr/plugins/README.md:63-71`).
2. Constraints checked by `tests/plugins/sglang/test_hook.py` (runs in CI's SGLang image):
   - one route per target ([code] `test_hook.py:31-33`), so a 1.0 variant of an existing target must extend that
     route's `versions`, not add a second route;
   - every route must match the installed (CI) SGLang unless ALL its versions are exact dev releases
     ("model image only") ([code] `test_hook.py:43-57`);
   - parameters equal the target's, checked only where the route's versions admit the installed SGLang
     ([code] `test_hook.py:72-75`).
3. Small Point in `tests/plugins/sglang/cases.py`; `test_*` only for route logic (test-first for `aklr/` code:
   [code] `AGENTS.md` "Tests first"; no edits under `aklr/core/runtime/` without code-owner approval, `AGENTS.md`
   "Protected code").
4. Validate kernels (as A.4). In CI, `sglang-test` validates `--under aklr/plugins/sglang` in the SGLang image,
   timed against `baseline.py` ([code] `.github/workflows/ci.yaml:354-371`, gpu step `:300-312`).
5. Run the model with the plugin (`AKLR_SGLANG_PLUGIN=1`; log line `aklr hooks N sglang functions on sglang <v>`),
   check `AKLR_TRACE=all` for `result=served` ([code] `docs/sglang_plugin_tutorial.md:130-141`,
   `aklr/plugins/README.md:150-166`).
6. E2E A/B: same server, `AKLR_DISABLE=<this PR's contract ids>` vs on, >= 2% on a named workload; report setup,
   both numbers, gain, server + client commands ([code] `docs/acceptance_criteria.md:39-46`). Before the bot
   measurement commit, new schemas are `not_measured`; #469 ran its "on" arm with the measurements its own
   validation wrote back [gh #469 body "This PR: ... measurements as the validation above writes them back"];
   mechanisms: `AKLR_MEASURED_DIR` (override with a validate run's measured schemas) or `AKLR_MIN_SPEEDUP=0`
   ([code] `aklr/core/platform/env.py:29,33,41`; aklr_report.md:162-165).
7. PR with template; label `ci:gpu` (SaFE) or `ci:gpu-direct`; check `gh pr checks` ([code]
   `CONTRIBUTING.md:46-62`, `harness/skills/open-pr/SKILL.md:53-57`).

---

## 3. PR template and review

Template sections ([code] `.github/pull_request_template.md:12-114`): **Why** (always) / **Scope** / Tradeoffs
(optional) / **Verification**: `Environment` (head, GPU, image, ROCm/FlyDSL/Triton/AITER) + `Gate overrides`
(any `AKLR_*`/`AITER_*` that loosens a check), subsections `Contracts` (`aklr export check` output + workload
provenance), `Declarations` (one row per new/changed reference/baseline: what it states, what it calls, upstream @
commit), `Kernels` (contract / baseline / measured n/n / accuracy n/n (bound) / speedup min-max + validation log),
`End to end` (model/config, workload, metric, ops off, ops on, gain + commands), `Code` (tests + CI run; for
`aklr/core`: schema/measurement version change, kernels whose result changed) / **Not run** / **Risk** (Affects,
If wrong, Undo: `AKLR_DISABLE=<id>` or revert). Title: Conventional Commits `type(scope): subject`
([code] `harness/skills/open-pr/SKILL.md:53`).

Worked example of a DSv4.1 route+kernel PR that merged: #469 (limou102, merged 2026-12-04, label `ci:gpu`) [gh]:
33 files (contract/reference/baseline/api/impls JSON per op, `tests/plugins/sglang/cases.py`, `test_hook.py`,
`VENDORED.md`); Declarations table citing "SGLang 0.5.23 @ 297e54fd"; Kernels table + full per-workload log;
End-to-end table at c1/2/8/16/48 with AKLR off / main / this PR ops off / this PR, both throughput and P90
interactivity, gains +0.5..+3.2%, explicitly noting c2/c8 within noise; image
`lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45e...`. Reviews: limou102 COMMENTED, zhenhuang12 APPROVED.
#429 (DSv4.1 TP4 ops+routes, merged 12-01, `ci:gpu`): 25 code files + 8 schema JSONs, approved by zhenhuang12 [gh].

Review / merge rules:
- Repo ruleset `main`: 1 approving review, `require_code_owner_review: false`, no force-push/deletion
  [gh `gh api repos/AMD-AGI/AKLR/rulesets/26335520`]; required status check `code-lint`
  [gh ruleset 26836370]. GPU jobs are not a required status check per ruleset, but the template and open-pr
  skill require a green `aiter-test`/`sglang-test`/`vllm-test` run for code PRs ([code] template `:96-98`).
- CODEOWNERS: `*` and every `reference.py`/`baseline.py` -> @xiaobochen-amd @jiejingzhangamd @zhenhuang12
  @irvineoy @kyle-256 @RuibinCheung ([code] `.github/CODEOWNERS:1-6`); a code owner reads Declarations against
  upstream ([code] template `:44-49`).
- Reviewer skill verdicts PASS / CHANGES REQUIRED / BLOCKED; missing e2e for a new route = CHANGES REQUIRED;
  checks reward hacking, benchmark-only reachability, shape overfitting ([code]
  `harness/skills/review-kernel-pr/SKILL.md:20-49`); gates 1-3 ([code] `harness/gates.md:6-30`); bad cases:
  contract changed to fit kernel, slow fallback inside kernel, kernel calling reference/baseline ([code]
  `harness/skills/bad-cases/SKILL.md:15-19`).
- Knowledge patch (KernelForge runs) goes into the same PR, reviewed per the book's CONTRIBUTING ([code]
  `harness/scripts/forge_task/README.md:123-128`, `harness/skills/kernel-optimization-book/CONTRIBUTING.md`).
- Our `gh` identity `dorado269` has `pull` only on AMD-AGI/AKLR (`push:false, triage:false`) [gh
  `gh api repos/AMD-AGI/AKLR --jq .permissions`]: a PR must come from a fork, and the `ci:gpu` label must be added
  by someone with triage+ (UNVERIFIED that label adding needs triage here; GitHub default is triage).

CI ([code] `.github/workflows/ci.yaml`): `code-lint` (pre-commit, `aklr export check`, audit gate `:162-195`);
GPU jobs only with `ci:gpu` / `ci:gpu-direct` (`:59-110`): `aiter-test` (aiter image + stack aiter, validates
`aklr/plugins/aiter`, `:199-312`), `sglang-test` (SGLang image as shipped, `tests/plugins/sglang` + validate
`aklr/plugins/sglang`, `:354-371`), `vllm-test` (`:384-400`). Schema-only PRs under `aklr/plugins/aiter` bench
only the affected contracts' small points (`CONTRIBUTING.md:91-96`). Main push -> bot PR `aklr-perf/main`
writes measurements (`ci.yaml:499-...`). E2E perf CI (`e2e-perf-ci.yaml`) only via `ci:e2e-perf-mi355x` from an
allowlisted reviewer (`:4-6,46-53`); its DSv4.1 SGLang group is `dsv41flash-fp4-tp4` = 0.5.23 cookbook TP4,
`--ep-size 1`, c1/2/8/16/48 [gh `benchmarks/perf/e2e_perf/e2e.yaml:74-87`, recipe
`recipes/DeepSeek/mi355x/sglang/serving.dsv41flash-fp4-tp4.json:63`].

---

## 4. Version gate mechanics (verified)

- `@sglang_route(target, versions=...)`: exact release or PEP 440 range; the installed version is
  `Version(version("sglang")).public` (local label dropped); match uses `prereleases=True`
  ([code] `aklr/plugins/sglang/hook.py:41-81`). Outside the policy the route is not hooked and the log says
  "not <targets>, outside their version policy" (`:92-115`).
- Our image reports `sglang 1.0.0.dev20261201+g5d521f0d2a` -> public `1.0.0.dev20261201` [run]
  (`aklr_e2e/RESULT.md:39`, "aklr hooks 5 sglang functions on sglang 1.0.0.dev20261201").
- Local check with `packaging` (this session): `1.0.0.dev20261201` matches `==1.0.0.dev20261201`,
  `>=0.5.23.dev20261120`, `>=1.0.0.dev20261201`, `~=1.0.0.dev0`; does NOT match `==0.5.23` or `==1.0.0`; it is a
  devrelease (so `test_hook.py:43-46` treats a route declared only for it as "model image only").
- Declarations on C/F/GH main: DSv4/DSv4.1 routes `versions=("0.5.23",)`: `dsv4_compression_metadata/api.py:31-32`,
  `moe_topk/dsv4_moe_experts_route.py:139`, `moe_topk/api.py:34` (router), `moe_topk/dsv4_sort_quant_route.py:177-179`,
  `sparse_mla/dsv4_decode_route.py:61`, `models/deepseek_v4_hc_boundary/api.py:51`, `models/deepseek_v4_wo_a/api.py:17-18`,
  `speculative/dspark_verify_logits.py:43`, `speculative/dspark_step_logits.py:39`; monokernel `SPECS`
  `DeepseekV4ForCausalLM{,DSpark}: ("0.5.23",)` (`monokernels/__init__.py:29-30`). Same on GH main 12-04 [gh].
  Range-declared (admit 1.0 nightly): `layers/sparse_mla/api.py:33`, `models/deepseek_v2/api.py:57` (C);
  plus `aiter_capture.py:26` (F, #382). Our 12-02 run: 3 DSv4 routes admitted only via a local overlay
  (`AKLR_SGLANG_ADMIT_TARGETS`, `aklr_e2e/aklr_admit_targets.patch`) [run].
- Policy text: "Only official SGLang releases are supported, and the development build a model's image ships
  (Kimi-K3.1-Pro's `0.5.24.dev809`): a route declared only for such builds is tested on that image, not on CI's
  release." Upgrade = run `test_hook.py`/`test_monokernels.py` on the new release, adapt, run the model, add the
  release to `versions`/`SPECS` ([code] `aklr/plugins/README.md:168-172`).
- Precedents for a non-CI SGLang build:
  - `0.5.24.dev809` (Kimi): `models/forward_mla_rocm/api.py:24` baseline is plain `torch.bmm`
    (`baseline.py:1-24`); `layers/kda_backend_hip/baseline.py:1-6` vendors the 0.5.24.dev809 kernel source
    (`_kda_verify_gfx950.hip`, "so a sglang without it (CI's release) runs the baseline too"). I.e. the baseline
    must be bindable inside CI's 0.5.23 image.
  - Muse Spark on SGLang `1.0.0` (#221) was reverted by #464 (merged): "every `sglang-test` on main fails on two
    `baseline_unbound` findings ... nothing in the image can stand in as the baseline"; "The op can return once CI
    has an image with a baseline for it." [gh #464 body]. `baseline_unbound` = `Fault.SCHEMA, Outcome.NOT_MEASURED`
    ([code] `aklr/core/validation/validators/report/_finding.py:57`).
  - No open/merged PR or issue found for "sglang 1.0" / "1.0.0" / "v1.0.0" other than #464 [gh search].

---

## 5. Blockers for our target (SGLang 1.0 nightly 5d521f0d2a, aiter 581579ab, PD D = TP4 DPA4 EP4 DSPARK 5)

| # | Blocker | Evidence | What would lift it |
|---|---|---|---|
| B1 | CI only knows SGLang 0.5.23 (`stack.json` sglang/aiter images); routes for `1.0.0.dev20261201` are "model image only": CI does not hook or param-check them, so evidence = our own run on our image | [code] `stack.json:2-4`, `aklr/plugins/README.md:168`, `test_hook.py:43-75`; [gh] stack.json on main 12-04 unchanged | maintainers accepting our image as "a model's image" (UNVERIFIED that they would; the DSv4.1 SGLang e2e recipe is 0.5.23, [gh] recipe `:63`), or a stack.json move to 1.0 (no PR found) |
| B2 | Baseline must bind in the 0.5.23 CI image; a `baseline.py` calling 1.0-only SGLang code fails `baseline_unbound` (Muse Spark revert) | [gh] #464; [code] `aklr/plugins/aiter/README.md:251-252` | restate baseline in torch/aiter@a6c759b1, or vendor the 1.0 kernel source (kda_backend_hip pattern) |
| B3 | One route per target: extending a DSv4 route to 1.0 means adding the version to the existing 0.5.23 route, which is "handles more cases" -> >= 2% e2e required | [code] `test_hook.py:31-33`, `docs/acceptance_criteria.md:34-35` | e2e A/B on our stack |
| B4 | 1.0 call sites differ for most DSv4 routes: wo_a falls back `out_of_contract` (1.0 call form; only n_groups4 schema, DPA uses 8 groups); router route ignores 1.0 `sqrtsoftplus_log1p`/packed ids; sparse decode route needs the V4 584-B fp8 pool, 1.0 uses `KVLayout.V41`/`compact_attention_hip`, split tables 16/32 heads only (DPA = 64); DSpark step-logits target `_build_megakernel_steps` removed in 1.0 | [run] `aklr_e2e/RESULT.md:46-47,56-62` | new routes on 1.0's targets (new ops), each with its own e2e |
| B5 | MoE routes decline EP (`expert_mask` set) and D is EP4 | [code] `layers/moe_topk/dsv4_moe_experts_route.py:12-15,100-136`; [run] RESULT.md:58-59 | EP-aware route; `fused_moe` contract already has `has_expert_mask`/`global_experts` (`aiter/provider/fused_moe/contract.py:87,118,141-145`) |
| B6 | aiter-provider ops (fused_moe, gemm, MLA, `fp8_paged_mqa_logits`, mhc_*) need `aiter.plugin`; aiter 581579ab lacks it (249 commits behind a6c759b1); `AKLR_AITER_PLUGIN=capture` (#382) also needs it | [gh] aklr_report.md:29-34; [run] RESULT.md:63-64; [code] F `aklr/core/platform/env.py:96-101` | newer aiter in the image (UNVERIFIED which image ships it) |
| B7 | DSv4 sparse FlashMLA schemas have no selector/route | [code] `aiter/provider/mla/contract.py:114-116` | new route/selector (code PR + e2e) |
| B8 | DSv4.1 monokernel: `0.5.23` only, TP-only, <= 48 rows, MoRI PD decode | [code] `monokernels/__init__.py:29-30`; aklr_report.md:226-230 | out of scope for DPA4 EP4 (inferred, UNVERIFIED against MonoSpec checks) |
| B9 | Exact-Point dispatch: medium-concurrency bins need every graph-padded row count listed (rows = graph bs x 6) | [code] `docs/ops_tutorial.md:221-233`; [run] RESULT.md:41-45 (hc_boundary served only at listed rows) | list Points from an `AKLR_EXPORT` run of our D; #430 open-top (OPEN) |
| B10 | FlyDSL version split: CI baseline aiter a6c759b1 needs FlyDSL 0.5 (#271); forge docs pin 0.3.2; #469 ran FlyDSL 0.4.0 | aklr_report.md:313-316; [gh] #469 Environment | per image; UNVERIFIED which FlyDSL our image ships |
| B11 | No push/triage on AKLR for our gh account; `ci:gpu` must be added by a maintainer | [gh] permissions | a maintainer / colleague with triage |

What is NOT blocked (kernel-only path): a kernel for an existing SGLang-plugin contract whose route already
fires on our D under an overlay (compression_metadata, hc_boundary, hc_boundary_post [run] RESULT.md:41-45)
needs only the kernel table and CI validation, which runs on the 0.5.23 image against the 0.5.23 baseline
([code] `docs/acceptance_criteria.md:36`). Whether such a kernel helps on 1.0 still needs the route admitted on 1.0
(B1/B3) - on upstream main it would not be hooked on our image.

---

## 6. Minimal feasible submission shapes (for planning; each is a reading of the rules above, not a test)

1. Kernel-only PR into an existing DSv4.1 contract at our D Points (hc_boundary/_post, compression_metadata,
   `fused_moe` 385/top7 at EP4 `has_expert_mask` scenario, `fp8_paged_mqa_logits`): evidence = validate table on
   MI355X with stack aiter; no e2e. Serves on 0.5.23 images; on our 1.0 nightly only with B1/B3 (route admission)
   and, for provider ops, B6.
2. Route-version PR: add `"1.0.0.dev20261201"` (or a range) to the DSv4 routes whose 1.0 call site is unchanged
   (the 3 we overlaid), with `test_hook.py` passing in CI (routes still match 0.5.23) and an e2e A/B >= 2% on our
   PD AgentX workload with `AKLR_DISABLE` off/on. Our 12-02 A/B was -0.3% TPOT p50, single run, no replicate
   [run] RESULT.md:9,20 - below the bar as measured.
3. New op + 1.0-only route: baseline vendored or restated (B2), versions only dev builds (model image only),
   Declarations row citing sglang `5d521f0d2a`, e2e on our image. Acceptance of a nightly-only route by
   maintainers is UNVERIFIED (B1).

Open questions (not checked): whether `forge_task publish` writes to `aklr/plugins/sglang/...` paths; whether
maintainers will take a route declared only for `1.0.0.dev20261201`; FlyDSL/Triton versions in our image; any
plan to move `stack.json` to SGLang 1.0 (ask code owners, e.g. via an issue).

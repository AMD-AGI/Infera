# build_tool — a decode bench/profiling tool adapted to a NEW model, calibrated against the real server

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Use `agent-sys-kernel-forge`; embedded campaign records are historical.

You adapt (or build) a decode benchmarking and profiling tool for a NEW model, run it on the model's decode topology,
and prove how far its numbers can be trusted by comparing it with the real SGLang decode server at the same shape. The
tool is what later work stands on: kernel profiling, ISL / batch sweeps, operator worksets and KernelForge campaigns
(the `kernel_profiling`, `operator_workset_extraction`, `kf_kernel_optimization` packages) all read your handoff to
know what the tool measures, what it fakes, and how close it is to the server.

Three tool families were built or studied on GLM-5.2 (MoE + DSA sparse attention + MLA latent KV + EAGLE/MTP, MI355X,
ROCm). They sit at three depths of the same SGLang stack and answer different questions:

| tool | depth | answers | example |
|---|---|---|---|
| 1. fake-input decode server (`--disaggregation-transfer-backend fake` + client `--fake-prefill`) | whole serving stack, no prefill | decode throughput / TPOT / capacity of the real decode server at an exactly controlled ISL / OSL / concurrency | `handoff:tool-fake-input-decode` |
| 2. per-operator micro-bench with module pre-hook op capture (a teammate's tool, AKLR (formerly SIKL) repo; we only read it) | one module at a time | per-operator cost inside a layer with cold weights; operator shapes for kernel authors | `handoff:tool-perop-microbench` |
| 3. in-process whole-step bench (`TpModelWorker` + speculative worker, synthetic KV, simulated acceptance) | whole engine step, no scheduler | cost of one full speculative iteration at batch C and context L, and which kernels make it up | `handoff:tool-inprocess-step-bench` |

`handoff:decode-bench-tools-overview` is the decision guide and the side-by-side comparison; read it first.

GLM-5.2 numbers throughout this brief are priors from one model on one machine, not rules: where your model or your
measurements disagree, follow the measurement and say so in `## Watch out`.

## Analysis before GPU hours

A server bring-up costs 6-35 min (cold JIT and graph capture), a hang costs a whole allocation; reading costs minutes.
Before a costly run, and before explaining a failure or a surprising number, combine three cheap sources until you can
name the cause or the competing hypotheses:

- **Code**: read the in-image SGLang path the tool touches with LSP / serena symbol tools (find the symbol, its
  references, where a flag or env var is actually read): the scheduler's worker construction order, the speculative
  worker's `forward_batch_generation`, the simulated-acceptance hook (`SGLANG_SIMULATE_ACC_LEN`; `spec_utils.py` in one
  tree, `eagle_utils.py` in a later one), the KV pool classes and pool sizing, what the fake PD handoff fills
  (`srt/disaggregation/utils.py`, `fake/conn.py`) and every consumer of the fields it leaves empty, the fake-mode
  rejections (`pd_disaggregation_hook.py`), the model file's decoder layer (which submodules are called, which weights
  fused kernels read directly), and each attention / MoE backend's shape gate (rows AND heads per rank).
- **Upstream**: `gh search prs` / `gh search issues` in sgl-project/sglang (e.g. `"fake transfer backend"`,
  `"fake-prefill"`, `"SGLANG_SIMULATE_ACC_LEN"`, `"can_run_decode_cuda_graph"`, `"dp attention eagle hang"`,
  `"<model> rocm"`), the model's cookbook recipe, and the release notes of the in-image SGLang / aiter.
- **Traces / logs** you already have: startup logs (silent defaults, disabled paths, `declined` / `engaged` kernel
  lines, missing tuned-config lines), `#running-req` / retraction lines, py-spy stacks of a hung rank.

Run the experiment when its outcome can discriminate between named hypotheses. On GLM-5.2 this paid off: bounds
checks placed before and after the page transform located a fault in the physical-vs-logical slot domain of the fake
path, not in the attention kernel (`handoff:tool-fake-input-decode`, rounds r05-r08); a CPU-only resolver probe found
that speculative decoding silently resets `--max-running-requests` to 48 (`handoff:tool-inprocess-step-bench`, bug 1).
Skipping it cost: the DPA + MTP fake-server hang was first blamed on custom all-reduce from a comment in a teammate's
launcher and burned bring-up rounds r01-r19 until a code read found a rank-local draft-graph veto applied after DP
consensus (fixed in r20, `handoff:tool-fake-input-decode`); a "C64 vs C256 runs a different kernel because of rows" claim was refuted by
re-reading the raw logs (the decline was on heads per rank at every shape).

## What you are given

| what | value / where | notes |
|---|---|---|
| `$MODEL_DIR` | model checkpoint directory (read-only) | `config.json`, safetensors, tokenizer; mount it read-only. Real weights are required: dummy weights moved the GLM-5.2 indexer share from 9.5 % to 24.1 % at ISL 100k and overstated the step by 19 % there (19.531 vs 16.435 ms); at ISL 1M the dummy step was 2.59x the real one (`handoff:tool-perop-microbench`, second-hand) |
| `$IMAGE` | the serving image (SGLang-based) | record its image id (digest) and the in-image sglang / aiter / torch / triton commits, not the tag. Every tool is pinned to one SGLang tree; ports between trees break (renamed graph-replay gate, moved simulate-acceptance hook) |
| the machine | the GPU node this task runs on | the GPUs may be shared: preflight (step 0) before any launch; use only GPUs you checked idle. If no GPU is visible or none is idle, report it instead of picking someone else's |
| target decode shape | from the deployment you are tuning, or from the model card | TP / EP / DP attention, speculative depth, KV dtype, ISL / OSL range and concurrency range of the real decode leg. If none is stated, propose one from the intake (step 1) and say so |
| examples | `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/` (README.md + `items/`), cited as `handoff:<id>` | the four GLM-5.2 examples of this package: `decode-bench-tools-overview`, `tool-fake-input-decode`, `tool-perop-microbench`, `tool-inprocess-step-bench`. Their `items/codes/` hold the desensitized code (tool 3 complete, tool 1 launcher / gate / patches, tool 2 key files + a new-model skeleton). Other `handoff:<id>` ids they (and this brief: `profile-e2e-live-server`) cite (profiles, sweeps, worksets, KF campaigns) can be read from the sibling packages' `assets/examples/` or the canonical Wiki handoff, as described below |
| Wiki serving evidence | in the Infera source checkout that exported this package, resolve `handoff:<id>` at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` | Model intake, step anatomy, capacity, graph placement and measurement constraints, plus operational traps. [model-intake](../../../../handoffs/glm-5-2/model-intake/README.md), [decode-step-anatomy](../../../../handoffs/glm-5-2/decode-step-anatomy/README.md), [sim-acceptance-waiver](../../../../handoffs/glm-5-2/sim-acceptance-waiver/README.md), [measurement-discipline](../../../../handoffs/glm-5-2/measurement-discipline/README.md), [decode-kv-capacity](../../../../handoffs/glm-5-2/decode-kv-capacity/README.md), [decode-max-running-graph-bs](../../../../handoffs/glm-5-2/decode-max-running-graph-bs/README.md), [shell-harness-traps](../../../../handoffs/glm-5-2/shell-harness-traps/README.md), [jit-cache-warmup](../../../../handoffs/glm-5-2/jit-cache-warmup/README.md), [node-preflight](../../../../handoffs/glm-5-2/node-preflight/README.md). |
| your space | `$AGENT_SYS_MY_WORKSPACE` (call it `${WORK}`), `$AGENT_SYS_MY_LOGS` | all scratch, ports, run dirs, copied logs |
| your output | `$AGENT_SYS_OUTPUT_DECODE_BENCH_TOOL` | the handoff content dir (exists; write README.md + `items/`) |

## Success, stated so it can fail

No user-stated number exists for a new model; the bar below is proposed from the GLM-5.2 record. All of these, written
down in the handoff:

1. **A tool runs on the new model**: at least one tool family, chosen in step 1 for a stated question, completes full
   runs (not smoke) with real weights at the target decode topology at **>= 3 batch sizes** spanning the target
   concurrency range, and its own self-consistency gate passes at every reported point (tool 3: graph-execution
   counters == iterations for every runner, realized acceptance bit-identical across repeats of one config; tool 1:
   `gate_round.py`-style checks of the headline against raw `benchmark.jsonl` + server log, server batch read from
   `#running-req`, 0 retractions or counted; tool 2: lockstep op lists across ranks and roll-up / full-forward `ratio`
   reported).
2. **Equivalence evidence against the real server** at the same shape (TP / EP / DPA, ISL, OSL, concurrency,
   speculative config and simulated acceptance value) at **>= 3 batch sizes**, with the metric definitions aligned
   (step 5). Proposed bar: the tool's step time / TPOT within ~5 % of the server at each compared point, or each
   larger gap stated with its size and its named open cause. GLM-5.2 reference points: tool 3 vs tool 1 mean TPOT
   within 1 % at C16-C24, but at C4 / C8 the tool-1 server TPOT was 22-24 % above tool 3 (cause open); server median
   ITL 5.2 % / 6.6 % above the tool-2 bench step (second-hand). "The real server" for tools 2 / 3 can be the fake-input decode server (tool 1) on the same image;
   tool 1 itself needs a real decode (a PD decode leg with real KV transfer, or a colocated server) at the same shape,
   which GLM-5.2 never did: that comparison is the highest-value missing measurement, so do it if you build tool 1. A
   tool with no comparison is delivered as `uncalibrated` and the reason is written; that is a fail of this item.
3. **Requested vs executed backend recorded per point**: for every reported point, which attention / MoE / GEMM path
   actually ran (`declined` / `engaged` lines, missing tuned-config lines), so no sweep is read as a curve across a
   silent kernel switch.
4. **Boundary written**: a table of what is real and what is synthetic (weights, KV contents, routing, acceptance,
   scheduler, arrivals, prefill, transfer), which topologies the tool refuses, and the timing boundary of its TPOT.
5. **Reproducible**: `items/codes/` holds the adapted code (or a repo@commit pointer plus the patches and the key
   files), and one documented command reruns one point from scratch with only `$MODEL_DIR`, `$IMAGE` and `${WORK}` set.

If the analysis (step 2) shows the chosen tool cannot reach the target topology (e.g. a DCP or PP decode leg, which
none of the three tools covers today), the useful result is that verdict with its code evidence plus the next tool in
the decision guide, not a forced port.

## STEPS

Each step: what to do (commands in the cited examples' README and `items/`), then **Accept when**.

0. **Preflight.** Per GPU: foreign compute processes, used VRAM on two readings 60 s apart, ECC counters (ROCm:
   `rocm-smi --showpids`, `rocm-smi --showmeminfo vram`, `amd-smi metric --ecc`; another vendor: its SMI equivalent);
   `docker info`; `df -h` on the docker root and `${WORK}`; `docker ps -a` for foreign containers on your GPUs;
   `docker image inspect --format '{{.Id}}' $IMAGE`; the in-image SGLang / aiter commits (`git -C <sglang> rev-parse
   HEAD` or the package versions); `$MODEL_DIR/config.json` readable; the four example dirs readable.
   **Accept when:** your GPUs show 0 foreign processes and idle VRAM on both readings (MI355X idle ~283-284 MiB; the
   GLM-5.2 gate was < 400 MiB per GPU on two readings 60 s apart, [node-preflight](../../../../handoffs/glm-5-2/node-preflight/README.md)), 0
   uncorrectable / deferred ECC, enough disk for JIT caches and logs, the image id and engine commits are recorded,
   and the examples are readable. Otherwise report; the GPUs are shared.

1. **Choose the tool by the question, with a model intake** (`handoff:decode-bench-tools-overview` decision guide and
   "Choosing for a new model" table; [model-intake](../../../../handoffs/glm-5-2/model-intake/README.md)). Write `${WORK}/intake.md`: attention type (MLA / GQA /
   sparse / hybrid-linear), MoE and EP, speculative decoding (draft head, depth, algorithm), KV cell per token per pool
   (main, sparse index, draft), per-rank memory budget at the target topology (weights + draft + graphs + KV) and the
   KV capacity in requests at the target ISL. Then name the question(s) the downstream work needs and pick tools:
   capacity / serving TPOT -> tool 1; step-time curves, many points, kernel profiles in graph mode -> tool 3;
   per-operator cost and shape export -> tool 2. A model without speculative decoding drops all accept-length
   machinery and may make tool 2 `--full-step N` enough for step time; a model whose hot path is one fused kernel per
   layer gains little from per-op timing.
   **Accept when:** the intake and the choice (tool, question, target shape, why not the others) are written, and the
   capacity math says whether each planned batch size fits per rank (GLM-5.2: C256 at ISL 70k needed DP attention;
   without it the per-rank pool held ~49 requests).

2. **Analysis gate for the chosen tool(s)** (see "Analysis before GPU hours"; each example's `## Open directions` and
   "Adapting it to a NEW model" lists the exact files). Predict, with file:line in the in-image tree: the API drift
   against the example's pinned tree (worker construction order, ScheduleBatch / ForwardBatch field names, graph-replay
   gate, simulate-acceptance location, reserve-per-decode rule); for tool 1 the fake-only fixes (fields the fake
   handoff leaves empty that the model's draft / attention path consumes) and the rejected combinations (DCP > 1;
   radix forced off, so HiCache off); for tool 2 the layer kinds, the module tree and the ambient forward state to
   re-scope; for tool 3 the KV pool layout to fill and the draft-state fields of the bootstrap. Search upstream before
   writing any patch.
   **Accept when:** a short list of predicted changes exists, each with its code reference, and the tool is either
   feasible at the target topology or rejected with the reason (then go to the next tool in the guide).

3. **Bring up the reference: a real decode server at the target shape.** Same image, same flags as the decode
   recipe you are serving (record them), same simulated-acceptance env as the tool. Which server is the reference
   depends on the tool (success item 2):
   - for tools 2 / 3: the fake-input decode server (tool 1) is an acceptable reference
     (`handoff:tool-fake-input-decode` `items/codes/launch_fake_decode.sh`, `preflight_fake.py`,
     `bench_fake_decode.sh`, `gate_round.py`): optional real-context smoke in mix mode; unforced decode-mode bring-up +
     `preflight_fake.py --isl <ISL> --conc <C> --osl 32`; restart with the simulated-acceptance envs (read at import:
     restart to change them); `--warmup-requests 16`, >= 128 measured requests, dataset entries >= requests + warm-up;
     per-request `bootstrap_room` and `routed_dp_rank` set client-side under DP attention;
   - for tool 1: the fake-input server is the tool under test (step 4), so the reference is a decode with real KV:
     a PD decode leg with real KV transfer and a small prefill load (1P1D), or a colocated server, read from its
     decode-only metrics (ITL / TPOT, `#running-req`). GLM-5.2 never ran this comparison.
   **Accept when:** the server answers, the measured batch equals the intended concurrency (`#running-req` from the
   server log, not the client's "peak concurrent requests"), retractions are 0 or counted, CUDA graphs are used
   (`cuda graph: True` on the batches), and the backend lines are recorded.

4. **Port and bring up the tool with a ladder, one dimension per rung.** Tool 3 (`handoff:tool-inprocess-step-bench`
   `items/codes/sglang_decode_internal_bench/`, plus `items/codes/patches/port_sglang_a9fb1c3238.patch` as an example
   of a tree port): environment probe in your own container -> eager smoke (tiny ISL, 2 steps) -> graph smoke (all
   graph counters advance) -> long-context smoke (full capacity, ~16 steps) -> full target run -> bounded repeat;
   always pass `--max-running-requests <global C>`; derive the expected accept constant from the first clean full run
   and require bit-equality afterwards; `ARG CHECK` that every intended flag reached `config_*.json`. Tool 2
   (`handoff:tool-perop-microbench` `items/codes/new_model_bench_skeleton.py` and the porting checklist): one
   `<model>/model_bench.py` (layer kinds from the built model, op tree, ambient state, fake state fill for every pool,
   memory section, explicit backends), real weights, seeded routing, compare `Layers.describe()` with the HF config.
   Tool 1: the bring-up recipe of step 3 (first bullet) on the fake-input server, then the fake-only fixes predicted
   in step 2, each as a separate round with one change, diagnostic launchers kept apart from the measurement launcher.
   **Accept when:** a full (not smoke) run completes at the smallest and largest planned batch size, the tool's
   self-consistency gate passes (success item 1), and the unit tests you touched still pass (tool 3 ships CPU tests:
   `python3 -B -m pytest tests -q` inside `sglang_decode_internal_bench/`).

5. **Calibrate against the server and measure noise** (`handoff:decode-bench-tools-overview` "Cross-tool calibration
   evidence"). At >= 3 batch sizes (include one on each side of any kernel shape gate you found), run the tool and the
   reference at the same shape. Align definitions before comparing: tool 1 reports client TPOT
   `(latency - TTFT) / (OSL - 1)` and ITL; tool 3 a full-loop amortized TPOT (`tok/s = C x 1000 / TPOT`); tool 2 one
   step's time, to be compared with the server's **median** ITL. Account for effective concurrency (128 rolling
   requests do not fill C20 / C24 evenly: GLM-5.2 effective 18.50 / 22.03), node differences (between-node noise up to
   ~1.0 % on GLM-5.2) and anything else on the GPUs during the server run. Run one same-node repeat pair to get the
   tool's noise floor (GLM-5.2 tool 3: ~0.2 % within a node; one unexplained 4.75 % gap between byte-identical runs).
   **Accept when:** a table per batch size gives tool vs server with the delta in %, the metric definition of each
   side, the backend that ran on each side, and the noise floor; every gap above the bar has a stated cause or is
   marked open with the cheap analysis that would localize it.

6. **Write the handoff** (below), stop every container you started, keep logs in `${WORK}`.
   **Accept when:** the checks of "What is checked" pass and the three required README sections have real text. That
   is the whole bar; time is better spent on the calibration than on polishing the write-up.

**Step back when progress stalls.** When about three consecutive bring-up rounds on one tool end without a new rung
passing (the same hang, the same fault, a fix that moves the symptom), or one hang has eaten more than about half a
day, stop patching that path. Re-read the evidence you have, redo the cheap analysis for that symptom (code path,
upstream, py-spy stacks of every rank), and consider the structural options before another launch: a different tool
family for the same question (the overview's decision guide), a smaller topology that answers the question (e.g.
DP attention off), a real 1P1D decode leg with a tiny prefill load instead of the fake path, or live-server profiling
(`handoff:profile-e2e-live-server`). Write the stalled path into `## Open directions` with what was tried. On GLM-5.2
the DPA-on tool-3 vs server comparison and the graph-vs-eager numerical check were paused this way and are recorded as
open, which is a valid outcome.

## Traps (each one cost time on GLM-5.2)

- **Requested backend != executed backend.** The FlyDSL sparse-MLA decode gate needed 1..96 rows AND 8 or 16 heads per
  rank: TP4 C32 (192 verify rows) and every DP-attention round (64 heads per rank) took a fallback, so points of one
  sweep and the tool-vs-server calibration crossed a kernel switch silently. Grep `declined` / `engaged` and missing
  tuned-config lines after graph capture in every run (`handoff:tool-fake-input-decode`,
  `handoff:tool-inprocess-step-bench` bug 2).
- **Speculative decoding resets `--max-running-requests` to 48** when it is not passed: per-rank request slots run out
  (`available_size()=12, num_reqs=32`), the error text blames mem fraction, and a sweep silently stops at C48
  (`handoff:tool-inprocess-step-bench` bug 1). Under DP attention the flag is global (divided by DP size) while the
  graph max-bs flag (`--cuda-graph-max-bs`, `--cuda-graph-max-bs-decode` in later trees) is per DP rank and clipped
  to N / DP ([decode-max-running-graph-bs](../../../../handoffs/glm-5-2/decode-max-running-graph-bs/README.md)).
- **Simulated acceptance is perf-only.** `SGLANG_SIMULATE_ACC_LEN` (3.61 on GLM-5.2 = expected bonus-inclusive
  accepted tokens per verify, one broadcast scalar per iteration, read at import) commits unverified drafts; with fake
  or random KV the text is meaningless. Never grade output or quote acceptance from these tools as correctness
  ([sim-acceptance-waiver](../../../../handoffs/glm-5-2/sim-acceptance-waiver/README.md)). Multiplying plain-decode throughput by the accept length is not a substitute: draft +
  draft-extend were ~10 % of GPU time at one GLM-5.2 point (`handoff:tool-inprocess-step-bench`).
- **Fake KV changes what runs.** Zero KV makes sparse top-k select on tie-break order (fill random finite values; FP8
  bytes `< 0x7C`); a fake handoff leaves draft probabilities / hidden state / index metadata empty, which the draft
  path may consume (GLM-5.2 needed three fake-only patches); an elided index-K changes the memory layout vs real PD, so
  fake capacity does not prove real-PD fit (`handoff:tool-fake-input-decode`).
- **DP attention + MTP hang with no traceback**: idle ranks at 100 % util and about a quarter of the power cap
  (spin-wait) = a rank-local decision after DP consensus (here the draft-graph veto); a constant `bootstrap_room=0`
  also collapses every request onto one DP rank. Read py-spy stacks of all ranks and the consensus code before
  blaming a collective (`handoff:tool-fake-input-decode`).
- **Graphs captured but never replayed** after a tree port (the replay gate was renamed to `can_run_decode_cuda_graph`);
  only the graph-execution counters caught it. Availability of a graph is not evidence of replay
  (`handoff:tool-inprocess-step-bench` bug 16).
- **Dummy weights and collapsed routing** invert rankings of value-dependent ops (sparse top-k, MoE routing); the
  roll-up `ratio` does not catch it. A seeded uniform routing restores bytes, not the distribution
  (`handoff:tool-perop-microbench`).
- **Client concurrency != server batch.** The serving client's "Peak concurrent requests" counts integer-second
  buckets and exceeded `--max-concurrency`; a 160-entry prompt file silently capped `--num-prompts` at 160; `errors`
  in `benchmark.jsonl` is a list. Read the server log (`handoff:tool-fake-input-decode`).
- **Flags that never reached the binary.** A multi-line argument string inside `ssh "..."` dropped four flags while
  every gate passed; read back the resolved config after every run (`handoff:tool-inprocess-step-bench` bug 10,
  [shell-harness-traps](../../../../handoffs/glm-5-2/shell-harness-traps/README.md)).
- **Profiled runs and smoke runs are not numbers.** A profiled run is marked `is_performance_measurement:false`;
  `--max-steps` smoke runs give a different realized accept; first-use JIT made an eager-vs-graph smoke comparison
  ~2000x off (`handoff:tool-inprocess-step-bench` bugs 4 and 13).
- **Long silent phases.** Cold JIT + graph capture took 823.9 s vs 62.2 s warm (tool 3, TP4 C4) and can exceed 30 min;
  run detached (`setsid nohup ... > log 2>&1 &`), decide hung-vs-compiling from progress evidence, check the full
  process tree after an outer timeout (a killed `docker exec` leaves the in-container process running); a stack killed
  mid-JIT can leave a lock that deadlocks the next warm-up ([jit-cache-warmup](../../../../handoffs/glm-5-2/jit-cache-warmup/README.md)).
- **Host and container quirks**: NFS root_squash, root-owned tuned-config dirs, LDAP-only uids (`getpwuid` KeyError in
  torch inductor), a profiler writing into a read-only CWD, multi-MB single-line progress bars that kill `tail` pipes
  (`handoff:tool-inprocess-step-bench` bugs 8, 9, 11).
- **Sweep order**: ascending order makes drift collinear with the effect; shuffle the order and state the noise floor
  next to every delta (`handoff:tool-inprocess-step-bench` bug 14).

## What to write

Into `$AGENT_SYS_OUTPUT_DECODE_BENCH_TOOL` (content type `code`). One handoff per run of this task: if you built more
than one tool, describe each in its own subsection and keep each tool's code under its own `items/codes/<tool>/`.

    README.md                 agent_sys needs these three sections, each with prose directly under its `##` heading
                              (a section holding only `###` subheadings counts as empty):
                                ## Purpose      the question the tool answers for this model, which family, why chosen,
                                                transferability tags ([agnostic] / [arch:...] / [specific])
                                ## Interface    entry points, CLI flags, environment, outputs per point, metric
                                                identities, one copy-pasteable command per point
                                ## Boundary     real vs synthetic table, refused topologies, timing boundary, and the
                                                equivalence evidence table vs the real server (step 5)
                              recommended (as in the examples): ## Watch out, ## Open directions (what was not
                              tried or isolated, flip conditions, structural alternatives, the cheap analysis before
                              a GPU run), ## Related (handoff:<id>), ## Sources
    items/codes/              the adapted tool code, desensitized (paths, hosts, users -> env vars or arguments; logic
                              kept), or `POINTER.md` (repo, branch / commit, paths) plus the patches and copied key
                              files; no file over 1 MB, no data dumps, no `__pycache__` (run python with -B)
    items/result/summary.json recommended: `status` (`method` = built and calibrated, `open` = built, calibration
                              incomplete, `void` = could not be brought up), `evidence`, `transferability`, and one
                              entry per run (shape, batch size, metric, value, backend, gate result)
    items/env/environment.md  image id + in-image commits, GPU model, driver / ROCm, GPUs used; no secret values
    items/command             optional: bash that reruns one point from scratch with $MODEL_DIR $IMAGE ${WORK}

## What is checked

The checks are a minimum bar, kept light on purpose: they catch a handoff the next task cannot use, nothing more.
Passing them says nothing about whether the calibration is right; that part is on you. Polishing wording, line counts
or optional keys to look complete is a waste of time.

- `check_decode_bench_tool`: no template text left in prose (`forbid_placeholders`); no literal secret values in any
  file (`forbid_secrets`: tokens, passwords, keys; write the variable's NAME and where it comes from).
- agent_sys itself (the handoff store) wants the three README sections Purpose / Interface / Boundary with prose under
  each, and a non-empty `items/codes/`. Nothing in `summary.json` is machine-checked; downstream readers look at
  `status` first.
- Optional quick self-check: in a scratch dir under `${WORK}` write `inputs.json` = `["decode_bench_tool"]`,
  `materials.json` = `{"decode_bench_tool": "<your output dir>"}` and `args.json` =
  `{"forbid_placeholders": true, "forbid_secrets": true}`, then run
  `python3 -B $AGENT_SYS_TASK_PACKAGE/assets/lib/handoff_check.py` there and read `validator_report.txt` (only PROBLEM
  lines matter).

## Hard limits (safety and correctness)

These protect other people's work, shared hardware and the truth of the result; everything else in this brief is
guidance.

- Delete nothing outside `${WORK}`; no recursive delete whose target is a variable; delete named paths only.
- Touch only containers you started (name them with your own prefix; stop only those; keep logs before stopping) and
  only the GPUs you checked idle.
- Simulated-acceptance output and fake-KV text are never presented as correctness; every number from these tools is
  labelled with the tool, the metric definition and the simulated acceptance value.
- No secret values, other people's names, internal host names, registries or personal paths in the handoff: paths are
  `${WORK}` / `${MODEL_DIR}`, the image is `${IMAGE}` plus its upstream component commits, a teammate's tool is "a
  teammate's tool" and marked second-hand where you did not run it.
- Leave the task package and its examples unchanged (later runs read them).

## Guidance

- Use the outermost tool that can answer the question and the innermost tool that can attribute it; calibrate every
  inner tool against an outer one at >= 3 batch sizes before trusting its deltas.
- Make every synthetic part explicit and recorded per run (as tool 3 writes `synthetic_prefix`,
  `simulated_acceptance`, `real_model_weights`, `real_moe_routing`, `scheduler_used` into every rank JSON), gate on a
  deterministic quantity, and count the fast path.
- Read the pinned tree, not latest main; record the tree in the handoff, because every later reader runs your tool
  against some other tree.
- Say when a result is one run; compare only numbers measured under the same metric definition, image and node.

# Reuse the archived integration

## 1. Establish the baseline and inputs

Read `environment.json` and preserve a functioning baseline before replacing any
operator. The historical configuration used one physical node with eight MI355X
devices, prefill on devices 0–3 and decode on 4–7, TP4/attention-DP4/EP1 on each
leg, DCP disabled, FP8 KV, Mooncake HIP IPC, and EAGLE with five steps and six
draft tokens. AgentX used concurrency 56, 3600 seconds, and ten warm-up requests
per lane. A1 and A2 are repeated measurements, not different concurrency points.

Required external inputs are an approved target machine, the pinned image/build,
model weights, dataset snapshot, an already working prefill/router stack, the
existing decode launch script, and the same AgentX benchmark command for both
modes. Supply their locations through your own deployment configuration. Keep
registry/dataset credentials in the normal credential provider; never place
values in this handoff or benchmark records.

The recorded image value is an image configuration ID, not a pullable registry
manifest. The full driver/package lock and immutable model/dataset identities
were not retained. The original private fleet harness is intentionally absent.
Consequently this package reproduces the integration method and rechecks its
historical evidence; it cannot provision an identical historical deployment from
public inputs alone. Capture the missing facts for a new experiment.

## 2. Check compatibility and the exact kernel bytes

Start from the public [GLM-5.2 catalog pull request](https://github.com/AMD-AGI/Infera/pull/221),
with a [pinned catalog snapshot](https://github.com/AMD-AGI/Infera/tree/b8b3938d6b7c8713711a7f0859e3f5c7bf548935/agent_sys/kernel_registry/catalogs/glm52).
The catalog is under `agent_sys/kernel_registry/catalogs/glm52/`; its historical adapter is at
`payload/overlay/dpa-20261023/`. That adapter directory contains the startup/import
hooks; stage the pinned sparse MLA, indexer and MoE modules named by the kernel
metadata beside those hooks. This handoff's `overlay/` already includes all five
files together. Preserve the version selection and verify every source digest.

Run `python3 items/scripts/check_example.py` before modifying a serving process.
The file digests refer to distributed sanitized files; original source digests
are separate provenance. The three algorithm bodies and integration gates were
retained while package/environment/log names were changed.

Inspect the entry points in `overlay/infera_kernels/__init__.py` against the
installed SGLang/AITER source. Important gates include TARGET_VERIFY for sparse
MLA/indexer, 64 attention heads, sparse value width 512, row-expanded indexer
tables, `SGLANG_OPT_USE_TOPK_V2=false`, and EP1 MoE without an expert mask. MoE
uses 257 experts, top-k 9, width 6144, and guarded batch sizes. Unsupported calls
use the original implementation. A DCP or EP4 configuration does not become
compatible merely because the files import.

Run the archived kernel-specific correctness and microbench procedure from the
kernel catalog in the **target image**, against that image's production entry
points and representative inputs. Record tolerances and results. The historical
in-process checks retained here were: sparse MLA exact in the sampled call;
indexer top-k sets identical for 120/120 rows while logits were not bit-identical;
MoE SNR about 51.8–52.1 dB against production. These sampled observations are not
a general equivalence proof. A changed adapter or environment needs new checks.

## 3. Insert the overlay before Python imports SGLang

`with_overlay.sh` accepts a mode and the existing decode command. Run it **inside
the decode container** so its environment reaches the Python process. Starting
this wrapper around `docker run` does not automatically forward variables.

For a launch script already available inside that container:

```bash
: "${DECODE_LAUNCH_SCRIPT:?Set the existing decode launch script path}"
bash items/scripts/with_overlay.sh baseline bash "$DECODE_LAUNCH_SCRIPT"
# After this owned decode process is stopped, use the identical launch script:
bash items/scripts/with_overlay.sh candidate bash "$DECODE_LAUNCH_SCRIPT"
```

Mount this `items/` directory read-only into the existing container invocation
(for example at `/kernel-example`) and call
`bash /kernel-example/scripts/with_overlay.sh candidate ...` as its decode
command. The wrapper prepends its adjacent overlay to `PYTHONPATH`, turns on
`INFERA_KERNEL_{SPARSE,INDEXER,MOE}`, and enables warm-up comparisons. It does not
alter TP/DP, memory settings, model paths, benchmark inputs or the prefill leg.
Keep the prefill launch unchanged and confirm its environment has no enabled
overlay switches. An environment set in the controller shell is not proof it
reached the worker: inspect the live decode process and read its logs.

The historical loader chains `/usr/lib/python3.10/sitecustomize.py` when present.
If the target image uses another startup customization, inspect and adapt that
chain explicitly, record the new adapter hash, and validate before deployment.

## 4. Prove runtime integration, then measure

1. Wait for both serving legs and router to become ready; send a smoke request.
   Graph capture can be quiet and slow. Inspect actual progress before concluding
   the process is stuck.
2. Audit live image/source identities, arguments, GPU placement, overlay mount
   and switches. The candidate overlay belongs on decode only. The historical
   baseline initially needed a corrected prefill audit that understood EAGLE;
   `baseline.audit.txt` is the retained passing manual audit.
3. Save actual decode logs. Require `[infera-kernels]` dispatch messages ending in
   `-> KF` for sparse MLA, indexer logits, indexer top-k and MoE. Import success
   or enabled environment variables alone are insufficient. Check real shapes,
   warm-up comparison values and any `RAISED`, `CHECK failed` or fallback messages.
   Some original-path calls are intentional shape guards; an exception fallback
   needs diagnosis before treating the candidate as successfully exercised.
4. Run the same AgentX command for baseline and candidate on the same reserved
   node. Preserve warm-up/cache policy, seed/input identity, concurrency and
   duration. Save baseline/candidate environment captures independently. Repeat
   both measurements and retain failed or inconclusive runs too.
5. Confirm process/benchmark completion and evaluate the predeclared request-error
   criterion. The historical harness accepted these runs with threshold 0.10;
   their nonzero errors are disclosed in the README. For a new zero-error claim,
   require zero actual errors. Record TPOT, TTFT and throughput with units, plus
   every error count/category. A performance win must not hide a failed gate.
6. For a model-quality claim, add real-acceptance/output-quality validation with
   a declared dataset and acceptance rule. Do not carry the historical simulated
   acceptance result across that boundary.

The retained `activation.txt` is a count-by-message extract, not a complete raw
server log. It establishes observed activation/comparisons, not the absence of
every possible fallback. Source checksums identify the retained original records;
they do not make unavailable full logs accessible.

## 5. Roll back and archive the new observation

Stop only the decode process/container owned by the new experiment. Start its
same launch command through `with_overlay.sh baseline`, or remove the overlay
mount and environment changes. Import hooks live in process memory, so changing
variables in an already running process is not a rollback.

Record the new integration source/hash, kernel versions, exact launch and bench
commands, configuration, both software stacks, raw completion and activation
evidence, correctness scope and performance results in the kernel catalog.
Use a new run identifier. Keep this historical example unchanged as the source
of the procedure, and label the new result as a separate experiment.

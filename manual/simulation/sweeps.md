# Sweeps and tuning

```{admonition} One-pager
:class: tip
**What:** two ways to search the configuration space instead of projecting one
point at a time — a scripted grid, or an LLM-driven search. **Why:** the whole
reason to make a projection cheap is to run a lot of them. **Cost:** zero GPUs
on both paths.
```

## Sweep the configuration space

From Python, for scripted searches:

```python
from infera.projection.core.projection.inference_projection.sweep import sweep

res = sweep(
    "gpt_oss_120B",
    tp=[1, 2, 4, 8], ep=[1, 2, 4, 8], pp=[1],
    concurrency=[1, 8, 32, 128],
    isl=1024, osl=1024,
    gpu_arch="mi355x", hbm_gb=288.0,
    valid=lambda tp, ep, pp: ep <= tp,      # your own legality rules
)

for p in res.points:
    if p.feasible:
        print(p.tp, p.ep, p.concurrency, round(p.ttft_ms, 1),
              round(p.tpot_ms, 2), round(p.decode_tps_per_gpu, 1))
```

Sweeps force `--profiling-mode simulate`, so they need **zero GPUs** — a search
that measured every point would not be a search. This is the one place the
uncalibrated path is the default rather than the opt-in, and it is why a sweep
produces a *ranking to confirm* rather than numbers to quote. Rank in the sweep,
then re-run the top few against an [anchor](anchors.md).

**Infeasible points are kept**, annotated with `p.reason`, rather than dropped.
This is deliberate: a missing point is ambiguous between "did not fit" and "was
never tried", and those call for different next actions. Pass `workload=` to
project against your own experiment config instead of the packaged default.

Rank on `decode_tps_per_gpu` rather than aggregate throughput unless every point
in the sweep has the same GPU count — otherwise the sweep just rediscovers that
more GPUs are faster.

## Search with the tuning agent

When you would rather describe the space than enumerate it:

```bash
inferasim-tune --inference --workload <workload.yaml> --target-cluster <cluster.yaml>
```

Two stages: a deterministic seed sweep for a warm start, then an LLM-driven
search that continues from the incumbent, proposing recipes and scoring them
through the projector. It searches 36 serving levers against any of 24 projected
metrics, and — the part that makes it worth using over a grid — it enforces
latency SLOs as hard constraints, so `max_throughput` returns the fastest config
that still keeps the promise instead of the largest batch that fits.

Note the `--inference` flag: the agent tunes *training* configurations by
default.

Full documentation, including the objective list and the SLO block, is on
[Tuning agent](tuning_agent.md).

## Draw frontiers and pick a deployment mix

`inferasim pareto` projects every combination of the engines, precisions,
layouts, concurrencies and speculative settings you list, and writes the
throughput-per-GPU versus interactivity frontier per model and scenario:

```bash
inferasim pareto --model deepseek_v3 --engine sglang --precision fp8 \
  --parallelism tp8 tp8ep8 tp8ep8dp8 --mode simulate \
  --spec none mtp:golden --concurrency 1 4 16 64 256 \
  --scenario 1k/1k 8k/1k --out-dir pareto_out
```

Open `pareto_out/pareto.html` for the charts. Every point is also in
`pareto_out/pareto_points.json`.

A frontier still leaves the operator to choose a point. `inferasim mix` makes
that choice per latency tier, one configuration per model and scenario:

```bash
inferasim mix pareto_out
```

| Tier | Interactivity floor | TTFT limit |
|---|---|---|
| realtime | 150 tok/s/user | 1 s |
| interactive | 70 tok/s/user | 2.5 s |
| responsive | 25 tok/s/user | 10 s |
| bulk | none | none |

A point qualifies if it meets the floor and its projected TTFT is at most half
the limit (`--ttft-margin 0.5`); if nothing qualifies, the plain limit is used and the
table says so. Among qualifying points within 5% of the best projected
throughput per GPU (`--tie 0.05`), the one with the most SLO headroom wins.
A configuration projected in both modes is taken from its anchored point, and
simulate-mode DCP points are left out. Pass `--tiers tiers.yaml` for your own
tiers (`name`, `min_interactivity`, `max_ttft_ms`). The picks go to
`mix.json` and `mix.csv` next to the points.

Treat the mix as a shortlist: confirm each pick with one measured run before
you deploy it. `--top 5` lists the pick and the four next-best points per tier
to confirm. Points after the pick need only meet the plain TTFT limit, and the
table flags the ones that miss the margin.

```bash
inferasim mix pareto_out --top 5
```

## Price your own techniques on a point

A frontier compares configurations. Once you have picked one, the next question
is what to build: which kernel change, fusion or setting is worth the most on
that deployment. The directions tool takes one point (the flags of
`inferasim pareto`, one value each), says where the step's time goes by area and
by setting, and simulates each technique of a list you give it on that point.

The simulator ships no list of techniques. You write the ones you want to apply
in a YAML file of your own, at any path:

```yaml
# my_techniques.yaml
families:                      # optional: name the kernels techniques share
  expert_gemm: {title: MoE expert GEMMs, match: [{kinds: [gemm], ops: ["moe_*"]}]}
techniques:
  - id: expert_gemm_faster
    title: "Expert GEMMs: a kernel that takes 0.9 of the time"
    acts_on: [expert_gemm]     # a family, and / or
    effect: {scale: 0.9}       # how it is modelled
    evidence: "where you measured it"
  - id: norms_fused
    title: "Norms folded into the kernel after them"
    kernels: ["*norm*"]        # kernels named outright: OP or POOL:OP patterns
    effect: {fuse: true}
  - {id: running_cap_doubled, tier: config, setting: running_cap.x2}
```

```bash
python -m infera.projection.core.projection.inference_projection.directions \
  --model deepseek_v3 --engine sglang --precision fp8 --parallelism tp8ep8 \
  --mode simulate --spec none --concurrency 16 --scenario 8k/1k \
  --out-dir directions_out --techniques my_techniques.yaml \
  -- --max-num-seqs 16
```

Flags of the projection itself, such as the running-request cap here, go after
`--`. Open `directions_out/directions.md`. Its "Techniques, each estimated on this
point" table ranks the techniques by the gain each gives alone, which is the
order to try them in. `directions.json` carries the same in three lists:
`techniques` (ranked), `techniques_no_gain` (estimated, under the gain worth
ranking) and `techniques_not_priced`, each with the reason, such as the point
running none of the kernels the technique names. `kernels.json` lists the
point's kernels with their pool, kind and op: that is what you match.

### The list file

A file is a mapping with `techniques` and, optionally, `families`; or just the
list of techniques. Several files are one list: `--techniques a.yaml b.yaml`.

| Key | Meaning |
|---|---|
| `id` | The technique's name, unique over the files given. `name` is read as well; an entry with only a `title` takes its id from it. |
| `title` | What is changed, in a sentence. |
| `tier` | `kernel` (default), `config`, `framework` or `feature`. |
| `acts_on` | The families whose kernels it changes. |
| `kernels` | Kernels named outright, without a family: `OP` or `POOL:OP` patterns, `OP@FIELD=VALUE` for the calls whose field has that value. |
| `effect` | How it is modelled: exactly one of the effects below. It can also be written beside the id (`scale: 0.9`). |
| `bound` | `true` for a setting taken to its limit: the number is the most it can give, not what to expect. |
| `needs` | What the point must have for it to apply: `speculation`, `context_parallel`. |
| `check`, `evidence`, `how` | What to verify first, where the effect was measured, and the ways it is done. They are printed with the ranking. |
| `used` | Where it was built and what it gave: `{cell, simulated_pct, measured_pct, by}`. |

A family's `match` is a list of matchers, and a kernel is the family's when one
of them holds. A matcher gives patterns for `pools`, `kinds` and `ops` (all that
are given have to match), `not_ops` to leave kernels out, and
`where: {FIELD: VALUE}` to hold it to the calls whose field has that value.
Keys the tool does not know are left alone.

| `effect` | What is simulated |
|---|---|
| `scale: F` | Its kernels at `F` of the time they take today, never under their physical floor: an effect you measured elsewhere, applied here. |
| `to: body` | Its kernels at the simulators' estimate of them, a call still paying what launching it costs. Needs a `--kernel-calibration`, which says how far above that estimate the stack runs today. |
| `to: estimate` | The same with the launch as light as the body: several kernels made one. |
| `fuse: true` | Its kernels folded into the kernel before or after them: they cost nothing. |
| `overlap: true` | Its kernels hidden behind the step's compute: a collective entirely, a compute kernel on a stream of its own. |
| `bytes: F` | Its kernels moving `F` of their bytes, as with a narrower dtype. |
| `setting: KEY` | A setting change the tool makes on the point, such as `running_cap.x2`. A pattern (`draft_depth.*`) takes the best of the changes it names. |

Check a file before spending a run on it, and print what it lists:

```bash
python -m infera.projection.core.projection.inference_projection.techniques \
  check --files my_techniques.yaml
python -m infera.projection.core.projection.inference_projection.techniques \
  list --how --files my_techniques.yaml
```

A technique with no effect is refused: the list holds only what an estimate can
be made for. With no file after `--techniques`, the files
`INFERASIM_TECHNIQUES` names are read; with neither, the tool stops and says a
list is needed.

### Reading the estimates

- Each estimate is the technique alone, with the rest of the step as it runs
  today. Two techniques on the same kernels do not add.
- A `scale` effect is applied as you measured it, whatever the shapes and the
  stack it was measured on. Add `--peak-bounds` and each technique that makes
  kernels faster also carries what those kernels would give at 85% of the
  datasheet peak; an estimate above that is flagged, and is worth checking on
  this stack first.
- A `to:` technique is worth nothing where the calibration says the stack
  already runs its kernels at the simulators' estimate.
- After you build a technique, `techniques record ID --file my_techniques.yaml
  --cell NAME --measured-pct X` notes what it gave in your file, and
  `directions --technique-outcomes` then says what to expect from it next time:
  the simulated gain times the share of it your earlier builds reached.

Every number here is a simulation of the point, not a measurement.

## Then spend the GPU hours

A sweep's output is a shortlist, not a decision. The intended loop is to search
in simulation, confirm the top few candidates on hardware with the
[benchmarking path](../reference/benchmarking.md), and — if the confirmation
disagrees — [harvest an anchor](anchors.md) in that regime so the next search
starts from a calibrated kernel.

## Next steps

- Ground the scorer in hardware: [Anchors and calibration](anchors.md).
- Add tails to the shortlist: [Simulation runs](simulation_runs.md).

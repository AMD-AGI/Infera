# DeepSeek-V4.1-Flash C320 graph-bucket parity

**Tags** `agent_sys_type:handoff` `main_propose:analysis` `main_propose:inprocess` `scope:di` `kind:handoff` `stage:d` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `attention:csa2` `attention:swa` `moe:routed` `main-kernel:mhc` `main-kernel:fp8-gemm` `main-kernel:sparse-mla` `main-kernel:routed-moe`

## Purpose

Preserve the measured scope of the mandatory live-versus-in-process
workset gate and the evidence for the B40 screening decision.

## Schema

The [parity receipt](items/text.json) embeds the three normalized
input records and the recomputed status, open buckets and Forge scope.
The workset input pins the original `cross_check.json` by source SHA-256.
Input values are projected from the original source for staged use.
The workflow's CPU validator recomputes the result using these values.

## Result

Status is **partial**. Bucket 40 in bin M had four calibrated D
process windows and a paired Tool 3 measurement, 36.125 versus
36.660 ms of reported GPU-kernel family time per iteration. Tool 3's
VERIFY plus DRAFT phases alone were about 36.13 ms. The paired Tool 2
MoE timing was 12.649 ms versus 11.687 ms served, using real prefill
at ISL 4,096 and balanced routing. Tool 3 used L128k with synthetic
prefix KV before 2,048 real prefill tokens. The served context was
about 250k. The receipt retains the different context and accounting
bases.

Bin S has no calibrated served measurement. Other graph buckets in
M remain unpaired. The Forge scope is bucket 40 only, ISL up to 300,117
and OSL up to 2,198. This gate qualifies screening. The independent
business-level correctness and held-out workset/oracle decisions
remain separate.

## How to run

From the checkout root, validate the receipt directly on CPU.

```sh
wiki="$PWD/agent_sys/inference_wiki"
python3 "$wiki/workflows/dsv41-c320-decode-kernels/assets/check_recomputed_parity.validator/check.py" \
  validate "$wiki/handoffs/dsv41-c320-workset-parity/content"
```

The [native workflow](../../../../workflows/dsv41-c320-decode-kernels/README.md#outputs-and-validation)
also documents the ASTK check.

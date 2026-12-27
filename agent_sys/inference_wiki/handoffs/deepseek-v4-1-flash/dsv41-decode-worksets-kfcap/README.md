# DeepSeek-V4.1 actual decode workset input capture

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:kernel-forge` `method:workset` `method:workset-extraction` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d`

**Primary evidence** [Published evidence projection](../../../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/README.md)

**Producing task** [operator_workset_extraction](../../../tasks/operator_workset_extraction/README.md)

## Purpose

Actual served decode input capture and workset extraction for the measured C320 operating point. Preserves live batch distributions, tensor layouts, route and operator input provenance.

## Run and environment

MI355X SGLang PD decode at C320. The capture includes routed MoE inputs and 63 DSA indexer chains. Preserve the sampled tensor strides, route and batch bucket for each workset.

## Results

The source capture recorded 71 files and 63 indexer chains. Live rank occupancy and operator shapes establish sampled case scope; the source lists reference methods and numerical gates per operator.

[Selected measured evidence](../../../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/items/result/summary.json).

## Reproduction

Use [the recorded procedure](../../../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/items/command) in the recorded environment.

## Limitations

The shipped worksets are staged inputs. Run independent reference and seal checks before claiming qualified optimization workloads; external captured tensors are identified by source provenance.

## Evidence

- [Source projection](../../../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/README.md)

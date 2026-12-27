# Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only

## Purpose

Completed diagnostic/reproduction procedure and selected observed outputs.

What it is. A **model-level micro-bench** that loads a model through SGLang's own `ModelRunner` (no server, no scheduler, no HTTP), builds a synthetic decode (or prefill-chunk) batch, records every `nn.Module`'s *real* inputs during one real forward via `register_forward_pre_hook(with_kwargs=True)`, then **replays each module standalone inside its own CUDA graph**, times it, multiplies one representative layer per *layer kind* by the layer count, and reconciles the sum ("roll-up") against a full-forward measurement: `ratio = roll-up / full forward`. Output is a markdown report (Summary, Config, Versions, Memory, Hotspots, Per-layer-kind, Roll-up, Coverage, Not replayable, and on DeepSeek-V4 / Kimi-K3 a Kineto "Top kernels" ranking with top-5 `target` marks).

It answers **"where inside a layer does the decode step go, per operator, with weights read cold, and which operator shapes should a kernel author or KernelForge get"**. It does not answer "what does the serving stack deliver" (use handoff:tool-fake-input-decode) or "what does a whole decode step with real MTP cost under server-identical graphs" (use handoff:tool-inprocess-step-bench). Selection matrix: handoff:decode-bench-tools-overview.

## Environment

Original recorded handoff: `tool-perop-microbench`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| decode ISL4096 CONC8 TP4 DP4 | step 17.321 ms, roll-up 16.259 ms | full forward |
| decode ISL4096 CONC8 TP4 | step 15.852 ms, roll-up 15.349 ms | full forward |
| decode ISL4096 CONC8 TP8 DP8 | step 14.776 ms, roll-up 13.877 ms | full forward |
| decode ISL4096 CONC8 TP8 | step 13.404 ms, roll-up 12.570 ms | full forward |
| decode ISL512 CONC1 TP4 | step 10.811 ms, roll-up 10.085 ms | full forward |
| decode ISL512 CONC1 TP8 | step 10.893 ms, roll-up 10.363 ms | full forward |
| prefill ISL2000 chunk16384 TP4 DP4 | TTFT 262.5 ms, roll-up 261.6 ms | full forward |
| prefill ISL2000 chunk16384 TP4 | TTFT 119.6 ms, roll-up 106.5 ms | full forward |
| prefill ISL2000 chunk16384 TP8 | TTFT 108.9 ms, roll-up 75.3 ms | full forward |

## Interface

The [code pointer](items/codes/POINTER.md) maps the decode/prefill profiling entry points and recorder. Use the [procedure](items/command) to set target model, shapes and graph mode. The per-operator outputs contain timing, shape and dispatch evidence.

## Boundary

1. Use representative hidden states and nonzero KV for top-k and routing. Dummy inputs can concentrate requests on very few experts.
2. Warm compiled kernels before graph capture. Check coverage against the whole step and keep difference rows separate from time on the device.

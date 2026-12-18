# Source and transformations

The overlay contains KernelForge-optimized derivatives of SGLang sparse/indexer
code and AITER MXFP4 MoE code, plus the historical Python import adapter. The
preserved source licenses are under `licenses/`. Public project references:

- [SGLang](https://github.com/sgl-project/sglang)
- [AITER](https://github.com/ROCm/aiter)
- KernelForge (optimizer attribution; its license is preserved locally)

Distribution replaces the original personal package/environment/log namespace
with `infera_kernels`, `INFERA_KERNEL` and `[infera-kernels]`. The adapted sparse
MLA import supports the recorded SGLang module relocation. These files are
sanitized derivatives, not byte-identical originals. `provenance.json` records
both identities and the kind of transformation.

Benchmark numeric fields remain as recorded. Model locators and local image
labels were removed. Audit rows were selected for relevant configuration and
activation evidence; endpoints and mounted source locations were neutralized.
The original AgentX `is_multinode` field is a generic disaggregated-run field;
the physical same-node placement comes from the retained deployment audit and
historical environment record, not that flag.

The overlay is preserved in its existing style. No formatting pass should rewrite
the archived algorithm files merely to satisfy another repository's style rules.
New wrapper/checker files are MIT licensed. This informal handoff is not sealed.

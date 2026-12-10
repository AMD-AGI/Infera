# Notes, part 29

**The AKLR arm's D warm-up is ~15-20 min on a cold node.** It runs JIT at graph capture, and both AKLR arms came close to the 30-min idle release. The kit's burn covers only the pre-arms phase.

**AKLR rule: measured fields in schemas belong to the CI bot only.** Ship unmeasured schemas in PRs. For e2e runs, deploy measured schemas through AKLR_MEASURED_DIR.

**Remaining smla gap.**
- Row 6 at page 128 (1.045x) stays on SGLang.
- Fusing the inverse RoPE into the kernel epilogue is the next lever. This is an estimate, not measured.

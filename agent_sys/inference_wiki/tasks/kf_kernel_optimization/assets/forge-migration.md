# Compose the kernel Forge skill

Start a kernel campaign through Infera's maintained
[`agent-sys-kernel-forge` skill](https://github.com/AMD-AGI/Infera/blob/main/agent_sys/tools/skill/agent-sys-kernel-forge/SKILL.md).
In a local checkout, read
`$INFERA_REPO/agent_sys/tools/skill/agent-sys-kernel-forge/SKILL.md`.
If it is not installed, read it there and its matching mode reference before
continuing. A standalone packaged task can use the linked source to discover
the required Infera checkout.

The skill owns shared source/setup policy, prompt templates, preparation,
campaign execution, monitoring/recovery, review and executable support.
Use its workset mode for an Infera `operator_workset`; use its native mode and
linked upstream AKLR workflow for an AKLR schema. Keep the
[AKLR kernel KB](https://github.com/AMD-AGI/AKLR/blob/main/harness/skills/kernel-optimization-book/SKILL.md)
external and retain the skill's actual consultation/use evidence. Do not copy
KB pages or maintain another campaign procedure in a task package.

A parent task supplies its input contract and success criteria, then consumes
the skill's reviewed candidate, source/driver identities, per-case results,
review reports, KB evidence and unchecked gates. The parent keeps deployment
target selection, production-oracle/gate requirements, serving engagement and
end-to-end validation. A Forge search score alone does not establish a serving
gain; preserve honest neutral, rejected, void and open outcomes.

The historical `current_forge.sh` paths remain relative links to a compatibility
delegate in this task. That delegate calls the skill-owned
`scripts/run_entrypoint.sh` through `INFERA_REPO`, with the same environment and
arguments. Follow the skill for its execution contract. A shared source selection
can still reach the parent via `--var forge_source_session=...`, exposed to its
agent as `FORGE_SESSION_JSON`.

The canonical `kf_kernel_optimization` task composes the skill with serving
integration; it retains the former v2 evidence requirements. Original historical
results, commands, logs, patches, licenses and hashes keep their provenance.
Current compatibility entrypoints do not assert reproduction of archived timings.

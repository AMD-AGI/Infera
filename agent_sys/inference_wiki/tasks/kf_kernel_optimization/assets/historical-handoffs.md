# Current skill entry for this historical artifact

The original README, `items/command`, measurements, logs, patches, licenses and
provenance records describe the original experiment and retain their bytes.
Use them as evidence of that run.

Start new kernel campaigns with Infera's
[`agent-sys-kernel-forge` skill](https://github.com/AMD-AGI/Infera/blob/main/agent_sys/tools/skill/agent-sys-kernel-forge/SKILL.md),
or read `$INFERA_REPO/agent_sys/tools/skill/agent-sys-kernel-forge/SKILL.md`.
The skill owns the maintained procedure and executable helpers. The parent
`kf_kernel_optimization` task composes it with serving-specific acceptance.
Reference the external
[AKLR KB](https://github.com/AMD-AGI/AKLR/blob/main/harness/skills/kernel-optimization-book/SKILL.md)
through the skill; no KB pages are copied here.

The local `current_forge.sh` is a compatibility path to the skill-owned
`scripts/run_entrypoint.sh` through `INFERA_REPO`; follow the skill's execution
contract. It does not reproduce the archived command or claim its old timings.

TODO: provide new handoff example and delete the old ones

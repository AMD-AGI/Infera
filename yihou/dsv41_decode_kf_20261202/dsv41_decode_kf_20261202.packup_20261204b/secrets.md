# Secrets and access (names and sources only; no value is in this kit)

The base list (Forge gateway env, Spur access, openai access, Docker Hub, GitHub) is unchanged:
`../dsv41_decode_kf_20261202.packup_20261204/secrets.md`. Additions and uses after 08:00Z:

| secret / access | used by | where it lives | how to arrange it |
|---|---|---|---|
| Forge LLM gateway env file (`ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_CUSTOM_HEADERS`, `ANTHROPIC_MODEL`, `CLAUDE_MODEL`) | Forge round 3 (part 10) | crusoe NFS home `~/.yihou_forge.env` (0600), as in the previous kit | your own gateway settings, `chmod 600` |
| GitHub write access to fork `dorado269/AKLR`, and read access to issues/PRs on `AMD-AGI/AKLR` | AKLR issue #509 and PRs #510-#514 (part 8) | local `gh` auth / git credentials of the account that owns the fork | your own GitHub account with AMD-AGI org access |
| GitHub write access to `dorado269/infera_knowledge` | KB PRs #16-#20 (part 7) | local `gh` auth | same |
| crusoe Spur access (login node + `spur exec <job>`) | parts 9, 10, 11 (node runs, NFS pulls) | `~/.claude/skills/machine-pool/scripts/spur_remote.sh` | machine-pool skill; nodes only via a pool grant |
| Docker registry | `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...` | public Docker Hub, anonymous | none |
| PyPI | `fastokens==0.3.7` installed in each engine container | public, anonymous | none |

No secret value is in this kit. A top-level regex scan at 15:56Z (patterns `sk-ant-`, `ghp_`, `github_pat_`, `ak-<20+>`,
`AKIA`, private-key headers) found no hits. The part agents reported clean scans for their own parts.

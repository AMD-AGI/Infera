# Secrets and access (names and sources only; no value is in this kit)

Base list (Forge gateway env, Spur, openai, Docker Hub, GitHub): `../dsv41_decode_kf_20261202.packup_20261204/secrets.md`;
additions of 12-04: `../dsv41_decode_kf_20261202.packup_20261204b/secrets.md`. Used in this window (12-04 15:56Z -> 12-05):

| secret / access | used by | where it lives | how to arrange it |
|---|---|---|---|
| Forge LLM gateway env file (variable names `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_CUSTOM_HEADERS`, `ANTHROPIC_MODEL`, `CLAUDE_MODEL`) | Forge round 3 until 20:02Z 12-04 (part 14) | crusoe NFS home `~/.yihou_forge.env` (0600) | your own gateway settings, `chmod 600`; never copy its values |
| crusoe Spur access (login node + `spur exec <job>`) | every node run (parts 12-15) and every NFS read of this packup | `~/.claude/skills/machine-pool/scripts/spur_remote.sh` (ssh keys of the workstation user) | machine-pool skill; nodes only via a pool grant |
| openai cluster access | round-3 tool3 A/B request (pending, nothing ran) | `openai-login` ssh (machine-pool skill) | machine-pool skill |
| GitHub: write to fork `dorado269/AKLR`, read issues/PRs on `AMD-AGI/AKLR` | PR head pushes 12-05 03:49-04:22Z, `gh pr view` / `gh issue view` snapshots (part 13 `results/github/`) | local `gh` auth / git credentials of the account owning the fork | your own GitHub account with AMD-AGI org access |
| Docker registry | `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...`, `lmsysorg/sglang-rocm:*` | public Docker Hub, anonymous (kit `env.sh` pulls with an empty DOCKER_CONFIG) | none |
| PyPI | `fastokens==0.3.7` (engine containers), `flydsl==0.4.2` wheel download | public, anonymous | none |
| Hugging Face | none at run time (HF_HUB_OFFLINE=1, NFS hf_home cache) | - | - |

No AKLR API key or other token is used by the overlay arms or the AKLR arms (AKLR source comes from a local git bundle).
Secret scan of this kit: see `VERIFY_REPORT.md` (the brief's regex for GitHub classic tokens, HF tokens, RSA/OpenSSH private keys and AWS access keys, plus a wider set; `scripts/secret_scan.sh`).

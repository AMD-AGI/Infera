# Secrets and access (names and sources only; no value is in this kit)

Base lists: `../dsv41_decode_kf_20261202.packup_20261204/secrets.md`, `../dsv41_decode_kf_20261202.packup_20261204b/secrets.md`,
`../dsv41_decode_kf_20261202.packup_20261205/secrets.md`. Used in this window:

| secret / access | used by | where it lives | how to arrange it |
|---|---|---|---|
| openai cluster access (`openai-login` ssh; pool grant) | part 16 node work | machine-pool skill (workstation user's ssh keys) | machine-pool skill; nodes only via a pool grant |
| crusoe Spur access | v3-158 release record only (part 17) | `~/.claude/skills/machine-pool/scripts/spur_remote.sh` | machine-pool skill |
| Docker registry | `lmsysorg/sglang-rocm:*` | public Docker Hub, anonymous | none |
| Hugging Face | none (model from `/perf_apps/data/models`) | - | - |
| GitHub | push of `cd9439778` to `AMD-AGI/Infera` (part 17) | local git credentials of the committing user | own account with org access |

The pool directory holds an API key file (`/home/yihou/machine-pool/.safe_api_key`); it was not read or copied.
Secret scan of this kit: `scripts/secret_scan.sh` (result in `GIT_SLIM.md`).

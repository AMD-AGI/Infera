# Secrets and access (names and sources only; no value is in this kit)

Base lists: `../dsv41_decode_kf_20261202.packup_20261206/secrets.md` and the earlier kits it points to. Used in this window:

| secret / access | used by | where it lives | how to arrange it |
|---|---|---|---|
| openai cluster access (`openai-login` ssh; pool grant) | part 18 node | machine-pool skill (workstation user's ssh keys) | machine-pool skill; nodes only via a pool grant |
| crusoe Spur access (spur login nodes, `spur exec`) | part 20 node, NFS reads | `~/.claude/skills/machine-pool/scripts/spur_remote.sh` (user's ssh keys) | machine-pool skill |
| Docker registry | `lmsysorg/sglang:*`, `lmsysorg/sglang-rocm:*` | public Docker Hub, anonymous | none |
| Hugging Face | none (model from crusoe shared NFS) | - | - |
| GitHub | 12-06 push of 44084a898 to `AMD-AGI/Infera` and KB PR #16-#20 fix rounds (`mission.md` l.262-263); none on 12-08 (AKLR worktrees local, scratch rebase not pushed) | local git credentials of the committing user | own account with org access |

The pool directory holds an API key file (`/home/yihou/machine-pool/.safe_api_key`); it was not read or copied.
Secret scan of this kit: `scripts/secret_scan.sh` (result in `GIT_SLIM.md`).

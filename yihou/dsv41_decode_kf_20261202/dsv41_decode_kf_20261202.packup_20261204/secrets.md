# Secrets and access needed (names and sources only; no value is in this pack-up)

| secret / access | used by | where it lives | how to arrange it |
|---|---|---|---|
| Forge LLM gateway env file. Variable names (per `yihou/dsv41_kf_20261120/dsv41_kf_20261120.packup_20261201/SECRETS.md`): `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_CUSTOM_HEADERS`, `ANTHROPIC_MODEL`, `CLAUDE_MODEL` | every Forge campaign in parts 3 and 4 (`node/kit.env` ENVF -> `docker --env-file`) | crusoe NFS home `~/.yihou_forge.env` (mode 0600); local source `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_kf_20261120/.secrets/forge.env` (0600) | build it from your own Claude Code gateway settings and `chmod 600`. The gateway check is recorded in setup.txt as "gateway OK" |
| crusoe Spur cluster access | every GPU step (parts 1-6) | ssh to the login node (spur005) + `spur exec <job>`; `~/.claude/skills/machine-pool/scripts/spur_remote.sh` | machine-pool skill; nodes only via a pool grant |
| openai cluster access | only the 12-02 AKLR e2e (part 6 sec. A) | ssh `openai-login` + node ssh while holding a job | machine-pool skill (`clusters/openai.md`) |
| Docker registry | image pull | public `lmsysorg/sglang-rocm` on Docker Hub, anonymous | none |
| GitHub | cloning ROCm/aiter, AMD-AGI/AKLR, AMD-AGI/Hyperloom, deepseek-ai/DeepSelect, jiejingzhangamd/rocm-systems | your own GitHub access (AMD-AGI repos need org access) | - |

No secret value was copied into any part; the part agents reported that their regex scans found none.
The unused AKLR `ak-` key in `yihou/dsv41_kf_20261120/.secrets/` is not needed.

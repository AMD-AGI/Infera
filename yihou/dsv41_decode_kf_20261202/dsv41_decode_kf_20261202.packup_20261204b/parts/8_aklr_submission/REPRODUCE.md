# Reproduce / resume: AKLR submission branches

Paths: `PART=<this folder>`. Nothing here needs a secret value; `gh` must be logged in as an account that can read
AMD-AGI/AKLR and push to the fork `dorado269/AKLR` (gh auth token: name only, from `gh auth status`).

## 1. Rebuild any op branch from the patches (no access to the original clones needed)
```bash
git clone https://github.com/AMD-AGI/AKLR.git aklr && cd aklr
git checkout -b dsv41-decode-<op> 61fb0fce43f81f892e4e28ade66fdd7e826a76a9   # PR merge-base (upstream main at porting time)
git am "$PART"/patches/<op>/*.patch
git rev-parse HEAD   # expected to differ from the PR head sha only by committer date; compare trees instead:
git diff --stat <PR head sha>    # after `git fetch https://github.com/dorado269/AKLR.git dsv41-decode-<op>`: expect empty
```
PR heads: mhc `753e54610`, gemm `bdd656697`, smla `185aab284`, moe `091875f20`, indexer `d37381b04`
(also on fork `dorado269/AKLR` branches `dsv41-decode-<op>`; original clones `/var/tmp/yihou/aklr_pr/<op>/AKLR`).

## 2. Combined local merge (what the node validated)
`scripts/node_kit_subset/merge_all.sh` merges the 5 branches `--no-ff` in order mhc gemm smla moe indexer on top of the
local mirror's `main` (`43c6b8b4` at 15:12Z, newer than the PR merge-base) into `local/dsv41-all-<stamp>`; last
result `c5d8d2ae6` (`results/bundle_20261204-151243.heads`, merge logs in `results/`). Then `stage_src.sh` bundles the
mirror to crusoe NFS (`/shared_nfs/yihou/aklr_node_20261204/src/LATEST`). Both scripts hard-code
`/var/tmp/yihou/aklr_node` and the mhc venv python; they are copies, the live kit is `/var/tmp/yihou/aklr_node/kit`.

## 3. GPU validate (mirrors AKLR CI at 61fb0fce4)
Kit = `../9_aklr_node_validation/scripts/kit/` (subset in `scripts/node_kit_subset/`; `kit/...` below means that dir).
On a held MI355X node with the kit staged (`env.sh`: image `lmsysorg/sglang:v0.5.23-rocm10-mi35x`, digest
`sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`; sglang 0.5.23, aiter 0.1.26.dev144+g285579b62,
triton 3.8.0, flydsl 0.4.0, torch 2.11.0+rocm10.0.0):
```bash
MODES=pr bash kit/validate_all.sh "mhc gemm smla moe indexer"     # per op: aklr validate --base origin/main --validators audit,bench <schemas>
# combined (what produced results/validate_v3-221): validate_op.sh all pr <gpus> stack
```
Inside the container `val_in_ctr.sh` runs `python3 -m aklr validate --base origin/main --validators audit,bench --out
<reports>/validation-report <schemas>`, then records `git diff` of the checkout as `measured_writeback.{stat,diff}`. Those are
0 bytes in every run copied here: validate does not edit the checkout. The measured schemas are in
`<reports>/validation-report/schemas`, which the e2e arms mount on D (`AKLR_MEASURED_DIR`; `pd/chain_env.sh` comment).

## 4. Update a PR after a fix (as done for smla/moe/indexer)
In `/var/tmp/yihou/aklr_pr/<op>/AKLR`: `git commit -s` (author yihou, no Co-Authored-By - AKLR is third-party),
`git push origin dsv41-decode-<op>`, then `gh pr edit <n> --repo AMD-AGI/AKLR --body-file ../PR_BODY.gh.md`; re-run
section 2 + 3 so the combined pass carries the new head.

## 5. E2E A/B (owned by the AKLR e2e part, not here)
`kit/combined.sh` / `kit/e2e_ab.sh` on the node: c320 2P1D AgentX, routes all-off vs all-on, same config as the 1.0
baseline except the image. See `STATUS.md` for where its results will land.

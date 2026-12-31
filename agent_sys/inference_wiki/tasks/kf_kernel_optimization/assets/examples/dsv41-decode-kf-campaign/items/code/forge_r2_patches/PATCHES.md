# Round-2 Forge patch series (KEY ASSET)

Excerpt. The series itself is not shipped here; `ROUND2_HEAD_BLOBS.md` identifies the files of its five heads and
`FORGE_PACK_README.md` lists the base trees.

## What
- What: for each Forge engine repo, `git format-patch base..HEAD` of the round-2 campaign. Patch 0001 of every series
  is the "round-2 start" commit = the round-1 best patches of that op squashed (applied by `ctr_role.sh apply_best`
  from `BEST_FROM=${NFS_ROOT}/dsv41_decode_kf/forge_status_campaigns/final_20261203`, workset paths excluded).
  Each later patch is one Forge KEEP (iteration). LOG.txt = `git log --oneline` newest first.

Note: only the smla base tree equals the round-1 base tree (1f2e3010...); the other four round-2 base trees differ
from round 1. Whether a kit rebuild at KIT_VERSION 02a3ff5f8 reproduces these exact trees was not
verified in this pack-up [GAP].

## Commit index (patch number -> commit, from each patch's `From` line)
- indexer: 0001 6b6e908 (r2 start) | 0002 e07b5bd | 0003 6a40c05 | 0004 607d64c (final)
- mHC: 0001 3093123 (r2 start) | 0002 bfe88b5 | 0003 cb20e9b | 0004 e5763ef | 0005 2c9e395 | 0006 8ddff47 | 0007 2341a20 |
  0008 84ea1c0 | 0009 2a866e1 | 0010 d661643 | 0011 c790892 | 0012 c921e63 | 0013 cc75c34 | 0014 0b7b7ff |
  0015 e1e5921 (M-best, used in overlay4) | 0016 d472ea3 | 0017 9c51a1a (HEAD, final re-measure)
- MoE: 0001 2c098fa (r2 start) | 0002 ab959ed | 0003 2e9af7b | 0004 a2191e2 | 0005 7bd1e42 | 0006 4f8c95a | 0007 8854e13 |
  0008 8edb015 | 0009 97b6aa9 (HEAD)
- GEMM: 0001 edbc087 (r2 start) | 0002 beb5d72 | 0003 80a1c28 | 0004 702fe56 | 0005 c211cd8 | 0006 a98d5cc | 0007 c178189 |
  0008 2ccd53e | 0009 812f667 | 0010 dada034 | 0011 5931cbf | 0012 2893918 | 0013 4b8bcf3 | 0014 a2e19a0 |
  0015 950c607 (HEAD, used in overlay4)
- smla: 0001 a7c002f (r2 start) | 0002 5f7c73f | 0003 192fcc7 | 0004 50e98d4 | 0005 7b5c3b4 | 0006 c1ecc27 |
  0007 7c59eef (HEAD, used in overlay4)

# LARGE_FILES

No file > 4 MB and no log > 1 MB exists in this part's sources. Not copied on purpose (size / record elsewhere):

| path | size | sha256 | why not copied |
|---|---|---|---|
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/kb_handoffs_20261204/store | 21,953 KB (13 seals) | per-seal tree digests in results/store_seals/*/v*/manifest.yaml | the record; 5 latest versions also in the KB repo |
| .../kb_handoffs_20261204/<name>/content (5 dirs) | 1,163 / 2,930 / 2,161 / 541 / 2,465 KB | == latest seal digests (astk digest re-run, all match) | identical to latest seal + KB staging + PR branch |
| .../store/handoff.operator_workset.b1737969-.../v1/content/items/codes/dsv41_decode_worksets.packup_20261204/results/kfcap/routing.pt | 391,589 B | 1c6a1330c91cb3df63eda99698416af7abad11490769604c5518e25ca1c4d47d | embeds a node-local path; deliberately excluded from the KB copy |

56: | E1 `evict-headroom` | Each write_back eviction frees at least 512K tokens | Evictions drop from 1.16 to 0.11 per step, +2.8% |
57: | E10 `hicache-backup-quota` | The D2H kernel of eviction write-back changed from 2 workgroups to 16 (about 25 → 49 GB/s) | Time per eviction −28%, another +3.3% on top of E1 |

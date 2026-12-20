56: | E1 `evict-headroom` | write_back 驱逐每次至少腾出 512K token | 驱逐从每步 1.16 次降到 0.11 次，+2.8% |
57: | E10 `hicache-backup-quota` | 驱逐写回的 D2H kernel 从 2 个 workgroup 改为 16 个（约 25 → 49 GB/s） | 每次驱逐耗时 −28%，在 E1 上再 +3.3% |

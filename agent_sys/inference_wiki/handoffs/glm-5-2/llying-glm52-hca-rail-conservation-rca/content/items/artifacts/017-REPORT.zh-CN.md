95: - Router 共记录 2788 个 P/D 选择：1350 个 cross-NUMA、1438 个 same-NUMA；
96: - 可同时从 Prefill/Decode bootstrap room 闭合的 56 个业务失败全部为 cross-rank
97:   且 cross-NUMA；
98: - cross-NUMA 失败为 56/1350，即 4.148%；
99: - same-NUMA 失败为 0/1438；
100: - 失败覆盖 15 个 rank pair：P0→D7(2)、P1→D4(3)、P1→D6(7)、
101:   P1→D7(6)、P2→D6(2)、P3→D4(1)、P3→D5(5)、P3→D6(3)、
102:   P4→D1(3)、P5→D2(9)、P5→D3(3)、P6→D1(4)、P6→D2(2)、
103:   P7→D1(3)、P7→D3(3)。

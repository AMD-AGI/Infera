"""arm_deltas.py: the 6-arm c320 table of part 12 and % deltas (values transcribed from results/nfs_v3158/.../pd/*.md;
see README for the per-value source file). Prints markdown. stdlib only."""
A = ["native nax10", "aklr_off alf6", "aklr_on aln6", "aklr_main alm6", "forge3 alk11", "forge5 alk12"]
V = {  # tok/s/GPU, TPOT p50, TPOT p90, intvty p50, TTFT p50, TTFT p90, step 1-20, 21-40, 41-64, step overall, accept
 "native nax10":   [189254.00, 9.94, 11.13, 84.30, 1.00, 1.69, 22.86, 34.06, 39.95, 32.05, 3.504],
 "aklr_off alf6":  [192914.23, 9.00, 10.58, 88.16, 1.10, 1.79, 21.47, 31.36, 38.25, 29.81, 3.509],
 "aklr_on aln6":   [193782.99, 8.71, 10.39, 91.00, 1.05, 1.74, 20.80, 30.30, 38.41, 28.71, 3.509],
 "aklr_main alm6": [191489.15, 9.10, 10.62, 88.34, 1.05, 1.78, 21.50, 31.38, 38.24, 29.91, 3.507],
 "forge3 alk11":   [198193.93, 8.03, 9.65, 97.25, 1.07, 1.73, 21.56, 28.00, 38.86, 27.06, 3.510],
 "forge5 alk12":   [198909.99, 8.05, 9.39, 97.96, 1.02, 1.66, 21.41, 28.17, 39.17, 27.08, 3.514],
}
M = ["tok/s/GPU", "TPOT p50 ms", "TPOT p90 ms", "intvty p50", "TTFT p50 s", "TTFT p90 s", "D step med 1-20 ms",
     "D step med 21-40 ms", "D step med 41-64 ms", "D step med overall ms", "accept mean"]
def tab(ref):
    print(f"| metric | " + " | ".join(a for a in A if a != ref) + " |"); print("|---" * (len(A)) + "|")
    for i, m in enumerate(M):
        r = V[ref][i]
        print(f"| {m} | " + " | ".join(f"{(V[a][i] / r - 1) * 100:+.1f}%" for a in A if a != ref) + " |")
for ref in ("native nax10", "aklr_on aln6"):
    print(f"\n### delta vs {ref} (single runs)\n"); tab(ref)

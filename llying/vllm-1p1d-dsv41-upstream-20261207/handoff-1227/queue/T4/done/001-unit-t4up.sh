# T4 001 (12-15 17:1x): best-effort unit tests of the upstream-shaped tier-4 branch llying-001:llying/exp-spf-on-73258
# (0aa1474d3c = #73258 + Yiranwu/vllm#2 + our 4 commits ported) in the nightly-44d image with the branch's .py files
# copied in, and the same for f3bce213d8 as control; ruff 0.17.2 on our commits' files (scripts/t4up_unit.sh). Not a round.
EST_MIN=45
entry_main() { bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/t4up_unit.sh; }
# rc=0 node=crsuse2-m2m-v3-019 job=425798 run=cr-T4-001-unit-t4up-1215T1754 start=2026-12-15T17:54:55Z min=21

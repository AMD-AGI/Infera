# T4 000 (12-15 17:2x): build the tier-4 experiment image (kit-t4 20b31117e: #73258 + Yiranwu/vllm#2 + the connector
# lookahead rebuilt on them, in place of #72396 / #72397's former commits) and check it with scripts/t4_build_unit.sh:
# VLLM_BUILD_INFO, image = t4-try, overlay bases, docker save, vLLM unit tests + ruff, aiter black / ruff. Not a round.
# A build / image check failure writes queue/T4/PAUSE (the rounds below need the image).
EST_MIN=60
entry_main() { bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/t4_build_unit.sh; }
# rc=1 node=crsuse2-m2m-v3-019 job=425798 run=cr-T4-002-build-unit-1215T1816 start=2026-12-15T18:16:34Z min=18

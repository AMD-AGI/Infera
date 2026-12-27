# T4R 001 (12-16 03:2x): rerun of queue T4's unit tests (all their failures were the HF offline environment, not code),
# HF_HUB_OFFLINE=0, with a 2-test smoke run that stops the script within minutes if the environment is still broken
# (scripts/unit_rerun_t4.sh). Not a round: 005 stays the job's first (warm-up) round. A failure here does not pause the queue.
EST_MIN=60
entry_main() { bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/unit_rerun_t4.sh; }
# rc=0 node=crsuse2-m2m-v3-020 job=427181 run=cr-T4R-001-unit-rerun-1216T0659 start=2026-12-16T06:59:41Z min=63

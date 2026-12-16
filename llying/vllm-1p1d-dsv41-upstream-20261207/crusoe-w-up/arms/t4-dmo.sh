# t4-dmo (12-16) = u16-dmo.sh on the tier-4 image (kit-t4 20b31117e: SPF as an Ordering on #73258 + the rebuilt connector
# lookahead + UMBP prefetch; same flags and overlays as u16). pipeline_cr.sh sources env.sh (IMAGE = the u16 image) before
# the arm, so the image is set here: on 12-15 queue T4 set IMAGE in the queue entries and every round ran the u16 image.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/arms/u16-dmo.sh
IMAGE=infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
IMAGE_TAR_X=/shared_nfs/liyingli/images/infera-vllm-dsv41_20b31117e8d0-nc0e35334-m89994346-p95daf6e5.tar

# FORMAL (3600 s) k24 (k23 + DSpark k=2, golden AL 2.43) @ c960 on v3-059: one variable vs A/210 (k23 @ c960). E/090 screening:
# window +0.6%, decode time per output token -1.3%. Validated P items from E (k25 / k26) get stacked after this.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k24-k23-k2.sh CONC=960 GATE=1 EST_MIN=190; export ARM CONC GATE

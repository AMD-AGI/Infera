#!/bin/bash
# acc_wait.sh <tag>...: for each tag in order, wait for the client's warmup phase, then run GSM8K-200 via the router (port 8000).
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
for T in "$@"; do
  for i in $(seq 1 720); do grep -q "Phase warmup" $N/runs/$T-c768/bench/client.log 2>/dev/null && break; sleep 15; done
  echo "$(date -u +%FT%TZ) acc start $T"
  docker run --rm --network host -v $N/acc:/acc -v $N/llying_repro/w/data/gsm8k_test.jsonl:/data/gsm8k_test.jsonl:ro \
    -v $N/runs/$T:/out $IMG python3 /acc/gsm8k_acc.py --data /data/gsm8k_test.jsonl --n 200 --par 16 --out /out/acc_gsm8k_v2.json \
    > $N/runs/$T/acc_gsm8k_v2.log 2>&1
  echo "$(date -u +%FT%TZ) acc done $T: $(tail -1 $N/runs/$T/acc_gsm8k_v2.log)"
done

# one-off (17:35Z): re-post the indexer round-2 brief to the rebuilt indexer campaign once it has measured its baseline
FR=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge; OP=dsv41_indexer_decode; B=/shared_nfs/yihou/dsv41_decode_kf/refs/round2_refs/indexer_FORGE_BRIEF.md
LOG=/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated/brief_say.log
E=$FR/runs/$OP/engine/forge_experiments/events.jsonl
until grep -qs baseline_measured $E; do sleep 30; done
docker exec yihou-dsv41kf-c-indexer bash -c "export HOME=$FR/home; cd $FR/runs/$OP/engine && $FR/venv/bin/python -m kernelforge.cli forge-say --workspace $FR/runs/$OP/engine \"\$(cat $B)\"" >> $LOG 2>&1 \
  && echo "$(date -u +%FT%TZ) $OP (rebuilt 17:18): posted $B" >> $LOG
until grep -qs operator_message_consumed $E; do sleep 60; done; echo "$(date -u +%FT%TZ) $OP (rebuilt): consumed" >> $LOG

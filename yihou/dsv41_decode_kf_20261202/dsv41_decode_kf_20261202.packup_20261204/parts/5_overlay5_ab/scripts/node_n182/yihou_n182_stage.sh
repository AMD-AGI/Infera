# v3-182 staging (12-04): model copy (12 parallel cp, background), tool3 kit, aiter main source + flydsl under cache_t3.
R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; N=/shared_nfs/yihou/dsv41_decode_kf; LOG=$N/node/n182_stage.log
S=/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash; D=$R/models/DeepSeek-V4.1-Flash
( cd $S; for f in $(ls | grep -v safetensors); do cp -rn "$f" $D/ 2>/dev/null; done
  ls *.safetensors | xargs -P 12 -I{} cp -n {} $D/{}; echo "$(date -u +%FT%TZ) model copy done $(du -sh --apparent-size $D | cut -f1)" >> $LOG ) &
mkdir -p $R/kit_t3 $R/work_t3 $R/cache_t3 $R/forge
tar -xzf $N/round2/kit_t3.tgz -C $R/kit_t3
cp $N/forge_kit/kit/round2/ab_seq_v2.sh $R/kit_t3/ab_seq_v2.sh
cp -a $N/refs/aiter_main $R/cache_t3/aiter_main_src && echo "$(date -u +%FT%TZ) aiter main source staged ($(git -C $R/cache_t3/aiter_main_src rev-parse --short HEAD))" >> $LOG
echo "$(date -u +%FT%TZ) kit staged: $(ls $R/kit_t3 | tr '\n' ' ')" >> $LOG
wait

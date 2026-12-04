set -u
F=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge; OP=dsv41_indexer_decode; R=$F/runs/$OP
date -u +%T
docker stop -t 30 yihou-dsv41kf-c-indexer >/dev/null && echo stopped indexer container
docker exec -i yihou-dsv41kf-monitor bash -s <<EOS
set -u
mv $R $F/runs/$OP.r2a_gitdata_1725 && echo renamed old run dir
mkdir -p $R/logs
cp -a $F/kit/stage/ws_$OP $R/ws
D=$R/ws/operators/$OP/data
mkdir -p \$D
[ -e \$D/idx ] && echo "UNEXPECTED existing \$D/idx" 
ln -s $F/kfcap \$D/idx
ls -la \$D; ls $F/kfcap/idx.*.pt | wc -l; du -sh $R
EOS

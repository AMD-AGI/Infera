OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
# node D arm-A tool3 runs (production) while overlay5 is finished: B8, B32 x2, B40, L 131072 (ab_seq_v2.sh args).
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CACHE_DIR=$R/cache_t3 MODEL_DIR=$R/models/DeepSeek-V4.1-Flash \
  CONTAINER=${OWNER_TAG}-dsv41-t3n182 IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 \
  PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d GPUS=0,1,2,3 PIDHOST=0
echo "model files: $(ls $MODEL_DIR/*.safetensors | wc -l) / $(ls ${SHARED_MODELS:?}/deepseek-ai/DeepSeek-V4.1-Flash/*.safetensors | wc -l), bytes $(du -sb $MODEL_DIR | cut -f1) vs $(du -sb ${SHARED_MODELS:?}/deepseek-ai/DeepSeek-V4.1-Flash | cut -f1)"
bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh 2>&1 | tail -2
cd $WORK_DIR && setsid nohup bash $KIT_DIR/ab_seq_v2.sh n182a 8:1:A 32:1:A 32:2:A 40:1:A > $N/node/n182_armA.log 2>&1 < /dev/null &
sleep 3; head -2 $N/node/n182_armA.log

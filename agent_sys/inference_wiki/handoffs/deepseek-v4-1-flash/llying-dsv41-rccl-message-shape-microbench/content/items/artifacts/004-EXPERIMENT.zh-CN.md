791: | MoE 其他 / quant | 290 ms（5%） | 168 ms（3%） | |
792: 
793: **4. 通信已经顶到链路带宽，调 RCCL 没有用。** 两张卡之间只有一条 xGMI。按 P 一步的真实消息尺寸（每 rank 16,384 × 5,120 bf16 =
794: 168 MB）测 all-gather / reduce-scatter（`scripts/rccl_bench.py`，镜像内 RCCL）：默认 3.12 / 3.17 ms，即每方向 53.9 / 52.9 GB/s；
795: `NCCL_MIN_NCHANNELS` 16 / 32 / 64、`NCCL_PROTO=Simple` 都在 ±3% 内（64 通道反而略慢）；同尺寸的点对点拷贝 2.77 ms（60.5 GB/s）。
796: 引擎里每次约 3.3 ms，与微基准一致。
797: 
798: **5. 现成开关里能动通信的都试过或不可用：**

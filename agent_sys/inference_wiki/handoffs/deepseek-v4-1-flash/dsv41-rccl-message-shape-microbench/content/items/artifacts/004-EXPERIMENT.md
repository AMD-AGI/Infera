791: | MoE other / quant | 290 ms (5%) | 168 ms (3%) | |
792: 
793: **4. Communication is already at the link bandwidth; tuning RCCL does not help.** There is only one xGMI link between the two GPUs. At the real message size of one P step (per rank 16,384 × 5,120 bf16 =
794: 168 MB), all-gather / reduce-scatter was measured (`scripts/rccl_bench.py`, RCCL inside the image): default 3.12 / 3.17 ms, i.e. 53.9 / 52.9 GB/s per direction;
795: `NCCL_MIN_NCHANNELS` 16 / 32 / 64 and `NCCL_PROTO=Simple` are all within ±3% (64 channels is actually slightly slower); a point-to-point copy of the same size takes 2.77 ms (60.5 GB/s).
796: In the engine each call takes about 3.3 ms, consistent with the microbenchmark.
797: 
798: **5. Every existing switch that can affect communication has been tried or is unavailable:**

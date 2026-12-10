# Environment

- Node: `smci355-ccs-aus-n01-29.prov.aus.ccs.cpe.ice.amd.com` (openai cluster), IP 10.235.192.54, 8x MI355X, 3 TB RAM, `/data` md0 49 TB.
  RDMA: ionic NICs (ionic_0..), KV transfer on `ionic_2`, GID index 1, host provider `libionic-rdmav34.so` bind-mounted.
  Slurm job 38001 (Compute-DCPT, QOS batch), via machine pool request r-1210100048-baf0. Granted 07:50Z, extern step ended 16:45:36Z,
  preempted 16:51Z.
- Base image: `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`, digest sha256:190c60d49255f084121606f63728265c27dfd98acbfa3eb4996928c128b57a1c
  (digest from the 12-01 packup environment.md; not re-read on n01-29). SGLang reports `0.5.23.dev20261111+g6be0d75ae0`.
- Derived image (both arms): `yihou-dsv41rt-sglang:v0523-1111-infera034-3442463d23f0`, image ID d31c0b974878 (built on the node by
  go_rt.sh: base + `pip install --no-deps` of the two wheels below).
- Wheels (PyPI, downloaded 2026-12-10): amd_infera-0.3.4-py3-none-manylinux_2_28_x86_64.whl sha256 b06eb07e3590f29bde0dc17ebdd97e809bf8457cbfc103428ae5c5434e5eda7d;
  nats_py-2.16.0-py3-none-any.whl sha256 aeb1ff123966c05833d26c7df7e1d54c1c6d32b612428b21677a2e921f1fecae (results/wheel_sha256.txt).
  Infera source of 0.3.4 = AMD-AGI/Infera tag v0.3.4 (1a8811983).
- etcd: `quay.io/coreos/etcd:v3.5.14` (present on the node).
- Old gateway: the image's `sglang_router` (sgl-model-gateway), recorded as router version 0.3.2 in the result metadata.
- Client: InferenceX inferencex-e2e staged at /perf_apps/yihou/dsv41_vllm_pd_20261119/stage/inferencex-e2e, agentx-harness 1.0.14 venv
  /perf_apps/yihou/dsv41_vllm_pd_20261119/venv-agentx, dataset semianalysis_cc_traces_weka_062126 @ 23f152f6, tokenizer snapshot 314113f8.
- Repo: infera branch dev/yihou/dsv41 (kit files are in this packup; nothing built from the repo).

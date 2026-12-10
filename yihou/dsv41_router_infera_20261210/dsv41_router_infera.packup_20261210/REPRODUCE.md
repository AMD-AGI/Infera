# Reproduce inf1b (Infera 0.3.4) and e1bsgl (old gateway) at c768 on one openai MI355X node

`$PK` = this folder. `N=/perf_apps/yihou/dsv41_vllm_pd_20261119` (openai NFS). Wall time per arm: ~4 min engine start + ~38 min AgentX
warmup + 1200 s window ≈ 60 min (+ image pull / model staging on a cold node).

## 0. Prerequisites
- One whole openai MI355X node from the machine pool (`pool.py request --cluster openai --kind batch ...`); start only on "granted".
- Secrets (names only): openai cluster ssh (openai-login, pam_slurm_adopt), Docker Hub anonymous pull, PyPI (only to fetch wheels).
- External inputs: model `/perf_apps/data/models/DeepSeek-V4.1-Flash` (48 shards; go_rt.sh stages it to
  `/data/yihou/dsv41_sgl/models/DeepSeek-V4.1-Flash`), GEM allocator `$N/ws/gem/{libhip_gem_alloc.so,overlay/new/{utils,conn}.py}`,
  Engram GTT overlay `$N/overlays/e1_engram_gtt/engram.py`, client venv/stage/hf_home under `$N` (see environment.md), warm Triton
  cache `$N/triton_cache_warm` (optional).
- Wheels in `<workspace>/wheel/` (go_rt.sh builds the derived image from them): `pip download --no-deps --only-binary=:all:
  --platform manylinux_2_28_x86_64 --python-version 3.12 amd-infera==0.3.4 nats-py==2.16.0 -d wheel/`, check `results/wheel_sha256.txt`.

## 1. Put the scripts in place
Scripts run on the node from the NFS home path hard-coded in them (`WS=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_router_infera_20261210`):
copy `$PK/scripts/*` to `$WS/scripts/` and `$PK/scripts/kit/*` to `$WS/scripts/kit/` (or edit `WS`/`S`/`KIT` in go_rt.sh, launch_arm*.sh,
s3_pd_lib7rt.sh). Never overwrite a script a running driver reads.

## 2. Launch (from a16-19), one arm per fresh service
Preferred (driver under the job's srun step, containers stopped on exit):
```bash
POINTS=768 bash $WS/scripts/launch_arm_srun.sh <jobid> <node_tag<=8> inf1b    # Infera arm
POINTS=768 bash $WS/scripts/launch_arm_srun.sh <jobid> <node_tag<=8> e1bsgl   # old gateway arm (after the first stopped)
```
(The 12-10 runs used `launch_arm.sh <node> n0129 <arm>` over ssh; see notes.md for why srun is now required.)
Run tag `rt10-<node_tag>-<arm>`; logs `$N/runs/chain/rt_<node_tag>.log`, `$N/runs/<tag>/s3.log`, results `$N/runs/<tag>-c768/bench/`.
Resolved commands that ran: `results/<arm>/cfg/cmd_{p0,p1,d0}.txt`, `router_cmd.txt`.

Infera arm, what differs from the old-gateway arm (everything else byte-identical):
- engines start as `python3 -m infera.engine.sglang <same sglang args> --discovery-backend etcd --etcd-endpoint 127.0.0.1:23790
  --request-transport http --kv-event-transport zmq --advertise-host <node IP>` (+ prefill `--kv-events on --kv-events-bind
  tcp://0.0.0.0:2555{7,65} --kv-snapshot-port 2880{1,2}`; decode `--kv-events off --no-enable-kv-events`), env
  `INFERA_ENGINE_READY_TIMEOUT=3600 INFERA_DEFAULT_KV_FP8=0`;
- etcd container; router `python3 -m infera.server --router-backend rust --discovery-backend etcd --request-transport http
  --kv-event-transport zmq --router-tokenizer-path /models/DeepSeek-V4.1-Flash --router-policy kv-aware --kv-prefill-overlap-weight 20
  --kv-decode-overlap-weight 2 --session-affinity prefill --pd-prefill-guard-release completion --decode-input-demand on
  --decode-request-weight 1000000 --router-tokenize on`.
Client (both arms): AgentX c768 FAST, `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true` + `..._X_SMG_ROUTING_KEY_...=true`.

## 3. Check before trusting a score
- s3.log: engines healthy, (Infera) `router workers: [decode prefill prefill]`, smoke OK, `point ... rc=0; contract_ok=True`.
- Infera router metrics: `infera_router_render_parity` (0 expected with this engine env), `infera_router_session_*`.
- Compare `results/ledger_rows.csv`. Analysis: `python3 $PK/analysis/ttft_split.py <tag>-c768 ...` (run in `$N/runs`),
  `python3 $PK/analysis/win.py <tag> <client-end epoch>` (steady-window P hit).

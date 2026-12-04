#!/usr/bin/env bash
# Is B0ix's decode running the #47897 / #47872 files? (mounted file, env switch, gluon module importable)
c=${1:-glm52_agentx-decode}
docker exec "$c" ls -la /sgl-workspace/sglang/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py
docker exec "$c" bash -c 'tr "\0" "\n" < /proc/$(pgrep -f "sglang" | head -1)/environ | grep SGLANG_DSA_TOPK_TRITON'
docker exec "$c" python3 -c 'from sglang.kernels.ops.attention.dsa import gluon_paged_mqa_logits as g; print("gluon import ok", g.get_gfx())' 2>&1 | tail -1
docker logs "$c" 2>&1 | grep -a -c Traceback

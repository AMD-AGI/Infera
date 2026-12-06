#!/usr/bin/env python3
"""T6 for instr/umbp_swa_window.py -- NOT YET RUN (12-06). End-to-end numerics with the real model on ONE GPU
(the prefill runs TP1, so one MI355X holds the whole model), comparing a request whose prefix comes from the UMBP
pool with its SWA window restored against the same request with replay and with no prefix cache at all.

Why not run yet: the model's Engram tables live in host memory (~189 GiB per engine) and the UMBP pool needs more, so
it needs MEM=300g -- only on a node without a live round (n10-29 hosts g01 on GPUs 0,1,4,5). One GPU is enough.

  srun --jobid=<job> --overlap -w <node> -N1 env MOUNT_MODEL=1 MEM=300g TIMEOUT=5400 \
      bash scripts/swa_window_test.sh t6-<arm> umbp_swa_window_t6.py T6_ARM=<arm>
  arms: nocache (no prefix cache, no connector), replay (UMBP, module off), restore (UMBP + VPD_UMBP_SWA_WINDOW=1)
  then: python3 scripts/umbp_swa_window_t6.py --compare  (reads $VPD_SCRATCH/t6-*.json, prints the verdict)

Procedure per arm (one engine per process; same prompts, greedy, logprobs=20):
  1. P1 = LEN1 (16,384) deterministic token ids; P2 = P1 + LEN2 (1,024) more. Run P1 (max_tokens 1).
  2. replay / restore: reset the GPU prefix cache only (reset_connector=False keeps the UMBP pool), wait for the
     write-through store, so P2's prefix can only come from the pool (an external hit ending at floor(LEN1/128)*128).
  3. Run P2 (max_tokens 32): record tokens and top-20 logprobs per step; p_replay_count prints window_loaded / replay.
Pass criteria (--compare):
  - restore: p_replay_count shows window_loaded=1 and replay tok=0 for P2; replay arm: replay tok=128.
  - restore vs nocache: identical first 32 greedy tokens and mean |delta logprob| of the chosen tokens <= that of
    replay vs nocache (restored KV is the original bytes; replay rebuilds the window from a truncated context).
  - no "[umbp_swa_window] ... failed" lines; UMBP load completed (no recompute fallback).
"""

import json
import os
import sys
import time

W = os.environ.get("VPD_W", "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w")
SCRATCH = os.environ.get("VPD_SCRATCH", "/tmp")
MODEL = "/perf_apps/data/models/DeepSeek-V4.1-Flash"
LEN1 = int(os.environ.get("T6_LEN1", "16384"))
LEN2 = int(os.environ.get("T6_LEN2", "1024"))
OUT_TOKENS = 32


def prompts():
    p1 = [1000 + (i * 7919) % 90000 for i in range(LEN1)]
    p2 = p1 + [1000 + (i * 104729) % 90000 for i in range(LEN2)]
    return p1, p2


def run(arm):
    sys.path.insert(0, os.path.join(W, "instr"))
    os.environ.update(VPD_P_REPLAY_COUNT="1", VPD_P_REPLAY_COUNT_S="5")
    if arm == "restore":
        os.environ["VPD_UMBP_SWA_WINDOW"] = "1"
    import p_replay_count  # noqa: F401
    if arm == "restore":
        import umbp_swa_window  # noqa: F401
    os.environ.update(VLLM_ROCM_USE_AITER="1", VLLM_ROCM_USE_AITER_MOE="1",
                      VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA="True", VLLM_ROCM_QUICK_REDUCE_QUANTIZATION="NONE")
    from vllm import LLM, SamplingParams
    kw = dict(model=MODEL, tokenizer_mode="deepseek_v41", language_model_only=True, moe_backend="aiter",
              attention_config={"indexer_kv_dtype": "mxfp4", "indexer_sparse_logits": True}, block_size=128,
              max_model_len=65536, kv_cache_dtype="fp8_e4m3", engram_config={"cpu_offload": True},
              compilation_config={"cudagraph_mode": "NONE"}, gpu_memory_utilization=0.9, max_num_batched_tokens=32768,
              enable_prefix_caching=arm != "nocache")
    if arm != "nocache":
        kw["kv_transfer_config"] = {
            "kv_connector": "UMBPStoreConnector", "kv_role": "kv_both",
            "kv_connector_extra_config": {"mode": "embedded", "total_capacity_bytes": 32 * 10 ** 9,
                                          "dram_use_hugepages": False}}
    llm = LLM(**kw)
    p1, p2 = prompts()
    llm.generate([{"prompt_token_ids": p1}], SamplingParams(max_tokens=1, temperature=0))
    if arm != "nocache":
        time.sleep(5)  # write-through store completes within a step or two
        llm.reset_prefix_cache(reset_running_requests=False, reset_connector=False)
    sp = SamplingParams(max_tokens=OUT_TOKENS, temperature=0, logprobs=20)
    out = llm.generate([{"prompt_token_ids": p2}], sp)[0].outputs[0]
    rec = {"arm": arm, "tokens": list(out.token_ids),
           "logprobs": [{str(t): lp.logprob for t, lp in step.items()} for step in out.logprobs]}
    time.sleep(6)  # let p_replay_count print its window
    with open(os.path.join(SCRATCH, f"t6-{arm}.json"), "w") as f:
        json.dump(rec, f)
    print(f"T6 {arm}: tokens {rec['tokens'][:8]}... saved", flush=True)


def compare():
    recs = {}
    for arm in ("nocache", "replay", "restore"):
        with open(os.path.join(SCRATCH, f"t6-{arm}.json")) as f:
            recs[arm] = json.load(f)
    ref = recs["nocache"]

    def dev(arm):
        r = recs[arm]
        same = sum(a == b for a, b in zip(r["tokens"], ref["tokens"]))
        diffs = []
        for t, step_r, step_ref in zip(ref["tokens"], r["logprobs"], ref["logprobs"]):
            if str(t) in step_r and str(t) in step_ref:
                diffs.append(abs(step_r[str(t)] - step_ref[str(t)]))
        return same, sum(diffs) / max(len(diffs), 1)

    s_rep, d_rep = dev("replay")
    s_res, d_res = dev("restore")
    print(f"replay : same tokens {s_rep}/{OUT_TOKENS}, mean |dlogprob| {d_rep:.4f}")
    print(f"restore: same tokens {s_res}/{OUT_TOKENS}, mean |dlogprob| {d_res:.4f}")
    ok = s_res == OUT_TOKENS and d_res <= d_rep + 1e-3
    print("T6", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--compare" in sys.argv:
        sys.exit(compare())
    run(os.environ.get("T6_ARM", "restore"))

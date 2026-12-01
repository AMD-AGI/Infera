"""HiCache alignment probe for P7 (uniform-FP8 pools under SGLANG_DSV4_VLLM_KV_LAYOUT=1, P-side HiCache).

yihou, dsv41 SGLang PD, 2026-11-30. In-process sglang.Engine with --enable-hierarchical-cache --hicache-ratio 1.5
(the mandatory P flags) and SGLANG_P7_HICACHE_LOG=1 (overlay memory_pool_host.py logs every DeepSeekV4PagedHostPool
backup/load call with its alignment). Random-token prompts of non-page-multiple lengths; round 1 inserts them
(write-through backups), round 2 re-sends each with a 37-token suffix (device hits), round 3 sends a second set to
push the first set out of the device pool, round 4 re-sends the first set (host hits -> load-back). The uniform
SWA host pool has page_aligned_only=True, so any non-page-multiple SWA transfer raises ValueError in the scheduler.
Usage (inside the container): python3 hicache_probe_p7.py [ServerArgs flags...] --result-dir DIR [--n 24]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path


def main():
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs

    p = argparse.ArgumentParser()
    ServerArgs.add_cli_args(p)
    p.add_argument("--result-dir", required=True)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--min-len", type=int, default=6000)
    p.add_argument("--max-len", type=int, default=30000)
    p.add_argument("--seed", type=int, default=20261130)
    ns = p.parse_args()
    sa = ServerArgs.from_cli_args(ns)
    out = Path(ns.result_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(ns.seed)

    def mk(n):
        res = []
        for _ in range(n):
            L = rng.randint(ns.min_len, ns.max_len)
            if L % 256 == 0:
                L += 7
            res.append([rng.randint(1000, 100000) for _ in range(L)])
        return res

    set_a, set_b = mk(ns.n), mk(ns.n)
    sp = dict(max_new_tokens=8, temperature=0.0, ignore_eos=True)
    engine = sgl.Engine(server_args=sa)
    log = dict(server_args=dict(page_size=sa.page_size, hicache_ratio=sa.hicache_ratio,
                                enable_hierarchical_cache=sa.enable_hierarchical_cache,
                                max_total_tokens=sa.max_total_tokens), rounds=[])
    try:
        def run(name, prompts):
            t0 = time.perf_counter()
            res = []
            for i in range(0, len(prompts), 4):
                outs = engine.generate(input_ids=prompts[i : i + 4], sampling_params=sp)
                res += outs
            cached = [o["meta_info"].get("cached_tokens") for o in res]
            details = [o["meta_info"].get("cached_tokens_details") for o in res]
            r = dict(name=name, n=len(prompts), lens=[len(x) for x in prompts], cached_tokens=cached,
                     cached_details=details, s=round(time.perf_counter() - t0, 2),
                     out_ids_head=[o.get("output_ids", [])[:8] for o in res[:4]])
            log["rounds"].append(r)
            print("[probe]", name, "cached", cached, flush=True)

        run("r1_insert_A", set_a)
        run("r2_reuse_A_suffix37", [x + [rng.randint(1000, 100000) for _ in range(37)] for x in set_a])
        run("r3_insert_B", set_b)
        run("r4_reuse_B", set_b)
        run("r5_reuse_A_after_B", set_a)
        run("r6_reuse_A_again_suffix101", [x + [rng.randint(1000, 100000) for _ in range(101)] for x in set_a])
        log["ok"] = True
    except Exception as e:  # noqa: BLE001
        log["ok"] = False
        log["error"] = repr(e)
        print("[probe] ERROR", repr(e), flush=True)
    finally:
        (out / "result.json").write_text(json.dumps(log, indent=1))
        engine.shutdown()
    return 0 if log.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())

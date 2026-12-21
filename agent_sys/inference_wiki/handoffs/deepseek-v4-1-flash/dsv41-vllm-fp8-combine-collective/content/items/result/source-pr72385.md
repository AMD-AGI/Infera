
### Result

Tests on commit 938ddf9691f0f6405e519dbc7a83d3cd0b11f0dd (MI355X gfx950, 4 GPUs; the vLLM ROCm nightly image of main 44d15cc43 with this PR's files mounted over the installed package):

```
$ python3 -m pytest -p no:cacheprovider -q -rfEs tests/distributed/test_moe_fp8_combine.py
8 passed, 3 warnings in 51.24s
```

`ruff check` and `ruff format --check` (ruff 0.17.2) pass on the changed files.

- `test_dequant_sum` (1 GPU): the local math for 2, 3, 4 and 8 simulated ranks with uneven and empty token counts, against the exact fp32 sum and the bound above.
- `test_fp8_combine` (2 and 4 GPUs through a real `CudaCommunicator`; sizes `[96, 96]`, `[5, 70]`, `[0, 12]`, `[16, 1, 0, 40]`):
  - Off by default: `moe_combine` is bit-identical to `reduce_scatterv`.
  - Opted in, eager: within the bound of the exact sum and of the bf16 `reduce_scatterv`.
  - Captured in a CUDA graph and replayed with new inputs into a preallocated output: within the bound, and bit-identical to an eager call on the same inputs.
  - With `VLLM_BATCH_INVARIANT=1`, opting in does not change the result.

The AITER precedence is enforced by branch order in `_reduce_scatterv` and is not covered by a unit test here: reaching it needs an AITER custom all-reduce communicator inside a FULL CUDA graph capture.

Collective time with this PR's code (commit 938ddf9691, same image as the tests), through `CudaCommunicator.moe_combine`: MI355X, 2 ranks on one node, hidden 5120, bf16, uniform sizes, CUDA events over 50 iterations. Eager = one call per iteration; graph = 10 calls captured and replayed. Two back-to-back runs agree within 2.4%; the table shows the first.

| tokens per rank | bf16 reduce-scatter eager / graph (µs) | FP8 combine eager / graph (µs) |
|---|---|---|
| 64 | 34.1 / 34.2 | 64.1 / 22.1 |
| 512 | 120.1 / 119.1 | 82.1 / 78.5 |
| 1536 | 336.8 / 336.2 | 191.4 / 189.5 |
| 4096 | 840.7 / 843.4 | 454.2 / 452.6 |
| 16384 | 3373.8 / 3379.6 | 1758.6 / 1756.9 |

Compared with the earlier table for a2e9f8a (which quantized and sent the rank's own rows too), the unchanged bf16 path measured 1.9–3.0% slower on this node, while FP8 ÷ bf16 dropped at every size from 512 tokens up, e.g. 0.550 → 0.521 at 16384 tokens.

from tests.distributed.eplb_utils import distributed_run, set_env_vars_and_device
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.parallel_state import get_world_group

H = 5120

def timeit(fn, iters=50):
    for _ in range(5): fn()
    torch.accelerator.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.accelerator.synchronize()
    return s.elapsed_time(e) / iters * 1000

def worker(env, ws):
    set_env_vars_and_device(env)
    g = get_world_group()
    with set_current_vllm_config(VllmConfig()):
        comm = CudaCommunicator(g.cpu_group, g.device, g.device_group, unique_name="moe")
    for per_rank in (64, 512, 1536, 4096, 16384):
        sizes = [per_rank] * ws
        x = torch.randn(sum(sizes), H, dtype=torch.bfloat16, device=g.device)
        out = torch.empty(per_rank, H, dtype=torch.bfloat16, device=g.device)
        fn = lambda: comm.moe_combine(x, sizes, out)
        res = {}
        for name, flag in (("rs_bf16", "0"), ("fp8", "1")):
            os.environ["VLLM_MOE_AG_RS_FP8_COMBINE"] = flag
            res[name + "_eager"] = timeit(fn)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(10): fn()
            res[name + "_graph"] = timeit(graph.replay, 10) / 10
        if comm.rank_in_group == 0:
            print(f"tokens/rank {per_rank}: " + ", ".join(f"{k} {v:.1f} us" for k, v in res.items()))

if __name__ == "__main__":
    distributed_run(worker, 2)
```
</details>

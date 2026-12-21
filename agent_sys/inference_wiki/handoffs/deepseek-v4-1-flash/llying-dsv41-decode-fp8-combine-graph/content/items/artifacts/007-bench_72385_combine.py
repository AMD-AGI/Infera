import os, torch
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

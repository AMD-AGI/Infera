"""Prefill load for scripts/psweep.sh. Cells: "16k" = 200 fresh 16,384-token prompts a rank, 16 at a time; "100k+4k" = 24 contexts
of 100k tokens a rank, sent once (not measured), then 40 turns of each with a fresh 4,096-token suffix, all 24 at a time.
max_tokens 1. Same prompts for every server and phase. cells.csv: cell,t_start,t_end,ok,failed (measured part only)."""
import argparse, asyncio, json, random, time
import aiohttp
ap = argparse.ArgumentParser()
for a in ("--url", "--model", "--out", "--cells"): ap.add_argument(a, required=True)
ap.add_argument("--ranks", type=int, default=2); args = ap.parse_args()
k = lambda s: int(float(s[:-1]) * 1000) if s.endswith("k") else int(s)
def toks(seed, n): r = random.Random(seed); return [r.randrange(1000, 100000) for _ in range(n)]
async def one(sess, rank, ids):
    body = json.dumps({"model": args.model, "prompt": ids, "max_tokens": 1, "temperature": 0, "ignore_eos": True}).encode()
    try:
        async with sess.post(args.url + "/v1/completions", data=body, headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)}) as r:
            await r.read(); return r.status == 200
    except Exception as e: print("request failed", repr(e), flush=True); return False
async def drive(sess, rank, prompts, conc):
    sem = asyncio.Semaphore(conc)
    async def f(p):
        async with sem: return await one(sess, rank, p())
    return await asyncio.gather(*(f(p) for p in prompts))
async def main():
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=3600)) as sess:
        await asyncio.gather(*(drive(sess, r, [lambda i=i: toks(9000 + 100 * r + i, 9000) for i in range(16)], 8) for r in range(args.ranks)))  # compile
        for ci, cell in enumerate(args.cells.split(",")):
            if "+" in cell:
                L, S = (k(x) for x in cell.split("+")); base = {(r, i): toks(10**6 * (ci + 1) + 1000 * r + i, L) for r in range(args.ranks) for i in range(24)}
                await asyncio.gather(*(drive(sess, r, [lambda i=i: base[r, i] for i in range(24)], 24) for r in range(args.ranks)))
                work = {r: [lambda i=i, t=t: base[r, i] + toks(10**7 * (ci + 1) + 10**4 * t + 100 * r + i, S) for t in range(40) for i in range(24)] for r in range(args.ranks)}; conc = 24
            else:
                L = 16384 if cell == "16k" else k(cell); conc = 16
                work = {r: [lambda i=i: toks(10**8 * (ci + 1) + 10**4 * r + i, L) for i in range(200)] for r in range(args.ranks)}
            t0 = time.time(); res = await asyncio.gather(*(drive(sess, r, work[r], conc) for r in range(args.ranks))); t1 = time.time()
            ok = sum(map(sum, res)); n = sum(map(len, res))
            open(args.out, "a").write(f"{cell},{t0:.3f},{t1:.3f},{ok},{n - ok}\n"); print(cell, f"{t1 - t0:.1f} s", ok, n - ok, flush=True); await asyncio.sleep(5)
asyncio.run(main())

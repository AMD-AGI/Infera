#!/usr/bin/env python3
"""Real-text decode capture for the MoE routing + indexer worksets (forge2, 2026-12-03).

Whole in-process SGLang engine (sglang.Engine, as maintainer/inproc_bench_20261125/sglang_inproc/bench/infer_engine.py; no
HTTP, no PD) with the D engine's flags (v226nq cmd_d0.txt: TP4, attn-DP4, EP4, DSPARK block 5; CUDA graphs OFF so the
Python hooks see the real tensors) and real AgentX prompts (HF semianalysisai/cc-traces-weka-062126 from the cluster-1
NFS hf_home). The hooks are kit/capture/sitecustomize.py (PYTHONPATH + MAINTAINER_KFCAP_DIR set by ctr_kfcap.sh).

Each wave = N requests of exactly L real-text tokens (different trace text per request), run twice:
  1. max_new_tokens 1  -> the prefill (radix cache keeps the prefixes)
  2. staggered max_new_tokens, ignore_eos -> nearly pure decode (prefix hits); request i of the wave stops after
     base + step * (i // dp) tokens, so the per-rank batch walks down through every size from N/dp to 1 and each size
     lasts several decode steps (~3.5 accepted tokens per step with DSPARK block 5).
Waves (default): routing  L 8192 x 160 requests (per-rank batch 40 -> 1); indexer L 32768 x 160, 131072 x 64,
307200 x 24 (per-rank 40 / 16 / 6 -> 1). Writes kfcap_engine.json (waves, timing) into the capture dir.

usage: kfcap_engine.py --out DIR --hf-home DIR [--waves L:N,L:N,...] [--osl-step 24] -- <engine flags>
"""
import argparse
import glob
import json
import pathlib
import random
import sys
import time

DS = "datasets--semianalysisai--cc-traces-weka-062126"


def _strings(v, acc, depth=0):
    if isinstance(v, str):
        if len(v) > 32:
            acc.append(v)
    elif isinstance(v, dict) and depth < 6:
        for x in v.values():
            _strings(x, acc, depth + 1)
    elif isinstance(v, (list, tuple)) and depth < 6:
        for x in v:
            _strings(x, acc, depth + 1)
    return acc


def load_texts(hf_home, limit=4000):
    """Every text field of the trace rows (format-agnostic: parquet / jsonl / json / arrow files of the dataset)."""
    roots = [pathlib.Path(hf_home) / "hub" / DS, pathlib.Path(hf_home) / "datasets"]
    files = []
    for r in roots:
        for ext in ("parquet", "jsonl", "json", "arrow"):
            files += [pathlib.Path(p) for p in glob.glob(str(r / "**" / f"*.{ext}"), recursive=True)
                      if "cc-traces-weka-062126" in p or r.name == DS]
    texts = []
    for f in sorted(set(files)):
        try:
            if f.suffix == ".parquet":
                import pyarrow.parquet as pq
                rows = pq.read_table(f).to_pylist()
            elif f.suffix == ".arrow":
                import pyarrow as pa
                with pa.memory_map(str(f)) as src:
                    try:
                        rows = pa.ipc.open_stream(src).read_all().to_pylist()
                    except pa.ArrowInvalid:
                        rows = pa.ipc.open_file(src).read_all().to_pylist()
            elif f.suffix == ".jsonl":
                rows = [json.loads(x) for x in open(f) if x.strip()]
            else:
                d = json.load(open(f))
                rows = d if isinstance(d, list) else [d]
        except Exception as exc:   # one unreadable file does not stop the capture
            print(f"skip {f}: {exc!r}", flush=True)
            continue
        for row in rows:
            s = "\n".join(_strings(row, []))
            if len(s) > 2000:
                texts.append(s)
            if len(texts) >= limit:
                return texts, [str(x) for x in files]
    return texts, [str(x) for x in files]


def main():
    argv = sys.argv[1:]
    own, eng = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf-home", required=True)
    ap.add_argument("--waves", default="8192:160,32768:160,131072:64,307200:24")
    ap.add_argument("--osl-base", type=int, default=16)
    ap.add_argument("--osl-step", type=int, default=12)
    ap.add_argument("--dp", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(own)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    ServerArgs.add_cli_args(p)
    sa = ServerArgs.from_cli_args(p.parse_args(eng))
    tok = AutoTokenizer.from_pretrained(sa.tokenizer_path or sa.model_path, trust_remote_code=True)
    texts, files = load_texts(a.hf_home)
    print(f"{len(texts)} trace texts from {len(files)} files", flush=True)
    if not texts:
        print("no AgentX trace text found under the hf_home: refusing to fall back to random tokens", file=sys.stderr)
        return 3
    rng = random.Random(a.seed)
    rng.shuffle(texts)
    stream = []           # one long token stream of real text; requests take disjoint windows of it
    need = max(int(L) * int(n) for L, n in (w.split(":") for w in a.waves.split(",")))
    i = 0
    while len(stream) < need and i < 50 * len(texts):
        stream += tok(texts[i % len(texts)], add_special_tokens=False)["input_ids"]
        i += 1
    print(f"token stream {len(stream)} (need {need})", flush=True)
    t0 = time.perf_counter()
    engine = sgl.Engine(server_args=sa)
    log = {"engine_args": eng, "startup_s": time.perf_counter() - t0, "dataset_files": files[:50], "waves": []}
    try:
        for w in a.waves.split(","):
            L, n = (int(x) for x in w.split(":"))
            off = rng.randrange(0, max(1, len(stream) - L * n))
            ids = [stream[(off + k * L) % len(stream):][:L] for k in range(n)]
            ids = [x if len(x) == L else (x + stream)[:L] for x in ids]
            rec = {"L": L, "n": n}
            t = time.perf_counter()
            engine.generate(input_ids=ids, sampling_params={"temperature": 0.0, "max_new_tokens": 1})
            rec["prefill_s"] = time.perf_counter() - t
            sps = [{"temperature": 0.0, "ignore_eos": True,
                    "max_new_tokens": a.osl_base + a.osl_step * (k // a.dp)} for k in range(n)]
            t = time.perf_counter()
            engine.generate(input_ids=ids, sampling_params=sps)
            rec["decode_s"] = time.perf_counter() - t
            log["waves"].append(rec)
            print(f"wave L={L} n={n}: prefill {rec['prefill_s']:.0f}s decode {rec['decode_s']:.0f}s", flush=True)
            (out / "kfcap_engine.json").write_text(json.dumps(log, indent=1))
    finally:
        engine.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

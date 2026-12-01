#!/usr/bin/env python3
"""Minimal GSM8K accuracy check through an OpenAI-compatible chat endpoint (stdlib only).
Usage: gsm8k_acc.py --data gsm8k_test.jsonl --url http://127.0.0.1:8000 --n 200 --shots 5 --par 32 --out result.json"""
import argparse, json, re, concurrent.futures as cf, urllib.request, time
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--n", type=int, default=200); ap.add_argument("--shots", type=int, default=5)
ap.add_argument("--par", type=int, default=32); ap.add_argument("--out", default=None)
ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.data) if l.strip()]
shots, test = rows[:a.shots], rows[a.shots:a.shots + a.n]
def num(s):
    s = s.replace(",", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return m[-1] if m else None
def gold(r): return num(r["answer"].split("####")[-1])
fs = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in shots)
def ask(r):
    body = {"model": a.model, "temperature": 0, "max_tokens": 512,
            "messages": [{"role": "user", "content": fs + f"Question: {r['question']}\nAnswer:"}]}
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        out = json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"] or ""
    except Exception as e:
        return None, str(e)[:200]
    tail = out.split("####")[-1] if "####" in out else out
    return num(tail), out[-300:]
t0 = time.time()
with cf.ThreadPoolExecutor(a.par) as ex:
    res = list(ex.map(ask, test))
ok = sum(1 for (p, _), r in zip(res, test) if p is not None and gold(r) is not None and float(p) == float(gold(r)))
inval = sum(1 for p, _ in res if p is None)
summ = {"n": len(test), "correct": ok, "accuracy": ok / max(1, len(test)), "invalid": inval, "seconds": round(time.time() - t0, 1)}
print(json.dumps(summ))
if a.out:
    json.dump({"summary": summ, "samples": [{"gold": gold(r), "pred": p, "tail": t} for (p, t), r in zip(res[:20], test[:20])]}, open(a.out, "w"), indent=1)

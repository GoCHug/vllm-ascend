#!/usr/bin/env python3
"""稳态性能测量：固定 prompt、max_tokens=64、temperature=0，串行 5 次。"""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "glm"
TAG = sys.argv[2] if len(sys.argv) > 2 else "run"
PROMPT = ("用三句话介绍华为昇腾NPU的架构特点，并说明它和GPU在编程模型上的主要差异。")
N = 5
MAXTOK = 64

out = []
for i in range(N):
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MAXTOK,
            "temperature": 0,
        }
    ).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    ct = resp.get("usage", {}).get("completion_tokens", 0)
    out.append((dt, ct))
    print(f"[{TAG}] run{i+1}: total={dt:.3f}s completion_tokens={ct} tok/s={ct/dt if dt else 0:.2f}", flush=True)

if out:
    avg = sum(d for d, _ in out) / len(out)
    toks = sum(c for _, c in out) / len(out)
    print(f"[{TAG}] AVG total={avg:.3f}s tokens={toks:.1f} tok/s={toks/avg if avg else 0:.2f}", flush=True)

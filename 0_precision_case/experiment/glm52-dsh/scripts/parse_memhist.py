#!/usr/bin/env python3
"""解析 torch_npu 的 memory snapshot pickle：
  1) 找出指定 requested_size 的块（默认 73728 = 我们的 tiling）
  2) 打印该地址上的 alloc/free 序列 + 关键业务帧
用法: python3 parse_memhist.py <snapshot.pickle> [requested_size]
"""
import pickle
import sys

path = sys.argv[1]
want = int(sys.argv[2]) if len(sys.argv) > 2 else 73728

d = pickle.load(open(path, "rb"))
segs = d.get("segments") or []
tr = d.get("device_traces") or []
flat = [e for seg in tr for e in seg] if tr and isinstance(tr[0], list) else tr
print(f"事件总数={len(flat)}  blocks={sum(len(s.get('blocks', [])) for s in segs)}")

targets = [(b["address"], b.get("size"), b.get("state")) for s in segs for b in s.get("blocks", [])
           if (b.get("requested_size") or b.get("size")) == want]
print(f"requested_size={want} 的块: {[(hex(a), sz, st) for a, sz, st in targets]}")
if not targets:
    sys.exit(0)

A = targets[0][0]
print(f"\n=== 地址 0x{A:x} 上的历史事件")
for e in [x for x in flat if x.get("addr") is not None and int(x["addr"]) == A]:
    hint = ""
    for f in (e.get("frames") or []):
        fn = str(f.get("filename", ""))
        if any(k in fn for k in ("vllm_ascend", "device_op", "sfa_v1", "torch/_ops", "aten")):
            hint = f"{fn.split('/')[-1]}:{f.get('line')} {f.get('name')}"
            break
    print(f"  {e.get('action'):15s} size={e.get('size'):>7}  {hint[:100]}")

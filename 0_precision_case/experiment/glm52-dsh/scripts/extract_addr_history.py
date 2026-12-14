"""从 msmemscope dump 里抽出"tiling 地址"的分配/释放历史（地址级证据，profiling 里看不到）。"""
import csv
import sys

path = sys.argv[1]
base = int(sys.argv[2], 16)
hi = base + 73728
rows = []
with open(path, newline="", errors="ignore") as f:
    for r in csv.DictReader(f):
        ev = r.get("Event") or ""
        if ev not in ("MALLOC", "FREE", "ACCESS"):
            continue
        attr = r.get("Attr") or ""
        if "addr:" not in attr:
            continue
        try:
            addr = int(attr.split("addr:")[1].split(",")[0], 16)
            size = int(attr.split("size:")[1].split(",")[0])
        except Exception:
            continue
        # 覆盖关系：分配块与 tiling 区间有交集
        if not (addr < hi and addr + max(size, 1) > base):
            continue
        ts = r.get("Timestamp(ns)") or "0"
        rows.append((int(ts), ev, r.get("Event Type") or "", r.get("Name") or "", addr, size))

rows.sort()
print("ts_rel_ms,event,rw,op,addr,size")
t0 = rows[0][0] if rows else 0
for ts, ev, rw, name, addr, size in rows:
    print(f"{(ts - t0) / 1e6:.3f},{ev},{rw},{name},0x{addr:x},{size}")

import csv
import sys
from collections import Counter, defaultdict

path, base_hex = sys.argv[1], sys.argv[2]
base = int(base_hex, 16)
size = 73728
lo, hi = base, base + size

rows = []
with open(path, newline="", errors="ignore") as f:
    for r in csv.DictReader(f):
        if r.get("Event") != "ACCESS":
            continue
        try:
            ptr = int(r["Ptr"], 16)
        except Exception:
            continue
        if not (ptr < hi and ptr + 4096 > lo):
            continue
        rows.append((int(r["Timestamp(ns)"]), r["Event Type"], r["Name"], ptr, r.get("Attr", "")))

rows.sort()
print(f"落在 tiling block [{base_hex}, +{size}) 内的 ACCESS 事件: {len(rows)}\n")

cnt = Counter((r[1], r[2]) for r in rows)
print("=== 按 (读写, 算子) 汇总")
for (rw, name), c in cnt.most_common():
    print(f"  {rw:6s} x{c:<4d} {name[:70]}")

print("\n=== 时间线（前 30 条）")
t0 = rows[0][0] if rows else 0
for ts, rw, name, ptr, attr in rows[:30]:
    print(f"  {(ts - t0) / 1e6:>10.3f} ms  {rw:6s} 0x{ptr:x}  {name[:58]}")

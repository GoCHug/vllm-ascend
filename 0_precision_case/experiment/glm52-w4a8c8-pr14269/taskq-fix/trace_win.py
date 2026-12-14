import csv, sys

path, lo_ms, hi_ms = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
ev = []
with open(path, newline="", errors="ignore") as f:
    for row in csv.DictReader(f):
        e = row.get("Event") or ""
        n = row.get("Name") or ""
        if not e.startswith("KERNEL"):
            continue
        if not any(k in n for k in ("ConcatD", "KvQuantSparseFlashAttention", "batch_matmul_transpose")):
            continue
        try:
            ts = int(row.get("Timestamp(ns)"))
        except Exception:
            continue
        kind = "cat" if "ConcatD" in n else ("SFA" if "KvQuant" in n else "bmm")
        ev.append((ts, kind, (row.get("Event Type") or "").replace("KERNEL_", ""), n))
ev.sort()
t0 = ev[0][0]
lo, hi = t0 + lo_ms * 1e6, t0 + hi_ms * 1e6
print("%12s  %5s  %-14s %s" % ("rel_ms", "kern", "event", "name"))
for ts, k, et, n in ev:
    if not (lo <= ts <= hi):
        continue
    print("%12.3f  %5s  %-14s %s" % ((ts - t0) / 1e6, k, et, n[:46]))

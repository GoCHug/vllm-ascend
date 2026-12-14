import csv, sys

path = sys.argv[1]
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
        et = row.get("Event Type") or ""
        kind = "cat" if "ConcatD" in n else ("SFA" if "KvQuant" in n else "bmm")
        ev.append((ts, kind, et, n))
ev.sort()
t0 = next(t for t, k, et, n in ev if k == "cat" and et == "KERNEL_EXECUTE_START")
print("%12s  %5s  %-22s %s" % ("rel_ms", "kern", "event", "name"))
cnt = {"cat": 0, "SFA": 0, "bmm": 0}
for ts, k, et, n in ev:
    if k == "bmm" and cnt["bmm"] >= 3:
        break
    if et == "KERNEL_EXECUTE_END":
        continue
    if k in ("cat", "SFA") and cnt[k] >= 3:
        continue
    print("%12.3f  %5s  %-22s %s" % ((ts - t0) / 1e6, k, et.replace("KERNEL_", ""), n[:52]))
    if et == "KERNEL_LAUNCH":
        cnt[k] += 1

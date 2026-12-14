import csv, sys

path = sys.argv[1]
rows = []
with open(path, newline="", errors="ignore") as f:
    for r in csv.DictReader(f):
        n = r.get("kernel_name") or ""
        if not any(k in n for k in ("ConcatD", "KvQuantSparseFlashAttention", "batch_matmul_transpose")):
            continue
        try:
            st = float(r["task_start(us)"])
            sp = float(r["task_stop(us)"])
        except Exception:
            continue
        kind = "cat" if "ConcatD" in n else ("SFA" if "KvQuant" in n else "bmm")
        rows.append((st, sp, kind, n))
rows.sort()
if not rows:
    print("no rows")
    raise SystemExit
t0 = rows[0][0]
print("%12s %10s  %-5s %s" % ("start_ms", "dur_us", "kern", "name"))
shown = 0
for st, sp, k, n in rows:
    print("%12.3f %10.1f  %-5s %s" % ((st - t0) / 1000.0, sp - st, k, n[:44]))
    shown += 1
    if shown >= 26:
        break

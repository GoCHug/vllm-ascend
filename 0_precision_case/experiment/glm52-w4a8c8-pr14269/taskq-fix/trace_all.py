import csv, sys

path, lo_ms, hi_ms = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
ev = []
with open(path, newline="", errors="ignore") as f:
    for r in csv.DictReader(f):
        e = r.get("Event") or ""
        if not e.startswith("KERNEL"):
            continue
        try:
            ts = int(r.get("Timestamp(ns)"))
        except Exception:
            continue
        ev.append((ts, (r.get("Event Type") or "").replace("KERNEL_", ""), r.get("Name") or ""))
ev.sort()
t0 = ev[0][0]
lo, hi = t0 + lo_ms * 1e6, t0 + hi_ms * 1e6
print("%12s %-14s %s" % ("rel_ms", "event", "name"))
for ts, et, n in ev:
    if lo <= ts <= hi and et != "EXECUTE_END":
        print("%12.3f %-14s %s" % ((ts - t0) / 1e6, et, n[:56]))

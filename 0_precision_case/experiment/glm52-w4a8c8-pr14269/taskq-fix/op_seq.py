import csv, sys

path = sys.argv[1]
pat = ("aten.cat", "aten.copy_", "batch_matmul", "kv_quant", "sparse_flash", "mla_forward")
ev = []
with open(path, newline="", errors="ignore") as f:
    for r in csv.DictReader(f):
        if r.get("Event") != "OP_LAUNCH":
            continue
        n = r.get("Name") or ""
        if not any(k in n for k in pat):
            continue
        et = r.get("Event Type") or ""
        try:
            ts = int(r.get("Timestamp(ns)"))
        except Exception:
            continue
        ev.append((ts, et, n))
ev.sort()
print("匹配事件数:", len(ev))
if not ev:
    raise SystemExit
# 找第一段密集区（首请求）：以 mla_forward 首次出现为锚点
idx = next((i for i, (t, e, n) in enumerate(ev) if "mla_forward" in n and e.endswith("START")), 0)
lo = max(0, idx - 6)
t0 = ev[lo][0]
print("%12s %-8s %s" % ("rel_ms", "event", "name"))
for ts, et, n in ev[lo:lo + 22]:
    print("%12.3f %-8s %s" % ((ts - t0) / 1e6, et.split("_")[-1], n[:64]))

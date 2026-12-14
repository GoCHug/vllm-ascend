import csv
import sys

path = sys.argv[1]
base = int(sys.argv[2], 16)
hi = base + 73728

seen = {}
with open(path, newline="", errors="ignore") as f:
    for r in csv.DictReader(f):
        if r.get("Event") != "ACCESS":
            continue
        try:
            ptr = int(r["Ptr"], 16)
        except Exception:
            continue
        if not (base <= ptr < hi):
            continue
        attr = r.get("Attr") or ""
        aid = attr.split("allocation_id:")[1].split(",")[0] if "allocation_id:" in attr else "?"
        key = (r["Event Type"], r["Name"], aid)
        seen.setdefault(key, []).append((ptr, attr))

for (rw, name, aid), items in seen.items():
    print(f"{rw} x{len(items)}  {name}  allocation_id={aid}")
    print(f"    attr: {items[0][1]}")
    print(f"    地址: {', '.join(hex(p) for p, _ in items[:8])}")

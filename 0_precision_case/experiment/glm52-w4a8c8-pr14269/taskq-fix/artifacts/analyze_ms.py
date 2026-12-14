import csv, re, sys
path = sys.argv[1]
TARGET = {73728, 74240}
rows = []
with open(path, newline="") as f:
    r = csv.DictReader(f)
    for row in r:
        if row["Event"] not in ("MALLOC", "FREE"):
            continue
        attr = row["Attr"] or ""
        m = re.search(r"size:(\d+)", attr)
        size = int(m.group(1)) if m else None
        rows.append((int(row["Timestamp(ns)"]), row["Event"], row["Ptr"], size, (row.get("Call Stack(Python)") or "")))
print("alloc/free rows:", len(rows))
cand = [x for x in rows if x[3] in TARGET]
print("size in {73728,74240}:", len(cand))
for x in cand[:4]:
    print(" ", x[0], x[1], x[2], x[3], x[4][:400].replace("\n", " | "))

import csv, re, sys
path = sys.argv[1]
rows = []
with open(path, newline="") as f:
    for row in csv.DictReader(f):
        if row["Event"] not in ("MALLOC", "FREE"):
            continue
        m = re.search(r"size:(\d+)", row["Attr"] or "")
        try:
            addr = int(row["Ptr"], 16)
        except Exception:
            continue
        rows.append([int(row["Timestamp(ns)"]), row["Event"], addr, int(m.group(1)) if m else None,
                     row.get("Call Stack(Python)") or ""])
rows.sort(key=lambda x: x[0])
print("rows:", len(rows))

# 我们的 static tiling：size 74240，调用栈在 sfa_v1.py(1357)（即 torch.ops._C_ascend.batch_matmul_transpose 那一行）
tiling = [r for r in rows if r[1] == "MALLOC" and r[3] == 74240 and "sfa_v1.py(1357)" in r[4]]
print("tiling-static MALLOC (74240 @1357):", len(tiling))
for r in tiling[:3]:
    print("  ", r[0], hex(r[2]), r[3])
if not tiling:
    # 退而求其次：任何 74240 且栈含 1356/1357
    tiling = [r for r in rows if r[1] == "MALLOC" and r[3] == 74240 and ("(1357)" in r[4] or "(1356)" in r[4])]
    print("fallback:", len(tiling), [(hex(x[2]), x[3]) for x in tiling[:3]])
    if not tiling:
        sys.exit(0)

lo = tiling[0][2]; hi = lo + 74240
print(f"\\n=== target {hex(lo)}..{hex(hi)} ===")
hits = [r for r in rows if r[3] and not (r[2] + r[3] <= lo or r[2] >= hi)]
print("overlapping events:", len(hits))
seen = set()
for r in hits[:15]:
    key = (r[1], r[2], r[3], r[4][:120])
    if key in seen: continue
    seen.add(key)
    print(f"  ts={r[0]} {r[1]} {hex(r[2])} size={r[3]}")
    print("     stack:", r[4][:260].replace("\\n", " | "))

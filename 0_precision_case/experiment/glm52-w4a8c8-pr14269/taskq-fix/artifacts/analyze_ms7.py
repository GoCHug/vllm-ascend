import csv, re, sys
path, tgt_hex = sys.argv[1], sys.argv[2]
LO = int(tgt_hex, 16); HI = LO + 73728
rows = []
with open(path, newline="") as f:
    for row in csv.DictReader(f):
        if row["Event"] not in ("MALLOC","FREE"): continue
        m = re.search(r"size:(\d+)", row["Attr"] or "")
        if not m: continue
        try: a = int(row["Ptr"], 16)
        except Exception: continue
        rows.append((int(row["Timestamp(ns)"]), row["Event"], a, int(m.group(1)), row.get("Call Stack(Python)") or ""))
rows.sort()
t0 = next((r[0] for r in rows if r[1]=="MALLOC" and "_v_up_proj" in r[4]), None)
print("first _v_up_proj alloc ts =", t0)
over = [r for r in rows if r[3] and not (r[2]+r[3] <= LO or r[2] >= HI)]
print("overlapping total:", len(over))
after = [r for r in over if t0 and r[0] > t0]
print("overlapping AFTER our static was created:", len(after))
seen=set()
for r in after:
    k=(r[1], r[2], r[3])
    if k in seen: continue
    seen.add(k)
    print(f"  ts={r[0]} {r[1]} {hex(r[2])} size={r[3]}")
    print("     ", r[4][:230].replace("\n"," | "))
    if len(seen) >= 6: break

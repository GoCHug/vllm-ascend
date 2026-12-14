#!/usr/bin/env python3
"""分析 t0/t1 快照：证明 72KB tiling buffer 在 host 写完(kernel 下发前)与 kernel 下发时刻之间被整块覆盖。"""
import glob
import os
import struct
import sys

import numpy as np

BYTES = 73728


def bf16(v):
    return struct.unpack("<f", struct.pack("<I", v << 16))[0]


def runs_of(idx):
    out = []
    s = prev = idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            out.append((s, prev))
            s = i
        prev = i
    out.append((s, prev))
    return out


def main(d):
    pairs = sorted(glob.glob(os.path.join(d, "bmt_dump_t0_*.bin")))
    if not pairs:
        print("no dumps found")
        return
    for p0 in pairs:
        key = os.path.basename(p0)[len("bmt_dump_t0_"):-4]
        p1 = os.path.join(d, f"bmt_dump_t1_{key}.bin")
        if not os.path.exists(p1):
            continue
        t0 = open(p0, "rb").read()
        t1 = open(p1, "rb").read()
        n = min(len(t0), len(t1))
        diff = [i for i in range(n) if t0[i] != t1[i]]
        print(f"=== pid_idx={key}  size={n}")
        print(f"    t0 内容: {len(set(t0))} 种字节值, 最常见={np.bincount(np.frombuffer(t0, np.uint8), minlength=256).argmax()} (0xAB=171 表示我们的填充图案)")
        print(f"    t1 内容: {len(set(t1))} 种字节值")
        print(f"    变化字节: {len(diff)}/{n} = {100.0*len(diff)/n:.2f}%")
        if not diff:
            print("    -> 未被覆盖")
            continue
        rr = runs_of(diff)
        print(f"    变化区间: {len(rr)} 段, 覆盖 {diff[0]}..{diff[-1]}")
        print(f"    前 5 段: {rr[:5]}")
        a = diff[0]
        print(f"    t0[%d:%d] = {t0[a:a+32].hex()}" % (a, a + 32))
        print(f"    t1[%d:%d] = {t1[a:a+32].hex()}" % (a, a + 32))
        vals = [bf16(v) for v in struct.unpack("<" + "H" * 32, t1[a:a + 64])]
        print(f"    t1 该处按 bf16 解码: {[f'{v:.3g}' for v in vals[:12]]}")
        print(f"    t1 该处 |值| 范围: {min(abs(v) for v in vals):.3g} ~ {max(abs(v) for v in vals):.3g}")
    print("\n结论: t0 = host 写完 tiling 后的状态（整块 0xAB 图案 + 本 slot 72B tiling）；")
    print("      t1 = kernel 下发时刻的状态；两者差异即为『被覆盖』的直接证据。")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")

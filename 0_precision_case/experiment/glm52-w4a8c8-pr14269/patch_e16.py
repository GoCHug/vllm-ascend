#!/usr/bin/env python3
"""E16: 内容探针 —— 看 x 在"算子执行前(设备序)"与"算子执行后"是否被改写。
_xpre  = x.clone()  (排队拷贝，设备序上紧随 SFA，代表算子应看到的内容)
算子调用 + torch.npu.synchronize()
_xpost = x.clone()  (设备序上在算子之后)
若 ndiff(_xpre,_xpost) > 0 ⇒ 有别人在改写 x 的 buffer（复用/覆盖实锤）
若 _xpre 本身就是 NaN ⇒ SFA 侧就没写对
"""
import sys
p = sys.argv[1]
s = open(p).read()
if "E16_PROBE" in s:
    print("already patched"); sys.exit(0)

helper = '''
def _e16_probe(x, w, res, ntok):
    """E16 内容探针（只读；E16_PROBE=1 生效，每 rank 最多 60 行）。"""
    import os
    if os.environ.get("E16_PROBE") != "1":
        return
    try:
        import torch
        dev = torch.npu.current_device()
        path = "/tmp/e16_%d.log" % dev
        if os.path.exists(path) and os.path.getsize(path) > 60000:
            return
        xpre = x.clone()          # 设备序：SFA 之后、算子之前
        res_ref = torch.empty_like(res)
        torch.ops._C_ascend.batch_matmul_transpose(x, w, res_ref)
        torch.npu.synchronize()
        xpost = x.clone()         # 设备序：算子之后
        nd = (xpre != xpost).sum().item()
        with open(path, "a") as f:
            f.write("tok=%d xpre_nan=%s xpre_absmax=%.6g | xpost_nan=%s | ndiff_x=%d/%d | res_nan=%s res_absmax=%.6g\\n" % (
                ntok, bool(torch.isnan(xpre).any().item()), float(xpre.abs().max().item()),
                bool(torch.isnan(xpost).any().item()), nd, xpre.numel(),
                bool(torch.isnan(res).any().item()), float(res.abs().max().item())))
    except Exception:
        pass

'''

anchor_imp = "from vllm_ascend.distributed.utils import all_gather_async\n"
assert s.count(anchor_imp) == 1
s = s.replace(anchor_imp, anchor_imp + helper, 1)

old = """            x = x.clone()  # E15_CLONE: 独立拷贝，切断与生产者 buffer 的共享
            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
"""
new = """            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
            _e16_probe(x, self.W_UV, res, num_input_tokens)  # E16_PROBE
"""
if s.count(old) == 1:
    s = s.replace(old, new, 1)     # 去掉 E15 的 clone，只留探针
else:
    old2 = """            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
"""
    assert s.count(old2) == 1, s.count(old2)
    s = s.replace(old2, new, 1)

open(p, "w").write(s)
print("patched E16 probe")

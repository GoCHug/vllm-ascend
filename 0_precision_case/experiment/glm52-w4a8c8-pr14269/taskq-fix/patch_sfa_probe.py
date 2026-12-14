#!/usr/bin/env python3
"""给 sfa_v1.py 打一个"算子输出正确性"探针（幂等，可用 BMT_PROBE=0/1 控制开关）。

探针位置：`_v_up_proj` 里 `torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)` 之后。
探针动作：
  1. `torch.npu.synchronize()`  —— 确保裸 kernel 已经执行完（把"时序"因素排除掉）
  2. 用 torch.bmm 算 golden，与 res 逐元素比较
  3. 每个 m 只记前 N 次，追加写 bmt_probe.log
判读：
  - 若 res 与 golden 不一致  → kernel 确实产出错误结果（不是下游问题），且是在"生产者已完成"的前提下错的
  - 若一致                → 该次调用的 kernel 结果正确，问题不在本算子输出
"""
import sys

PATH = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# ---- BMT PROBE (auto inserted) ----"

HELPER = '''

# ---- BMT PROBE (auto inserted) ----
import os as _bmt_os

_BMT_PROBE_ON = _bmt_os.environ.get("BMT_PROBE", "0") == "1"
_BMT_PROBE_LOG = _bmt_os.environ.get("BMT_PROBE_LOG", "/a3_inference/itask/workdir/gch02599191/glm52ds/bmt_probe.log")
_BMT_PROBE_CNT = {}
_BMT_PROBE_LIMIT = int(_bmt_os.environ.get("BMT_PROBE_LIMIT", "10"))


def _bmt_probe(x, w, res):
    try:
        m = int(x.shape[0])
        idx = _BMT_PROBE_CNT.get(m, 0)
        if idx >= _BMT_PROBE_LIMIT:
            return
        _BMT_PROBE_CNT[m] = idx + 1
        torch.npu.synchronize()  # 等裸 kernel 真正执行完
        g = torch.bmm(x.transpose(0, 1).float(), w.float()).transpose(0, 1).to(res.dtype)
        rf, gf = res.float(), g.float()
        ndiff = int((rf != gf).sum().item())
        nan = int(torch.isnan(rf).sum().item())
        gn = int(torch.isnan(gf).sum().item())
        xn = int(torch.isnan(x.float()).sum().item())
        d = (rf - gf).abs().max().item()
        msg = (
            f"pid={_bmt_os.getpid()} m={m} idx={idx} ndiff={ndiff}/{res.numel()} nan_res={nan} "
            f"nan_golden={gn} nan_x={xn} absdiff={d:.6g} "
            f"res_absmax={rf.abs().max().item():.6g} golden_absmax={gf.abs().max().item():.6g} "
            f"x_absmax={x.float().abs().max().item():.6g}\\n"
        )
        with open(_BMT_PROBE_LOG, "a") as f:
            f.write(msg)
    except Exception as e:  # 探针绝不影响主流程
        try:
            with open(_BMT_PROBE_LOG, "a") as f:
                f.write(f"PROBE_ERR {type(e).__name__}: {e}\\n")
        except Exception:
            pass
'''

CALL_SITE_OLD = """            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
"""
CALL_SITE_NEW = """            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
            if _BMT_PROBE_ON:
                _bmt_probe(x, self.W_UV, res)
"""


def main():
    src = open(PATH).read()
    if MARK in src:
        print("already patched, skip")
        return
    if CALL_SITE_OLD not in src:
        print("ERROR: call site not found", file=sys.stderr)
        sys.exit(1)
    src = src.replace(CALL_SITE_OLD, CALL_SITE_NEW, 1)
    src = src + HELPER
    open(PATH, "w").write(src)
    print("patched ok")


if __name__ == "__main__":
    main()
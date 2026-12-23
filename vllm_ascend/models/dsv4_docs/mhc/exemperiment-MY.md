# 1 实验目的

以 vllm-ascend 的自定义算子 `hc_pre` 为例，完整走一遍「单算子跑起来 → 采集 profiling → 读懂 profiling」。

三件事：

1. **把算子单独跑起来**：用 `hc_pre_run.py` 直接调用 `torch.ops._C_ascend.npu_hc_pre_v2`，不跑整个模型，输入按 dsv4 pro 真实 forward 构造，方便反复采集。
2. **把 profiling 采下来**：在 A2 / A3 上采集这个算子的 profiling，看清 Cube（AIC）与 Vector（AIV）两类核各自的指令流。
3. **把 profiling 读明白**：聚焦 Part 1（AIV 转换 + AIC 矩阵乘的接力段），从指令队列的时序里读出「分拍 / 双槽 / 同步」的设计，学会读懂 profiling 知道 kernel 在干什么。

# 2 环境准备

| 项 | 值 |
| --- | --- |
| 芯片 | NPU 2201（A2 / A3） |
| 运行镜像 | hcr.meta-guian02.guian.hw-a3.local/antsys/vllm:v0.32.0rc1-a3-openeuler-20261111103136_aarch64 |
| msopprof 采集参数 | `--aic-metrics=TimelineDetail --kernel-name=HcPre --core-id=0` |

0.32.0rc1 镜像流水线
https://linkex.alipay.com/project/166200011/pipeline/725664220?tenant_path=alipay&jobId=2194800317

itask create --name gchtest \
--image hcr.meta-guian02.guian.hw-a3.local/antsys/vllm:v0.32.0rc1-a3-openeuler-20261111103136_aarch64 \
--model hcr.meta-guian02.guian.hw-a3.local/aistudio/modelhub_79400015_deepseek-v4.1-flash-1017-w4a8:157400109_20261103190349 \
--16card \
-t a3

本实验采 core0，即 **M 块 0 × K 段 0** 的那一对核（1 AIC + 2 AIV），负责 `x` 的 256 个 token 与 K 的前 9728 列。

注：上板（真机）采不到 pipe 级流水，硬件 PMU 只有累计计数器；要看 AIC / AIV 的指令时序，必须走 `TimelineDetail`，底层是 CAModel 周期精确仿真。

# 3 实验步骤

三步：① `hc_pre_run.py` 把算子单独跑通；② `collect.sh` 采集 core0 的 profiling；③ 用 MindStudio Insight 打开产物。

## 步骤1 `hc_pre_run.py`

脚本直接调 `torch.ops._C_ascend.npu_hc_pre_v2`，输入按真实 forward 构造（`model.py:1004 / 763-770 / 784-786`）：

```python
#!/usr/bin/env python3
"""单次运行 torch.ops._C_ascend.npu_hc_pre_v2，输入模拟 DeepSeek-V4-Pro（num_tokens=2048）。

输入构造对齐真实 forward：
    model.py:1004        hidden_states (T, H) -> unsqueeze(1).repeat(1, hc_mult, 1) -> x (T, hc_mult, H)
    model.py:763-770     mix_hc=(2+hc_mult)*hc_mult=24, hc_dim=hc_mult*H, hc_fn (24, hc_dim) fp32,
                         hc_base (24,) fp32, hc_scale (3,) fp32
    model.py:784-786     算子调用

运行前先 source 自定义算子环境：
    source /usr/local/python3.11.15/lib/python3.11/site-packages/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash
    python hc_pre_run.py
"""

import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch_npu.npu.config.allow_internal_format = True

# ---- DeepSeek-V4-Pro 配置（0_DeepSeek-V4-Pro-0813-w4a8_config.json）----
NUM_TOKENS = 2048
HIDDEN_SIZE = 7168
HC_MULT = 4
HC_SINKHORN_ITERS = 20
NORM_EPS = 1e-6
HC_EPS = 1e-6
MIX_HC = (2 + HC_MULT) * HC_MULT  # 24
HC_DIM = HC_MULT * HIDDEN_SIZE  # 28672

DEVICE = "npu:0"
torch.npu.set_device(0)
torch.manual_seed(1024)

# ---- 输入构造 ----
x = (torch.rand(NUM_TOKENS, HC_MULT, HIDDEN_SIZE, dtype=torch.float32) * 2).to(torch.bfloat16).npu()
hc_fn = (torch.rand(MIX_HC, HC_DIM, dtype=torch.float32) / HC_DIM).npu()
hc_scale = (torch.rand(3, dtype=torch.float32) * 2).npu()
hc_base = (torch.rand(MIX_HC, dtype=torch.float32) * 2).npu()

print("[inputs]")
print(f"  x        {tuple(x.shape)} {x.dtype}")
print(f"  hc_fn    {tuple(hc_fn.shape)} {hc_fn.dtype}")
print(f"  hc_scale {tuple(hc_scale.shape)} {hc_scale.dtype}")
print(f"  hc_base  {tuple(hc_base.shape)} {hc_base.dtype}")

# ---- 调用算子 ----
y, post, comb = torch.ops._C_ascend.npu_hc_pre_v2(
    x, hc_fn, hc_scale, hc_base, HC_MULT, HC_SINKHORN_ITERS, NORM_EPS, HC_EPS
)
torch.npu.synchronize()

# ---- 结果打印 ----
print("\n[outputs]")
print(f"  y     {tuple(y.shape)} {y.dtype}  abs_mean={y.float().abs().mean():.4f} abs_max={y.float().abs().max():.4f}")
print(f"  post  {tuple(post.shape)} {post.dtype}  min={post.min():.6f} max={post.max():.6f}")
print(f"  comb  {tuple(comb.shape)} {comb.dtype}  row_sum={comb.sum(-1).mean():.6f} col_sum={comb.sum(-2).mean():.6f}")
print(f"\n  y[0, :8]      = {y[0, :8].float().tolist()}")
print(f"  post[0]       = {post[0].tolist()}")
print(f"  comb[0]       = {comb[0].tolist()}")
```

两点注意：

- 脚本注释里的 `set_env.bash` 路径是示例，换镜像会变；以 `collect.sh` 里的路径或 `python3 -c "import os, vllm_ascend; print(os.path.dirname(vllm_ascend.__file__))"` 打印结果为准。
- 四个输入都用随机数（固定 `seed=1024`），只保证**形状与流水**可跑通，数值没有语义，不能当精度基线。`hc_fn` 除以 `HC_DIM` 只是把量级压到合理区间。

运行成功应看到：

| 输出 | 形状 | dtype | 自检 |
| --- | --- | --- | --- |
| `y` | `(2048, 7168)` | bf16 | `abs_mean / abs_max` 有限、无 NaN |
| `post` | `(2048, 4)` | fp32 | 落在 `[0, 2]`（`2σ(...)`） |
| `comb` | `(2048, 4, 4)` | fp32 | Sinkhorn 后 `row_sum ≈ col_sum ≈ 1` |

建议把一次真实终端输出（含 `abs_mean`、`row_sum`、`col_sum`）贴到本节，作为后续回归的基线。

## 步骤2 `collect.sh`

```bash
#!/bin/bash
# npu_hc_pre_v2 单算子流水采集
#
# 上板（真机）采不到 pipe 级流水，硬件 PMU 只有累计计数器。要看 AIC/AIV 时序必须走
# TimelineDetail，底层是 CAModel 周期精确仿真。
#
# 用法：bash collect.sh            # 采 core0
#       CORE_ID=5 bash collect.sh  # 采 core5
#
set -e
cd "$(dirname "$0")"
CORE_ID=${CORE_ID:-0}

# 自定义算子环境（换镜像要改路径：python3 -c "import os,vllm_ascend;print(os.path.dirname(vllm_ascend.__file__))"）
source /vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash

# 裸跑一次，确认算子功能正常
python3 hc_pre_run.py

# 只采 HcPre；--core-id 只解析 1 个 core（1 AIC + 2 AIV）
msopprof --output="opprof_core${CORE_ID}" \
         --aic-metrics=TimelineDetail \
         --kernel-name=HcPre \
         --core-id="${CORE_ID}" \
         python3 hc_pre_run.py

echo "[done] opprof_core${CORE_ID}/OPPROF_*/simulator/core${CORE_ID}.*"
```

三个参数的含义：

- `--core-id=0`：只解析第 0 个 AIC 及其配对的 2 个 AIV（各 128 行）。取值 0–23（24 个 AIC，对应 8 × 3 的分块网格）；core0 是 M 块 0 × K 段 0，core2 是 M 块 0 × K 段 2（9 拍，可用于尾拍对照）。
- `--kernel-name=HcPre`：按 kernel 名过滤，名字要与 prof 列表里的一致（不同版本可能带后缀）。
- `--aic-metrics=TimelineDetail`：必须显式指定，否则采不到 pipe 级时序。

`set -e` + 先裸跑一次，是为了在采集前先排除「算子本身跑不通」；采集产物只覆盖 `HcPre`，不会混进别的算子。

## 步骤3 运行采集

```bash
bash collect.sh                 # core0（M 块 0 × K 段 0），10 拍
# CORE_ID=2 bash collect.sh       # core2（M 块 0 × K 段 2），9 拍，用于尾拍对照
```

# 4 实验结果

# 4.1 采集产物

**图示**：采集产物目录 `opprof_core0/OPPROF_<timestamp>/`，核心文件是 `simulator/visualize_data.bin`。

![采集产物目录：opprof_core0/OPPROF_<timestamp>/](images/dirtree.png)

把 `opprof_core0/OPPROF_20261127073915_DSIDZKVWWXDASNZV/simulator/visualize_data.bin` 在 MindStudio Insight 中打开，得到 core0 的时序视图：1 条 AIC 轨道 + 2 条 AIV 轨道。

# 4.2 读懂profiling

## 4.2.1 概述

hc_pre 在 torch 侧共有过 v1、v2、v3 三个版本，区别在于**是否融合、以及是否支持 premix**：

| 版本 | 接口 | 实现方式 | 输入 → 输出 | 状态 / 使用方 |
| --- | --- | --- | --- | --- |
| v1 | `npu_hc_pre` | **小算子组合**：`aclnnHcPreInvRms` + `at::linear` + `aclnnHcPreSinkhorn`，不是单个融合 kernel | `x, hc_fn, hc_scale, hc_base` + 4 个标量 → `y, post, comb` | 已移除（#12896 清理未使用自定义算子） |
| v2 | `npu_hc_pre_v2` | **单个融合自定义算子** `aclnnHcPre`，对应 `csrc/moe/hc_pre` | 同 v1：4 个张量 + 4 个标量 → `y, post, comb` | **DeepSeek-V4 使用**；本文讲 v2 |
| v3 | `npu_hc_pre_v3` | 复用同一套融合 `aclnnHcPre` kernel，增加 premix 能力 | 在 v2 基础上多一个可选输入 `pre_mix (T, 4)`，多返回第 4 个输出 `pre (T, 4)`；4 个标量带默认值 | DeepSeek-V4.1 使用（跨层复用 `pre`），本文不展开 |

一句话：v1 是“拆开调多个算子”，v2 把它们合成一个自定义算子，v3 在 v2 上增加了 `pre_mix` 输入和 `pre` 输出。

DeepSeek-V4 的 `DeepseekV4DecoderLayer.hc_pre` 调用的是 torch.ops._C_ascend.npu_hc_pre_v2，其相关接口如下：

```python
hidden_states, post, comb = self.hc_pre(hidden_states, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)

def hc_pre(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
    y = torch.ops._C_ascend.npu_hc_pre_v2(
        x, hc_fn, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps
    )
    return y
```

输入输出张量如下表所示：

| 张量         | 方向 | 形状（T=2048）        | dtype | 角色                                                       |
| ---------- | -- | ----------------- | ----- | -------------------------------------------------------- |
| `x`        | 入  | `(2048, 4, 7168)` | bf16  | 4 条残差流；矩阵乘 M=2048，K=4×7168=28672                          |
| `hc_fn`    | 入  | `(24, 28672)`     | fp32  | 门控投影权重：24=4(pre)+4(post)+16(comb 的 4×4 摊平)                |
| `hc_scale` | 入  | `(3,)`            | fp32  | pre / post / comb 三个温度，与 `hc_fn` 三段一一对应                     |
| `hc_base`  | 入  | `(24,)`           | fp32  | pre(4) / post(4) / comb(16) 三段偏置，与 `hc_fn` 三段一一对应          |
| `y`        | 出  | `(2048, 7168)`    | bf16  | 4 条流压成 1 条                                                |
| `post`     | 出  | `(2048, 4)`       | fp32  | 写回 4 条流的门控                                                |
| `comb`     | 出  | `(2048, 4, 4)`    | fp32  | Sinkhorn 后的双随机组合矩阵                                       |

hc_pre 在 A2/A3 路径上涉及的算子代码文件分布如下。

```text
csrc/moe/hc_pre/
├── op_host/                        # host 侧：原型 + tiling
│   ├── hc_pre_def.cpp              # 原型：5 入 4 出 + 4 个 attr（多出的 `pre_mix` 入 / `pre` 出不回传）
│   ├── hc_pre_proto.cpp            # 空文件（原型全在 def.cpp）
│   ├── hc_pre_tiling.h             # HcPreTilingData 字段 + HcPreTiling 类声明
│   └── hc_pre_tiling.cpp           # tiling：TilingForHcPre → DoOpTiling → PostTiling
└── op_kernel/                      # device 侧：入口 + 三块实现
    ├── hc_pre.cpp                  # 入口：MIX_AIC_1_2，按 TilingKey 分派 Part1 / Part2
    ├── hc_pre_m_k_split_core.h     # Part 1 的 M/K 网格 + Part 2 的归并
    ├── hc_pre_cube_compute.h       # ComputeDecode / MmadA2 / MmadAB / Fixp
    └── hc_pre_base.h               # vector 原语：ProcessPre/Post、Sinkhorn、Brcb/Reduce
```

整条链分三段：**① 入口派发 → ② Host tiling → ③ Kernel 下发与执行**。

```text
self.hc_pre(x, hc_fn, hc_scale, hc_base)                                    # ① 入口派发 · model.py:L805/L820 每层 2 次
└─ torch.ops._C_ascend.npu_hc_pre_v2(...)                                   # model.py:L784  4 张量 + 4 标量
   └─ npu_hc_pre_v2_npu(...)                                                # torch_binding.cpp:L1645
      ├─ check_hc_pre_shape_and_dtype(...)                                  # torch_binding.cpp:L1582  shape/dtype 校验
      └─ run_hc_pre_fusion(...)                                             # torch_binding.cpp:L1629  构造输出并调 aclnn
         └─ EXEC_NPU_CMD(aclnnHcPre, ...)                                   # torch_binding.cpp:L1639  宏展开 op_api_common.h:L705-L775
            │
            ├─ aclnnHcPreGetWorkspaceSize(...)                              # ② Host tiling · op_api_common.h:L707 同步：调 tiling → 算 workspace → 生成 executor
            │  └─ TilingForHcPre(context)                                   # hc_pre_tiling.cpp:L725
            │     └─ HcPreTiling::DoOpTiling()                              # hc_pre_tiling.cpp:L657  A2/A3，tiling 计算，全程 CPU 同步
            │
            └─ aclnnHcPre(workspaceAddr, workspaceSize, executor, stream)   # ③ Kernel 下发与执行 · op_api_common.h:L753 入队，立即返回
               └─ hc_pre(...)                                               # hc_pre.cpp:L34  device 异步，MIX_AIC_1_2
                  ├─ TILING_KEY_IS(0)                                       # hc_pre.cpp:L92-106  V4 本例：bs>32 → MPMD（24 AIC / 48 AIV）
                  │  ├─ HcPreMembaseKSplitCorePart1<T>.Process()            # hc_pre_m_k_split_core.h:L189  Part1：cast / matmul → ws1/ws2/ws3
                  │  └─ HcPreMembaseKSplitCorePart2<T,false>.Process()      # hc_pre_m_k_split_core.h:L992  Part2：3 段求和 → r / pre / post / comb / y
                  ├─ TILING_KEY_IS(1)                                       # hc_pre.cpp:L107-121  bs≤32 → SPMD；
                  │  ├─ HcPreMembaseKSplitCorePart1<T>.Process()            # hc_pre_m_k_split_core.h:L189  Part1 同 key0
                  │  └─ HcPreMembaseKSplitCorePart2<T,true>.Process()       # hc_pre_m_k_split_core.h:L992 → L832 ProcessOriginal
                  └─ TILING_KEY_IS(2)                                       # hc_pre.cpp:L122-138  preMix（V4.1 v3 使用）
                     ├─ HcPreMembaseKSplitCorePart1<T>.Process()            # hc_pre_m_k_split_core.h:L189  Part1：同 key0
                     └─ HcPreMembaseKSplitCorePremixPart2<T>.Process()      # hc_pre_m_k_split_core.h:L1188  Part2：preMix 专用（y 用 pre_mix）
```

## 4.2.2 整体分工与核间切分

T=2048 时，`TILING_KEY_IS=0`（`MIX_AIC_1_2`，24 AIC + 48 AIV）：Part 1 由 AIV + AIC 协同完成，Part 2 跑在 AIV 上（MPMD）。AIV 擅长逐元素、归约、类型转换等向量运算，AIC 擅长高吞吐矩阵乘，各阶段的目标与职责、整体 shape、切分、每核计算 shape 及精度如下：

| 项目 | Part 1 · AIV | Part 1 · AIC | Part 2 · AIV（pre/post/y，37 核） | Part 2 · AIV（Sinkhorn/comb，11 核） |
| --- | --- | --- | --- | --- |
| 目标与职责 | 搬运 + cast：`x` bf16→fp32 写 ws1，按拍与 AIC 双槽同步 | 矩阵乘算 K 段部分和：`x·xᵀ`（`MmadA2`）、`x·hc_fnᵀ`（`MmadAB`），末拍 `Fixp` 写 ws2 / ws3 | 归并 3 段部分和，求 `r`、`pre`、`post`，并合成 `y = Σ_j pre_j·x_j` | 归并 3 段部分和，求 `r`，做 `softmax` + Sinkhorn 迭代得 `comb` |
| 整体处理 | `x`: `(2048, 4, 7168)` bf16 → `(2048, 28672)` | `x`: `(2048, 28672)` fp32（ws1 提供）<br>`hc_fnᵀ`: `(28672, 24)` fp32 | `x`: `(2048, 4, 7168)` bf16<br>`ws2 pre/post`: `[3][2048][8]` fp32<br>`ws3`: `[3][2048][16]` fp32 | `ws2 comb`: `[3][2048][16]` fp32<br>`ws3`: `[3][2048][16]` fp32 |
| 核间切分 | 48 AIV 与 24 AIC 按 1:2 配对<br>每个 AIC 的 256 行 → 2 AIV 各 128 行<br>K 分 3 段，每 AIV 负责 1 段 | 24 AIC 铺 `8 × 3` 网格<br>M 切 8 块、K 切 3 段<br>`singleCoreM = 256`、`splitKSize = 9728` | 37 核按 token 行切<br>每核 `ceil(2048 / 37) = 56` 行<br>批 4 行 | 11 核按 token 行切<br>每核 `ceil(2048 / 11) = 187` 行<br>批 64 行<br>37 : 11 由工分比 `3×7168 : 64×4×(20+4)` 求得 |
| 每核处理 | `入 x`: `(128, 9728)` bf16<br>`出 ws1`: `(128, 1024)` fp32（bf16→fp32，每拍） | `入 ws1 x`: `(256, 9728)` fp32<br>`入 hc_fn`: `(24, 9728)` fp32<br>`Fixp ws2`: `(256, 128)` fp32（HF32 计算）<br>`Fixp ws3`: `(256, 16)` fp32（fp32 计算） | `入 ws3`: `(3, 56, 16)` fp32<br>`入 ws2 pre/post`: `(3, 56, 8)` fp32<br>`入 x`: `(56, 4, 7168)` bf16<br>`中间 r`: `(56,)` fp32<br>`中间 pre`: `(56, 4)` fp32（仅 UB）<br>`出 post`: `(56, 4)` fp32<br>`出 y`: `(56, 7168)` bf16（fp32→bf16） | `入 ws3`: `(3, 187, 16)` fp32<br>`入 ws2 comb`: `(3, 187, 16)` fp32<br>`中间 r`: `(187,)` fp32<br>`出 comb`: `(187, 4, 4)` fp32 |
| 整体输出 | `ws1`: `[24 AIC][2 槽][256, 1024]` fp32（由 bf16 cast） | `ws2`: `[3][2048][128]` fp32（实际有效 `[3][2048][24]`；HF32 计算）<br>`ws3`: `[3][2048][16]` fp32（fp32 计算） | `y`: `(2048, 7168)` bf16（fp32→bf16）<br>`post`: `(2048, 4)` fp32 | `comb`: `(2048, 4, 4)` fp32 |

**Part 1 · AIV。** 2048 行先按 256 行切成 8 个 M 块，每块再对半分给 2 个 AIV（各 128 行）；同一段 128 行在 3 个 K 段上各有一个 AIV，所以 `8 × 2 × 3 = 48` 个 AIV 各负责 128 行 × 一个 K 段，每拍把 1024 列 bf16 cast 成 fp32 写入 ws1，如图所示：

![Part 1 · AIV：x 怎么分给 48 个 AIV](images/hc_pre_tiling_pairing.svg)

**Part 1 · AIC。** 两个矩阵乘 `x·hc_fnᵀ`（24 列部分和）和 `x·xᵀ`（每行 `Σx²`，只算对角块）共用同一个 `8 × 3` 网格：M 切 8 块、K 切 3 段，24 个 AIC 各算一块 M×K 两个矩阵乘的部分和，如图所示：

![Part 1 · AIC：两个矩阵乘的 8 × 3 切分](images/hc_pre_tiling_cube.svg)

**Part 2 · AIV。** 48 个 AIV 只按 token 行切、不切 K：key 0 下分成 37 个 AIV 做 pre/post/y 和 11 个 AIV 做 Sinkhorn/comb，纵向条带高度对应每核分到的行数（56 / 187），末核分别为 32 / 178 行，右侧给出 37 : 11 的由来，如图所示：

![Part 2 · AIV：48 个 AIV 分成 37（pre/post/y）+ 11（comb）](images/hc_pre_part2_core_split.svg)

## 4.2.3 Part 1

Part 1 一次 launch 里，一对核（2 AIV + 1 AIC）负责一块 `x (256, 9728)` 与对应的 `hc_fn (24, 9728)`，先在AIV上把 `x` 转成 fp32写入 ws1，然后在AIC上做两个矩阵乘写入 ws2 / ws3。 

2 AIV 和 AIC 之间的合作，及各个核内是如何细分工作的，如下表所示：

| 项目 | AIV × 2 | AIC × 1 |
| --- | --- | --- |
| 核间合作 | 配对：24 AIC × 2 AIV = 48 AIV<br>分工：`blockIdx / 2` 定 AIC，奇偶定上下半；每 AIV 负责 1 个 K 段 × 128 行<br>按拍（1024 列）：写 ws1 槽 `拍号 % 2` 的上下半 → 发 flag 8<br>覆写前等 flag 9，末拍收回计数 | 配对：1 AIC + 2 AIV<br>按拍（1024 列）：等 flag 8 → 读 ws1 整槽 `(256, 1024)` → 算完发 flag 9 还槽<br>初始预置 2 次 flag 9，双槽流水重叠 AIV 写第 i+1 拍与 AIC 算第 i 拍 |
| 核内流程 | 行循环：128 行按 15 行一批<br>① 读 `x (batch, 1024)` bf16<br>② `CastTwoDim` → `(batch, 1024)` fp32<br>③ 写 ws1 对应行段 `(128, 1024)` fp32 | ① 读 ws1 `x (256, 1024)` fp32、`hc_fn (24, 1024)` fp32<br>② L1（`K_L1 = 128`）：A1 `(256, 128)` fp32；B1 `(32, 1024)` fp32（前 24 行有效）<br>③ L0（`K_L0 = 32`，每次一对 64 列）：L0A `(256, 32)` fp32；L0B `(32, 256)` fp32（A2，物理存 `x`，按 `xᵀ` 参与乘）/ `(32, 32)` fp32（AB，前 24 行有效）<br>④ `MmadA2`：按 16 行分块算对角块（每块 `16×16`，K=32），L0C 中拼成 `(256, 16)`<br>⑤ `MmadAB`：`M=256、K=32`，N=24（L0B 按 32 对齐），L0C 结果 `(256, 32)`，前 24 列有效<br>⑥ L0C 跨拍累加，末段 K `Fixp`：ws2 写 `(256, 24)` fp32（行距 128），ws3 写 `(256, 16)` fp32 |
| 双槽使用 | ws1 双槽：槽号 `拍号 % 2`，每槽 `(256, 1024)` fp32<br>AIV 写第 i 拍与 AIC 算第 i-1 拍重叠 | ws1 双槽：读 `拍号 % 2`，`(256, 1024)` fp32<br>L1 A1 双槽：`l1aLoopIdx_ % 2`，各 `(256, 128)` fp32<br>L1 B1 双槽：`l1bLoopIdx_ % 2`，各 `(32, 1024)` fp32<br>L0A 双槽：`l0aLoopIdx_ % 2`，各 `(256, 32)` fp32<br>L0B 双槽：`l0bLoopIdx_ % 2`，槽 0 放 `x`（按 `xᵀ` 用，`(32, 256)`），槽 1 放 `hc_fn (32, 32)` fp32<br>L0C：单槽累加，末段 K `Fixp` |

### 4.2.3.1 核间分拍同步

一对核把整段计算拆成一拍一拍地跑：AIV 交一拍，AIC 接一拍，并通过 ws1 双槽形成 overlap 流水。

一拍 1024 列（`cvLoopKSize`），既是 K 的切分单位，也是 AIV 与 AIC 的交接同步单位：每拍发一次 flag。x `(256, 9728)` 的 K 在列方向，横向数 10 拍；hc\_fnᵀ `(9728, 24)` 的 K 在行方向，纵向数 10 拍， K0 / K1 末拍有 512 列，共10拍；K2 的 9216 正好 9 拍。按拍累加。

![按拍切分：x 横向 10 拍，hc\_fnᵀ 纵向 10 段](images/hc_pre_beat_split.svg)

core0上10拍流水：

![alt text](images/image-2.png)

AIV和AIC之间按拍的交接，发生在 ws1 上。AIV 写完ws1，AIC 读ws1，读完后 AIV才能覆写，AIC 又要等AIV写完才能继续读。为了把这一串行动作变成overlap 流水，给ws1 配上两个槽，「AIV 写第 `i+1` 拍」与「AIC 读第 `i` 拍」重叠，一轮拆成两条轨道。设两边拍长为 `a`、`b`：串行需 `N × (a + b)`，双槽则为 `a + b + (N − 1) × max(a, b)`，上限由较慢的一侧决定。

![双槽流水：AIC 读第 i 拍时，AIV 已在写第 i+1 拍](images/hc_pre_ws1_pipeline.svg)

流水读写重叠靠一对方向相反的同步计数器；两者只管方向、不管槽，槽号由两边统一用 `cvLoopIdx % 2` 计算：

| flag | Set（挂哪条流水） | Wait（时机） | 语义 |
| --- | --- | --- | --- |
| 8 `SYNC_AIV_TO_AIC_FLAG`（full：可读拍数） | AIV，`PIPE_MTE3` | AIC，进 `ComputeDecode` 前 | 这一拍 fp32 已落 ws1，可读 |
| 9 `SYNC_AIC_TO_AIV_FLAG`（empty：可写槽数） | AIC，`PIPE_FIX` | AIV，覆写槽前 | 该槽已读完，可再写 |

**时序图：落到时间轴上。**

```mermaid
sequenceDiagram
    autonumber
    participant AIV as AIV × 2（Vector）
    participant WS as ws1（双槽）
    participant AIC as AIC（Cube）
    AIC->>AIV: Set(9) ×2：两个槽都空
    loop 10 拍（i = 0..9，cvLoopKSize = 1024 列）
        AIV->>AIV: Wait(9) → CopyIn bf16 → CastTwoDim
        AIV->>WS: CopyOut 到槽 i % 2
        AIV->>AIC: Set(8)：第 i 拍写好
        AIC->>AIC: Wait(8) → Nd2Nz 取进 L1
        AIC->>AIC: MmadA2（x·xᵀ）+ MmadAB（x·Wᵀ）
        AIC->>AIV: Set(9)：槽 i % 2 读完了
    end
    AIC->>AIC: 最后一段 K：Fixp → ws2 / ws3
    AIV->>AIV: 收尾 Wait(9) ×2：把账收平
    Note over AIV,AIC: SyncAll 全核同步，交给 Part 2
```

**状态验证：10 拍。** 每拍内 AIV 写第 `i` 拍、AIC 读第 `i−1` 拍并行推进，表内记两侧动作完成后的账：先灌满、再流水、最后清账（拍 5–9 沿用同一 `Wait/Set` 流程，略写）。

| 阶段 | AIV | AIC | empty（9） | full（8） | 槽0 | 槽1 |
| --- | --- | --- | --- | --- | --- | --- |
| 预置 | — | `Set(9)` ×2 | **2** | 0 | 空 | 空 |
| 拍 0 | `Wait(9)` → 写槽0 → `Set(8)` | — | 1 | **1** | 满 | 空 |
| 拍 1 | `Wait(9)` → 写槽1 → `Set(8)` | `Wait(8)` → 读槽0 → `Set(9)` | 1 | 1 | 空 | 满 |
| 拍 2 | `Wait(9)` → 写槽0 → `Set(8)` | `Wait(8)` → 读槽1 → `Set(9)` | 1 | 1 | 满 | 空 |
| 拍 3 | `Wait(9)` → 写槽1 → `Set(8)` | `Wait(8)` → 读槽0 → `Set(9)` | 1 | 1 | 空 | 满 |
| 拍 4 | `Wait(9)` → 写槽0 → `Set(8)` | `Wait(8)` → 读槽1 → `Set(9)` | 1 | 1 | 满 | 空 |
| 拍 5 | 写槽1 | 读槽0 | 1 | 1 | 空 | 满 |
| 拍 6 | 写槽0 | 读槽1 | 1 | 1 | 满 | 空 |
| 拍 7 | 写槽1 | 读槽0 | 1 | 1 | 空 | 满 |
| 拍 8 | 写槽0 | 读槽1 | 1 | 1 | 满 | 空 |
| 拍 9 | 写槽1 | 读槽0（第 8 拍） | 1 | 1 | 空 | 满 |
| 收尾 | `Wait(9)` ×2 | 读槽1（第 9 拍）→ `Set(9)` | **0** | **0** | 空 | 空 |


profiling中，AIC侧SET表示AIC读完，AIV可写，预置两个空槽set+10个拍同步set+1个收尾交接（FIXP 上共 13 次 `SET_CROSS_CORE`，即 2+10+1）：

![AIC 侧 FIXP 流水上的 13 次 SET_CROSS_CORE：预置 2 次 + 10 拍同步 + 1 次收尾交接](./images/hc_pre_aic_fixp_trace.png)

对应 AIV 上的 13 个同步 WAIT——flag 9 共 12 次（10 拍各一次 + 收尾清账 2 次），外加收尾 flag 13 的一次：

![AIV 侧 FLOWCTRL 流水上的 13 次 WAIT_FLAG_DEVI](./images/hc_pre_aiv_wait_trace.png)

核间分拍同步至此讲完。一拍里两侧各自怎么算，见下面两节。

### 4.2.3.2 AIV：cast → ws1

两个 AIV 按行对半分工，各 128 行 × 1024 列，完成一拍 `x (256, 1024)`的 cast：把 GM 里的 bf16 变成 ws1 里的 fp32。两个AIV已排的数据通路如图所示：

![一拍的数据通路：两个 AIV 各转半块，写进同一个 ws1 槽](images/hc_pre_aiv_cast_path.svg)

核内按 `stage1MFactor = 15` 行一批循环送进 UB，cast 完随即写回 ws1 槽中属于自己的行段。128 行分 `curUbLoops = ceil(128 / 15) = 9` 批（8×15 + 8）走完。

> **为什么一批 15 行？**
>
> UB 一次装不下 128 行 × 1024 列，只能切批。UB 标称 192 KB，但 tiling 从 `GetCoreMemSize(CoreMemType::UB)` 拿到的是 191.75 KB。
>
> 输入 bf16、输出 fp32，各配双缓冲槽的一行占 `(2 B + 4 B) × 2 buffer × 1024 = 12 KB`；
>
> `191.75 ÷ 12 = 15.98`，向下取整得 15，所以 `stage1MFactor = 15`，实际使用的 UB 为 180 KB。
>
> 每个 AIV 上的 UB 分配情况如下：
>
> ```text
> ┌─────────────────────────┬─────────────────────────┐
> │ xQue（bf16 输入）       │ mmInQue（fp32 输出）    │
> │ 2 槽 × (15, 1024) bf16  │ 2 槽 × (15, 1024) fp32  │
> │ 每槽 30 KB，小计 60 KB  │ 每槽 60 KB，小计 120 KB │
> └─────────────────────────┴─────────────────────────┘
> ```

一个 AIV 的指令下发链（`hc_pre_m_k_split_core.h`）：

```text
ProcessMChunk()                                 L100     一拍 = 1024 列 K：AIV 写 ws1、AIC 读 ws1
└─ else（AIV 分支）                             L152     本核是 AIV：只做 cast + 搬运
   ├─ CrossCoreWaitFlag(SYNC_AIC_TO_AIV_FLAG)   L153     等 AIC 发 empty：槽空出来才写
   ├─ for i in [0, curUbLoops)                  L165     每批 15 行，ceil(128 / 15) = 9 批
   │   ├─ xQue.AllocTensor<T>()                 L167     取 1 个 bf16 槽（每槽 30 KB）
   │   ├─ CopyIn(…)                             L168     ① MTE2：GM → UB，搬一批
   │   ├─ xQue.EnQue / DeQue                    L170-171 挂牌“可读” → 取回，中途等 DMA 完成
   │   ├─ mmInQue.AllocTensor<float>()          L172     取 1 个 fp32 槽（每槽 60 KB）
   │   ├─ CastTwoDim(…)                         L173     ② V：本批 bf16 → fp32
   │   ├─ xQue.FreeTensor(…)                    L174     bf16 用完即还，下一批 DMA 立刻能起
   │   ├─ mmInQue.EnQue / DeQue                 L175-176 挂牌“可读” → 取回，中途等 V 转完
   │   ├─ CopyOut(…)                            L179     ③ MTE3：UB → ws1 槽
   │   └─ mmInQue.FreeTensor(…)                 L180     fp32 已落 GM，槽归还
   └─ CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>   L183     9 批全写完才 Set(8)，AIC 才读整槽
```

每批标量单元把三条指令分别送入 MTE2、V、MTE3 流水队列中：

| 指令 | 流水 | 做什么（张量流向、shape、dtype） |
| --- | --- | --- |
| ① `CopyIn` | MTE2（GM→UB） | `x` 从 GM 进 UB：`xGm (15, 1024)` bf16 → `xLocal (15, 1024)` bf16 |
| ② `CastTwoDim` | V（向量） | UB 内原地 cast：`xLocal (15, 1024)` bf16 → `xCastLocal (15, 1024)` fp32 |
| ③ `CopyOut` | MTE3（UB→ws1） | `xCastLocal (15, 1024)` fp32 从 UB 写到 ws1 槽 `(256, 1024)` fp32，落入其中本核对应行段 `(15, 1024)` |

三条流水队列 overlap，用 `EnQue`（向生产者队列插 `SetFlag`）和 `DeQue`（向消费者队列插 `WaitFlag`）保证「搬完才转、转完才写」：

| 指令 | 插入队列 | 行为 |
| --- | --- | --- |
| `SetFlag`（`EnQue`） | 生产者 | 本队列此前读写完成后置 1 |
| `WaitFlag`（`DeQue`） | 消费者 | 标志为 0 则阻塞；读到 1 后清 0 继续 |

![三条指令队列的执行序列与流水错位：S/W 是 EnQue/DeQue 插入的同步指令](images/hc_pre_aiv_mte_pipeline.svg)

图中三行分别为 MTE2、V、MTE3 队列，菱形 `S/W` 为 `EnQue/DeQue` 插入的 `SetFlag/WaitFlag`；V 比 MTE2 晚一格、MTE3 比 V 晚一格，形成错拍流水。

实际采集流水：

![AIV 实际采集的三条流水](images/image-7.png)

至此一拍数据已落到 ws1，下一节由 AIC 从同一槽取走进行矩阵乘法。

### 4.2.3.3 AIC：两个 Mmad

AIC 上对 ws1 上的 xCastLocal 做两个矩阵乘：`MmadA2` 得 `Σx²`，`MmadAB` 得 24 列 mixs部分和。两个结果在 L0C 里跨拍累加，到本核末拍进行 `Fixp`，写入 ws2 `[3][2048][128]` 与 ws3 `[3][2048][16]` 本核对应的位置。

AIC 的指令下发链：

```text
ProcessMChunk()                                     L100         一拍 = 1024 列 K
└─ for（kGmBaseOffset += cvLoopKSize）              L107         拍循环：10 拍（尾拍 512；K2 段 9 拍）
   └─ if（AIC 分支）                                L114         本核是 AIC：只做矩阵乘
      ├─ 填 MmParams                                L115-128     本拍行数 / 列数 / 偏移，isFirstK / isLastK
      ├─ WaitBL1Mte1ToMte2Flag()                    L131         等 B1 的 L1 槽空出来
      ├─ CopyInB1(…)                                L132         整拍 B1 只搬 1 次：24×1024 → L1·B1 槽
      ├─ CrossCoreWaitFlag(8)                       L140         等 AIV 把这一拍 fp32 写进 ws1
      ├─ ComputeDecode(…)                           L141-147     一拍 1024 列 = 8 块 × 128 列
      │  ├─ WaitFlag(B_MTE2_MTE1)                   L364         只等一次 B1 落地，8 块共用这份 B1
      │  ├─ CopyInA1(块 0)                          L368-372     序言：第 0 块 128 列 → L1·A1 槽
      │  ├─ while（kGmOffset < 1024）               L375-393     7 轮：搬第 i+1 块，同时算第 i 块
      │  │  ├─ CopyInA1(第 i+1 块)                  L378         128 列 → 另一个 L1·A1 槽
      │  │  └─ ComputeL0Pairs(第 i 块)              L388         128 列切 4 片，每片 3 装载 + 2 Mmad
      │  │     └─ for（kL1Offset += 2×32）          L304         2 轮，每轮 2 片 = 共 4 片
      │  │        ├─ LoadAToL0A / LoadAToL0B        L309 / L312  片 i 进 L0A，同一片再进 L0B 槽 0
      │  │        ├─ MmadA2(…)                      L313         16 条 16×16×32 → L0C[0, 16 KB)
      │  │        ├─ LoadBToL0B(…)                  L318         B1 同段 24×32 → L0B 槽 1
      │  │        ├─ SetHF32Mode(1) → MmadAB        L320         1 条 256×24×32 → L0C[16, 48 KB)
      │  │        └─ 片 i+1 重复一遍                L335-352
      │  ├─ ComputeL0Pairs(最后一块)                L409         尾块（不放进 while 里）
      │  └─ [isLastK] Fixp(…)                       L413         L0C → ws3（NZ）/ ws2（ND，行距 128）
      ├─ SetBL1Mte1ToMte2Flag()                     L148         B1 槽归还 MTE2（8 块都算完）
      └─ CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(9)  L151         Set(9)：AIV 可写下一拍
```

数据进 L1：2 个 AIV cast 完后，一拍的 fp32 `x (256, 1024)` 落在 ws1，`hc_fn (24, 9728)` 一直在 GM。AIC 的 MTE2 各取所需搬进 L1：

| 指令 | 源（槽位 shape → 实际搬运 shape） | 目标（槽位 shape → 实际存放 shape） | 怎么搬 |
| --- | --- | --- | --- |
| `CopyInA1` | ws1 槽 `(256, 1024)` fp32（1 MB）→ 每次取 `(256, 128)` fp32（128 KB） | L1·A1 槽 `(256, 128)` fp32（128 KB）→ 实际 `(256, 128)`（128 KB，无 padding） | 按 128 列切 8 块逐块 Nd2Nz |
| `CopyInB1` | GM `hc_fn (24, 9728)` fp32（常驻 GM，无槽位）→ 本拍取 `(24, 1024)` fp32（96 KB） | L1·B1 槽 `(32, 1024)` fp32（128 KB）→ 实际 `(24, 1024)`（96 KB，16 行对齐补到 32 行后占 128 KB） | 整拍一次 Nd2Nz，24 行补零到 32 行 |

L1 共 512 KB，A1 / B1 各分 256 KB、各 2 槽、每槽 128 KB，分配示意图如下：

```text
L1（512 KB）
┌──────────────────────────┬──────────────────────────┐
│ A1  256 KB               │ B1  256 KB               │
│ ┌──────────┬──────────┐  │ ┌──────────┬──────────┐  │
│ │ 槽0 128K │ 槽1 128K  │  │ │ 槽0 128K │ 槽1 128K │  │
│ │ 256×128  │ 256×128  │  │ │ 32×1024  │ 32×1024  │  │
│ └──────────┴──────────┘  │ └──────────┴──────────┘  │
└──────────────────────────┴──────────────────────────┘
```

一拍 fp32 `x` 从 ws1 搬进 L1·A1，`hc_fn` 从 GM 搬进 L1·B1 在 profiling 上如图：

![一拍 fp32 x 从 ws1 搬进 L1·A1，hc_fn 从 GM 搬进 L1·B1](images/mte2_L1.png)

数据进 L0A / L0B（L1·A1 分 4 片，每片 `256×32`；L0B 两槽不重叠）：

| 指令 | 源（槽位 shape → 实际搬运 shape） | 目标（槽位 shape → 实际存放 shape） | 怎么搬 | 用途 |
| --- | --- | --- | --- | --- |
| `LoadAToL0A` | L1·A1 槽 `(256, 128)` fp32（128 KB）→ 当前片 `(256, 32)` fp32（32 KB） | L0A 槽 `l0aLoopIdx_ % 2` `(256, 32)` fp32（32 KB）→ 实际 `(256, 32)`（32 KB） | 3D `LoadData` | 两条 `Mmad` 共用的 A |
| `LoadAToL0B` | L1·A1 槽 `(256, 128)` fp32（128 KB）→ 同一片 `(256, 32)` fp32（32 KB） | L0B 槽 0 `(256, 32)` fp32（32 KB）→ 实际 `(256, 32)`（32 KB） | 16 次 2D `LoadData` | `MmadA2` 的 B（右操作数就是 x 自己） |
| `LoadBToL0B` | L1·B1 槽 `(32, 1024)` fp32（128 KB）→ 同段 32 列 `(24, 32)` fp32（3 KB） | L0B 槽 1 `(32, 32)` fp32（4 KB）→ 实际 `(24, 32)` fp32（3 KB，8 行补零到 32 行） | 1 次 2D `LoadData` | `MmadAB` 的 B |

L1上的A1分成4片搬入：

![alt text](images/mte1_L0A.png)

一片搬入中：`LoadAToL0A` 是 1 次 3D `LoadData`，`LoadAToL0B` 是 16 次 2D `LoadData`，`LoadBToL0B` 是 1 次 2D `LoadData`。

![alt text](images/image-3.png)


L0A共 64 KB，分双槽用于流水overlap，各32KB，L0B 共 64 KB，分双槽用于同时存放2个Mmad的B矩阵，各 32KB,分配示意图如下：

```text
L0A（64 KB，2 槽：装不同片）
┌────────────────────────┬────────────────────────┐
│ 槽0  32 KB             │ 槽1  32 KB             │
│ 256 × 32 fp32          │ 256 × 32 fp32          │
└────────────────────────┴────────────────────────┘

L0B（64 KB，2 槽：装同一片的两个来源）
┌────────────────────────┬────────────────────────┐
│ 槽0  32 KB             │ 槽1  32 KB             │
│ 256 × 32（A2 的 B）    │ 32 × 32（AB 的 B）     │
└────────────────────────┴────────────────────────┘
```

两次 `Mmad` 的分工固定：`MmadA2` 取 `L0A + L0B 槽 0`，`MmadAB` 取 `L0A + L0B 槽 1`，共 16 + 1 = 17 条 Mmad：

| 项目 | `MmadA2`（16 条） | `MmadAB`（1 条） |
| --- | --- | --- |
| 取数 | 第 $i$ 条取 L0A / L0B 的第 $i$ 个 `16×32` 片（同一偏移，B 就是 x 自己） | L0A 整块 `256×32`（16 片叠起）；L0B 存成 `32×32`（前 24 行是 `hc_fn`、后 8 行补零，计算时转置成 k×n） |
| 指令 `m×n×k` | `16×16×32`，`i = 0…15` | `256×24×32` |
| 输出 / L0C | 每条 `16×16`，累加到 L0C·A2 的 16 块（16 × 1 KB = 16 KB，偏移 0） | `256×24`（存 `256×32`，占 32 KB，偏移 16 KB） |
| 为什么这样切 | 完整 Gram `256×256` 只需对角 16 块；cube 最小分形 `16×16`；16 块白算率最低（93.75%），若 `m=256` 一条打完则白算 16 倍或输出 256 KB 装不下 L0C | 输出仅 24 列（24 KB），按 16 行切只会多 16 倍指令，无收益 |
| 精度 / 结果 | 全 fp32；对角线即 $\sum_j x_{i,j}^2$，Part 2 跨 3 段相加后 `×1/k → +eps → sqrt → 倒数` 得 $r$；$r$ 后乘到 24 列，省掉 28672 维逐元素缩放 | 开 HF32；24 列投影的 28672 个乘加项符号随机，截断误差正负相消（整体 \~3e-6），用吞吐换精度 |

两条 Mmad 在 profiling 中得了流水如图：

![两条 Mmad 的 profiling](images/image-8.png)

MmadA2：按最小单位16分块对角，16 条

![MmadA2：Gram 分块对角，16 条](images/hc_pre_aic_mmad_a2.svg)

MmadAB：1 条

![MmadAB：256×32 × 32×32（k×n，24 列有效），1 条](images/hc_pre_aic_mmad_ab.svg)

算完后两份结果在 L0C 里各占一个固定区段，跨拍累加，L0C分配情况如下：

```text
L0C（硬件 128 KB，本 kernel 只申请 64 KB 作累加区）
┌──────────┬──────────────────────┬──────────────┬──────────────────┐
│ A2 16 KB │ AB 32 KB             │ 空闲 16 KB   │ 未申请 64 KB     │
│ 256×16   │ 256×32（24列有效）   │ -            │ -                │
└──────────┴──────────────────────┴──────────────┴──────────────────┘
  A2 = Σx² 累加区，偏移 0；AB = mixes 累加区
```

等所有拍累加全部完成后，L0C 里就是本核负责块的累加结果；`Fixp` 转格式后写到该 AIC 对应的 ws3 / ws2（`k` 为 K 段索引 0..2，`m` 为本核 M 块起始行，每块 256 行）：

profiling如图所示：

![全部拍结束后，L0C搬到ws2、ws3上](images/fixl0c.png)

| 落点（全局 shape / 大小） | 本核结果（L0C shape） | 写入位置（本核切片） | 写出格式 | 为什么 |
| --- | --- | --- | --- | --- |
| ws3 `[3][2048][16]` fp32（384 KB） | A2 `(256, 16)` fp32（16 KB） | `ws3[k][m:m+256][16]` | 保持 **NZ** | 下游只取 16×16 块的对角线；`n=16` 正好一个分形，NZ 与 ND 字节相同 |
| ws2 `[3][2048][128]` fp32（3 MB） | AB `(256, 32)` fp32（32 KB；有效 `256×24`） | `ws2[k][m:m+256][0:24]`，行距 128 | **NZ → ND** | 下游按行读 24 个连续值；`n=24` 在 NZ 下被切成 16+8 两块还要补齐，转 ND 才连续 |

总结一下AIC上两条搬运链路各管一份输入，都按 K 切，到 Cube 处汇合成两条 Mmad。链路如下：

| 链路 | 搬运序列（每级 shape） |
| --- | --- |
| **1 · x** | ws1 `256 × 1024` → L1·A1 `256 × 128`（×8 块）→ L0A / L0B 槽 0 `256 × 32`（×4 片） |
| **2 · hc\_fn** | GM `24 × 1024` → L1·B1 `32 × 1024`（×1 次 / 拍）→ L0B 槽 1 `32 × 32`（×4 片） |

链路示意图如下：

![两条搬运链路：链路 1 搬 x（ws1 → L1·A1 → L0A / L0B 槽 0），链路 2 搬 hc_fn（GM → L1·B1 → L0B 槽 1）](images/hc_pre_aic_links.svg)

Part 1 到此结束，之后完整的 `r` / `pre` / `post` / `comb` / `y` 全部交由 Part 2 计算完成。

# 5 常见问题

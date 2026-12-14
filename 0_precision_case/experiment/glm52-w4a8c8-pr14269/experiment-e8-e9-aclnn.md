# 补充实验（2026-12-10）：实锤 kernel 直调 + 官方底层接入 + 全部同步手段无效 + 内容级探针

- 容器：itask `ga326`（8×hpu910a3，镜像 `vllm:v0.23.0-a3-openeuler-20260818163431_aarch64`，模型 `modelhub_63200010_glm-5.2-w4a8c8:135400046_20260720103657`）
- 容器内源码：`/vllm-workspace/vllm-ascend`（editable）；工作目录 `/a3_inference/itask/workdir/wsl02075301/glm52_e8`
- 环境自校验：`torch 2.10.0+cpu` / `torch_npu 2.10.0.post4`；`sfa_v1.py` md5 `1269a9a3032ec15c8ae542997d097622`；原 `vllm_ascend_C*.so` md5 `6f263a0575eb9783ca407d8709a79f0a`（与主报告 §9.8 一致）
- 方法：严格冷启动（kill 全部进程 → 清 `kernel_meta` → 起 min18 服务 → 等 ready → req1/req2），每轮 ~3.5 min。req1 = `!!!!!!!!!!` 判复现

## 一、完整实验矩阵（共 21 次冷启动）

| 组 | 消费侧 `_v_up_proj` 实现 | 轮数 | req1 | 结论 |
|---|---|---|---|---|
| baseline | 原样：`torch.ops._C_ascend.batch_matmul_transpose`（`OpCommand::Run()` + `SetCustomHandler`，`.stream()`） | 4 | **4/4 乱码** | 基线稳定 |
| **A** | 换 aclnn `torch_npu.npu_transpose_batchmatmul` | 3 | **3/3 正常** | **aclnn 修好（实锤）** |
| E8 | 官方底层接入 `OpCommand::RunOpApiV2` + `stream(false)`（照 lower_layer_access 模板） | 3 | 3/3 乱码 | 官方底层接入**无效** |
| E9 | E8 + handler 内 launch **前** `aclrtSynchronizeStream` | 2 | 2/2 乱码 | 流级前置同步无效 |
| E10B | E8 + handler 内 launch 前 `aclrtSynchronizeDevice` | 2 | 2/2 乱码 | **设备级前置同步无效** |
| E12 | E8 + handler 内 launch **后** `aclrtSynchronizeStream` | 2 | 2/2 乱码 | 流级后置同步无效 |
| E14 | E8 + handler 内 launch 后 `aclrtSynchronizeDevice` | 2 | 2/2 乱码 | **设备级后置同步无效** |
| **E15** | 原样 + 喂算子前 `x = x.clone()` | 3 | **3/3 正常** | **1 行 workaround 有效** |
| E16 | 原样 + 内容级探针（见 §三） | 1 | 乱码（预期） | 推翻"输入未就绪" |

> 同步/入队类改造合计 **11 次冷启动全部乱码**（E8/E9/E10B/E12/E14），且 E10B 已用单元测试确认**新 so 确实生效**（`[E10B] aclrtSynchronizeDevice ret=0` 打出、`MAXDIFF 0.0`）。

## 二、三个可直接用的结论

1. **实锤**：同镜像、同 kernel 代码、同权重，只改消费侧调用方式 —— 裸 kernel 4/4 乱码 vs aclnn 3/3 正常。
2. **官方"底层接入"（`RunOpApiV2`）不能修**：`EXECUTE_OPAPI_V2` 入队时被降级成 `EXECUTE_OPAPI`（`OpParamMaker.cpp` 的 `CopyFunc`），exec 仍只是调 `customHandler()`。官方两条路径（`EXEC_NPU_CMD_EXT`/`RunOpApiV2`）解决的是"正确入队 + stream/lambda 生命周期 + 不走 aclop 编译"，**不提供设备侧读写依赖**。
3. **`x = x.clone()` 就能修（3/3）** —— 不改 C++、不改算子，代价是每层多一次拷贝。这既是止血手段，也是定位线索。

## 三、E16 内容级探针：推翻"输入没写完"

探针（`patch_e16.py`，只读，`E16_PROBE=1` 生效）：在 `_v_up_proj` 里
`xpre = x.clone()`（排队拷贝，设备序上紧随 SFA，代表算子本应看到的内容）→ 调算子 → `torch.npu.synchronize()` → `xpost = x.clone()`，比较内容。

冷启动 req1（输出 `!!!!!!!!!!`）rank0 前 8 行（prefill 78 层的开头）：

```
tok=2 xpre_nan=False xpre_absmax=2.60938 | xpost_nan=False | ndiff_x=0/65536 | res_nan=True res_absmax=nan
tok=2 xpre_nan=True  xpre_absmax=nan     | xpost_nan=True  | ndiff_x=65536/65536 | res_nan=True res_absmax=nan
...（第 2 行起 x 已是 NaN —— layer0 的垃圾经 residual 级联污染全部层）
```

关键点：

- **layer 0 时 `x` 是干净的（absmax 2.6、无 NaN），且 `ndiff_x=0`（算子前后 x 没被改写）**；
- 但 `res`（算子输出）**是 NaN**。

⇒ **"SFA 还没写完 x"这个假设被推翻**（干净输入、干净权重、算子输出 NaN）；也排除了"x 的 buffer 被别人覆盖"（ndiff_x=0）。11 次同步实验全部无效也与此自洽：**这不是时序/依赖问题**。

那 `x.clone()` 为什么能修？它改变的不是 x 的内容，而是 **x 与 res 的地址/分配布局**。所以剩下的嫌疑集中在**地址语义**上，而这个算子恰好是全仓库唯一把 tiling 用"host 同步 `aclrtMemcpy` + `at::from_blob(设备指针, …, at::kByte)` 假 CPU tensor"来传递的（`op_host/batch_matmul_transpose.h:104-116`）。

## 四、修复建议（按代价排序）

| 方案 | 改动 | 验证 | 代价 |
|---|---|---|---|
| **止血 1：`x = x.clone()`** | 1 行 Python | **3/3 正常** | 每层一次拷贝（v_up 前，x 为 `[tok, 64, 512]` bf16） |
| **止血 2：换 aclnn `npu_transpose_batchmatmul`** | 1 行 Python（PR 14269 路线） | **3/3 正常**（本次）+ 2/2（主报告） | 失去定制 kernel |
| 兜底：`TASK_QUEUE_ENABLE=0` | 环境变量 | 8 次冷启动零复现（主报告） | 全局丢下发优化 |
| 根治：算子 aclnn 化（opapi） | ~8 文件 / ~330 行 + op-project 构建 | 未验证 | 构建链路变重 |

**注意**：`clone` 只是规避——它把问题从"首次请求必现"变成"不出现"，但没解释为什么同一个 kernel、同一份干净输入会写出 NaN。上线前建议按 §五 的探针把机制坐实，否则同类裸 kernel 算子（`bgmv_shrink`/`bgmv_expand`/`sgmv_*` 四个 LoRA 算子同写法）仍可能踩到。

## 五、下一步探针（都很便宜，按性价比排序）

1. **tiling 比对（最可疑）**：在 handler 里 launch 前把 `gm_tiling_data` 的前 `sizeof(PpMatmulTilingData)` 字节 D2H 出来，与 host 侧 `GetPpMatmulTiling` 算出的结构体逐字段比对。若不一致 ⇒ 元凶是那套"静态 GM buffer + host 同步 memcpy + `from_blob` 假 CPU tensor"的 tiling 传递方式（也是唯一能解释"干净输入→NaN 输出"的候选）。
2. **res 写入完整性**：在 handler 里 launch 后（同步）把 `res` D2H dump 一部分，看是"完全没写"、"写了 NaN"还是"只写了部分"。这直接区分 compute-NaN 与 under-write。
3. **持久 res + 3 轮复测**：主报告 S2d（持久 buffer）只有 1 轮，用 3 轮口径重测，看是否与 E15 同向（若也修好 ⇒ 强烈指向 res 的分配/地址）。
4. **allocator 对照**：`PYTORCH_NPU_ALLOC_CONF=native`（vLLM 默认会设 `expandable_segments:True`）跑 2 轮，验证"首请求新分配 vs 热态复用"这一维度。

## 六、产物与环境

- 原始日志：`e8_e9_logs/{base_out2,aclnn_out,e8_out,e9_out,e10b_out,e12_out,e14_out,e15_out,e16_out}.log`
- E16 探针原始数据：`e16_probe/e16_{0..7}.log`
- 脚本：`patch_aclnn.sh`（A）、`patch_e8.py`、`patch_e9.py`、`patch_e10b.py`、`patch_e12.py`、`patch_e14.py`、`patch_e15.py`、`patch_e16.py`、`rebuild.sh`（重建 `vllm_ascend_C.so`）、`multi.sh`、`serve_min18.sh`
- 容器 `ga326` 已还原（`sfa_v1.py` md5 `1269a9a3…`、header 从 git 还原、so `6f263a05…`、进程 0），并 `itask stop`；`itask start ga326` 可续跑
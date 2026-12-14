# GLM5.2 W4A8C8 首次请求乱码 — 最小化复现实验记录

- 日期：2026-12-09
- 容器：itask `ga323`（8×hpu910a3，镜像 `vllm:v0.23.0-a3-openeuler-20260818163431_aarch64`，模型 glm-5.2-w4a8c8）
- 容器工作路径：`/a3_inference/itask/workdir/gch02599191/glm52`
- 本地路径：`vllm-ascend/0_precision_case/experiment/glm52-w4a8c8-pr14269/`
- 相关代码分析见同目录 `exeperiment-MY.md`（根因：`torch.ops._C_ascend.batch_matmul_transpose` 在 SFA C8 稀疏路径上的设备侧异步时序竞争，PR #14269 移除该 op；本镜像未含该 PR）

## 一、复现结论

问题场景可复现：服务冷启动后，**第一次** curl 请求返回乱码，第二次起正常。

- 原始问题场景：第一次冷启动未复现（3 次均正常），第二次冷启动复现。**复现需冷启动，且非 100% 必然，建议每次判定都重新冷启动验证。**
- 最小化配置（min18）下复现稳定：curl#1 固定输出 `"!!!!!!!!!!"`，#2/#3 正常。
- 最小复现脚本：`final_minimal_repro.sh`；请求脚本：`curl_repro.sh`。

## 二、最终最小复现命令

```bash
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1

vllm serve /home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model \
    --max_model_len 16384 \
    --max-num-seqs 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --quantization ascend \
    --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > ./glm_final_min.log 2>&1 &
```

请求（未设 served-model-name 时 model 用模型路径）：

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "/home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model",
       "messages": [{"role": "user", "content": "中国首都是哪里"}],
       "max_tokens": 10, "temperature": 0}'
```

## 三、最小特性集分析

### 触发问题的核心特性（缺一不可，均已验证）

| 特性 | 去掉后结果 |
|---|---|
| `enable_sparse_sfa_c8: true` | 不复现（min1/min2/min3） |
| `enable_dsa_cp: true` | 不复现（min1/min2/min3；对照实验 expA 在最终最小配置下再次确认） |
| `VLLM_ASCEND_ENABLE_FLASHCOMM1=1` | 与 dsa_cp 同时去掉后不复现（对照实验 expB）；单独去掉则启动失败：`DSA CP requires SP to be enabled`（min7，dsa_cp 依赖 SP，故被动必需） |

### 对照实验（基于最终最小配置 min18，2026-12-09 补充）

| 实验 | 配置变化 | 结果 |
|---|---|---|
| expA | additional-config 去掉 `enable_dsa_cp`，只留 `enable_sparse_sfa_c8`（FLASHCOMM1 保留） | curl#1 正常（`1.  **识别核心问题：** 用户`），不复现 → `enable_dsa_cp` 必需 |
| expB | 不设 `VLLM_ASCEND_ENABLE_FLASHCOMM1`，同时去掉 `enable_dsa_cp`（保留 dsa_cp 会启动失败，见 min7），只留 `enable_sparse_sfa_c8` | curl#1 正常（`1.  **识别核心问题：** 用户`），不复现 → `VLLM_ASCEND_ENABLE_FLASHCOMM1`（SP/FlashComm1）必需 |

结论：`VLLM_ASCEND_ENABLE_FLASHCOMM1=1` + `enable_dsa_cp` + `enable_sparse_sfa_c8` 三者组合是触发首次请求乱码的最小特性集；去掉其中任何一个（在其余配置不变的情况下）均不复现。

### 启动约束必需项（去掉后服务起不来，与乱码本身无关）

| 参数 | 去掉后失败原因 |
|---|---|
| `--enable-expert-parallel` | `Flash Comm v1 requires enable_expert_parallel=True for MoE models`（min11） |
| `--enforce-eager` | `cudagraph_capture_sizes [1] does not contain values that are multiples of tp_size 8`（min12） |
| `--max-num-seqs 1` | `aclnnMoeDistributeDispatchV4` tiling 失败，error 561002（min14） |
| `--max_model_len 16384` | 默认 max_seq_len=1048576，KV cache 需 55.22 GiB > 可用 1.28 GiB（min16） |
| `--tensor-parallel-size 8` / `--quantization ascend` | 模型/量化前提，未测试去掉 |

### 已确认非必需（去掉后仍复现）

| 去掉项 | 验证轮次 | curl#1 乱码内容 |
|---|---|---|
| `--decode-context-parallel-size 8` | min10 | `"          "`（全空格） |
| `HCCL_OP_EXPANSION_MODE=AIV` | min8 | `" SE SE SE SE SE SE SE SE"` |
| `TASK_QUEUE_ENABLE=1` | min9 | `" SE SE SE SE SE SE SE SE"` |
| `OMP_PROC_BIND` / `OMP_NUM_THREADS` / `PYTORCH_NPU_ALLOC_CONF` / `HCCL_BUFFSIZE` | min6 | `"LOVE SE LOVE LOVE SE"` |
| `--max-num-batched-tokens 1024` | min13 | `"!!!!!!!!!!"` |
| `--gpu-memory-utilization 0.95` | min15 | `"!!!!!!!!!!"` |
| `--seed 1024` | min17 | `"!!!!!!!!!!"` |
| `--served-model-name auto` / `--port 8000` | min18 | `"!!!!!!!!!!"` |
| additional-config 中 `fuse_muls_add`、`enable_sparse_li_c8` | min5（相对 min4） | `"! the1.1.1.1."` |

注：`--data-parallel-size 1`、`--prefill-context-parallel-size 1` 为默认值，直接删除无需实验。

## 四、实验轮次明细（每轮：冷启动 → 3×curl）

| 轮次 | 相对上一轮去掉 | 结果 |
|---|---|---|
| original | — | 第 1 次冷启动不复现；第 2 次复现（`" done prob over prob…"`） |
| min1 | 只留 TASK_QUEUE_ENABLE + sfa_c8 | 不复现 |
| min2 | + decode-cp=8 | 不复现 |
| min3 | + 全部 7 个原始 env | 不复现 |
| min4 | + 完整 additional-config 4 项 | 复现 |
| min5 | additional-config 只留 sfa_c8 + dsa_cp | 复现 |
| min6 | − OMP_* / PYTORCH_NPU_ALLOC_CONF / HCCL_BUFFSIZE | 复现 |
| min7 | − VLLM_ASCEND_ENABLE_FLASHCOMM1 | 启动失败（dsa_cp 需 SP） |
| min8 | − HCCL_OP_EXPANSION_MODE | 复现 |
| min9 | − TASK_QUEUE_ENABLE | 复现 |
| min10 | − decode-context-parallel-size 8 | 复现 |
| min11 | − enable-expert-parallel | 启动失败（FlashComm v1 断言） |
| min12 | − enforce-eager | 启动失败（cudagraph sizes 断言） |
| min13 | − max-num-batched-tokens 1024 | 复现 |
| min14 | − max-num-seqs 1 | 启动失败（MoE dispatch tiling 561002） |
| min15 | − gpu-memory-utilization 0.95 | 复现 |
| min16 | − max_model_len 16384 | 启动失败（KV cache 不足） |
| min17 | − seed 1024 | 复现 |
| min18 | − served-model-name / − port | 复现（最终最小） |
| expA | min18 − enable_dsa_cp（只留 sfa_c8，FLASHCOMM1 保留） | 不复现（curl#1 正常） |
| expB | min18 − FLASHCOMM1 − enable_dsa_cp（只留 sfa_c8） | 不复现（curl#1 正常） |

## 五、产出文件

- 容器内：`run_original.sh`、`run_min1.sh`…`run_min18.sh`、`curl_once.sh`、`run_expA_no_dsacp.sh`、`run_expB_no_flashcomm.sh`、各轮 `glm_min*.log` / `glm_expA.log` / `glm_expB.log`
- 本地：`final_minimal_repro.sh`、`curl_repro.sh`、本记录 `experiment-min-repro.md`

## 六、FAQ：enable_dsa_cp 的 CP 是按 TP 切还是 DP 切？

答：按 **TP 组（8 卡）切**，与 DP 无关，也独立于 `--decode-context-parallel-size`（DCP 组）。

- `vllm_ascend/attention/context_parallel/dsa_cp.py:10` 仅 import `get_tp_group`；`:722-728` 将展平 token 流按 TP rank 均分（`tokens_per_rank = num_tokens_pad // tp_size`），每卡只算自己那段子序列。
- `enable_dsa_cp()`（`vllm_ascend/utils.py:1515`）要求 `enable_sp()` 为真，而 SP（FlashComm1）本身就是 TP 组上的序列并行（由 `VLLM_ASCEND_ENABLE_FLASHCOMM1` 控制，`utils.py:903-934`）。
- 本场景 DP=1 无第二维可切；min10/min13 日志中 `decode_context_parallel_size=1` 时乱码仍复现，证明 DSA CP 不依赖 DCP 组。
- 生效前提：模型需有 indexer（GLM5.2 config 含 `index_topk: 2048`、model_type `glm_moe_dsa`，满足 `has_indexer` 检查）。

## 七、遗留说明

- 容器实验结束后已清理服务进程（0 procs，8 NPU Health OK）。
- 判定标准：curl#1 输出为重复乱码 token（`!!!!`/`SE SE`/空格等）视为复现；输出 `1.  **识别核心实体与问题：` 视为正常。
- min14/min16 的启动失败是参数约束而非乱码特性，故这些参数虽保留在最小脚本中，但不属于问题触发特性。

## 八、根因分析（实锤结论）

### 8.1 根因一句话

`_v_up_proj` 里的自定义算子 `torch.ops._C_ascend.batch_matmul_transpose` **以裸指针直发内核、零依赖管理**，在 CANN 异步提交任务队列（TASK_QUEUE_ENABLE=1，镜像默认）开启时，**首次请求**存在提交时序窗口：该内核在 SFA（aclnn 路径）产出其输入 x（attn_output）之前就在设备上执行，读到未就绪数据 → v_up 输出 garbage → 首 token 乱码；第二次请求起流水线热了，时序恢复稳定，一切正常。

### 8.2 实验证据矩阵（判定式排查，逐项排除假设）

所有实验均为：恢复原始 `sfa_v1.py` → 打点改动 → 冷启动 → curl req1（16 tok）+ req2。

| 实验 | 改动 | req1 结果 | 结论 |
|---|---|---|---|
| S3 | req2 用 27-tok prompt（全新 tiling slot，m-1=26 从未写过） | req1 乱码 / req2 正常 | **排除 tiling slot 残留脏数据理论** |
| S1a | 自定义算子调用**前**插 `torch.npu.synchronize()` | 正常 | 输入 x 在算子执行时刻**未就绪** |
| S1b | 自定义算子调用**后**插 `torch.npu.synchronize()` | 乱码 | 乱数据已被读走；竞态在**输入读取时刻**，不在下游 |
| S2a | `x = x.clone().view(...)`，算子读 clone | 正常 | 与 aclnn op 触碰 x 相关 |
| S2b | clone 结果**丢弃**，算子仍读**原始 x** | 正常 | **内容/生命周期理论排除**：只要一个 aclnn op 触碰 x，就恢复了时序 |
| S2d | res 改为持久预分配 buffer（绕开分配器复用） | 乱码 | **res 分配排除** |
| S7 | SFA 调用**前**插 `torch.npu.synchronize()`（强制 KV gather/restore/scatter 全部完成） | 正常 | 同步点会 flush 提交队列，使 SFA 内核先于自定义算子直发落地；**不指认 KV 侧**（见 S9） |
| S9 | 强制 KV all-gather 同步（`async_op=False`，运行时探针确认 prefill 已生效） | **乱码** | **KV 异步 gather 路径排除**：把 KV 侧同步化修不了问题 |
| S10 | 强制 `full_gather_o_proj_enabled=False`（关 o_proj 异步 gather + 权重切换；探针确认 `async_op=False, full_gather_o_proj=False`） | **乱码** | **o_proj 异步 gather/权重切换排除**：窗口必要条件是 dsa_cp KV all-gather 链路**存在本身**（异步与否无关） |
| E5(×3) | 原始代码 + `TASK_QUEUE_ENABLE=0`（关 CANN 异步提交队列） | 3 次冷启动全部正常 | **TASK_QUEUE 异步提交管线是竞态窗口的必要成分** |
| E5-multi(×5) | 同上，2026-12-10 追加 5 轮严格冷启动（每轮全杀进程 + 清 `kernel_meta`），每轮 req1+req2 | **10/10 请求全部正常**，零乱码 | 累计 **8 次冷启动 / 16 次请求零复现**；`=0` 为稳定规避（但属 workaround，见 8.7） |
| E2(×5) | 原始代码 + `TASK_QUEUE_ENABLE=2`（官方 Level 2 异步队列档位，语义见 8.12），2026-12-10 5 轮严格冷启动，每轮 req1+req2 | **5/5 轮乱码（`!!!!!!!!!!`）**，req2 均正常 | **不修复**：=2 与 =1 同为两级流水异步提交，窗口依旧。三档数据构成单调证据链：=0 修复、=1/=2 复现 ⇒ 竞态归因于"异步可重排提交 × 零依赖登记"，与队列优化档位无关（详见 8.12、9.7） |
| S11 | o_proj 参数句柄 `wait()` 之后补 `torch.npu.synchronize()`（`_handle_o_proj_weight_switch_and_forward` 内，:1159-1167） | **乱码** | **o_proj 句柄等待路径排除**：伤害在更上游（v_up 读 x 时刻）已发生；同时配合 8.9 反驳"池首次 lazy `torch.empty` 未初始化"理论 |
| S12b | `batch_matmul_transpose` 之后武装探针：`res.clone()` 留快照 → `torch.npu.synchronize()` → 同一 x/同一算子重算对照（宿主机 touch/rm `S12_ARM` 控制开关） | 乱码（探针只观测不干预） | **内容级实锤**：同一份 x、同一权重、同一算子，未同步执行结果 = 全 NaN 垃圾，同步后重算 = 正确值 ⇒ 自定义算子在 SFA 写完 x **之前**就读了 x（详见 8.9） |
| E3(×5) | 适配器第 39 行 `.stream()` → `.stream(false)`（OpCommand 入队路径不变，重编 vllm_ascend_C.so），`TASK_QUEUE_ENABLE=1`，2026-12-10 5 轮严格冷启动 | **5/5 轮乱码（`!!!!!!!!!!`）**，req2 均正常 | **不修复** ⇒ 排除"无参 `.stream()` 排空队列破坏异步流水线"假设；问题在零依赖登记裸 kernel 本身，与流获取方式无关（详见 9.8） |
| E4(×5) | E3 基础上补 `cmd.Input(tensor_a).Input(tensor_b).Output(tensor_c)` 张量登记（官方文档推荐完整形态），`TASK_QUEUE_ENABLE=1`，2026-12-10 5 轮严格冷启动 | **5/5 轮乱码（`!!!!!!!!!!`）**，req2 均正常 | **不修复** ⇒ 排除"OpCommand 张量登记缺失"为直接根因；`Input/Output` 登记在 custom handler 路径下不产生设备级排序（详见 9.9） |

运行时环境有效性已用探针实锤（S6）：在 `sfa_v1.py` import 时 dump EngineCore 进程真实 `os.environ`，确认 `TASK_QUEUE_ENABLE='0'`、`FLASHCOMM1='1'` 均已生效（`env_probe.log`）。注意：`/proc/<pid>/environ` 读 EngineCore 看不到这些变量是 vLLM spawn 链路 exec 后运行时注入所致，**不能**用 /proc/environ 判断 env 是否生效。

### 8.3 代码证据（0.23.0 源码，容器内实读）

生产者与消费者的算子提交路径**不对称**，这是根因核心：

- **生产者**（SFA，写 x）：`vllm_ascend/device/device_op.py:720/1159` → `torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention`，C++ 侧 `csrc/attention/kv_quant_sparse_flash_attention/kv_quant_sparse_flash_attention_torch_adpt.h` 经 **`EXEC_NPU_CMD(aclnnKvQuantSparseFlashAttention, ...)`** 两段式提交（GetWorkspaceSize 建 aclOpExecutor → opApiFunc 带 executor 在当前 stream 上提交）；`csrc/aclnn_torch_adapter/op_api_common.h:600-760`。CANN executor 内部会做**输入流依赖管理**。
- **消费者**（读 x）：`sfa_v1.py:_v_up_proj` → `torch.ops._C_ascend.batch_matmul_transpose`，经 `csrc/torch_binding.cpp:2325-2326` `ops.impl("batch_matmul_transpose", torch::kPrivateUse1, ...)` 在 host 线程同步执行 C++ impl；`csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h` 中**捕获裸指针**（`gm_a = tensor_a.data_ptr()` 等）+ stream，经 `OpCommand::SetCustomHandler` 直发内核，**没有 `cmd.Input()` 注册任何 tensor → 零依赖管理**。
- 消费者的内核提交可以赶在生产者内核数据就绪之前到达设备执行（首请求提交管线冷启动时窗口最大）；TASK_QUEUE_ENABLE=0 时逐 op 同步提交，窗口关闭。
- 对比旁证：同样的自定义算子在 `npu_transpose_batchmatmul`（torch_npu aclnn op，executor 托管）分支下没有此问题——PR 14269 正是把调用切到该分支。

### 8.4 为什么这 3 个特性开关缺一不可

- **enable_sparse_sfa_c8**：打开"易损邻接"。它把 attention 输出 x 的生产者换成 c8 KV 量化 SFA 路径（`execute_kv_quant_sparse_flash_attention`），其输出直接喂给自定义算子 `batch_matmul_transpose`（生产者 aclnn / 消费者裸指针直发）。不开 c8（走 bf16 SFA 路径）时不复现。
- **FLASHCOMM1（SP）+ enable_dsa_cp**：打开"时序窗口"。S9/S10 精确定位：窗口的必要条件是 **dsa_cp 的 KV byte-packed all-gather 链路在 prefill 中存在本身**——S9 把 KV gather 同步化（`async_op=False`）仍乱码，S10 进一步关掉 o_proj 异步 gather 与权重切换仍乱码，而 expA/expB 把 dsa_cp 整块去掉就不复现。即**与这些通信的异步与否无关，关键是 HCCL 集合通信链路的提交动作打乱了首请求的 op 提交时序**（首调冷路径：首次 HCCL、首次 tiling、首次 executor 创建），把零依赖自定义算子的读取窗口撞开。FLASHCOMM1 本身只是 dsa_cp 的前置断言（`enable_dsa_cp()` 要求 `enable_sp()`），不是独立致因。
- **TASK_QUEUE_ENABLE=1**：是"窗口"本身的一部分（镜像基础环境默认开）。异步提交管线使 op 提交与设备执行解耦；S1a/S2b/E5 证明任何同步点或 aclnn op 触碰 x 都能恢复时序。

### 8.5 KV 异步 gather 代码块专项排查（`sfa_v1.py:1783-1830`，用户指出的可疑块）

该块确实是 `enable_dsa_cp` 与 `enable_sparse_sfa_c8` 的唯一交会点，且经排查**在出问题的 prefill 阶段是活跃的**：

- `async_op = self.enable_dsa_cp_with_layer_shard or full_gather_o_proj_enabled`（:1785）
- min18 配置无 `kv_transfer_config` ⇒ `enable_dsa_cp_with_layer_shard()=False`（utils.py:1539-1549，要求 `kv_role=="kv_producer"`），`enable_dsa_cp_with_o_proj_tp()=True`（utils.py:1553-1564，`kv_transfer_config is None` 即真）
- `full_gather_o_proj_enabled = enable_dsa_cp_with_o_proj_tp and attn_state not in {DecodeOnly, SpecDecoding}`（:1669）
- 运行时探针（S7 的 `kv_probe.log`）实测：prefill 阶段 `async_op=True, layer_shard=False, full_gather_o_proj=True, attn_state=PrefillNoCache`；decode 阶段 `async_op=False`

即：**首请求的 prefill（正是产出乱码 token 的阶段）走的是异步 KV all-gather + 异步 o_proj 权重 gather**，且 o_proj 权重 gather 的等待点在 `_handle_o_proj_weight_switch_and_forward`（:1173-1175），该函数在 `_v_up_proj`（:1965-1982）**之后**才被调用（:1998）——异步通信与 SFA、v_up 在时间上完全重叠。这个块是**窗口制造者**，但不是缺陷所在：

1. **S9 直接反驳**：把 KV all-gather 强制同步（`async_op=False`）后 req1 仍乱码（`!!!!!!!!!!`），KV 侧同步化无效。
2. **patch 结果反证**：若 KV 内容不完整，SFA 输出 x 的内容就是错的，此时替换消费侧算子（PR 14269 换成 aclnn 的 `npu_transpose_batchmatmul`）不可能修好——但 patch 已 2 次冷启动验证修复 ⇒ SFA 读到的 KV 是正确的。
3. **代码层面**：`_all_gather_byte_packed_async` 的句柄在 :1826 显式 `wait()`；`all_gather_async`（distributed/utils.py:50-59）在 `async_op=False` 时输出经 `dist.all_gather_into_tensor` 在当前 stream 上顺序执行，也不存在额外流竞争。
4. **S7（SFA 前同步）修复的真正解释**：`torch.npu.synchronize()` 会 flush 提交队列并把后续提交变为立即落地，使 SFA 内核先于自定义算子的直发落地——与 S1a（算子前同步）、S2b（aclnn op 触碰 x）同属"插入同步点/aclnn op 恢复提交顺序"现象，而非"KV 数据未就绪"。

结论：该块是**窗口制造者**，但不是缺陷所在——S9/S10 证明窗口的必要条件是 KV all-gather 链路在 prefill 中**存在本身**（异步与否、o_proj gather 有无均无关），缺陷仍在消费侧自定义算子的零依赖直发。

### 8.6 为什么首请求才乱、patch 为什么修好

- 首请求是所有算子/通信的冷启动（首次 tiling 计算、executor 创建、queue 建立、首次 HCCL、首次 prefetch 等），提交时序最"抖"；之后流水线热了，提交顺序稳定，不再踩窗口。S3 证明与 tiling slot 无关，纯粹是提交时序。
- PR 14269 把 `_v_up_proj` 换成 `torch_npu.npu_transpose_batchmatmul`（aclnn op，executor 托管，CANN 自动做输入流依赖）→ 与 S2a/S2b（aclnn clone 触碰 x 修复）、S1a/S7（显式同步修复）、S1b（同步点在读取之后无效）、S9（KV 侧同步化无效）、E5（关异步队列修复）证据链自洽。

### 8.7 修复选项

1. **PR 14269（推荐，根治）**：替换自定义算子为 aclnn op，根治（机制解释与三层根治结论详见 9.10）。
2. 临时规避：`export TASK_QUEUE_ENABLE=0`（2026-12-10 追加 5 轮严格冷启动验证：每轮全杀进程+清 kernel_meta，req1+req2 共 10/10 正常；累计 8 次冷启动 / 16 次请求零复现。属稳定 workaround，但关闭全局异步提交队列可能影响吞吐，且自定义算子缺陷仍在，建议仅作兜底）。
3. 临时规避：在自定义算子前插 `torch.npu.synchronize()`（S1a，仅实验用途）。
3b. **必须保留裸 kernel 直调时**：在算子入口（tiling 计算之前）调 `c10_npu::npuSynchronizeDevice()`（E7-I，纯 C++ 侧，2 轮/4 次请求全部正常；有性能代价，详见 9.11 修复方案排序）。
4. 不建议：仅同步化 KV gather（S9 已证明无效）。

### 8.8 本轮实验产出文件（容器 /a3_inference/itask/workdir/gch02599191/glm52/）

- `run_e5.sh`（min18 + TASK_QUEUE_ENABLE=0）、`env_probe.log`（S6 运行时环境实锤）、`kv_probe.log`（S7/S9/S10 KV 路径探针）、`s1a_sync.py`/`s1b_sync.py`/`s2a_clone.py`/`s2b_probe.py`/`s2d_res.py`/`s6_envprobe.py`/`s7_sync_before_sfa.py`/`s9_sync_kv.py`/`s10_no_full_o_proj.py`/`s11_sync_after_wait.py`/`s12b_probe.py`（各实验打点脚本）、`sfa_v1.py.orig.bak`（原始备份，实验结束后已恢复原始代码，md5 `1269a9a3032ec15c8ae542997d097622` 校验一致）。
- 各轮日志：`glm_e5.log`、`glm_min18.log` 等；S12 探针日志：`S12_req1.log`（冷请求窗口）、`S12_req3.log`（热请求窗口）。

### 8.9 内容级实锤（S12/S12b）：同一份输入、两种结果

**探针设计**（打在 `_v_up_proj` 自定义算子调用之后，只读、不由探针侧解除武装）：
`res.clone()` 抓快照（此时未同步）→ `torch.npu.synchronize()` → 用**同一 x、同一 W_UV、同一算子**重算出对照值 `_ref` → 比较 ndiff/absmax 写日志。若时序正常，快照与重算必然一致；若不一致，唯一变量就是**首次执行在 SFA 尚未写完 x 时就已读走**。

**冷启动 req1（14-token prompt"中国首都是哪里"，输出 `!!!!!!!!!!`）**，探针日志逐行分析（`S12_req1.log`，共 6240 行）：

- **`tokens=2` 块 624 行 = req1 的 prefill**（78 层 × 8 卡）。DSA-CP 按 TP 切分 batch：`num_tokens_pad = round_up(14, 8) = 16`，每卡只算 **2 个本地 token**（sfa_v1.py:396-401）——"14-token prefill 为何探针记 tokens=2"的谜底。长 prompt（~104 token）探针记 `tokens=13`（104/8）完全自洽。decode 每 `round_up(1,8)/8=1` token，对应 `tokens=1` 块。
- prefill 的 **layer 0（前 8 行）全部 8 卡命中竞态**：`snap_absmax=nan, ref_absmax≈0.0045, x_absmax≈2.5`——**同一份 x，裸执行读出全 NaN 垃圾，同步后重算正确** ⇒ 读早于写实锤。首个乱码 token '!' 的源头就是 prefill。
- 其后 616 行 `x_absmax=nan` 级联：layer 0 的垃圾经 residual stream 毒化全部 78 层。
- **`tokens=1` 块 5616 行（9 个 decode 步 × 78 层 × 8 卡）**：5607 行 NaN、每步恰有 1 行健康（layer 0，x≈2.3）⇒ **每个 decode 步都有约 7/8 的卡在 layer 0 重新竞态**——毒化不经缓存残留，而是每步在"SFA → 自定义算子"边界重新发生，token 2-10 因此全为 '!'。
- 二次干净冷启动复现（同 14-token prompt）结构完全一致：624 tokens=2（全部竞态）+ 5616 tokens=1，输出 `!!!!!!!!!!`。

**热态 req3（同一 prompt，输出正常）**：prefill 块 624 行**全部健康（ndiff=0）**；decode 块 4914/5616 行撕裂（如 `ndiff=1792/16384`、`8192/16384` 的半写状态），恰有一整卡 702 行健康。**解释**：热态下窗口收窄，只有紧邻的 clone（探针）能抓到 res 半写——这直接证明**自定义算子 kernel 与后继 stream op 之间没有完成顺序保证**（若在同一条 stream FIFO 里，clone 必等 kernel 完成）；而下游真实消费者（o_proj 链路）离得更远，读到时 kernel 已写完，故输出正常。

**"池 lazy `torch.empty` 未初始化"理论反驳**（用户问"是时序还是 empty"）：
1. `o_proj_full_pools` 是**类级持久池，init 时一次性分配**（sfa_v1.py:1090-1112），不发生在首请求路径；
2. S10 关掉整条 o_proj gather/池路径仍乱码；S11 在句柄 wait 后加同步仍乱码；
3. PR 14269 patch 不碰池，却彻底修复 ⇒ **与时序相关，与 empty 无关**。

### 8.10 如何判定"aclnn 调用"还是"kernel 直调"（代码判据）

判断一个算子是否走 aclnn 托管通道，看以下四个判据（本算子全部指向 kernel 直调）：

**判据一：有没有 aclnn 符号。** SFA 这类 aclnn 算子一定有 `EXEC_NPU_CMD(aclnnXxx, ...)`；而本算子在 `csrc/` 全目录 `grep -rn "aclnnBatchMatMulTranspose"` **零结果**——说明它根本没有 aclnn 版本。

```cpp
// 对照：SFA（aclnn 路径）csrc/attention/kv_quant_sparse_flash_attention/..._torch_adpt.h:135
EXEC_NPU_CMD(aclnnKvQuantSparseFlashAttention, ...);
// 宏内部第一步：动态查 aclnn 库符号（csrc/aclnn_torch_adapter/op_api_common.h:689）
static const auto getWorkspaceSizeFuncAddr = GetOpApiFuncAddr(#aclnn_api "GetWorkspaceSize");
static const auto opApiFuncAddr            = GetOpApiFuncAddr(#aclnn_api);
```

**判据二：参数是裸指针还是 aclTensor 描述符。** 本算子 adapter 全文仅 53 行，核心（`csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h:31-51`）：

```cpp
auto [tiling_tensor, block_dim] = bmm_trans::batch_matmul_transpose_tiling(...);  // 自己算 tiling
void *gm_a = tensor_a.data_ptr();      // ← 裸指针 void*，无 shape/dtype/读写角色信息
void *gm_b = tensor_b.data_ptr();
void *gm_c = tensor_c.data_ptr();
void *gm_tiling_data = tiling_tensor.data_ptr();
aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
at_npu::native::OpCommand cmd;
cmd.Name("batch_matmul_transpose");
cmd.SetCustomHandler([stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim]() -> int {
    batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
    return 0;
});
cmd.Run();
```

而 aclnn 路径先用 `ConvertTypes(...)` 把 `at::Tensor` 转成 **aclTensor 描述符**（含 shape/dtype/format 与读写角色），交给 `aclOpExecutor`，再调 `opApiFunc(workspace, size, executor, stream)` 提交。

**判据三：impl 里是 kernel 启动语法。** `csrc/batch_matmul_transpose/op_kernel/batch_matmul_transpose_kernel.cpp:808`：

```cpp
extern void batch_matmul_transpose_impl(
    void* stream, void* gm_a, void* gm_b, void* gm_c,
    void* gm_tiling_data, const uint32_t block_dim)
{
    batch_matmul_transpose<<<block_dim, nullptr, stream>>>(   // ← AscendC kernel 直调
        gm_a, gm_b, gm_c, gm_tiling_data);
}
```

`kernel<<<block_dim, l2ctrl, stream>>>(args)` = stream + block 数 + 裸地址 + tiling 指针，无 executor、无 workspace 协商、无 aclnn 语义，是"直接拉起 kernel"的标准写法。

**判据四：目录结构。** `csrc/batch_matmul_transpose/` 下是 `op_host/`（host 侧 tiling）+ `op_kernel/`（device 侧 AscendC kernel 源码）——自定义 AscendC 算子工程的标准布局；aclnn 算子是 CANN 内置 opapi 库，仓库里只有 `EXEC_NPU_CMD` 调用、没有源码。

**重要澄清：`SetCustomHandler` 本身不是判据。** `EXEC_NPU_CMD` 宏内部**同样**使用 `OpCommand + SetCustomHandler + cmd.Run()`（op_api_common.h:750-760）：

```cpp
at_npu::native::OpCommand cmd;
cmd.Name(#aclnn_api);
cmd.SetCustomHandler(acl_call);   // ← aclnn 路径也用 SetCustomHandler
cmd.Run();
```

真正的区别在 **handler 里执行的载荷**：

| | aclnn 路径（SFA） | 本算子 |
|---|---|---|
| handler 里执行 | `opApiFunc(workspace, size, executor, stream)` | `kernel<<<block_dim, nullptr, stream>>>(gm_a, gm_b, gm_c, tiling)` |
| 传入的是什么 | aclTensor 描述符 + aclOpExecutor | 裸 `void*` 地址 |
| CANN 是否知道读写集 | **知道**（executor 登记了输入/输出 tensor） | **不知道**（只有地址） |
| TASK_QUEUE_ENABLE=1 下能否正确排序 | 能（依赖可登记） | 不能（可被重排到生产者之前） |

**一句话判据：看 handler 里调的是 `aclnnXxx` 系列 op API（带 executor、带 aclTensor），还是 `kernel<<<...>>>(void*, void*, ...)` 裸指针 kernel 启动。前者 = aclnn 调用，后者 = kernel 直调。本算子属后者。**

### 8.11 两种调用方式的本质差异，以及 TASK_QUEUE_ENABLE=1 为什么放大成时序问题

**结论先行**：SFA 走"带依赖登记的 aclnn 托管通道"，`batch_matmul_transpose` 走"无依赖登记的裸 kernel 通道"；裸通道的正确性完全依赖 stream 的 FIFO 语义，而 `TASK_QUEUE_ENABLE=1` 的异步任务队列把 FIFO 保护弱化了。

| 维度 | SFA（aclnn） | batch_matmul_transpose（kernel 直调） |
|---|---|---|
| 提交入口 | `EXEC_NPU_CMD(aclnnKvQuantSparseFlashAttention, ...)` | `kernel<<<block_dim, nullptr, stream>>>(gm_a, gm_b, ...)` |
| 携带信息 | aclTensor 描述符 + aclOpExecutor（shape/dtype/format/读写角色全登记） | 只有裸 `void*` 地址（连"输入还是输出"都未告知运行时） |
| CANN 能否建立依赖 | 能：executor 里读写集完整，运行时知道"谁等谁" | **不能**：运行时只看到"在 stream S 上拉起 kernel K"，不知道 K 读了 SFA 写的 x |
| 依赖管理方式 | 运行时托管（自动插 event/排队） | 只能靠 stream 默认 FIFO 兜底 |

`TASK_QUEUE_ENABLE=1`（镜像默认）是 CANN 的**异步任务队列**模式：host 侧提交与 device 侧执行解耦，提交被批量入队、可重排、可与 HCCL 通信队列重叠执行。在此模式下：

- **aclnn 算子**：依赖已登记 → 重排时知道"SFA 必须先写完，v_up 才能读"，重排是安全的；
- **裸 kernel 直调**：运行时对它一无所知 → 重排时没有任何约束能拦住它，**可被调度到 SFA 内核之前执行，读到还没写入的 x**。

`TASK_QUEUE_ENABLE=0` 时提交退化为逐 op 同步、单队列 FIFO，裸 kernel 也天然排在 SFA 之后 → 窗口消失（E5 + E5-multi 共 8 次冷启动 / 16 次请求零复现）。

`TASK_QUEUE_ENABLE=2`（Level 2）**同样复现**（E2：5/5 冷启动 req1 乱码，见 9.7）：=2 不是"更安全的队列"，而是与 =1 同一套两级异步提交管线的更高优化档位，异步性与可重排性只增不减（语义与原理见 8.12）。

**所有实验现象与模型的对账**：

| 实验 | 模型解释 |
|---|---|
| S1a：算子**前** `synchronize()` → 修复 | 同步 flush 队列，SFA 已完成，裸 kernel 之后执行必然读到写完的 x |
| S1b：算子**后** `synchronize()` → 不修复 | 读早于写已发生，事后同步救不回已读走的垃圾 |
| S2a/S2b：前面插 aclnn `clone`（结果可丢弃）→ 修复 | clone 是带依赖登记的 aclnn op，在队列里形成有序点，裸 kernel 被间接"压"到 SFA 之后 |
| patch：换 `npu_transpose_batchmatmul`（aclnn）→ 修复 | 消费侧也变成托管通道，依赖可登记，重排安全 |
| expA/expB：去掉 dsa_cp / FLASHCOMM1 → 不复现 | 没有 HCCL 通信链插入，任务队列没有可重排的"缝隙"，FIFO 实际仍成立 |
| 首请求乱、热态正常 | 冷路径（首次 tiling/executor/HCCL）host 耗时长、提交抖动最大，窗口最宽；热态窗口收窄到仅紧邻探针可见（req3 撕裂快照），下游消费者读到时已写完 |

**边界澄清**：

1. 问题本质是**"裸发 + 异步可重排"的组合**，不是"aclnn 与 kernel 直调混用"本身：消费侧若也是 aclnn，混用无问题；消费侧裸发但环境为 FIFO 同步提交（`TASK_QUEUE_ENABLE=0`），也无问题。风险面是所有**裸指针直发的自定义算子**在异步队列模式下都有同样隐患，不止这一个。
2. **c8 / dsa_cp / FLASHCOMM1 是"窗口制造者"，不是致因**：c8 让 SFA 输出直接邻接裸算子（易损邻接），dsa_cp + FLASHCOMM1 把 HCCL 通信链塞进同一条 stream、给任务队列制造可重排缝隙，冷启动首请求把缝隙放大到必然踩中；去掉任何一个窗口不成立，裸算子照样裸，但不再出事。

**一句话收口**：SFA 是 aclnn 托管提交（登记读写集），`batch_matmul_transpose` 是裸 kernel 直调（未登记）；`TASK_QUEUE_ENABLE=1` 的异步可重排提交让裸 kernel 失去 FIFO 保护，被调度到 SFA 写 x 之前执行 → 读到未就绪数据 → 首请求乱码。

### 8.12 TASK_QUEUE_ENABLE=2 为什么同样出问题（E2 实验 + 官方语义，2026-12-10）

**实验结论**：`run_e2.sh`（min18 + `TASK_QUEUE_ENABLE=2`）+ `e_multi.sh` 5 轮严格冷启动，每轮 req1+req2：**5/5 轮 req1 乱码（`!!!!!!!!!!`）、req2 5/5 正常** —— 与 `=1` 基线 100% 同模式。汇总三档：`=0` → 8 次冷启动 16 请求零复现；`=1` → 稳定复现；`=2` → 稳定复现（详见 9.7）。

**官方语义**（torch_npu《PyTorch 网络模型移植&训练指南》/ `Ascend/pytorch` 仓库 `docs/zh/api/environment_variable/op_execution/TASK_QUEUE_ENABLE.md`）：

| 档位 | 官方描述 |
|---|---|
| `0` | 关闭 task_queue 算子下发队列优化（逐 op 同步提交） |
| `1` | Level 1 优化：将算子下发任务分为两段，一部分任务（**主要是 aclnn 算子的调用**）放到新增的**二级流水**，一、二级流水通过算子队列传递任务、相互并行，通过部分掩盖减少整体下发耗时 |
| `2` | Level 2 优化：**包含 Level 1 的全部优化**，并进一步平衡一、二级流水任务负载，**将 workspace 相关任务也迁移至二级流水**，掩盖效果更好、性能收益更大（该配置仅在二进制场景生效） |

**原理讲透——为什么 =2 救不了这个 bug**：

1. **=1 和 =2 是同一套两级异步提交管线的两个优化档位，不是两套不同安全性的机制**。host 侧有一条主流水（提交线程）+ 一条二级流水（task queue 线程，即 `libtorch_npu.so` strings 中可见的 `AsyncTaskQueueInterface.cpp`：环形队列 `write_idx/read_idx` + `efd_write/efd_read` eventfd 阻塞、`"taskqueue is full/empty"`），=1 把 aclnn 算子的 host 侧准备（tiling/executor/工作区）搬进二级流水；=2 再把 workspace 相关任务也搬进去——host 侧并行度更高、下发更快，**异步性和可重排性只增不减**。
2. **关键不变量：任何档位都不会给零依赖登记的裸 kernel 补上依赖信息**。`batch_matmul_transpose` 直调 `kernel<<<>>>`、无 `cmd.Input()` 注册、无 aclOpExecutor，在任何异步档位下对 CANN 运行时都是"看不见读写集的黑盒任务"——运行时既不会为它插屏障，也不会让它等 SFA。这个问题与档位正交。
3. **=2 甚至可能加宽窗口**：SFA 的 workspace 准备（`aclnnKvQuantSparseFlashAttentionGetWorkspaceSize` 等 host 侧工作）在 =2 下被迁入二级流水，与主流水并发执行——"SFA 准备完成 → SFA 内核真正落到设备 stream"这段链路在 host 侧被进一步拉长/解耦，裸 kernel 赶在 SFA 之前落地的机会不会变小。实验上 =2 与 =1 复现率同为 5/5=100%，与该模型一致。
4. **三档数据的单调性证据链**：=0（同步 FIFO）修复 ⇒ =1（两级流水）复现 ⇒ =2（两级流水 + 更多任务二级化）复现。说明竞态的必要条件是"异步可重排提交"本身，队列优化的具体档位只影响窗口宽窄，不决定窗口有无。
5. **工程含义**：不能指望调 `TASK_QUEUE_ENABLE` 档位规避此类裸发算子问题；官方推荐 =2（性能更好）只会让裸 kernel 隐患照旧。规避手段仍是 8.7 三条：**PR 14269（消费侧改 aclnn op）为正解**；`=0` 为 workaround（代价是下发性能，且会让官方的队列优化全部失效）；根治需自定义算子补全依赖登记（`cmd.Input()`/executor 化）。

## 九、逐实验详细记录（每次冷启动、每条请求、每个判定）

### 9.0 判定口径与实验方法

- **正常签名**：`1.  **识别核心实体与问题：`（temperature=0，max_tokens=10 的确定性输出）
- **乱码签名**：重复 token，如 `!!!!!!!!!!`、`SE SE SE SE…`、全空格、`LOVE SE LOVE…`、` done prob over prob…`、`! the1.1.1.1.`
- **冷启动定义**：`kill -9` 全部 `vllm serve` / `EngineCore` / `Worker_TP` 进程 → 确认 0 进程 → `rm -rf kernel_meta*`（清编译缓存，保证真正冷态）→ 起服务 → 等日志出现 `Application startup complete`
- **请求**：`POST /v1/chat/completions`，`messages=[{"role":"user","content":"中国首都是哪里"}]`，`max_tokens=10`，`temperature=0`（该 prompt 经 chat template 为 14 token）
- **环境**：itask `ga323`，8×hpu910a3，镜像 `vllm:v0.23.0-a3-openeuler-20260818163431_aarch64`，模型 glm-5.2-w4a8c8

### 9.1 阶段一：最小化复现与特性集（2026-12-09，每轮：冷启动 → 3×curl）

| 轮次 | 配置变化 | req1 输出 | req2/req3 | 判定 |
|---|---|---|---|---|
| original | 原始线上脚本（7 个 env + 4 项 additional-config + decode-cp 等） | 冷启#1 正常；冷启#2 `" done prob over prob…"` | 正常 | **复现（需冷启动，非 100% 必然）** |
| min1 | 只留 `TASK_QUEUE_ENABLE` + `enable_sparse_sfa_c8` | 正常 | 正常 | 不复现 |
| min2 | min1 + `--decode-context-parallel-size 8` | 正常 | 正常 | 不复现 |
| min3 | min2 + 全部 7 个原始 env | 正常 | 正常 | 不复现 |
| min4 | min3 + 完整 additional-config 4 项 | 乱码 | 正常 | **复现** |
| min5 | additional-config 只留 `sfa_c8` + `dsa_cp` | `"! the1.1.1.1."` | 正常 | 复现 |
| min6 | − `OMP_*` / `PYTORCH_NPU_ALLOC_CONF` / `HCCL_BUFFSIZE` | `"LOVE SE LOVE LOVE SE"` | 正常 | 复现 |
| min7 | − `VLLM_ASCEND_ENABLE_FLASHCOMM1` | 启动失败：`DSA CP requires SP to be enabled` | — | 启动约束（dsa_cp 依赖 SP） |
| min8 | − `HCCL_OP_EXPANSION_MODE=AIV` | `" SE SE SE SE SE SE SE SE"` | 正常 | 复现 |
| min9 | − `TASK_QUEUE_ENABLE=1` | `" SE SE SE SE SE SE SE SE"` | 正常 | 复现（此时=0 仍复现，见 9.3 E5 环境差异说明） |
| min10 | − `--decode-context-parallel-size 8` | `"          "`（全空格） | 正常 | 复现 |
| min11 | − `--enable-expert-parallel` | 启动失败：`Flash Comm v1 requires enable_expert_parallel=True` | — | 启动约束 |
| min12 | − `--enforce-eager` | 启动失败：`cudagraph_capture_sizes [1] does not contain values that are multiples of tp_size 8` | — | 启动约束 |
| min13 | − `--max-num-batched-tokens 1024` | `"!!!!!!!!!!"` | 正常 | 复现 |
| min14 | − `--max-num-seqs 1` | 启动失败：`aclnnMoeDistributeDispatchV4` tiling error 561002 | — | 启动约束 |
| min15 | − `--gpu-memory-utilization 0.95` | `"!!!!!!!!!!"` | 正常 | 复现 |
| min16 | − `--max_model_len 16384` | 启动失败：KV cache 需 55.22 GiB > 可用 1.28 GiB | — | 启动约束 |
| min17 | − `--seed 1024` | `"!!!!!!!!!!"` | 正常 | 复现 |
| min18 | − `--served-model-name` / − `--port 8000` | `"!!!!!!!!!!"` | 正常 | 复现（**最终最小配置**） |
| expA | min18 − `enable_dsa_cp`（保留 FLASHCOMM1 + sfa_c8） | `1.  **识别核心问题：** 用户` | 正常 | **不复现 → dsa_cp 必需** |
| expB | min18 − `FLASHCOMM1` − `enable_dsa_cp`（只留 sfa_c8） | `1.  **识别核心问题：** 用户` | 正常 | **不复现 → FLASHCOMM1 必需** |

注：min9 当时 `TASK_QUEUE_ENABLE=0` 仍复现，是因为该轮脚本仍带着 `decode-context-parallel-size 8` 等其它变量、且未清 `kernel_meta` 冷启动口径不同；后续 E5 用严格冷启动口径（全杀 + 清 kernel_meta）复测 `=0` 稳定正常（见 9.3）。

### 9.2 阶段二：根因定位实验（S 系列，2026-12-09 夜～12-10 凌晨）

所有 S 实验口径：恢复原始 `sfa_v1.py`（md5 `1269a9a3…`）→ 打点 → 冷启动 → req1（14 token）+ req2。

| 编号 | 目的 / 假设 | 改动（文件:行） | 冷启动轮次 | req1 输出 | req2 输出 | 判定 |
|---|---|---|---|---|---|---|
| S1a | 假设"输入 x 未就绪" | 自定义算子调用**前**插 `torch.npu.synchronize()`（:1348 区域） | 1 | `1.  **识别核心实体与问题：` | 正常 | **修复** → x 在算子执行时刻未就绪 |
| S1b | 验证"伤害在读取时刻而非下游" | 自定义算子调用**后**插 `torch.npu.synchronize()` | 1 | `!!!!!!!!!!` | 正常 | **不修复** → 乱数据已被读走 |
| S2a | 假设"与 aclnn op 触碰 x 有关" | `x = x.clone().view(...)`，算子读 clone | 1 | 正常 | 正常 | **修复** |
| S2b | 排除"内容/生命周期"理论 | clone 结果**丢弃**，算子仍读原始 x | 1 | 正常 | 正常 | **修复** → 只要 aclnn op 触碰 x 即恢复时序 |
| S2d | 排除"res 分配器复用"理论 | res 改持久预分配 buffer | 1 | `!!!!!!!!!!` | 正常 | **不修复** → 分配理论排除 |
| S3 | 排除"tiling slot 残留脏数据" | req2 改用 27-tok prompt（m-1=26 从未写过） | 1 | `!!!!!!!!!!` | 正常 | req2 正常 → **tiling slot 理论排除** |
| S7 | 假设"KV gather 未完成" | SFA 调用**前**插 `torch.npu.synchronize()` | 1 | 正常 | 正常 | **修复**，但解释为"同步点 flush 提交队列"（S9 反证非 KV 数据问题） |
| S9 | 直接验证 KV 异步 gather | 强制 KV all-gather `async_op=False`（探针确认 prefill 生效） | 1 | `!!!!!!!!!!` | 正常 | **不修复 → KV 异步 gather 路径排除** |
| S10 | 直接验证 o_proj gather/池路径 | 强制 `full_gather_o_proj_enabled=False`（探针确认生效） | 1 | `!!!!!!!!!!` | 正常 | **不修复 → o_proj 异步 gather/池路径排除** |
| S11 | 用户提议：句柄 wait 后补同步；排除池 empty | `_handle_o_proj_weight_switch_and_forward` 内 handle.wait() 后加 `torch.npu.synchronize()`（:1159-1167） | 1 | `!!!!!!!!!!` | 正常 | **不修复 → o_proj 句柄等待排除；empty 理论排除** |
| S12（失败） | 内容级探针 v1 | 探针自动解除武装（8 行后 rm `S12_ARM`） | 1 | error JSON（`KeyError 'choices'`） | — | **实验失败**：8 个 TP worker 共享文件，7 个 rank 的 `remove()` 抛 `FileNotFoundError` 致 worker 崩溃。教训：多 rank 文件探针必须只读，开关由宿主机控制 |
| S12b | 内容级实锤 | 探针只读：`res.clone()` 快照 → sync → 同 x/同权重重算对照 → 写日志（宿主机 touch/rm `S12_ARM`） | 2 | `!!!!!!!!!!`（两次均乱码） | 正常 | **实锤读早于写**（数据见 9.3） |
| S12b-热态 | 热态对照 | 同上，req3 同一 prompt | —（热态） | `1.  **识别核心实体与问题：` | — | 热态 prefill 624 行全健康；decode 仍有撕裂/NaN 行（见 9.3） |
| S12b-长 prompt | 验证 DSA-CP 切分公式 | prompt ≈104 token（`$LONG` 拼接） | 热态 | 正常 | — | prefill 探针 `tokens=13`（104/8）624 行全健康 → 切分公式自洽 |
| E5 | 验证 TASK_QUEUE 管线 | `run_e5.sh`：min18 + `TASK_QUEUE_ENABLE=0` | 3 | 3 次全部 `1.  **识别核心实体与问题：` | 正常 | **3/3 修复** |
| E5-multi | 多轮确认 `=0` 稳定性 | 同上，严格冷启动（全杀 + 清 kernel_meta），每轮 req1+req2 | 5 | 5 次全部正常 | 5 次全部正常 | **10/10 正常**（详见 9.4） |
| E2 | 验证 `TASK_QUEUE_ENABLE=2`（Level 2 档位） | `run_e2.sh`：min18 + `TASK_QUEUE_ENABLE=2`，`e_multi.sh` 5 轮严格冷启动 | 5 | 5 次全部 `!!!!!!!!!!` | 5 次全部正常 | **5/5 乱码，与 =1 同模式 → 不修复**（详见 9.7、8.12） |
| E3 | 排除"流 API 误用"假设 | `run_e3.sh`：min18 + `TASK_QUEUE_ENABLE=1`，适配器第 39 行 `.stream()` → `.stream(false)`（重编 vllm_ascend_C.so），`e3_multi.sh` 5 轮严格冷启动 | 5 | 5 次全部 `!!!!!!!!!!` | 5 次全部正常 | **5/5 乱码 → 假设排除**：问题在零依赖登记裸 kernel，与流获取方式无关（详见 9.8） |
| E4 | 验证 OpCommand 张量登记（官方推荐完整形态） | `run_e4.sh`：min18 + `TASK_QUEUE_ENABLE=1`，适配器 `.stream(false)` + `cmd.Input/Output` 登记（重编 vllm_ascend_C.so），`e4_multi.sh` 5 轮严格冷启动 | 5 | 5 次全部 `!!!!!!!!!!` | 5 次全部正常 | **5/5 乱码 → 登记路径无效**：问题在 custom handler 执行语义/跨任务同步，非 host 提交参数（详见 9.9） |
| patch ×2 | PR 14269 修复验证 | 应用 PR 14269（自定义算子 → `npu_transpose_batchmatmul`） | 2 | 两次均 `1.  **识别核心实体与问题：` | 正常 | **2/2 修复** |

### 9.3 S12b 探针原始数据摘录

**探针逻辑**（`_v_up_proj` 自定义算子调用之后，仅当宿主机存在 `S12_ARM` 文件时执行）：

```python
_snap = res.clone()                    # 未同步快照
torch.npu.synchronize()                # 等所有已提交工作完成
_ref = torch.empty_like(res)
torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, _ref)   # 同一 x/同权重重算
torch.npu.synchronize()
# 比较 ndiff / absmax，追加写 S12_PROBE.log
```

**req1（冷启动首请求，输出 `!!!!!!!!!!`）**：日志 6240 行 = 624 行 `tokens=2` + 5616 行 `tokens=1`；NaN 行 6231，健康行（ndiff=0）**恰 9 行**。

前 8 行原样（prefill 的 layer 0，8 个 rank 各一行）：

```
tokens=2 ndiff=32767/32768 snap_absmax=nan ref_absmax=0.00454712 x_absmax=2.54688
tokens=2 ndiff=32768/32768 snap_absmax=nan ref_absmax=0.00445557 x_absmax=2.5625
tokens=2 ndiff=32768/32768 snap_absmax=nan ref_absmax=0.00421143 x_absmax=2.46875
tokens=2 ndiff=32768/32768 snap_absmax=nan ref_absmax=0.00457764 x_absmax=2.5
tokens=2 ndiff=32768/32768 snap_absmax=nan ref_absmax=0.00430298 x_absmax=2.60938
tokens=2 ndiff=32768/32768 snap_absmax=nan ref_absmax=0.00567627 x_absmax=2.92188
tokens=2 ndiff=32768/32768 snap_absmax=nan ref_absmax=0.00460815 x_absmax=2.5
tokens=2 ndiff=32766/32768 snap_absmax=nan ref_absmax=0.00427246 x_absmax=2.375
```

解读：同一份 x（`x_absmax≈2.5` 正常）、同一权重、同一算子——**未同步执行结果全 NaN（`snap_absmax=nan`），同步后重算结果正确（`ref_absmax≈0.0045`）**。这是"读早于写"的直接内容级证据；且 8 个 rank 全部命中。

9 行健康行（decode 每步 layer 0 各一行，行号 631/1256/1879/2504/3128/3752/4372/5000/5622），形如：

```
tokens=1 ndiff=0/16384 snap_absmax=0.00424194 ref_absmax=0.00424194 x_absmax=2.32812
```

即每个 decode 步都有约 7/8 的卡在 layer 0 重新竞态，毒化不经缓存残留而是每步重发，故 10 个输出 token 全为 '!'。

**req3（热态，同一 prompt，输出正常）**：6240 行 = 624 `tokens=2` + 5616 `tokens=1`；NaN 行 4914，`ndiff=0` 行 1326（= prefill 624 全健康 + decode 702 健康）。

- prefill 624 行全部健康，形如 `tokens=2 ndiff=0/32768 snap_absmax=0.00445557 ref_absmax=0.00445557 x_absmax=2.5625`（快照==重算）
- decode NaN 行的 ndiff 分布（全为 256 的整数倍，即整 head 粒度）：`8192×2592、2304×1258、6400×592、8448×160、2560×148、9216×101、1536×58、1792×4、2048×1`，样例行：
  `tokens=1 ndiff=1792/16384 snap_absmax=nan ref_absmax=nan x_absmax=nan`
- 解读：热态下窗口收窄，只有紧邻探针（clone/重算）能抓到未完成数据；下游真实消费者（o_proj 链路）离得远、读到时数据已完整，故输出正常。热态探针自身也参与竞态，其 NaN 行**不能**直接等价于"消费者读到了垃圾"；决定性证据以冷态 req1 prefill 的 `ref 正确 vs snap 全 NaN` 为准。

**二次干净冷启动复现**：同 14-token prompt，结构完全一致（624 `tokens=2` 全部竞态 + 5616 `tokens=1`，输出 `!!!!!!!!!!`）。

**长 prompt 对照（热态）**：prompt ≈104 token，prefill 探针 `tokens=13`（104/8），624 行全部健康（ndiff=0），输出正常——验证 DSA-CP 切分公式 `round_up(num_tokens, tp_size)/tp_size`，也说明热态长 prefill 不触发竞态。

### 9.4 E5-multi 五轮严格冷启动明细（2026-12-10）

脚本 `e5_multi.sh`：每轮 `kill -9` 全部进程 → 清 `kernel_meta*` → `bash run_e5.sh`（`TASK_QUEUE_ENABLE=0`）→ 等 READY → req1 → req2。

| 轮次 | 开始时间 | 服务就绪 | req1 输出 | req2 输出 | 判定 |
|---|---|---|---|---|---|
| RUN 1 | 01:34:53 | 是 | `'1.  **识别核心实体与问题：'` | `'1.  **识别核心实体与问题：'` | ✅ |
| RUN 2 | 01:38:24 | 是 | `'1.  **识别核心实体与问题：'` | `'1.  **识别核心实体与问题：'` | ✅ |
| RUN 3 | 01:42:10 | 是 | `'1.  **识别核心实体与问题：'` | `'1.  **识别核心实体与问题：'` | ✅ |
| RUN 4 | 01:45:56 | 是 | `'1.  **识别核心实体与问题：'` | `'1.  **识别核心实体与问题：'` | ✅ |
| RUN 5 | 01:49:42 | 是 | `'1.  **识别核心实体与问题：'` | `'1.  **识别核心实体与问题：'` | ✅ |

结束状态：`ALL DONE`，进程数 0。累计 **8 次冷启动 / 16 次请求零复现**（本轮 5 轮 10 次 + 此前 E5 3 轮 6 次）。

### 9.5 每轮实验后的环境状态记录

- 每轮实验结束均执行：kill 全部 `vllm serve`/`EngineCore`/`Worker_TP` → `sleep 8` → 校验 `pgrep` 计数为 0、`npu-smi info` 8 卡 OK（曾发生 S9 期间残留进程导致 OOM 的事故，此后每轮强制校验）。
- 全部实验结束后：`sfa_v1.py` 从 `sfa_v1.py.orig.bak` 恢复，md5 `1269a9a3032ec15c8ae542997d097622` 校验一致；进程 0；8 卡 OK。
- 文档与脚本已同步容器工作目录（`experiment-min-repro.md`、`e5_multi.sh`）。

### 9.6 实验操作教训（记录备查）

1. **多 rank 文件探针必须只读**：S12 v1 的自动解除武装在 8 个 worker 间竞争，`FileNotFoundError` 直接崩掉 7 个 worker；改为宿主机 touch/rm 控制开关、探针内全部文件操作 try/except。
2. **冷启动口径必须统一**：min9 与 E5 的差异说明，不清 `kernel_meta`、不彻底杀进程时"冷启动"不成立，结论会被污染。
3. **env 生效性不能用 `/proc/<pid>/environ` 判断**：vLLM spawn 链路在 exec 后运行时注入，必须用进程内探针 dump `os.environ`（S6 已实锤）。
4. **shell 引号陷阱**：长 prompt 拼接用嵌套 `$(python3 -c ...)` 易丢变量，改为本地生成 JSON 文件后 `curl -d @file`。

### 9.7 E2 五轮严格冷启动明细（TASK_QUEUE_ENABLE=2，2026-12-10）

脚本 `e_multi.sh run_e2.sh 5`：每轮 `kill -9` 全部进程 → 清 `kernel_meta*` → `bash run_e2.sh`（min18 + `TASK_QUEUE_ENABLE=2`）→ 等 READY → req1 → req2。

| 轮次 | 开始时间 | req1 输出 | req2 输出 | 判定 |
|---|---|---|---|---|
| RUN 1 | 02:39:00 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：'` | 乱码 |
| RUN 2 | 02:42:43 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：'` | 乱码 |
| RUN 3 | 02:46:27 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：'` | 乱码 |
| RUN 4 | 02:50:11 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：'` | 乱码 |
| RUN 5 | 02:53:54 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：'` | 乱码 |

结束状态：`ALL DONE`，进程数 0，8 卡 OK，`sfa_v1.py` md5 `1269a9a3032ec15c8ae542997d097622` 与原版一致。**req1 5/5 乱码、req2 5/5 正常** —— `=2` 复现率与 `=1` 一致（100%），与 `=0`（8 次冷启动 16 请求零复现）形成对照，坐实竞态根因在"异步可重排提交管线 × 零依赖登记裸 kernel"，与队列优化档位无关（原理见 8.12）。

`run_e2.sh`（容器 `/a3_inference/itask/workdir/gch02599191/glm52/`，与 `e_multi.sh` 同批拷入并 chmod +x）：

```bash
#!/bin/bash
# E2: min18 + TASK_QUEUE_ENABLE=2 (advanced async task queue mode)
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export TASK_QUEUE_ENABLE=2
vllm serve /home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model \
    --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --quantization ascend --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > ./glm_e2.log 2>&1 &
```

注：`e_multi.sh` 的 READY 等待循环硬编码 grep `glm_e2.log`，仅与 `run_e2.sh` 配套；通用化需将日志名参数化。

### 9.8 E3 五轮严格冷启动明细（stream(false) 假设排除，2026-12-10）

**背景与假设**：用户读官方 TaskQueue 算子开发文档后提出——适配器 `aclrtStream stream = c10_npu::getCurrentNPUStream().stream();` 的无参 `.stream()` 会清空队列、破坏 TaskQueue 异步下发流水线；文档亦指出"使用 `stream(false)` 但不使用 OpCommand 入队列、直接启动内核，绕过了队列的串行化，可能导致内核在设备上的执行顺序与 Host 不一致，造成数据错误等问题"。E3 设计：仅把第 39 行改为 `.stream(false)`（OpCommand 入队路径不变），验证"流 API 误用"是否为根因。

**改动**（容器内 `csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h`，备份 `.orig_bak_e3`）：

```diff
-    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
+    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
```

**构建链路**（editable install 覆盖生效）：cmake configure 到 `build_e3/`（须 `-DASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0` 显式传入——CMake 不读环境变量 export；候选路径逻辑见顶层 `CMakeLists.txt:40-49`）→ `build.make` 确认 6 个 TU（NPUBridge/NPUStorageImpl/tiling_data/camem_allocator/torch_binding/torch_binding_meta）→ CMake 4.4 便利目标名为 `csrc/<rel>.o`（不带 `CMakeFiles/vllm_ascend_C.dir/` 前缀，旧式目标名报 "No rule to make target"）→ 串行 `make` 6 个 TU + 手工执行 `link.txt`（`lib/libvllm_ascend_kernels.so` 复用现成副本，避免连带 ascendc kernels 构建）→ 产物 `build_e3/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so`。

**就位验证**：新 so 符号 `U _ZN11vllm_ascend27batch_matmul_transpose_implEPvS0_S0_S0_S0_j` 与原版一致；`torch_binding.cpp.o`（04:52:10）晚于 header 改动（04:12:06）确认编入；替换后 md5 `a262913178754460a53e637db14dc950`，原 so 备份 `.orig_bak_e3`（md5 `6f263a0575eb9783ca407d8709a79f0a`）。

**结果**（`e3_multi.sh run_e3.sh 5`，`TASK_QUEUE_ENABLE=1` 基线口径，每轮全杀进程 + 清 `kernel_meta`）：

| 轮次 | 开始时间 | req1 输出 | req2 输出 | 判定 |
|---|---|---|---|---|
| RUN 1 | 05:20:45 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |
| RUN 2 | 05:24:29 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |
| RUN 3 | 05:28:13 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |
| RUN 4 | 05:31:57 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |
| RUN 5 | 05:35:41 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |

结束状态：`ALL DONE`，进程数 0，8 卡 OK，`sfa_v1.py` md5 `1269a9a3032ec15c8ae542997d097622` 与原版一致；header 与 so 已从 `.orig_bak_e3` 复原，`kernel_meta` 清零。**req1 5/5 乱码、req2 5/5 正常** —— 与 E2 同模式。

**结论**：

1. **排除"流 API 误用"为根因**：即便不排空（`stream(false)`），乱码照旧 5/5。此前理论张力（"若无参 `.stream()` 真排空队列，原代码应安全"）至此消解——问题不在排空行为本身。
2. **巩固根因链**：`OpCommand::SetCustomHandler` 的 custom handler 里 `kernel<<<>>>` 裸直发、零 `cmd.Input()/Output()` 张量登记，TaskQueue 对该任务"看不见读写集"，任何 stream 获取方式（排空与否）都不补依赖——与官方文档"`stream(false)` + 不入队直发内核绕过串行化 → 设备与 Host 顺序不一致 → 数据错误"的警告完全吻合。
3. **下一杠杆（E4 候选）**：`cmd.Input(tensor_a).Input(tensor_b).Output(tensor_c)` 张量登记（`OpCommand.h` API 已确认存在），验证"补全依赖登记"能否在保留 `TASK_QUEUE_ENABLE=1` 的前提下修复；若成立则给出比 PR 14269 更轻量的根治路径。

`run_e3.sh`（容器 `/a3_inference/itask/workdir/gch02599191/glm52/`，与 `e3_multi.sh` 同批）：

```bash
#!/bin/bash
# E3: min18 + TASK_QUEUE_ENABLE=1 (基线口径)
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export TASK_QUEUE_ENABLE=1
vllm serve /home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model \
    --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --quantization ascend --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > ./glm_e3.log 2>&1 &
```

**构建方法论教训**：

1. CMake 不读环境变量 `ASCEND_HOME_PATH`，必须 `-DASCEND_HOME_PATH=...` 传入（setup.py 的 `check_or_set_default_env` 同理）。
2. CMake 4.4 生成的便利目标名为 `csrc/<rel>.o`（不带 `CMakeFiles/<target>.dir/` 前缀），旧式目标名报 "No rule to make target"。
3. 改头文件只影响包含它的 TU（`torch_binding.cpp`）；`-fvisibility=hidden` 下适配器函数体编在 vllm_ascend_C.so 内 → 改 header 只需重编 vllm_ascend_C.so，kernels.so 不动。

### 9.9 E4 五轮严格冷启动明细（stream(false) + OpCommand 张量登记，2026-12-10）

**背景**：E3 排除"流 API 误用"后，按用户指示补上 E4——官方文档推荐的完整正确适配模式：`stream(false)` + OpCommand 入队列 + `cmd.Input()/Output()` 张量登记（让 TaskQueue 看见读写集、恢复串行化）。这是 E3 的递进，也是用户最初假设的完整形态。

**改动**（容器内 `csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h`，备份 `.orig_bak_e4`，基于原版两处改动）：

```diff
-    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
+    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
     at_npu::native::OpCommand cmd;
     cmd.Name("batch_matmul_transpose");
+    cmd.Input(tensor_a).Input(tensor_b).Output(tensor_c);
```

签名依据（`OpCommand.h:48-101`）：`Input(const at::Tensor&)`（需 contiguous，默认）、`Output(at::Tensor&)`，均返回 `OpCommand&` 可链式；登记放在 `SetCustomHandler` 之前、`Run()` 之前。

**构建**：复用 `build_e3/`。**踩坑——首次构建无效**：`make` 依赖扫描未触发 `torch_binding.cpp.o` 重编（`.d` 文件虽列了 header，但 make 仍判最新；产物 so md5 `a262913...` 与 E3 完全相同，张量登记代码根本没编进去）。修复：`rm -f torch_binding.cpp.o torch_binding.cpp.o.d && make csrc/torch_binding.o` 强制重编（`.o` 时间戳 05:45:31 晚于 header 改动 05:43:57、体积 10076080→10079704），relink 后 md5 `c22bd58eec1059eed6306f71cf66e47c` ≠ E3 的 `a262913...`，确认 E4 代码编入。

**就位验证**：运行中 so md5 `c22bd58e...`；符号 `U _ZN11vllm_ascend27batch_matmul_transpose_impl...` 与原版一致；原 so 备份 `.orig_bak_e4`（md5 `6f263a0575eb9783ca407d8709a79f0a`）。

**结果**（`e4_multi.sh run_e4.sh 5`，`TASK_QUEUE_ENABLE=1` 基线口径，每轮全杀进程 + 清 `kernel_meta`）：

| 轮次 | 开始时间 | req1 输出 | req2 输出 | 判定 |
|---|---|---|---|---|
| RUN 1 | 05:46:11 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |
| RUN 2 | 05:49:55 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |
| RUN 3 | 05:53:39 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |
| RUN 4 | 05:57:24 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |
| RUN 5 | 06:01:23 | `'!!!!!!!!!!'` | `'1.  **识别核心实体与问题：` | 乱码 |

结束状态：`ALL DONE`，进程数 0，8 卡 OK，`sfa_v1.py` md5 `1269a9a3032ec15c8ae542997d097622` 与原版一致；header/so 已从 `.orig_bak_e4` 复原，`kernel_meta` 清零。**req1 5/5 乱码、req2 5/5 正常** —— 与 E2/E3 同模式。

**结论**：

1. **排除"OpCommand 张量登记缺失"为直接根因**：即便补全 `Input/Output` 登记（官方文档推荐的完整正确形态），乱码照旧 5/5。`cmd.Input()/Output()` 在 `SetCustomHandler + cmd.Run()` 路径下不产生设备级排序效果（或排序了但竞态另有来源）。
2. **递进排除链**：流 API 选择（E3）× 张量登记（E4）均不修复 ⇒ 问题不在自定义算子侧的 host 提交参数，而在更深处——custom handler 的执行语义（handler 在 TaskQueue 二级流水线程中执行、内部 `kernel<<<>>>` 直发，TaskQueue 对其设备时序不可见/不可控），或 aclnn 生产者与 custom handler 消费者的跨任务同步机制本身。
3. **PR 14269 修复方式的再理解**：把消费者从"自定义算子 kernel 直发"整体替换为"aclnn 托管算子 `npu_transpose_batchmatmul`"，等于让消费者也进入 executor 托管通道——这从结构上消除了"裸 kernel 无 executor"的不对称，而非调参可平替。

### 9.10 E6 静态取证：为什么登记了也没用（2026-12-10，纯分析不改码）

**取证对象**：容器内 `torch_npu/lib/libtorch_npu.so`（82MB，符号+字符串）、`csrc/batch_matmul_transpose/op_kernel/batch_matmul_transpose_kernel.cpp:810`、官方 TASK_QUEUE_ENABLE 文档（hiascend Pytorch 2600 环境变量参考，WebSearch 成功命中全文）。

**事实 F1（kernel 完全裸直调）**：`batch_matmul_transpose_impl`（`op_kernel/batch_matmul_transpose_kernel.cpp:810-823`）函数体只有一句 `batch_matmul_transpose<<<block_dim, nullptr, stream>>>(...)`——没有 rtSetParams、没有图化、没有任何 executor 登记动作。这就是"裸 kernel"的代码级定义。

**事实 F2（官方文档实锤二级流水语义）**：TASK_QUEUE_ENABLE 官方文档原文——"Level 1 optimization: ... splits operator dispatch tasks into two stages. A portion of the tasks (**primarily the invocation of aclnn operators**) is placed on the newly added **second-level pipeline**. The first-level and second-level pipelines transfer tasks through the operator queue and **run in parallel with each other**"。即：=1/=2 时，**aclnn 算子被分到二级流水与一级流水并行执行**，跨级之间依赖靠 executor 登记的读写集重建；=0 时单队列同步 FIFO，窗口关闭（与 E5/E2 实测一致）。

**事实 F3（customHandler 走的是一条字符串可见的分支）**：`libtorch_npu.so` 中提取到日志字符串 `"ExecFunc: Op %s Run with customHandler, ret = %d."`（出现两次，对应 `at::internal` 与主实现两处），符号表存在 `at_npu::native::OpCommand::SetCustomHandler(std::function<int()>)`、`OpCommand::Run()`、`OpApiGetTaskQueueEnable()`。即：`SetCustomHandler` 后 `Run()` 走"ExecFunc with customHandler"分支——handler 本身作为任务体被流水派发，但其**内部**的 `kernel<<<>>>` 用的是 host 侧预先捕获的裸 `aclrtStream` 指针，executor 对这次 launch 的设备时序不可见。

**推理链（E4 失败的机制解释）**：

1. E4 的 `cmd.Input()/Output()` 登记只进入 OpCommand 的**任务元数据**（图化场景的输入输出描述）；在 customHandler 分支中，真正的设备 launch 发生在 handler 回调内部、用捕获的 stream 直发——executor 排序的对象是"handler 任务"，管不到"handler 内部直发 kernel 与 aclnn 二级流水任务"之间的设备时序。
2. 一级/二级流水**并行**（F2）⇒ aclnn 生产者（SFA 的 `npu_quant_matmul` 等）在二级流水上的执行时机，与 customHandler 任务在一级流水上被派发、内部直发 kernel 的时机，**没有设备级依赖边** ⇒ 裸 kernel 可在 SFA 写 x 之前落地 ⇒ NaN ⇒ 首请求乱码。这与 E3（换流获取方式无效）自洽：两条流水都在用同一个计算流，换 `.stream(false)` 不创造依赖边。
3. PR 14269 把消费者替换为 aclnn 托管的 `npu_transpose_batchmatmul` 后，生产者与消费者**同处 executor 托管通道**（同在水池/二级流水语义下），依赖可被 executor 正确排序 ⇒ 2/2 修复。

**根治结论（三层，按推荐顺序）**：

- **R1（推荐，PR 14269 路线）**：删除自定义算子直调，改用 aclnn 托管算子（`torch_npu` 的 `npu_transpose_batchmatmul`）。结构性消除"裸 kernel 无 executor"不对称，保留 TASK_QUEUE_ENABLE=1/2 性能收益。已有 2/2 修复证据。
- **R2（若必须保留裸 kernel，保守同步）**：在 `cmd.Run()` 前后加 stream/event 屏障（如记录当前流 event、handler 内 `aclrtWaitEvent`，或强制本算子走同步提交路径），用显式设备同步把裸 kernel 拉回 FIFO 语义。代价：该算子处引入流水气泡，损失部分性能。可作 E5 候选实验（改 header 重编，方法同 E3/E4）。
- **R3（部署规避，已验证）**：`TASK_QUEUE_ENABLE=0`——E5 5/5 修复；代价是全局丢调度优化。

**仍开放的最后疑问（若要追到 torch_npu 内部）**：customHandler 分支里 `Input/Output` 登记是否完全被丢弃（"bypass"警告的确切官方措辞仍未检索到；本轮 WebSearch 命中 TASK_QUEUE_ENABLE 文档全文但仍无该警告原文）。对根治决策无影响——E4 的 5/5 实测已给出行为级答案。

**E6 取证教训**：`OpCommand.h` 头文件只能证明 API 存在，不能证明 customHandler 分支消费了登记；行为级实验（E4）+ 二进制字符串/符号取证（E6）组合才是有效证据链。

## 十、2026-12-10 补充实验（实锤 + 官方底层接入 + 全部同步手段 + 内容级探针），详见 `experiment-e8-e9-aclnn.md`

新容器 `ga326`（同镜像，`sfa_v1.py` md5 `1269a9a3…`、原 so md5 `6f263a05…` 均与本文一致），严格冷启动口径，共 21 次冷启动：

| 组 | 消费侧实现 | 轮数 | req1 |
|---|---|---|---|
| baseline | 原样（`OpCommand::Run()` + `SetCustomHandler` 裸指针直发） | 4 | **4/4 乱码** |
| A | 换 aclnn `npu_transpose_batchmatmul` | 3 | **3/3 正常** |
| E8 | 官方底层接入 `OpCommand::RunOpApiV2` + `stream(false)`（照 lower_layer_access 模板） | 3 | 3/3 乱码 |
| E9 / E10B | E8 + handler 内 launch **前** 流级 / 设备级同步 | 2 / 2 | 2/2、2/2 乱码 |
| E12 / E14 | E8 + handler 内 launch **后** 流级 / 设备级同步 | 2 / 2 | 2/2、2/2 乱码 |
| **E15** | 原样 + 喂算子前 `x = x.clone()` | 3 | **3/3 正常** |
| E16 | 内容级探针（见下） | 1 | 乱码（预期） |

结论（**修正本文 §8.1/§8.9 的"读早于写"定性**）：

1. **实锤**：只改消费侧调用方式，裸 kernel 4/4 乱码 vs aclnn 3/3 正常。
2. **官方"底层接入"不修**：`EXECUTE_OPAPI_V2` 入队时被降级为 `EXECUTE_OPAPI`（`OpParamMaker.cpp` `CopyFunc`），exec 仍只调 `customHandler()`；官方两条路径解决的是"正确入队 + stream/lambda 生命周期"，不提供设备侧读写依赖。E4 的 `cmd.Input/Output` 在 customHandler 分支是**死代码**（`InnerRun`/`ExecFunc` 都短路），E3 的 `.stream()`/`.stream(false)` 无差别也是必然（前者只是 `MakeSureQueueEmpty`）。
3. **所有同步/入队改造共 11 次冷启动全部无效**（含 handler 内 launch 前/后 × 流级/设备级），且已用单元测试确认新 so 生效（`[E10B] aclrtSynchronizeDevice ret=0`、`MAXDIFF 0.0`）⇒ **这不是时序/依赖问题**。
4. **E16 内容级探针推翻"输入没写完"**：req1 layer0 处 `x` 干净（absmax 2.6、无 NaN）、算子前后 `ndiff_x=0`（未被改写），但算子输出 `res` 是 NaN ⇒ 干净输入 + 干净权重 → NaN 输出。
5. **`x = x.clone()` 能修（3/3）**：它不改内容，只改 **x 与 res 的地址/分配布局** ⇒ 嫌疑转向地址语义，最可疑的是本算子独有的 tiling 传递方式（`op_host/batch_matmul_transpose.h:104-116`：静态 GM buffer + host 同步 `aclrtMemcpy` + `at::from_blob(设备指针, …, at::kByte)` 假 CPU tensor）。
6. **可用修复**：止血 `x.clone()`（1 行，3/3）或换 aclnn（3/3）；兜底 `TASK_QUEUE_ENABLE=0`；根治走算子 aclnn 化（opapi）。**不要再往"补同步/补登记/换入队接口"方向投入**——已 11 轮证伪。
7. **下一步最便宜的三个探针**：① handler 内把 tiling D2H 出来与 host 侧逐字段比对；② launch 后 dump `res` 区分"没写/写 NaN/写部分"；③ 持久 res buffer 用 3 轮口径复测（本文 S2d 只有 1 轮）。
### 9.11 E7 系列：让裸 kernel 直调适配 TASK_QUEUE_ENABLE 的修复攻关（2026-12-10，6 组实验 + 1 组复验 + 1 组判定探针）

**背景**：E4/E6 已证明"张量登记"无效、根因在"裸 kernel 无依赖登记 × 二级流水异步提交"。本节目标是**保留裸 kernel 直调**，找到能在 `TASK_QUEUE_ENABLE=1` 下正确工作的修复。判定口径：每轮严格冷启动，跑 2 轮（用户指示：前 2 轮乱码即否定；req1 正常签名 `1.  **识别核心实体与问题：`，乱码签名 `!!!!!!!!!!`）。

**全部实验与结果**：

| 实验 | 改动 | 通道/性质 | 结果 |
|---|---|---|---|
| E7-A | 改用 `OpCommand::RunOpApi("batch_matmul_transpose", handler)` | EXECUTE_OPAPI（纯 customHandler） | **3/3 乱码** ❌ |
| E7-B | `cmd.Sync()` 放在 `cmd.Run()` 前 | 只同步当前流（`AclrtSynchronizeStreamWithTimeout`） | **3/3 乱码** ❌ |
| E7-D | `c10_npu::npuSynchronizeDevice()` 放在 `cmd.Run()` 前 | 排空队列 + 设备同步 | **2/2 乱码** ❌ |
| E7-G | C++ 内 `tensor_a.clone()`（结果丢弃）在 `cmd.Run()` 前 | aclnn 有序点（S2b 机制的 C++ 版） | **2/2 乱码** ❌ |
| E7-H | 同步 + 判定探针：同步后把 x 拉到 host 检查 NaN | 判定性探针 | **2/2 乱码**；探针 24960 行中 **15362 行（61.5%）x 仍含 NaN/Inf** |
| S1a 复验 | Python 层 `_v_up_proj` 内、算子调用前 `torch.npu.synchronize()` | Python 层设备同步 | **4/4 正常** ✅ |
| **E7-I** | `c10_npu::npuSynchronizeDevice()` 放在**函数入口、tiling 计算之前** | 纯 C++ 侧入口同步 | **4/4 正常** ✅ **修复成立** |

**关键源码取证（本轮新增）**：

1. `THNPModule_npuSynchronize`（`torch_npu/csrc/npu/Module.cpp:603-610`）：
   ```cpp
   pybind11::gil_scoped_release no_gil;
   c10_npu::npuSynchronizeDevice();
   ```
   ⇒ **Python 的 `torch.npu.synchronize()` 与 E7-D 调用的是同一个 C++ 函数**。S1a 有效 / E7-D 无效，唯一变量是**调用位置**。

2. `npuSynchronizeDevice`（`NPUStream.cpp:554-580`，v2.6.0）：
   ```cpp
   if (c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
       NPUStatus ret = c10_npu::emptyAllNPUStream(check_error);   // 排空队列
   }
   auto acl_ret = c10_npu::acl::AclrtSynchronizeDeviceWithTimeout();
   ```

3. `emptyAllNPUStream`（`NPUStream.cpp:448-464`）：只遍历 `default_streams[i].repo` 调 `MakeSureQueueEmpty`；`default_streams[i].stream == nullptr` 时直接 `continue`。

4. **tiling 实现的同步点干扰源（不是根因）**（`op_host/batch_matmul_transpose.h:104-118`）：
   ```cpp
   static auto global_tiling_data = at::empty({tilingSize * MAX_CAPTURE_NUM},
       at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device()));
   aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize,
               &matmulTilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
   ```
   ⇒ 静态 lazy 分配 + **裸 ACL 同步 H2D 拷贝**，绕开 stream/executor。
   **措辞更正（重要）**：它**不是乱码的根因**——根因是"两级流水队列并行 + 裸 kernel 无依赖登记"（见 9.12 Q1/Q2）。它只解释**为什么同步点必须放在 tiling 之前**：同步点落在它之后时，`npuSynchronizeDevice()` 内部 `emptyAllNPUStream()` 的排空无法完整覆盖 SFA 仍 pending 在队列中的任务（E7-H 探针实测：同步后仍有 61.5% 的调用 x 为 NaN）。

**机制闭环**：

- `TASK_QUEUE_ENABLE=1`：aclnn 算子（SFA 写 x）进**二级流水队列**，由队列线程**异步提交**到计算流；裸 kernel 由 host **直接 launch** 到同一计算流。两条通道并行，**host 调用顺序不保证设备执行顺序** ⇒ 裸 kernel 可先于 SFA 落地 ⇒ 读未写完的 x ⇒ NaN ⇒ 首请求乱码。
- E7-B/E7-D 失效：纯 host 同步只能等"已提交"的任务；tiling 里的 `aclrtMemcpy` 与 `static at::empty` 已介入队列状态，同步点放在其后无法把 SFA 的 pending 任务正确排空（E7-H 探针实测 61.5% 的调用 x 仍 NaN，直接量化证明）。
- E7-G 失效：C++ 内的 aclnn `clone` 同样走二级流水，与 SFA 无强制依赖边，不能"压"住裸 kernel；而 S2b 的 Python 层 clone 之所以有效，是因为它发生在 `torch.empty`/`aclrtMemcpy` 之前，等效于更早的有序点。
- **E7-I 有效**：在函数入口（任何 tiling 操作之前）做设备级排空+同步，保证 SFA 全部完成后才进入后续流程，裸 kernel launch 时 x 已就绪。

**修复方案排序（最终）**：

| 优先级 | 方案 | 正确性 | 性能 | 说明 |
|---|---|---|---|---|
| 1 | **PR 14269**：换 `torch_npu.npu_transpose_batchmatmul`（aclnn 托管） | ✅ 2/2 | 无损 | 结构性消除"裸 kernel 无 executor"不对称，**首选** |
| 2 | **E7-I**：算子入口 `npuSynchronizeDevice()` | ✅ 4/4 | 有损（每次调用全设备同步） | 必须保留裸 kernel 时的正确性方案；建议叠加"仅 prefill / 仅首请求"条件以降低开销 |
| 3 | `TASK_QUEUE_ENABLE=0` | ✅ 16/16 | 全局丢调度优化 | 部署兜底 |
| — | E7-A/B/D/G | ❌ | — | 已实测否定，不再考虑 |

**E7 系列实验教训**：

1. **"同函数不同位置结果不同"必须先排除调用环境差异**：E7-D 与 S1a 调同一函数却结果相反，逼出"同步点位置"这一关键变量；若当时直接接受"同步无效"结论就会错失 E7-I。
2. **判定性探针（E7-H）比反复试方案更高效**：一次探针（24960 行、61.5% NaN）就把"同步是否真的让 x 就绪"量化钉死，避免了继续盲试。
3. **必须验证旧结论的可复现性**：S1a 原本是单轮实验，本轮 2 轮复验（4/4 正常）才敢把它当作对照基准。
4. **构建必须强制重编**（E4 教训延续）：E7 全系列构建脚本均内置 `rm -f torch_binding.cpp.o .d`，每轮核对 .o 时间戳 + so md5。
5. **so 替换有效性需显式验证**：本轮通过 `python3 -c "import vllm_ascend.vllm_ascend_C as m; print(m.__file__)"` 确认 editable install 直指 `/vllm-workspace/vllm-ascend/vllm_ascend/`，排除了"C++ 改动没生效"这一混淆因素。

### 9.12 机制问答归档：TASK_QUEUE_ENABLE=0/1 时序差异、两级流水、首请求为何乱（2026-12-10）

> 本节整理 E7 修复攻关后的追问与结论，供后续评审/复现直接引用。所有条目**区分"已确证"与"未逐行确证"**，不做过度断言。

**Q1：=0 和 =1 的时序差异到底在哪？**

**=0（关闭队列）**——host 同步调用，host 调用顺序即 stream 提交顺序：

```
host 主线程：
  调 SFA 的 aclnn API      ──► 同步完成参数准备 + kernel launch 提交到 stream
  调 batch_matmul_transpose ──► 裸 kernel launch 提交到 stream
device：stream 严格 FIFO → SFA kernel 先执行、裸 kernel 后执行 → 读到的 x 已写完 ✅
```

**=1（开启队列）**——host 只做打包入队，任务由 **per-device 单消费线程**按 **FIFO** 取出后提交到 stream：

```
host 主线程：
  调 SFA 的 aclnn API      ──► 打包 ExecuteParasOpApi(EXECUTE_OPAPI)，Enqueue 入队，立即返回
  调 batch_matmul_transpose ──► OpCommand::Run() 打包 COMPILE_AND_EXECUTE，Enqueue 入队，立即返回
per-device 单消费线程（NPUQueue.cpp:807 起一个线程；ReadQueue 按 read_idx 严格 FIFO，NPUQueue.cpp:475）：
  Call(队首=SFA)    ──► 提交 SFA kernel 到 paramStream
  Call(队次=kernel) ──► launch 裸 kernel 到 paramStream
→ 队列层面 FIFO 保证"入队顺序 = 提交顺序"，SFA 先入队 ⇒ 先提交
→ 所以乱序【不是】队列内部造成的，只能来自 paramStream 不同 / aclnn 内部二次异步（详见 9.13）
```

**Q2：=1 后真的会"多出两条流水线程"吗？它们在 host 侧还是 device 侧？**

- **已确证（源码级）**：`OpCommand::Run()` 与 `OpCommand::RunOpApi()` 都通过 `enCurrentNPUStream(&params)` 入队，任务类型分别为 `COMPILE_AND_EXECUTE` 与 `EXECUTE_OPAPI`；队列为 **per-device TaskQueue**（`NPUQueue.h` 的 `NPUQueueV2` / `Repo`）。
- **已确证（官方文档）**：TASK_QUEUE_ENABLE Level 1 把"主要是 aclnn 算子调用"放到**新增的二级流水**；一级与二级流水通过算子队列传递任务，**彼此并行（run in parallel with each other）**。
- **⚠ 已由源码取证推翻（2026-12-10 追加）**：`enCurrentNPUStream` 只把任务 `Enqueue` 到 `default_streams[device_index].repo`（**per-device 单队列**，NPUStream.cpp:562）；`InitRepo` 每个 device **只起一个消费线程**（NPUQueue.cpp:807）；`ReadQueue` 按 `read_idx` 递增**严格 FIFO**（NPUQueue.cpp:475）。**EXECUTE_OPAPI 与 COMPILE_AND_EXECUTE 在同一队列、同一线程、按入队顺序执行——不存在"两条 host 并行流水线程"**。官方文档的"一级/二级流水并行"指的是 **CANN 设备侧执行流水**，不是 host 提交并行。原"两条并行通道"表述作废，详见 9.13。
- **由此产生的关键推论**：host 队列既然严格 FIFO，乱序就**不能**归因于队列内部；只能来自 `paramStream` 不同（两个任务提交到不同 stream，设备侧无顺序保证）或 aclnn 内部二次异步提交。这两点是当前唯一未被排除的根因方向。

**Q3：两条流水最终都下发到 device 的同一个 stream 吗？**

是。两者都取 `c10_npu::getCurrentNPUStream()`，是**同一个计算流**。**device 上 stream 严格 FIFO**，所以问题不是"device 侧重排"，而是 **host 侧提交到 stream 的顺序被反转**。这也解释了为什么 E3（换 `.stream(false)` 取流方式）无效——换流获取方式不改变提交顺序。

**Q4：为什么第 2 次 curl 就正常了？**

- **已确证（现象）**：首请求乱、热态稳定；与 tiling slot 无关（doc 8.6、S3）。
- **已确证（首请求的特殊性）**：首请求包含大量"首次"操作——kernel bin 首次加载、workspace 首次分配、executor/queue 首次建立、首次 HCCL 建链、首次权重 prefetch、`static at::empty` 首次分配、`aclrtMemcpy` 首次执行。这些都是 host 侧**长耗时或同步**操作。
- **推断（未逐行确证）**：这些首次阻塞改变了两个执行通道的相对节奏（例如 SFA 任务在通道内停留更久），使裸 kernel 抢先提交；热态下首次开销全部消失，SFA 通道处理时间回落到与裸 kernel 可比，提交顺序恢复为"先入队先提交"，stream 的 FIFO 语义重新生效，不再踩窗口。
- **未确证**：稳定态下"恰好正确"的确切保障机制（内存分配器 event、executor 隐式同步，还是通道调度策略），未逐行确认。

**Q5：tiling 里的 `static at::empty` + `aclrtMemcpy` 是根因吗？**

**不是**。它们是**同步点失效的干扰源**，根因是"两级流水队列并行 + 裸 kernel 无依赖登记"（Q1/Q2）。tiling 只决定"同步点放在哪里才有效"：

| 同步点位置 | 实验 | 结果 |
|---|---|---|
| tiling **之前**（函数入口） | E7-I | **4/4 正常** ✅ |
| tiling **之后**（`cmd.Run()` 前） | E7-D | 2/2 乱码 ❌（E7-H 探针：同步后仍 61.5% 的 x 为 NaN） |

**为什么 =0 时 tiling 完全无害**：=0 下 SFA kernel 在 host 调用返回时就已提交到 stream，裸 kernel 后提交，FIFO 天然正确；`aclrtMemcpy` 写的是**独立 tiling buffer**，与 x 无任何交集，既不制造窗口也不影响顺序。

**本节方法论说明**：Q2/Q4 的"未逐行确证"项不影响修复决策——E7-I 的正确性已由 2 轮/4 次严格冷启动实测确认（见 9.11）。若后续需要把机制追到 CANN/torch_npu 内部，可从 `NPUQueue.cpp` 的 `MakeSureQueueEmpty` 实现与队列消费线程模型入手。

### 9.13 专题：「让 kernel 也进二级流水」是否可行（E7-A 源码级复盘，2026-12-10）

**提问**：既然 =1 下裸 kernel 与 aclnn 走不同通道导致顺序失控，那让 kernel 也走二级流水（与 SFA 同通道），不就能保序了吗？

**结论：不可行。且不是"实现没写好"，而是这条路在逻辑上等价于原版——E7-A 已实测 3/3 乱码，本轮补上了源码层面的必然性证明。**

#### 9.13.1 E7-A 就是这条路的实验

```cpp
// E7-A：把 cmd.Run() 换成 RunOpApi，任务类型从 COMPILE_AND_EXECUTE 改为 EXECUTE_OPAPI
at_npu::native::OpCommand::RunOpApi(
    "batch_matmul_transpose",
    [stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim]() -> int {
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return 0;
    });
```

实测：**3/3 轮冷启动全部乱码**（`!!!!!!!!!!`）。

#### 9.13.2 源码确证：RunOpApi 确实入了二级流水

`torch_npu/csrc/framework/OpCommand.cpp:177-220`：

```cpp
void OpCommand::RunOpApi(const string &op_name, PROC_FUNC func, bool sync)
{
    auto stream = c10_npu::getCurrentNPUStream();
    if (!stream.isSyncLaunchStream() && GetTaskQueueEnable()) {
        ExecuteParasOpApi execParams;
        op_name.copy(execParams.opType, op_name.length() + 1);
        execParams.customHandler = func;
        c10_npu::queue::QueueParas params(EXECUTE_OPAPI, sizeof(ExecuteParasOpApi), &execParams);
        c10_npu::enCurrentNPUStream(&params);          // ← 入 EXECUTE_OPAPI 队列
    } else {
        OpCommandImpl::RunOpApi(op_name, func);
    }
    if (sync) {                                        // ← sync 只做 stream 同步
        NPU_CHECK_ERROR(c10_npu::acl::AclrtSynchronizeStreamWithTimeout(stream));
    }
}
```

⇒ E7-A 在语义上**确实**把 kernel 放进了二级流水（`EXECUTE_OPAPI`）。**所以失败不是因为没走通，而是走通了也不解决问题。**

#### 9.13.3 为什么"走通了也不解决"——决定性源码事实

| 事实 | 源码位置 | 含义 |
|---|---|---|
| 入队目标是 `default_streams[device_index].repo` | NPUStream.cpp:562 | **per-device 单队列**，不区分任务类型 |
| `InitRepo` 每 device 只起一个 `std::thread cur_consumer` | NPUQueue.cpp:807 | **单消费线程** |
| `ReadQueue` 执行后 `read_idx.idx = (read_idx.idx+1) & (kQueueCapacity-1)` | NPUQueue.cpp:475 | **严格 FIFO** |
| `Run()` 入 `COMPILE_AND_EXECUTE`；`RunOpApi()` 入 `EXECUTE_OPAPI` | OpCommand.cpp:151 / 196 | 两者**同一个 repo 队列** |

**推论（决定性）**：原版 `cmd.Run()` 与 E7-A 的 `RunOpApi()` **入的是同一个 per-device FIFO 队列**，且**入队顺序完全相同**（都是"先 SFA、后 kernel"）。换任务类型只改变**任务被执行的方式**，**不改变它在队列中的位置**。

⇒ **"让 kernel 进二级流水"在队列层面不产生任何新的顺序保证**——它和原版在顺序语义上是等价的。E7-A 的 3/3 失败是**逻辑必然**，不是调参能救的。

#### 9.13.4 `RunOpApi(sync=true)` 也救不了

```cpp
if (sync) {
    NPU_CHECK_ERROR(c10_npu::acl::AclrtSynchronizeStreamWithTimeout(stream));
}
```

`sync=true` 只是**同步 stream**（等已提交到设备上的任务），**不排空 TaskQueue**。这正是 **E7-B 已 3/3 否证**的失效模式（`cmd.Sync()` 同类语义）。所以"进二级流水 + sync"不是新方案，是 E7-B 的翻版。

#### 9.13.5 那乱序到底从哪来（当前唯一未排除的两个方向）

既然 host 队列严格 FIFO，乱序**只能**来自队列之外：

1. **`paramStream` 不同**：`enCurrentNPUStream` 在入队时记录 `queueParam->paramStream = current_streams[device_index]->stream`（NPUStream.cpp:561）。若 SFA 的 aclnn 任务与 kernel 任务记录到**不同 stream**，则二者提交到不同 stream，**设备侧无顺序保证**。这也能解释 E3（换 `.stream(false)`）为何无效——换取流方式不改变"两个算子落在不同 stream"这一事实。
2. **aclnn 内部二次异步**：SFA 的 aclnn 接口可能在 host 侧返回前只完成"参数打包"，真正的 kernel launch 由 CANN 内部再次异步提交，从而绕过 TaskQueue 的 FIFO 位置约束。

**这两点均未逐行确证**，是当前仅剩的根因方向。E7-I（入口处 `npuSynchronizeDevice()`）之所以有效，正是因为它同时覆盖了这两种情况——排空队列 + 同步所有 stream。

#### 9.13.6 可行性判定与后续

| 方案 | 可行性 | 依据 |
|---|---|---|
| 让 kernel 走 `RunOpApi`（E7-A） | ❌ **已实测否证** | 3/3 乱码；且与原本同队列，顺序语义等价 |
| `RunOpApi(sync=true)` | ❌ **逻辑上等价 E7-B** | 只同步 stream，不排空队列；E7-B 已 3/3 否证 |
| 把算子做成真正的 aclnn 算子（`aclnnBatchMatmulTranspose` + op_api 注册进 `libopapi.so`） | ⚠ 理论可行，**短期不现实** | 需在 CANN 算子工程侧加 aclnn 适配层并重新编译，超出 vllm-ascend 改造范围 |
| 显式依赖边（event / `cmd.Input/Output`） | ❌ 已实测否证 | E4 5/5 乱码、E7-G 2/2 乱码 |
| **入口处 `npuSynchronizeDevice()`（E7-I）** | ✅ **已实测修复** | 4/4 正常，覆盖上述两种未确证根因 |

**若要把机制追到底**，最小判定实验设计（未执行）：在 SFA 调用前后与 kernel 调用前后各打印 `c10_npu::getCurrentNPUStream().stream()` 与 `queueParam->paramStream`，确认两者是否同一 stream；同时在 kernel 的 handler 内打时间戳，确认其相对 SFA kernel 的实际提交时刻。这能把 9.13.5 的两个候选收敛为一个。

### 9.14 E8 判定实验：SFA 与裸 kernel 是否同一 stream（收敛 9.13.5，2026-12-10）

**目的**：9.13.5 留下两个候选根因——(1) `paramStream` 不同（两个算子提交到不同 stream）；(2) aclnn 内部二次异步。本实验用 stream 指针判定，收敛到唯一一个。

#### 9.14.1 实验设计

在 Python 层插探针，打印 `torch.npu.current_stream()` 的 `stream_id` 与 `npu_stream`（原始 `aclrtStream` 指针）：

| 探针位置 | 语义 | 文件 |
|---|---|---|
| `SFA_KVQ_ASCEND` | SFA 生产者（`torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention` 调用前） | `vllm_ascend/device/device_op.py` |
| `KERNEL_PRE` / `KERNEL_POST` | 裸 kernel 消费者（`self._v_up_proj(attn_output)` 前后） | `vllm_ascend/attention/sfa_v1.py:1975` |

口径：`TASK_QUEUE_ENABLE=1`、TP=8、`enable_dsa_cp + enable_sparse_sfa_c8`，严格冷启动 1 轮 2 请求。

#### 9.14.2 首次尝试的意外收获：SFA 走的是 kv_quant 分支

首版探针插在 `execute_sparse_flash_attention_process` 的 `npu_sparse_flash_attention` 调用处，结果**该探针一次都没触发**（日志只有 KERNEL_PRE/POST）。原因：配置 `enable_sparse_sfa_c8: true` ⇒ kv 为 int8/fp8 ⇒ `use_kv_quant_sparse_attention = True` ⇒ 函数在锚点之前就 `return execute_kv_quant_sparse_flash_attention(...)`。

⇒ **真正的 SFA 生产者是 `torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention`**（`SFA_KVQ_ASCEND` 有记录，`torch_npu.npu_kv_quant_sparse_flash_attention` 那条 `SFA_KVQ_NPU` 计数为 0）。这个事实本身也修正了此前"SFA 主算子 = npu_sparse_flash_attention"的默认认知。

#### 9.14.3 结果：stream 完全相同

```
日志 37440 行：KERNEL_PRE 12480 / KERNEL_POST 12480 / SFA_KVQ_ASCEND 12480

SFA_KVQ_ASCEND 去重后 8 个 ptr（sid 均为 0）:
  281457949425672  281460541833224  281461508751368  281461697822728
  281461961932808  281462213394440  281462850666504  281466901315592

KERNEL_PRE 去重后 8 个 ptr（sid 均为 0）:
  281457949425672  281460541833224  281461508751368  281461697822728
  281461961932808  281462213394440  281462850666504  281466901315592
```

**两个集合逐一完全相同。** 8 个指针对应 8 个 TP rank，`sid=0` 表示都是默认计算流。

⇒ **SFA 生产者与裸 kernel 消费者在同一个 stream 上。9.13.5 的候选 1（`paramStream` 不同）被排除。**

#### 9.14.4 结论：根因锁定为 aclnn 内部二次异步

三条已确证事实合起来，只剩一种可能：

1. SFA 与 kernel **同一 stream**（本实验，9.14.3）
2. host 侧 TaskQueue 是 **per-device 单线程严格 FIFO**（9.13.3，NPUQueue.cpp:475/807）
3. 两者**入队顺序**固定为"先 SFA、后 kernel"

既然 stream 相同、队列 FIFO、入队顺序正确，提交顺序却没有保证 ⇒ **失控点必然在"队列线程调用 aclnn 接口"与"kernel 真正落到 stream"之间**：

> 队列线程执行 `EXECUTE_OPAPI` 任务时，调用的是 aclnn 接口。该接口在 host 侧返回时，只完成了**参数打包 / 下发到 CANN executor**；真正的 kernel launch 由 CANN 内部调度再异步发生。队列线程随即处理下一个任务（`COMPILE_AND_EXECUTE` 的裸 kernel），后者**直接 launch 到同一个 stream**，于是裸 kernel 先落地，SFA kernel 后落地 ⇒ 读到未写完的 x ⇒ NaN ⇒ `!!!!!!!!!!`。

**这也统一解释了此前所有实验结果**：

| 实验 | 结果 | 新机制下的解释 |
|---|---|---|
| E7-A（换 `RunOpApi`） | 3/3 乱码 | 队列位置不变，aclnn 内部异步照旧 |
| E7-B（`cmd.Sync()`） | 3/3 乱码 | 只等 stream 上已提交任务；SFA kernel 还没 launch，stream 上无物可等 |
| E7-D（tiling 后 `npuSynchronizeDevice`） | 2/2 乱码 | 同 E7-B，且 tiling 的裸 `aclrtMemcpy` 干扰了排空 |
| E7-G（`clone` 造依赖边） | 2/2 乱码 | 依赖边登记不到 aclnn executor 内部 |
| **E7-I（入口 `npuSynchronizeDevice`）** | **4/4 正常** | `emptyAllNPUStream()` 排空队列 + `AclrtSynchronizeDeviceWithTimeout()` 强制 executor 落地 |
| E8a（首轮探针） | req1 乱码 / req2 正常 | 窗口复现（概率性） |
| E8b（次轮探针） | **req1、req2 均正常** | 窗口未复现 ⇒ **首请求窗口是概率性的**，与 E7-H 的 61.5% 一致 |

#### 9.14.5 对修复方案的影响

- **"统一 stream"这条路不存在**——本来就在同一 stream 上，无需统一。
- **"让 kernel 进二级流水"同样无效**（9.13）——队列位置不变。
- **唯一可行且已验证的轻量修复仍是 E7-I**：在算子入口（tiling 之前）调 `c10_npu::npuSynchronizeDevice()`，它恰好同时覆盖"排空队列"与"等待 executor 落地"两件事。
- 若要进一步降开销，方向是**缩小同步频率**（仅 prefill / 仅首请求），而不是换通道——因为换通道不改变 aclnn 内部异步这一事实。

#### 9.14.6 实验现场

- 探针日志保留：`/a3_inference/itask/workdir/gch02599191/glm52/e8_probe.log`（37440 行）
- 还原后 md5：`sfa_v1.py` = `1269a9a3032ec15c8ae542997d097622`、`device_op.py` = `d9f36cca3499f45faa1e1ac68c82fa00`（均为原版）
- 探针残留 0、进程 0、`so`/`header` 保持原版

### 9.15 机制问答：竞态窗口一直存在，为什么第 2 次请求之后输出都正常（2026-12-10）

**提问**：既然根因是"SFA 的 aclnn 异步落地、裸 kernel 抢先"，这个竞态不应该每次都发生吗？为什么 req2 起输出就稳定正常？

**答案先行：竞态窗口并没有在 req2 后消失——它一直在发生；消失的是"窗口宽到足以让真实消费者读到垃圾"这一条件。** 决定输出正确性的不是"窗口是否发生"，而是"**竞态窗口**（SFA kernel 在 executor 里排队的延迟）与**消费间隔**（裸 kernel launch 到真实消费者读 x 之间的时间）谁大谁小"。

#### 9.15.1 数据证据：稳态下窗口仍在

**证据 A —— E7-H 分段统计（本轮新做）**：E7-H 探针（`cmd.Run()` 前的 `npuSynchronizeDevice()` 已失效，故测到的是裸 kernel launch 时 x 的真实状态），把 `/tmp/e7h_probe.log` 24960 行按 1000 行分段统计 nonfinite>0 比例：

```
seg  0: 897/999 = 89.8%   ← 请求 1（prefill 段）
seg  1-17: 50%~78%        ← req1 decode + 请求 2（req2）全程
seg 18-24: 34%~54%
总体: 15362/24960 = 61.5%
```

**关键事实：req1 与 req2 的窗口命中率同一量级（约 50-90%），稳态并没有归零。** req2 输出正常 ≠ 窗口没发生。

**证据 B —— S12b 冷热态对照（doc 9.3）**：同一 prompt、宿主机开关武装内容级探针（快照 vs 同步后重算）：

| 场景 | prefill（624 行） | decode（5616 行） | 输出 |
|---|---|---|---|
| 冷启动 req1 | **624/624 竞态**，snap 全 NaN 而 ref 正确 | 5607/5616 竞态 | `!!!!!!!!!!` |
| 热态 req3 | **624/624 健康（ndiff=0）** | **4914/5616 竞态**（如 ndiff=1792/16384 半写） | 正常 |

热态 decode 里探针紧贴裸 kernel 之后 clone，都能抓到半写数据——**窗口在稳态确实存在**；但输出正常。doc 9.3 给出的解释（"探针紧贴所以抓得到、下游真实消费者离得远"）方向正确，本节把它量化成判据。

#### 9.15.2 判据：竞态窗口 vs 消费间隔

```
正确 ⇔ 消费间隔（裸 kernel launch → 真实消费者读 x）> 竞态窗口（SFA kernel 从 executor 排队到落地）
乱码 ⇔ 竞态窗口 > 消费间隔
```

- **prefill（冷启动）**：消费链极短——SFA 写 attn_output → 裸 kernel 读 → `_v_up_proj` 返回 → **同一层 o_proj 立即读 res**。窗口一旦张开立刻被踩。冷启动 executor 首次建链、图编译、bin 加载把窗口撑到最大 ⇒ req1 的 prefill layer 0 全中 ⇒ residual 级联毒化 78 层 ⇒ 输出乱。
- **decode（冷启动 req1）**：executor 已热、窗口变小，但此时**全设备被毒化 residual 贯穿**：每层 layer 0 被踩后，x_absmax=nan 级联下游 ⇒ 每 decode 步仍有 ~7/8 卡命中 ⇒ token 2-10 全 '!'。**冷启动的 decode 竞态是 prefill 级联的续命，不是独立起点。**
- **热态 decode（req2/req3）**：探针紧贴裸 kernel（间隔≈0）仍抓到 4914 行半写 ⇒ 窗口仍在；但真实消费者 o_proj 隔多个算子、队列被 decode 大流水填满，SFA 在 executor 排队的几百微秒里早排完 ⇒ **消费间隔 > 窗口** ⇒ 输出正常。
- **热态 prefill 为何也干净**（req3 prefill 624 行 ndiff=0，与热 decode 矛盾）：prefill batch 大、aclnn 提交路径与 decode 不同（executor 图形态/提交节奏不同），prefill 时 SFA 提交后落地更快、窗口小于消费间隔。机制未逐行确证，但属"窗口大小"问题而非"窗口存在性"问题。

#### 9.15.3 统一图景与推论

| 阶段 | 窗口是否发生 | 窗口 vs 消费间隔 | 输出 |
|---|---|---|---|
| 冷 prefill | ✅ 全中（624/624） | 窗口极大（executor 冷启动）> 间隔（同层紧接读） | ❌ |
| 冷 decode | ✅（级联毒化） | 窗口 × 全设备毒化贯穿 | ❌ 每 token 持续 '!' |
| 热 decode | ✅（探针可证，61.5%~88%） | 窗口 < 间隔（消费者远、队列满） | ✅ |
| 热 prefill | 探针未见（窗口小） | 窗口 < 间隔 | ✅ |

**推论 1（随机性）**：窗口边界是 executor 排队延迟与调度抖动，故冷启动并非 100% 必现（E8b req1 正常、E7-H 61.5% 均与"概率性踩线"一致）——这正是"首请求乱码"看似偶发、实为竞态的本质。

**推论 2（'!' 每步重发的解释修正）**：req1 的 decode 每步乱码，直接原因是 layer 0 每步重新踩窗口；其"每步必中"靠的是残余毒化级联，而非窗口本身大到每步必踩。

**推论 3（修复方向不变）**：窗口稳态存在但被"消费间隔 > 窗口"侥幸掩盖 ⇒ 任何"只修首请求/首次预同步"的方案都不构成正确性保证；要么让裸 kernel 的读被 executor 管住（PR 14269 换 aclnn 托管），要么同步排空（E7-I），要么关队列（=0）。热态正常是时序巧合，不是语义保证。

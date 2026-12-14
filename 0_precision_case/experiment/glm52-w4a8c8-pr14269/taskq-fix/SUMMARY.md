# GLM-5.2 W4A8C8 首请求乱码 —— 定位与修复总结（10 分钟版）

> 环境：vllm-ascend v0.23.0 / CANN 9.1.0 / 8×hpu910a3 / GLM-5.2 W4A8C8
> 归档目录：`vllm-ascend/0_precision_case/experiment/glm52-w4a8c8-pr14269/taskq-fix/`
> 详细过程见同目录 `TASK_QUEUE_对齐修复归档.md`（§1–§35，每步都有原始日志）

---

## 1. 问题现象

- 冷启动后**第一次** `curl` 请求输出乱码（`'!!!!!!!!!!'` 或 `' timings prob over over prob...'`）；
- **第二次**请求起完全正常；
- 三个特性缺一不可：`enable_sparse_sfa_c8` + `enable_dsa_cp` + `VLLM_ASCEND_ENABLE_FLASHCOMM1=1`；
- 与 `TASK_QUEUE_ENABLE` 强相关（=0 时正常）。

## 2. 一句话根因

> `batch_matmul_transpose` 把 tiling 放在一块**进程常驻、PyTorch 池内**的 72 KB 设备 buffer 里，
> 用 **host 同步 `aclrtMemcpy`** 写入、裸指针交给**延迟执行**的 kernel。
> 这块 buffer 恰好复用了**同一层刚被释放的 `torch.cat` query 块**（地址 A）；
> 而 layer0 的 **`cat` kernel 在我们写 tiling 之后、kernel 读 tiling 之前**才真正执行，
> 它把拼接结果写进 A → **覆盖了我们的 tiling** → 我们的 kernel 读到 query 数据当 tiling 用 → 首请求乱码。

## 3. 三个 kernel 的时间线（profiling 实测）

同一段地址 A：`cat` 写、`SFA` 读、`bmm_trans` 读（tiling 在 A+72）。

```
host（主线程）                               device（compute stream, FIFO）
──────────────────────────────────────────────────────────────────────────
① torch.cat 申请 query=147456B @A
   提交 cat kernel ──────────────────────► [k1] cat：写 A .. A+147456
② SFA 用 query.data_ptr()=A 建描述符入队
③ SFA 返回 → query 释放 → 块 A 回池
④ static at::empty(73728) 切分块 A → tiling @A(slot1=A+72)
   host 同步 memcpy 写 tiling（立即落地）
   OpCommand+RunOpApiV2 入队
⑤ host 继续 layer1..3（重写同一槽位）
                                          [k1] cat 执行 → ★覆盖 A+72 的 tiling
                                          [k2] SFA 执行 → 读 A（正确的 query）✅
                                          [k3] bmm 执行 → 读 A+72（已是 query 数据）✗
```

**实测（msmemscope kernel 级，首请求 layer0，相对 ms）**

| rel_ms | kernel | 事件 |
|---|---|---|
| 89215.712 | `ConcatD_ac0081…` | host 提交 |
| 89219.719 | `KvQuantSparseFlashAttention` | host 提交 |
| **89224.060** | **cat** | **设备执行（写 A）** |
| 89224.063 | SFA | 设备执行（读 A，晚 3 µs） |
| 89227.709 | `batch_matmul_transpose_0` | host 提交（晚 3.65 ms） |
| **89239.718** | **bmm_trans** | **设备执行（晚 15.66 ms）** |

**实测（torch profiler + msprof export，逐层都是同序）**

| start_ms | dur_us | kernel |
|---|---|---|
| 137.673 | 3.5 | cat |
| 137.772 | 23.8 | SFA |
| 137.845 | 5.0 | bmm_trans |
| 139.660 / 140.540 / 141.657 / 142.643 | | 后续层重复 cat → SFA → bmm |

## 4. 为什么"只坏 4 层"

- 写 A 的 cat kernel **只有 layer0 那一个**（之后 A 被我们的 tiling 占住 74240，剩 73216 不够 cat 的 147456，cat 只能换地址）；
- 但这个 cat kernel **执行得晚**：它执行时 host 已经写完了 **layer0~3** 的 tiling（host 领先约 4 层）；
- 于是这 4 层的 tiling 被一次覆盖；layer4+ 的写在其后 → 完好；
- 但 layer0~3 的垃圾 v_up 输出经残差流毒化整层栈 → **整条首请求全废**。

## 5. 证据链（每一环都有独立实验）

| # | 结论 | 独立证据 |
|---|---|---|
| 1 | 三 kernel 共用地址 A（query 块被切分复用） | 逐调用 `memory_snapshot`：`inactive 147456` → 我们 `74240` |
| 2 | 我们写 tiling 时内容正确 | 两点校验 `AT_CALL ok=1`（`w=64,2,512,256,…`） |
| 3 | kernel 下发前已被覆盖 | 两点校验 `AT_LAUNCH ok=0`（`w=954644740,…`） |
| 4 | SFA 只读、不写 | 写入检测器：整块 72KB 前后比对 `WROTE=NO diff=0/73728`（8/8） |
| 5 | 设备顺序 cat → SFA → bmm | msmemscope + torch profiler 两套工具一致 |
| 6 | cat 早于我们 kernel 提交/执行 | 3.65 ms / 15.66 ms |
| 7 | 覆盖只发生 1 次 | cat 仅 layer0 用 A；A 被占 74240、剩 73216 不足 147456 |
| 8 | 载体是 query buffer | `QW_FIX`（cat 输出改常驻）→ bug 消失 |
| 9 | 修复有效 | 方案 A **10/10**、方案 C **9/9**、方案 B 3/3 轮冷启动通过 |
| 10 | **写方逐字节确认** | 异步 D2D 快照 `query[72:144]` 与 kernel 下发时 tiling 槽位内容**逐字节相同**（`3127523979, 3129424535, …`） |
| 11 | 竞态性质确认 | 在 cat 与我们的写之间插一个 host 同步 → bug 消失（`AT_LAUNCH ok=1`、`req1` 正常） |

### 5.1 关于 profiling 的能力边界（重要）

profiling **只能证明执行顺序**，不能直接给"读写内存的顺序"：

| 数据源 | 有 | 没有 |
|---|---|---|
| `msmemscope --level=1 --events=launch` | kernel 名 + launch/execute 时间戳 | **地址**（`Ptr` 仅 MALLOC/FREE 行有）、**读/写标记** |
| torch profiler + `msprof export`（`task_time`） | kernel 名 + device 起止 | 同上 |
| `msmemscope --events=access` | 本应给出访问地址 | **26.0.0 不产出 access 事件** |

所以"谁写了哪段内存"是靠 **地址同一性 + 写入窗口 + 排除法 + 逐字节内容比对 + 因果干预** 五条证据锁定的（§5 的 1/2/4/10/11）。

## 6. 修复方案（三种都验证过，按推荐排序）

### 方案 A（**默认推荐**：地址彻底隔离 + 无性能回归）

tiling 改用 `aclrtMalloc`（池外常驻），`at::from_blob` 只做 CPU 描述符。补丁：`artifacts/fix_tiling_malloc.patch`。

- 稳定性：**10/10** 轮冷启动通过；
- 性能：与原始实现**持平**（交替测量，见 §6.4）；
- 代价：不走池账本（`memory_allocated` 看不到），只适合这种"小 + 一次性 + 进程常驻"的表（本处 72 KB）。

### 方案 C（最小改动：只改"写路径"，但要付一点性能）

保留池内 `static at::empty`，把 host 同步 memcpy 换成**入队的流内异步 H2D**：

```cpp
static auto global_tiling_data = at::empty({tilingSize * MAX_CAPTURE_NUM}, ...device(...));  // 不变
static std::vector<uint8_t> host_tiling_slots;      // host 源必须常驻
...
std::memcpy(host_tiling_slots.data() + off, &matmulTilingData, tilingSize);
auto dev_slot = global_tiling_data.narrow(0, off, tilingSize);
dev_slot.copy_(at::from_blob(host_tiling_slots.data() + off, {tilingSize}, at::kByte));  // 入队
```

队列顺序变成 `cat → SFA → tiling copy → bmm`：cat 写正确 query、SFA 读到正确 query、copy 再覆盖成正确 tiling、bmm 读到正确 tiling —— **一次改动同时修好"写覆盖"和"读污染"**。

- 稳定性：**9/9** 轮冷启动通过；
- 性能：非交替测量比原始慢 **7~11%**（每个 token 78 次 op 调用各多一个入队拷贝；需交替复测确认）；
- 补丁：`artifacts/fix_tiling_streamordered.patch`（41 行）。

### 方案 B（不常驻）

每次调用 `at::empty` + 流内 `copy_`。补丁：`artifacts/fix_tiling_percall.patch`（3/3 轮）。性能未测。

### 6.4 性能实测（固定 prompt、max_tokens=64、串行 5 次取均值；**交替测量**抵消漂移）

| 构建 | r1 | r2 | 均值 | tok/s | 相对原始 |
|---|---|---|---|---|---|
| **方案 A** | 18.365s | 19.658s | **19.012s** | 3.37 | **≈ 持平**（-1.6%） |
| 原始（buggy） | 19.163s | 19.483s | **19.323s** | 3.31 | — |
| **方案 C** | 20.534s | 20.290s | **20.412s** | 3.135 | **+5.2%（慢）** |
| 原始（buggy，对照组） | 19.154s | 19.639s | **19.397s** | 3.30 | — |

- **方案 A：无性能回归**（19.01 vs 19.32，噪声内）；
- **方案 C：慢约 5.2%**（每 token 78 次 op 调用各多一个入队小拷贝）；
- 结论：**默认用方案 A**；只有"必须把 buffer 留在池里"时才用 C，并接受 ~5% 解码代价。

### 6.5 方案 C 的机制取证（同一块地址上的对照）

同一套两点校验（`AT_CALL`=写完立即回读 / `AT_LAUNCH`=kernel 下发前回读）：

| 构建 | `AT_CALL` | `AT_LAUNCH` | `req1` |
|---|---|---|---|
| 方案 C | ok=1 | **ok=1** | 正常 |
| 原始 | ok=1 | **ok=0** | `!!!!!!!!!!` |

⇒ 同一块地址（cat 输出块），方案 C 把 tiling 写排到 cat 写之后、kernel 读之前 ⇒ 下发时刻内容正确。**机制实锤。**

### 不要用

- `expandable_segments:False`：实测**不修**（只是换个租户撞同一块地址）；
- `TASK_QUEUE_ENABLE=0`：只是把 host 领先量压到 0，属 workaround。

## 7. 团队规范（建议沉淀）

1. **TASK_QUEUE 生效路径上，禁止用 host 同步 `aclrtMemcpy`/`aclrtMemset` 写设备内存**（tiling/常量/参数表都算）——要写就让它入队（`copy_` / `aclrtMemcpyAsync`）。
2. **`const at::Tensor&` 不能当"只读"依据**——aclnn 的 aclTensor 没有 const 语义，要看算子本身是否 in-place。
3. **池内常驻 buffer 有风险**：`EXEC_NPU_CMD` 只保存 `data_ptr()`、不持有 `at::Tensor`（§8），任何"释放后被复用的块"都可能被延迟任务访问。

同款隐患：`csrc/mla_preprocess/op_host/mla_preprocess.h:725`（`static at::empty` + host 同步 memcpy），建议按方案 A/C 一并改。

### 7.1 全量审计结果（可复现脚本）

| 审计 | 范围 | 结果 |
|---|---|---|
| `audit_exec_args.py`（C++） | 60 个 `EXEC_NPU_CMD` 调用点 | 仅 2 处传"临时表达式"，且都是 `optional::value()` 引用 ⇒ **安全** |
| `audit_py_calls.py`（Python） | 自定义算子调用点 | **21 处**把"新分配的内联临时张量"（`.contiguous()`/`.clone()`/`.to()`）直接喂给延迟执行的算子；另 26 处仅视图 |
| 反模式站点（`static at::empty` + host memcpy） | 生产 `csrc/` | **2 处**：`batch_matmul_transpose`（已修）、`mla_preprocess`（未修） |

⚠️ 审计边界：脚本只能查**内联**临时量；本次的真实形态（`query = torch.cat(...)` 赋给局部变量、函数返回即释放）**静态查不出** ⇒ 21 处是风险面下界，仍需运行时看护兜底。

## 8. 顺带发现的上游隐患（建议提 issue）

`EXEC_NPU_CMD`（`csrc/aclnn_torch_adapter/op_api_common.h`）里：

```cpp
auto workspace_tensor = at::empty({workspace_size}, ...);   // 宏内局部变量
workspace_addr = const_cast<void *>(workspace_tensor.storage().data());  // 只捕获裸地址
auto acl_call = [...]() { opApiFunc(workspace_addr, ...); }  // 延迟执行时才用
```

宏退出时 `workspace_tensor` 就释放了，而延迟任务之后还在写它 —— **教科书级 use-after-free**，影响所有走 workspace 的 aclnn 算子。
（本次不是它导致的，但风险真实存在；建议 `EXEC_NPU_CMD` 在任务里持有张量引用。）

## 9. 工具用法（本次用到的）

```bash
# A. kernel 级 host/device 时间线（msmemscope）
msmemscope --level=1 --events=launch --device=npu:0 --output=<dir> --data-format=csv bash serve_under_ms.sh

# B. torch profiler（vLLM 内置，需 --profiler-config 才挂 /start_profile）
vllm serve ... --profiler-config '{"profiler":"torch","torch_profiler_dir":"<dir>","torch_profiler_with_stack":true}'
curl -X POST /start_profile → 发请求 → POST /stop_profile

# C. 导出成 MindStudio Insight 可读格式
msprof --export=on --output=<...>/PROF_000001_...
#   → mindstudio_profiler_output/{op_summary,op_statistic,task_time,communication_statistic}_*.csv
```

踩坑记录：
- `/start_profile` 404 = 没传 `--profiler-config`（路由按配置挂载）；
- `/stop_profile` 500 = `Stop profiler while current state is RECORD`（数据仍完整，导出可手工做）；
- 容器内无 `msinsight` CLI，用 `msprof --export` + 脚本解析。

## 10. 归档索引

| 文件 | 内容 |
|---|---|
| `TASK_QUEUE_对齐修复归档.md` | 全过程 §1–§35（含每一步原始日志与结论修正） |
| `artifacts/fix_tiling_streamordered.patch` | **方案 C 补丁（推荐）** |
| `artifacts/fix_tiling_malloc.patch` | 方案 A 补丁 |
| `artifacts/fix_tiling_percall.patch` | 方案 B 补丁 |
| `artifacts/adapter_runopapi_v2.patch` | 适配器改 `RunOpApiV2`（性能用，非必需） |
| `artifacts/serve_twopoint.log` | 两点校验（写时正确 / 下发前被覆盖） |
| `artifacts/serve_wswatch.log` | workspace + 张量看护（SFA 只读） |
| `artifacts/serve_wdet2.log` | 整块写入检测（`WROTE=NO`） |
| `artifacts/serve_qwfix.log` | 载体验证（cat 输出常驻 → bug 消失） |
| `artifacts/task_time_rank1.csv` | torch profiler 导出的 kernel 时间线 |
| `artifacts/ms_memcheck.log` | mssanitizer 内存检查（192× clean） |

---

## 附：仓库体积与入库说明（2026-12-14 整理）

| 项 | 处理 |
|---|---|
| `profiling/prof_buggy|prof_fixedA|prof_tq0/` + 三个 `*.tar.gz` + 分卷（约 2.9 GB） | **已删除，不入库**；采集方式见 `profiling/README.md` |
| `artifacts/ms_memcheck.log`（33 MB） | 已删除，保留摘要 `artifacts/ms_memcheck_summary.txt` |
| `artifacts/task_time_rank1.csv`（20 MB） | 已删除，保留三个关键 kernel 的抽取 `artifacts/task_time_3kernels.csv` |
| 其余日志/补丁/脚本 | 全部保留 |

整理后 `taskq-fix/` 约 **2.1 MB**（原 3.0 GB）。`.gitignore` 已忽略 `profiling/prof_*/`、`profiling/*.tar.gz*`。

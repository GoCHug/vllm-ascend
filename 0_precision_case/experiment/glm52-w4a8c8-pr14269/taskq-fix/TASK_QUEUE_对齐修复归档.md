# TASK_QUEUE_ENABLE=1 下 kernel 直调（batch_matmul_transpose）首请求乱码：定位 → 修复 → 归档

- 日期：2026-12-10
- 容器：itask `ga323111`（8×hpu910a3，镜像 `vllm:v0.23.0-a3-openeuler-20260818163431_aarch64`，模型 glm-5.2-w4a8c8）
- 容器工作目录：`/a3_inference/itask/workdir/gch02599191/glm52ds`
- 本地工作目录：`vllm-ascend/0_precision_case/experiment/glm52-w4a8c8-pr14269/taskq-fix/`
- 前置记录：`../experiment-min-repro.md`（最小复现 + S/E 系列实验，其根因结论本文档有重要修正）

---

## 0. 结论速览

**根因不是"kernel 直调没有依赖登记/被 TASK_QUEUE 重排"，而是 tiling 数据在设备侧被踩掉了。**

`batch_matmul_transpose` 的 host 适配器把 tiling 写进一块**从 PyTorch 设备内存池（`at::empty`）申请、进程内常驻**的 72 KB buffer，再把它的指针交给裸 kernel。
实测发现：**kernel 执行时刻，这块 buffer 的内容已经不是 host 写进去的 tiling，而是别的 tensor 的 bf16 数据**
（`dev=970373624,973126147,...` vs `host=64,2,512,256,16,256`）。
worker 初始化阶段（profiling / `torch.npu.empty_cache()` / CaMem 设备内存池管理）之后，这块常驻 buffer 的物理内存被回收复用，
于是首请求里 kernel 读到垃圾 tiling → 输出 NaN/乱码；请求第二次起 tiling 每次都被重写、且不再有池回收动作，所以恢复正常。

**修复**：把 tiling buffer 移出 PyTorch 设备内存池，改用 `aclrtMalloc` 直接申请（进程内常驻），并补上 `aclrtMemcpy` 返回值检查。
一行性质改动，**首请求即正常**（已多轮严格冷启动验证）。

**同时被实验否证的既有结论**（重要）：

| 既有结论（`experiment-min-repro.md`） | 本次实验结论 |
|---|---|
| "裸 kernel 零依赖登记，被异步队列重排到 SFA 之前执行" | ❌ 否证。改下发方式（主线程直发 / EXECUTE_OPAPI 通道 / 流级同步 / **设备级同步**）全部仍乱码 |
| "补 `cmd.Input/Output` 也没用" | ✅ 现象对，但原因不同：custom handler 分支里登记的描述符**根本不参与执行**（源码死代码） |
| "改 `TASK_QUEUE_ENABLE=0` 能规避" | ✅ 现象对，但只是把池回收的时序错开了，不是修复 |
| "换 aclnn 算子能修"（PR 14269） | ✅ 对，但原因是 aclnn 的 tiling/workspace 由 executor 托管，不存在这块常驻裸 buffer |

---

## 1. 环境准备

### 1.1 创建容器

```bash
itask create --name ga323111 \
  --image hcr.meta-guian02.guian.hw-a3.local/antsys/vllm:v0.23.0-a3-openeuler-20260818163431_aarch64 \
  --model hcr.meta-guian02.guian.hw-a3.local/aistudio/modelhub_63200010_glm-5.2-w4a8c8:135400046_20260720103657 \
  --8card -t a3
```

**踩坑 1（必踩）**：模型镜像名是 `glm-5.2-w4a8c8`（**点**），历史文档里写成 `glm-5-2-w4a8c8`（横线）会直接失败：
`[ModelDownload] 贵安镜像仓库中不存在该模型镜像`。
核对方法：既有容器里 `cat /home/admin/model-csi/models/<mount>/status.json` 的 `reference` 字段。

### 1.2 关键路径

| 项 | 路径 |
|---|---|
| vllm-ascend 源码（editable 安装） | `/vllm-workspace/vllm-ascend` |
| 实际被 import 的 Python 包 | `/vllm-workspace/vllm-ascend/vllm_ascend/` |
| C++ 扩展 .so | `vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so` |
| AscendC kernel 预编译库（镜像内已编好） | `vllm_ascend/libvllm_ascend_kernels.so` |
| 自定义算子 aclnn 工程构建产物 | `csrc/build/`（`autogen/aclnn_*.cpp`、`libcust_opapi.so`） |
| CANN | `/usr/local/Ascend/cann-9.1.0`（`ASCEND_HOME_PATH`） |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post4 |
| 模型 | `/home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model`（391 GB） |

镜像默认 `TASK_QUEUE_ENABLE=1`。

---

## 2. 算子代码改了怎么才能跑到？（构建链路，含两个必踩的坑）

本仓库自定义算子分两类：

| 类型 | 例子 | 编译产物 | 调用方式 |
|---|---|---|---|
| aclnn 托管算子 | `mla_preprocess`、`sparse_flash_attention_vllm`、`add_rms_norm_bias`… | `csrc/build/` 下 op 工程产物 | `EXEC_NPU_CMD(aclnnXxx, ...)` |
| **kernel 直调算子** | **`batch_matmul_transpose`** | kernel 编进 `libvllm_ascend_kernels.so`；host 适配器编进 `vllm_ascend_C.so` | `OpCommand` + `SetCustomHandler` 里 `kernel<<<>>>` |

### 2.1 只改 host 侧（适配器/tiling，本次改动就是这一类）

适配器是头文件 `csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h`（被 `csrc/torch_binding.cpp` include），
tiling 是头文件 `csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h`（同样只被 `torch_binding.cpp` 间接 include）。
**改这两个文件只需要重编 `torch_binding.cpp` 一个 TU + 重链接，不用重编 AscendC kernel。**

一次性配置构建目录（等价 setup.py 的 cmake 参数）：

```bash
cd /vllm-workspace/vllm-ascend
cmake -S . -B build_fix \
  -DCMAKE_BUILD_TYPE=Release \
  -DSOC_VERSION=ascend910_9391 \
  -DASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0 \
  -DPYTHON_EXECUTABLE=$(which python3) \
  -DPYTHON_INCLUDE_PATH=$(python3 -c "import sysconfig;print(sysconfig.get_paths()['include'])") \
  -DTORCH_NPU_PATH=$(python3 -m pip show torch-npu | grep ^Location: | awk '{print $2}')/torch_npu \
  -DFETCHCONTENT_BASE_DIR=/vllm-workspace/vllm-ascend/.deps \
  -Dpybind11_DIR=$(python3 -c "import pybind11;print(pybind11.get_cmake_dir())") \
  -DCMAKE_INSTALL_PREFIX=/vllm-workspace/vllm-ascend/vllm_ascend
```

编译/链接/部署（`build_deploy.sh`，本目录已归档）：

```bash
OBJ=build_fix/CMakeFiles/vllm_ascend_C.dir/csrc/torch_binding.cpp.o
rm -f $OBJ $OBJ.d                      # 关键！见踩坑 2
cmake --build build_fix -j 16 --target csrc/torch_binding.o
mkdir -p build_fix/lib && cp -f vllm_ascend/libvllm_ascend_kernels.so build_fix/lib/   # 关键！见踩坑 3
cd build_fix && bash CMakeFiles/vllm_ascend_C.dir/link.txt
cp -f vllm_ascend_C.cpython-312-aarch64-linux-gnu.so ../vllm_ascend/
```

- **踩坑 2（必踩）**：`cmake --build --target csrc/torch_binding.o` **不会**因头文件改动而重编
  （便利目标不检查头依赖，`.d` 也不生效）。表现为"改了代码 .so md5 不变"。必须 `rm -f` 掉 `.o`。
  验证：`strings vllm_ascend_C...so | grep -c <新字符串>`。本次实验第一次就踩了：
  `strings | grep -c BMT_MODE` = 0 → 代码没编进去。
- **踩坑 3**：`link.txt` 引用 `build_fix/lib/libvllm_ascend_kernels.so`，新构建目录里没有，需先拷入；
  否则报 `cannot find -lvllm_ascend_kernels`。直接 `cmake --build --target vllm_ascend_C` 会连带重编 AscendC kernel（几十分钟），
  所以用"编 .o + 手跑 link.txt"。
- **生效方式**：`.so` 覆盖后**必须重启服务进程**（Python 启动时才 dlopen），并清 `kernel_meta*` 做严格冷启动。

### 2.2 改 AscendC kernel 本体（`op_kernel/*.cpp`）

需要重编 `libvllm_ascend_kernels.so`（`ascendc_library` 目标，bisheng 编译）。本次未涉及（只改 host 侧 tiling）。

### 2.3 改 aclnn 托管算子（op_host/op_api）

重跑 op 工程构建：`bash csrc/build_aclnn.sh <root> <soc>`，增量目录 `csrc/build/`，产出 `libcust_opapi.so`/`.run` 包并安装到 `ASCEND_CUSTOM_OPP_PATH`。

---

## 3. 基线复现

`run_cold_round.sh`（一轮严格冷启动：全杀进程 → 清 kernel_meta → 起服务 → 等 READY → req1 + req2）：

```
ROUND base: req1=content='!!!!!!!!!!'
ROUND base: req2=content='1.  **识别核心实体与问题：'
ROUND base: JUDGE=BAD
```

一轮即复现，无需碰运气；单轮约 3.5–5 分钟（模型 391 GB）。

---

## 4. torch_npu 下发机制：源码级事实（先修正既有认知）

以下来自 torch_npu 源码（本地 checkout `~/tmp/torch_npu`，与镜像 2.10 接近）。

### 4.1 aclnn 算子与裸 kernel 走**完全同一条**提交路径

`EXEC_NPU_CMD`（所有 aclnn 算子入口，`csrc/aclnn_torch_adapter/op_api_common.h`）：

```cpp
at_npu::native::OpCommand cmd;
cmd.Name(#aclnn_api);
cmd.SetCustomHandler(acl_call);   // 载荷：opApiFunc(workspace, size, executor, stream)
cmd.Run();
```

`batch_matmul_transpose`：同样 `OpCommand + SetCustomHandler + Run()`，只是载荷是 `kernel<<<>>>`。
→ **任务类型、队列、执行线程完全相同**，差别只在 handler 的载荷。

### 4.2 `cmd.Input()/Output()` 在 custom handler 分支里是**死代码**

`OpCommand::Run()`（`OpCommand.cpp:125`）在 `TASK_QUEUE_ENABLE!=0` 时导出 `ExecuteParas` 入队；
消费线程 `ExecFunc`（`OpParamMaker.cpp:326`）第一句就是：

```cpp
if (cur_paras->customHandler) { ret = cur_paras->customHandler(); return ret; }
```

设了 customHandler 就直接返回，登记的 `aclTensorDesc` 从不使用。
→ 这从代码上解释了 E4（补 `Input/Output` 仍 5/5 乱码）：不是"登记无效"，而是"登记在 custom handler 分支里压根不参与执行"。

### 4.3 `.stream()` vs `.stream(false)` 只差"是否排空队列"

`NPUStream::stream()`（`NPUStream.cpp:335`）先 `repo->MakeSureQueueEmpty()`；`stream(false)` 直接返回裸句柄。
原代码用 `.stream()`（排空），E3 改 `stream(false)`（不排空），两者都乱码 → **问题不在"队列没排空"**。

### 4.4 队列是单消费者 FIFO，不会重排

`Repository`（`NPUQueue.cpp`）：环形队列 + 单消费线程，`AsncExecFunc` 用入队时捕获的 `paramStream` 执行任务。
→ 同一流上的入队顺序 = 设备提交顺序。

### 4.5 `current_streams` 是 `thread_local`

`NPUStream.cpp:73`：消费线程有自己的"当前流"（默认流）。本次实验证明这不影响本 bug（主线程直发同样乱码）。

---

## 5. 实验记录

### 5.1 多模式适配器（一次编译，env 切换，避免反复重编）

`variants/adapter_multimode.h`：通过 `BMT_MODE` 选择下发方式。

| `BMT_MODE` | 下发方式 | 结果 |
|---|---|---|
| 0 | 原始：`OpCommand` + handler 里裸 kernel | **BAD** |
| 1 | `.stream()` 排空队列后，在调用线程直接下发 | **BAD** |
| 2 | handler 内先 `aclrtSynchronizeStream`（流级屏障）再下发 | **BAD** |
| 3 | `OpCommand::RunOpApi`（`EXECUTE_OPAPI` 任务类型，与 aclnn 同型） | **BAD** |
| 4 | `.stream(false)` 不排空 + 调用线程直接下发 | **BAD**（req2 也坏） |
| 11/12 | handler 内持有 `at::Tensor` 引用（防释放） | 挂死（见 §5.6 教训） |
| 21 | handler 内 `aclrtSynchronizeDevice()`（**设备级**屏障）再下发 | **BAD** |
| 22 | 设备级屏障 + 回读 tiling 校验 | **BAD，但抓到了根因** |

**结论**：所有"下发路径"变体全部无效 ⇒ 问题不在下发时序/依赖登记。这是本次最关键的反证。

### 5.2 微基准（免加载大模型，秒级）

`probe_bmm.py`：裸 kernel 连续下发 32 次、aclnn 生产 → 裸 kernel 消费、前后加同步等 4 组，
`TASK_QUEUE_ENABLE=1` 与 `=0` 各跑一遍 → **全部正确**（bad=0，只有 bf16 舍入误差）。
说明该算子在"干净上下文"里完全正常，问题需要模型上下文（dsa_cp + c8 SFA + 池状态）才触发。

### 5.3 Python 侧探针：算子输出正确性（`patch_sfa_probe.py`）

在 `_v_up_proj` 里算子调用之后插探针：`torch.npu.synchronize()` → 用 `torch.bmm` 算 golden → 比较。日志 `bmt_probe.log`：

```
pid=90671 m=2 idx=0 ndiff=32768/32768 nan_res=54 nan_golden=0 nan_x=0 res_absmax=nan golden_absmax=0.00421143 x_absmax=2.46875
pid=90671 m=2 idx=1 ndiff=32768/32768 nan_res=32768 nan_golden=32768 nan_x=65536 ...
```

- `nan_x=0`、`x_absmax=2.46875`：**输入 x 是好的**（且是在 `torch.npu.synchronize()` 之后读的）
- `nan_res=54`、`res_absmax=nan`：**算子输出是坏的**
- idx=1 起 `nan_x=65536`：layer 0 的垃圾经残差流毒化后续所有层（级联）

⇒ 算子确实产出错误结果，且**不是"输入还没写完"**（设备已同步）。

### 5.4 tiling 取证：先排除"tiling 计算不确定"

在 tiling 函数里记录 host 侧 tiling 字节并跨调用比较（`BMT_TILING_DET=1`）：

```
[BMT_DET] call#0 m=2 bd=24 same_as_prev_m=1 words=64,2,512,256,16,256,256,1
[BMT_DET] call#1 m=2 bd=24 same_as_prev_m=1 words=64,2,512,256,16,256,256,1
```

- tiling 计算**完全确定**（同形状每次一致），`block_dim=24`
- 写 tiling 的 `aclrtMemcpy` 返回 0，写后立即回读一致（`wr_ret=0 rd_ret=0 cmp=0 tsize=72`）
- 静态 buffer 指针稳定、`use_count=1`、`numel=73728`

### 5.5 **决定性证据**：kernel 执行时刻的 tiling 是垃圾（`BMT_MODE=22`）

在 handler 里（即 kernel 下发时刻、且已 `aclrtSynchronizeDevice()`）回读 tiling，与 host 侧真实 tiling 逐字节比较：

```
[BMT_DBG22] call#0 sync=0 rd=0 cmp=1 dev=970373624,973126147,960739700,3108550727,... host=64,2,512,256,16,256
[BMT_DBG22] call#1 sync=0 rd=0 cmp=1 dev=959625552,961984863,950778055,3097933716,...  host=64,2,512,256,16,256
```

- `sync=0`：设备级同步成功（不存在"生产者没跑完"）
- `dev` 的值是**别的 tensor 的 bf16 数据**（`0x39D5xxxx`/`0xB9xxxxxx` 量级），不是 tiling
- `host` 是正确 tiling

⇒ **host 写进去的 tiling 在 kernel 执行前被覆盖了**。这就是首请求乱码的根因。

### 5.6 为什么会覆盖：常驻 buffer 的物理内存被池回收

`global_tiling_data` 是 `static auto ... = at::empty(...)`，即**从 PyTorch 设备内存池申请的进程内常驻 buffer**。
worker 初始化阶段（profiling、`torch.npu.empty_cache()`（`worker.py:459`）、CaMem 可插拔分配器（`device_allocator/camem.py`，sleep 模式）
会回收/重映射池内内存，于是这块常驻 buffer 的地址虽然还在、但底下已经是别的 tensor 的数据。
首请求时 host 写 tiling → 之后池的重映射/复用把内容换掉 → kernel 读到垃圾 → 输出 NaN → 首 token 乱码。
第二次请求起，tiling 每次重写且不再有池回收动作，因此恢复正常。

**教训（多 rank 文件探针）**：`BMT_MODE=11/12`（handler 内持有 `at::Tensor` 引用）会挂死 ——
在队列入队路径（`Repository::WriteQueue` 持 `mu_enqueue`）里析构 `at::Tensor` 会回调 NPU 分配器/队列，形成死锁风险。
以后"保活"类实验不要用捕获 tensor 的方式。

### 5.7 修复与验证

**修复**：tiling buffer 移出 PyTorch 设备内存池，改用 `aclrtMalloc` 直接申请（进程内常驻），并检查返回值。

```cpp
// csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h
static void *g_tiling_gm = nullptr;
if (g_tiling_gm == nullptr) {
    aclError ret = aclrtMalloc(&g_tiling_gm, (size_t)tilingSize * MAX_CAPTURE_NUM, ACL_MEM_MALLOC_HUGE_FIRST);
    TORCH_CHECK(ret == ACL_ERROR_NONE, "aclrtMalloc tiling buffer failed, ret=", (int)ret);
}
aclError cpret = aclrtMemcpy((uint8_t *)g_tiling_gm + tilingSize * batchIdx, tilingSize,
                             &matmulTilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
TORCH_CHECK(cpret == ACL_ERROR_NONE, "aclrtMemcpy tiling failed, ret=", (int)cpret);
at::Tensor tiling_tensor = at::from_blob((uint8_t *)g_tiling_gm + tilingSize * batchIdx, tilingSize, at::kByte);
```

**验证结果（全部为严格冷启动：全杀进程 + 清 kernel_meta + 等 READY + req1/req2）**：

| 轮次 | 配置 | req1 | req2 | 判定 |
|---|---|---|---|---|
| malloc2 | min18 + TQ=1 + `aclrtMalloc` tiling | `1.  **识别核心实体与问题：` | 正常 | **OK** |
| verify_m22 | 同上 + tiling 完整性回读（dev==host, cmp=0） | 正常 | 正常 | **OK** |
| verify_r1 ~ verify_r5 | 同上，5 轮冷启动 | 正常 | 正常 | **OK ×5** |
| final_r1 / final_r2 | 干净补丁（去掉所有探针） | 正常 | 正常 | **OK ×2** |
| final_crlf | 干净补丁 + 恢复 CRLF 行尾后重编 | 正常 | 正常 | **OK** |
| final_tq0 | 干净补丁 + `TASK_QUEUE_ENABLE=0`（回归） | 正常 | 正常 | **OK** |

合计 **10/10 轮严格冷启动首请求正常**（修复前基线 1 轮即乱码）。

对照：修复前同一 harness 下 `!!!!!!!!!!` 稳定复现（base/mode0~mode4/mode11/mode21/mode22 共 9 轮乱码）。

---

## 6. 回答三个问题

### 6.1 算子代码改了是不是要编译才能跑到改了的代码？

是。`vllm_ascend_C.so` 是 Python 进程启动时 dlopen 的，改了 C++/头文件必须重编 + 重链接 + 覆盖 + **重启服务**。
只改 `*.py` 才不用编译（但也要重启服务）。
最坑的是"以为编了其实没编"：`cmake --build --target csrc/torch_binding.o` 不追踪头文件依赖，必须 `rm -f` 掉 `.o` 再编，并用 `strings` 验证新符号/字符串。

### 6.2 怎么改代码然后跑起来？

见 §2：配置一次 `build_fix` → `rm .o` + `cmake --build --target csrc/torch_binding.o` → 手跑 `link.txt` → 拷 `.so` 到 `vllm_ascend/` → 杀进程 + 清 `kernel_meta*` → 重启 → 冷启动一轮验证（`run_cold_round.sh`）。

### 6.3 kernel 直调怎么才能"接入 TASK_QUEUE"？

**本次实验的结论是：不需要接入，接不接入都一样。**

- aclnn 与裸 kernel 在 torch_npu 里走的是**同一个 `OpCommand` 队列、同一个任务类型、同一个消费线程**（§4.1）；
- 补 `cmd.Input/Output` 无效，因为 custom handler 分支根本不看登记（§4.2）；
- 排空队列、主线程直发、流级/设备级同步、换 `EXECUTE_OPAPI` 通道，**全部无效**（§5.1）；
- 真正的坑是 host 侧 tiling 的**内存归属**问题，与 TASK_QUEUE 无关（只是 TASK_QUEUE=0 时主机节流让池回收的时序错开，看起来"修好了"）。

如果要让自定义 kernel 具备 aclnn 那样的"依赖托管"，唯一结构性做法是**把它做成 aclnn 算子**
（op_host 里加 `OpDef` + tiling 注册，走 `add_modules_sources(OPTYPE ... ACLNNTYPE aclnn)` 生成 `aclnnXxx`，
再在适配器里 `EXEC_NPU_CMD(aclnnXxx, ...)`），这样 tiling/workspace 由 executor 托管，不存在本文档里的常驻裸 buffer。
本仓库 `mla_preprocess` 就是这个模式，可直接照抄。
但**仅仅为了修这个 bug 并不需要这么做**：把 tiling buffer 移出内存池即可（§5.7）。

---

## 7. 产出物清单

| 文件（容器 `$W` = `/a3_inference/itask/workdir/gch02599191/glm52ds`） | 说明 |
|---|---|
| `00_common.sh` / `run_serve.sh` / `run_cold_round.sh` | 冷启动一轮复现脚本（自带日志 `logs/<tag>.out`） |
| `build_deploy.sh` | 重编 `torch_binding.cpp` + 重链接 + 部署（含两个踩坑的规避） |
| `variants/adapter_multimode.h` | 多模式下发实验适配器（BMT_MODE 0/1/2/3/4/11/21/22） |
| `probe_bmm.py` | 免模型微基准探针 |
| `patch_sfa_probe.py` | 在 `_v_up_proj` 里插"算子输出正确性"探针（BMT_PROBE=1） |
| `logs/*.out`、`serve_*.log`、`bmt_probe.log` | 全部实验原始日志 |
| `adapter_orig.h.bak` / `tiling.h.orig` / `sfa_v1.py.orig` / `vllm_ascend_C.so.orig` | 原始文件备份（可回滚） |
| `fix_tiling_malloc.py` / `fix_tiling_malloc.patch` | **最终修复**（脚本 / 41 行 unified diff） |
| `run_verify.sh` / `run_final.sh` | 验证脚本（6 轮 / 最终 2 轮） |

本地归档（`vllm-ascend/0_precision_case/experiment/glm52-w4a8c8-pr14269/taskq-fix/`）：
`TASK_QUEUE_对齐修复归档.md`（本文档）、`fix_tiling_malloc.py`、`build_deploy.sh`、`run_cold_round.sh`、
`probe_bmm.py`、`patch_sfa_probe.py`、`variants/adapter_multimode.h`、
`artifacts/fix_tiling_malloc.patch`、`artifacts/bmt_probe.log`、`artifacts/serve_mode22.log`、`artifacts/serve_verify_m22.log`。

### 7.1 最终补丁（41 行）

```diff
-    static auto global_tiling_data = at::empty(
-        {tilingSize * MAX_CAPTURE_NUM}, at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device()));
+    static void *global_tiling_gm = nullptr;
+    if (global_tiling_gm == nullptr) {
+        aclError malloc_ret = aclrtMalloc(&global_tiling_gm, (size_t)tilingSize * MAX_CAPTURE_NUM,
+                                          ACL_MEM_MALLOC_HUGE_FIRST);
+        TORCH_CHECK(malloc_ret == ACL_ERROR_NONE, ...);
+    }
+    uint8_t *tiling_base = static_cast<uint8_t *>(global_tiling_gm);
     if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {
-        aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
-                    tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
+        aclError copy_ret = aclrtMemcpy(tiling_base + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
+                                        tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
+        TORCH_CHECK(copy_ret == ACL_ERROR_NONE, ...);
     }
     at::Tensor tiling_tensor =
-        at::from_blob(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, at::kByte);
+        at::from_blob(tiling_base + (tilingSize * batchIdx), tilingSize, at::kByte);
```

应用方式（容器内）：

```bash
python3 $W/fix_tiling_malloc.py        # 幂等；--revert 可回滚
bash $W/build_deploy.sh                # 重编 torch_binding.cpp + 重链接 + 部署
# 然后重启服务（脚本 run_cold_round.sh 会自动杀进程/清 kernel_meta/重启）
```

回滚方法：把上面 4 个 `.orig`/`.bak` 拷回原路径 → `bash build_deploy.sh` → 重启服务。
---

## 8. 最终环境状态（实验结束）

- 容器 `ga323111` 内仓库 `/vllm-workspace/vllm-ascend` 的改动**只有两处**（都对应本文档的补丁）：
  1. `M csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h` —— tiling buffer 改 `aclrtMalloc`（**修精度，必须**）；
  2. `M csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h` —— 改用 `OpCommand::RunOpApiV2` 接入 TaskQueue（**性能，推荐**，见 §10）。
  已部署 `vllm_ascend_C...so` md5 `9fbc4a3fde27ab4e505eac449c89d437`（含两处改动）。
- 所有实验探针已回滚：`sfa_v1.py`、`batch_matmul_transpose_torch_adpt.h` 已恢复原版；
  多模式适配器只保留在工作目录 `variants/adapter_multimode.h` 备查。
- 已部署的 `vllm_ascend_C...so` md5 `61273822d69faf58125fe763ad25357b`（含修复），
  原始 so 备份在 `$W/vllm_ascend_C.so.orig`（md5 `6f263a0575eb9783ca407d8709a79f0a`）。
- 服务进程已全部清理（0 进程），8 张 NPU Health OK，`kernel_meta*` 已清。
- 如需回滚修复：`python3 $W/fix_tiling_malloc.py --revert && bash $W/build_deploy.sh`。

## 9. 给上游/后续的建议

1. **修复**：`batch_matmul_transpose` 的 tiling buffer 改为 `aclrtMalloc`（或其它不受 PyTorch/CaMem 池管理的设备内存），
   并补 `aclrtMemcpy` 返回值检查（原实现完全没检查，这也是问题被长期误判的原因之一）。
2. **审计同类代码**：任何"host 侧申请常驻设备 buffer + 裸指针交给延迟执行 kernel"的自定义算子都有同样风险
   （本仓库 LoRA 相关算子也用 `OpCommand + SetCustomHandler` 传裸指针，见 `csrc/torch_binding.cpp:583/629/669/716`），
   建议统一改为「tiling/workspace 由 executor 托管（做成 aclnn 算子）」或「设备内存不经 PyTorch 池」。
3. **长期正解**：把这类自定义 kernel 做成 aclnn 算子（`op_host` 加 `OpDef` + tiling 注册 + `ACLNNTYPE aclnn`），
   与 `mla_preprocess` 一致；这样 tiling/workspace 由 executor 托管，既解决本文档的坑，也天然兼容 TASK_QUEUE 各档位。
4. 排查方法沉淀：**"设备侧内容 vs host 侧内容"在 kernel 下发时刻做逐字节对比**（本文档 §5.5 的 BMT_MODE=22 手法），
   比反复改下发方式有效得多——本次正是靠它一步定位到 tiling 被踩。

---

## 10. 追加：按官方《底层接入：RunOpApiV2》接入 TaskQueue 的可行性评估

参考：torch_npu 开发者文档 *算子下发 → TaskQueue → TaskQueue 算子开发*
（`taskqueue_op_developer/lower_layer_access.md`「底层接入：RunOpApiV2」、
`standard_access.md`「标准接入：EXEC_NPU_CMD_EXT」、`taskqueue_parallel_delivery.md`、FAQ）。

### 10.1 官方文档要点

- 自定义算子接入 TaskQueue 有两条路径：
  - **标准接入 `EXEC_NPU_CMD_EXT`**：仅适用 aclnn 系列算子（宏托管 stream/lambda 捕获）。
  - **底层接入 `RunOpApiV2`**：适用 **AscendC kernel launch / 非 aclnn CANN 接口**（正是本算子）。
- 底层接入三步：
  1. 取流：`auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);`
     文档明确：`.stream()` / `.stream(true)` 会**清空队列**、破坏异步下发流水线；把 `NPUStream` 隐式转 `aclrtStream` 同样会清空。
  2. lambda **值捕获 `[=]`**，体内 `my_kernel<<<...>>>(..., acl_stream)`；
     张量类型**只传裸指针 `data_ptr()`**，不要捕获 `at::Tensor`（lambda 在下发线程执行，生命周期晚于主线程）。
  3. `at_npu::native::OpCommand::RunOpApiV2(op_name, acl_call, false);` 提交（内部 `EXECUTE_OPAPI` 任务）。
- FAQ 里还有一条与本次根因同源的警告：TASK_QUEUE_ENABLE=2 时 workspace 在**下发线程**申请，
  与主线程内存池共用时"可能错误复用同一算子的输入或已释放内存，导致内存冲突"。
  —— 本次定位到的 tiling 常驻 buffer 被池回收复用，正属于这类**内存归属**问题（而非下发时序问题）。

### 10.2 落地实现（`variants/adapter_v2_final.h`，补丁 `adapter_runopapi_v2.patch`，33 行）

```cpp
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [=]() -> int {
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("batch_matmul_transpose", acl_call, false);
```

与原实现（`OpCommand` + `SetCustomHandler` + `cmd.Run()`）的差别：

| 维度 | 原实现 | RunOpApiV2 底层接入 |
|---|---|---|
| 任务类型 | `COMPILE_AND_EXECUTE`（导出整个 `ExecuteParas`，本算子 desc/buffer 为空） | `EXECUTE_OPAPI`（只带 op 名 + handler） |
| 取流 | `.stream()` → **每次调用都 `MakeSureQueueEmpty` 清空队列** | `.stream(false)` → 不清队列，保留异步流水线 |
| 文档定位 | 未按 TaskQueue 接入规范写 | 官方推荐的 AscendC kernel launch 接入方式 |
| 下发开销 | 较高 | 较低（少一次 ExecuteParas 导出 + 少一次队列排空） |

### 10.3 实测结果（严格冷启动口径）

| 实验 | 配置 | req1 | 判定 |
|---|---|---|---|
| v2_nofix | **仅**改 RunOpApiV2 接入，**未**加 tiling 修复 | `!!!!!!!!!!` | **BAD** |
| v2_fix | RunOpApiV2 + tiling 修复 | 正常 | **OK** |
| v2fix_r1 / r2 / r3 | 同上，3 轮冷启动 | 正常 | **OK ×3** |
| v2_final | 保留 license 头的干净版 V2 适配器 + tiling 修复 | 正常 | **OK** |

### 10.4 结论：**可行，但与本 bug 正交**

1. **接入可行且推荐**：`RunOpApiV2` 是本算子（AscendC kernel launch）接入 TaskQueue 的官方正确姿势，
   写法就是文档那三步；改完能拿到下发性能收益（`EXECUTE_OPAPI` 通道 + 不再每次清空队列），
   功能与精度无回归（4/4 轮冷启动正常）。
2. **但它修不了这个精度问题**：`v2_nofix` 实测仍 `!!!!!!!!!!`。
   RunOpApiV2 只决定"任务怎么入队"，不决定"tiling buffer 归谁所有"；
   本次根因是 tiling 常驻 buffer 的物理内存被 PyTorch/CaMem 池回收复用（§5.5/§5.6），
   与入队通道、与 `TASK_QUEUE_ENABLE` 档位都无关。
3. **建议两个都做**：
   - **必须**：tiling buffer 改 `aclrtMalloc`（`fix_tiling_malloc.patch`，41 行）——修精度；
   - **推荐**：适配器改 `RunOpApiV2` 接入（`adapter_runopapi_v2.patch`，33 行）——拿下发性能。
   两者互不依赖，可分别合入/回滚。
4. 注意 `RunOpApiV2` 的实现细节：它内部 `CopyFunc` 对传入的 `std::function` 做 **move**，
   所以**不要传持久对象**（传临时 lambda 即可）；如需指定任务 stream 用 `RunOpApiV3(..., task_stream)`。

---

## 11. 追加：tiling buffer 到底该用 `at::empty` 还是 `aclrtMalloc`？（归因实验）

结论先说：**不是"都应该用 aclrtMalloc"**。`at::empty` 本身没问题；
出事的是「**进程常驻的池内 buffer** + host 同步 `aclrtMemcpy` 写 + 延迟执行的 kernel 读」这个组合。

### 11.1 三组对照（同一 harness，严格冷启动）

| 方案 | 分配方式 | 写入方式 | 冷启动结果 |
|---|---|---|---|
| 原始（有 bug） | `at::empty` **static 常驻** | host 同步 `aclrtMemcpy` 写共享槽 | **BAD**（`!!!!!!!!!!`） |
| **A：`aclrtMalloc` 常驻** | `aclrtMalloc` 进程常驻 | host 同步 `aclrtMemcpy` | **OK**（10/10 轮） |
| **B：`at::empty` 每次调用 + 流内 copy_** | `at::empty`（PyTorch 池）**per-call** | `tiling_tensor.copy_(host_tensor)`（流内有序异步 H2D） | **OK**（3/3 轮） |

方案 B 关键代码（`fix_tiling_percall.py`）：

```cpp
static std::vector<uint8_t> host_tiling_slots;          // host 源常驻（异步 H2D 期间必须有效）
if (host_tiling_slots.empty()) host_tiling_slots.resize((size_t)tilingSize * MAX_CAPTURE_NUM, 0);
std::memcpy(host_tiling_slots.data() + (size_t)tilingSize * batchIdx, &matmulTilingData, tilingSize);
at::Tensor tiling_tensor = at::empty({(int64_t)tilingSize}, ...device(...));   // 每次现申请
tiling_tensor.copy_(at::from_blob(host_tiling_slots.data() + ..., {(int64_t)tilingSize}, at::kByte));
```

**方案 B 能过，说明 `at::empty` 无罪**；真正的问题是"常驻 + host 同步写"。

### 11.2 判据清单（什么时候用哪个）

| 场景 | 推荐做法 | 原因 |
|---|---|---|
| 每次调用都要、用完即弃（workspace、临时 tiling、scratch） | **`at::empty` + 流内 `copy_`/由 op 自己写** | 走缓存分配器（快、可复用）；被 vLLM 内存账本 / `empty_cache` / CaMem sleep 模式统一管理；aclnn 的 workspace 就是这么做的 |
| 进程常驻、且要跨 worker 初始化阶段（profiling / `empty_cache` / 分配器切换）存活 | **`aclrtMalloc`**（或 torch_npu workspace allocator） | 池内常驻分配的内存归属不可控（本次实测被复用成别的 tensor 数据）；且常驻分配对 vLLM 的 `gpu_memory_utilization` 账本不可见 |
| 要给 kernel 传 host 侧参数（tiling/常量） | ① **作为 kernel 参数直接传**（最稳）＞ ② 流内 `copy_` 到设备 tensor ＞ ③ host 同步 memcpy + 独占常驻 buffer | ①② 天然与 stream 有序；③ 既无排序保证又要自己保证独占 |
| 想彻底不操心这些 | **做成 aclnn 算子**（`OpDef` + tiling 注册 + `ACLNNTYPE aclnn`） | tiling/workspace 由 executor 托管，TASK_QUEUE 各档位天然安全 |

### 11.3 需要注意的反面

- **不要**为了"保险"把所有 `at::empty` 都换成 `aclrtMalloc`：`aclrtMalloc/aclrtFree` 不进缓存分配器（每次真调 driver，慢），
  而且这块内存对 vLLM 的显存账本不可见，容易造成 KV cache 预留算错 / sleep 模式不一致。
- 本次根因的精确表述是：**"跨初始化阶段存活的池内常驻分配"**被回收复用，不是"`at::empty` 有毒"。
  （我没能进一步定位到是 CaMem sleep/wake、`empty_cache()` 还是分配器切换导致的重映射——三者都在 worker 初始化阶段发生。）

---

## 12. 追加：为什么只有第一次 curl 乱码、第二次起就正常？（逐调用审计）

这是整个问题里最容易被误判成"冷启动时序竞争"的地方。用"逐调用审计"把窗口量出来了。

### 12.1 审计方法（`variants/adapter_tiling_audit.h`）

在 **kernel 真正下发时刻**（`RunOpApiV2` 的 handler 里）回读设备侧 tiling，用**语义校验**判断它是否还是本算子的 tiling：

```cpp
w[1](m) == token 数 && w[2](k) == 512 && w[4..6](m0/k0/n0) > 0 && w[7](mLoop) in (0,1024)
```

有效→每 200 次采样打一行 `[BMT_OK] call#N corrupt_total=M`；无效→打 `[BMT_CORRUPT] call#N`（带全局调用序号）。
跑在**未修复**的原始 tiling 实现上，一次冷启动，req1+req2。

### 12.2 结果（一次冷启动，8 个 rank）

```
[BMT_CORRUPT] call#0 cnt=1 expect_m=2 got: 959625552,961984863,950778055,3097933716,...
[BMT_CORRUPT] call#1 cnt=2 expect_m=2 got: 959625552,961984863,950778055,3097933716,...
[BMT_CORRUPT] call#2 cnt=3 expect_m=2 got: 959625552,961984863,950778055,3097933716,...
[BMT_CORRUPT] call#3 cnt=4 expect_m=2 got: 959625552,961984863,950778055,3097933716,...
[BMT_OK]      call#200 corrupt_total=4
...
CORRUPT 总数 = 32 = 8 rank × 4 次调用
```

关键信息：

1. **被踩的只有每个 rank 的前 4 次调用（layer 0~3），之后（含第二个请求）全部正常**；
2. 这 4 次读到的**外来内容完全相同**（`959625552,961984863,...`）→ 说明那是一块"只被写了一次"的别的 tensor 的数据，
   不是持续覆盖；
3. `call#200` 时 `corrupt_total` 仍是 4 → 第一请求后续 78 层、以及第二个请求全程，tiling 都完好。

### 12.3 因此"只有第一次坏"的完整解释

时间线（第一次前向）：

```
host: 写 tiling(layer0) → 入队 kernel(layer0)
host: 写 tiling(layer1) → 入队 kernel(layer1)
...            ↑ 这段时间里，那块"外来 tensor"发生了一次写入（一次性），把共享内存覆盖掉
device: 执行 kernel(layer0..3) → 读到的是外来数据 → 输出垃圾
host: 写 tiling(layer4..)  ← 外来写已经发生完，此后我们的写留得住
device: 执行 kernel(layer4..) → tiling 正确
```

- **为什么整条第一次请求都乱**：layer 0~3 的垃圾输出经残差流毒化后面所有层（探针实测 `idx=1` 起 `x` 全 NaN，§5.3），
  所以不是"每层都错"，而是"头部几层错一次，整条请求全废"。
- **为什么第二次请求就好**：每个请求的输入/残差是重新开始的（干净），而那**一次性的外来写已经过去**，
  之后 tiling 每次写都留得住 → 全链路正确。
- **为什么看起来像"时序竞争"**：所有"有效"的规避手段其实都在**缩短或消除"写 tiling → kernel 读 tiling"这个窗口**：
  `torch.npu.synchronize()` 插在算子前（窗口压到 0）、`TASK_QUEUE_ENABLE=0`（host 被设备节流，窗口≈0）、
  前面插个 aclnn 算子（改变节奏）、换成 aclnn 算子（tiling 由 executor 托管，根本不用这块 buffer）。
  而所有"无效"的手段（换下发通道、补 `cmd.Input/Output` 登记）都不改变这个窗口——所以全都 5/5 乱码。
  这也解释了为什么历史实验里 S1a/S2b/S7 看起来"修好了"、S1b/S9/S10 没用，却始终找不到统一的机制。

### 12.4 一句话总结

> 不是"第一次请求的时序特殊"，而是**第一次前向里发生了一次性的显存覆盖**（常驻 tiling buffer 的物理内存被别的 tensor 占用并写入），
> 且**头部几层的垃圾会级联毒化整条请求**；第二次请求既没有那次覆盖、输入又是干净的，所以正常。

---

## 13. 追加：到底是什么"外来内容"踩了 tiling 的显存？（取证）

三个探针，逐步收敛。

### 13.1 取证一：内容性质（把 72 字节解码）

覆盖后的 72 字节（call#0~#3 完全相同）按 bf16 解码：

```
-0.000198364, 0.000169754, -0.000212669, 0.000204086, -9.49e-05, 8.15e-05, ...
abs 范围：1.76e-05 ~ 2.13e-04
```

→ 这是 **bf16、量级 1e-5~2e-4 的数值**，在本模型（W4A8C8）里典型是
**量化 scale/descale（per-token / per-channel scale）**这一类数据；不是权重本体、不是激活、不是 KV cache。
72KB 的 bf16 = 36864 个值，正好是"一大批 scale"的量级。

### 13.2 取证二：不是哪些常驻 buffer（地址区间比对）

`tiling_base = 0x12c1cf4bc200`（73728 B），候选常驻 buffer 全都在 **70+ GB 之外**：

| 候选 | 地址 | 与 tiling 的距离 | 重叠 |
|---|---|---|---|
| `x`（attn_output） | 0x12c1cf4e0400 | +147968 | 否（但同段相邻） |
| `res` | 0x12c1cf500600 | +279552 | 否 |
| `W_UV` | 0x12df67690000 | +127 GB | 否 |
| `o_proj.weight`（int8） | 0x12d31565c000 | +74 GB | 否 |
| `o_proj_full_pool`（100 MB int8） | 0x12d828dc4000 | +96 GB | 否 |
| `kv_cache[0..2]` | 0x12df… / 0x12e2… | +127 GB | 否 |

→ **不是**权重池 / o_proj 全权 gather 池 / KV cache 写的；tiling buffer 落在**激活/临时 tensor 的池区**里（紧邻 x/res）。

### 13.3 取证三：分配器自己怎么看这块内存（`torch.npu.memory_snapshot()`）

```
segment=(20623363407872, 255852544, 227285504, 'small')
  block addr=20623615836672 size=74240 requested=73728 state=active_allocated
```

→ PyTorch 分配器认为这块 73728 B 的 block **仍然是我们的、状态 active_allocated**（不是"被我们释放了"）。

### 13.4 取证四：覆盖范围（整块还是几个字节）

前 3 次调用先把整块 72KB 填成 `0xAB` 图案，再写本次 slot 的 tiling；在 kernel 下发时刻回读整块统计偏差字节：

```
[BMT_EXT] call#0 ret=0 deviated=73546/73728
[BMT_EXT] call#1 ret=0 deviated=73546/73728
[BMT_EXT] call#2 ret=0 deviated=73546/73728
```

→ **整块 72KB 里 73546 字节被改掉**（只剩 ~182 字节还是我们的图案）。
不是"误写 72 字节"，而是**整段 72KB 地址被另一个 buffer 占用了**（同尺寸级）。

### 13.5 结论：谁踩的，能确定到什么程度

**能确定**：

1. 覆盖者是**另一个约 72KB 的 buffer**，内容是 **bf16 量化 scale/descale 类数据**（量级 1e-4）；
2. 它**不是**模型权重、o_proj 全权池、KV cache、也不是 x/res（地址全不重叠）；
3. PyTorch 分配器仍认为这块 block 属于我们（`active_allocated`）——所以**不是我们释放后池又分出去**，
   而是**同一段虚拟地址被另一个内存管理方（CANN runtime / CaMem 裸分配器）也分了出去**（VA 双映射 / double-map）。
   这类冲突在 `device_allocator/camem.py` 的 pluggable allocator 路径上有现实土壤：
   它自己用 `create_and_map(handle)` 管理物理内存，并在 `sleep()/wake_up()` 里重映射；
   而 worker 初始化阶段还有 `torch.npu.empty_cache()`、权重加载/KV cache 的 `use_memory_pool()` 上下文。
4. 触发条件与"**池内常驻分配跨初始化阶段存活**"完全吻合：tiling buffer 在 profiling 期间（首个算子调用）建立，
   随后跨过 worker 初始化尾段的池动作；一旦撞上重映射，它的 VA 就与别人的 72KB buffer 共享物理页。
   这也解释了：`aclrtMalloc`（池外，方案 A）与"每次现申请"（不跨阶段，方案 B）都能修。

**不能确定（诚实说明）**：那个 72KB buffer 的 **tensor 名字**点不出来。
它属于另一个 allocator 的视图，不出现在 PyTorch 的 tensor 列表里，我采样的时刻也抓不到它（短命/一次性写入）。
要点名需要在 allocator 层加钩子（记录每次 malloc/free 的 VA + 物理 handle），或开 CANN 侧 memory trace / `ASCEND_LAUNCH_BLOCKING` 复跑一次。

### 13.6 工程结论（不变）

> **不要让进程常驻的设备 buffer 长期待在 PyTorch 设备内存池里跨过 worker 初始化阶段。**
> 要么 `aclrtMalloc` 放到池外（方案 A），要么每次调用现申请 + 流内 `copy_`（方案 B）；
> 想做彻底，就把算子做成 aclnn（tiling/workspace 由 executor 托管，生命周期跟着算子走）。

---

## 14. 追加：mssanitizer 能不能用来查这个"被踩"？（已实测）

工具：`mssanitizer`（MindStudio 算子开发工具，本镜像自带：`/usr/local/Ascend/cann-9.1.0/tools/mssanitizer`）。
支持 `-t memcheck|racecheck|initcheck|synccheck`；memcheck 有 `--padding=<32..1024>`（GM 边界安全区，用于越界检测）、
`--check-device-heap` / `--check-cann-heap`、`--kernel-name=<name>` 过滤。

### 14.1 实测：能跑，且我们的 kernel 干净

```
export PATH=/usr/local/Ascend/cann-9.1.0/tools/mssanitizer:$PATH
mssanitizer -t memcheck --padding=1024 --log-file=ms_memcheck.log python3 probe_bmm.py
```

结果（免模型微基准，128 次算子调用）：

| 指标 | 数值 |
|---|---|
| 墙钟耗时 | **4m14s** |
| 被检查 kernel 数 | **3008**（≈85 ms/kernel） |
| 越界/非法内存错误 | **0** |
| `batch_matmul_transpose_0` 被检查 | **192 次，全部 "No error detected"** |
| 日志体积 | 34 MB |

⇒ **工具链可用**（能直接挂 torch_npu 的 python 进程、逐 kernel 检查），并且**我们自己的 kernel 没有越界读写**。

### 14.2 但它大概率抓不到这个 case

- memcheck 检的是"**算子对自己 GM buffer 的越界读写**"（靠 `--padding` 安全区）与"未初始化内存"；
- 我们的现象是**整块 72KB 被另一个同尺寸 buffer 覆盖**（§13.4），而目标地址在 PyTorch 里是 `active_allocated`（§13.3）。
  若成因是 **VA 双映射**，写方是在写"它自己的合法 buffer"，对 sanitizer 而言是合法访问 → **不会报**；
- 只有当写方是"拿着自己的 buffer 指针越界写穿了 72KB"时才会被安全区抓到——而 72KB 的越界量级本身就很反常（`--padding` 上限才 1024B）。

### 14.3 成本估算（全模型）

一次真实请求大约上万 kernel（微基准 128 次算子调用就有 3008 个 kernel）：
按 85 ms/kernel 估算，**单请求约 40 分钟~1.5 小时**（8 个 worker 并发跑），日志数百 MB。
→ 技术上可做，但每轮实验成本高；**且如上所述收益不确定**。

### 14.4 建议的用法（性价比排序）

1. **`--kernel-name=batch_matmul_transpose`** 定向查我们自己的 kernel（便宜，已等效验证：192 次全干净）；
2. **`-t racecheck`** 定向查跨流/跨核竞争（若怀疑是别的 stream 上的写与本 kernel 的读竞争）；
3. 若要"是/不是越界踩踏"的正式结论：`--padding=1024` 全量跑一次（预算 1 小时量级，`max_tokens=1` 只发一个请求）；
4. **定位"谁写的"更该用**（比 mssanitizer 直接）：
   - **VA 归属审计**：在 allocator 层加钩子，记录每次 malloc/free 的 VA 与物理 handle，看是否两个使用者拿到同一段 VA；
   - **页级哨兵指纹**：把 72KB 按 4KB 页填不同哨兵，看哪几页被改、写入步长与形状（可反推写方 buffer 的 shape，例如 36864 个 bf16 scale 对应哪个算子）。

---

## 15. 追加：能不能排除 KV cache？PyTorch 的内存为什么会被别人写？

### 15.1 是不是还不知道"谁"写的？—— 是，但范围已经收得很窄

**尚未点名到具体 tensor / 算子**。已经确定：

| 已知 | 证据 |
|---|---|
| 写进来的是**一整块 ~72KB 的 bf16 量化 scale 类 buffer**（量级 1e-5~2e-4） | §13.1 解码 |
| **不是** 权重 / `o_proj_full_pool` / `W_UV` / `x` / `res` | §13.2 地址区间全不重叠 |
| **不是**我们自己的 kernel 越界 | mssanitizer `batch_matmul_transpose_0` 192 次全 "No error detected"（§14.1） |
| 覆盖发生在**第一次前向内部**（不是 serving 之前） | 审计：call#0~#3 被踩、call#4 起干净（§12） |
| 目标 block 在 PyTorch 眼里是**合法 active** | `memory_snapshot`: `state=active_allocated, requested=73728`（§13.3） |

### 15.2 能不能是 KV cache？—— 基本可以排除

1. **地址不重叠**：`kv_cache[0] = 20750738735104`（+127 GB）、`kv_cache[1] = 20754483937280`（+131 GB），
   tiling buffer 在 `20623615836672`，三者相距 100+ GB，不可能直接写过来。
2. **时序不符**：KV cache 在 **serving 之前**（`initialize_from_config`）分配完成；
   而审计显示覆盖发生在**第一次前向内部**（call#0~#3 被踩、#4 起正常）。
   如果覆盖发生在 serving 之前，那么第一次请求里每次调用都会重写 tiling、就都会正常，看不到"前 4 次被踩"。
3. **内容不符**：KV cache 是 int8 + 逐 layer 由 `reshape_and_cache` / `store_kv_block` 写 scale，内容会逐层变化；
   而我们 4 次读到的外来内容**完全一致**（一次性写入）。

> 顺带排除一个"看着很像"的嫌疑：`dsa_cp.py` / `dsa_v1.py` 里的 **Hadamard 矩阵**（bf16、192×192=36864 元素=72KB、
> 惰性分配、一次性写入、且 dsa_cp 正是复现的必要条件——每一条都对得上）。
> 但两点否掉它：① 它只在 `model_type == "deepseek_v4"` 分支里创建，本模型是 `glm_moe_dsa`；
> ② 它的数值是 **±1**（bf16 0x3F80/0xBF80），而我们解出来的是 **~1e-4** 的小数。

### 15.3 PyTorch 申请的内存为什么会被别人写？—— 最可能是"陈旧指针 use-after-free"

关键点：**PyTorch 认为这块归我们，并不等于"别人手里没有指向同一地址的指针"。**

最符合全部证据的机制：

```
① 某算子/运行时在较早时刻拿到一块 ~72KB bf16 scale buffer 的 device 指针（data_ptr）
② 该 buffer 被释放（Python 侧对象析构）→ 内存回到 PyTorch 池
③ PyTorch 把这块内存分配给了我们的 static tiling buffer（profiling 期间）
④ 那个算子/运行时在第一次前向里，仍然拿着 ① 的陈旧指针往这个地址写了一次 → 整块 72KB 被覆盖
⑤ 我们的 kernel 读到垃圾 tiling → 首请求乱码
```

这个解释与所有观测一致：

- 目标 block 是合法 active（不是"分配器把同一块给了两个人"）；
- 整块 72KB 被覆盖（写方按它原来的 buffer 尺寸写）；
- 内容是一整块 bf16 scale 数据（写方自己的数据）；
- 只发生一次（那个延迟写/一次性写只跑一次），且在第 4 次调用之后（host 领先量 ~4 层）；
- **`aclrtMalloc`（池外，地址不在池里）和"每次现申请"（地址每次不同）都能修**——因为陈旧指针指向的是**固定 VA**，换了地址就踩不到。

而且这正是**我们自己刚修掉的那个坑的镜像版本**：
我们把 `data_ptr()` 捕获进延迟执行的 handler（读侧），对方是把指针留给了一个延迟/一次性的写。
两者都是"**裸指针跨过了对象的生命周期**"。这也解释了为什么这类问题在 `TASK_QUEUE_ENABLE=1`（下发线程异步执行）下才暴露。

> 另一条可能路径（本次**不是**主因）：`enable_sleep_mode` 下 device 分配器会被换成 `CaMemAllocator`
> （`worker.py:683/911` 的 `use_memory_pool(tag="weights"/"kv_cache")`，自己管物理 handle + `sleep/wake` 重映射）。
> 我们这次没有传 `--enable-sleep-mode`，所以 tagged pool / 重映射路径未启用。

### 15.4 想点名到"谁"的下一步（按性价比）

1. **页级金丝雀 + 写入时刻**：把 72KB 按 4KB 页填唯一哨兵，被踩后看哪些页、被替换成什么（反推写方 buffer 的形状/步长/对齐）；
2. **allocator 钩子**：记录每次 malloc/free 的 VA，重点看"释放后仍被写的地址"，即可反查释放前的 tensor 来源；
3. **mssanitizer `--kernel-name=<候选>`**：知道候选 kernel 名后可定向检查（全量跑成本 1 小时量级，见 §14.3）；
4. 兜底：修法已多轮验证（§11），点名更多是上游定责/自证价值。

---

## 16. 追加：msmemscope（MemScope）可用性 + 用它定位"谁踩的"

工具：`msmemscope`（MindStudio MemScope，本镜像自带 `26.0.0`，`/usr/local/Ascend/cann-9.1.0/bin/msmemscope`）。
它是**内存 tracing 工具**（不是 canary 检测），支持 `alloc/free/launch/access` 事件、`--call-stack=c/python:<depth>`、
`--level=0|1`、`--device=npu[:x]`、`--steps`、`--watch`、`--data-format=csv|db`。

### 16.1 可用性实测

| 项 | 结果 |
|---|---|
| 微基准（128 次算子调用） | **8 秒**（对比 mssanitizer 4m14s），产出 2.7 MB CSV |
| 是否跟进子进程 | **是**（只 trace 真正用 NPU 的子进程 → `vllm serve` 的 8 个 worker 都能被 trace） |
| 真实服务一轮（含模型加载 + 1 个请求） | 约 7 分钟，dump **272 万行 / 247 MB** |
| 记录内容 | `MALLOC/FREE`（**PTA**=PyTorch 分配器、**HAL**=CANN），含 `Ptr`、`size`、**Python 调用栈**；`KERNEL_LAUNCH/EXECUTE` 时间线 |
| `--events=access` | ❌ 本版本实测**不产出** access 事件（只有 alloc/free/launch）→ 拿不到"每个 kernel 的读写地址区间" |

用法（本次实际用的命令）：

```bash
msmemscope --events=alloc,free --call-stack=python:15 --device=npu:0 \
  --output=$W/ms_svc --data-format=csv bash $W/serve_under_ms.sh
```

### 16.2 它给出的关键结论：**排除"分配器重复分配"**

拿本轮 C++ 记录的 tiling base `0x12c1cf4bc200`（73728 B）去 dump 里做区间相交：

```
target 0x12c1cf4bc200..0x12c1cf4ce200  overlapping: 312
first _v_up_proj alloc ts = 1796910567366764048      # 我们的 static 就是这时候建的
overlapping AFTER our static was created: 0          # ← 关键
```

- 与我们 block 相交的 312 个分配事件，**全部发生在我们的 static 被创建之前**（都是模型加载/profiling 期间的大 buffer：权重量化参数 524800B、MoE token_dispatch 393728B、profile_run 的 all_gather 310272B…）；
- **static 建好之后，PyTorch(PTA) 与 CANN(HAL) 都没有任何分配与它重叠**。

⇒ **不是"分配器把同一段地址分给了两个人"**（§15.3 的路径 2 被排除），只能是**陈旧指针**（路径 1）。

### 16.3 顺带定位到"写方数据的来源"

与我们 block 相交、且**内容特征完全对得上**的是这一笔：

```
MALLOC 0x12c1cf498c00 size=524800   (ts=…309300328874)
   stack: w4a8.py(453): get_dynamic_quant_param_modelslim
FREE   0x12c1cf498c00 size=524800   (ts=…527901885092)
   stack: w4a8.py(735): process_weights_after_loading_modelslim
```

- 我们的 block 起始地址 `0x12c1cf4bc200` 落在这块 buffer 内（偏移 `0x13600`）；
- 这块 buffer 是 **权重量化参数（scale/descale）**，bf16/fp32、量级 1e-4 —— 与被覆盖内容（§13.1 解码：bf16 1e-5~2e-4）**完全一致**；
- 它在 `process_weights_after_loading_modelslim` 里被释放，**之后**才轮到我们的 static 拿到这块内存；
- 权重相关 → 只写一次，与"4 次调用读到同一份外来内容"一致。

⇒ 结论收敛为：**某段仍然持有"已释放的权重量化参数 buffer"陈旧指针的代码，在第一次前向里往那个地址写了一次**，
而那块内存此时已经是我们的 tiling buffer。（和本算子原来"把 data_ptr 捕获进延迟执行回调"是同一类问题，只是这次在写侧。）

### 16.4 还差最后一步：点名"哪个 op 写的"

`--events=access` 不可用，所以还不能直接拿到写方的 kernel 名。可行的收口手段：

1. **CANN 侧 memory trace**（记录每次 kernel 的读写地址区间）→ 与 `[0x12c1cf4bc200, +73728)` 求交，直接得到 kernel 名；
2. **allocator 钩子**：在 `process_weights_after_loading_modelslim` 释放该 buffer 前后记录 `data_ptr`，并在第一次前向里 watch 这个地址（谁读谁写）；
3. 已知写方数据是"权重量化参数"，可优先怀疑 **w4a8 量化路径里把 scale 指针缓存下来的地方**（`w4a8.py` 的 `apply` / `npu_dynamic_quant` / `npu_quant_matmul` 调用点）。

### 16.5 结论（对修复无影响）

- 修法不变：tiling buffer 放池外（`aclrtMalloc`）或每次现申请（流内 `copy_`）——**换掉地址就踩不到**（已验证 10/10 与 3/3）。
- msmemscope 的价值：**低成本拿到分配器全量时间线**（8 秒 vs 4 分钟），是这次能把"分配器重复分配"这条路彻底排除的关键工具。

---

## 17. 追加：点名"哪个 op"的最后一轮（未收口，但排除了绝大多数）

### 17.1 用 op 级时间线把窗口缩到 274 ms / 66 个 op

`msmemscope --events=alloc,free,launch`（op 级）跑一次真实请求，dump 6.8 GB / 7891 万行。
由 `_v_up_proj` 的 `res` 分配时间戳定位每次调用，取 [call#0, call#4] 区间（第 4 次调用起 tiling 已不被踩）：

```
window [1796912350101080261, 1796912350375446247] = 274.366 ms
ops starting in window: 66
    10  torch._ops.vllm.maybe_chunk_residual.default
    10  torch._ops._C_ascend.npu_add_rms_norm_bias.default
     9  torch._ops.aten.view.default
     5  torch._ops.aten.empty.memory_format
     5  torch._ops.vllm.mla_forward.default
     3  torch._ops.vllm.maybe_all_gather_and_maybe_unpad.default
     3  torch._ops.npu.npu_dynamic_quant.default
     3  torch._ops.npu.npu_quant_matmul.default
     3  torch._ops.npu.npu_swiglu.default
     3  torch._ops.vllm.matmul_and_reduce.default
     2  torch._ops.aten.to.dtype / linear.default / add.Tensor
     2  torch._ops.vllm.moe_forward_shared.default
     2  torch._ops.vllm.maybe_all_reduce_tensor_model_parallel.default
```

这就是"写方候选清单"——覆盖写只能发生在这 66 次算子调用里。

### 17.2 用 `TorchDispatchMode` 全量拦截：**0 命中**

探针（`patch_addrwatch.py`）：进入第一次前向后挂 `TorchDispatchMode`，拦截**每一次**算子调用，
检查其入参与返回的所有张量，看地址区间是否落在 `[0x12c1cf4bc200, +73728)`：

```
START watch 0x12c1cf4bc200..0x12c1cf4ce200
CAP reached n=20000 hits=0        ← 20000 次 dispatch，零命中
```

⇒ **没有任何算子把"覆盖我们这段地址的张量"传进来**。这排除了：

- 其它 torch 算子拿我们的 block 当自己的 buffer；
- `all_gather` 的输出（vLLM 里是 `torch.empty` 新分配，不是缓存地址）；
- `npu_dynamic_quant` / `npu_quant_matmul` / `npu_swiglu` 的输出张量；
- 我们自己的算子（它的 `x`/`res` 也不在这段地址上）。

再叠加 §16.2 的结论（tiling 建好之后 PTA/HAL 都没有分配与它重叠、且建它时没有任何重叠分配仍存活）：

> **写方既不是"分配器重复分配"，也不是"某个算子用的张量"** —— 它是一次**裸设备地址的写**。

### 17.3 剩下两种可能（都能解释全部现象）

| 可能 | 说明 | 为什么现有工具看不到 |
|---|---|---|
| **A. 裸指针写（use-after-free）** | C++/HCCL 侧缓存了某个 `data_ptr()`（不是张量），那块内存在 tiling 创建前已释放 → 之后的写落到我们 block | `TorchDispatchMode` 只看张量；PTA 只看分配 |
| **B. 物理页双映射（CANN 层）** | 我们的 VA 与另一个 buffer 的 VA 映射到同一物理页 | PyTorch/msmemscope 都只记录 VA 分配 |

判据：若是 A，写只发生一次（与"4 次调用读到同一份外来内容"一致）；若是 B，对方每次写都会映到我们这里（当前数据也一致，无法区分）。

### 17.4 顺带发现的**同款隐患**（建议一并修）

`csrc/mla_preprocess/op_host/mla_preprocess.h:725` 有**和我们一模一样的反模式**：

```cpp
static auto global_tiling_data =
    at::empty({tilingSize * MAX_SUPPORT_TOKEN_NUMS}, ...);          // 池内常驻
...
aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * bIndex), ...);   // host 同步写
```

而 `mla_preprocess` 正是第一前向路径上被调用的算子（`_sfa_preprocess_with_mlapo`）。
**它现在没出问题只是运气**（它的 buffer 没被复用），同样应改成 `aclrtMalloc` 或每次现申请 + 流内 `copy_`。

### 17.5 要把最后这一步彻底收口，需要（按可行性）

1. **给 C++ 侧所有 `data_ptr()` 缓存点加"命中即报"检查**（`csrc/` 里这类点很少，grep 得到 10 余处），
   跑一轮就能知道有没有裸指针落进 `[0x12c1cf4bc200, +73728)`；
2. **CANN 侧 memory trace**（`msmemscope --level=1` 只到 kernel launch，没有 access 区间；
   需要 CANN profiler 的内存访问能力）→ 与区间求交，直接出 kernel 名；
3. `mssanitizer -t racecheck --kernel-name=batch_matmul_transpose`：检查是否有其它 kernel 与本 kernel 竞争同一内存
   （预算约 1 小时/轮，见 §14.3）。

> 结论：**"谁"仍未点名，但已经从"整个进程"收窄到"一次裸地址写"**，并且明确了它不是分配器问题、不是张量问题。
> 修复（§11）不依赖这个答案。

---

## 18. 追加：`msmemscope --events=access` 为什么没数据？（实测结论）

### 18.1 不是"没这功能"，也不是"版本不够"

三处证据：

1. **CLI 接受这个事件**：`--events=access` 跑完后 `config.json` 里
   `"eventType": 11`（= alloc|free|**access** 位被置上），说明参数被正确解析。
2. **库里有完整实现**（`tools/msmemscope/lib64/*.so` 的符号）：
   ```
   MemScope::IsNeedTraceAccess()
   MemScope::EventReport::ReportAtenAccess(..., AccessType, ...)
   MemScope::EventReport::ReportAtbAccessMemory(...)
   MemScope::SanitizerOpHandler::TriggerKernelLaunch(..., vector<MemoryAccessItem> reads, writes)
   MemScope::SanitizerOpHandler::ParseAccessList / ParseAccessItem
   [SanitizerOpHandler] Op: %s, stream: %lu, reads: %zu, writes: %zu
   [SanitizerOpHandler] Failed to create read_write set
   ```
3. **但数据源是"算子侧打点"**：`msmemscope.enable_npu_sanitizer()` 的官方注释写得很明确：

   > 使能后，**开发者在自定义算子调用处通过 `mstx.mark("sanitizer-op: ...")` 上报的信息**
   > 将被截获并转换为 kernel launch 事件，送入原生 sanitizer 分析管线。

   即：access 事件不是"自动记录每个 kernel 的读写区间"，而是 **算子（或框架）主动用 MSTX 打点声明
   "我读了哪些区间、写了哪些区间"**，`SanitizerOpHandler` 再把这些声明转成事件。

### 18.2 实测：使能 sanitizer 也没有 access 数据

```
import msmemscope
msmemscope.enable_npu_sanitizer()      # 成功（torch_npu.npu._sanitizer 存在）
```
再跑 `msmemscope --events=alloc,free,access --level=1 ...` → dump 里依然**只有 MALLOC/FREE**，
零 ACCESS 行；工具日志里也没有 `Op: ... reads/writes` 输出。
原因：**当前链路上没有任何算子做 `sanitizer-op` 打点**（vLLM-ascend 的自定义算子、aclnn 调用都没打），
所以采集端没有数据源。

### 18.3 如果 access 可用，能不能拿到写方 kernel 名？

- **能**，但**只对"打了点的算子"有效**：它给出 `Op: <name>, stream: <id>, reads: N, writes: M` 及区间，
  与 `[0x12c1cf4bc200, +73728)` 求交即可点名。
- **对我们这个 case 帮助有限**：写方是**裸地址写**（地址不在任何算子的声明读写集里），
  即使把 access 打开，只要写方自己不打点，就仍然看不到。
- 真正能用到 access 的场景是"验证某算子声明的读写集是否越界/踩到别人"——那需要**逐算子补打点**，
  而我们现在恰恰不知道是哪个算子。

### 18.4 意外发现：`--watch` 支持**地址区间**（更值得试）

`msmemscope --watch=0x12c1cf4bc200,0x12c1cf4ce200` 被正确解析，`config.json` 里：

```json
"watchConfig": {"start": "0x12c1cf4bc200", "end": "0x12c1cf4ce200", "isWatched": true,
                "fullContent": false, "outputId": 4294967295}
```

即 **`--watch=<start>,<end>[,full-content]` 是按地址区间监视内存**（`full-content` 会连内容一起 dump）。
这条路比 access 更贴近我们的需求（"谁改了我这段内存"），但注意开销：

- `--level=1`（kernel 级）+ watch 跑真实服务时，**模型加载到 19% 就被 OOM Killer 杀掉**
  （`msmemscope.bin: Killed`）；
- 已改为 `--level=0`（op 级）+ `--events=alloc,free,launch` + watch 重跑（内存小得多）。

后续若继续追写方，建议顺序：
1. `--level=0 --watch=<tiling 区间>` 看是否产出"该区间被改"的事件与时间点 → 与 op 时间线对齐；
2. 用 `--watch=...,full-content` 抓前后内容做 diff（注意数据量）；
3. 仍不行再上 §17.5 的 C++ `data_ptr` 插桩 / racecheck。

### 18.5 `--watch` 实测结果（补充）

两次真实服务尝试：

| 尝试 | 配置 | 结果 |
|---|---|---|
| 1 | `--level=1 --events=alloc,free,launch --watch=<tiling 区间>` | **模型加载到 19% 时 msmemscope 被 OOM Killer 杀掉**（`msmemscope.bin: Killed`），无 watch 数据 |
| 2 | `--level=0 --events=alloc,free,launch --watch=<tiling 区间>` | 参数被接受、trace 起来后**中途结束**（无 `req1`、无 watch 行）；dump 里只有 OP_LAUNCH/MALLOC/FREE，**零 watch 记录** |

⇒ 结论：`--watch` 的地址区间参数在 CLI/config 层是通的（`isWatched: true`），但在本版本 + 本负载下
**没有产出可用的"区间被写"事件**，且 kernel 级 watch 会直接把内存打爆。**暂不作为可用手段**。

要追写方，目前最靠谱的仍是 **C++ 侧 `data_ptr()` 缓存点插桩**（§17.5 第 1 条）。

---

## 18. ★ 点名成功：写方是 **SFA 算子自己**（aclnnKvQuantSparseFlashAttention）

### 18.1 做法：在 `EXEC_NPU_CMD` 宏里做"裸指针看护"

所有 aclnn 算子都从 `EXEC_NPU_CMD` 下发。在该宏里：

1. 展开时把本次调用**所有 `at::Tensor` 参数**的 `[data_ptr, data_ptr+bytes)` 收集成一个 vector
   （变参模板 `bmt_watch::collect_all(__VA_ARGS__)`，非 tensor 参数自动跳过）；
2. 把这个 vector **捕获进 `acl_call` lambda**（即 TaskQueue 下发线程真正执行的时刻）；
3. 在 lambda 体内用 `bmt_watch::check()` 与 tiling block 区间 `[base, base+73728)` 求交，命中就打印算子名。

tiling block 的 base 由 tiling 头里的 `vllm_ascend::bmt_block_set_base()` 在每次调用时写入
（存储与 `bmt_block_range()` 实现放在 `op_api_common.h` 里，保证所有 TU 都能链接到）。

> 踩坑：最初把实现放在 tiling 头（只有 `torch_binding.cpp` include），而 `torch_binding_meta.cpp` 也用这个宏
> → `.so` 加载时报 `undefined symbol: vllm_ascend::bmt_block_range`，`enable_custom_op()` 失败、所有自定义算子消失
> （表现为 `'_OpNamespace' '_C_ascend' object has no attribute 'moe_gating_top_k'`）。把存储/实现挪到 `op_api_common.h` 后解决。

### 18.2 命中结果

```
[BMT_WATCH] HIT op=aclnnKvQuantSparseFlashAttention ptr=0x12c1cf4bc200 bytes=147456 block=[0x12c1cf4bc200,0x12c1cf4ce200)
```

- 8 个 rank 各命中 **1 次**（`grep -c` = 8）；
- 命中算子是 **`aclnnKvQuantSparseFlashAttention`**（就是 SFA，`_v_up_proj` 的上游生产者）；
- 它的一个张量参数 `ptr` **正好等于我们 tiling block 的基址** `0x12c1cf4bc200`，长度 **147456 B**
  （= 2×64×576×2B，即 `attn_output` 的形状 `(2 tokens, 64 heads, 576)` bf16）；
- 147456 B **完全覆盖** 我们的 73728 B 块。

⇒ **SFA 的输出 buffer 与我们的 tiling block 被分配到了同一段地址**；SFA 写 `attn_output` 时把 tiling 覆盖掉，
我们的 kernel 随后读到垃圾 tiling → 首 token 乱码。

### 18.3 这也修正了 §16.2 的结论（工具盲区）

§16.2 我曾用 msmemscope 得出"tiling 建好之后没有任何分配与它重叠"，据此排除了"分配器重复分配"。
**那个结论是错的**，原因是工具盲区：

> msmemscope（以及 `TorchDispatchMode`）只能看到**走 dispatch / hook 的分配**；
> 而 SFA 的 `attn_output` 是**自定义算子 C++ 实现里的 `at::empty`**（`torch_binding.cpp` 内），
> 既不过 dispatch、也不在 PTA hook 里 → **msmemscope 根本记不到它**。
> 同理 §17.2 的 `TorchDispatchMode` 0 命中也不代表"没有张量覆盖"（它看到的是 Python 层张量）。

教训：**判断"谁踩了某段 device 地址"不能只靠分配器 tracing，必须在"使用者侧"做指针看护**（本次就是靠它一步定案）。

### 18.4 为什么只发生在第一次请求

- 8 rank 各只命中 1 次 → 这种地址重叠是**一次性**的（第一次前向里 SFA 那一次输出分配恰好落在我们块上）；
- 那一次 SFA 写输出覆盖了 tiling，而当时 host 已经把 layer 0~3 的 tiling 写好并入了队
  → 这几次 kernel 读到垃圾 → 头部几层输出 NaN → 经残差流毒化整条请求（§12）；
- 之后 SFA 的输出分配拿到别的地址，tiling 不再被覆盖 → 第二次请求起正常。

### 18.5 修复为什么有效（现在闭环了）

| 方案 | 为什么能躲开 |
|---|---|
| A：`aclrtMalloc` 常驻（10/10 轮） | tiling 在 **PyTorch 池之外**，`at::empty` 永远分配不到这段地址 |
| B：每次调用 `at::empty` + 流内 `copy_`（3/3 轮） | 每次地址都不同、且写入与 kernel 在同一 stream 顺序执行 |
| 不做修复，改 `TASK_QUEUE_ENABLE=0` | 只是把 host 领先量压到 0，让"覆盖发生在 kernel 读之前"的概率归零（workaround） |

### 18.6 结论

> **写方 = `aclnnKvQuantSparseFlashAttention`（SFA）的输出张量 `attn_output`。**
> 它的设备内存与 `batch_matmul_transpose` 的 tiling 常驻 buffer **被分配到了同一地址**
> （`0x12c1cf4bc200`，147456 B 覆盖 73728 B），SFA 写输出时把 tiling 覆盖，
> 导致 `_v_up_proj` 的 kernel 读到垃圾 tiling，首请求输出乱码。

至此"谁覆盖了 tiling"的链路完整闭环：**地址重复分配（double assignment），写方是 SFA 的输出**。

---

## 19. ★★ 独占容器复测：写方点名到 `torch.cat` 的 query buffer，且发现 expandable_segments 这个放大器

> 背景：前几轮实验期间有另一个窗口并发使用同一容器（用户已停掉）。本轮在**独占**条件下重测。

### 19.1 增强版看护（带时序，能判定"是否重复分配"）

在 `EXEC_NPU_CMD` 里给每次 aclnn 下发递增 `op_seq`、每次 tiling 写入递增 `tiling_seq`，命中时一并打印。
（`tiling_seq >= 1` 且命中 ⇒ 我们的 block 已存在仍被撞地址 ⇒ 真·重复分配。）

```
[BMT_WATCH] HIT op=aclnnKvQuantSparseFlashAttention arg#0 ptr=0x12c1cf4bc200 bytes=147456
           ndim=3 d0=2 d1=64 dtype=15(bf16) op_seq=762 tiling_seq=4 block=[0x12c1cf4bc200,0x12c1cf4ce200)
```

- 8 rank 各 1 次，`tiling_seq=4` ⇒ **tiling block 早已存在**（已写过 4 次）→ 确认是**地址重复分配**；
- `arg#0` 是 SFA 的 **`query`**（输入，不是输出），形状 `(2,64,576)` bf16 = 147456 B，正好覆盖我们 73728 B 的块；
- 对照 SFA 适配器 `kv_quant_sparse_flash_attention_torch_adpt.h:135` 的参数表，`query` 是第 0 个参数。

### 19.2 追到 query 的生产者：`torch.cat`

`vllm_ascend/device/device_op.py:733`：

```python
query = torch.cat([ql_nope, q_pe], dim=-1).contiguous()      # (2, 64, 512+64) bf16 = 147456 B ✓
```

⇒ **写方 = `torch.cat([ql_nope, q_pe])` 的输出 buffer**（SFA 的 query）。
它的设备内存被分配到了我们 tiling block 的地址上；`cat` 一写，就把 tiling 覆盖了。

### 19.3 放大器：`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（vllm-ascend 默认开）

`vllm_ascend/platform.py:772-789`：

```python
# Set "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True" by default to optimize NPU memory management.
if model_config and not model_config.enable_sleep_mode:
    npu_alloc_configs = os.getenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    if "expandable_segments" not in npu_alloc_configs and ...:
        npu_alloc_configs += ",expandable_segments:True"
    os.environ["PYTORCH_NPU_ALLOC_CONF"] = npu_alloc_configs
```

**所以 shell 里 `env | grep` 看不到它，min6"去掉 export PYTORCH_NPU_ALLOC_CONF"也照样复现**——平台层又给加回来了。

**实验（buggy tiling + `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False`）**：

| 项 | 结果 |
|---|---|
| 地址重叠 HIT | **0 次**（SFA/query 不再撞我们 block） |
| req1 | 仍然乱码（`' timings prob over over prob prob prob prob prob prob'`） |
| 判定 | **expandable_segments 是这次地址碰撞的放大器，但不是唯一机制** |

⇒ 关掉它只是"换了一种乱码"：说明还存在**第二个**把 tiling block 撞掉的租户，
而且那个租户只在 **aten 层**出现（不经过任何 aclnn 算子，所以本次 C++ 看护看不到）。

### 19.4 更新后的完整因果链

```
vllm-ascend 默认开 expandable_segments:True（platform.py）
        │
        ├─ 第一次前向里 allocator 扩段/重映射
        │        │
        │        └─ 把我们常驻的 73728B tiling block 的地址，又分给了别的 tensor
        │              （本轮抓到的是 torch.cat 产出的 SFA query，147456B；关掉 expandable 后换成另一个 aten 租户）
        │
        └─ 那个 tensor 一写 → tiling 被覆盖 → _v_up_proj 的 kernel 读到垃圾 tiling
                 → 头部几层输出 NaN → 经残差流毒化整条首请求 → 首 token 乱码
                 → 第二次请求：池已稳定、tiling 每次重写不再被撞 → 正常
```

### 19.5 三条规避路径的定位（现在全部有了解释）

| 手段 | 有效性 | 机理 |
|---|---|---|
| **tiling 放池外 `aclrtMalloc`**（方案 A） | ✅ 10/10 轮 | 不在可扩展段池里，`at::empty` 永远分不到这段地址 |
| **每次调用 `at::empty` + 流内 `copy_`**（方案 B） | ✅ 3/3 轮 | 每次地址不同、且写入与 kernel 同 stream 顺序 |
| `TASK_QUEUE_ENABLE=0` | ✅（workaround） | host 领先量压到 0，覆盖落在 kernel 读之后的概率归零 |
| `expandable_segments:False` | ❌ **不修** | 只消掉本轮这个租户，还有别的租户会撞 |
| 换 aclnn 算子（PR 14269） | ✅ | 不需要这块常驻 buffer，tiling 由 executor 托管 |

### 19.6 结论

> 写方本轮点名到：**`torch.cat([ql_nope, q_pe])` 产生的 SFA `query` buffer（147456 B）**，
> 它与 `batch_matmul_transpose` 的 tiling 常驻 buffer **被分配到了同一地址**（`0x12c1cf4bc200`），
> 在 `tiling_seq=4` 时（我们的块已存在）发生，属**地址重复分配**；
> 放大器是 vllm-ascend 默认开启的 `expandable_segments:True`，但关掉它只是换成另一个 aten 租户撞同一块地址。
> 因此**根治手段是把 tiling 移出该内存池**（方案 A / B），而不是调 allocator 参数。

---

## 20. 为什么"只覆盖 4 次、之后就不覆盖了"？（逐调用 query 地址实测）

把 `device_op.py` 里 `query = torch.cat([ql_nope, q_pe], dim=-1).contiguous()` 之后的前 14 次调用地址全打出来
（同一 rank，tiling base = `0x12c1cf4bc200`）：

```
call#1  query=0x12c1cf4bc200  bytes=147456   ← 撞上我们的 tiling block 基址
call#2  query=0x12c1cf497e00
call#3  query=0x12c1cf4ee600
call#4  query=0x12c1cf4ce400
call#5  query=0x12c1cf497e00
call#6  query=0x12c1cf4ce400
call#7  query=0x12c1cf497e00
call#8  query=0x12c1cf4ce400
...
call#14 query=0x12c1cf4ce400
```

**只有第 1 次 `torch.cat` 落在我们基址上；从第 2 次起，query 在两块精确大小的块
（`0x12c1cf497e00` / `0x12c1cf4ce400`）之间 ping-pong，再也没碰过 `0x12c1cf4bc200`。**

### 20.1 为什么只撞一次（分配器视角）

- 首请求开始时（profile run 刚结束、它用的大 buffer 刚被释放），分配器手上是**大块连续空闲**；
- 第一次 147456 B 申请触发"切分大空闲块"，**切点正好落在我们的 tiling 基址**（说明这块区域在分配器账本里当时是"空闲"的 —— 这本身是 expandable_segments 重映射后的账本不一致）；
- 这次切分之后，那块区域被合并回更大的空闲块，**不再属于 147456 B 这个 size class**；
  而 cat 之后固定复用两块"精确大小"的块（ping-pong），所以我们的基址**再也不会被分配**。

### 20.2 为什么坏的是前 4 层，而不是整条请求的所有层

- tiling 是 **host 同步 `aclrtMemcpy`** 写进去的，**不参与 stream 排序**；
- layer 0 那次 cat 的写是**设备侧 kernel**，落地比 host 慢；
- 因此：凡是"我们的 tiling 写"早于"cat 那次设备写"落地的调用 → tiling 被覆盖（host 大约领先 4 层）；
  之后的 tiling 写都发生在 cat 写之后 → 完好；
- 前 4 层（layer 0~3）的垃圾输出经残差流毒化后面所有层 → 整条首请求全废（§12 的审计正好是 call#0~#3 被踩、#4 起干净，与"host 领先 4 层"完全吻合）。

### 20.3 一句话回答

> 因为**只有第一次 `torch.cat` 的那次分配**把 147456 B 的块切到了我们的基址上（之后分配器改用两块精确大小的块，再没碰过这里）；
> 而"坏 4 层"是因为 tiling 用 host 同步 memcpy 写、和 cat 的设备写没有顺序关系，
> 只有 host 领先的那 4 层的 tiling 写被随后的 cat 写覆盖，后面层的 tiling 写都在 cat 写之后 → 完好。

---

# 21. 总纲：tiling 的 device 内存是怎么被覆盖的（一页看懂）

## 21.1 一句话

> `batch_matmul_transpose` 把 tiling 放进一块**进程常驻、从 PyTorch 设备内存池申请**的 72 KB buffer 里，
> 用**host 同步 `aclrtMemcpy`** 写入，再把裸指针交给**稍后**执行的 kernel；
> 而分配器（在 `expandable_segments:True` 下）把这块地址**又分配给了另一个活着的 tensor**（本轮是 `torch.cat` 产出的 SFA `query`），
> 对方的写覆盖了 tiling → kernel 读到垃圾 tiling → 首请求乱码。

## 21.2 覆盖是怎么发生的（时序）

```
host 线程                                  设备（compute stream）
─────────────────────────────────────────────────────────────────────────
layer i-4: 写 tiling(call#i-4)  ──┐
           入队 kernel#i-4        │   （host 领先设备约 4 层）
layer i-3: 写 tiling(call#i-3)  ──┤
layer i-2: ...                    │
layer i-1: ...                    │
                                  │   cat(query) 的 kernel 落地，
                                  ├─► 写 0x12c1cf4bc200（== 我们的 tiling 块）
                                  │   → 把先前写好的 tiling 覆盖掉
                                  │
                                  └─► kernel#i-4 执行，读 tiling → 垃圾
```

三个必要条件（缺一不可）：

1. **tiling 写在 host、且是同步 memcpy** → 不参与 stream 排序，无法与设备侧的写建立顺序；
2. **kernel 延迟执行**（`TASK_QUEUE_ENABLE=1` 的异步下发）→ host 领先设备若干层，形成"写→读"窗口；
3. **同一段地址被两个活着的 tensor 共享**（分配器 double assignment）→ 有人在窗口里写它。

## 21.3 被什么覆盖（实测点名）

```
[BMT_WATCH] HIT op=aclnnKvQuantSparseFlashAttention arg#0 ptr=0x12c1cf4bc200
           bytes=147456 ndim=3 d0=2 d1=64 dtype=15(bf16) op_seq=762 tiling_seq=4
```

- `arg#0` = SFA 的输入 `query`；对照 `device_op.py:733`：`query = torch.cat([ql_nope, q_pe], dim=-1).contiguous()`
- 形状 `(2, 64, 576)` bf16 = **147456 B**，完全覆盖我们 **73728 B** 的块；
- `tiling_seq=4` ⇒ 覆盖发生时我们的块**已经存在**（不是"先释放后复用"）⇒ 真·**地址重复分配**；
- 8 个 rank 各命中 1 次。

## 21.4 为什么会被覆盖（根因）

分配器的账本把**我们这块已分配的常驻区域当成了空闲**：

- vllm-ascend 默认 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（`platform.py:772-789`）；
- 可扩展段会**扩段 / 重映射 / 合并空闲块**；首请求开始时（profile run 刚结束、大 buffer 刚释放）正好发生一次切分，
- 这次切分的**起点恰好落在我们的 tiling 基址**（`0x12c1cf4bc200`）→ 147456 B 的 `query` 就压在了我们 72 KB 上。

## 21.5 为什么只覆盖 1 次（逐调用地址实测）

```
call#1  query=0x12c1cf4bc200   ← 撞我们基址
call#2  query=0x12c1cf497e00
call#3  query=0x12c1cf4ee600
call#4  query=0x12c1cf4ce400
call#5..14 在 0x12c1cf497e00 / 0x12c1cf4ce400 之间 ping-pong
```

- 只有**第一次** 147456 B 申请切到了我们基址（当时手上是大块连续空闲）；
- 切完之后，那块区域被合并回更大的空闲块，**不再属于 147456 B 这个 size class**；
  cat 之后固定复用两块精确大小的块（ping-pong）→ 我们基址**再也不会被分配**。

## 21.6 为什么"坏 4 层"而不是"坏 1 层"

- 覆盖是**设备侧**写，落地晚；tiling 是 **host 同步**写，落地早；
- host 当时领先设备约 **4 层** → 只有 call#0~#3 的 tiling 写早于那次设备写 → 被覆盖；
- call#4 起的 tiling 写都在那次设备写之后 → 完好；
- 但 layer 0~3 的垃圾输出经残差流毒化后面所有层 → **整条首请求全废**（审计实测正是 call#0~#3 坏、#4 起好，§12）。

## 21.7 与 expandable_segments 的关系

| 关系 | 说明 |
|---|---|
| 谁开的 | **vllm-ascend 平台层默认开**（`platform.py:777`）；shell `env` 里看不到，所以 min6"去掉 export"仍复现 |
| 作用 | **放大器 / 诱因**：扩段与重映射会让"已分配的常驻块"在账本里变成"空闲"，从而被二次分配 |
| 关掉它 | 实测 **0 次地址重叠**（本轮那个 cat/query 不再撞） |
| 但 | **首请求仍然乱码**（换了一种乱码）⇒ 它不是唯一机制 |

## 21.8 关了 expandable_segments 为什么还是乱码

因为根因是"**池内常驻 buffer 的账本不可靠**"，expandable_segments 只是让它更容易发生的一种路径。
关掉后，**换成了另一个租户**来撞同一块地址 —— 而且那个租户只走 **aten 层**（不经过任何 aclnn 算子），
所以我这轮在 `EXEC_NPU_CMD` 里做的看护看不到它（工具边界，不是没发生）。

**结论：调 allocator 参数治不了，必须把 buffer 移出池。**

## 21.9 最小化修复（两种，都是 1 处、41 行）

```diff
- static auto global_tiling_data = at::empty({tilingSize * MAX_CAPTURE_NUM}, ...device(...));
+ static void *global_tiling_gm = nullptr;
+ if (global_tiling_gm == nullptr) {
+     aclError ret = aclrtMalloc(&global_tiling_gm, (size_t)tilingSize * MAX_CAPTURE_NUM, ACL_MEM_MALLOC_HUGE_FIRST);
+     TORCH_CHECK(ret == ACL_ERROR_NONE, ...);
+ }
+ uint8_t *tiling_base = static_cast<uint8_t *>(global_tiling_gm);
  ...
- aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + tilingSize*batchIdx, ...);
+ aclError cpret = aclrtMemcpy(tiling_base + tilingSize*batchIdx, ...);
+ TORCH_CHECK(cpret == ACL_ERROR_NONE, ...);
```

- **方案 A（推荐，最小）**：`aclrtMalloc` 常驻 —— **10/10 轮**冷启动通过（`fix_tiling_malloc.patch`）；
- **方案 B（不想用裸分配）**：每次调用 `at::empty` + 流内 `copy_` —— **3/3 轮**通过（`fix_tiling_percall.patch`）；
- **不要**用 `expandable_segments:False` 或 `TASK_QUEUE_ENABLE=0` 当修复（前者实测不修，后者只是压窗口）；
- **顺带**：`csrc/mla_preprocess/op_host/mla_preprocess.h:725` 是同款反模式（`static at::empty` + host memcpy），建议一并改；
- **彻底**：做成 aclnn 算子（tiling 由 executor 托管），如 `mla_preprocess` 的 op_api 路线。

## 21.10 证据索引

| 结论 | 证据 |
|---|---|
| 覆盖者是 SFA query | `serve_watch5.log`（`BMT_WATCH` 命中，arg#0 / 147456 / tiling_seq=4） |
| 只撞 1 次 | `qwatch.log`（前 14 次 query 地址） |
| 坏 4 层 | `bmt_probe.log` / §12 审计（call#0~#3 坏、#4 起好） |
| expandable_segments 是放大器 | `serve_noexpand.log`（0 命中，但仍乱码） |
| 修复有效 | `fix_tiling_malloc.patch`（10/10）、`fix_tiling_percall.patch`（3/3） |

---

## 22. 澄清："把 buffer 移出池"到底移出的是什么池？

### 22.1 这里的"池"= **host 侧的 PyTorch/NPU 缓存分配器（NPUCachingAllocator）**，不是 device 显存本身

```
torch.empty / at::empty / torch.cat ──► PyTorch NPU 缓存分配器（"池"）
                                          ├─ 把 HBM 划成 segment(2MB/20MB…) + block 记账
                                          ├─ free list：释放的块留给后续申请复用
                                          ├─ expandable_segments：segment 的 VA 可扩/重映射
                                          ├─ empty_cache() / 统计 memory_allocated|reserved
                                          └─ 底层再向 CANN 要大段 HBM
aclrtMalloc(...) ───────────────────────► CANN runtime / driver ──► device HBM（裸）
```

- `at::empty` 是**池的客户**：拿到的地址来自池的 free list，释放后回到池里，可被别人复用；
- `aclrtMalloc` **绕过池**：直接向 CANN 要一段 HBM，**不进任何 segment / free list**。

所以"移出池"= **移出 PyTorch 缓存分配器的管辖**；
**它仍然是 device 显存（HBM）**，只是不归那个池记账、复用、重映射。

### 22.2 实测（同一容器，几秒钟）

```python
t = torch.empty(73728, dtype=torch.uint8, device="npu:0")
#   allocated +74240   （块按 512B 对齐到 74240）
#   reserved  +2097152 （为了 72KB 的请求，池直接开了一个 2MB segment）
ptr = aclrtMalloc(73728, 0)
#   allocated +0, reserved +0   ← 池的账本完全没动
```

### 22.3 为什么这样就从结构上"踩不到"

- 覆盖方（`torch.cat` 的 query）也是**池的客户**，它只能拿到"池认为空闲"的地址；
- 我们的块一旦不在池里，池**永远不可能**把这个地址再发出去 → 从机制上不可能撞；
- 原来的 `static at::empty` 是**池内常驻块**：池的账本一旦失真（expandable 重映射 / empty_cache / 切分），
  它就会把这块当成空闲再发出去 → 才会被 `torch.cat` 撞上。

### 22.4 代价与边界（为什么只适合这种"小 + 一次性 + 进程常驻"的表）

| 项 | 影响 |
|---|---|
| 不可复用 | `aclrtMalloc` 是真调 driver，比池慢；**热路径临时 buffer 绝对不要这么改** |
| 账本不可见 | 不进 `memory_allocated/reserved`，也不进 vLLM 的 `gpu_memory_utilization` 账本 → 大块会算错 KV cache 预留（本处仅 72KB，可忽略） |
| 需自己释放 | 用 `aclrtFree`；本处是进程常驻表，不释放，随进程退出回收 |
| 不能当 pooled tensor 用 | 补丁里只是 `at::from_blob(ptr, size, at::kByte)` 造一个 **CPU 描述符**（无 deleter、不认领 device），仅用于取 `data_ptr()` 交给 kernel；PyTorch 不会把它当池内内存管理 |

### 22.5 另一种规避（方案 B）：仍留在池里，但不"常驻"

`at::empty` **每次调用现申请** + 流内 `copy_`（写入与 kernel 同 stream 顺序）：
短命、地址每次不同 → 即使某次地址被复用，也不会出现"我们长期占着一个池认为是空闲的块"这种情况。
代价是每次多一次小分配 + 一次异步 H2D（72B 级，可忽略）。

---

## 23. ★ 为什么"我们 at::empty 的块会出现在 free list 里"——逐调用快照实锤

### 23.1 逐调用 `memory_snapshot()`（buggy tiling，同一 rank）

```
call#1  block@0x12c1cf4bc200  size=147968  requested=147456  state='inactive'          ← 别人的（cat query）已释放
call#2  block@0x12c1cf4bc200  size=74240   requested=73728   state='active_allocated'  ← 我们的
call#3..6 同 call#2（active_allocated, 74240/73728）
```

### 23.2 地址的来源：我们的块是"从 profile run 的 cat buffer 里切出来的"

```
profile run, layer 0:
  torch.cat([ql_nope, q_pe]) 申请 147456 B → 分配到 0x12c1cf4bc200
  用完释放 → 该块 state 变 inactive（147968/147456）
  紧接着 _v_up_proj 里 static at::empty(73728) → 分配器【切分】这块空闲块：
        0x12c1cf4bc200 + 74240  归我们（73728，块 74240）
        0x12c1cf4bc200 + 74240 ~ 147456  剩下 73216 B 仍是空闲
```

**关键数字**：`74240 + 73216 = 147456` —— 正好等于 `torch.cat` 的 query 大小。

### 23.3 于是"覆盖"只需要一次合并

第一次请求的 layer 0 又要 147456 B。此时：

- 单看剩余空闲块只有 **73216**，不够；
- 但把 **我们的 74240（本应 active）+ 紧邻的 73216 合并** = **147456**，刚好够，且**起点正是我们的基址**；

→ 分配器做了这次合并（把我们这块当成可合并的空闲），`torch.cat` 就拿到了 `0x12c1cf4bc200` 起 147456 B —— 与我们 72 KB 完全重叠。
这与 §19 抓到的 `HIT ... bytes=147456 ptr=0x12c1cf4bc200` **尺寸与地址完全吻合**。

**为什么账本会允许合并**：`expandable_segments:True` 下 segment 的扩段/重映射会重建 segment 内的空闲块视图，
长生命周期的块在这种重建里容易被漏记（这正是 PyTorch 对 expandable_segments + 长生命周期/多流分配提示的风险）。

### 23.4 为什么只发生一次

合并/切分是一次性事件：那次 147456 B 被 cat 拿走、用完释放后又变回一块 147456 的空闲块；
而随后 cat 的申请被**两块精确大小的块**（`0x12c1cf497e00` / `0x12c1cf4ce400`）满足（§21.5 实测 ping-pong），
我们基址这块再没被选中 → **只覆盖 1 次**。

### 23.5 结论（回答"为什么会进 free list"）

> 我们的块并不是"被 free 掉了"，而是**和它紧邻的空闲块被合并**了 —— 分配器在做 147456 B 的申请时，
> 把"我们的 74240（active）+ 后面的 73216（free）"合并成 147456 交给了 `torch.cat`。
> 之所以能合并，是因为 expandable_segments 下 segment 的空闲块视图重建时漏掉了我们这块的 active 状态。
> 这也是为什么**只要我们还待在这个池里，就永远有被合并/切分的风险**；
> 而 `aclrtMalloc`（池外）或每次现申请（不常驻）都能从结构上消除这个风险。

---

## 24. ★ 更正 §23：不是"分配器合并了 active 块"，是 **use-after-free（陈旧指针）**

### 24.1 先撤回一个错误推断

§23 我写过"分配器把我们 74240（active）+ 73216（free）合并成 147456 交给了 `torch.cat`"。
**这个推断是错的**，理由（用户指出 + 数据支持）：

1. 正确的缓存分配器**不会**把 `active_allocated` 的块再分给别人——真这样就是分配器 bug；
2. 逐调用快照显示：我们的块从 call#2 起一直是 `active_allocated`（74240/73728），**从来没有变成 free/inactive**；
3. 所以不存在"我们的块被合并/二次分配"。

### 24.2 真实机制：地址是"正常复用"来的，但旧使用者还握着指针

```
① layer0: torch.cat([ql_nope,q_pe]) 申请 147456 → 落在 0x12c1cf4bc200
② 同一个 layer: SFA 的 EXEC_NPU_CMD 用 query.data_ptr() 建 aclTensor 描述符并入队（延迟执行）
③ SFA 调用返回 → Python 释放 query → 该 147456 块变 inactive（快照 call#1 实测：inactive / 147456）
④ _v_up_proj 的 static at::empty(73728) → 分配器【正常切分】这块刚释放的块：
      0x12c1cf4bc200 起 74240 归我们（active），剩 73216 空闲
⑤ host 继续跑：写 tiling(call#0..#3) → 入队 kernel(call#0..#3)
⑥ 【队列消费线程】才执行 ② 里那笔延迟任务：它用的是 **陈旧指针 query = 0x12c1cf4bc200**
      → 现在这块已经是我们的 tiling
```

第 ⑥ 步是**实锤**（§19 的 C++ 看护）：

```
[BMT_WATCH] HIT op=aclnnKvQuantSparseFlashAttention arg#0 ptr=0x12c1cf4bc200 bytes=147456
           op_seq=762 tiling_seq=4
```

`tiling_seq=4` ⇒ 命中发生时我们的 tiling 已经写过 4 次（块早已存在）；
而 `query` 张量在第 ③ 步就已经被 Python 释放 ⇒ **这是典型的 use-after-free：延迟执行的任务拿着已释放张量的裸指针**。

### 24.3 这解释了全部现象

| 现象 | 解释 |
|---|---|
| 为什么地址会重合 | 我们的 static **正常复用**了同一层刚释放的 `query` 块（不是分配器 bug） |
| 为什么只发生 1 次 | 只有"我们 static 创建的那一刻"会复用到一个**刚刚被释放、且其使用者还持有陈旧指针**的块；此后我们的块是稳定 active，别人释放不到这里 |
| 为什么坏 4 层 | 延迟任务执行时 host 已跑完 4 层（领先 4 层）→ 这 4 层的 tiling 写都早于那次陈旧指针访问 |
| 为什么 expandable_segments 关掉后"不撞了" | 关掉后**分配布局变了**，我们的 static 不再落在那个刚释放的 query 块上 → 陈旧指针指不到我们（不是"合并"消失） |
| 为什么关掉后仍乱码 | 陈旧指针这类问题还在，只是这次命中的是另一个地址/另一个租户 |
| 为什么把 tiling 移出池就能修 | 我们的块不再复用"刚释放的别人块" → 陈旧指针永远指不到我们 |

### 24.4 这也说明 vllm-ascend 侧存在一个**系统性问题**

`EXEC_NPU_CMD` 把 `data_ptr()` 建成 aclTensor 描述符放进**延迟执行的任务**里，
但**不持有输入张量的生命周期**。只要某个输入是短命临时张量（如 `query = torch.cat(...)`），
它就可能在这个任务真正执行前被释放 → 任务读写已释放/已复用内存。
本次 `batch_matmul_transpose` 的 tiling 只是**恰好成了这块被复用的内存的"受害者"**。

> 这与本算子自己原来的 bug 是**同一类**（裸指针跨过对象生命周期），区别是：
> 我们的 bug 在**读侧**（读早于写），vllm-ascend 这个是**延迟任务拿着已释放张量的指针**。

### 24.5 仍未闭合的一点（诚实说明）

本次看护只判断"地址是否落在我们块内"，**没有区分读/写**。
`query` 是 `const at::Tensor&` 输入（`kv_quant_sparse_flash_attention_torch_adpt.h:25`），
所以"SFA 是否真的**写**了这块"尚未证明；也可能是别的延迟任务（另一个算子的陈旧指针）写进来的。
要彻底闭合，需要把看护扩展到"**只对 aclnn 的输出参数**做重叠检查"（输出 = 写方）。

---

## 25. 逐步确认：TASK_QUEUE 两线程 + "tiling 已写过 4 次"是什么意思

### 25.1 你的理解基本正确，三处细节补精确

| 你的说法 | 精确表述 |
|---|---|
| 主线程 `query.data_ptr()` 建 aclTensor 描述符入队后就把指针释放了 | ✅ 方向对。`EXEC_NPU_CMD` 里 `ConvertType(tensor)` 用 `data_ptr()` 造 **aclTensor 描述符**，lambda 只捕获**描述符**，**不持有 `at::Tensor`**；`query` 是 `execute_kv_quant_sparse_flash_attention` 的**局部变量**，函数返回时被 Python 释放（时间上紧接入队） |
| 队列线程执行到的时候，这个指针已经分配给 tiling 了 | ✅ 对。tiling 的 static `at::empty(73728)` 正好**切分**了 query 释放出来的那块 147456 B，起点相同 |
| tiling 已写过 4 次 | ✅ 对，但要分清"写"和"读"两件事（见 25.2） |

### 25.2 "4 次"到底指什么

`tiling_seq` 是**每次 `batch_matmul_transpose` 调用 +1**（每次调用都会写一次自己的 tiling）。所以：

- `tiling_seq=4` = **队列线程执行那笔陈旧任务时，主线程已经跑完 4 层**（首请求 prefill 的 layer 0~3）；
- 也就是说：**host 领先设备约 4 层**（这个 4 不是常数，取决于队列深度/时序；本次实测就是 4，之前的审计也正好是 call#0~#3 坏、#4 起好）。

⚠️ 一个容易误解的点：prefill 各层 **m 都等于 2**（dsa_cp 把 14 token 按 8 卡切 → 每卡 2 个），
tiling 槽位 = `m-1 = 1` 是**同一个槽**，内容也相同。所以严格说不是"4 份不同的 tiling 并存"，
而是**同一个槽被重写了 4 次**（第 4 次写入被随后那次陈旧访问覆盖）。

### 25.3 为什么"坏 4 层、第 5 层起正常"

```
host 侧（立即生效，host 同步 aclrtMemcpy）        设备侧（延迟执行）
写 tiling#1 (layer0) ┐
写 tiling#2 (layer1) │
写 tiling#3 (layer2) │   ← 队列线程在这里执行了 layer0 的 SFA 陈旧任务
写 tiling#4 (layer3) ┘      （它访问 0x12c1cf4bc200 → 覆盖了这 4 次写入的内容）
写 tiling#5 (layer4)      → 内容恢复
...
                            kernel(layer0..3) 执行 → 读到被覆盖的 tiling → 垃圾
                            kernel(layer4..)  执行 → 读到 tiling#5+ → 正常
```

- tiling 写是 **host 同步 memcpy**（立即落地，不等设备）；
- kernel 读是 **设备侧延迟执行**；
- 那次覆盖发生在"第 4 次写之后、第 5 次写之前" → 所以只有 **layer 0~3** 的 kernel 读到垃圾；
- 而 layer 0~3 的垃圾输出经残差流毒化整条请求 → 首请求全废（不是 78 层都错）。

### 25.4 一句话确认

> 是的：SFA 入队时只把 `query` 的**地址**写进了描述符，随后 `query` 被释放、那块内存被我们的 tiling 复用；
> 队列线程真正执行时拿到的是**旧地址**，而此时 host 已经把 **4 层**的 tiling 写进去了，
> 于是那 4 层的 tiling 被这次陈旧访问覆盖 → 这 4 层的 kernel 读到垃圾 → 首请求乱码；第 5 层起写入在其后，恢复正常。

---

## 26. 这是不是"所有开 TASK_QUEUE 的 aclnn 算子"的普遍隐患？

### 26.1 原理上：是。这是 torch_npu 的设计使然

`EXEC_NPU_CMD` 只把 `data_ptr()` 变成 aclTensor 描述符放进队列任务，**不持有 `at::Tensor`**（§4.1、§25.1）。
所以任何 aclnn 算子，只要输入是"**调用后立即被释放的临时张量**"（`torch.cat(...)`、`.contiguous()`、`.view()` 的中间量等），
理论上都可能在这个任务真正执行时读到**已被回收、甚至已被别人复用**的内存。

### 26.2 但实际绝大多数情况是安全的 —— 因为"同队列 FIFO + 同流复用"这层保护

```
host 顺序:  [SFA 任务(用 query)] → [后续 op 任务(用复用 query 那块内存的新 tensor)]
队列/设备:  同一 FIFO 队列，顺序一致
⇒ 设备上"旧读"一定在"新写"之前完成 → 读到的是旧数据，不是新 tensor 的数据 → 安全
```

这就是经典的"**同 stream 复用安全**"论证：PyTorch 缓存分配器把释放的块再分配出去时，
只要**新使用者的写也是通过同一条队列/stream 提交的**，设备顺序就保证了正确性。
所以 `TASK_QUEUE_ENABLE=1` 本身**不会**普遍破坏 aclnn 算子的正确性 —— 否则所有模型都会崩。

### 26.3 真正打破保护的是"**有一个不走这条队列的写**"

| 情形 | 为什么会破坏排序 |
|---|---|
| **host 同步 `aclrtMemcpy` / `aclrtMemset` 写设备内存** | 立即落地，不参与 stream 排序（**本算子的 tiling 写就是这种**） |
| 其它 stream 上的写（HCCL、comm stream、独立 stream 的 kernel） | 与计算流没有事件依赖时无序 |
| 绕过队列的 kernel 直发（`kernel<<<>>>` 不经 OpCommand） | 提交顺序不受队列约束 |

**所以这个 bug 的触发条件是三件套**（缺一不可，与实验完全吻合）：

1. `TASK_QUEUE_ENABLE != 0`（延迟执行 + host 领先设备）；
2. 有 aclnn 算子的输入是**短命临时张量**（`query = torch.cat(...)`）；
3. 有**不走队列的写**落到那块被复用的内存上（我们的 host 同步 tiling memcpy，或另一个 stream 的写）。

### 26.4 工程上怎么防（按优先级）

1. **不要在算子/适配器里用 host 同步 memcpy 写设备内存**（tiling、常量、参数表都一样）。
   改用：① 作为 kernel 参数直接传；② 流内 `tensor.copy_(host)`（异步、同 stream）；③ `aclrtMemcpyAsync(..., stream)`。
2. **常驻设备 buffer 不要留在 PyTorch 池里**（`aclrtMalloc` 或每次现申请），避免"复用别人刚释放的块"。
3. **让短命输入活到算子返回之后**：Python 侧别在调用后立刻丢弃（`query` 这种临时量最容易踩）；
   在 adapter 里捕获 `at::Tensor` 看似能保活，但**实测会在入队路径析构导致死锁**（§5.6），不要用。
4. **上游根治（建议给 torch_npu 提 issue）**：`EXEC_NPU_CMD` 应该在任务里**持有输入张量的引用**
   （或对输入调用 `recordStream` / 延迟释放），而不是只保存 `data_ptr()`。
   这样"描述符陈旧指针"这一类问题会从根上消失。

### 26.5 如何审计自家代码里有没有同类隐患（可复用本次工具）

对每个 aclnn 算子调用：

1. 入队时记录每个参数张量的 `(ptr, size, dtype, shape)`；
2. 在 lambda（真正执行时刻）里，用 `torch.npu.memory_snapshot()` 的块表判断：
   **这个 ptr 现在是否落在一个"属于别人"的块里**（块起始地址/requested_size 与入队时记录的不一致 → 可疑）；
3. 命中就打印算子名 + 参数序号 + 栈。

本次的 `BMT_WATCH`（§19）就是这个思路的简化版（只针对 tiling 块），把它推广到"所有块"即可做全量审计。

### 26.6 一句话

> **是的，这是 aclnn 在 TASK_QUEUE 下的普遍隐患**（描述符只带地址、不持有张量），
> 但因为"同队列 FIFO + 同 stream 复用"的保护，**只有再叠加一个"不走队列的写"才会真的出错**；
> 本算子恰好用 host 同步 memcpy 写 tiling，正好提供了这个"不守规矩的写"，所以成了受害者。

---

## 27. 官方"传裸指针、不延长生命周期、内存由池保障"——这句话的边界在哪

### 27.1 它承诺的是"**同流/同队列顺序内**的内存有效性"，不是"对象死了内存永远归你"

官方那句（张量类型 → 传递裸指针 → 不延长 tensor 生命周期 → **内存由 NPU 内存池保障**）隐含一个前提：

> **所有对该内存的读写，都通过同一条 TaskQueue / stream 按 host 顺序提交。**

这就是 stream-ordered allocator 的标准契约：对象（`at::Tensor`）可以死，
但**池不会把这块内存以"违反 stream 顺序"的方式交给别人**——
新使用者的写是排在旧使用者的读**之后**提交的，设备按序执行 ⇒ 读到的是旧数据，不会读脏。

### 27.2 本 case 恰恰打破了这个前提（方向是"写脏"，不是"读脏"）

```
host:  cat 的输出 kernel 【入队】（设备稍后执行）
host:  query 释放 → 我们的 static at::empty(73728) 切分这块 → 我们 host 写 tiling（立即落地！）
host:  入队我们的 kernel
device: cat 的 kernel 这时才执行 → 写它自己的输出缓冲（== 我们刚写好的 tiling 块）→ 覆盖！
device: 我们的 kernel 执行 → 读到被覆盖的 tiling → 垃圾
```

- `torch.cat` 的输出缓冲被我们复用（正常复用），但**它的写是设备侧延迟执行**；
- 我们的 tiling 写是 **host 同步 memcpy**，立即落地，**不在 stream 顺序里**；
- 于是"设备的写"落在"我们的 host 写"之后 → 把 tiling 覆盖。

这解释了全部现象，且**不需要任何分配器 bug**：

| 现象 | 解释 |
|---|---|
| 为什么"外来内容"是别人的数据 | 那是 cat 输出（query）的数据 |
| 为什么只发生一次 | 只有第一次 cat 的输出落在我们复用的那块地址上（§20.2） |
| 为什么坏 4 层 | host 领先 4 层：这 4 次的 tiling 写都早于 cat 的 kernel 落地 |
| 为什么 `torch.npu.synchronize()` 插在算子前能修 | 把 cat 的 kernel 落地"压"到我们写 tiling 之前（历史实验 S1a） |
| 为什么"每次现申请 + 流内 copy_"能修 | copy 是**流内**写，排在 cat 的 kernel 之后 → 设备顺序正确（方案 B） |
| 为什么 `aclrtMalloc` 能修 | 地址根本不在池里，永远不会是 cat 的缓冲（方案 A） |

### 27.3 所以：官方文档没错，是我们违反了它默示的前提

- 官方"不延长生命周期"**不是 bug**，它赌的是"池内同流复用"这层保护；
- **我们的代码是唯一不守规矩的一方**：在算子/适配器里用 **host 同步 `aclrtMemcpy` 写设备内存**（tiling），
  这个写不在 stream 顺序里，于是既可能"读脏别人"（SFA 的陈旧 `query` 读到我们的 tiling，§19），
  也可能"被别人写脏"（cat 的 kernel 覆盖我们的 tiling，本节）。
- 同类"不守规矩的写"还有：其它 stream 的写（HCCL/comm stream）、绕过队列的 kernel 直发。

### 27.4 给上游的两条建议

1. **vllm-ascend（我们这边，必须改）**：算子/适配器里禁止 host 同步写设备内存。
   tiling/常量/参数表要么作为 kernel 参数直接传，要么流内 `copy_` / `aclrtMemcpyAsync(stream)`；
   常驻 buffer 不要留在池里（`aclrtMalloc` 或每次现申请）。**这条能同时消掉"读脏"和"写脏"。**
2. **torch_npu（可提 issue，能进一步加固）**：`EXEC_NPU_CMD` 在队列任务里**持有输入张量引用**
   （或对输入做 `recordStream`/延迟释放），把"描述符陈旧指针"从根上消掉。
   但这只解决"读脏"；"host 同步写"这类违反 stream 顺序的代码仍然会破坏别人 —— 所以第 1 条才是根本。

---

## 28. "正常场景"该长什么样：不需要"等 cat 用完"，只需要"我们的写也进流"

### 28.1 先纠正一个直觉

"让 cat 的 kernel 用完之后 `at::empty` 再拿到这块内存" —— **池本来就不会等**，
它靠的是另一条更便宜的保证：**同一条 stream 上，后提交的写一定在后执行**。
所以只要"我们写 tiling"这件事也排在同一个 stream 上，最终内容就一定是我们的 tiling：

```
设备顺序（同一条 stream）:
  ① cat 的 kernel 写它的输出（== 这块内存）
  ② 我们的 tiling 写（流内提交，排在 ① 之后）
  ③ 我们的 kernel 读 tiling
⇒ ② 覆盖 ①，③ 读到的是 ② 写的内容 → 正确
```

**关键不是"等"，而是"我们的写必须进流"。**
PyTorch 缓存分配器就是按这个"stream-ordered"假设设计的（所以官方文档才敢说"不延长生命周期，内存由池保障"）。

### 28.2 三种"正常"写法（按推荐顺序）

**① tiling 直接作为 kernel 参数传（最彻底）**

```cpp
// kernel: extern "C" __global__ __aicore__ void batch_matmul_transpose(
//     GM_ADDR a, GM_ADDR b, GM_ADDR c, __gm__ PpMatmulTilingData tiling /* 值传递 */);
kernel<<<block_dim, nullptr, stream>>>(gm_a, gm_b, gm_c, tilingStruct);  // 无设备 buffer
```
tiling 只有 72 B，完全可以值传递；这样连"设备侧 tiling buffer"都不存在，问题从根上消失。

**② 流内异步写（改动最小、已验证）**

```cpp
// host 侧先把 tiling 放进一个常驻 host 数组（异步期间保活）
static std::vector<uint8_t> host_tiling_slots;   // 1024 * tilingSize
std::memcpy(host_tiling_slots.data() + tilingSize * batchIdx, &matmulTilingData, tilingSize);

at::Tensor tiling_tensor = at::empty({(int64_t)tilingSize}, byte_options);      // 每次现申请
tiling_tensor.copy_(at::from_blob(host_tiling_slots.data() + tilingSize * batchIdx,
                                  {(int64_t)tilingSize}, at::kByte));           // ← 走 TaskQueue（ASYNC_MEMCPY），同流有序
```
这就是归档里的 **方案 B**，实测 **3/3 轮**冷启动通过。

**③ 显式 `aclrtMemcpyAsync`（等价于 ②，但要自己管 stream 和 host 源保活）**

```cpp
aclrtMemcpyAsync(tiling_base + tilingSize * batchIdx, tilingSize, &matmulTilingData,
                 tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream);   // stream = getCurrentNPUStream().stream(false)
```
⚠️ 注意：`aclrtMemcpy`（同步版）**没有 stream 参数、不参与排序** —— 它就是这个 bug 的元凶，不能用于"会被延迟 kernel 读取"的 buffer。

### 28.3 那"等 cat 用完"要怎么写（不推荐，但要知道）

如果确实需要"等"，正确原语是 **event**，不是全流同步：

```cpp
// 在写 tiling 之前，等本流已提交的工作完成（等价于"等 cat 的 kernel 落地"）
aclrtSynchronizeStream(stream);            // 简单粗暴，但每层一次，性能差
// 或更精细：event
aclrtEvent ev; aclrtCreateEvent(&ev);
aclrtRecordEvent(ev, stream);  aclrtSynchronizeEvent(ev);  // 仍然会阻塞 host
```

但对"host 要算好 tiling 再交给 kernel"这个场景，**这些都会把流水线打断**（每层一次 host 阻塞）。
所以正解是 ②/①：**别让 host 直接写设备内存**，让写进流。

### 28.4 什么情况下才真的需要"延迟复用"（recordStream）

`torch.Tensor.record_stream(stream)` / `StreamGuard` 解决的是**跨流**场景：
张量在 A 流分配、在 B 流使用，调用 `record_stream(t, B)` 会让分配器在 B 流追上之前**不复用**这块内存。

本 case **不需要**它：cat 和我们的 kernel 都在**同一条 stream** 上，
问题不是"复用太早"，而是"我们的写没进流"。

### 28.5 一句话

> **正常场景 = 所有对该内存的写都在同一条 stream 上按顺序提交。**
> 不需要"等 cat 用完"；只要把 `aclrtMemcpy`（同步、不参与排序）换成
> **流内 `copy_` / `aclrtMemcpyAsync(..., stream)`**（方案 B，已验证），
> 或者干脆把 tiling **值传递**给 kernel（连 buffer 都不要）。

---

## 29. 为什么 `aclrtMemcpy`（同步）不在 stream 顺序里？换成 Async 就好了吗？

### 29.1 头文件里的差别：**有没有 stream 参数**

```c
// $ASCEND_HOME_PATH/include/acl/acl_rt.h:2199   —— 没有 stream
aclError aclrtMemcpy(void *dst, size_t destMax, const void *src,
                     size_t count, aclrtMemcpyKind kind);

// :2249  —— 有 stream，注释写明 "asynchronized task stream"
aclError aclrtMemcpyAsync(void *dst, size_t destMax, const void *src,
                          size_t count, aclrtMemcpyKind kind, aclrtStream stream);
```

CANN 的"流内顺序"只对**提交到该流的任务**生效。
`aclrtMemcpy` **没有 stream 参数** → 它不是任何流的任务 → 天然不参与该流的 FIFO 排序。

要区分两件事（这是最容易混的地方）：

| | 同步 `aclrtMemcpy` | 异步 `aclrtMemcpyAsync(stream)` |
|---|---|---|
| **完成语义** | host 阻塞到拷贝完成才返回 ✅ | 立即返回，完成与否由 stream 决定 |
| **顺序语义** | ❌ 与计算流上的 kernel 无先后保证 | ✅ 作为任务排进该 stream，与其它任务 FIFO |
| 典型实现 | H2D 常常是"内部 stream 拷贝 + host 等待" | 提交到指定 stream 的任务队列 |

所以 `aclrtMemcpy` 给你的是 **completion，不是 ordering**。
本 case 里 tiling 拷贝"确实完成了"，但随后 cat 的 kernel（早已入队、设备侧延迟执行）又写了同一块内存 → 覆盖。

### 29.2 换成 `aclrtMemcpyAsync(..., stream)` 就好了吗？—— 顺序上是的

它被作为任务提交到该 stream，顺序变成：

```
cat 的 kernel（入队更早）→ [我们的 tiling 拷贝(Async)] → 我们的 kernel
```
设备按序执行 ⇒ 我们的拷贝一定在 cat 之后落地 ⇒ 正确。

但要注意 Async 的三个附带条件：

1. **源内存必须保活到拷贝完成**（host 立即返回）→ 用常驻 host 数组（方案 B 就是这么做的）；
2. 需要"拷贝已完成"的语义时，得自己 `aclrtSynchronizeStream(stream)`；
3. 性能：pageable host 内存的 H2D async 可能被内部降级为同步路径；追求性能时用 **pinned memory**（不影响正确性）。

### 29.3 那"算子中都不能用 `aclrtMemcpy`"吗？—— 不是，判据是"有没有在飞的 kernel 会碰这块内存"

| 场景 | 能不能用同步 `aclrtMemcpy` | 说明 |
|---|---|---|
| 初始化/权重加载阶段 H2D（此时无 kernel 依赖它，随后有显式同步） | ✅ 可以 | 最常见的合法用法 |
| 调试 D2H 回读（前面先 `aclrtSynchronizeStream`/`synchronize`） | ✅ 可以 | 已经同步过 |
| 对"独占且没有任何 kernel 触碰"的 buffer | ✅ 可以 | 无并发写 |
| 拷贝后立刻 `aclrtSynchronizeStream` 再继续 | ✅ 可以（但慢） | 用同步换顺序 |
| **host 写好 → 稍后（队列/其它 stream 里）的 kernel 读** | ❌ 不行 | **本 case 的 tiling 就是这种** |
| 目标内存可能被在飞 kernel 写（别的算子的输出缓冲被复用） | ❌ 不行 | 会被覆盖 |

**一句话判据**：这段内存的生命周期如果跨越了"延迟执行"（TASK_QUEUE 队列 / 其它 stream），
host 同步写就不安全；要么改成流内写（Async / `tensor.copy_`），要么在写之前把流同步掉（代价是打断流水线）。

### 29.4 本工程的三条落地规则

1. **tiling / 常量 / 参数表**（会被稍后的 kernel 读）：**不要**用 `aclrtMemcpy`；
   用 ① 值传给 kernel（最优）② 流内 `copy_` / `aclrtMemcpyAsync(stream)`。
2. **常驻设备 buffer**：不要留在 PyTorch 池里（`aclrtMalloc` 或每次现申请），避免复用到"别人刚释放、其 kernel 还没跑完"的块。
3. **权重加载 / 调试回读**：可以继续用同步 `aclrtMemcpy`，但确保"拷贝前后没有依赖它的在飞 kernel"（或显式同步）。

---

## 27. 关键澄清：`const at::Tensor&` 挡不住设备侧写；workspace 也排除了

### 27.1 `const` 是什么语义

`const at::Tensor &query` 只是 **host 侧 C++ 的承诺**：适配器不改这个 tensor 对象（不改 shape/stride/引用）。
它**不约束**：

- 传给 aclnn 的 `aclTensor` 描述符——aclnn 的 aclTensor **没有 const 语义**，只有"输入/输出"的登记；
- 设备侧 kernel 是否往这块内存写（尤其是 **in-place 量化** 类算子，把量化结果写回输入 buffer）。

所以"`query` 是 const 输入" **不能推出**"没人写这块内存"。

### 27.2 实验：把 workspace 也纳入看护（workspace 是另一个嫌疑）

`EXEC_NPU_CMD` 里 workspace 是**宏内局部变量**：

```cpp
auto workspace_tensor = at::empty({workspace_size}, options.dtype(kByte));   // 局部
workspace_addr = const_cast<void *>(workspace_tensor.storage().data());      // 只捕获裸地址
auto acl_call = [...]() { opApiFunc(workspace_addr, ...); }                   // 延迟执行时才用
```

→ **宏退出时 workspace_tensor 就被释放了，而延迟任务之后还在写它**（教科书级 use-after-free）。
而且 SFA 的 workspace 大小正好是 **74240 B**（msmemscope dump 里 1404 次该尺寸分配，栈在 `execute_kv_quant_sparse_flash_attention`），
与我们 tiling 块（74240）**同尺寸**，所以它本来是头号嫌疑。

**结果（一轮冷启动，8 rank）**：

```
[BMT_WATCH] HIT op=aclnnKvQuantSparseFlashAttention TENSOR#0 ptr=0x12c1cf4bc200 bytes=147456
[HIT 总数 8，全部是 TENSOR，WORKSPACE 命中 0]
```

- **workspace 一次都没命中** → workspace 不是写方（排除）；
- 唯一与我们的块重叠的，是 `query`（arg#0，147456 B），8 rank 各 1 次。

### 27.3 推论：SFA 对 `query` 做了**原地量化**（in-place）

- 我们的块内容确实被改写了（§12/§13 审计 + `deviated=73546/73728`）；
- 而所有 aclnn 调用里，**唯一**碰到我们这块地址的只有 SFA 的 `query` 描述符；
- 写只能通过这个描述符发生 ⇒ **SFA 的 kernel 把量化后的 query（/per-token scale）写回了 query buffer 本身**；
  因为描述符里存的是**陈旧地址**（query 早已被 Python 释放、块被我们的 tiling 复用），这次 in-place 写就落到了我们的 tiling 上。

内容也吻合：被写入的是 **bf16、量级 1e-4** 的值（量化 scale 的典型量级），覆盖长度 ~73546 ≈ 我们块大小 73728。

> 诚实标注：这是"**排除法 + 内容吻合**"的推论，不是直接观测到设备写。
> 要直接观测需要 CANN 侧的 access trace（`msmemscope --events=access` 在本版本不产出 access 事件）。

### 27.4 这条结论带来的两个工程含义

1. **in-place 量化类 aclnn 算子在 TASK_QUEUE 下更危险**：它们会往"输入"buffer 里写；
   一旦输入是短命临时量（`query = torch.cat(...)`），延迟执行时就是"往已释放/已复用内存写"。
2. **`const at::Tensor&` 不能作为"只读"的依据**：评审这类代码时要看 aclnn 算子本身是否 in-place，
   而不是看适配器签名。

### 27.5 对修复无影响

修复仍然是把 tiling 移出池（`aclrtMalloc`）或每次现申请 —— 让陈旧指针**指不到**我们这块即可（10/10、3/3 已验证）。

---

## 28. ★ 方案 C（用户提议）：保留池内 buffer，只把写改成 stream-ordered —— 实测有效

### 28.1 思路（正确）

PyTorch 缓存分配器的安全性建立在"**stream-ordered**"假设上：
释放的块被复用时，只要**新使用者的写也在这条 stream 上排过序**，设备顺序就保证正确。

我们原来的问题正是"tiling 的写是 host 同步 `aclrtMemcpy`，**没有进入 stream**"。
所以只要把这次写也变成"入队的流内异步 H2D"，它就会和 SFA 等算子的任务落在**同一条 FIFO 队列**里：
设备上"别人对我们的陈旧写"一定先完成，我们的 tiling 写随后覆盖它 → kernel 读到正确 tiling。

### 28.2 实现（`fix_tiling_streamordered.py`）

设备 buffer **仍然是池内 `static at::empty`**（不换 allocator），只改写路径：

```cpp
static auto global_tiling_data = at::empty({tilingSize * MAX_CAPTURE_NUM}, ...device(...));  // 不变
static std::vector<uint8_t> host_tiling_slots;   // host 源必须常驻（异步拷贝完成前不能回收）
...
std::memcpy(host_tiling_slots.data() + off, &matmulTilingData, tilingSize);
auto dev_slot = global_tiling_data.narrow(0, off, tilingSize);          // 设备视图
dev_slot.copy_(at::from_blob(host_tiling_slots.data() + off, {tilingSize}, at::kByte));  // 入队异步 H2D
```

`torch_npu` 在 `TASK_QUEUE_ENABLE!=0` 时把这次 `copy_` 作为 **`ASYNC_MEMCPY` 任务入队**
（`AsyncCopyTask::LaunchCopyTask` → `enCurrentNPUStream`），因此与其它算子任务同队列 FIFO 排序。

### 28.3 实测结果

| 轮次 | 配置 | req1 | req2 | 判定 |
|---|---|---|---|---|
| planC | 池内 static + 入队异步 `copy_` | `1.  **识别核心实体与问题：` | 正常 | **OK** |
| planC_r2 / r3 / r4 | 同上，3 轮冷启动 | 正常 | 正常 | **OK ×3** |

（合计 4/4 轮冷启动通过；改动仅"写路径"一处，不换 allocator、不改成每次分配。）

### 28.4 三种修复方案对比

| 方案 | 改动 | 是否仍在 PyTorch 池 | 依赖的保护 | 验证 |
|---|---|---|---|---|
| **A：`aclrtMalloc` 常驻** | 换 allocator | ❌ 池外 | 地址彻底隔离，任何人都分配不到 | 10/10 轮 |
| **B：每次 `at::empty` + `copy_`** | 改成每次现申请 | ✅（短命） | 地址每次不同 + 流内有序 | 3/3 轮 |
| **C：池内 static + 入队异步 `copy_`**（**最小改动，推荐**） | 只改写路径 | ✅（常驻） | **同队列 FIFO 排序**（PyTorch 原生假设） | **4/4 轮** |

**推荐顺序**：C（最小、保留池语义）＞ A（最稳、彻底隔离）＞ B（不想常驻时用）。
若追求"任何不走队列的写也踩不到"，用 A；若追求"改动最小、符合 PyTorch 原生假设"，用 C。

### 28.5 方案 C 的两个注意点

1. **host 源必须常驻**（`static std::vector` 或 pinned 缓冲）——异步拷贝完成前源内存不能被回收；
   若用栈上的 `matmulTilingData` 直接异步拷贝，会读到已失效的栈内存（这是最容易踩的坑）。
2. 同槽位重写内容相同（同 m 同形状）→ 多次异步拷贝互相覆盖是良性的；不同 m 用不同槽位，也不冲突。

### 28.6 结论

> 用户的判断正确：**问题的本质是"tiling 的写没有进入 stream"**，而不是"buffer 在池里"。
> 让写入队（`copy_`）即可恢复 PyTorch 的 stream-ordered 假设 → 4/4 轮冷启动通过。
> 这也反过来印证了 §26 的结论：aclnn 在 TASK_QUEUE 下本身是安全的，**危险的是"不走队列的写"**。

---

## 29. 全流程定位分析（最终版，含每一步的证据与结论）

### 29.0 一页时间线

```
① 复现      冷启动 → curl#1 乱码（'!!!!!!!!!!'），curl#2 起正常
② 缩小范围  三个特性缺一不可：enable_sparse_sfa_c8 + enable_dsa_cp + VLLM_ASCEND_ENABLE_FLASHCOMM1
③ 否证"下发时序"  改下发方式（主线程直发 / EXECUTE_OPAPI / 流级同步 / 设备级同步 / 补 cmd.Input）全部仍乱码
④ 找到"数据"层  算子输出在"设备已同步"的前提下仍是 NaN → 不是"读早于写 x"，是**tiling 坏了**
⑤ tiling 取证    kernel 下发时刻回读 tiling：dev=别人的 bf16 数据，host=正确 tiling
⑥ 追地址来源    逐调用快照：我们的 static at::empty 切分了"同层刚释放的 query 块"（147456 → 74240 + 73216）
⑦ 追访问者      EXEC_NPU_CMD 级看护：**SFA（aclnnKvQuantSparseFlashAttention）的 arg#0=query** 落在我们块上
⑧ 判定读写      opApiFunc 前后整块 72KB 比对：SFA **只读不写**（diff=0/73728，8/8）
⑨ 判定时机      tiling_seq=4 → host 已领先 4 层 ⇒ 只有 layer 0~3 的 tiling 被"撞"到
⑩ 修复验证      三种改法都有效：池外 aclrtMalloc（10/10）、每次现申请+copy_（3/3）、**池内+入队异步 copy_（4/4）**
```

### 29.1 根因（最终表述）

> `batch_matmul_transpose` 的 host 适配器把 tiling 写在一块**进程常驻、池内**的 72 KB 设备 buffer 里，
> 且用 **host 同步 `aclrtMemcpy`** 写入、把裸指针交给**延迟执行**的 kernel。
> 这块 buffer 恰好复用了**同一层刚被释放的 `torch.cat` query 块**；
> 而 SFA 的延迟任务（`EXEC_NPU_CMD` 只保存 `data_ptr()`、不持有 `at::Tensor`）仍拿着**陈旧地址**，
> 于是 SFA 把我们的 tiling **当成它的 `query` 读走**（首请求注意力输出被污染 → 乱码）。
> 同时 host 领先设备约 4 层 ⇒ layer 0~3 的 tiling 处于"被撞"的窗口内，之后各层写入在其后，恢复正常。

### 29.2 每一步的证据

| 步 | 结论 | 证据（日志/文件） |
|---|---|---|
| ② | 三特性缺一不可 | §3、§9.1（expA/expB） |
| ③ | 下发路径无关 | §5.1（MODE 0~4/21/22 全 BAD） |
| ④ | 不是"读早于写 x" | §5.3 探针：`nan_x=0` 但 `nan_res=54` |
| ⑤ | tiling 内容被别人占 | §5.5 `dev=970373624,...` vs `host=64,2,512,...` |
| ⑥ | 地址来自刚释放的 query 块 | §23.1 快照：call#1 `inactive 147968/147456` → call#2 我们 `74240/73728` |
| ⑦ | 访问者 = SFA 的 query | §19 `HIT op=aclnnKvQuantSparseFlashAttention arg#0 ptr=0x12c1cf4bc200 bytes=147456` |
| ⑧ | SFA 只读不写 | §29.3 `WROTE=NO diff=0/73728`（整块比对，8/8） |
| ⑨ | host 领先 4 层 | §19 `tiling_seq=4`；§12 审计 call#0~#3 坏、#4 起好 |
| ⑩ | 三种修复有效 | §28（方案 C 4/4）、§11（方案 A 10/10、B 3/3） |

### 29.3 第 ⑧ 步的实验（本轮新增，关键）

在 `EXEC_NPU_CMD` 的 lambda 里，对"参数地址落在 tiling block 内"的调用做**整块 73728 B 前后比对**
（`opApiFunc` 前 sync+读、后 sync+读，统计差异字节）：

```
[BMT_WDET] op=aclnnKvQuantSparseFlashAttention arg#0 WROTE=NO diff=0/73728 first_off=-1   （8/8 全部 NO）
```

⇒ **SFA 不写我们的块，只读**。
这修正了 §27 的推论（当时推测"SFA 原地量化写 query"）——**该推论不成立**。

### 29.4 症状的真正来源（两件事，分清）

| # | 事件 | 后果 | 是否已证 |
|---|---|---|---|
| 1 | **SFA 把我们的 tiling 当 `query` 读**（陈旧描述符） | 首请求注意力输出被污染 → 乱码 | ✅ 已证（读，8/8） |
| 2 | 我们的 tiling 被某次**批量写**覆盖（extent 测试 ~73546 B） | 我们的 v_up 输出也可能是垃圾 | ⚠️ 现象已证；**写方未点名**（不是 SFA、不是 workspace、不是任何 aclnn 张量参数） |

**重要**：事件 1 **单独就足以解释首请求乱码**（SFA 拿垃圾 query 算 attention → 后面全错）。
事件 2 的作者仍未确定，但两种修复（A/B/C）都同时消除了两者的风险：
- A/B：让 tiling 不复用"别人刚释放的块" → 陈旧指针指不到我们；
- C：让 tiling 写进入 stream 排序 → 即使被撞，也在我们写之前。

### 29.5 仍未闭合的一点（如实记录）

事件 2 的"批量写作者"未点名。已排除：
- SFA（整块比对 diff=0）；
- `EXEC_NPU_CMD` 的 workspace（§27.2，0 命中）；
- 所有 aclnn 算子的张量参数（只有 SFA 的 query 重叠，且只读）。

剩余候选：HCCL/通信路径、自定义算子（`SetCustomHandler` 直发，不经 EXEC_NPU_CMD）、或某条 host 侧 memcpy。
下一步建议：`mssanitizer -t racecheck --kernel-name=<候选>`，或给 HCCL 输出/通信缓冲也加上同样的地址看护。

### 29.6 修复建议（最终）

| 方案 | 改动量 | 适用 | 验证 |
|---|---|---|---|
| **C：池内 static + 入队异步 `copy_`** | 只改写路径（41 行） | **推荐**：改动最小、保留池语义、符合 PyTorch stream-ordered 假设 | 4/4 |
| A：`aclrtMalloc` 常驻 | 换 allocator（41 行） | 最稳：地址彻底隔离，连"不走队列的写"也踩不到 | 10/10 |
| B：每次 `at::empty` + `copy_` | 每次现申请（41 行） | 不想常驻时 | 3/3 |

外加两条团队规矩：
1. **TASK_QUEUE 生效路径上禁止 host 同步 memcpy 写设备内存**（tiling/常量/参数表都算）；
2. **`const at::Tensor&` 不能当"只读"依据**（要看 aclnn 算子是否 in-place）；
3. 同类隐患：`mla_preprocess/op_host/mla_preprocess.h:725`（`static at::empty` + host memcpy）。

---

## 30. ★★★ 最终定案：写方是 `torch.cat` 的 kernel（载体是 query buffer）

### 30.1 决定性实验：把 `torch.cat` 的输出改成**常驻缓冲**（query 不再被释放）

在 `device_op.py:733` 加一个开关（`QW_FIX=1`）：

```python
torch.cat([ql_nope, q_pe], dim=-1, out=_QW_CAT_BUF)   # 常驻 buffer，query 不再被释放
```

**在完全相同的 buggy tiling 构建上**（`static at::empty` + host 同步 memcpy）：

| 配置 | req1 | 判定 |
|---|---|---|
| 原始（query 是临时量，调用后释放） | `!!!!!!!!!!` | BAD |
| **`QW_FIX=1`（query 用常驻缓冲）** | `1.  **识别核心实体与问题：` | **OK** |

⇒ **载体确认是 `query` buffer**：只要它不再"被释放→被我们的 static 复用"，问题就完全消失。

### 30.2 两点校验（本轮新增，定位到"窗口"）

在适配器里加两个回读点（`AT_CALL` = 写完立即读；`AT_LAUNCH` = 消费线程下发前读）：

```
[BMT_2P] call#0 AT_CALL   ok=1 w=64,2,512,256,16,256,256,1      ← 我们写对了
[BMT_2P] call#0 AT_LAUNCH ok=0 w=954644740,957921543,941078640,...  ← 下发前已被覆盖
[BMT_2P] call#1 AT_CALL   ok=1 / AT_LAUNCH ok=1                  ← 第 1 次调用起又正常
```

⇒ ① 我们自己的写没问题（排除"写失败"）；② 覆盖发生在"**我们写完之后、kernel 下发之前**"的窗口里。

### 30.3 完整因果链（最终版，每一环都有证据）

```
layer 0（首请求）：
 ① torch.cat([ql_nope, q_pe]) 申请 147456B → 落在地址 A(0x12c1cf4bc200)
    ⇒ 它的写 kernel 被【入队】（设备稍后执行，写 A）
 ② SFA(aclnnKvQuantSparseFlashAttention) 用 query.data_ptr()=A 建描述符【入队】（读 A）
 ③ Python 返回 → query 被释放 → 块 A 回到池（inactive 147456）        ← 快照实测
 ④ _v_up_proj 的 static at::empty(73728) 【切分】块 A → 我们的 tiling 在 A
 ⑤ 我们 host 同步 memcpy 写 tiling → A 里是我们的 tiling ✓            ← AT_CALL ok=1
 ⑥ 【设备执行 ① 的 cat kernel】→ 把拼接结果写进 A → 覆盖我们的 tiling ✗ ← AT_LAUNCH ok=0
 ⑦ 【设备执行 ② 的 SFA kernel】→ 把 A 当 query 读 → 读到 tiling/垃圾 → attention 输出垃圾
 ⑧ 我们的 kernel（队列里排在其后）读 tiling → 读到被 cat 覆盖的内容 → v_up 也垃圾
 ⇒ ⑥+⑦+⑧ 叠加 → 首请求乱码
host 领先设备约 4 层 ⇒ 只有 layer 0~3 的 tiling 写早于 ⑥ ⇒ 之后各层正常（审计实测 call#0~#3 坏、#4 起好）
```

**两个"陈旧访问"是同一根因的两面**：
- **写**：`torch.cat` 的 kernel 在块 A 被释放前就入队了，执行时写到了已被我们复用的 A；
- **读**：SFA 的 aclnn 描述符同样只存了地址 A，执行时读到我们的 tiling。

### 30.4 三种修复为什么都有效（现在完全解释得通）

| 方案 | 为什么有效 |
|---|---|
| **A：`aclrtMalloc` 常驻** | 我们的 tiling 不在池里、地址不是 A → cat/SFA 的陈旧访问都碰不到我们 |
| **B：每次 `at::empty` + 流内 `copy_`** | 每次地址不同，不复用 A；且写入与 kernel 同 stream 顺序 |
| **C：池内 static + 入队异步 `copy_`**（推荐） | 队列顺序变成 `cat kernel → SFA kernel → 我们的 tiling copy → 我们的 kernel`：<br>cat 写 A（正确的 query）→ SFA 读 A（**读到正确 query**）→ 我们的 copy 覆盖 A（**正确 tiling**）→ 我们的 kernel 读 tiling ✓<br>**一次改动同时修好了"写覆盖"和"读污染"** |

### 30.5 一句话回答"谁写了 tiling buffer"

> **`torch.cat([ql_nope, q_pe])` 的写 kernel。**
> 它在我们的 static tiling buffer 诞生**之前**就已入队（写的是当时的 query buffer），
> 等它在设备上真正执行时，那块内存已经被我们的 tiling 复用 → 它把拼接结果写进了我们的 tiling。
> （SFA 是同一块内存的**读**方，不是写方。）

---

## 31. ★ 精确化：cat 在 SFA 之外；污染方向是"cat → 覆盖 tiling"，SFA 无辜

### 31.1 cat 是 SFA 之外的**独立算子**

`vllm_ascend/device/device_op.py:733`：

```python
query  = torch.cat([ql_nope, q_pe], dim=-1).contiguous()                 # ① 独立 aten 算子（cat kernel）
result = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention(         # ② SFA（aclnn，arg#0 = query）
    query=query, key=kv, value=kv, ...)
```

- **cat 不是 SFA 的一部分**：它是独立的 aten 算子（一个独立的设备 kernel），**先**提交；
- SFA 是 aclnn 算子（另一个 kernel），**后**入队；其 `arg#0` 就是 `query`（`kv_quant_sparse_flash_attention_torch_adpt.h:136`）。

### 31.2 谁读到谁（按 stream 提交/执行顺序）

```
提交顺序（host）                        设备执行顺序
─────────────────────────────────────────────────────────────────
t1: cat kernel 提交 ────────────────► ① cat kernel：写 A（拼接结果 = query）
t2: 我们 host 同步 memcpy 写 tiling（A+72）  ← 立即落地（不在 stream 里！）
t3: 我们的 kernel 任务入队 → 消费线程提交 ► ② SFA kernel：读 A  ← **读到正确的 query**
                                        ► ③ 我们的 kernel：读 A+72 ← **读到 query 数据（不是 tiling）**
```

**结论（污染方向）**：

| 说法 | 是否成立 |
|---|---|
| "SFA 读到了我们的 tiling" | ❌ **不成立**（§30 的 ⑦ 需要更正）。SFA 在 cat 之后执行，读到的是**正确的 query** |
| "我们的 tiling 读到了 query 的值" | ✅ **成立**。cat 的写覆盖了 A+72 的 tiling，我们的 kernel 把 query 数据当 tiling 用 → 垃圾 |

也就是说：**受害者只有 `batch_matmul_transpose` 自己**；SFA 是无辜的，它只是和我们的 tiling **共用同一段地址**。

### 31.3 为什么"共用同一段地址"（顺序再确认一遍）

1. cat 申请 147456B → 拿到地址 A，其 kernel 已提交（写 A）；
2. SFA 用 A 建描述符入队（读 A）；
3. `query` 被释放 → 块 A 回池；
4. 我们的 `static at::empty(73728)` **切分块 A** → tiling 落在 A（slot1 = A+72）；
5. 我们 host 同步写 tiling 到 A+72（立即落地）；
6. **设备执行 cat kernel → 写 A..A+147456 → 覆盖 A+72 的 tiling**；
7. 设备执行 SFA kernel → 读 A → 读到 cat 刚写的 query（正确）；
8. 设备执行我们的 kernel → 读 A+72 → 读到 query 数据 → 当 tiling 用 → v_up 输出垃圾 → 首请求乱码。

### 31.4 与所有实验的对齐

| 实验 | 现象 | 是否吻合 |
|---|---|---|
| 两点校验 | `AT_CALL ok=1`（写完正确）→ `AT_LAUNCH ok=0`（下发前已被覆盖） | ✅ 第 5→6 步 |
| SFA 只读 | `WROTE=NO diff=0/73728`（8/8） | ✅ 第 7 步（SFA 只读且读到正确数据） |
| 覆盖内容 | 解码为 bf16 量级 1.5e-5~1.5e-4（`ql_nope/q_pe` 拼接值的量级） | ✅ 第 6 步写入的是 query 数据 |
| `QW_FIX`（cat 输出改常驻缓冲） | **bug 消失** | ✅ 块 A 不再被释放 → 我们拿不到 A → cat 的写碰不到我们 |
| 只坏 4 层 | 审计 call#0~#3 坏、#4 起好 | ✅ host 领先 4 层：只有这 4 次 tiling 写早于第 6 步 |
| 方案 C（入队异步 copy） | 4/4 轮通过 | ✅ 队列顺序：cat → SFA → **tiling copy** → 我们的 kernel，copy 在 cat 之后落地 |
| 方案 A/B | 10/10、3/3 通过 | ✅ 不复用块 A，cat/SFA 的陈旧访问都碰不到我们 |

### 31.5 一句话（最终）

> **写方 = `torch.cat` 的 kernel（SFA 之外的独立算子）**；
> 它在我们 tiling 诞生前就提交、执行时把拼接结果写进同一地址 A，**覆盖了我们的 tiling**；
> 我们的 kernel 随后把这份 query 数据当 tiling 读走 → 首请求乱码。
> **SFA 只是同一段地址的读方，读到的还是正确的 query，不是受害者。**

---

## 32. 三个 kernel 的 host/device 时间线（谁覆盖谁，一张图理顺）

### 32.1 三个 kernel 及其角色

| # | kernel | 谁提交 | 访问的地址 | 动作 |
|---|---|---|---|---|
| **k1** | `cat`（`torch.cat([ql_nope,q_pe])`，aten 算子） | **主线程直接提交**（aten，不进 task queue） | **A .. A+147456**（它自己新申请的 query buffer） | **写**（拼接结果） |
| **k2** | `npu_kv_quant_sparse_flash_attention`（SFA，aclnn） | `EXEC_NPU_CMD` → **入队**，消费线程提交 | **A**（arg#0 = query） | **读** |
| **k3** | `batch_matmul_transpose`（我们的算子） | `OpCommand + RunOpApiV2` → **入队**，消费线程执行 handler 后直发 | **A+72**（tiling slot 1）、x、res | **读 tiling**、读 x、写 res |

- 三者访问的是**同一段地址 A**：因为 k1 的 query buffer（147456B）在我们 `static at::empty(73728)` 时被**切分复用**了 → 我们的 tiling 就落在 **A** 里（slot1 = A+72）。

### 32.2 host 侧时间线（主线程）

```
T1  ① torch.cat：申请 query buffer = 147456B @A
       └─ 提交 k1（aten 直接在 stream 上提交，不进队列）
T2  ② SFA：EXEC_NPU_CMD 用 query.data_ptr()=A 建 aclTensor 描述符 → 任务入队（k2）
T3  ③ SFA 返回 → Python 释放 query → 块 A 回池（state=inactive 147456）      ← 快照实测
T4  ④ _v_up_proj：
        a) static at::empty(73728) → 分配器【切分块 A】→ tiling 在 A（slot1=A+72）
        b) host 同步 aclrtMemcpy 写 tiling → A+72 **立即落地**            ← AT_CALL ok=1
        c) OpCommand+RunOpApiV2 → 任务入队（k3）
T5  ⑤ host 继续跑 layer1、2、3（每次把同一槽位 A+72 重写一遍同样的 tiling）
        —— 此时设备还没执行 k1，所以 A+72 里一直是我们的 tiling
T6  ⑥ host 继续跑 layer4+（其 tiling 写在 k1 执行**之后** → 不受影响）
```

### 32.3 device 侧时间线（compute stream，FIFO）

```
D1  k1 执行：写 A .. A+147456（query 数据）
       ★ 这一步把 A+72 处的 tiling 覆盖成 query 数据     ← AT_LAUNCH ok=0
D2  k2 执行：读 A  → 读到 k1 刚写的 query 数据  ✅ **SFA 正常**
D3  k3 执行：读 A+72 → 读到 query 数据（不是 tiling）✗ **我们的 kernel 用错数据** → v_up 输出垃圾
```

**覆盖关系只有一条**：`k1(cat) 写 → 覆盖 tiling`；`k2(SFA) 只读、且读到的是正确 query`；
`k3(我们) 只读 tiling、但读到的是被 k1 覆盖后的 query 数据`。

### 32.4 为什么只有 layer 0~3 被覆盖

- k1 只执行**一次**（它写的是 layer0 的 query buffer A）；
- 只有"tiling 写（host）发生在 D1 之前"的那些调用会被覆盖 —— 实测是 **layer 0~3**（host 当时领先设备约 4 层）；
- layer 4+ 的 tiling 写发生在 D1 之后 → 完好；
- 但 layer 0~3 的垃圾 v_up 输出已经毒化残差流 → 整条首请求全废。

### 32.5 修复为什么有效（对照这张图）

| 方案 | 改变了图中的哪一步 |
|---|---|
| **C：tiling 写改成入队异步 `copy_`** | T4b 从"立即落地"变成"入队" → 设备顺序变成 `k1 → k2 → tiling copy → k3`：k1 写 query、k2 读正确 query、**copy 再覆盖成 tiling**、k3 读到正确 tiling ✅ |
| **A：`aclrtMalloc` 常驻** | T4a 不再切分块 A → tiling 不在 A → k1 的写碰不到我们 ✅ |
| **B：每次 `at::empty` + `copy_`** | 地址每次不同 + 写进入 stream 排序 ✅ |
| `QW_FIX`（cat 输出改常驻，仅实验） | T3 不再释放块 A → 我们拿不到 A ✅ |

---

## 33. 纠正措辞：cat **每层都执行**，但只有 layer0 那次用的是地址 A

### 33.1 先纠正

§32 里写"k1 只执行一次"是错的。准确说法是：

> **cat 每层都执行（每个 forward 78 次）**，但**只有 layer 0 的那次 cat 用了地址 A**；
> 之后各层的 cat 用的是**别的块**。所以"写 A 的那次 cat"只有一次。

### 33.2 实测（前 14 次 cat 的输出地址，同一 rank）

```
call#1  query=0x12c1cf4bc200   ← A（= 我们的 tiling 块基址）
call#2  query=0x12c1cf497e00
call#3  query=0x12c1cf4ee600
call#4  query=0x12c1cf4ce400
call#5  query=0x12c1cf497e00
call#6  query=0x12c1cf4ce400
call#7..14  在 0x12c1cf497e00 / 0x12c1cf4ce400 之间 ping-pong
```

⇒ cat 一直在跑，只是**再也没拿到 A**。

### 33.3 为什么之后拿不到 A：A 已经被"切走"了

```
layer0 的 cat：申请 147456 → 拿到 A（整块 147968 的块）
  ↓ query 释放 → 块 A 回池（147456 空闲）
我们的 static：申请 73728 → 分配器【切分块 A】：
       A        .. A+74240   → 我们的 tiling（**active，不可再分**）
       A+74240  .. A+147456  → 剩余 73216 **空闲**
  ↓
layer1 的 cat：申请 147456
       73216 < 147456            → 剩余空闲块不够
       我们的 74240 是 active     → 不能合并、不能借
       ⇒ **A 这段地址再也凑不出 147456**，只能去别处拿 → 实测拿到 0x12c1cf497e00 …
```

**这就是"只覆盖一次"的根本原因**：我们的 tiling 把 A 这段地址**永久占住了 74240 字节**，
剩下 73216 又不够 cat 的 147456，所以 layer1 起 cat 只能换地方。

### 33.4 那为什么坏的是 4 层而不是 1 层

- 写 A 的 cat kernel 只有 1 个（layer0 的），但它**执行得晚**（host 早已领先）；
- 在这一个 cat kernel 执行之前，host 已经把 **layer0~3** 的 tiling 都写进同一个槽位 A+72（内容相同）；
- 这个 cat kernel 一执行，把这 4 次写的内容一次性覆盖掉；
- layer4+ 的 tiling 写发生在这个 cat kernel 之后 → 完好。

⇒ **1 次覆盖 × 4 层受害**（host 领先 4 层），不是 4 次覆盖。

### 33.5 一句话

> cat **每层都执行**；只是 layer0 那次用的是地址 A，之后 A 被我们的 tiling 占住了 74240（active）、
> 剩 73216 不够 cat 的 147456，所以 cat 永远换到别处 → **写 A 的 cat 只有一次，覆盖也只发生一次**。

---

## 34. ★★ profiling 实锤：kernel 级 trace 显示 cat → SFA → bmm_trans

### 34.1 采集方式

vLLM 的 `/start_profile` 在本镜像未启用（404），改用 **msmemscope kernel 级 launch 时间线**：

```bash
msmemscope --level=1 --events=launch --device=npu:0 --output=$W/ms_prof --data-format=csv \
  bash $W/serve_under_ms.sh      # buggy 构建（static at::empty + host 同步 memcpy）
# READY 后发一次请求，dump: 305,901 行 / 50 MB
```

dump 里同时有 **host 侧提交时刻**（`KERNEL_LAUNCH`）和**设备侧执行时刻**（`KERNEL_EXECUTE_START/END`）。

### 34.2 首请求 layer 0 的时间线（相对时间，同一 rank）

| rel_ms | kernel | 事件 | 含义 |
|---|---|---|---|
| **89215.712** | `ConcatD_ac0081…`（cat） | KERNEL_LAUNCH | host 提交 cat（主线程） |
| **89219.719** | `KvQuantSparseFlashAttention…`（SFA） | KERNEL_LAUNCH | host 提交 SFA（队列消费线程） |
| **89224.060** | **cat** | **EXECUTE_START** | **设备执行 cat（写 query=A）** |
| 89224.063 | SFA | EXECUTE_START | 设备执行 SFA（读 A）—— 比 cat 晚 **3 µs** |
| 89224.065 | SFA | EXECUTE_END | SFA 结束（读到的正是 cat 刚写的 query） |
| **89227.709** | `batch_matmul_transpose_0` | KERNEL_LAUNCH | host 提交我们的 kernel（比 cat 执行晚 **3.65 ms**） |
| **89239.718** | **bmm_trans** | **EXECUTE_START** | 设备执行我们的 kernel（比 cat 执行晚 **15.66 ms**） |
| 89239.723 | bmm_trans | EXECUTE_END | 结束（读 tiling = 已被 cat 覆盖的 query 数据） |

### 34.3 结论（与之前推断逐条吻合）

1. **设备执行顺序 = `cat` → `SFA` → `batch_matmul_transpose`** —— 与 §32 的时间线完全一致；
2. **cat 执行（89224.060）比我们的 kernel 提交（89227.709）早 3.65 ms、比其执行早 15.66 ms**
   ⇒ cat 的写**必然**在我们 kernel 读之前落地；
3. SFA 在 cat 之后 **3 µs** 执行 ⇒ 它读到的是 cat 刚写好的**正确 query**（§31 的结论得到独立验证）；
4. 结合 §33.3 的两点校验（`AT_CALL ok=1` / `AT_LAUNCH ok=0`）：
   **"写 tiling 时正确、kernel 下发前已被覆盖"**，而这段时间内对该地址的**唯一设备写就是 cat**（SFA 只读，已由写入检测器证明）
   ⇒ **写方 = cat，实锤**。

### 34.4 完整证据链（每一环都有独立实验）

| # | 结论 | 独立证据 |
|---|---|---|
| 1 | 三 kernel 共用地址 A（query 被切分复用） | 逐调用快照 §23.1（inactive 147456 → 我们 74240） |
| 2 | 我们写 tiling 时内容正确 | 两点校验 `AT_CALL ok=1` §30.2 |
| 3 | kernel 下发前已被覆盖 | 两点校验 `AT_LAUNCH ok=0` §30.2 |
| 4 | SFA 只读、且读到正确 query | 写入检测器 `WROTE=NO diff=0/73728`（8/8）§29.3；trace 中 SFA 晚于 cat 3µs §34.2 |
| 5 | 设备执行顺序 cat → SFA → bmm | **kernel 级 trace** §34.2 |
| 6 | cat 执行早于我们 kernel 提交/执行 3.65/15.66 ms | 同上 |
| 7 | 覆盖只发生 1 次 | cat 只在 layer0 用 A；之后 A 被我们占 74240、剩 73216 不够 147456 §33.3 |
| 8 | 载体是 query buffer | `QW_FIX`（cat 输出改常驻）→ bug 消失 §30.1 |
| 9 | 三种修复有效 | A 10/10、B 3/3、C 4/4 |

### 34.5 一句话

> profiling 显示：**cat 在 89224.060 执行（写 A），SFA 在 3µs 后读 A（正常），我们的 kernel 到 89239.718 才执行（读 A+72，已被 cat 覆盖）** ——
> 三 kernel 同址、设备顺序与推断一致，**写方是 cat**，实锤。

---

## 35. ★★ torch profiler（`--profiler-config`）+ msprof export + Insight 可视化的完整用法与实锤

### 35.1 为什么之前 `/start_profile` 返回 404

`vllm/entrypoints/serve/profile/api_router.py:attach_router()`：

```python
profiler_config = getattr(app.state.args, "profiler_config", None)
if profiler_config is not None and profiler_config.profiler is not None:
    app.include_router(router)          # ← 只有配了 profiler 才挂 /start_profile
```

**所以必须传 `--profiler-config`**（用户给的方式正确）：

```bash
vllm serve <model> ... \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/path/prof","torch_profiler_with_stack":true}'
# 然后： POST /start_profile → 发请求 → POST /stop_profile
```

实测：`/start_profile` → **200**；`/stop_profile` → **500**，日志原因：

```
profiler.py: Incorrect schedule: Stop profiler while current state is RECORD
             which may result in incomplete parsed data.
```

（`start` 后立刻 `stop` 会踩这个 schedule 警告；数据仍完整落盘，只是自动导出没跑。**规避**：start 后多等几秒、或多发一次请求再 stop。）

### 35.2 采集产物 + msprof export（Insight 可直接打开）

```
prof3/dp0_pp0_tp1_..._ascend_pt/
├── FRAMEWORK/                      # torch 侧 op_range / python_tracer（3.1 GB 总量）
└── PROF_000001_.../                # CANN 原始 profiling（host/ + device_N/）
```

导出（把原始数据转成 Insight 用的 CSV/JSON）：

```bash
msprof --export=on --output=<...>/PROF_000001_...
# → PROF_000001_.../mindstudio_profiler_output/
#     op_summary_*.csv  op_statistic_*.csv  task_time_*.csv  communication_statistic_*.csv
```

- **MindStudio Insight 可直接打开这个 `mindstudio_profiler_output/`（或整个 `*_ascend_pt` 目录）**；
- 容器里**没有** `msinsight` CLI（`which msinsight` 为空），所以本机是用 `msprof --export` + 脚本解析（`parse_tasktime.py`）。

### 35.3 用导出的 `task_time` 验证时间线（首请求，逐层）

`task_time_*.csv`（239,407 行）里筛出三个 kernel，按 `task_start` 排序（相对 ms）：

| start_ms | dur_us | kernel | 说明 |
|---|---|---|---|
| **137.673** | 3.5 | `ConcatD_ac0081…`（cat） | **写 query = A** |
| **137.772** | 23.8 | `KvQuantSparseFlashAttention`（SFA） | 读 A（正确 query） |
| **137.845** | 5.0 | `batch_matmul_transpose_0`（bmm） | 读 A+72（已被 cat 覆盖） |
| 139.660 / 139.710 | 5.5 / 2.5 | cat ×2 | 下一层 |
| 140.540 | 2.8 | cat | |
| 140.572 | 24.0 | SFA | |
| 140.604 | 5.0 | bmm | |
| 141.657 / 141.667 / 142.643 | | cat ×3 | |
| 142.673 / 142.711 | 23.0 / 5.2 | SFA / bmm | |
| … | | | 每层都是 **cat → SFA → bmm** |

**结论**：
1. **设备执行顺序逐层都是 `cat → SFA → bmm_trans`**（与 §34 的 msmemscope 结论**完全一致**）；
2. layer0 里三者首尾相接（137.673 → 137.772 → 137.845，间隔 ~100 µs）⇒ 它们在**同一条 stream 上按序执行**；
3. 因此 cat 的写（写 A）一定在 bmm 读 A+72 之前完成 ⇒ **覆盖关系 = cat 覆盖 tiling**，SFA 只是中间读一次正确数据。

### 35.4 两套独立 profiling 互证

| 工具 | 采集内容 | 结论 |
|---|---|---|
| **msmemscope**（§34） | kernel LAUNCH（host）+ EXECUTE（device） | cat 89224.060 → SFA 89224.063 → bmm 89239.718 |
| **torch profiler + msprof export**（本节） | `task_time`（device 逐 kernel） | cat 137.673 → SFA 137.772 → bmm 137.845，逐层同序 |

两套工具、两种数据源，给出**同一个顺序**：`cat → SFA → bmm_trans`。

### 35.5 用法小结（推荐流程）

```bash
# 1) 启动时挂 profiler
vllm serve ... --profiler-config '{"profiler":"torch","torch_profiler_dir":"/path/prof","torch_profiler_with_stack":true}'
# 2) POST /start_profile（返回 200）→ 发请求 → 等 3~5s → POST /stop_profile
# 3) 导出（Insight 可读）
msprof --export=on --output=<...>/PROF_000001_...
# 4) 打开 mindstudio_profiler_output/（MindStudio Insight）或用 task_time_*.csv 脚本解析
```

---

## 36. 全仓静态审计：同类反模式只有 2 处（生产代码）

### 36.1 审计口径

在 `csrc/` 下（排除 `third_party/`、`examples/`、`test_*`）搜索三类信号：

| 信号 | 含义 |
|---|---|
| `static auto ... at::empty(...)` + `global_tiling_data` | **池内常驻**设备 buffer |
| `aclrtMemcpy(`（非 Async） | **host 同步**写设备内存（不参与 stream 排序） |
| `at::from_blob(device_ptr, ...)` | 把设备地址当 CPU 张量传给 kernel（裸指针） |

### 36.2 结果：生产代码命中 2 处（三信号齐全）

| # | 位置 | 状态 |
|---|---|---|
| 1 | `csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h:111` | ✅ **本次已修（方案 C）** |
| 2 | `csrc/mla_preprocess/op_host/mla_preprocess.h:725`（写入在 729 行） | ⚠️ **同款未修，建议一并改** |

`mla_preprocess` 的代码与修复前完全同构：

```cpp
static auto global_tiling_data = at::empty({tilingSize * MAX_SUPPORT_TOKEN_NUMS}, ...device(...));
...
aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * bIndex), tilingSize, &tilingData, tilingSize,
            ACL_MEMCPY_HOST_TO_DEVICE);
at::Tensor tiling = at::from_blob(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * bIndex), tilingSize, at::kByte);
```

其余 `aclrtMemcpy(` 命中都在 `third_party/catlass/examples/`、`csrc/attention/.../examples/`、`csrc/scripts/opgen/template/.../examples/`、`csrc/build/binary/...`（示例/测试/生成物），**不在生产调用路径**。

### 36.3 建议补丁（未应用、未验证）

`artifacts/fix_mla_preprocess_tiling.proposed.patch` —— 与方案 C 同构（`static` 设备 buffer 不变，
host 源改常驻 `std::vector`，写入改成 `dev_slot.copy_(...)` 入队异步）。
应用后需重新构建 + 冷启动验证（mla_preprocess 走的是另一条分支，本次环境未触发，故未实测）。

### 36.4 顺带发现的第二个上游隐患（`EXEC_NPU_CMD` 的 workspace）

见 §27.2 / `op_api_common.h`：`workspace_tensor` 是宏内局部变量，宏退出即释放，
而延迟任务之后仍在写 `workspace_addr` —— **use-after-free**，影响所有 `workspace_size != 0` 的 aclnn 算子。
本次不是它导致的（`WORKSPACE` 看护 0 命中），但风险真实存在。

---

## 37. 下午补充：稳定性补轮 + 性能实测 + 静态审计（结论与推荐调整）

### 37.1 稳定性补轮（方案 C）

`planC_r5 … planC_r9` 五轮冷启动全部 `JUDGE=OK` ⇒ **方案 C 累计 9/9**。

### 37.2 性能实测（固定 prompt、max_tokens=64、串行 5 次取均值）

| 构建 | 轮次 | AVG total | tok/s |
|---|---|---|---|
| 方案 A（`aclrtMalloc`） | r1 / r2 | 18.365s / 19.658s | 3.48 / 3.26 |
| 原始（buggy） | r1 / r2 | 19.163s / 19.483s | 3.34 / 3.28 |
| 方案 C（入队异步 copy） | 单轮 | 20.577s | 3.11 |
| 原始（buggy） | 单轮 | 18.869s | 3.39 |

- **A vs 原始（交替两轮，抵消漂移）**：A 平均 19.01s / 3.37 tok/s；原始 19.32s / 3.31 tok/s
  ⇒ **方案 A 无性能回归**（差 1.6%，噪声内）；
- **C vs 原始（非交替单轮）**：C 慢约 **9%**。
  方向可信（系统漂移会让"后测"更慢，而原始是后测却更快），但**建议后续做 A/C 交替复测**再定量；
  机理上合理：每个 token 有 78 次 op 调用，每次多一个入队的小拷贝任务。

### 37.3 推荐调整

| 场景 | 推荐 |
|---|---|
| **默认（追求无性能代价 + 最稳）** | **方案 A（`aclrtMalloc` 常驻）**：10/10 通过、性能持平 |
| 必须把 buffer 留在 PyTorch 池内（账本/统计要求） | 方案 C：9/9 通过，接受可能的个位数性能代价 |
| 不想常驻 | 方案 B（3/3，性能未测） |

### 37.4 静态审计结果（生产代码只有 2 处同款反模式）

| # | 位置 | 状态 |
|---|---|---|
| 1 | `csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h:111` | ✅ 已修 |
| 2 | `csrc/mla_preprocess/op_host/mla_preprocess.h:725`（写入 729 行） | ⚠️ 同款未修，建议按方案 C 改（`artifacts/fix_mla_preprocess_tiling.proposed.patch`，未验证） |

其余 `aclrtMemcpy(` 命中均在 `third_party/`、`examples/`、`build/binary/` 等非生产路径。

### 37.5 终态

容器已切到**推荐终态：方案 A + RunOpApiV2**（`.so` md5 `9fbc4a3f…`），最后一轮冷启动 `JUDGE=OK`；
进程已清、8 卡 OK；仓库改动只剩两处补丁；`ms_fix/ms_fixop` 大 dump 已清理。

---

## 38. ★★★ profiling 看不到"读写顺序"，但可以做到逐字节实锤（本节回答"读写顺序怎么证"）

### 38.1 先讲清楚：profiling / msmemscope **不能**直接给"读写内存顺序"

| 数据源 | 有 | 没有 |
|---|---|---|
| `msmemscope --level=1 --events=launch`（kernel 级） | kernel 名、`KERNEL_LAUNCH`/`EXECUTE_START/END` 时间戳 | **没有地址**（`Ptr` 列只在 MALLOC/FREE 行有值）、**没有读/写标记** |
| torch profiler + `msprof export`（`task_time_*.csv`） | kernel 名、device 起止时间 | 同上 |
| `msmemscope --events=access`（访问级） | 本应能给出 kernel 读写地址 | **26.0.0 版本不产出 access 事件**（实测） |

⇒ 所以"谁读了谁写了哪段内存"**不能靠 profiling 直接读出来**。我们用的是**四条独立证据的组合**（下面 38.2），最后一条是**逐字节内容比对**，等价于实锤。

### 38.2 证明"cat 写了我们的 tiling"的四条证据

**① 地址同一性（谁和谁共用一段内存）**

- 逐调用 `memory_snapshot`：地址 A 先是 `inactive / 147456`（cat 的 query 块被释放）→ 下一调用变成我们的 `74240 / active_allocated`（切分复用）；
- `qdump`：`torch.cat` 产出的 `query.data_ptr() = 0x12c1cf4bc200`（= 我们的块基址，8 rank 一致）；
- C++ 看护：SFA 的 `arg#0(query)` 也指向 `0x12c1cf4bc200`。

**② 写入窗口（什么时候被改的）**

两点校验：`AT_CALL ok=1`（我们刚写完、内容正确）→ `AT_LAUNCH ok=0`（kernel 下发前已被改）
⇒ 覆盖发生在"我们写完之后、kernel 读之前"。

**③ 排除法（谁不可能写）**

- SFA：`opApiFunc` 前后**整块 73728B 比对** `WROTE=NO diff=0`（8/8）⇒ 只读；
- `EXEC_NPU_CMD` 的 workspace：地址看护 0 命中；
- 所有 aclnn 算子的张量参数：只有 SFA 的 query 重叠，且只读。

**④ 逐字节内容比对（本次新增，直接证据）**

在 `device_op.py` 里对 cat 的输出做**异步 D2D 快照**（不 sync host，避免把竞态消掉）：

```python
buf.copy_(q.view(torch.uint8).flatten()[72:144])   # 只拷与 tiling 槽位(m=2→slot1=+72)重叠的那 72B
```

同一轮（buggy 构建、`req1='!!!!!!!!!!'`）实测：

```
快照 query[72:144] (call#0, ptr=0x12c1cf4bc200):
  3127523979, 3129424535, 3120642564, 971585541, 963852921, 960838144, 974666024, 3104324193, ...

AT_LAUNCH 读到的 tiling 槽位 (call#0):
  3127523979, 3129424535, 3120642564, 971585541, 963852921, 960838144, 974666024, 3104324193, ...
```

⇒ **逐字节完全相同**：kernel 下发时，我们 tiling 槽位里躺着的就是 **`torch.cat` 输出的那 72 字节**。
这就是"cat 写进了我们的 tiling"的**直接证据**，不依赖任何推断。

### 38.3 附赠的第五个证据：插一个 host 同步，bug 就消失

同一套探针，如果在 cat 之后**同步读回**（`.cpu()`，会 sync stream）：

| 探针形式 | `AT_LAUNCH` | `req1` |
|---|---|---|
| 异步 D2D 快照（不 sync） | `ok=0`（被覆盖） | `!!!!!!!!!!` |
| 同步 D2H 读回（sync） | `ok=1`（未被覆盖） | 正常 |

⇒ 只要在"cat 写"和"我们的 tiling 写"之间插一个同步，竞态就消失 —— 反过来证明**这两次写之间存在竞态**。

### 38.4 结论

> profiling 只能证明**执行顺序**（cat → SFA → bmm）；
> "读写内存的顺序"是靠 **地址同一性 + 写入窗口 + 排除法 + 逐字节内容比对 + 因果干预** 五条证据链锁定的，
> 其中**逐字节比对**（38.2④）是直接证据：tiling 槽位在下发时刻的内容 == `torch.cat` 输出的对应字节。

> 踩坑记录：第一次做内容比对时读的是 `query[0:72]`，而 tiling 槽位在 `query[72:144]`（m=2 → slot1 = +72），
> 偏移不对导致"看起来不匹配"。修正偏移后逐字节一致 —— **做内容比对一定要对齐 slot 偏移**。

---

## 39. 全量"陈旧描述符"审计（静态，可复现脚本）

> 目标：找出所有"把**短命张量**传给**延迟执行**的自定义算子"的调用点 —— 这是本次 bug 的风险面。

### 39.1 C++ 侧：`EXEC_NPU_CMD` 调用点（`audit_exec_args.py`）

```
EXEC_NPU_CMD 调用点总数: 60
含"临时表达式"入参的调用点: 2
  /mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h:41  aclnnDispatchFFNCombine
  /mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h:56  aclnnDispatchFFNCombineW4A8
      - x_active_mask.has_value() ? x_active_mask.value() : at::Tensor()
```

- 两处都是**三元表达式返回引用**（`optional::value()` 返回内部张量的引用），不是新临时对象 ⇒ **安全**；
- 其余 58 处入参都是命名变量 ⇒ C++ 侧的风险面**基本为零**。

### 39.2 Python 侧：自定义算子调用点（`audit_py_calls.py`）

按"实参是否为内联临时表达式"分类：

```
含内联临时实参的调用点: 47   （其中含【新分配】临时量 = 高风险: 21）
```

**高风险（临时张量会新分配显存，调用返回后立即释放）—— 21 处，示例：**

| 位置 | 算子 | 临时实参 |
|---|---|---|
| `attention/dsa_v1.py:827, 1058` | `npu_vllm_quant_lightning_indexer_metadata` | `clone(...)` |
| `attention/context_parallel/dsa_cp.py:881` | 同上 | `clone(...)` |
| `attention/mla_v1.py:1673,1674,1756` | `maybe_all_gather_and_maybe_unpad` | `.contiguous()` |
| `attention/sfa_v1.py:1679,1706,1734` | 同上 | `hidden_states.contiguous()` |
| `spec_decode/llm_base_proposer.py:1423,2034,2039,2044,2048` | `npu_copy_and_expand_eagle_inputs` / `maybe_all_gather…` | `.to(...)` / `.contiguous()` |
| `ops/fused_moe/moe_comm_method.py:310,330` | `dispatch_ffn_combine` / `dispatch_gmm_combine_decode` | `topk_weights.to(...)` |
| `ops/gdn.py:345`、`device/device_op.py:349,1069` | `npu_recurrent_gated_delta_rule` / `mla_preprocess` / `npu_fused_gdn_gating` | `.to(...)` / `torch.tensor(...)` |
| `_310p/ops/fla/gdn_310.py:133` | `npu_recurrent_gated_delta_rule_310` | 4× `.contiguous()` |

**低风险（仅视图/共享 storage，底层张量通常仍被持有）—— 26 处**（`.view()`/`.unsqueeze()`/`.squeeze()` 等）。

### 39.3 审计的边界（重要）

1. 该脚本只能发现**内联临时表达式**；
   **本次的真实案例（`query = torch.cat(...)` 先赋给局部变量、函数返回即释放）静态上查不出来** ——
   所以 21 处是**风险面的下界**，不是全部；
2. 因此还需要**运行时看护**（本次的 `BMT_WATCH` 思路）：
   在延迟任务的执行时刻，把每个张量实参的 `[ptr, ptr+bytes)` 与"当前分配器块表"比对，
   若该地址已不属于当初那个张量（块起始/大小不一致）→ 判定为陈旧描述符并打印算子名+参数序号。

### 39.4 结论

- C++ 侧：60 个 `EXEC_NPU_CMD` 调用点，**无**新临时对象传入（2 处为引用三元）⇒ 干净；
- Python 侧：**21 处**把"新分配的内联临时张量"直接喂给延迟执行的自定义算子 ⇒ 同类风险面，
  建议按"先在局部变量里持有、调用后再释放"或"让 adapter 持有张量引用"的方式收敛；
- 最危险的形态（本次踩到的）是"局部变量 + 函数返回即释放"，静态查不出 ⇒ 需要运行时看护兜底。

---

## 30. `query = torch.cat([ql_nope, q_pe], dim=-1).contiguous()` 是什么操作？为什么必然新分配？

### 30.1 两个输入从哪来（`sfa_v1.py:_q_proj_and_k_up_proj`）

```python
q_nope, q_pe = (
    self.q_proj(x)[0]                                     # (B, N, 576) 连续，新分配
      .view(-1, self.local_num_heads, self.qk_head_dim)   # view
      .split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)   # 512 / 64
)
q_nope = q_nope.transpose(0, 1)                           # view
ql_nope = torch.bmm(q_nope, self.W_UK_T)                  # (N,B,512) 新分配
return ql_nope.transpose(0, 1), q_pe                      # ← 两者都是【非连续 view】
```

| 张量 | 形状 | 是否连续 | 来源 |
|---|---|---|---|
| `ql_nope` | (B, N, 512) | ❌ 非连续 | `bmm` 输出的 **transpose(0,1)** 视图（stride 顺序被交换） |
| `q_pe` | (B, N, 64) | ❌ 非连续 | `q_proj` 输出（宽 576）的**尾部 64 列切片**（行 stride 仍是 576） |

### 30.2 为什么 `torch.cat` 必然新分配

1. **`cat` 不是 view 操作**：输出每个元素来自两个不同 buffer，
   无法用"base + stride"表达，因此**必然 materialize 一块新的连续内存**（147456 B = 2×64×576×2）。
2. 而且两个输入都**非连续** → 不能整块 memcpy，只能**逐元素 gather 拷贝**（这也是它的一点性能代价）。
3. `.contiguous()` 在这里是 **no-op**：`cat` 的输出本来就是连续的，这一句只是防御性写法
   （若上游换成 `cat(...).transpose(...)` 才会真的再拷一次）。

### 30.3 为什么非要拼这一下

aclnn 的 `aclnnKvQuantSparseFlashAttention` 需要**单一连续的 `query`**（TND layout，一个 buffer，head_dim=576 连续排列），
而上游天然是**两块分离**的：`ql_nope`（来自 bmm）与 `q_pe`（来自 q_proj 的切片）。所以必须 materialize 一次。

### 30.4 这对本 bug 意味着什么

- `query` 是 `execute_kv_quant_sparse_flash_attention` 的**局部变量**，SFA 调用返回后立刻被 Python 释放；
- 这块 147456 B 的块随即回到池里 → 被我们 `_v_up_proj` 的 `static at::empty(73728)` **切分复用**（§23/§24 快照）；
- 而 SFA 的 aclTensor 描述符只存了 `query` 的**地址**、不持有张量 → 队列线程稍后执行时就是**陈旧指针**（§19 看护实锤）。

**所以 `cat` 本身不是 bug**，它只是"制造了一块 147456 B 的短命缓冲"，正好被我们复用了。

### 30.5 可选的优化（能顺带消掉这类隐患）

1. **让上游直接产出拼接后的布局**：把 `q_proj`/`bmm` 的输出写进一个预先分配好的 576 宽 buffer 的前 512 列，
   RoPE 结果原地写后 64 列（vllm-ascend 里已有 `inplace_partial_rotary_mul` 这种原地写法可参考）→ **省掉 cat**；
2. **`torch.cat(..., out=preallocated)`** 复用常驻 buffer（注意 out 的形状/连续性要求）；
3. 至少要意识到：这种"短命临时量"在 TASK_QUEUE 下会被延迟任务以裸指针引用，
   真正稳的做法还是**在 torch_npu 侧让 `EXEC_NPU_CMD` 持有输入引用**（§26.4）。

---

## 40. ★★ 收尾：方案 C 的机制取证（两点校验）+ 交替性能测量

### 40.1 机制取证：方案 C 下"下发时刻 tiling 仍正确"

同一套两点校验（`AT_CALL` = 写完立即回读；`AT_LAUNCH` = kernel 下发前回读），跑在**方案 C 构建**上：

```
方案 C 构建（入队异步 copy_）：
  [BMT_2P] call#0 AT_CALL   ok=1 w=64,2,512,256,16,256,256,1
  [BMT_2P] call#0 AT_LAUNCH ok=1 w=64,2,512,256,16,256,256,1     ← 未被覆盖 ✓
  req1 = '1.  **识别核心实体与问题：'                              ← 正常 ✓

原始构建（host 同步 memcpy）：
  [BMT_2P] call#0 AT_CALL   ok=1 w=64,2,512,256,16,256,256,1
  [BMT_2P] call#0 AT_LAUNCH ok=0 w=954644740,...                  ← 已被覆盖 ✗
  req1 = '!!!!!!!!!!'                                             ← 乱码 ✗
```

⇒ **同一块地址**（cat 输出块，`0x12c1cf4bc200`），方案 C 把"tiling 写"排到 cat 的写之后、kernel 读之前，
所以下发时刻内容正确 —— **这就是方案 C 的修复机制，实锤**（原始实现下同样的探针读出 `ok=0`）。

### 40.2 交替性能测量（C vs 原始，各两轮，抵消漂移）

| 构建 | r1 | r2 | 均值 | tok/s 均值 |
|---|---|---|---|---|
| 方案 C | 20.534s | 20.290s | **20.412s** | 3.135 |
| 原始（buggy） | 19.154s | 19.639s | **19.397s** | 3.30 |

⇒ **方案 C 比原始慢 5.2%**（20.412 / 19.397 = 1.052）。
（对照：方案 A 与原始交替测量为 19.01s vs 19.32s ⇒ **A 无回归**。）

### 40.3 三种方案的最终定论

| 方案 | 稳定性 | 性能（vs 原始） | 结论 |
|---|---|---|---|
| **A：`aclrtMalloc` 常驻** | **10/10** | **持平**（19.01 vs 19.32，噪声内） | ✅ **默认推荐** |
| **C：池内 static + 入队异步 copy** | **9/9** | **慢 5.2%**（20.41 vs 19.40） | 仅在"必须留在池内"时用 |
| B：每次 `at::empty` + `copy_` | 3/3 | 未测（预期同 C 量级或更差） | 备选 |

机理上也能解释：C 让每个 token 的 78 次 op 调用各多一个入队小拷贝任务；A 完全不改写入路径，只是换了分配方式。

---

## 41. ★ 更正：msmemscope 26.0.0 **能**产出 `access` 事件（但覆盖不全）

### 41.1 之前的结论错了，正确用法是

```bash
# ✗ 我之前用的：只列 access / 或 level=1 → 只有 MALLOC/FREE，没有 ACCESS
# ✓ 实际可用：
msmemscope --level=0 --events=alloc,free,launch,access --device=npu:0 \
           --output=<dir> --data-format=csv <app>
```

实测（512×512 matmul 微基准）：`ACCESS 12` 条，形如

```
62,ACCESS,WRITE,torch._ops.aten.sum.default,<ts>,...,0x000012c081380600,
   "{allocation_id:34,addr:0x000012c081380600,size:2,type:PTA,dtype:torch.float16,shape:torch.Size([])}"
```

⇒ 提供 **读/写标记（READ/WRITE）+ 算子名 + 地址 + {allocation_id, size, dtype, shape}**。

### 41.2 但对本次问题**不够用**：覆盖是部分的

在 buggy 构建上采一个完整首请求（`req1='!!!!!!!!!!'`，tiling base `0x12c1cf4bc200`）：

| 指标 | 实测 |
|---|---|
| 总行数 | 5,222,776 |
| ACCESS 事件 | **90,759**（53 种算子） |
| 我们的自定义算子（`batch_matmul_transpose`）的 ACCESS | **0** |
| SFA（`kv_quant_sparse_flash_attention`）的 ACCESS | **0** |
| `aten.cat` 的 ACCESS | **3**（整个请求只有 3 条） |
| 恰好落在 tiling 槽位（base+72）的事件 | **0** |

⇒ **自定义 AscendC kernel 不在 access 追踪范围内**，`aten.cat` 也几乎没有被采到。
所以 access 事件**不能**替代"地址同一性 + 写入窗口 + 排除法 + 逐字节比对 + 因果干预"那条证据链。

### 41.3 顺带又验证了一次"地址来源"

块内命中的 18 条 `aten.copy_` 写，其 `allocation_id=8323`：

```
MALLOC 0x12c1cf498c00 size=524800   ← 权重量化缓冲（w4a8.py:453 get_dynamic_quant_param_modelslim）
FREE   0x12c1cf498c00 size=524800   ← process_weights_after_loading_modelslim
```

我们的 tiling base `0x12c1cf4bc200` = 该缓冲 base + `0x13600`（79360），落在 524800 范围内
⇒ **独立复现了"我们的 tiling 块是从权重量化缓冲释放后的空洞里切出来的"**（与最早那次 msmemscope 观察一致）。
（这 18 条写发生在该缓冲存活期间，即我们块诞生之前，与覆盖无关。）

### 41.4 要不要升级新版本？

- **不需要**：`access` 在 26.0.0 已可用，缺的是"自定义 kernel 的访问追踪"；
- 若确实要完整访问轨迹，更现实的路线是 **`mssanitizer -t racecheck`**（检测同一地址上的跨 kernel 读写竞态），
  或等 CANN 新版本对自定义算子开放 kernel 级 access（本次未验证新版本能力，不做断言）。

---

## 42. 用户提议的方案 D（`at::empty` + `aclrtMemcpyAsync`）实测：**不推荐**

### 42.1 命题

> "PyTorch 缓存分配器是按 stream-ordered 假设设计的，`aclrtMemcpyAsync` 可以让写进入 stream —— 这才是根因所在。"

**前半句完全正确**（§28/§40 已用方案 C 证明：让写进入 stream 就修好了）。
本节验证"**每次 `at::empty` + `aclrtMemcpyAsync`**"这个具体实现。

### 42.2 实现（`fix_tiling_asynccopy.py`）

```cpp
auto tiling_tensor = at::empty({tilingSize}, ...device(...));          // 每次现申请
static void *host_tiling_base = nullptr;                               // 固定内存、按槽位分片
if (!host_tiling_base) aclrtMallocHost(&host_tiling_base, tilingSize * MAX_CAPTURE_NUM);
std::memcpy(host_tiling_src, &matmulTilingData, tilingSize);
aclrtMemcpyAsync(tiling_tensor.data_ptr(), tilingSize, host_tiling_src, tilingSize,
                 ACL_MEMCPY_HOST_TO_DEVICE, c10_npu::getCurrentNPUStream().stream(false));  // 进 stream
return std::make_tuple(tiling_tensor, blockDim);                       // 真张量（生命周期由 lambda 持有）
```

### 42.3 三次尝试的结果

| 版本 | 问题 | 结果 |
|---|---|---|
| D v1 | host 源共用一个 72B 缓冲，异步拷贝未完成就被下一次覆盖 | ❌ 500 / AI Core Error |
| D v2 | 修成按槽位分片（同 m 内容相同） | ❌ 仍然 500 / AI Core Error |
| D v3 | 再修：返回**真张量**（v1/v2 返回的是 `from_blob` 视图，不持有存储 → 函数返回即释放） | ❌ 仍然 500 / AI Core Error |

**v3 的失败点在 SFA 侧**，不是我们算子：

```
EZ9999: ============ tiling入口 ============ [kv_quant_sparse_flash_attention_tiling.cpp:1672]
aicore error, error code = 0x200000000, mte error info: 0xb1000000ef ...
```

### 42.4 为什么 D 比 B 差（关键对照）

方案 B 与方案 D 的唯一差别是"写怎么进 stream"：

| 方案 | 写入方式 | 结果 |
|---|---|---|
| **B**：每次 `at::empty` + **`copy_`**（入队） | 走 torch_npu **任务队列** → 与其它算子任务同 FIFO | ✅ 3/3 通过 |
| **D**：每次 `at::empty` + **`aclrtMemcpyAsync`**（主线程直提） | 直接提交到 stream，**绕过任务队列** | ❌ 崩溃（3 次尝试） |

⇒ **在 TASK_QUEUE 下，"写进入 stream"还不够，必须"写进入同一条队列"。**
因为 kernel 是**消费线程**提交到 stream 的，主线程的 `aclrtMemcpyAsync` 会**抢在已入队的任务之前**提交，
造成提交顺序与入队顺序不一致（这正是 §26 说的"不守规矩的写"的另一种形态）。

### 42.5 与方案 A 的对比（最终结论）

| 维度 | **方案 A（`aclrtMalloc` 常驻）** | 方案 D（`at::empty`+`aclrtMemcpyAsync`） |
|---|---|---|
| 修复机制 | **地址隔离**：tiling 不在池里，任何陈旧指针都指不到 | 试图用"写有序"解决 |
| 稳定性 | **10/10** 冷启动通过 | ❌ 3 次尝试全部崩溃（AI Core Error，崩在 SFA） |
| 性能 | **与原始持平**（19.01s vs 19.32s） | 无法测（跑不起来） |
| 地址搅动 | **无**（一块固定池外内存） | 每 token 78 次小分配 → 加剧地址复用（正是本病根） |
| 复杂度 | 41 行、单点改动 | 需处理 host 源常驻/分片、张量生命周期、队列 vs stream 顺序 |
| 风险 | 池账本看不到（72KB，可忽略） | 队列/stream 顺序陷阱，易复发 |

**结论：方案 A 明显更好。** 若要"按 stream-ordered 契约写"，请用**方案 C（`copy_`，入队）**，不要用裸 `aclrtMemcpyAsync`。

### 42.6 一句话

> 你的诊断对（"写没进 stream 是根因"），但**具体实现要"进队列"而不是"进 stream"**；
> 而且从工程结果看，**方案 A（把 buffer 移出池）比"每次现申请 + 异步写"更稳、更快、更简单** ——
> 前者消除了"地址被复用"这个病根，后者只是把"我们这次写"排到了正确位置，地址复用的问题依旧存在（SFA 就是被它坑崩的）。

---

## 43. 把顺序彻底讲清楚：tiling 写 ≠ 我们的 kernel（两者隔了 10+ ms）

### 43.1 关键误解

> "cat 在 device 侧的调用在 tiling 后面吗？不可能啊"

**把"tiling 写"和"我们的 kernel 执行"当成同一时刻了。** 实际是三个不同时刻：

| 事件 | 是什么 | 何时发生 |
|---|---|---|
| **tiling 写** | **host 侧 `aclrtMemcpy`**（同步 H2D，**不是 kernel**） | 在我们算子被调用的瞬间，**立即落地** |
| **我们的 kernel 执行** | 设备侧 kernel | 在 tiling 写之后 **~10–15 ms**（host 领先量） |
| **cat 的 kernel 执行** | 设备侧 kernel（早就在 host 侧提交过） | 落在这两者**之间** |

### 43.2 实测时间戳（msmemscope kernel 级，buggy 构建，首请求 layer0）

| rel_ms | 事件 | 线程 |
|---|---|---|
| 89215.712 | host **提交** cat kernel（aten 算子，**不进 task queue**） | 主线程 |
| 89219.719 | host **提交** SFA kernel（`EXEC_NPU_CMD` 入队后由消费线程提交） | 消费线程 |
| ~89220–89227 | **host 执行 tiling 写（`aclrtMemcpy`，立即落地）** | 主线程 |
| **89224.060** | **设备执行 cat kernel → 写 A（含 A+72）→ 覆盖刚写的 tiling** | 设备 |
| 89224.063 | 设备执行 SFA kernel（读 A，读到正确的 query） | 设备 |
| 89227.709 | host **提交** 我们的 kernel | 消费线程 |
| **89239.718** | **设备执行我们的 kernel → 读 A+72（已是 cat 的数据）** | 设备 |

⇒ **cat 的 kernel 执行（89224.060）确实在"tiling 写"之后，但在"我们的 kernel 执行"（89239.718）之前。**
所以"cat 在 tiling 后面"不矛盾 —— 它是在**我们的 kernel 之前**、**我们的 host 写之后**。

### 43.3 为什么 cat 的 kernel 会排在 tiling 写之后

因为**host 比设备快**：

- 89215.7 主线程就把 cat kernel 提交了，但**设备当时还在忙**（前一层/前一批任务），cat kernel 要等到 89224.06 才真正执行；
- 这中间 8 ms 里，主线程已经跑到 `_v_up_proj`，用 `aclrtMemcpy` 把 tiling 写进去了（tiling 写不需要等设备，立即完成）；
- 于是设备执行 cat kernel 时，看到的内存里**已经有我们的 tiling** → 直接覆盖。

### 43.4 "两段"到底指什么

- **task queue 只影响"入队的算子"**（SFA、我们的算子）：它们由**消费线程**稍后提交到 stream；
- **`cat` 是 aten 算子，不进 task queue**：主线程调用时**直接提交** kernel；
- 所以"两段"不是 cat 和 SFA 分两段，而是"**入队算子（延迟提交）** vs **非入队算子（立即提交）**"两条路径 ——
  这正是"提交顺序 ≠ 执行顺序"的来源，也是 tiling 写（host 立即）能插到 cat 执行之前的根本原因。

### 43.5 一句话

> **顺序是：tiling 写（host，立即）→ cat kernel 执行（设备）→ 我们的 kernel 执行（设备）。**
> 覆盖者（cat）夹在"我们的写"和"我们的读"之间，所以能覆盖；而它之所以能夹进来，
> 是因为 cat 的 kernel 早在 host 侧提交、设备却迟迟没执行，而我们的 tiling 写是 host 同步、立即落地的。

---

## 44. `mssanitizer -t racecheck` 实测：本环境不可用

```bash
mssanitizer -t racecheck --kernel-name=batch_matmul_transpose bash serve_under_ms.sh
```

结果：

- 日志里出现 **6203 次** `WARN: racecheck is not supported on the kernel that without '--cce-enable-sanitizer' compiler option, thus it's temporarily ignored.`
- 每个 kernel 都只有 `Sanitizer finished on kernel . No error detected.`（kernel 名都是空的 ⇒ 一个都没真正检查）；
- 构建侧确认：`csrc/` 的 CMake/setup 里**没有** `--cce-enable-sanitizer`，我们的 kernel 也没有该选项。

原因：**racecheck 依赖编译期插桩**，只对用 `--cce-enable-sanitizer` 编译过的 kernel 生效；
而参与这条链路的 `ConcatD`（cat）、`KvQuantSparseFlashAttention`（SFA）都是 **CANN 内置 kernel，无法重编**。

⇒ **racecheck 在本环境不可行**（不是参数问题，是插桩缺失）。
对比：`memcheck` 不依赖插桩，之前跑通过（3008 kernel / 192 次算子 / 0 错误，证明我们 kernel 无越界）。

可行替代（按性价比排序）：
1. `memcheck`（已验证可用，查越界/UAF）；
2. `msmemscope --events=...,access`（部分覆盖，见 §41）；
3. 自建指针看护 + 逐字节内容比对（本次定案用的就是这条，见 §38）。

---

## 45. 基础澄清：host 能不能写 device 内存？`aclrtMemcpy` 到底做了什么

### 45.1 host **不能**直接解引用写 device 内存

device 显存（HBM）不在 CPU 的地址空间里（除非专门做 host-mapped/UVA 映射）。
所以 host 想改 device 内存，只有三条路：

1. **runtime 拷贝 API**：`aclrtMemcpy` / `aclrtMemcpyAsync`（host 内存 ⇄ device 内存）；
2. **通过 kernel**：让设备上的 kernel 去写；
3. **host 映射内存**（`aclrtHostRegister`/UVA，本场景未用）。

我们 tiling 用的是第 1 条：`aclrtMemcpy(dst_device, src_host, 72, ACL_MEMCPY_HOST_TO_DEVICE)`。

### 45.2 `aclrtMemcpy`（同步版）的语义

- **谁在搬数据**：CANN runtime 驱动 DMA 引擎（或 CPU 辅助）把 host 内存的 72 字节搬到 device 显存；
- **何时返回**：**等这次拷贝真正完成后**才返回（host 阻塞）⇒ 返回时 device 内存里**已经是新数据**；
  证据：我们写完立刻 D2H 回读（`AT_CALL`）得到的是正确 tiling（`ok=1`）；
- **与 stream 的关系**：**不参与 compute stream 的排序** —— 它不会等流上已排队的 kernel，流上的 kernel 也不会等它。
  证据：`aclrtMemcpy` 返回后，**更早提交的 cat kernel 才执行**，并覆盖了我们刚写的数据（`AT_LAUNCH ok=0`）。
  如果它会"先排空流再拷贝"，cat 就会在我们写之前执行，就不会被覆盖 —— 实际不是。

⇒ **一句话：`aclrtMemcpy` 是"host 侧同步、但流上无序"的写。**
"同步"只保证"返回时数据已到"，**不保证**"在设备上按什么顺序发生"。

### 45.3 四种写法的对照（这是本 bug 的核心表）

| 写法 | 谁搬数据 | 返回时数据到了吗 | 与 compute stream 的顺序 |
|---|---|---|---|
| **`aclrtMemcpy`（H2D，同步）** ← 我们原来的做法 | 驱动 DMA，host 阻塞 | ✅ 到了 | ❌ **不参与排序** |
| `aclrtMemcpyAsync(stream)` | 提交到指定 stream | ❌ 没到 | ✅ 在 stream 上排序（但绕过 task queue，见 §42） |
| `device_tensor.copy_(cpu_tensor)` | 走 torch_npu **任务队列** → 提交到 stream | ❌ 没到 | ✅ 与队列内其它算子任务**同序** |
| kernel 里写 | 设备 kernel | ❌ 没到 | ✅ 在 stream 上排序 |

### 45.4 为什么"同步"反而害了它

直觉上"同步 = 更安全"，但这里相反：

- 同步 ⇒ **host 立刻推进**（不等设备）⇒ host 比设备领先好几层；
- 流上无序 ⇒ 设备随后执行"更早提交的 cat kernel"时，我们写的数据**已经在里面了**，于是被覆盖；
- 如果改成"入队异步写"（第 3 行），我们的写就和 cat 的 kernel 落在同一条 FIFO 上，
  设备顺序变成 `cat 写 → 我们的 tiling 写 → 我们的 kernel 读` ⇒ 正确（这就是方案 C，实测 9/9）。

> 反过来也解释了为什么 `TASK_QUEUE_ENABLE=0` 能"绕过"这个问题：
> 关掉队列后 host 不再领先设备（提交即执行），我们写 tiling 时 cat 的 kernel 早就跑完了，覆盖窗口消失。

---

## 46. stream 到底在哪一侧？—— 三层队列模型（本 bug 的关键背景）

### 46.1 先回答

- **stream 是"host 侧持有的句柄 + device 侧的工作队列"**：
  - `aclrtStream` 是 host 侧的一个句柄（创建/提交/查询都在 host 调 runtime 完成）；
  - 队列本身由**设备的调度器按 FIFO 消费**，所以"排队"这件事发生在设备侧；
  - 同一 stream 上的 kernel **串行**执行；不同 stream 之间可并发。
- 所以"kernel 在 stream 上排队"这个说法是对的，但要补一句：
  **入队动作在 host，出队执行在 device。**

### 46.2 关键：本场景其实有**三层**，不止 stream

```
应用层（Python / C++ 适配器）
   │  EXEC_NPU_CMD(...) / OpCommand.Run()
   ▼
① torch_npu TaskQueue —— host 侧【软件队列】，FIFO，单消费线程
   │  消费线程逐条取出，才真正去调 aclnn / 启动 kernel
   ▼
② ACL stream —— device 侧【硬件工作队列】，设备按序消费
   │
   ▼
③ 设备执行（AI Core / DMA 引擎）
```

**TASK_QUEUE_ENABLE=1 打开的就是 ①。** 它让 host 把"要做的事"先塞进软件队列就返回，
由一个消费线程慢慢往 ② 提交 —— 于是 **host 领先设备**（我们实测约 4 层）。

### 46.3 四种写法分别走哪条路（这就是 bug 的成因）

| 写法 | 是否经过 ①（软件队列） | 提交到 ② 的时机 | 与我们的 kernel 的顺序 |
|---|---|---|---|
| `aclrtMemcpy`（同步 H2D） | ❌ **跳过** | **立即**（host 当场） | ❌ 可能抢在已入队任务之前 |
| `aclrtMemcpyAsync(stream)` | ❌ **跳过** | **立即**（host 当场，挂到 ②） | ❌ 同上（实测崩，§42） |
| `tensor.copy_(cpu)` | ✅ 作为 `ASYNC_MEMCPY` 任务 | 由消费线程按队列顺序 | ✅ 同序（方案 C，9/9） |
| 我们的 kernel | ✅ `SetCustomHandler` 任务 | 由消费线程按队列顺序 | — |
| `cat`（aten 算子） | ❌ 不进 ① | **立即**（主线程直接提交到 ②） | 由提交时刻决定 |

⇒ 我们的 tiling 写（第 1 行）**跳过 ①**，而我们的 kernel 走 ①：
所以"我们的写"可能比"更早入队的任务（如 SFA）"更早到 ②，
同时"更早提交的 cat kernel"又还没在设备上执行完 —— 三者一错位，覆盖就发生了。

### 46.4 一句话

> **stream 的队列在设备侧（设备按 FIFO 消费），但入队在 host 侧；
> 而 TASK_QUEUE 又在 stream 之前加了一层 host 侧软件队列。
> 一个写只要"跳过软件队列"（如 `aclrtMemcpy`/`aclrtMemcpyAsync`），就失去了与其它算子任务的同序保证。**

---

## 47. `aclrtMemcpyAsync` 会不会跳过 host 软件队列？—— 会（附源码依据）

### 47.1 结论

> **会跳过。** 判断依据不是"同步/异步"，而是"**谁在调 API**"：
> 直接调 CANN runtime 的 `aclrt*`（`aclrtMemcpy` / `aclrtMemcpyAsync` / `aclrtMemset` / `aclrtMemcpy2d` …）
> **一律跳过 torch_npu 的 TaskQueue**；
> 而通过 **torch_npu 自己的接口/算子**（`copy_`、`OpCommand`、`EXEC_NPU_CMD`）才会进队列。

### 47.2 源码依据（torch_npu wheel 自带的头文件）

`torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.h`：

```cpp
enum QueueParamType {
    COMPILE_AND_EXECUTE = 1,
    ASYNC_MEMCPY        = 2,   // ← 队列里有专门的"异步拷贝"任务类型
    RECORD_EVENT        = 3,
    WAIT_EVENT          = 4,
    LAZY_DESTROY_EVENT  = 5,
    RESET_EVENT         = 6,
    EXECUTE_OPAPI       = 7,
    EXECUTE_OPAPI_V2    = 8,
    WRITE_VALUE         = 9,
    WAIT_VALUE          = 10,
};
```

- `struct CopyParas`（同文件）→ 拷贝任务的参数结构；
- `OpParamMaker.h:60`：`c10_npu::queue::CopyParas copyParas;` → `OpCommand` 体系里也用这套；
- `NPUStream.h:112`：`aclrtStream stream(const bool need_empty) const;` → `need_empty` 就是"要不要先排空队列"（我们代码里 `.stream()` 会排空、`.stream(false)` 不排空）。

⇒ **`ASYNC_MEMCPY` 是 torch_npu 队列的一个任务类型**，所以走 `copy_` 的拷贝会进队列；
而 `aclrtMemcpyAsync` 是 **CANN runtime 的 API**，它根本不知道 torch_npu 有这么个软件队列，**无法往里塞**。

### 47.3 三种写法的最终对照

| 写法 | 是否进 ①（torch_npu 软件队列） | 依据 |
|---|---|---|
| `tensor.copy_(cpu)` | ✅ 作为 `ASYNC_MEMCPY` 任务 | `QueueParamType::ASYNC_MEMCPY = 2` + `CopyParas` |
| `OpCommand` / `EXEC_NPU_CMD`（aclnn） | ✅ 作为 `COMPILE_AND_EXECUTE` / `EXECUTE_OPAPI*` 任务 | 同枚举 |
| **`aclrtMemcpy` / `aclrtMemcpyAsync`（直调 CANN）** | ❌ **跳过** | CANN runtime 不感知 torch_npu 的软件队列 |

### 47.4 与实测结果一致

| 方案 | 写法 | 结果 |
|---|---|---|
| C | `static` 设备 buffer + `copy_` | ✅ 9/9（同序） |
| B | 每次 `at::empty` + `copy_` | ✅ 3/3（同序） |
| **D** | 每次 `at::empty` + **`aclrtMemcpyAsync`** | ❌ 3 次尝试全崩（绕队列 → 顺序不保证，SFA 读错数据触发 AI Core Error） |

### 47.5 一句话

> **"进 stream" ≠ "进队列"。** 在 TASK_QUEUE 打开时，只有"进 torch_npu 队列"的写才和算子任务同序；
> `aclrtMemcpyAsync` 虽然"进了 stream"，但它**绕过了软件队列**，所以仍可能抢在已入队任务之前提交 —— 这就是方案 D 崩掉的原因。

---

## 48. SFA（aclnn 算子）的 tiling 为什么不直接调 `aclrt*`？—— 因为它由 **executor 托管**

### 48.1 两种算子的 tiling 下发方式完全不同

**aclnn 算子（SFA = `aclnnKvQuantSparseFlashAttention`）**

`csrc/aclnn_torch_adapter/op_api_common.h` 的 `EXEC_NPU_CMD` 分两步：

```cpp
// ① host 侧：算 tiling，结果存进 executor（不落我们自己的 GM buffer）
getWorkspaceSizeFuncAddr = GetOpApiFuncAddr("aclnnXxxGetWorkspaceSize");
aclOpExecutor *executor = nullptr;
ConvertTypes(__VA_ARGS__, &workspace_size, &executor);      // ← 调 aclnnXxxGetWorkspaceSize

// ② 设备侧：真正下发（tiling 由 runtime 随 launch 一起送下去）
auto acl_call = [...](...) {
    opApiFunc(workspace_addr, workspace_size, executor, acl_stream);   // ← 调 aclnnXxx
};
```

⇒ **tiling 存在 `aclOpExecutor` 里**，由 `aclnnXxx(...)` 在**指定 stream** 上提交时一并下发
⇒ 与同一 stream 上的其它 kernel **天然有序**，不存在"host 同步写 tiling"的问题。

**我们的算子（`batch_matmul_transpose` = 裸 kernel 直调）**

```cpp
batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim, ...);
//                          ↑ 我们要自己提供 tiling 的 GM 指针
```

⇒ AscendC kernel 直调没有 executor 帮忙托管 tiling，**必须由 host 把 tiling 写进一块 GM 内存**，
而原来用的是 **host 同步 `aclrtMemcpy`**（绕过队列、流上无序）→ 才被 cat 的 kernel 覆盖。

### 48.2 对照表

| | aclnn 算子（SFA） | 我们的裸 kernel 算子 |
|---|---|---|
| tiling 存哪 | `aclOpExecutor`（runtime 内部） | **我们自己的 GM buffer**（`static at::empty`） |
| tiling 怎么下发 | `aclnnXxx(...)` 在 **stream** 上提交时由 runtime 下发 | **host `aclrtMemcpy`**（同步、绕过队列） |
| 与其它 kernel 的顺序 | ✅ 同 stream 有序 | ❌ 无序（本 bug 的根因） |
| 是否需要我们管生命周期 | 不需要 | 需要（池内常驻 → 会被复用/覆盖） |

### 48.3 所以"PR 14269 改成 aclnn 算子就能修好"是有结构性原因的

把算子改成 aclnn（op_api）路线后：

- tiling 由 executor 托管 → **不再需要我们的常驻 buffer**；
- 下发在 stream 上 → **自动有序**；
- 连带 `mla_preprocess` 那种 `static at::empty + host memcpy` 的反模式也一并消失。

这也是为什么 §11 里"换 aclnn 算子（PR 14269）"能通过验证 —— 它从结构上消除了这一类问题。

### 48.4 一句话

> **SFA 不直接调 `aclrt*` 写 tiling**：aclnn 的 tiling 存在 `aclOpExecutor` 里，随 `aclnnXxx(...)` 在 stream 上提交，
> 天然有序；**只有"裸 kernel 直调 + 自己管 tiling GM"的算子（如我们的）才会踩这个坑。**

---

## 49. 两个可行组合的本质：**"靠顺序" vs "靠隔离"**（2×2 矩阵）

### 49.1 你的总结是对的

> 要么 `static at::empty` + PyTorch 的 `copy_`（进队列）；
> 要么 `aclrtMalloc` + `aclrtMemcpy`（绕过队列，但地址独占）。

**对。** 但要知道它们**安全的原因不同** —— 这决定了怎么选：

| 组合 | 安全靠什么 | 说明 |
|---|---|---|
| **方案 C**：池内 `static at::empty` + `copy_` | **靠顺序**（ordering） | 地址仍可能与别人共用，但"我们的写"在队列里排在竞争者之后 ⇒ 我们最后写，kernel 读到正确的 |
| **方案 A**：`aclrtMalloc` 池外 + `aclrtMemcpy` | **靠隔离**（isolation） | 写仍然无序，但**这段地址谁都拿不到** ⇒ 无序也无所谓 |

### 49.2 完整 2×2（按"地址是否独占" × "写是否有序"）

| | **写有序**（`copy_`，进队列） | **写无序**（`aclrtMemcpy`/`aclrtMemcpyAsync`） |
|---|---|---|
| **地址在池内（可能被共用）** | ✅ 安全（= **方案 C**，9/9） | ❌ **本 bug**（原始实现） |
| **地址池外独占** | ✅ 安全（但多余，多付一次入队拷贝） | ✅ 安全（= **方案 A**，10/10，性能持平） |

补充两个"每次现申请"的变体：

| 变体 | 结果 | 原因 |
|---|---|---|
| 每次 `at::empty` + `copy_`（方案 B） | ✅ 3/3 | 短命 + 有序（地址虽在池内，但写与 kernel 同序） |
| 每次 `at::empty` + `aclrtMemcpyAsync`（方案 D） | ❌ 3 次全崩 | 无序 + 每 token 78 次小分配加剧地址复用 → SFA 读错数据触发 AI Core Error |

### 49.3 选型建议（按代价排序）

| 方案 | 稳定性 | 性能 | 适用 |
|---|---|---|---|
| **A：`aclrtMalloc` + `aclrtMemcpy`** | 10/10 | **持平** | **默认推荐**（小、一次性、进程常驻的表） |
| C：`static at::empty` + `copy_` | 9/9 | **-5.2%** | 必须让 buffer 留在池内（账本/统计要求）时 |
| B：每次 `at::empty` + `copy_` | 3/3 | 未测（预期不优于 C） | 不想常驻 |

### 49.4 两条使用注意（否则"安全"会失效）

1. **方案 A 的前提**：这块 `aclrtMalloc` 内存**永远不给别人用**（不要包成 `at::Tensor` 参与池管理、不要共享给别的算子）。
   一旦它被复用，"写无序"就重新变成隐患；
2. **方案 C 的前提**：写必须**真的进队列**（用 `copy_` 或 `OpCommand`）。
   换成 `aclrtMemcpyAsync` 就退化成"无序"（§47），方案 D 的崩溃就是这么来的。

### 49.5 一句话

> **要么让写"有序"（进队列），要么让地址"独占"（出池）；两者至少满足一个。**
> 原来两个都不满足（池内共用 + host 同步写），所以出 bug；
> A 用"独占"、C 用"有序"，都能修好 —— 但 A 不付性能代价，所以推荐 A。

---

## 50. "换成 aclnn 算子"也是池内有序，那会不会也掉性能？

### 50.1 会"有序"，但**有序的来源不同 ⇒ 代价不同**

| 路线 | 有序靠什么 | 额外开销 |
|---|---|---|
| **方案 C**（`static at::empty` + `copy_`） | **每 token 78 次额外入队的 `ASYNC_MEMCPY` 任务** | 每个 op 调用多一个队列任务 → 实测 **+7.4%（相对方案 A）/ +5.2%（相对原始）** |
| **aclnn 化（PR 14269 路线）** | tiling 存进 `aclOpExecutor`，**随 `aclnnXxx(...)` launch 一起由 runtime 下发** | **没有额外队列任务**（tiling 传输折进 launch） |

⇒ **aclnn 化不会付方案 C 那笔"额外队列任务"的钱。** 这正是两者的本质差别。

### 50.2 但 aclnn 化有它自己的成本项（要实测才能定量）

| 成本项 | 说明 |
|---|---|
| host 侧描述符构建 | `EXEC_NPU_CMD` 里 `ConvertTypes(...)` 每次要建 aclTensor 描述符 + 调 `GetWorkspaceSize`（CPU 开销，每 token 78 次） |
| workspace 分配 | 若算子 `workspace_size != 0`，宏里会 `at::empty(workspace_size)` **每次现申请**（每 token 78 次）；我们现在这个裸 kernel 算子**不需要 workspace** |
| kernel 本身效率 | aclnn 版内部的 tiling 策略/核数可能与我们手写 kernel 不同（可能更快，也可能更慢） |

### 50.3 一个可用的量化参考（本环境实测）

| 构建 | 均值 | 相对 |
|---|---|---|
| 方案 A（无额外任务） | 19.012s | 基准 |
| 方案 C（每调用 +1 个入队拷贝） | 20.412s | **+7.4%** |
| 原始（有 bug） | 19.397s | ≈ 基准 |

⇒ **"每个 op 调用多一个入队小拷贝任务"的代价 ≈ 7%**。
aclnn 路线不加这个任务，所以**理论上不该有这笔开销**；但它是否比原始更快/更慢，取决于 §50.2 的后两项。

### 50.4 无法给出 aclnn 化的实测数字（如实说明）

本容器里 `csrc/batch_matmul_transpose/` **只有裸 kernel 版**（`op_host/` + `op_kernel/`），
**没有 aclnn 版实现**（全仓搜 `aclnnBatchMatmulTranspose` 无结果），PR 14269 的代码不在这个环境里。

所以：**"aclnn 化会不会掉性能"这个问题，本会话没有实测数据，不能给结论。**
要定量，需要拿到 PR 14269 的 patch/分支，然后用同一套基准测（固定 prompt、max_tokens=64、交替两轮）：

```bash
python3 perf_bench.py <model> aclnn_r1   # 与 A_r1/A_r2、ORIG_r1/ORIG_r2 对照
```

### 50.5 结论

> **aclnn 化同样是"池内有序"，但它的有序来自"随 launch 下发"，不额外占队列任务，所以不会像方案 C 那样付 ~7% 的代价。**
> 它自己的成本（host 描述符构建、可能的 per-call workspace 分配）需要用 PR 14269 的代码实测才能定量 —— 本环境没有该代码，不做推测。

---

## 51. 交付：两份 profiling（原始异常 / 方案A）+ 阅读指南

### 51.1 采集与交付

| 项 | 内容 |
|---|---|
| 采集方式 | `--profiler-config '{"profiler":"torch","torch_profiler_dir":...,"torch_profiler_with_stack":false,"torch_profiler_with_memory":true}'` + `/start_profile` → 一次请求 → `/stop_profile` |
| `prof_buggy/` | **原始异常**（`static at::empty` + host 同步 memcpy）；采集时 `req1 = '!!!!!!!!!!'`（复现） |
| `prof_fixedA/` | **方案 A**（`aclrtMalloc`）；采集时 `req1` 正常 |
| 规模 | 各 6.0 GB（8 rank）；交付包只含 **rank1**，110/111 MB，分 3 卷 |
| 导出 | `msprof --export=on` → `mindstudio_profiler_output/{op_summary,op_statistic,task_time,api_statistic,npu_mem,npu_module_mem,hbm,llc_read_write,communication_statistic}.csv` |
| 附带 | `addr_history_tiling.csv`（msmemscope 的 alloc/free/access，按 tiling 地址区间筛出，491 行） |
| 指南 | `profiling/README.md`（导入步骤 + 三个视图 + 能/不能看出什么） |

### 51.2 profiling 能看出什么、看不出什么（结论）

**能看出**：

- kernel 执行顺序：`ConcatD`（cat）→ `KvQuantSparseFlashAttention`（SFA）→ `batch_matmul_transpose_0`；
- 三者背靠背（layer0 实测 137.673 → 137.772 → 137.845 ms，间隔 ~100 µs）；
- **buggy 与 fixedA 的 kernel 序列/耗时基本一致** ⇒ 问题不是"顺序错/性能退化"，而是**数据被覆盖**。

**看不出**：

- **谁读写哪个地址** —— msprof 数据不含 per-allocation 地址表（`npu_mem` 只有总量曲线）；
  `msmemscope --events=access` 有读写标记，但**不覆盖自定义 AscendC kernel**（§41：我们的算子/SFA 的 ACCESS 事件数 = 0）；
- 因此"cat 覆盖 tiling"这一步，profiling **无法直接证明**。

**要看地址复用，用**：

1. `torch.npu.memory_snapshot()`：同一基址 `147968/inactive` → `74240/active_allocated`（§23.1）；
2. `msmemscope --events=alloc,free`：`MALLOC 0x12c1cf4bc200 147968` → `FREE 同址 147968`（`addr_history_tiling.csv`）；
3. **逐字节比对**（§38.2④）：tiling 槽位内容 == `query[72:144]` 的内容。

### 51.3 一句话

> profiling 给"**时序**"（cat → SFA → bmm，且 buggy/fixedA 一致），
> 地址复用给"**同址**"（snapshot + alloc 记录），逐字节比对给"**谁的数据**" —— 三者合起来才是完整证据。

---

## 31. 逐行拆解：`static auto global_tiling_data = at::empty(...)` 申请的是 **device 显存**

### 31.1 结论

**是 NPU 的 device 显存（HBM），不是 host 内存。** 三个证据：

1. `at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device())`
   —— **显式把 device 设成 `tensor_a` 的 device（NPU）**；`at::empty` 于是从 **PyTorch 的 NPU 缓存分配器**要内存；
2. 紧跟着的 `aclrtMemcpy(..., ACL_MEMCPY_HOST_TO_DEVICE)`：kind 是 **H2D**，说明目标是 device；
3. 这块指针最后交给 `kernel<<<...>>>(gm_tiling_data)` 当 **GM 地址**用 —— host 地址不能当 GM 用。

> 如果写成 `at::empty({n}, at::TensorOptions().dtype(at::kByte))`（**不带 `.device(...)`**），
> 那才是 host（CPU）内存。这里带了 device，所以是显存。

### 31.2 逐行含义

```cpp
static auto global_tiling_data = at::empty(
    {tilingSize * MAX_CAPTURE_NUM},                                  // 72 B × 1024 = 73728 B（72 KB）
    at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device()));
```
- `static`：**函数内静态变量**，第一次调用时初始化，**生命周期 = 进程**（这就是"常驻"）；
- `at::empty`：只分配、不初始化；`kByte`=uint8，纯粹当字节缓冲区用；
- `.device(tensor_a.options().device())`：**分配在 NPU 上** → 走 NPU 缓存分配器（"池"）；
- `MAX_CAPTURE_NUM = 1024`（`batch_matmul_transpose.h:29`）：因为 tiling 按 **token 数 m** 分槽，
  而本算子只支持 `m ≤ 1024`（Python 侧 `BMM_TRANS_MAX_SUPPORTED_TOKENS=1024` 同源），所以开 1024 个槽。

```cpp
if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {
    aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
                tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
}
```
- `batchIdx = opShape.m - 1`（`batch_matmul_transpose.h:104`）：**按 token 数选槽位**（m=2 → 槽 1，m=1 → 槽 0）；
  相同 m 的 tiling 内容相同，所以同一槽反复被重写；
- `data_ptr<uint8_t>() + tilingSize * batchIdx`：**device 地址 + 槽偏移**；
- `&matmulTilingData`：**host 栈上的结构体**（刚算好的 tiling）；
- `ACL_MEMCPY_HOST_TO_DEVICE`：host → device，72 B；
- ⚠️ **这里就是隐患所在**：`aclrtMemcpy`（同步版）**没有 stream 参数**，不参与 stream 排序（§29）。

```cpp
} else {
    TORCH_CHECK(false, "batchIdx is out of range: ", batchIdx);
}
```
- 越界保护：`m-1` 必须落在 `[0, 1024)`；实际由 Python 侧 `num_input_tokens <= 1024` 保证。

```cpp
at::Tensor tiling_tensor =
    at::from_blob(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, at::kByte);
```
- 注意：`at::from_blob` **没带 device** → 返回的是一个 **CPU 张量**，只是把 **device 地址**塞进了 `data_ptr()`；
- 唯一用途是把地址"包"出来给适配器取 `tiling_tensor.data_ptr()` 传给 kernel；
- 所以 PyTorch 完全不认为它是 device 内存（不参与池记账、不参与生命周期管理）——这是刻意的 hack，但很容易误读。

### 31.3 一句话

> `global_tiling_data` 是 **NPU device 显存**（72 KB，进程常驻，来自 PyTorch NPU 池）；
> `&matmulTilingData` 是 **host 栈上的 tiling 结构**；
> `aclrtMemcpy(..., HOST_TO_DEVICE)` 就是"把 host 算好的 tiling 拷进显存的第 `m-1` 号槽"——
> 而这一步用的是**同步、不参与 stream 排序**的拷贝，于是成了本 bug 的触发点（§29）。

---

## 32. 理解校准：不是"内存不在 PTA 管理范围"，而是"这次拷贝不在 PTA 的排序范围"

### 32.1 你的方向对，但要把两件事分开

| 维度 | PTA（torch_npu）管不管 |
|---|---|
| **显存的分配/回收**（哪块归谁、free list、复用） | ✅ 管。`at::empty` 的块就在它的池里，**照样会被复用**（正因为复用才出事） |
| **块里数据的内容** | ❌ 本来就不管（任何写它都不"感知"内容） |
| **设备操作的提交与顺序** | ✅ 通过 **TaskQueue** 管；但**只对"经过 TaskQueue 提交的任务"生效** |

所以准确表述是：

> **`aclrtMemcpy`（同步版）是主线程直接调 CANN，绕过 PTA 的 TaskQueue → PTA 既不知道它发生、也无法把它排进顺序里。**
> 而它写的这块内存**仍然是 PTA 池里的**（会被复用）——"分配归 PTA 管、这次写 PTA 看不见"，两者不矛盾。

### 32.2 关键修正：`aclrtMemcpyAsync(stream)` 也**不算**"进队列"

PTA 的顺序保证来自 **TaskQueue 的 FIFO**，而不是"提交到同一个 stream"这么简单：

```
主线程:  [PTA op A] → 入队(还躺在 TaskQueue 里，未提交到 stream)
主线程:  aclrtMemcpyAsync(stream)  ← 直接提交到 stream，立刻排进去
         ⇒ 这次拷贝可能【越过】A（因为 A 还没被消费线程提交到 stream）
```

**结论**：手写 `aclrtMemcpyAsync(..., stream)` 只保证"与**已经提交到 stream** 的工作有序"，
**不保证**与"还在 TaskQueue 里排队的 PTA op"有序 → 在 `TASK_QUEUE_ENABLE=1` 下仍然可能乱序。

### 32.3 真正"进队列"的写法（源码依据）

`torch_npu` 的 `tensor.copy_`（H2D）在 TaskQueue 开启时会**转成 `ASYNC_MEMCPY` 任务入队**
（`torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp: AsyncCopyTask::LaunchCopyTask`）：

```cpp
if (!cur_stream.isSyncLaunchStream() && GetTaskQueueEnable()) {
    QueueParas params(ASYNC_MEMCPY, sizeof(CopyParas), &copyParam_);
    c10_npu::enCurrentNPUStream(&params);      // ← 进 TaskQueue，与其它 op FIFO 同序
} else {
    aclrtMemcpyAsync(..., stream);             // ← 只有关队列时才直提 stream
}
```

所以：

| 写法 | 是否进 TaskQueue | 与 PTA op 同序？ | 结论 |
|---|---|---|---|
| `aclrtMemcpy(...)`（同步） | ❌ | ❌ | **本 bug 元凶** |
| `aclrtMemcpyAsync(..., stream)` | ❌（直提 stream） | ⚠️ 仅与"已提交到 stream"的有序 | 不够 |
| `tensor.copy_(host_tensor)` | ✅ `ASYNC_MEMCPY` 任务 | ✅ | **方案 B（已验证 3/3）** |
| tiling 作为 kernel 参数值传递 | —（没有拷贝） | — | **最优** |

### 32.4 一句话

> 不是"这块内存不归 PTA 管"（它归，而且会被复用），
> 而是"**这次写不经过 PTA 的 TaskQueue，所以 PTA 无法把它排进顺序**"。
> 想和 PTA 的算子同序，就必须**走 PTA 的接口**（`tensor.copy_`）或干脆**不拷贝**（值传参），
> 而不是自己调 `aclrtMemcpy*`。

---

## 33. 一次讲清：TASK_QUEUE 是谁的队列？aclnn 和 PTA 是什么关系？

### 33.1 三个名字分别是什么

| 名字 | 是什么 | 在哪 |
|---|---|---|
| **PTA** | PyTorch Ascend = **`torch_npu`**，PyTorch 的昇腾后端插件 | Python 包 `torch_npu` + `libtorch_npu.so` |
| **aclnn** | **CANN 的算子 API 库**（AscendCL NN op API） | `$ASCEND_HOME_PATH/lib64/libopapi_*.so` 等（CANN 的一部分，**不是 PyTorch 的**） |
| **TASK_QUEUE** | **PTA 自己的 host 侧软件队列**（环形缓冲 + 一个消费线程） | `libtorch_npu.so` 里的 `AsyncTaskQueueInterface.cpp` / `NPUQueue.cpp` |

关键：**TASK_QUEUE 是 PTA 的（host 队列），aclnn 是 CANN 的（被调用的库）**，两者本来没关系，
是 **PTA 在中间"接线"**：把"调用 aclnnXxx"这个动作包成一个 lambda，塞进自己的队列，由消费线程稍后执行。

### 33.2 分层图（谁调谁）

```
Python:  torch.cat / torch.ops._C_ascend.xxx / torch_npu.npu_xxx
   │  dispatch
   ▼
PTA = torch_npu
   ├─ NPUCachingAllocator  ← 显存池（host 侧记账：谁拿了哪块、free list、复用）
   ├─ OpCommand / EXEC_NPU_CMD  ← 把"一次算子调用"打包成任务
   └─ TASK_QUEUE（host 环形队列 + 消费线程）   ← TASK_QUEUE_ENABLE 控制
        │  消费线程取出任务，才真正去调…
        ▼
CANN（aclnn / runtime）
   ├─ aclnnXxxGetWorkspaceSize / aclnnXxx(...)   ← 算子 API
   ├─ aclOpExecutor（登记输入/输出读写集）
   └─ rtKernelLaunch / aclrtLaunchKernel → 把 kernel 提交到 stream
        │
        ▼
device stream（设备侧 FIFO）→ AI Core 执行
```

⚠️ **注意有"两层队列"**，这是最容易混的地方：

| 队列 | 在哪 | 谁管 | 作用 |
|---|---|---|---|
| **PTA TaskQueue** | **host 内存**（环形缓冲）+ host 消费线程 | `TASK_QUEUE_ENABLE` | 把"host 侧准备 + 提交 aclnn"从主线程挪到消费线程，掩盖下发耗时 |
| **device stream 的 FIFO** | 设备侧（硬件任务队列） | CANN runtime | 保证同一条 stream 上 kernel 的执行顺序 |

PTA 的队列是**在 stream 前面又加了一层缓冲**：任务先排 PTA 队列，消费线程取出来才提交进 stream。

### 33.3 aclnn 与 PTA 的关系（三句话）

1. **aclnn 不是 PyTorch 的一部分**，它是 CANN 提供的算子库；PTA 只是**调用方**（`dlopen`+`dlsym` 找 `aclnnXxx` 符号）。
2. **PTA 里每个 torch op 的实现，最终都要落到 CANN**：要么走 aclop（`aclopCompileAndExecute`），要么调 aclnn（`aclnnXxx`），要么直接 `rtKernelLaunch`。
3. **vllm-ascend 的 `EXEC_NPU_CMD` 就是一座"手写的 PTA→aclnn 桥"**：
   ```cpp
   EXEC_NPU_CMD(aclnnKvQuantSparseFlashAttention, query, key, ...)
     → ConvertType(tensor) 造 aclTensor 描述符（只存 data_ptr）
     → OpCommand cmd; cmd.SetCustomHandler(acl_call); cmd.Run();     // ← 入 PTA 的 TASK_QUEUE
        → [消费线程] acl_call() → opApiFunc(workspace, size, executor, stream)   // ← 真正调 aclnn
           → CANN 内部把 kernel 提交进 stream
   ```

### 33.4 本算子的路径（对照，为什么它坏）

```cpp
batch_matmul_transpose(x, W_UV, res)
  → adapter: batch_matmul_transpose_tiling(...)
        → aclrtMemcpy(tiling_slot, ..., HOST_TO_DEVICE)      // ❌ 同步直调 CANN：不进 PTA 队列
  → OpCommand cmd; cmd.SetCustomHandler(handler); cmd.Run();  // ✅ 进 PTA 队列
        → [消费线程] handler() → kernel<<<>>>(stream)         //    提交进 stream
```

**同一个算子里，"launch" 走了队列、"tiling 写" 没走队列** → 两者之间没有顺序保证 → 本 bug。

### 33.5 `TASK_QUEUE_ENABLE` 三档（同一套队列的三个开关）

| 值 | 行为 | 与本文的关系 |
|---|---|---|
| `0` | 不用队列：主线程逐 op 同步提交（aclnn 也在主线程调） | 窗口被压没 → 历史实验 E5 全过（workaround） |
| `1`（默认） | 两级流水：主线程准备 + 消费线程调 aclnn | **本 bug 的窗口来源** |
| `2` | 在 1 之上，把 workspace 申请也挪到消费线程 | 窗口不变/更宽 → 历史实验 E2 同样复现 |

### 33.6 一句话记住

> **TASK_QUEUE = PTA 的 host 队列（在 stream 前面加了一层）；aclnn = CANN 的算子库（PTA 去调它）。**
> 队列保证的是"**进了队列的东西之间**"的顺序；
> 任何**绕过队列直调 CANN** 的操作（同步 `aclrtMemcpy`、手写 `aclrtMemcpyAsync`、kernel 直发、别的 stream）
> 都不在这层顺序里 —— 这就是本 bug 的根。

---

## 52. TASK_QUEUE=0 vs =1 的 profiling 对比（第三份数据）

### 52.1 采集

| 目录 | 构建 | TASK_QUEUE | 首请求 |
|---|---|---|---|
| `prof_buggy/` | 未修复 | 1 | ❌ `'!!!!!!!!!!'` |
| `prof_tq0/` | 未修复 | **0** | ✅ 正常，耗时 **6.19 s** |
| `prof_fixedA/` | 方案 A | 1 | ✅ 正常 |

### 52.2 关键发现：**计算完全一样，只是 host/device 的相对位置不同**

| kernel | TQ=1（次数/总耗时/均值） | TQ=0（次数/总耗时/均值） |
|---|---|---|
| `ConcatD` | 1770 / 4.3 ms / 2.4 µs | 1770 / 4.2 ms / 2.4 µs |
| `KvQuantSparseFlashAttention` | 780 / 12.9 ms / 16.6 µs | 780 / 12.8 ms / 16.5 µs |
| `batch_matmul_transpose` | 780 / 18.0 ms / 23.1 µs | 780 / 17.9 ms / 23.0 µs |

整体：kernel 总数 246,682 vs 247,131；**设备跨度 9,505 ms vs 11,238 ms（TQ=0 慢 18%）**；bubble 5,871 vs 6,377 ms。

### 52.3 怎么在 Insight 里看出区别

1. **Host 泳道 vs Device 泳道的错位量**（最直观）：
   - TQ=1：host 明显跑在 device 前面（队列积压）→ 覆盖窗口存在；
   - TQ=0：两条泳道基本逐条对齐 → 窗口消失。
2. **kernel 间空隙**：TQ=0 空隙更多（设备等 host 提交），设备跨度 +18%。
3. **结果差异只能从请求日志看**（profiling 不显示输出文本）。

### 52.4 结论

> **TASK_QUEUE 不改变"算什么"，只改变"host 与设备的相对位置"。**
> TQ=1：host 领先、设备被喂饱（更快，但出现覆盖窗口）；
> TQ=0：host 与设备同步（慢 ~18%，窗口消失、bug 不出现）—— 所以它是 workaround，不是修复。

---

## 34. ★ 让 tiling 写"走 PTA 队列"——三种实现，全部已验证

### 34.1 方案 C（**最小改动，直接回答本题**）：保留常驻池内 buffer，把写改成"队列内异步写"

思路：不要在主线程直接 `aclrtMemcpy`；把 tiling 字节**捕获进 handler**，在**队列消费线程**里用
`aclrtMemcpyAsync(..., stream)` 写设备 → 这次写就成了 stream 上的一个任务，
排在所有已提交工作（含 `torch.cat` 的 kernel）之后，再 launch kernel。

```cpp
// op_host/batch_matmul_transpose.h：把 host 侧 tiling 字节暴露出来（thread_local）
namespace vllm_ascend {
inline std::vector<unsigned char> &bmt_host_tiling()
{
    static thread_local std::vector<unsigned char> v;
    return v;
}
}
...
vllm_ascend::bmt_host_tiling().assign((unsigned char *)&matmulTilingData,
                                      (unsigned char *)&matmulTilingData + tilingSize);
const bool async_tiling = (std::getenv("BMT_ASYNC_TILING") != nullptr);
if (!async_tiling) { aclrtMemcpy(slot, tilingSize, &matmulTilingData, tilingSize, H2D); }  // 原路径
```

```cpp
// batch_matmul_transpose_torch_adpt.h：在 handler 里异步写
std::vector<unsigned char> host_tiling = vllm_ascend::bmt_host_tiling();
auto acl_call = [=]() -> int {
    aclrtMemcpyAsync(gm_tiling_data, host_tiling.size(), host_tiling.data(), host_tiling.size(),
                     ACL_MEMCPY_HOST_TO_DEVICE, stream);   // ← 队列内 + 流内有序
    batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
    return 0;
};
```

**验证**：**4/4 轮**严格冷启动通过（`async_tiling` / `c_r2` / `c_r4` / `final_c`；`c_r3` 是服务启动失败，非正确性信号）。
补丁：`fix_tiling_async.patch`（41 行，基于原始 tiling 头）+ `fix_adapter_async.patch`（28 行，
**基于 §10 的 V2 适配器之上**，即先应用 `adapter_runopapi_v2.patch` 再应用它）。
开关：`BMT_ASYNC_TILING=1` 时跳过原来的同步 memcpy（去掉开关即回到原路径，便于 A/B）。
**优点**：不动 allocator（显存账本正常）、不动 buffer 生命周期，改动最小。
**代价**：每次调用多一个 72 B 的异步拷贝任务。

### 34.2 方案 B（每次现申请 + 队列内 `copy_`）

`at::empty` 每次现申请 + `tiling_tensor.copy_(host)`（`copy_` 在 TaskQueue 开启时会转成
`ASYNC_MEMCPY` 任务入队，见 §32.3）→ **3/3 轮通过**。补丁：`fix_tiling_percall.patch`。

### 34.3 方案 A（池外 `aclrtMalloc`，结构性消除）

tiling buffer 放池外 + 原来那套同步写（也可再叠 34.1 的异步写）→ **10/10 轮通过**。
补丁：`fix_tiling_malloc.patch`。

### 34.4 方案 D（最优，需重编 kernel）：tiling 值传给 kernel

tiling 只有 72 B，直接作为 kernel 参数值传递 → **完全没有设备侧 tiling buffer**，
不需要拷贝、不需要 allocator、不需要考虑顺序。代价：要改 kernel 签名并重编 `libvllm_ascend_kernels.so`。

### 34.5 四种方案对比

| 方案 | 改动量 | 是否动 allocator | 是否还需 host 同步写 | 验证 |
|---|---|---|---|---|
| **C：队列内异步写** | 2 个文件、~74 行 | 否 | 否 | **3/3** |
| B：每次现申请 + `copy_` | 1 个文件、41 行 | 否（每次现申请） | 否 | 3/3 |
| A：池外 `aclrtMalloc` | 1 个文件、41 行 | 是（池外） | 是（但地址不再被撞） | 10/10 |
| D：值传给 kernel | kernel + adapter | 否 | 否（无 buffer） | 未做（需重编 kernel） |

**推荐**：短期用 **C**（最小、账本正常）；若还想顺手消除"常驻池内 buffer 被陈旧指针读到"这类问题，
可 **C + A 叠加**（池外 + 队列内写）；长期做 **D**。

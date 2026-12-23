# Ascend910_9382（A3）片上存储探针

一张表对照两个口径：

| 口径 | 来源 | 性质 |
| --- | --- | --- |
| **ini 规格** | `data/platform_config/Ascend910_9382.ini` 的 `[SoCInfo]` / `[AICoreSpec]` | 安装包里的静态配置，仅离线参考 |
| **接口返回** | `PlatformAscendC::GetCoreMemSize` | 当前平台实际可用的值，算子必须以它为准 |

`PlatformAscendC::GetCoreMemSize` 是 CANN 提供的 Host API，在 tiling 阶段用代码调用
（如 `ascendcPlatform.GetCoreMemSize(CoreMemType::UB, ub_size)`），返回当前平台**实际可用**的
容量：已扣除硬件预留、SIMT DCache 等开销，是缓冲区规划唯一可信的数据源。

ini 里的 `ub_size` / `l1_size` 只是静态配置值，可能对应工程样片、仿真平台或规划中的 SKU，
不能直接当作真实芯片的可用值，也不应写进算子代码。本探针把两者并排打印，只为核对差异；
实际写 tiling 时只认接口返回。

## 编译与运行

```bash
source /usr/local/Ascend/cann/set_env.sh
./build.sh
./run.sh
```

`build.sh` / `run.sh` 内部也会默认 `source /usr/local/Ascend/cann/set_env.sh`，一般无需手动加载；
换 CANN 安装路径时用 `CANN_ENV=/path/to/set_env.sh ./run.sh` 覆盖即可。
加载后脚本直接使用 `ASCEND_HOME_PATH`（当前容器为 `/usr/local/Ascend/cann-9.2.1`）拼头文件与库路径，
不再手写 `LD_LIBRARY_PATH` / `CANN_ROOT` / `DRIVER_LIB`。
`run.sh` 发现没有 `platform_probe` 时会自动先调用 `build.sh`。

两个链接注意点：

1. `PlatformAscendC::GetCoreMemSize` 的符号**不在 `libplatform.so`**，而在静态库
   `$CANN/lib64/libtiling_api.a`；只链 `-lplatform` 会 `undefined reference`。
2. `libtiling_api.a` 依赖 `libunified_dlog`（`CheckLogLevel`），要补 `-lunified_dlog`。

探针不跑 kernel，只在 host 侧调同一组 Host API，因此拿到值与 tiling 里调用完全一致。

## 实测（gchtest A3 容器，CANN 9.2.1）

```
soc  = Ascend910_9382
ini  = /usr/local/Ascend/cann-9.2.1/aarch64-linux/data/platform_config/Ascend910_9382.ini
核数   AIC = 24    AIV = 48

存储     ini 规格   接口返回            差
--------------------------------------------------
UB          192.00 KB        191.75 KB       -256 B
L1          512.00 KB        511.75 KB       -256 B
L0_A         64.00 KB         64.00 KB          0 B
L0_B         64.00 KB         64.00 KB          0 B
L0_C        128.00 KB        128.00 KB          0 B
BT            1.00 KB          1.00 KB          0 B
FB            2.00 KB          2.00 KB          0 B
L2          192.00 MB        192.00 MB          0 B
```

**只有 UB 和 L1 各少 256 B**，其余与物理规格一致。

## 256 B 从哪来

`$CANN/asc/include/utils/base/sys_constants.h` 按 `__NPU_ARCH__` 写死，其中
`$CANN` = `/usr/local/Ascend/cann/aarch64-linux`（软链到 `cann-9.2.1`）。`Ascend910_9382.ini` 里
`NpuArch=2201`，命中的正是这一支：

```cpp
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
constexpr uint64_t ASC_UB_SIZE  = 192 * 1024 - 256;   // 196352
constexpr uint64_t ASC_L1_SIZE  = 512 * 1024 - 256;   // 524032
constexpr uint64_t ASC_L0A_SIZE = 64 * 1024;
constexpr uint64_t ASC_L0B_SIZE = 64 * 1024;
constexpr uint64_t ASC_L0C_SIZE = 128 * 1024;
constexpr uint64_t ASC_BT_SIZE  = 1 * 1024;
```

其它 arch（1001 / 3002 / 3510）没有这个 `-256`，所以「只有 UB 和 L1 差 256 B、L0/BT/FB 不动」。
也就是说，本版本 CANN 的接口返回值恰好等于该 arch 的编译期常量；但接口本身还可能按运行状态
再扣别的开销（如 SIMT 模式的 DCache），所以数值一律以 `GetCoreMemSize` 返回为准。

**为什么要扣：UB 物理容量 ≠ 全部给用户。** 同一个头文件里 3510 的分支把保留区显式加回来：

```cpp
constexpr uint64_t ASC_UB_SIZE = 248 * 1024
                               + __ASC_DISABLE_RESERVD_UBUF_SIZE      // 2048：保留 UBUF
                               + __ASC_DISABLE_VF_STACK_RESERVD_UBUF_SIZE;  // 6144：VF（vector function）栈
```

说明 AscendC 默认把「保留 UBUF + VF 栈」这类系统区排除在 `ASC_UB_SIZE` 之外，只有开宏才还回。
2201 保留的是 256 B —— 头文件只给数值、没有注释，具体用途无法从开源头确认。

## 为什么 L1 能铺满 512 KB，UB 却要少一行

| | UB | L1 |
| --- | --- | --- |
| 物理容量 | 192 KB | 512 KB |
| 接口可用值 | 192 KB − 256 B | 512 KB − 256 B |
| kernel 实际用法 | tiling 按预算算行数 | 硬编码 `InitBuffer(…, 256*1024)` × 2 |
| 结果 | 只够 15 行 | 铺满物理 512 KB，不受影响 |

差别不在常量，而在**谁真的用了这个数**：

- **UB**：tiling 读 `GetCoreMemSize` 拿到 196352，直接算
  `stage1MFactor = 196352 / 12288 = 15`，那 256 B 立刻变成「少一行」。
- **L1**：kernel 里写死 `2 × 256 KB = 524288 B`（`hc_pre_cube_compute.h:L159/L163`），
  tiling 里与 L1 相关的只有手写常量 `A_L1_SIZE = 128×256`（推 `kL1Size=128`），
  没有任何路径去读 524032。所以这条 `-256` 在 L1 上不产生约束。

反证也成立：若 511.75 KB 是硬上限，`2 × 262144` 会超 256 B，第 4 个 128 KB 槽排不下，
编译期 L1 资源检查应直接报溢出；它编过、也跑通了，说明校验按物理 512 KB。
（TPipe 的校验逻辑在闭源库里，这一点是从「常量定义 + 铺满 512 KB + 能编过」推出来的。）

## 对 hc_pre 的影响

```
一行 UB 占用 = (bf16 2B + fp32 4B) × 双缓冲 × 1024 列 = 12288 B
16 行 = 196608 B（正好物理 192 KB）→ 比 196352 B 多 256 B，装不下
196352 / 12288 = 15.98 → stage1MFactor = 15
128 行 → ceil(128 / 15) = 9 批（8×15 + 8）
→ 流水图上一拍 9 条 VCONV、9 次 CopyIn
```

**这 256 B 的预算扣减，最终体现为 9 条而不是 8 条 VCONV。**

反过来，若拿 ini 的 196608 直接算 16 行，就会超出接口给的可用量——这正是 ini 不能进代码的原因。

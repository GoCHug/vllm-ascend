# profiling 数据说明（二进制未入库）

本目录**只保留说明与地址级小 CSV**，原始 profiling 数据（每个 rank 约 700 MB）**未纳入 git**。

## 已采过的数据（结论已写入 ../README.md §4.3 / §9）

| 目录名（已删） | 场景 | 关键结论 |
|---|---|---|
| `prof_prof4/` | 未修复构建，首请求（`'!!!!!!!!!!'`） | 设备顺序 `cat(0.000ms) → SFA(0.078ms) → bmm(0.187ms)`；kernel 次数 1770/780/780 |

## 如何重新采集（一条命令）

```bash
W=/a3_inference/itask/workdir/glm52dsh
bash $W/run_prof.sh prof4          # 内部：--profiler-config + /start_profile → 请求 → /stop_profile → msprof --export
# 产物：$W/prof_prof4/<rank>_ascend_pt/PROF_*/mindstudio_profiler_output/*.csv
# 导入 MindStudio Insight：选 <rank>_ascend_pt 目录
```

单 rank 打包（>100MB 需分卷，本机 `itask cp` 单文件上限 100MB）：

```bash
cd $W && tar -czf prof4_rank1.tar.gz --exclude='*_tp[0234567]_*' prof_prof4
split -b 45m -d prof4_rank1.tar.gz prof4_rank1.tar.gz.part
```

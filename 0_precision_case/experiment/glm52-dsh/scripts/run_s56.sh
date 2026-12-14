#!/bin/bash
# 第5步（TQ=0）+ 第6步（两种修复）验证
W=/a3_inference/itask/workdir/glm52dsh
S=/vllm-workspace/vllm-ascend
H=$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h
LOG="$W/logs/s56.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
cd "$S"

say "=== 第5步：TASK_QUEUE_ENABLE=0（未修复）"
git checkout -- "$H"
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
for i in 1 2; do bash "$W/run_cold_round.sh" s5_tq0_r$i TASK_QUEUE_ENABLE=0 >> "$LOG" 2>&1; done
say "第5步 done"

say "=== 第6步A：绕开 PTA 池（aclrtMalloc）"
git checkout -- "$H"
python3 "$W/fix_tiling_malloc.py" >> "$LOG" 2>&1
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
for i in 1 2 3; do bash "$W/run_cold_round.sh" s6a_malloc_r$i >> "$LOG" 2>&1; done
say "第6步A done"

say "=== 第6步B：纳入 PTA 池管理（static at::empty + 入队 copy_）"
git checkout -- "$H"
python3 "$W/fix_tiling_streamordered.py" >> "$LOG" 2>&1
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
for i in 1 2 3; do bash "$W/run_cold_round.sh" s6b_copy_r$i >> "$LOG" 2>&1; done
say "第6步B done"
echo S56_DONE >> "$LOG"

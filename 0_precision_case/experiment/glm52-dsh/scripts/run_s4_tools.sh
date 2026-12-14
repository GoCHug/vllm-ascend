#!/bin/bash
# 第4步：三套工具采集（memhist / msmemscope / profiling），未修复构建
W=/a3_inference/itask/workdir/glm52dsh
S=/vllm-workspace/vllm-ascend
F=$S/vllm_ascend/attention/sfa_v1.py
LOG="$W/logs/s4.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
cd "$S"

say "=== A) _record_memory_history（worker 内开启，第6次调用 dump）"
git checkout -- "$F"; python3 "$W/patch_memhist.py" >> "$LOG" 2>&1
rm -f "$W/artifacts/memhist.pickle"
DSH_MEMHIST=1 bash "$W/run_cold_round.sh" s4_memhist DSH_MEMHIST=1 >> "$LOG" 2>&1
ls -la "$W/artifacts/memhist.pickle" 2>/dev/null | awk '{print $5, $9}' >> "$LOG" 2>&1
say "A done"

say "=== B) msmemscope（alloc/free/launch/access）"
git checkout -- "$F"
bash "$W/run_msmemscope.sh" ms4 >> "$LOG" 2>&1
say "B done"

say "=== C) torch profiler + msprof export"
bash "$W/run_prof.sh" prof4 >> "$LOG" 2>&1
say "C done"
echo S4_DONE >> "$LOG"

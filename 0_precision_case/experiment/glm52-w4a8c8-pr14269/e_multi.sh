#!/bin/bash
# 通用多轮冷启动验证：bash e_multi.sh <启动脚本名> <轮数>
cd /a3_inference/itask/workdir/gch02599191/glm52 || exit 1
SCRIPT=$1
N=${2:-5}
for k in $(seq 1 $N); do
  echo "===== RUN $k start $(date +%H:%M:%S) ($SCRIPT) ====="
  pgrep -f "[v]llm serve" | xargs -r kill -9
  pgrep -f "[E]ngineCore|[W]orker_TP" | xargs -r kill -9
  sleep 8
  rm -rf kernel_meta* 2>/dev/null
  bash $SCRIPT
  ok=0
  for i in $(seq 1 24); do
    sleep 15
    if grep -q "Application startup complete" glm_e2.log 2>/dev/null; then ok=1; break; fi
    if grep -qiE "Engine core initialization failed|ValueError|ERR99999" glm_e2.log 2>/dev/null; then break; fi
  done
  if [ "$ok" != "1" ]; then echo "RUN $k: START_FAILED"; tail -5 glm_e2.log; continue; fi
  M="/home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model"
  r1=$(curl -s --max-time 300 http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"$M\", \"messages\": [{\"role\": \"user\", \"content\": \"中国首都是哪里\"}], \"max_tokens\": 10, \"temperature\": 0}" | python3 -c 'import sys,json
d=json.load(sys.stdin)
print(repr(d.get("choices",[{}])[0].get("message",{}).get("content",d)))')
  r2=$(curl -s --max-time 300 http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"$M\", \"messages\": [{\"role\": \"user\", \"content\": \"中国首都是哪里\"}], \"max_tokens\": 10, \"temperature\": 0}" | python3 -c 'import sys,json
d=json.load(sys.stdin)
print(repr(d.get("choices",[{}])[0].get("message",{}).get("content",d)))')
  echo "RUN $k: req1=$r1"
  echo "RUN $k: req2=$r2"
done
pgrep -f "[v]llm serve" | xargs -r kill -9
pgrep -f "[E]ngineCore|[W]orker_TP" | xargs -r kill -9
sleep 8
echo "ALL DONE"
pgrep -f "[v]llm serve|[E]ngineCore|[W]orker_TP" | wc -l
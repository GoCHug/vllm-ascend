#!/bin/bash
# 用法: bash run_cold_round.sh <round_tag> [额外 export 语句...]
# 一轮严格冷启动：全杀进程 -> 清 kernel_meta -> 起服务 -> 等 READY -> req1 + req2
source "$(dirname "$0")/00_common.sh"
TAG=${1:-run}; shift
# 自身日志：无论从哪里启动，都写一份到 logs/<tag>.out（避免启动重定向丢失结果）
mkdir -p "$WORKDIR/logs"
exec > >(tee -a "$WORKDIR/logs/${TAG}.out") 2>&1
LOG="$WORKDIR/serve_${TAG}.log"

echo "===== ROUND $TAG start $(date +%H:%M:%S) ====="
kill_all
cd "$WORKDIR" || exit 1
rm -rf kernel_meta* 2>/dev/null

bash "$(dirname "$0")/run_serve.sh" "$LOG" "$@"
wait_ready "$LOG" 2400 || { echo "ROUND $TAG: SERVE FAILED"; tail -40 "$LOG"; exit 1; }

# 首请求（判定目标）+ 第二请求（对照）
R1=$(curl_once "req1" 2>&1 | sed 's/^\[req1\] //')
echo "ROUND $TAG: req1=$R1"
sleep 2
R2=$(curl_once "req2" 2>&1 | sed 's/^\[req2\] //')
echo "ROUND $TAG: req2=$R2"

echo "ROUND $TAG: $(judge "$R1")"
kill_all
echo "===== ROUND $TAG end $(date +%H:%M:%S) ====="
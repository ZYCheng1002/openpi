#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p log

pid_file="log/train_jax.pid"
if [[ -f "$pid_file" ]] && kill -0 "$(<"$pid_file")" 2>/dev/null; then
    echo "已有训练进程 $(<"$pid_file") 正在运行。"
    exit 1
fi

# 统一启动时间，确保提示的路径与训练实际写入的日志一致。
export TRAIN_LOG_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
# 训练日志由 scripts/train.py 写入 log/train_YYYYMMDD_HHMMSS.log。
nohup setsid bash train_jax.sh "$@" >/dev/null 2>&1 </dev/null &
echo "$!" > "$pid_file"
echo "后台训练已启动，PID：$(<"$pid_file")"
echo "查看日志：tail -f log/train_${TRAIN_LOG_TIMESTAMP}.log"

#!/usr/bin/env bash
# 用法：bash stop_train_jax.sh
set -e
cd "$(dirname "$0")"

# 启动脚本把训练进程编号保存在这个文件中。
if [ ! -f log/train_jax.pid ]; then
    echo "没有找到后台训练的进程记录。"
    exit 0
fi
read -r pid < log/train_jax.pid

# 检查记录的是有效进程编号，避免误发停止信号。
if ! [[ "$pid" =~ ^[0-9]+$ ]] || [ "$pid" -le 1 ]; then
    echo "进程记录无效，请检查 log/train_jax.pid。"
    exit 1
fi

# 确认这个编号仍然对应训练程序，避免停止其他程序。
command=$(ps -p "$pid" -o args= || true)
if [[ "$command" != *"scripts/train.py"* ]]; then
    echo "原训练进程已退出，或该编号不再对应训练程序。"
    exit 0
fi

# 负的进程编号表示整个进程组，同时停止训练和数据加载子进程。
kill -TERM -- "-$pid"
echo "已发送停止信号，请等待训练进程退出。"
echo "不会额外保存 checkpoint；恢复训练使用最近已保存的 checkpoint。"

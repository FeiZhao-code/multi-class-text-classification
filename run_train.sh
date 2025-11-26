#!/bin/bash

# 训练脚本启动器
# 使用方法: ./run_train.sh

set -e  # 遇到错误时退出

echo "Starting training..."

# 如果有虚拟环境，取消注释以下行并修改路径
# source /path/to/your/venv/bin/activate

# 检查是否启用分布式
NUM_GPUS=$(python -c "from config import GPU_IDS; print(len(GPU_IDS))")
USE_DISTRIBUTED=$(python -c "from config import USE_DISTRIBUTED; print(USE_DISTRIBUTED)")

if [ "$USE_DISTRIBUTED" = "True" ] && [ "$NUM_GPUS" -gt 1 ]; then
    echo "Using distributed training with $NUM_GPUS GPUs"
    # 使用 torchrun 启动分布式训练
    torchrun --nproc_per_node=$NUM_GPUS src/train.py
else
    echo "Using single GPU or CPU training"
    python src/train.py
fi

echo "Training completed."
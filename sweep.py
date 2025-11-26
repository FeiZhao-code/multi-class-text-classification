# sweep.py - 用于超参数搜索

import wandb
from config import CONFIG
import subprocess
import os

# 定义sweep配置
sweep_config = {
    "method": "random",
    "metric": {"name": "val_macro_f1", "goal": "maximize"},
    "parameters": {
        "learning_rate": {"values": [1e-5, 2e-5, 5e-5]},
        "train_batch_size": {"values": [8, 16, 32]},
        "epochs": {"values": [2, 3, 5]},
        "weight_decay": {"values": [0.0, 0.01, 0.1]},
        "warmup_ratio": {"values": [0.0, 0.1, 0.2]}
    }
}

def train():
    # 获取sweep参数
    config = wandb.config

    # 运行训练脚本，传递参数
    cmd = [
        "python", "src/train.py",
        "--learning_rate", str(config.learning_rate),
        "--train_batch_size", str(config.train_batch_size),
        "--epochs", str(config.epochs),
        "--weight_decay", str(config.weight_decay),
        "--warmup_ratio", str(config.warmup_ratio)
    ]
    subprocess.run(cmd)

if __name__ == "__main__":
    # 初始化sweep
    sweep_id = wandb.sweep(sweep_config, project="text-classification")
    # 运行sweep代理
    wandb.agent(sweep_id, function=train, count=10)  # 运行10次实验
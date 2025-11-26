# reproduce_best.py - 复现最佳超参数配置

import wandb
import subprocess
import os

def get_best_config():
    api = wandb.Api()
    runs = api.runs("text-classification")  # 项目名

    best_run = None
    best_metric = 0.0

    for run in runs:
        if run.state == "finished":
            try:
                val_macro_f1 = run.summary.get("val_macro_f1", 0)
                if val_macro_f1 > best_metric:
                    best_metric = val_macro_f1
                    best_run = run
            except:
                pass

    if best_run:
        config = best_run.config
        print(f"Best run: {best_run.name}, Macro F1: {best_metric}")
        return config
    else:
        print("No finished runs found.")
        return None

def reproduce(config):
    # 构建命令行参数
    cmd = ["python", "src/train.py"]
    for key, value in config.items():
        if key in ["learning_rate", "train_batch_size", "epochs", "weight_decay", "warmup_ratio"]:
            cmd.extend([f"--{key}", str(value)])
    print("Running with config:", cmd)
    subprocess.run(cmd)

if __name__ == "__main__":
    config = get_best_config()
    if config:
        reproduce(config)
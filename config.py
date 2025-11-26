# config.py

import yaml
import argparse
import os
from transformers import BertTokenizer
import torch

def load_config():
    parser = argparse.ArgumentParser(description="Configuration for text classification")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--model_name', type=str, help='Model name')
    parser.add_argument('--data_dir', type=str, help='Data directory')
    parser.add_argument('--train_batch_size', type=int, help='Training batch size')
    parser.add_argument('--eval_batch_size', type=int, help='Evaluation batch size')
    parser.add_argument('--learning_rate', type=float, help='Learning rate')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--weight_decay', type=float, help='Weight decay')
    parser.add_argument('--warmup_ratio', type=float, help='Warmup ratio')
    parser.add_argument('--max_length', type=int, help='Max sequence length')
    parser.add_argument('--seed', type=int, help='Random seed')
    # 添加更多参数根据需要

    args = parser.parse_args()

    # 加载YAML配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 命令行参数覆盖
    for key, value in vars(args).items():
        if value is not None and key != 'config':
            config[key.lower()] = value

    # 处理变量替换，如 ${data_dir}
    def expand_vars(cfg):
        for key, value in cfg.items():
            if isinstance(value, str) and '${data_dir}' in value:
                cfg[key] = value.replace('${data_dir}', cfg['data_dir'])
    expand_vars(config)

    # 类型转换
    config['max_length'] = int(config['max_length'])
    config['train_batch_size'] = int(config['train_batch_size'])
    config['eval_batch_size'] = int(config['eval_batch_size'])
    config['learning_rate'] = float(config['learning_rate'])
    config['epochs'] = int(config['epochs'])
    config['weight_decay'] = float(config['weight_decay'])
    config['warmup_ratio'] = float(config['warmup_ratio'])
    config['seed'] = int(config['seed'])
    config['gpu_ids'] = config.get('gpu_ids', [0])  # 默认单GPU
    config['use_distributed'] = config.get('use_distributed', False)

    return config

# 加载配置
CONFIG = load_config()

# 提取变量
MODEL_NAME = CONFIG['model_name']
DATA_DIR = CONFIG['data_dir']
LABEL_FILE = CONFIG['label_file']
TRAIN_FILE = CONFIG['train_file']
DEV_FILE = CONFIG['dev_file']
TEST_FILE = CONFIG['test_file']
MODEL_SAVE_DIR = CONFIG['model_save_dir']
MAX_LENGTH = CONFIG['max_length']
TRAIN_BATCH_SIZE = CONFIG['train_batch_size']
EVAL_BATCH_SIZE = CONFIG['eval_batch_size']
LEARNING_RATE = CONFIG['learning_rate']
EPOCHS = CONFIG['epochs']
WEIGHT_DECAY = CONFIG['weight_decay']
WARMUP_RATIO = CONFIG['warmup_ratio']
SEED = CONFIG['seed']
GPU_IDS = CONFIG['gpu_ids']
USE_DISTRIBUTED = CONFIG['use_distributed']

# 动态加载标签
def load_labels():
    with open(LABEL_FILE, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]
    return labels

LABELS = load_labels()
NUM_LABELS = len(LABELS)
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = {i: label for i, label in enumerate(LABELS)}

# 设备和tokenizer
if GPU_IDS and torch.cuda.is_available():
    DEVICE = torch.device(f"cuda:{GPU_IDS[0]}")
else:
    DEVICE = torch.device("cpu")
TOKENIZER = BertTokenizer.from_pretrained(MODEL_NAME)
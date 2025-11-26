# src/dataset.py

import json
import torch
from torch.utils.data import Dataset
import os
# 添加上级路径到 sys.path 以导入本地模块
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LABEL_TO_ID

class TextClassificationDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = []
        self.labels = []

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = item['text']
                label_str = item['label']
                
                if label_str not in LABEL_TO_ID:
                    raise ValueError(f"Unknown label: {label_str} in {file_path}")
                
                self.texts.append(text)
                self.labels.append(LABEL_TO_ID[label_str])  # 转为整数 ID

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }
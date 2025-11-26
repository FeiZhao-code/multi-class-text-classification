# src/model.py

from transformers import BertForSequenceClassification, AutoConfig
import os
# 添加上级路径到 sys.path 以导入本地模块
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_NAME, NUM_LABELS, ID_TO_LABEL

def get_model():
    # 创建配置，注入 id2label（便于后续推理识别标签名）
    config = AutoConfig.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID_TO_LABEL,
        label2id={v: k for k, v in ID_TO_LABEL.items()}
    )
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, config=config)
    return model
# src/train.py

import os
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, classification_report, f1_score
import logging
from tqdm import tqdm
import wandb
import torch.distributed as dist
import os
# 添加上级路径到 sys.path 以导入本地模块
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    TRAIN_FILE,
    DEV_FILE,
    MODEL_SAVE_DIR,
    TRAIN_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    EPOCHS,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    DEVICE,
    TOKENIZER,
    NUM_LABELS,
    MODEL_NAME,
    MAX_LENGTH,
    SEED,
    GPU_IDS,
    USE_DISTRIBUTED
)
from model import get_model
from dataset import TextClassificationDataset

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')

    logger.info(f"Validation Loss: {avg_loss:.4f}, Accuracy: {acc:.4f}, Macro F1: {macro_f1:.4f}, Weighted F1: {weighted_f1:.4f}")
    logger.info("\n" + classification_report(all_labels, all_preds, digits=4))

    return avg_loss, acc, macro_f1, weighted_f1

def main():
    # 分布式初始化
    if USE_DISTRIBUTED and len(GPU_IDS) > 1:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        is_main_process = rank == 0
    else:
        device = DEVICE
        rank = 0
        is_main_process = True

    # 初始化 wandb（只在主进程）
    if is_main_process:
        wandb.init(project="text-classification", config={
            "model_name": MODEL_NAME,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "max_length": MAX_LENGTH,
            "seed": SEED,
            "gpu_ids": GPU_IDS,
            "use_distributed": USE_DISTRIBUTED
        })

    logger.info("Loading datasets...")
    train_dataset = TextClassificationDataset(TRAIN_FILE, TOKENIZER)
    dev_dataset = TextClassificationDataset(DEV_FILE, TOKENIZER)

    if USE_DISTRIBUTED and len(GPU_IDS) > 1:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        dev_sampler = DistributedSampler(dev_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, sampler=train_sampler)
        dev_loader = DataLoader(dev_dataset, batch_size=EVAL_BATCH_SIZE, sampler=dev_sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
        dev_loader = DataLoader(dev_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False)

    logger.info(f"Initializing model for {NUM_LABELS}-class classification...")
    model = get_model().to(device)

    # 多GPU支持
    if USE_DISTRIBUTED and len(GPU_IDS) > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
        logger.info(f"Using DDP with rank {rank}, world_size {world_size}")
    elif len(GPU_IDS) > 1 and not USE_DISTRIBUTED:
        model = torch.nn.DataParallel(model, device_ids=GPU_IDS)
        logger.info(f"Using DataParallel with GPUs: {GPU_IDS}")
    elif GPU_IDS:
        logger.info(f"Using single GPU: {GPU_IDS[0]}")
    else:
        logger.info("Using CPU")

    # 优化器与学习率调度
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    best_metric = 0.0  # 我们用 Macro F1 作为主指标（也可改用 accuracy）
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    logger.info("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
            optimizer.zero_grad()

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            total_train_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_train_loss = total_train_loss / len(train_loader)
        if is_main_process:
            logger.info(f"Average training loss: {avg_train_loss:.4f}")
            wandb.log({"epoch": epoch + 1, "train_loss": avg_train_loss})

        # 验证
        val_loss, val_acc, val_macro_f1, val_weighted_f1 = evaluate(model, dev_loader, device)
        if is_main_process:
            wandb.log({"epoch": epoch + 1, "val_loss": val_loss, "val_accuracy": val_acc, "val_macro_f1": val_macro_f1, "val_weighted_f1": val_weighted_f1})

        # 保存最佳模型（基于 Macro F1，更适合类别不平衡的多分类）
        if val_macro_f1 > best_metric:
            best_metric = val_macro_f1
            if is_main_process:
                logger.info(f"New best model with Macro F1: {best_metric:.4f}. Saving...")
                # 对于 DDP，访问内部模型
                if USE_DISTRIBUTED and len(GPU_IDS) > 1:
                    model.module.save_pretrained(MODEL_SAVE_DIR)
                else:
                    model.save_pretrained(MODEL_SAVE_DIR)
                TOKENIZER.save_pretrained(MODEL_SAVE_DIR)
                # 记录模型 artifact
                artifact = wandb.Artifact("best_model", type="model")
                artifact.add_dir(MODEL_SAVE_DIR)
                wandb.log_artifact(artifact)

    if is_main_process:
        logger.info("Training completed.")
        wandb.finish()

if __name__ == "__main__":
    main()
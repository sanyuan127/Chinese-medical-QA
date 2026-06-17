"""
COV-BIGRU 训练脚本

超参数：
  - 损失函数：BCELoss
  - 学习率：3e-3
  - Batch Size：64
  - Epoch：30
  - 优化器：Adam

执行：python -m model.train
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

import config
from model.cov_bigru import COVBIGRU
from model.dataset import TextPairDataset


# ----------------------------------------------------------------------
# 工具：评价指标
# ----------------------------------------------------------------------
def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5):
    """Accuracy / Precision / Recall / F1"""
    y_hat = (y_pred >= threshold).astype(np.int32)
    y_t = y_true.astype(np.int32)
    TP = int(((y_hat == 1) & (y_t == 1)).sum())
    TN = int(((y_hat == 0) & (y_t == 0)).sum())
    FP = int(((y_hat == 1) & (y_t == 0)).sum())
    FN = int(((y_hat == 0) & (y_t == 1)).sum())

    acc = (TP + TN) / max(1, len(y_t))
    pre = TP / max(1, TP + FP)
    rec = TP / max(1, TP + FN)
    f1 = 2 * pre * rec / max(1e-8, pre + rec)
    return {
        "accuracy": acc,
        "precision": pre,
        "recall": rec,
        "f1": f1,
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
    }


def calc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """简易 AUC（梯形积分法）"""
    order = np.argsort(-y_score)
    y_t = y_true[order]
    P = max(1, int((y_t == 1).sum()))
    N = max(1, int((y_t == 0).sum()))
    tpr_pts, fpr_pts = [], []
    tp, fp = 0, 0
    prev_score = None
    for s, y in zip(y_score[order], y_t):
        if prev_score is not None and s != prev_score:
            tpr_pts.append(tp / P)
            fpr_pts.append(fp / N)
        if y == 1:
            tp += 1
        else:
            fp += 1
        prev_score = s
    tpr_pts.append(tp / P)
    fpr_pts.append(fp / N)
    # 梯形积分
    auc = 0.0
    for i in range(1, len(tpr_pts)):
        auc += (fpr_pts[i] - fpr_pts[i - 1]) * (tpr_pts[i] + tpr_pts[i - 1]) / 2
    return float(auc)


# ----------------------------------------------------------------------
# 训练 / 验证
# ----------------------------------------------------------------------
def evaluate(model, loader, device):
    model.eval()
    y_true, y_score = [], []
    with torch.no_grad():
        for batch in loader:
            logits, _ = model(
                batch["input_ids1"].to(device),
                batch["attention_mask1"].to(device),
                batch["input_ids2"].to(device),
                batch["attention_mask2"].to(device),
            )
            prob = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            y_score.extend(prob.tolist())
            y_true.extend(batch["label"].numpy().tolist())
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    metrics = calc_metrics(y_true, y_score, threshold=0.6)
    metrics["auc"] = calc_auc(y_true, y_score)
    return metrics


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed(42)
    device = torch.device(config.DEVICE)
    print(f"[INFO] 训练设备: {device}")

    # 数据加载
    dataset = TextPairDataset(config.TRAIN_DATA_PATH)
    n = len(dataset)
    train_size = int(n * 0.95)
    val_size = n - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    print(f"[INFO] 训练集 {train_size} 条，验证集 {val_size} 条")

    train_loader = DataLoader(
        train_set, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_set, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0
    )

    # 模型
    model = COVBIGRU().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    bce = nn.BCEWithLogitsLoss()

    # 训练
    history = []
    Path(config.MODEL_DIR).mkdir(parents=True, exist_ok=True)
    for epoch in range(1, config.NUM_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()
        for batch in train_loader:
            optim.zero_grad()
            logits, _ = model(
                batch["input_ids1"].to(device),
                batch["attention_mask1"].to(device),
                batch["input_ids2"].to(device),
                batch["attention_mask2"].to(device),
            )
            labels = batch["label"].to(device).unsqueeze(-1)
            loss = bce(logits, labels)
            loss.backward()
            optim.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(1, len(train_loader))
        # 在关键 epoch 评估
        if epoch in (1, 11, 21) or epoch == config.NUM_EPOCHS:
            metrics = evaluate(model, val_loader, device)
            print(
                f"[Epoch {epoch:02d}] loss={avg_loss:.4f} "
                f"acc={metrics['accuracy']:.4f} pre={metrics['precision']:.4f} "
                f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f} "
                f"auc={metrics['auc']:.4f} ({time.time()-t0:.1f}s)"
            )
            history.append({"epoch": epoch, **metrics})
        else:
            print(f"[Epoch {epoch:02d}] loss={avg_loss:.4f} ({time.time()-t0:.1f}s)")

    # 保存权重
    torch.save(model.state_dict(), config.ENCODER_WEIGHTS)
    print(f"[INFO] 已保存模型权重到 {config.ENCODER_WEIGHTS}")

    # 保存训练历史
    with open(
        os.path.join(config.MODEL_DIR, "train_history.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

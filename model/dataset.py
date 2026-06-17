"""
文本相似度训练数据集

输入数据格式（json）:
[
  {"sent1": "句子1", "sent2": "句子2", "label": 0/1},
  ...
]
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import Dataset

from model.cov_bigru import get_tokenizer
import config


class TextPairDataset(Dataset):
    """句子对相似度数据集"""

    def __init__(self, json_path: str):
        self.items: List[Dict] = []
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"训练数据不存在: {json_path}")
        with open(path, "r", encoding="utf-8") as f:
            self.items = json.load(f)
        if not self.items:
            raise ValueError("训练数据为空，请检查 JSON 文件")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        tok = get_tokenizer()
        enc1 = tok(
            item["sent1"],
            max_length=config.MAX_SEQ_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        enc2 = tok(
            item["sent2"],
            max_length=config.MAX_SEQ_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids1": enc1["input_ids"].squeeze(0),
            "attention_mask1": enc1["attention_mask"].squeeze(0),
            "input_ids2": enc2["input_ids"].squeeze(0),
            "attention_mask2": enc2["attention_mask"].squeeze(0),
            "label": torch.tensor(float(item["label"]), dtype=torch.float32),
        }

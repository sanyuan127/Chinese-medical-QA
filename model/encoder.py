"""
推理用文本编码器：加载训练好的 COV-BIGRU，对外暴露 encode_text 接口

支持两种模式：
  1) 已训练模式：使用训练好的 COV-BIGRU 权重
  2) 零样本模式：未训练或权重缺失时，回退到 chinese-bert-wwm 的 [CLS] 句向量
"""
from __future__ import annotations

import os
from typing import List

import numpy as np
import torch

import config
from model.cov_bigru import COVBIGRU, get_tokenizer


class TextEncoder:
    _instance = None

    def __init__(self):
        self.device = torch.device(config.DEVICE)
        self.tok = get_tokenizer()
        self.model = None
        self.mode = "fallback"  # 'trained' or 'fallback'
        self._load()

    # ------------------------------------------------------------------
    def _load(self):
        if os.path.exists(config.ENCODER_WEIGHTS):
            try:
                self.model = COVBIGRU(with_classifier=False).to(self.device)
                state = torch.load(
                    config.ENCODER_WEIGHTS, map_location=self.device
                )
                self.model.load_state_dict(state, strict=False)
                self.model.eval()
                self.mode = "trained"
                print(f"[Encoder] 已加载 COV-BIGRU 权重: {config.ENCODER_WEIGHTS}")
                return
            except Exception as e:
                print(f"[Encoder] 加载权重失败：{e}，回退到 fallback 模式")

        # fallback：使用 BERT 句向量
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(config.BERT_MODEL_NAME).to(self.device)
        self.model.eval()
        self.mode = "fallback"
        print("[Encoder] 使用 BERT fallback 模式（未加载 COV-BIGRU 权重）")

    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, texts: List[str]) -> np.ndarray:
        """
        输入：文本列表
        输出：(N, ENCODER_DIM) 的 float32 numpy 数组
        """
        if not texts:
            return np.zeros((0, config.ENCODER_DIM), dtype=np.float32)

        enc = self.tok(
            texts,
            max_length=config.MAX_SEQ_LEN,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        if self.mode == "trained":
            vecs = self.model.encode(input_ids, attention_mask)
        else:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # 句向量 = [CLS] hidden state
            vecs = out.last_hidden_state[:, 0, :]
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1)

        return vecs.cpu().numpy().astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


# 全局单例
def get_encoder() -> TextEncoder:
    if TextEncoder._instance is None:
        TextEncoder._instance = TextEncoder()
    return TextEncoder._instance

"""
COV-BIGRU 文本编码器

结构：
  文本表示层：BERT（默认使用 chinese-bert-wwm 作为预训练模型）
  特征编码层：Conv1d -> BatchNorm -> BiGRU -> BatchNorm -> Linear -> BatchNorm -> L2 Norm
  相似度计算层：归一化后的内积（等价于余弦相似度）

孪生网络：左右塔共享参数
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, BertTokenizer

import config


class TextEncoderTower(nn.Module):
    """单塔文本编码器（卷积 + 双向 GRU + 全连接 + L2 归一化）"""

    def __init__(self):
        super().__init__()
        # 一维卷积参数
        # 输入向量在卷积前需把 (B, T, H) -> (B, H, T)
        # 输出通道 384，卷积核 5
        self.conv = nn.Conv1d(
            in_channels=config.CNN_IN_CHANNELS,
            out_channels=config.CNN_OUT_CHANNELS,
            kernel_size=config.CNN_KERNEL_SIZE,
            stride=config.CNN_STRIDE,
            padding=config.CNN_PADDING,
        )
        self.bn_conv = nn.BatchNorm1d(config.CNN_OUT_CHANNELS)

        # 双向 GRU，input=384, hidden=192
        self.bigru = nn.GRU(
            input_size=config.BIGRU_INPUT_SIZE,
            hidden_size=config.BIGRU_HIDDEN_SIZE,
            batch_first=True,
            bidirectional=config.BIGRU_BIDIRECTIONAL,
        )
        # 双向 -> 输出维度 384，时间步 16 -> 拼成 6144
        self.bn_bigru = nn.BatchNorm1d(config.BIGRU_HIDDEN_SIZE * 2)

        # 全连接层将卷积后的特征压到 768 维
        seq_len_after_conv = self._calc_seq_len(config.MAX_SEQ_LEN)
        flat_dim = seq_len_after_conv * (config.BIGRU_HIDDEN_SIZE * 2)
        self.fc = nn.Linear(flat_dim, config.ENCODER_DIM)
        self.bn_fc = nn.BatchNorm1d(config.ENCODER_DIM)

    @staticmethod
    def _calc_seq_len(input_len: int) -> int:
        """计算卷积后的序列长度"""
        k = config.CNN_KERNEL_SIZE
        p = config.CNN_PADDING
        s = config.CNN_STRIDE
        return (input_len + 2 * p - k) // s + 1

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        输入：hidden_states -> (B, T, H=768)  来自 MC-BERT 的输出
        输出：归一化后的文本向量 -> (B, ENCODER_DIM)
        """
        # (B, T, H) -> (B, H, T) 给 Conv1d
        x = hidden_states.transpose(1, 2)
        x = self.conv(x)
        x = self.bn_conv(x)
        x = F.relu(x)

        # (B, H, T) -> (B, T, H) 给 GRU
        x = x.transpose(1, 2)
        gru_out, _ = self.bigru(x)  # (B, T, H*2)

        # 时间步 * hidden 拼接，再送入全连接
        B, T, H = gru_out.shape
        x = gru_out.contiguous().view(B, T * H)
        x = self.fc(x)
        x = self.bn_fc(x)
        x = F.relu(x)

        # L2 归一化，使内积 = 余弦相似度
        x = F.normalize(x, p=2, dim=-1)
        return x


class COVBIGRU(nn.Module):
    """
    COV-BIGRU 文本编码器（孪生结构）

    - bert：MC-BERT / chinese-bert-wwm 预训练模型
    - tower：左右共享的特征编码塔
    - cls_head：可选二分类头（训练时使用）
    """

    def __init__(self, bert_model_name: str | None = None, with_classifier: bool = True):
        super().__init__()
        model_name = bert_model_name or config.BERT_MODEL_NAME
        self.bert = AutoModel.from_pretrained(model_name)
        self.tower = TextEncoderTower()
        self.with_classifier = with_classifier
        if with_classifier:
            # 余弦相似度（用内积代替）经 Sigmoid 得到 0~1
            # 这里再加一层简单分类头以提升训练稳定性
            self.classifier = nn.Sequential(
                nn.Linear(config.ENCODER_DIM * 3, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 1),
            )

    # ------------------------------------------------------------------
    # 单塔编码：用于推理 & 向量化
    # ------------------------------------------------------------------
    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        输入 BERT 的 token id，返回归一化后的 768 维向量
        """
        with torch.no_grad() if not self.training else torch.enable_grad():
            bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # 取 BERT 的所有时间步输出
        hidden = bert_out.last_hidden_state  # (B, T, H)
        return self.tower(hidden)

    # ------------------------------------------------------------------
    # 孪生前向：训练用
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids1: torch.Tensor,
        attention_mask1: torch.Tensor,
        input_ids2: torch.Tensor,
        attention_mask2: torch.Tensor,
    ):
        u = self.encode(input_ids1, attention_mask1)
        v = self.encode(input_ids2, attention_mask2)

        # 使用内积 = 余弦相似度（已 L2 归一化）
        cos_sim = (u * v).sum(dim=-1, keepdim=True)  # (B, 1)

        if not self.with_classifier:
            return cos_sim

        # 分类头特征：u, v, |u - v| 拼接（Sentence-BERT 风格，训练更稳定）
        feat = torch.cat([u, v, torch.abs(u - v)], dim=-1)  # (B, 3*ENCODER_DIM)
        logits = self.classifier(feat)  # (B, 1)
        return logits, cos_sim


# ----------------------------------------------------------------------
# 工具函数：分词器
# ----------------------------------------------------------------------
_TOKENIZER = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = BertTokenizer.from_pretrained(config.BERT_MODEL_NAME)
    return _TOKENIZER


def encode_text(text: str):
    """把单条文本转成 BERT 输入张量（CPU 上即可）"""
    tok = get_tokenizer()
    enc = tok(
        text,
        max_length=config.MAX_SEQ_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]

"""Dynamix 轻量级三面写谱模型（V0.2 多槽位空间热力图架构）。

专为小样本高质量 Ranked 谱面（30~300张）设计，参数量约 3.1M：
- 主干：5层多尺度膨胀残差 TCN (dilation=1,2,4,8,16) + 2层 BiGRU
- 输入：4轨分轨网格特征 [B, T, 4, 78] + 小节相位 + 区域/难度/密度/谱风条件
- 输出：
  - logits:            [B, T, 3, 4]  三面 x (NORMAL, CHAIN, HOLD_START, HOLD_BODY)
  - front_slot_logits: [B, T, 10]    底面 10 槽位空间概率热力图（支持同帧双押/多押与自然走位）
  - side_slot_logits:  [B, T, 2, 5]  左/右面各 5 槽位空间概率热力图
  - wid_pred:          [B, T, 3]     三面正面等效视觉宽度预测 [0.5, 2.2]
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class DilatedResBlock(nn.Module):
    """带膨胀卷积的残差时间块，用于捕捉多尺度节奏型、鼓点瞬态与段落起伏。"""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm2 = nn.GroupNorm(8, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.conv1(x))))
        h = self.drop(self.act(self.norm2(self.conv2(h))))
        return x + h


class DynamixChartNet(nn.Module):
    def __init__(
        self,
        num_stems: int = 4,
        feat_per_stem: int = 78,
        hidden_dim: int = 256,
        grid_div: int = 48,
        num_front_slots: int = 10,
        num_side_slots: int = 5,
        max_styles: int = 64,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.grid_div = grid_div
        self.num_front_slots = num_front_slots
        self.num_side_slots = num_side_slots
        self.max_styles = max_styles

        in_dim = num_stems * feat_per_stem
        self.audio_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 小节内拍点相位嵌入（强拍/次强拍/16分/三连音）
        self.beat_emb = nn.Embedding(grid_div, 32)
        self.region_emb = nn.Embedding(3, 16)
        self.style_emb = nn.Embedding(max_styles, 32)
        self.scalar_proj = nn.Linear(2, 32)

        cond_dim = 32 + 16 + 16 + 32 + 32
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim + cond_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # 5层膨胀 TCN，感受野扩展至 >2 小节，更好理解段落留白与爆发
        self.tcn = nn.Sequential(
            DilatedResBlock(hidden_dim, dilation=1, dropout=dropout),
            DilatedResBlock(hidden_dim, dilation=2, dropout=dropout),
            DilatedResBlock(hidden_dim, dilation=4, dropout=dropout),
            DilatedResBlock(hidden_dim, dilation=8, dropout=dropout),
            DilatedResBlock(hidden_dim, dilation=16, dropout=dropout),
        )

        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 多任务输出头
        self.note_head = nn.Linear(hidden_dim, 3 * 4)
        self.front_slot_head = nn.Linear(hidden_dim, num_front_slots)
        self.side_slot_head = nn.Linear(hidden_dim, 2 * num_side_slots)
        self.wid_head = nn.Linear(hidden_dim, 3)

    def forward(
        self,
        features: torch.Tensor,      # [B, T, 4, 78]
        beat_phase: torch.Tensor,    # [B, T] long
        left_region: torch.Tensor,   # [B] long
        right_region: torch.Tensor,  # [B] long
        style_id: torch.Tensor,      # [B] long
        scalars: torch.Tensor,       # [B, 2] float
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, _, _ = features.shape
        x = features.reshape(bsz, seq_len, -1)
        h_audio = self.audio_proj(x)

        h_beat = self.beat_emb(beat_phase % self.grid_div)
        h_lreg = self.region_emb(left_region).unsqueeze(1).expand(-1, seq_len, -1)
        h_rreg = self.region_emb(right_region).unsqueeze(1).expand(-1, seq_len, -1)
        h_style = self.style_emb(style_id.clamp(0, self.max_styles - 1)).unsqueeze(1).expand(-1, seq_len, -1)
        h_scal = self.scalar_proj(scalars).unsqueeze(1).expand(-1, seq_len, -1)

        h = self.fuse(torch.cat([h_audio, h_beat, h_lreg, h_rreg, h_style, h_scal], dim=-1))
        h_tcn = self.tcn(h.transpose(1, 2)).transpose(1, 2)
        h_seq, _ = self.bigru(h_tcn)
        h_out = self.out_norm(h_tcn + h_seq)

        logits = self.note_head(h_out).view(bsz, seq_len, 3, 4)
        front_slot_logits = self.front_slot_head(h_out)
        side_slot_logits = self.side_slot_head(h_out).view(bsz, seq_len, 2, self.num_side_slots)
        wid_pred = 0.5 + torch.sigmoid(self.wid_head(h_out)) * 1.7

        return {
            "logits": logits,
            "front_slot_logits": front_slot_logits,
            "side_slot_logits": side_slot_logits,
            "wid_pred": wid_pred,
        }

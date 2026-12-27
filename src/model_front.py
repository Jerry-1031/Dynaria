"""Dynamix V0.3 纯正面专精模型（Front-Only Master）。

核心架构特性：
1. 三路音乐感知融合：
   - Demucs 4轨精细声学特征 [B, T, 4, 78] + 动态四轨声部注意力门控（Stem Attention）
   - 冻结 MERT-v1-95M 逐帧音色/曲风语义 [B, T, 768]（高 Dropout 防单曲记忆）
   - 6维全曲宏观与动态冲击特征 [B, T, 6]（曲目进度、小节响度全曲排名、突发冲击、Lead显著度）
2. 长程主干（支持 16~32 小节大窗口）：
   - 5层多尺度膨胀残差 TCN (dilation=1,2,4,8,16)
   - 2层 BiGRU
   - 2层 Pre-LN Transformer Encoder（FlashAttention/SDPA 全局跨段落自注意力）
3. 纯正面三大专精头：
   - note_logits:  [B, T, 4]  (NORMAL, CHAIN, HOLD_START, HOLD_BODY)
   - slot_logits:  [B, T, 10] (10槽位空间分布热力图，天然支持双押/多押/流畅走位)
   - width_logits: [B, T, 5]  (五档离散键宽分类：米粒0.5 / 小键0.8 / 正常1.0 / 宽键1.6 / 超宽2.8)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

WIDTH_BINS = [0.65, 0.90, 1.30, 2.20]
WIDTH_CLASS_VALUES = [0.50, 0.80, 1.00, 1.60, 2.80]
WIDTH_CLASS_NAMES = ["米粒(0.5)", "小键(0.8)", "正常(1.0)", "宽键(1.6)", "超宽(2.8)"]


def width_to_class_np(widths):
    """将连续宽度映射为 0..4 五档键宽类别。"""
    import numpy as np
    return np.digitize(widths, WIDTH_BINS).astype(np.int64)


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.conv1(x))))
        h = self.drop(self.act(self.norm2(self.conv2(h))))
        return x + h


class FrontMasterNet(nn.Module):
    def __init__(
        self,
        num_stems: int = 4,
        feat_per_stem: int = 78,
        mert_dim: int = 768,
        macro_dim: int = 6,
        hidden_dim: int = 256,
        grid_div: int = 48,
        num_slots: int = 10,
        num_width_classes: int = 5,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.grid_div = grid_div
        self.num_slots = num_slots
        self.num_width_classes = num_width_classes

        # 1. MERT 音色/曲风语义投影（较高 Dropout 防止背诵单曲指纹）
        self.mert_proj = nn.Sequential(
            nn.LayerNorm(mert_dim),
            nn.Dropout(0.45),
            nn.Linear(mert_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        # 2. 宏观特征投影
        self.macro_proj = nn.Sequential(
            nn.Linear(macro_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # 3. 四轨动态声部注意力门控（根据 MERT 音色 + 宏观状态动态决定每帧重点采哪条音轨）
        self.stem_gate = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.GELU(),
            nn.Linear(64, num_stems),
            nn.Sigmoid(),
        )

        # 4. 四轨声学投影
        self.stem_proj = nn.Sequential(
            nn.Linear(num_stems * feat_per_stem, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 5. 小节相位 + 难度/密度条件
        self.beat_emb = nn.Embedding(grid_div, 32)
        self.scalar_proj = nn.Linear(2, 32)

        fuse_in = hidden_dim + 128 + 32 + 32 + 32
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # 6. 多尺度 TCN + BiGRU + 全局 Transformer Encoder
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
        self.mid_norm = nn.LayerNorm(hidden_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 7. 纯正面三大专精输出头
        self.note_head = nn.Linear(hidden_dim, 4)
        self.slot_head = nn.Linear(hidden_dim, num_slots)
        self.width_head = nn.Linear(hidden_dim, num_width_classes)

    def forward(
        self,
        stem_feats: torch.Tensor,   # [B, T, 4, 78]
        mert_feats: torch.Tensor,   # [B, T, 768]
        macro_feats: torch.Tensor,  # [B, T, 6]
        beat_phase: torch.Tensor,   # [B, T] long
        scalars: torch.Tensor,      # [B, 2] float
        stem_scale: torch.Tensor | None = None,  # 可选推理期手动四轨推子 [1, 1, 4, 1]
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, _, _ = stem_feats.shape

        h_mert = self.mert_proj(mert_feats)
        h_macro = self.macro_proj(macro_feats)

        # 动态四轨门控（输出范围 [0.25, 1.75]，保留残差稳定梯度）
        gate = 0.25 + 1.5 * self.stem_gate(torch.cat([h_mert, h_macro], dim=-1))  # [B, T, 4]
        gated_stems = stem_feats * gate.unsqueeze(-1)
        if stem_scale is not None:
            gated_stems = gated_stems * stem_scale

        h_stem = self.stem_proj(gated_stems.reshape(bsz, seq_len, -1))
        h_beat = self.beat_emb(beat_phase % self.grid_div)
        h_scal = self.scalar_proj(scalars).unsqueeze(1).expand(-1, seq_len, -1)

        h = self.fuse(torch.cat([h_stem, h_mert, h_macro, h_beat, h_scal], dim=-1))
        h_tcn = self.tcn(h.transpose(1, 2)).transpose(1, 2)
        h_gru, _ = self.bigru(h_tcn)
        h_mid = self.mid_norm(h_tcn + h_gru)
        h_global = self.transformer(h_mid)
        h_out = self.out_norm(h_mid + h_global)

        return {
            "note_logits": self.note_head(h_out),    # [B, T, 4]
            "slot_logits": self.slot_head(h_out),    # [B, T, 10]
            "width_logits": self.width_head(h_out),  # [B, T, 5]
            "stem_gate": gate,                       # [B, T, 4]
        }

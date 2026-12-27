"""Dynamix V0.4 阶段一：纯正面采音与多难度舍音底座（FrontOnsetMaster）。

专为 746 张大数据集（含 148 首多难度对照）+ RTX 5070 Ti 12GB 定制，参数量约 8.8M：
- 彻底去掉键宽预测头，100% 算力聚焦「何时出键、舍弃哪些音、出什么键型、同帧出几颗键」
- 三路融合输入：Demucs 4轨 + 动态四轨门控 + 冻结 MERT-v1-95M 音色语义 + 6维宏观相对能量
- 加宽加深主干：hidden_dim=320，5层膨胀 TCN + 2层 BiGRU + 4层 Pre-LN Transformer Encoder（16小节长窗）
- 双专精输出头：
  1. note_logits:  [B, T, 4] -> (NORMAL, CHAIN, HOLD_START, HOLD_BODY)
  2. count_logits: [B, T, 4] -> 同帧正面音符计数分类 (0=无键, 1=单键, 2=双押, 3=三押及以上)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.25) -> None:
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


class FrontOnsetMaster(nn.Module):
    def __init__(
        self,
        num_stems: int = 4,
        feat_per_stem: int = 78,
        mert_dim: int = 768,
        macro_dim: int = 6,
        hidden_dim: int = 320,
        grid_div: int = 48,
        max_styles: int = 256,
        num_tf_layers: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.grid_div = grid_div
        self.max_styles = max_styles

        # 1. MERT 音色/曲风语义投影
        self.mert_proj = nn.Sequential(
            nn.LayerNorm(mert_dim),
            nn.Dropout(0.35),
            nn.Linear(mert_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
        )

        # 2. 6维全曲宏观能量与动态冲击投影
        self.macro_proj = nn.Sequential(
            nn.Linear(macro_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # 3. 难度定数 + 目标密度 + 谱师风格条件
        self.scalar_proj = nn.Sequential(
            nn.Linear(2, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.style_emb = nn.Embedding(max_styles, 32)
        self.beat_emb = nn.Embedding(grid_div, 32)

        # 4. 动态四轨声部门控（同时感知音色语义、宏观段落与目标难度，决定每小节采哪些轨/舍哪些轨）
        self.stem_gate = nn.Sequential(
            nn.Linear(160 + 32 + 32, 64),
            nn.GELU(),
            nn.Linear(64, num_stems),
            nn.Sigmoid(),
        )

        # 5. 四轨精细声学投影
        self.stem_proj = nn.Sequential(
            nn.Linear(num_stems * feat_per_stem, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        fuse_in = hidden_dim + 160 + 32 + 32 + 32 + 32
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # 6. 多尺度 TCN + BiGRU + 4层全局 Transformer Encoder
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
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_tf_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 7. 双专精输出头（无键宽干扰）
        self.note_head = nn.Linear(hidden_dim, 4)   # NORMAL, CHAIN, HOLD_START, HOLD_BODY
        self.count_head = nn.Linear(hidden_dim, 4)  # 0, 1, 2, 3+ 同帧音符数

    def forward(
        self,
        stem_feats: torch.Tensor,   # [B, T, 4, 78]
        mert_feats: torch.Tensor,   # [B, T, 768]
        macro_feats: torch.Tensor,  # [B, T, 6]
        beat_phase: torch.Tensor,   # [B, T] long
        scalars: torch.Tensor,      # [B, 2] float (diff_norm, density_norm)
        style_id: torch.Tensor,     # [B] long
        stem_scale: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, _, _ = stem_feats.shape

        h_mert = self.mert_proj(mert_feats)
        h_macro = self.macro_proj(macro_feats)
        h_scal = self.scalar_proj(scalars).unsqueeze(1).expand(-1, seq_len, -1)
        h_style = self.style_emb(style_id.clamp(0, self.max_styles - 1)).unsqueeze(1).expand(-1, seq_len, -1)
        h_beat = self.beat_emb(beat_phase % self.grid_div)

        gate = 0.25 + 1.5 * self.stem_gate(torch.cat([h_mert, h_macro, h_scal], dim=-1))
        gated_stems = stem_feats * gate.unsqueeze(-1)
        if stem_scale is not None:
            gated_stems = gated_stems * stem_scale

        h_stem = self.stem_proj(gated_stems.reshape(bsz, seq_len, -1))
        h = self.fuse(torch.cat([h_stem, h_mert, h_macro, h_beat, h_scal, h_style], dim=-1))

        h_tcn = self.tcn(h.transpose(1, 2)).transpose(1, 2)
        h_gru, _ = self.bigru(h_tcn)
        h_mid = self.mid_norm(h_tcn + h_gru)
        h_global = self.transformer(h_mid)
        h_out = self.out_norm(h_mid + h_global)

        return {
            "note_logits": self.note_head(h_out),    # [B, T, 4]
            "count_logits": self.count_head(h_out),  # [B, T, 4]
            "stem_gate": gate,
        }

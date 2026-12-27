"""Dynamix V0.5 阶段一：抗泄洪 + 乐句呼吸 + 激活 Hold/Chain 纯正面采音底座。

相对 V0.4 的核心升级：
1. 4类互斥 Softmax 键型头（0=留白 / 1=NORMAL / 2=CHAIN / 3=HOLD_START）+ 独立 HOLD_BODY 延伸通道，
   彻底解决 V0.4 中 HOLD 几乎不出、全退化为碎 NORMAL 泄洪的问题
2. 仅在真实出键帧上监督多押计数（0=单键 / 1=双押 / 2=三押+），避免 85% 空帧淹没多押判断
3. 配合休止呼吸边界惩罚（Gap-Boundary Weighting）与半小节物量一致性 Loss（Density-Budget Loss）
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


class FrontOnsetV05(nn.Module):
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
        enable_meter_head: bool = False,
    ) -> None:
        super().__init__()
        self.grid_div = grid_div
        self.max_styles = max_styles
        self.enable_meter_head = bool(enable_meter_head)
        macro_h = 64 if macro_dim >= 20 else 32

        self.mert_proj = nn.Sequential(
            nn.LayerNorm(mert_dim),
            nn.Dropout(0.35),
            nn.Linear(mert_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
        )
        self.macro_proj = nn.Sequential(
            nn.Linear(macro_dim, macro_h),
            nn.LayerNorm(macro_h),
            nn.GELU(),
        )
        self.scalar_proj = nn.Sequential(
            nn.Linear(2, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.style_emb = nn.Embedding(max_styles, 32)
        self.beat_emb = nn.Embedding(grid_div, 32)

        self.stem_gate = nn.Sequential(
            nn.Linear(160 + macro_h + 32, 64),
            nn.GELU(),
            nn.Linear(64, num_stems),
            nn.Sigmoid(),
        )
        self.stem_proj = nn.Sequential(
            nn.Linear(num_stems * feat_per_stem, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        fuse_in = hidden_dim + 160 + macro_h + 32 + 32 + 32
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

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

        # 三专精输出头 (+ V1.0 拍级细分头与自预测 Stem-Focus 头)
        self.type_head = nn.Linear(hidden_dim, 4)   # 互斥4类: 0=BLANK, 1=NORMAL, 2=CHAIN, 3=HOLD_START
        self.hold_head = nn.Linear(hidden_dim, 1)   # HOLD_BODY 延伸概率
        self.chord_head = nn.Linear(hidden_dim, 3)  # 出键帧多押数: 0=单键, 1=双押, 2=三押+
        if self.enable_meter_head:
            self.meter_head = nn.Linear(hidden_dim, 2)  # 0=二等分直拍(4/4), 1=三等分三连音(12/8)
            self.focus_head = nn.Linear(hidden_dim, 4)  # 自预测四轨关注度 logits

    def forward(
        self,
        stem_feats: torch.Tensor,   # [B, T, 4, 78]
        mert_feats: torch.Tensor,   # [B, T, 768]
        macro_feats: torch.Tensor,  # [B, T, 6]
        beat_phase: torch.Tensor,   # [B, T] long
        scalars: torch.Tensor,      # [B, 2] float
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

        out = {
            "type_logits": self.type_head(h_out),              # [B, T, 4]
            "hold_body_logits": self.hold_head(h_out).squeeze(-1),  # [B, T]
            "chord_logits": self.chord_head(h_out),            # [B, T, 3]
            "stem_gate": gate,
        }
        if self.enable_meter_head:
            out["meter_logits"] = self.meter_head(h_out)       # [B, T, 2]
            out["focus_logits"] = self.focus_head(h_out)       # [B, T, 4]
        return out

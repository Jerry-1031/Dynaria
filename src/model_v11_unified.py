"""Dynamix V1.1 正侧统一联合模型（UnifiedOnsetV11）。

将原先割裂的「阶段一正面采音」与「阶段三双侧编排」合并为同一套共享声学主干，
真正把 Dynamix 视作「双手演奏的三面统一乐器」：

核心升级：
1. 三面联合监督 + 并集总采音头（union_onset_head）：
   - 同时输出正面（键型/同拍Tap+Hold混押/长条体/多押）与左右双侧（键型/长条体/5槽Y位/5档动态键宽）
   - 只有 F=0 & L=0 & R=0 三面全空才是真休止，彻底告别「侧面独奏被当成正面空拍误罚」的矛盾
   - 前向直接输入左右板型（PAD/MIXER/MULTI/NONE），让正面与侧面原生学会交替接力、MIXER让位与双PAD协调
2. 修复 CFG 零向量陷阱：
   - 标量条件 [diff_norm, front_dens_norm, side_dens_norm, log_bpm_norm] 使用独立可学习 null_scalar_emb，
     CFG Dropout 时显式替换向量而非填 0，保证 0.0 -> Lv.11 -> Lv.15 严格单调
3. 显式注入物理网格速度 log(bpm/160) 与 V1.1 81维声学/28维乐句自相似特征：
   - 让模型明确知道当前是 128 BPM 还是 256 BPM 倍速曲，以及当前小节是否与前 1/2/4 小节旋律重复
4. 保留并激活拍级 MeterHead（二元/三元节拍门控）与无捷径 FocusHead（仅在屏蔽输入焦点时监督）。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.model_v05_onset import DilatedResBlock
from src.model_v07_side import (
    REGION_TO_ID,
    apply_region_type_mask,
    bucket_to_side_width,
    norm_width_to_bucket,
    parse_region_id,
)


class UnifiedOnsetV11(nn.Module):
    def __init__(
        self,
        num_stems: int = 4,
        feat_per_stem: int = 81,
        mert_dim: int = 768,
        macro_dim: int = 28,
        hidden_dim: int = 384,
        grid_div: int = 48,
        max_styles: int = 256,
        num_tf_layers: int = 5,
        dropout: float = 0.25,
        enable_mid32_head: bool = False,
    ) -> None:
        super().__init__()
        self.num_stems = num_stems
        self.feat_per_stem = feat_per_stem
        self.mert_dim = mert_dim
        self.macro_dim = macro_dim
        self.hidden_dim = hidden_dim
        self.grid_div = grid_div
        self.max_styles = max_styles
        self.enable_mid32_head = bool(enable_mid32_head)

        macro_h = 64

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
        # 5 维标量条件: [diff_norm, front_dens_norm, side_dens_norm, log_bpm_norm, max_fingers_norm]
        self.scalar_proj = nn.Sequential(
            nn.Linear(5, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        # 独立可学习的无条件 CFG 占位嵌入，根治 [0,0] 线性外推污染 Lv.11~13 难度映射
        self.null_scalar_emb = nn.Parameter(torch.zeros(32))

        self.region_emb = nn.Embedding(4, 16)
        self.style_emb = nn.Embedding(max_styles, 32)
        self.beat_emb = nn.Embedding(grid_div, 32)

        # 动态分轨门控：结合 MERT + 宏观乐句特征 + 标量难度 + 双侧板型
        self.stem_gate = nn.Sequential(
            nn.Linear(160 + macro_h + 32 + 32, 64),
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

        # fuse_in = stem(384) + mert(160) + macro(64) + beat(32) + scalar(32) + style(32) + L/R region(32)
        fuse_in = hidden_dim + 160 + macro_h + 32 + 32 + 32 + 32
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

        # 1. 三面并集总采音头（判断该拍是否属于真实音乐发声点 F ∪ L ∪ R）
        self.union_onset_head = nn.Linear(hidden_dim, 1)

        # 2. 正面专精分支（感知左右侧板类型，学会为 MIXER/PAD 留白与呼应）
        self.front_branch = nn.Sequential(
            nn.Linear(hidden_dim + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.front_type_head = nn.Linear(hidden_dim, 4)        # 0=BLANK, 1=NORMAL, 2=CHAIN, 3=HOLD_START
        self.front_tap_with_hold_head = nn.Linear(hidden_dim, 1)  # 同拍 Hold+Tap 混押标志
        self.front_hold_head = nn.Linear(hidden_dim, 1)        # HOLD_BODY 延伸概率
        self.front_chord_head = nn.Linear(hidden_dim, 3)       # 0=单键, 1=双押, 2=三押+
        if self.enable_mid32_head:
            # V1.1.5 轻量半格 +1/32 红键爆发头（在 48 网格每 1/16 步预测 (3k+1.5)/48 是否补高速红滑键，零显存增量！）
            self.front_mid32_chain_head = nn.Linear(hidden_dim, 1)

        # 3. 左/右侧板专精分支（同时接收本侧与对侧板型嵌入）
        half_d = hidden_dim // 2
        self.left_branch = nn.Sequential(
            nn.Linear(hidden_dim + 32, half_d),
            nn.LayerNorm(half_d),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.right_branch = nn.Sequential(
            nn.Linear(hidden_dim + 32, half_d),
            nn.LayerNorm(half_d),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.left_type_head = nn.Linear(half_d, 4)
        self.right_type_head = nn.Linear(half_d, 4)
        self.left_hold_head = nn.Linear(half_d, 1)
        self.right_hold_head = nn.Linear(half_d, 1)
        self.left_slot_head = nn.Linear(half_d, 5)
        self.right_slot_head = nn.Linear(half_d, 5)
        self.left_width_head = nn.Linear(half_d, 5)
        self.right_width_head = nn.Linear(half_d, 5)

        # 4. 乐理辅助头（二元/三元节拍门控 + 无捷径分轨关注度自预测）
        self.meter_head = nn.Linear(hidden_dim, 2)
        self.focus_head = nn.Linear(hidden_dim, 4)

    def forward(
        self,
        stem_feats: torch.Tensor,                 # [B, T, 4, 81]
        mert_feats: torch.Tensor,                 # [B, T, 768]
        macro_feats: torch.Tensor,                # [B, T, 28]
        beat_phase: torch.Tensor,                 # [B, T] long
        scalars: torch.Tensor,                    # [B, 5] float
        region_ids: torch.Tensor,                 # [B, 2] long -> [left_reg, right_reg]
        style_id: torch.Tensor,                   # [B] long
        cfg_drop_mask: Optional[torch.Tensor] = None,  # [B] bool，True 时用 null_scalar_emb 替代标量条件
        stem_scale: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, _, _ = stem_feats.shape

        h_mert = self.mert_proj(mert_feats)
        h_macro = self.macro_proj(macro_feats)

        h_scal_vec = self.scalar_proj(scalars)  # [B, 32]
        if cfg_drop_mask is not None:
            null_vec = self.null_scalar_emb.unsqueeze(0).expand(bsz, -1)
            h_scal_vec = torch.where(cfg_drop_mask.view(bsz, 1), null_vec, h_scal_vec)
        h_scal = h_scal_vec.unsqueeze(1).expand(-1, seq_len, -1)

        h_style = self.style_emb(style_id.clamp(0, self.max_styles - 1)).unsqueeze(1).expand(-1, seq_len, -1)
        h_beat = self.beat_emb(beat_phase % self.grid_div)

        l_reg = region_ids[:, 0].clamp(0, 3)
        r_reg = region_ids[:, 1].clamp(0, 3)
        h_lreg = self.region_emb(l_reg).unsqueeze(1).expand(-1, seq_len, -1)
        h_rreg = self.region_emb(r_reg).unsqueeze(1).expand(-1, seq_len, -1)
        h_lr_cat = torch.cat([h_lreg, h_rreg], dim=-1)  # [B, T, 32]

        gate = 0.25 + 1.5 * self.stem_gate(torch.cat([h_mert, h_macro, h_scal, h_lr_cat], dim=-1))
        gated_stems = stem_feats * gate.unsqueeze(-1)
        if stem_scale is not None:
            gated_stems = gated_stems * stem_scale

        h_stem = self.stem_proj(gated_stems.reshape(bsz, seq_len, -1))
        h = self.fuse(torch.cat([h_stem, h_mert, h_macro, h_beat, h_scal, h_style, h_lr_cat], dim=-1))

        h_tcn = self.tcn(h.transpose(1, 2)).transpose(1, 2)
        h_gru, _ = self.bigru(h_tcn)
        h_mid = self.mid_norm(h_tcn + h_gru)
        h_global = self.transformer(h_mid)
        h_out = self.out_norm(h_mid + h_global)

        hf = self.front_branch(torch.cat([h_out, h_lr_cat], dim=-1))
        hl = self.left_branch(torch.cat([h_out, h_lreg, h_rreg], dim=-1))
        hr = self.right_branch(torch.cat([h_out, h_rreg, h_lreg], dim=-1))

        l_type = apply_region_type_mask(self.left_type_head(hl), l_reg)
        r_type = apply_region_type_mask(self.right_type_head(hr), r_reg)

        out = {
            "union_onset_logits": self.union_onset_head(h_out).squeeze(-1),       # [B, T]
            "front_type_logits": self.front_type_head(hf),                        # [B, T, 4]
            "front_tap_with_hold_logits": self.front_tap_with_hold_head(hf).squeeze(-1),  # [B, T]
            "front_hold_body_logits": self.front_hold_head(hf).squeeze(-1),       # [B, T]
            "front_chord_logits": self.front_chord_head(hf),                      # [B, T, 3]
            "left_type_logits": l_type,                                           # [B, T, 4]
            "right_type_logits": r_type,                                          # [B, T, 4]
            "left_hold_logits": self.left_hold_head(hl).squeeze(-1),              # [B, T]
            "right_hold_logits": self.right_hold_head(hr).squeeze(-1),            # [B, T]
            "left_slot_logits": self.left_slot_head(hl),                          # [B, T, 5]
            "right_slot_logits": self.right_slot_head(hr),                        # [B, T, 5]
            "left_width_logits": self.left_width_head(hl),                        # [B, T, 5]
            "right_width_logits": self.right_width_head(hr),                      # [B, T, 5]
            "meter_logits": self.meter_head(h_out),                               # [B, T, 2]
            "focus_logits": self.focus_head(h_out),                               # [B, T, 4]
            "stem_gate": gate,
        }
        if self.enable_mid32_head:
            out["front_mid32_chain_logits"] = self.front_mid32_chain_head(hf).squeeze(-1)  # [B, T]
        return out


__all__ = [
    "UnifiedOnsetV11",
    "REGION_TO_ID",
    "apply_region_type_mask",
    "bucket_to_side_width",
    "norm_width_to_bucket",
    "parse_region_id",
]

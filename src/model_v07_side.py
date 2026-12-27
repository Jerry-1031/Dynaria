"""Dynamix V0.7 阶段三：正面条件化三面联动侧面编排器（PAD / MIXER 双板型统一架构）。

核心设计：
1. 正面强条件输入（15维）：实时输入正面 4 通道音符状态（NORMAL/CHAIN/REAL_HOLD/HOLD_BODY）
   + 10 个横坐标槽位占用（直接告知左右手当前哪边空闲）+ 同帧正面出键数，实现真正的正侧联动与手序互补。
2. 双侧板型原生条件化：支持 PAD / MIXER / MULTI / NONE 四类侧板组合，并在前向与推理阶段施加
   Dynamix 物理板型硬掩码（PAD 仅允许 NORMAL/HOLD，MIXER 仅允许 CHAIN，零违章键型）。
3. 联合双侧输出：同步预测左/右两侧的键型分布（4类互斥）、长条延伸（HOLD_BODY）与 5 槽位纵坐标，
   天然学会左右交替拍鼓、对称夹击、人声高音跃变切侧与 Bass Drop 反拍接管。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from src.model_v05_onset import DilatedResBlock

REGION_TO_ID: Dict[str, int] = {
    "PAD": 0,
    "MIXER": 1,
    "MULTI": 2,
    "NONE": 3,
}
ID_TO_REGION: Dict[int, str] = {v: k for k, v in REGION_TO_ID.items()}

# V0.9 侧板动态键宽 5 档分桶（对应 features/*.npz 里 raw_width/2.0 的归一化宽度）
# 0: 窄/精细(MIXER 1.0 wobble, PAD 1.4) | 1: 标准MIXER(1.5) / 偏窄PAD(1.6)
# 2: 标准PAD(2.0) / 宽扫MIXER(2.0) | 3: 重音宽板(3.2) | 4: 巨型砸板/压制墙(PAD 4.8 / MIXER 6.0)
PAD_BUCKET_WIDTHS = (1.4, 1.6, 2.0, 3.2, 4.8)
MIXER_BUCKET_WIDTHS = (1.0, 1.5, 2.0, 3.2, 6.0)


def norm_width_to_bucket(norm_w: float) -> int:
    """将 data/features/*.npz 中的 widths (= raw_xml_width / 2.0) 离散为 0..4 档。"""
    if norm_w < 0.65:
        return 0
    if norm_w < 0.88:
        return 1
    if norm_w < 1.18:
        return 2
    if norm_w < 1.75:
        return 3
    return 4


def bucket_to_side_width(bucket: int, is_mixer: bool) -> float:
    b = max(0, min(4, int(bucket)))
    return float(MIXER_BUCKET_WIDTHS[b] if is_mixer else PAD_BUCKET_WIDTHS[b])


def parse_region_id(region: str | None) -> int:
    key = (region or "PAD").strip().upper()
    if key == "PAS":
        return REGION_TO_ID["PAD"]
    return REGION_TO_ID.get(key, REGION_TO_ID["PAD"])


def apply_region_type_mask(logits: torch.Tensor, region_ids: torch.Tensor) -> torch.Tensor:
    """按 Dynamix 板型物理规则对 4 类键型 logits 施加硬掩码。

    logits:     [B, T, 4] (0=BLANK, 1=NORMAL, 2=CHAIN, 3=HOLD_START)
    region_ids: [B]       (0=PAD, 1=MIXER, 2=MULTI, 3=NONE)
    """
    neg_inf = -1e4
    mask = torch.zeros_like(logits)
    is_pad = (region_ids == REGION_TO_ID["PAD"]).view(-1, 1)
    is_mixer = (region_ids == REGION_TO_ID["MIXER"]).view(-1, 1)
    is_none = (region_ids == REGION_TO_ID["NONE"]).view(-1, 1)

    # PAD 严格禁 CHAIN
    mask[:, :, 2] = torch.where(is_pad, neg_inf, mask[:, :, 2])
    # MIXER 严格禁 NORMAL 与 HOLD_START（100% 红滑键）
    mask[:, :, 1] = torch.where(is_mixer, neg_inf, mask[:, :, 1])
    mask[:, :, 3] = torch.where(is_mixer, neg_inf, mask[:, :, 3])
    # NONE 禁所有出键
    mask[:, :, 1] = torch.where(is_none, neg_inf, mask[:, :, 1])
    mask[:, :, 2] = torch.where(is_none, neg_inf, mask[:, :, 2])
    mask[:, :, 3] = torch.where(is_none, neg_inf, mask[:, :, 3])
    return logits + mask


class SideArrangerV07(nn.Module):
    def __init__(
        self,
        num_stems: int = 4,
        feat_per_stem: int = 78,
        mert_dim: int = 768,
        macro_dim: int = 6,
        front_cond_dim: int = 15,
        hidden_dim: int = 320,
        grid_div: int = 48,
        max_styles: int = 256,
        num_tf_layers: int = 4,
        dropout: float = 0.25,
        enable_width_head: bool = False,
    ) -> None:
        super().__init__()
        self.grid_div = grid_div
        self.max_styles = max_styles
        self.front_cond_dim = front_cond_dim
        self.enable_width_head = bool(enable_width_head)

        self.mert_proj = nn.Sequential(
            nn.LayerNorm(mert_dim),
            nn.Dropout(0.35),
            nn.Linear(mert_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
        )
        self.macro_proj = nn.Sequential(
            nn.Linear(macro_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        # 正面谱面条件编码：4 键型状态 + 10 横坐标槽位 + 1 同帧出键数 = 15 维
        self.front_proj = nn.Sequential(
            nn.Linear(front_cond_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        # 标量条件：[diff_norm, front_density_norm, side_density_norm]
        self.scalar_proj = nn.Sequential(
            nn.Linear(3, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.region_emb = nn.Embedding(4, 16)
        self.style_emb = nn.Embedding(max_styles, 32)
        self.beat_emb = nn.Embedding(grid_div, 32)

        # 声轨动态门控（同时看 MERT + 宏观能量 + 正面占用 + 难度密度，学会 Bass/Kick 给 PAD、Vocal 跃变切侧）
        self.stem_gate = nn.Sequential(
            nn.Linear(160 + 32 + 64 + 32, 64),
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

        # fuse_in = stem(320) + mert(160) + macro(32) + front(64) + beat(32) + scalar(32) + style(32) + L/R region(32)
        fuse_in = hidden_dim + 160 + 32 + 64 + 32 + 32 + 32 + 32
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

        # 左/右双侧专精分支（各带自己的板型嵌入交互，避免左右混淆）
        self.left_branch = nn.Sequential(
            nn.Linear(hidden_dim + 16, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.right_branch = nn.Sequential(
            nn.Linear(hidden_dim + 16, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        half_d = hidden_dim // 2
        self.left_type_head = nn.Linear(half_d, 4)
        self.right_type_head = nn.Linear(half_d, 4)
        self.left_hold_head = nn.Linear(half_d, 1)
        self.right_hold_head = nn.Linear(half_d, 1)
        self.left_slot_head = nn.Linear(half_d, 5)
        self.right_slot_head = nn.Linear(half_d, 5)
        if self.enable_width_head:
            self.left_width_head = nn.Linear(half_d, 5)
            self.right_width_head = nn.Linear(half_d, 5)

    def forward(
        self,
        stem_feats: torch.Tensor,   # [B, T, 4, 78]
        mert_feats: torch.Tensor,   # [B, T, 768]
        macro_feats: torch.Tensor,  # [B, T, 6]
        front_cond: torch.Tensor,   # [B, T, 15]
        beat_phase: torch.Tensor,   # [B, T] long
        scalars: torch.Tensor,      # [B, 3] float
        region_ids: torch.Tensor,   # [B, 2] long -> [left_reg, right_reg]
        style_id: torch.Tensor,     # [B] long
        stem_scale: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, _, _ = stem_feats.shape

        h_mert = self.mert_proj(mert_feats)
        h_macro = self.macro_proj(macro_feats)
        h_front = self.front_proj(front_cond)
        h_scal = self.scalar_proj(scalars).unsqueeze(1).expand(-1, seq_len, -1)
        h_style = self.style_emb(style_id.clamp(0, self.max_styles - 1)).unsqueeze(1).expand(-1, seq_len, -1)
        h_beat = self.beat_emb(beat_phase % self.grid_div)

        l_reg = region_ids[:, 0].clamp(0, 3)
        r_reg = region_ids[:, 1].clamp(0, 3)
        h_lreg = self.region_emb(l_reg).unsqueeze(1).expand(-1, seq_len, -1)
        h_rreg = self.region_emb(r_reg).unsqueeze(1).expand(-1, seq_len, -1)

        gate = 0.25 + 1.5 * self.stem_gate(torch.cat([h_mert, h_macro, h_front, h_scal], dim=-1))
        gated_stems = stem_feats * gate.unsqueeze(-1)
        if stem_scale is not None:
            gated_stems = gated_stems * stem_scale

        h_stem = self.stem_proj(gated_stems.reshape(bsz, seq_len, -1))
        h = self.fuse(torch.cat([h_stem, h_mert, h_macro, h_front, h_beat, h_scal, h_style, h_lreg, h_rreg], dim=-1))

        h_tcn = self.tcn(h.transpose(1, 2)).transpose(1, 2)
        h_gru, _ = self.bigru(h_tcn)
        h_mid = self.mid_norm(h_tcn + h_gru)
        h_global = self.transformer(h_mid)
        h_out = self.out_norm(h_mid + h_global)

        hl = self.left_branch(torch.cat([h_out, h_lreg], dim=-1))
        hr = self.right_branch(torch.cat([h_out, h_rreg], dim=-1))

        l_type = apply_region_type_mask(self.left_type_head(hl), l_reg)
        r_type = apply_region_type_mask(self.right_type_head(hr), r_reg)

        out = {
            "left_type_logits": l_type,                          # [B, T, 4]
            "right_type_logits": r_type,                         # [B, T, 4]
            "left_hold_logits": self.left_hold_head(hl).squeeze(-1),   # [B, T]
            "right_hold_logits": self.right_hold_head(hr).squeeze(-1), # [B, T]
            "left_slot_logits": self.left_slot_head(hl),         # [B, T, 5]
            "right_slot_logits": self.right_slot_head(hr),       # [B, T, 5]
        }
        if self.enable_width_head:
            out["left_width_logits"] = self.left_width_head(hl)   # [B, T, 5]
            out["right_width_logits"] = self.right_width_head(hr) # [B, T, 5]
        return out

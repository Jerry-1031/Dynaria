"""Dynamix V0.4/V0.6 阶段二：事件级无轨手序自回归模型（FrontLayoutTransformer）。

支持两种模式（100%向后兼容旧权重）：
- max_patterns=0：基础通用无轨排键模式（兼容 v04_layout_best.pt）
- max_patterns>0：配置流派可控模式（如 0=DEFAULT, 1=average键盘, 2=硬核拍砖...），
  同时附带 type_refine_head 键型润色头，学习特定流派下「何时用 CHAIN 滑键衔接换手」
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.hand_dp import NUM_POS_BINS


class FrontLayoutTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        grid_div: int = 48,
        max_seq_len: int = 256,
        max_patterns: int = 0,
        side_cond_dim: int = 0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.grid_div = grid_div
        self.max_seq_len = max_seq_len
        self.max_patterns = max_patterns
        self.side_cond_dim = int(side_cond_dim)

        self.type_emb = nn.Embedding(3, 16)
        self.beat_emb = nn.Embedding(grid_div, 24)
        self.chord_emb = nn.Embedding(9, 16)
        self.prev_pos_emb = nn.Embedding(NUM_POS_BINS + 1, 32)
        self.prev_hand_emb = nn.Embedding(3, 16)
        self.hand_l_emb = nn.Embedding(NUM_POS_BINS + 1, 24)
        self.hand_r_emb = nn.Embedding(NUM_POS_BINS + 1, 24)

        self.cont_proj = nn.Sequential(
            nn.Linear(9, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )

        in_dim = 16 + 24 + 16 + 32 + 16 + 24 + 24 + 48  # = 200
        if max_patterns > 0:
            self.pattern_emb = nn.Embedding(max_patterns, 32)
            in_dim += 32
        else:
            self.pattern_emb = None

        if self.side_cond_dim > 0:
            # V1.1 感知侧板占手条件：[l_hit, l_hold, l_mixer, r_hit, r_hold, r_mixer, l_near_18, r_near_18]
            self.side_proj = nn.Sequential(
                nn.Linear(self.side_cond_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
            )
            in_dim += 32
        else:
            self.side_proj = None

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_enc = nn.Embedding(max_seq_len, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)

        self.hand_head = nn.Linear(d_model, 2)
        self.cond_hand_emb = nn.Embedding(2, 32)
        self.pos_head = nn.Sequential(
            nn.Linear(d_model + 32, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, NUM_POS_BINS),
        )
        if max_patterns > 0:
            # 配置键型润色头：根据流派与前后走位决定 NORMAL / CHAIN / HOLD 过渡衔接
            self.type_refine_head = nn.Sequential(
                nn.Linear(d_model + 32, 128),
                nn.GELU(),
                nn.Linear(128, 3),
            )
        else:
            self.type_refine_head = None

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def forward(
        self,
        note_type: torch.Tensor,     # [B, L]
        beat_phase: torch.Tensor,    # [B, L]
        chord_code: torch.Tensor,    # [B, L]
        prev_pos: torch.Tensor,      # [B, L]
        prev_hand: torch.Tensor,     # [B, L]
        last_l_pos: torch.Tensor,    # [B, L]
        last_r_pos: torch.Tensor,    # [B, L]
        cont_feats: torch.Tensor,    # [B, L, 9]
        target_hand: Optional[torch.Tensor] = None,
        pattern_id: Optional[torch.Tensor] = None,  # [B] 或 [B, L] long（V0.9 支持逐音符/逐乐句局部键型序列）
        side_cond: Optional[torch.Tensor] = None,   # [B, L, side_cond_dim] float（V1.1 感知侧板占手状态）
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len = note_type.shape
        device = note_type.device

        parts = [
            self.type_emb(note_type.clamp(0, 2)),
            self.beat_emb(beat_phase % self.grid_div),
            self.chord_emb(chord_code.clamp(0, 8)),
            self.prev_pos_emb(prev_pos.clamp(0, NUM_POS_BINS)),
            self.prev_hand_emb(prev_hand.clamp(0, 2)),
            self.hand_l_emb(last_l_pos.clamp(0, NUM_POS_BINS)),
            self.hand_r_emb(last_r_pos.clamp(0, NUM_POS_BINS)),
            self.cont_proj(cont_feats),
        ]
        if self.pattern_emb is not None:
            if pattern_id is None:
                pid = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
                p_vec = self.pattern_emb(pid)
            elif pattern_id.dim() == 2:
                p_vec = self.pattern_emb(pattern_id.clamp(0, self.max_patterns - 1))
            else:
                p_vec = self.pattern_emb(pattern_id.clamp(0, self.max_patterns - 1)).unsqueeze(1).expand(-1, seq_len, -1)
            parts.append(p_vec)

        if self.side_proj is not None:
            if side_cond is None:
                sc = torch.zeros((bsz, seq_len, self.side_cond_dim), dtype=cont_feats.dtype, device=device)
            else:
                sc = side_cond
            parts.append(self.side_proj(sc))

        x = torch.cat(parts, dim=-1)
        positions = torch.arange(seq_len, device=device).unsqueeze(0) % self.max_seq_len
        h = self.in_proj(x) + self.pos_enc(positions)
        h = self.out_norm(self.decoder(h, mask=self._causal_mask(seq_len, device)))

        hand_logits = self.hand_head(h)
        h_used = target_hand if target_hand is not None else hand_logits.argmax(dim=-1)
        h_cond = torch.cat([h, self.cond_hand_emb(h_used)], dim=-1)
        pos_logits = self.pos_head(h_cond)

        out = {
            "hand_logits": hand_logits,
            "pos_logits": pos_logits,
            "hidden": h,
        }
        if self.type_refine_head is not None:
            out["type_refine_logits"] = self.type_refine_head(h_cond)
        return out

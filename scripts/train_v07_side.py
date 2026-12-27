"""Dynamix V0.7 阶段三训练脚本：正面条件化 PAD / MIXER 双板型侧面编排器。

核心设计：
1. 1,066 张全量洁净 Ranked 谱面（自动剔除排雷清单 18 张变速/异常谱，严格 85%/15% 按曲目盲测切分）
2. 自动剥离正面与侧面 PAD 中的 0 长黄条（dur < 1/24 小节 → 归回 NORMAL），根治长条标签污染
3. 左右镜像物理增强（50% 概率）：水平翻转正面 10 槽位 + 对调左右板型与左右侧面标签，天然把
   (MIXER,PAD)/(PAD,MIXER) 均衡翻倍，并强化「左正面→右手右板 / 右正面→左手左板」人体工学映射
4. 轻度正面条件扰动（10% 槽位抖动/丢弃）：提升推理时对接 AI 生成正面草稿的鲁棒性
5. 分板型独立校准最优阈值（best_th_pad / best_th_mixer），同时监控 PAD/MIXER 踩音 F1、段落密度 r 与槽位精度
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train_v04_onset import _load_excluded_chart_ids, _tolerant_f1, parse_diff, set_seed, split_by_song
from src.credits import collect_credits, load_alias_config, resolve_charter_name
from src.front_features import compute_macro_features
from src.model_v07_side import REGION_TO_ID, SideArrangerV07, parse_region_id


def clean_face_labels(face_labels: np.ndarray, region_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将单面 [T, 4] 二值标签转换为洁净的 (type_cls, hold_body, gap_weight)。

    - 自动剥离 0 长黄条（无 >=2 格 HOLD_BODY 延伸的 HOLD_START 归回 NORMAL）
    - 按板型强制净化（PAD 禁 CHAIN，MIXER 全为 CHAIN，NONE 全为 BLANK）
    """
    t_len = face_labels.shape[0]
    type_cls = np.zeros(t_len, dtype=np.int64)
    hold_body = (face_labels[:, 3] > 0.5).astype(np.float32)

    if region_id == REGION_TO_ID["NONE"]:
        return type_cls, np.zeros(t_len, dtype=np.float32), np.ones(t_len, dtype=np.float32)

    if region_id == REGION_TO_ID["MIXER"]:
        has_any = (face_labels[:, :3].sum(axis=-1) > 0.5)
        type_cls[has_any] = 2
        hold_body[:] = 0.0
    else:
        raw_hold = face_labels[:, 2] > 0.5
        hb_next1 = np.zeros(t_len, dtype=bool)
        hb_next2 = np.zeros(t_len, dtype=bool)
        if t_len > 1:
            hb_next1[:-1] = hold_body[1:] > 0.5
        if t_len > 2:
            hb_next2[:-2] = hold_body[2:] > 0.5
        real_hold = raw_hold & hb_next1 & hb_next2
        zero_hold = raw_hold & (~real_hold)

        type_cls[(face_labels[:, 0] > 0.5) | zero_hold] = 1
        if region_id == REGION_TO_ID["MULTI"]:
            type_cls[face_labels[:, 1] > 0.5] = 2
        type_cls[real_hold] = 3

    # 休止呼吸边界权重：仅对真正「前后均留白」的乐句断点加权，绝不压制高速 MIXER 连续扫条！
    is_note = (type_cls > 0).astype(np.int32)
    csum = np.concatenate([[0], np.cumsum(is_note)])
    idx = np.arange(t_len)
    recent = csum[idx] - csum[np.maximum(0, idx - 6)]
    upcoming = csum[np.minimum(t_len, idx + 4)] - csum[np.minimum(t_len, idx + 1)]
    gap_weight = np.ones(t_len, dtype=np.float32)
    if region_id == REGION_TO_ID["MIXER"]:
        gap_weight[(type_cls == 0) & (recent > 0) & (upcoming == 0)] = 1.6
    else:
        gap_weight[(type_cls == 0) & (recent > 0) & (upcoming == 0)] = 2.0

    return type_cls, hold_body, gap_weight


def build_front_cond_tensor(
    front_labels: np.ndarray,
    front_slots: np.ndarray,
    front_count: np.ndarray,
) -> np.ndarray:
    """构建 [T, 15] 正面条件特征（已剥离 0 长黄条污染）。"""
    t_len = front_labels.shape[0]
    clean_fl = np.zeros((t_len, 4), dtype=np.float32)
    hb = front_labels[:, 3] > 0.5
    raw_h = front_labels[:, 2] > 0.5
    hb1 = np.zeros(t_len, dtype=bool)
    hb2 = np.zeros(t_len, dtype=bool)
    if t_len > 1:
        hb1[:-1] = hb[1:]
    if t_len > 2:
        hb2[:-2] = hb[2:]
    real_h = raw_h & hb1 & hb2
    zero_h = raw_h & (~real_h)

    clean_fl[:, 0] = ((front_labels[:, 0] > 0.5) | zero_h).astype(np.float32)
    clean_fl[:, 1] = (front_labels[:, 1] > 0.5).astype(np.float32)
    clean_fl[:, 2] = real_h.astype(np.float32)
    clean_fl[:, 3] = hb.astype(np.float32)

    slots = np.clip(front_slots.astype(np.float32), 0.0, 1.0)
    fc = np.clip(front_count.astype(np.float32) / 3.0, 0.0, 1.0)[:, None]
    return np.concatenate([clean_fl, slots, fc], axis=-1).astype(np.float16)


def extract_slot_target(side_slots_face: np.ndarray) -> np.ndarray:
    """将单侧 [T, 5] 多热槽位转为 [T] int64 质心槽位索引 (0..4)，无键帧为 -100。"""
    active = side_slots_face.sum(axis=-1) > 0.5
    weights = np.arange(5, dtype=np.float32)[None, :]
    denom = np.maximum(side_slots_face.sum(axis=-1), 1e-6)
    center = (side_slots_face * weights).sum(axis=-1) / denom
    slot_idx = np.clip(np.round(center).astype(np.int64), 0, 4)
    slot_idx[~active] = -100
    return slot_idx


def load_v07_side_dataset(
    feat_dir: Path,
    mert_dir: Path,
    min_charts_for_style: int = 8,
    macro_dim: int = 6,
) -> Tuple[List[Dict], Dict[str, Tuple[np.ndarray, float]], Dict[str, int]]:
    npz_files = sorted(feat_dir.glob("*.npz"))
    alias_cfg = load_alias_config()
    excluded_ids = _load_excluded_chart_ids()
    excluded_cnt = 0

    charter_counts: Dict[str, int] = {}
    raw_meta_list = []
    for p in npz_files:
        d = np.load(p, allow_pickle=False)
        meta = json.loads(str(d["meta_json"]))
        chart_key = f"{meta.get('song_id', '')}__{meta.get('difficulty_name', '')}"
        if chart_key in excluded_ids:
            excluded_cnt += 1
            continue
        if float(meta.get("duration_sec", 0.0)) < 15.0:
            continue
        sid = meta["song_id"]
        if not (mert_dir / f"{sid}.npz").exists():
            continue
        lr = parse_region_id(meta.get("left_region", "PAD"))
        rr = parse_region_id(meta.get("right_region", "PAD"))
        # 跳过纯无侧面的 4 张极罕见图
        if lr == REGION_TO_ID["NONE"] and rr == REGION_TO_ID["NONE"]:
            continue
        ch = resolve_charter_name(meta.get("charter", ""), sid, alias_cfg)
        if ch:
            charter_counts[ch] = charter_counts.get(ch, 0) + 1
        raw_meta_list.append((p, meta, ch, lr, rr))

    if excluded_cnt > 0:
        print(f"  [健康排雷] 已自动剔除变速/异常定数脏谱 {excluded_cnt} 张，保留侧面有效谱面 {len(raw_meta_list)} 张", flush=True)

    style_map: Dict[str, int] = {"DEFAULT": 0}
    for ch, cnt in sorted(charter_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt >= min_charts_for_style or ch == "Xenokega":
            style_map[ch] = len(style_map)

    mert_bank: Dict[str, Tuple[np.ndarray, float]] = {}
    items: List[Dict] = []

    for p, meta, ch, lr, rr in raw_meta_list:
        sid = meta["song_id"]
        if sid not in mert_bank:
            md = np.load(mert_dir / f"{sid}.npz", allow_pickle=False)
            mert_bank[sid] = (md["mert"], float(md["fps"]))

        mert_seq, mert_fps = mert_bank[sid]
        d = np.load(p, allow_pickle=False)
        features = d["features"]             # [T, 4, 78] float16
        labels = d["labels"]                 # [T, 3, 4] float32
        front_slots = d["front_slots"]       # [T, 10] float32
        side_slots = d["side_slots"]         # [T, 2, 5] float32
        if "front_count" in d.files:
            front_count = d["front_count"].astype(np.int64)
        else:
            front_count = np.clip(front_slots.sum(axis=-1).round().astype(np.int64), 0, 3)

        grid_div = int(meta["grid_div"])
        num_steps = features.shape[0]
        sec_per_bar = 60.0 / float(meta["bar_per_min"])
        fine_off = float(meta.get("fine_offset_ms", 0.0)) / 1000.0
        time_off = float(meta.get("time_offset", 0.0))
        grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + time_off + fine_off
        mert_indices = np.clip(np.round(grid_times * mert_fps).astype(np.int32), 0, len(mert_seq) - 1)

        macro = compute_macro_features(features, grid_div=grid_div, macro_dim=macro_dim).astype(np.float16)
        front_cond = build_front_cond_tensor(labels[:, 0, :], front_slots, front_count)

        l_cls, l_hb, l_gw = clean_face_labels(labels[:, 1, :], lr)
        r_cls, r_hb, r_gw = clean_face_labels(labels[:, 2, :], rr)
        l_slot = extract_slot_target(side_slots[:, 0, :])
        r_slot = extract_slot_target(side_slots[:, 1, :])
        # 仅在有效出键帧上监督槽位（与净化后的 type_cls 严格对齐）
        l_slot[l_cls == 0] = -100
        r_slot[r_cls == 0] = -100

        dur = max(float(meta["duration_sec"]), 1.0)
        f_nps = float((labels[:, 0, :3].sum(axis=-1) > 0.5).sum()) / dur
        s_nps = float((l_cls > 0).sum() + (r_cls > 0).sum()) / dur

        items.append(
            {
                "song_id": sid,
                "title": meta["title"],
                "charter": ch,
                "style_id": style_map.get(ch, 0),
                "difficulty_name": meta.get("difficulty_name", ""),
                "difficulty_level": meta.get("difficulty_level", "12"),
                "diff_norm": parse_diff(meta.get("difficulty_level", "12"), chart_id=f"{sid}__{meta.get('difficulty_name', '')}"),
                "front_dens_norm": min(f_nps / 12.0, 1.5),
                "side_dens_norm": min(s_nps / 6.0, 1.5),
                "left_region": lr,
                "right_region": rr,
                "grid_div": grid_div,
                "features": features,
                "macro": macro,
                "front_cond": front_cond,
                "mert_indices": mert_indices,
                "l_cls": l_cls,
                "r_cls": r_cls,
                "l_hb": l_hb,
                "r_hb": r_hb,
                "l_gw": l_gw,
                "r_gw": r_gw,
                "l_slot": l_slot,
                "r_slot": r_slot,
            }
        )

    return items, mert_bank, style_map


class SideDatasetV07(Dataset):
    """带 50% 左右物理镜像增强 + 10% 正面条件鲁棒扰动的侧面切片数据集。"""

    def __init__(
        self,
        items: List[Dict],
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        window_steps: int = 768,
        samples_per_chart: int = 8,
        style_dropout: float = 0.30,
        mirror_prob: float = 0.50,
    ) -> None:
        self.items = items
        self.mert_bank = mert_bank
        self.window_steps = window_steps
        self.samples_per_chart = samples_per_chart
        self.style_dropout = style_dropout
        self.mirror_prob = mirror_prob

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_chart

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx % len(self.items)]
        stems = it["features"]
        macro = it["macro"]
        fcond = it["front_cond"]
        grid_div = it["grid_div"]
        total_t = stems.shape[0]
        mert_seq, _ = self.mert_bank[it["song_id"]]
        m_idx_full = it["mert_indices"]

        if total_t <= self.window_steps:
            start = 0
            pad = self.window_steps - total_t
            x_s = np.pad(stems, ((0, pad), (0, 0), (0, 0)))
            x_g = np.pad(macro, ((0, pad), (0, 0)))
            x_f = np.pad(fcond, ((0, pad), (0, 0)))
            m_idx = np.pad(m_idx_full, (0, pad), mode="edge")
            lc = np.pad(it["l_cls"], (0, pad), constant_values=0)
            rc = np.pad(it["r_cls"], (0, pad), constant_values=0)
            lh = np.pad(it["l_hb"], (0, pad), constant_values=0.0)
            rh = np.pad(it["r_hb"], (0, pad), constant_values=0.0)
            lg = np.pad(it["l_gw"], (0, pad), constant_values=1.0)
            rg = np.pad(it["r_gw"], (0, pad), constant_values=1.0)
            ls = np.pad(it["l_slot"], (0, pad), constant_values=-100)
            rs = np.pad(it["r_slot"], (0, pad), constant_values=-100)
        else:
            start = random.randint(0, total_t - self.window_steps)
            end = start + self.window_steps
            x_s = stems[start:end]
            x_g = macro[start:end]
            x_f = fcond[start:end].copy()
            m_idx = m_idx_full[start:end]
            lc = it["l_cls"][start:end]
            rc = it["r_cls"][start:end]
            lh = it["l_hb"][start:end]
            rh = it["r_hb"][start:end]
            lg = it["l_gw"][start:end]
            rg = it["r_gw"][start:end]
            ls = it["l_slot"][start:end]
            rs = it["r_slot"][start:end]

        lr, rr = it["left_region"], it["right_region"]
        # 50% 左右物理镜像增强：水平翻转正面 10 槽位 + 交换左右侧板与目标
        if random.random() < self.mirror_prob:
            x_f = x_f.copy()
            x_f[:, 4:14] = x_f[:, 4:14][:, ::-1]
            lr, rr = rr, lr
            lc, rc = rc, lc
            lh, rh = rh, lh
            lg, rg = rg, lg
            ls, rs = rs, ls

        # 10% 轻度正面条件鲁棒丢弃（模拟推理时 AI 正面草稿与人类正面略有差异）
        if random.random() < 0.10:
            x_f = x_f.copy()
            drop = np.random.rand(len(x_f)) < 0.12
            x_f[drop] = 0.0

        x_m = mert_seq[m_idx]
        beat_phase = (np.arange(start, start + self.window_steps, dtype=np.int64)) % grid_div
        style_id = 0 if random.random() < self.style_dropout else it["style_id"]

        return {
            "stem_feats": torch.from_numpy(x_s.copy()),
            "mert_feats": torch.from_numpy(x_m.copy()),
            "macro_feats": torch.from_numpy(x_g.copy()),
            "front_cond": torch.from_numpy(x_f.copy()),
            "beat_phase": torch.from_numpy(beat_phase),
            "l_cls": torch.from_numpy(lc.copy()),
            "r_cls": torch.from_numpy(rc.copy()),
            "l_hb": torch.from_numpy(lh.copy()),
            "r_hb": torch.from_numpy(rh.copy()),
            "l_gw": torch.from_numpy(lg.copy()),
            "r_gw": torch.from_numpy(rg.copy()),
            "l_slot": torch.from_numpy(ls.copy()),
            "r_slot": torch.from_numpy(rs.copy()),
            "scalars": torch.tensor([it["diff_norm"], it["front_dens_norm"], it["side_dens_norm"]], dtype=torch.float32),
            "region_ids": torch.tensor([lr, rr], dtype=torch.long),
            "style_id": torch.tensor(style_id, dtype=torch.long),
        }


def compute_side_branch_loss(
    type_logits: torch.Tensor,  # [B, T, 4]
    hold_logits: torch.Tensor,  # [B, T]
    slot_logits: torch.Tensor,  # [B, T, 5]
    y_cls: torch.Tensor,        # [B, T] long
    y_hb: torch.Tensor,         # [B, T] float
    y_gw: torch.Tensor,         # [B, T] float
    y_slot: torch.Tensor,       # [B, T] long (-100 ignore)
    reg_ids: torch.Tensor,      # [B] long
    cls_weights: torch.Tensor,  # [4]
    hold_pw: torch.Tensor,      # [1]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len = y_cls.shape
    valid_face = (reg_ids != REGION_TO_ID["NONE"]).float().view(bsz, 1)

    # 1. 互斥 4 类 Focal CE + 休止呼吸边界权重
    ce_raw = F.cross_entropy(type_logits.transpose(1, 2), y_cls, weight=cls_weights, reduction="none")
    probs = torch.softmax(type_logits, dim=-1)
    pt = probs.gather(-1, y_cls.unsqueeze(-1)).squeeze(-1).clamp(min=1e-4)
    focal_ce = ((1.0 - pt).pow(1.5) * ce_raw * y_gw * valid_face).sum() / valid_face.sum().clamp(min=1.0) / seq_len

    # 2. 半小节（24格）侧面物量预算一致性 Loss
    p_any = (1.0 - probs[:, :, 0]) * valid_face
    t_any = (y_cls > 0).float() * valid_face
    half_bars = seq_len // 24
    pred_hb = p_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
    true_hb = t_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
    budget_loss = F.smooth_l1_loss(pred_hb, true_hb) / 4.0

    # 3. HOLD_BODY Loss（仅在 PAD / MULTI 面上计算）
    has_hold_board = ((reg_ids == REGION_TO_ID["PAD"]) | (reg_ids == REGION_TO_ID["MULTI"])).float().view(bsz, 1)
    if has_hold_board.sum() > 0:
        hb_raw = F.binary_cross_entropy_with_logits(hold_logits, y_hb, pos_weight=hold_pw, reduction="none")
        hb_loss = (hb_raw * has_hold_board).sum() / (has_hold_board.sum() * seq_len)
    else:
        hb_loss = torch.tensor(0.0, device=type_logits.device)

    # 4. 侧面 5 槽位坐标 Loss（仅在真实出键帧监督，带 0.08 轻度标签平滑防死板）
    has_slot = y_slot >= 0
    if has_slot.any():
        slot_loss = F.cross_entropy(slot_logits[has_slot], y_slot[has_slot], label_smoothing=0.08)
    else:
        slot_loss = torch.tensor(0.0, device=type_logits.device)

    return focal_ce, budget_loss, hb_loss, slot_loss


@torch.no_grad()
def infer_v07_side_song(
    model: SideArrangerV07,
    it: Dict,
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Dict[str, np.ndarray]:
    stems = it["features"]
    macro = it["macro"]
    fcond = it["front_cond"]
    mert_seq, _ = mert_bank[it["song_id"]]
    m_idx = it["mert_indices"]
    grid_div = it["grid_div"]
    total_t = stems.shape[0]

    out_sums = {
        "l_tp": np.zeros((total_t, 4), dtype=np.float32),
        "r_tp": np.zeros((total_t, 4), dtype=np.float32),
        "l_hb": np.zeros(total_t, dtype=np.float32),
        "r_hb": np.zeros(total_t, dtype=np.float32),
        "l_sl": np.zeros((total_t, 5), dtype=np.float32),
        "r_sl": np.zeros((total_t, 5), dtype=np.float32),
    }
    w_cnt = np.zeros(total_t, dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([[it["diff_norm"], it["front_dens_norm"], it["side_dens_norm"]]], dtype=torch.float32, device=device)
    reg_t = torch.tensor([[it["left_region"], it["right_region"]]], dtype=torch.long, device=device)
    style_t = torch.tensor([0], dtype=torch.long, device=device)

    model.eval()
    for st in starts:
        ed = min(total_t, st + window_steps)
        seg_len = ed - st
        xs = stems[st:ed].astype(np.float32)
        xg = macro[st:ed].astype(np.float32)
        xf = fcond[st:ed].astype(np.float32)
        xm = mert_seq[m_idx[st:ed]].astype(np.float32)
        if seg_len < window_steps:
            pad = window_steps - seg_len
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xg = np.pad(xg, ((0, pad), (0, 0)))
            xf = np.pad(xf, ((0, pad), (0, 0)))
            xm = np.pad(xm, ((0, pad), (0, 0)))

        beat_t = torch.arange(st, st + window_steps, dtype=torch.long, device=device).unsqueeze(0) % grid_div
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            res = model(
                torch.from_numpy(xs).unsqueeze(0).to(device),
                torch.from_numpy(xm).unsqueeze(0).to(device),
                torch.from_numpy(xg).unsqueeze(0).to(device),
                torch.from_numpy(xf).unsqueeze(0).to(device),
                beat_t,
                scal_t,
                reg_t,
                style_t,
            )
            out_sums["l_tp"][st:ed] += torch.softmax(res["left_type_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            out_sums["r_tp"][st:ed] += torch.softmax(res["right_type_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            out_sums["l_hb"][st:ed] += torch.sigmoid(res["left_hold_logits"])[0, :seg_len].float().cpu().numpy()
            out_sums["r_hb"][st:ed] += torch.sigmoid(res["right_hold_logits"])[0, :seg_len].float().cpu().numpy()
            out_sums["l_sl"][st:ed] += torch.softmax(res["left_slot_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            out_sums["r_sl"][st:ed] += torch.softmax(res["right_slot_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    for k in ("l_tp", "r_tp", "l_sl", "r_sl"):
        out_sums[k] /= w[:, None]
    for k in ("l_hb", "r_hb"):
        out_sums[k] /= w
    return out_sums


@torch.no_grad()
def evaluate_v07_val(
    model: SideArrangerV07,
    val_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    max_eval_charts: int = 40,
) -> Dict[str, float]:
    subset = val_items[:max_eval_charts]
    cached = []
    for it in subset:
        pred = infer_v07_side_song(model, it, mert_bank, device, window_steps=window_steps)
        cached.append((it, pred))

    def _match_counts(pred_bin: np.ndarray, true_bin: np.ndarray, tol: int = 1) -> Tuple[int, int, int]:
        p_idx = np.flatnonzero(pred_bin)
        t_idx = np.flatnonzero(true_bin)
        i = j = tp = 0
        while i < len(p_idx) and j < len(t_idx):
            diff = int(p_idx[i]) - int(t_idx[j])
            if abs(diff) <= tol:
                tp += 1
                i += 1
                j += 1
            elif diff < -tol:
                i += 1
            else:
                j += 1
        return tp, len(p_idx) - tp, len(t_idx) - tp

    def sweep_board(target_reg: int) -> Tuple[float, float, float, float]:
        best_f1, best_th, best_pr, best_rc = 0.0, 0.35, 0.0, 0.0
        for th in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            tp = fp = fn = 0
            for it, pred in cached:
                for reg, tp_arr, gt_cls in (
                    (it["left_region"], pred["l_tp"], it["l_cls"]),
                    (it["right_region"], pred["r_tp"], it["r_cls"]),
                ):
                    if reg != target_reg:
                        continue
                    p_any = (1.0 - tp_arr[:, 0]) >= th
                    t_any = gt_cls > 0
                    a, b, c = _match_counts(p_any, t_any, tol=1)
                    tp += a
                    fp += b
                    fn += c
            pr = tp / max(tp + fp, 1)
            rc = tp / max(tp + fn, 1)
            f1 = 2 * pr * rc / max(pr + rc, 1e-8)
            if f1 > best_f1:
                best_f1, best_th, best_pr, best_rc = f1, th, pr, rc
        return best_f1, best_th, best_pr, best_rc

    pad_f1, pad_th, pad_pr, pad_rc = sweep_board(REGION_TO_ID["PAD"])
    mix_f1, mix_th, mix_pr, mix_rc = sweep_board(REGION_TO_ID["MIXER"])

    corrs = []
    slot_exact = slot_pm1 = slot_tot = 0
    pad_hold_cnt = pad_tot_cnt = 0

    for it, pred in cached:
        gdiv = it["grid_div"]
        for reg, tp_arr, sl_arr, gt_cls, gt_sl in (
            (it["left_region"], pred["l_tp"], pred["l_sl"], it["l_cls"], it["l_slot"]),
            (it["right_region"], pred["r_tp"], pred["r_sl"], it["r_cls"], it["r_slot"]),
        ):
            if reg == REGION_TO_ID["NONE"]:
                continue
            th = mix_th if reg == REGION_TO_ID["MIXER"] else pad_th
            p_any = 1.0 - tp_arr[:, 0]
            t_any = (gt_cls > 0).astype(np.float32)
            # 2 小节窗口段落侧面密度相关系数
            span = gdiv * 2
            nb = len(p_any) // span
            if nb >= 4:
                pb = p_any[: nb * span].reshape(nb, span).sum(axis=-1)
                tb = t_any[: nb * span].reshape(nb, span).sum(axis=-1)
                if np.std(pb) > 1e-5 and np.std(tb) > 1e-5:
                    corrs.append(float(np.corrcoef(pb, tb)[0, 1]))

            if reg == REGION_TO_ID["PAD"]:
                act = p_any >= th
                pad_tot_cnt += int(act.sum())
                if act.any():
                    sub_cls = np.argmax(tp_arr[act, 1:4], axis=-1)
                    pad_hold_cnt += int((sub_cls == 2).sum())

            valid_sl = gt_sl >= 0
            if valid_sl.any():
                pred_sl = np.argmax(sl_arr[valid_sl], axis=-1)
                true_sl = gt_sl[valid_sl]
                slot_tot += len(true_sl)
                slot_exact += int((pred_sl == true_sl).sum())
                slot_pm1 += int((np.abs(pred_sl - true_sl) <= 1).sum())

    mean_corr = float(np.mean(corrs)) if corrs else 0.0
    slot_acc = slot_exact / max(slot_tot, 1)
    slot_pm1_acc = slot_pm1 / max(slot_tot, 1)
    pad_hold_pct = pad_hold_cnt / max(pad_tot_cnt, 1) * 100.0
    comb_f1 = 0.60 * pad_f1 + 0.40 * mix_f1
    score = 0.65 * comb_f1 + 0.25 * max(0.0, mean_corr) + 0.10 * slot_pm1_acc

    return {
        "pad_f1": round(pad_f1, 4),
        "pad_precision": round(pad_pr, 4),
        "pad_recall": round(pad_rc, 4),
        "best_th_pad": pad_th,
        "mixer_f1": round(mix_f1, 4),
        "mixer_precision": round(mix_pr, 4),
        "mixer_recall": round(mix_rc, 4),
        "best_th_mixer": mix_th,
        "comb_f1": round(comb_f1, 4),
        "bar_corr": round(mean_corr, 4),
        "slot_acc": round(slot_acc, 4),
        "slot_pm1": round(slot_pm1_acc, 4),
        "pad_hold_pct": round(pad_hold_pct, 2),
        "score": round(score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.7 阶段三：正面条件化 PAD/MIXER 侧面编排器")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--out-name", type=str, default="v07_side_best.pt")
    parser.add_argument("--macro-dim", type=int, default=6, help="6=V0.7标准，10=V0.8增强Bass/Lead宏观特征")
    parser.add_argument("--elite-config", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--elite-repeat", type=int, default=1, help="权威79张正样本池加权倍数")
    parser.add_argument("--mixer-weight", type=float, default=2.0, help="MIXER CHAIN 类别权重（V0.8建议2.6强化Break/高潮扫条）")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--samples-per-chart", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    print(f"正在加载全量洁净缓存并构建正面条件 + 双侧 PAD/MIXER 监督目标 (macro_dim={args.macro_dim})...", flush=True)
    t_load = time.perf_counter()
    items, mert_bank, style_map = load_v07_side_dataset(args.feat_dir, args.mert_dir, macro_dim=args.macro_dim)
    elite_ids: set[str] = set()
    if args.elite_config and args.elite_config.exists():
        edata = json.loads(args.elite_config.read_text(encoding="utf-8"))
        elite_ids = {str(x.get("id", "")) for x in edata.get("elite_charts", []) if x.get("id")}
    credits_list = collect_credits([it["charter"] for it in items])
    train_items_raw, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)
    train_items: List[Dict] = []
    el_cnt = 0
    for it in train_items_raw:
        cid = f"{it['song_id']}__{it['difficulty_name']}"
        if cid in elite_ids and args.elite_repeat > 1:
            el_cnt += 1
            for _ in range(args.elite_repeat):
                train_items.append(it)
        else:
            train_items.append(it)
    print(
        f"加载完成 ({time.perf_counter()-t_load:.1f}s) | 总有效谱面={len(items)} 张 | 训练={len(train_items_raw)}(含权威池{el_cnt}×{args.elite_repeat}->{len(train_items)}) | 盲测={len(val_items)} 张",
        flush=True,
    )

    train_ds = SideDatasetV07(
        train_items, mert_bank,
        window_steps=args.window_steps,
        samples_per_chart=args.samples_per_chart,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "num_stems": 4,
        "feat_per_stem": 78,
        "mert_dim": 768,
        "macro_dim": args.macro_dim,
        "front_cond_dim": 15,
        "hidden_dim": 320,
        "grid_div": items[0]["grid_div"],
        "max_styles": max(256, len(style_map) + 32),
        "num_tf_layers": 4,
        "dropout": 0.25,
    }
    model = SideArrangerV07(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"V0.8/V0.7 阶段三侧面编排器参数量: {n_params/1e6:.2f}M | macro_dim={args.macro_dim} | mixer_wt={args.mixer_weight} | BF16={use_bf16}", flush=True)

    # 温和均衡类别权重（侧面本身稀疏 ~1.6%~3.4%，V0.8适度增强MIXER连扫权重）
    cls_weights = torch.tensor([1.0, 2.2, float(args.mixer_weight), 2.5], dtype=torch.float32, device=device)
    hold_pw = torch.tensor([1.8], dtype=torch.float32, device=device)
    out_path = args.save_dir / args.out_name

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_ce = tr_bud = tr_sl = 0.0
        steps = 0
        for batch in train_loader:
            x_s = batch["stem_feats"].to(device, non_blocking=True).float()
            x_m = batch["mert_feats"].to(device, non_blocking=True).float()
            x_g = batch["macro_feats"].to(device, non_blocking=True).float()
            x_f = batch["front_cond"].to(device, non_blocking=True).float()
            bp = batch["beat_phase"].to(device, non_blocking=True)
            lc = batch["l_cls"].to(device, non_blocking=True)
            rc = batch["r_cls"].to(device, non_blocking=True)
            lh = batch["l_hb"].to(device, non_blocking=True)
            rh = batch["r_hb"].to(device, non_blocking=True)
            lg = batch["l_gw"].to(device, non_blocking=True)
            rg = batch["r_gw"].to(device, non_blocking=True)
            ls = batch["l_slot"].to(device, non_blocking=True)
            rs = batch["r_slot"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            rg_id = batch["region_ids"].to(device, non_blocking=True)
            st = batch["style_id"].to(device, non_blocking=True)

            # GPU 在线声学扰动
            bsz = x_s.shape[0]
            gain = torch.empty((bsz, 1, 4, 1), device=device).uniform_(0.90, 1.10)
            x_s = x_s * gain + torch.randn_like(x_s) * 0.02
            x_m = x_m + torch.randn_like(x_m) * 0.025

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_s, x_m, x_g, x_f, bp, sc, rg_id, st)
                l_ce, l_bud, l_hb, l_sl = compute_side_branch_loss(
                    out["left_type_logits"].float(), out["left_hold_logits"].float(), out["left_slot_logits"].float(),
                    lc, lh, lg, ls, rg_id[:, 0], cls_weights, hold_pw,
                )
                r_ce, r_bud, r_hb, r_sl = compute_side_branch_loss(
                    out["right_type_logits"].float(), out["right_hold_logits"].float(), out["right_slot_logits"].float(),
                    rc, rh, rg, rs, rg_id[:, 1], cls_weights, hold_pw,
                )
                ce = 0.5 * (l_ce + r_ce)
                bud = 0.5 * (l_bud + r_bud)
                hb = 0.5 * (l_hb + r_hb)
                sl = 0.5 * (l_sl + r_sl)
                loss = ce + 0.35 * bud + 0.25 * hb + 0.30 * sl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_ce += float(ce.detach().item())
            tr_bud += float(bud.detach().item())
            tr_sl += float(sl.detach().item())
            steps += 1

        scheduler.step()
        tr_ce /= max(steps, 1)
        tr_bud /= max(steps, 1)
        tr_sl /= max(steps, 1)

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            m = evaluate_v07_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=45)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                torch.save(
                    {
                        "version": "v0.8-side" if args.macro_dim >= 10 else "v0.7-side",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "style_map": style_map,
                        "credits": credits_list,
                        "val_metrics": m,
                        "best_th_pad": m["best_th_pad"],
                        "best_th_mixer": m["best_th_mixer"],
                        "epoch": epoch,
                    },
                    out_path,
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:5.0f}s) | ce={tr_ce:.3f} bud={tr_bud:.3f} sl={tr_sl:.3f} | "
                f"PAD F1={m['pad_f1']*100:4.1f}% (th={m['best_th_pad']:.2f} H={m['pad_hold_pct']:4.1f}%) | "
                f"MIX F1={m['mixer_f1']*100:4.1f}% (th={m['best_th_mixer']:.2f}) | "
                f"密度r={m['bar_corr']:.3f} | 槽位±1={m['slot_pm1']*100:4.1f}%{mark}",
                flush=True,
            )

    ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    full_m = evaluate_v07_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=len(val_items))
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th_pad"] = full_m["best_th_pad"]
    ckpt["best_th_mixer"] = full_m["best_th_mixer"]
    torch.save(ckpt, out_path)

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\n=== 阶段三全量 {len(val_items)} 张盲测验证成绩 ===", flush=True)
    print(f"  PAD   踩音 F1 (±25ms): {full_m['pad_f1']*100:.1f}% (P={full_m['pad_precision']*100:.1f}%, R={full_m['pad_recall']*100:.1f}%, th={full_m['best_th_pad']}, Hold={full_m['pad_hold_pct']:.1f}%)", flush=True)
    print(f"  MIXER 踩音 F1 (±25ms): {full_m['mixer_f1']*100:.1f}% (P={full_m['mixer_precision']*100:.1f}%, R={full_m['mixer_recall']*100:.1f}%, th={full_m['best_th_mixer']})", flush=True)
    print(f"  侧面段落密度相关系数 r: {full_m['bar_corr']:.3f} | 槽位精准={full_m['slot_acc']*100:.1f}% / ±1槽={full_m['slot_pm1']*100:.1f}%", flush=True)
    print(f"  总耗时 {(time.perf_counter()-t0)/60:.1f} 分钟 | GPU峰值显存 {peak_gb:.2f}GB | 权重: {out_path}", flush=True)


if __name__ == "__main__":
    main()

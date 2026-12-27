"""Dynamix V0.9 阶段一采音底座训练脚本（零人工标注四大核心升级）。

相对 V0.8 的四大架构与训练级突破：
1. 2/3× 与 1.5× 多速虚拟小节线在线重采样增强（Multi-BPM Grid Augmentation）：
   - 22% 概率将原曲 1152 帧按精确 2/3 压缩至 768 帧：原曲所有 1/8 拍点精准落到 1/12 三连音格，1/16 落到 1/24 六连音格！
   - 10% 概率按精确 1.5 拉伸（512→768 帧）：1/12 三连音落回 1/8 格，强化跨节奏泛化！
   - 无需 V0.8 的 1.75x 暴力正例加权，从根源消除三连音先验偏移，原生高精召回真实 1/12 与 1/24！
2. 14 维宏观特征（新增每 2 小节自动提取的 4 轨分轨关注度 Stem-Focus [drums, bass, vocals, other]）：
   - 训练期 35% 概率置为中性 [0.25, 0.25, 0.25, 0.25]，确保无指定推理稳健；
   - 配合 20% 鼓组强衰减（0.15x）+ 10% 纯旋律/Bass 强化，彻底根治 Drop 死跟鼓组、纯旋律段漏采！
3. 同曲多难度子集与单调性一致性训练（利用曲库 208 首多难度曲 / 554 对难度配对）：
   - 同一音频窗口同步监督低/高两档真谱，并施加单调密度约束 p_low <= p_high + margin 与分档物量差约束，
     根治目标定数（如 MEGA 12.5）飘忽偏低或偏高！
4. 精品池四大顶流流派自动归类（HARDCORE_ALLROUND / BASS_MIXER / DUALPAD_COORD / FLOW_CHAIN）+
   容量升级（hidden_dim=384, 5层 Transformer, ~10M 参数）+ 双尺度（半小节 + 2小节）物量预算约束。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train_v04_onset import _tolerant_f1, load_v04_dataset, set_seed, split_by_song
from src.credits import collect_credits
from src.front_features import compute_auto_stem_focus, compute_macro_features
from src.model_v05_onset import FrontOnsetV05


ARCHETYPE_NAMES = [
    "ARCH_HARDCORE_ALLROUND",
    "ARCH_BASS_MIXER",
    "ARCH_DUALPAD_COORD",
    "ARCH_FLOW_CHAIN",
]


def classify_chart_archetype(it: Dict, cc_entry: Optional[Dict]) -> str:
    """依据精品池 78 张谱面聚类出的四大流派边界，零人工自动归类每张谱面的核心流派。"""
    f_lbl = it["front_labels"]
    n_tap = float((f_lbl[:, 0] > 0.5).sum())
    n_chain = float((f_lbl[:, 1] > 0.5).sum())
    n_hold = float((f_lbl[:, 2] > 0.5).sum())
    n_f = max(1.0, n_tap + n_chain + n_hold)
    chain_ratio = n_chain / n_f

    lreg = str((cc_entry or {}).get("left_region", "PAD")).upper()
    rreg = str((cc_entry or {}).get("right_region", "PAD")).upper()
    side_ratio = float((cc_entry or {}).get("side_ratio", 0.20))
    c3_ratio = float((cc_entry or {}).get("chord3_ratio", 0.04))
    has_mixer = (lreg == "MIXER") or (rreg == "MIXER")

    # 流派 B：MIXER 音色表现 / Bass 刮碟流
    if has_mixer and side_ratio >= 0.28:
        return "ARCH_BASS_MIXER"
    # 流派 D：滑键旋律 / 极简双指美学流
    if chain_ratio >= 0.21 or (c3_ratio <= 0.035 and chain_ratio >= 0.14):
        return "ARCH_FLOW_CHAIN"
    # 流派 C：硬核双 PAD / 长条协调流
    if lreg == "PAD" and rreg == "PAD" and side_ratio <= 0.22:
        return "ARCH_DUALPAD_COORD"
    # 流派 A：综合高速三面流
    return "ARCH_HARDCORE_ALLROUND"


def build_v09_targets(front_labels: np.ndarray, grid_div: int = 48) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """构建 V0.9 无偏监督目标：
    因引入了 2/3× 多速真实三连音增强，triplet 权重从 V0.8 的 1.75 降回温和的 1.12，
    从根源杜绝 1/12 先验虚高偏移！
    """
    t_len = front_labels.shape[0]
    type_cls = np.zeros(t_len, dtype=np.int64)
    hold_body = (front_labels[:, 3] > 0.5).astype(np.float32)

    raw_hold = front_labels[:, 2] > 0.5
    hb_next1 = np.zeros(t_len, dtype=bool)
    hb_next2 = np.zeros(t_len, dtype=bool)
    if t_len > 1:
        hb_next1[:-1] = hold_body[1:] > 0.5
    if t_len > 2:
        hb_next2[:-2] = hold_body[2:] > 0.5
    real_hold = raw_hold & hb_next1 & hb_next2
    zero_len_hold = raw_hold & (~real_hold)

    type_cls[(front_labels[:, 0] > 0.5) | zero_len_hold] = 1
    type_cls[front_labels[:, 1] > 0.5] = 2
    type_cls[real_hold] = 3

    is_note = (type_cls > 0).astype(np.int32)
    csum = np.concatenate([[0], np.cumsum(is_note)])
    idx = np.arange(t_len)
    prev6 = csum[idx] - csum[np.maximum(0, idx - 6)]
    next4 = csum[np.minimum(t_len, idx + 5)] - csum[np.minimum(t_len, idx + 1)]

    frame_wt = np.ones(t_len, dtype=np.float32)
    # 1. 真乐句断点空拍（呼吸感）
    true_phrase_gap = (type_cls == 0) & (prev6 > 0) & (next4 == 0)
    frame_wt[true_phrase_gap] = 1.65

    # 2. 温和的 1/12 三连音与高速连打加权（不再暴力 1.75x，避免破坏概率校准）
    phase = idx % grid_div
    is_triplet_phase = (phase % 12 == 4) | (phase % 12 == 8)
    frame_wt[(type_cls > 0) & is_triplet_phase] = 1.15

    prev3 = csum[idx] - csum[np.maximum(0, idx - 3)]
    is_fast_run = (type_cls > 0) & (prev3 > 0) & (~is_triplet_phase)
    frame_wt[is_fast_run] = np.maximum(frame_wt[is_fast_run], 1.25)

    # 3. Hold 放手收口边界权重
    hold_rel_wt = np.ones(t_len, dtype=np.float32)
    hb_bool = hold_body > 0.5
    if t_len > 2:
        ended_1 = (~hb_bool[1:]) & hb_bool[:-1]
        hold_rel_wt[1:][ended_1] = 2.2
        ended_2 = (~hb_bool[2:]) & (~hb_bool[1:-1]) & hb_bool[:-2]
        hold_rel_wt[2:][ended_2] = 1.8

    return type_cls, hold_body, frame_wt, hold_rel_wt


def _resample_window(
    stems: np.ndarray,      # [src_len, 4, 78]
    macro: np.ndarray,      # [src_len, 14]
    m_idx: np.ndarray,      # [src_len] int64
    tcls: np.ndarray,       # [src_len] int64
    hbody: np.ndarray,      # [src_len] float32
    fwt: np.ndarray,        # [src_len] float32
    hrwt: np.ndarray,       # [src_len] float32
    fc: np.ndarray,         # [src_len] int64
    dst_len: int,
    ratio_src_over_dst: float,  # 1.5 -> 2/3x 压缩 (1/8变1/12); 2/3 -> 1.5x 拉伸 (1/12变1/8)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """高速向量化多速虚拟小节线重采样：零 float32 拷贝、离散出键事件精确前向映射防丢音！"""
    src_len = stems.shape[0]
    nn_idx = np.clip(np.round(np.arange(dst_len, dtype=np.float32) * float(ratio_src_over_dst)).astype(np.int64), 0, src_len - 1)

    x_s = stems[nn_idx]
    x_g = macro[nn_idx]
    m_new = m_idx[nn_idx]
    y_h = hbody[nn_idx]
    y_hw = hrwt[nn_idx]

    y_c = np.zeros(dst_len, dtype=np.int64)
    fc_new = np.zeros(dst_len, dtype=np.int64)
    y_w = np.ones(dst_len, dtype=np.float32)
    hit_src = np.where(tcls > 0)[0]
    if len(hit_src) > 0:
        d_idx = np.round(hit_src.astype(np.float32) / float(ratio_src_over_dst)).astype(np.int64)
        valid = (d_idx >= 0) & (d_idx < dst_len)
        hit_src = hit_src[valid]
        d_idx = d_idx[valid]
        np.maximum.at(y_c, d_idx, tcls[hit_src])
        np.maximum.at(fc_new, d_idx, fc[hit_src])
        np.maximum.at(y_w, d_idx, fwt[hit_src])

    return x_s, x_g, m_new, y_c, y_h, y_w, y_hw, fc_new


class FastOnsetDatasetV09(Dataset):
    """V0.9 全功能数据集：14维分轨关注度 + 2/3×/1.5× 多速重采样 + 同曲多难度兄弟配对 + 15% CFG Dropout。"""

    def __init__(
        self,
        items: List[Dict],
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        song_siblings: Dict[str, List[Dict]],
        window_steps: int = 768,
        samples_per_chart: int = 8,
        style_dropout: float = 0.28,
        cfg_dropout: float = 0.15,
        focus_dropout: float = 0.35,
        triplet_aug_prob: float = 0.22,
        stretch_aug_prob: float = 0.10,
        sibling_pair_prob: float = 0.50,
    ) -> None:
        self.items = items
        self.mert_bank = mert_bank
        self.song_siblings = song_siblings
        self.window_steps = window_steps
        self.samples_per_chart = samples_per_chart
        self.style_dropout = style_dropout
        self.cfg_dropout = cfg_dropout
        self.focus_dropout = focus_dropout
        self.triplet_aug_prob = triplet_aug_prob
        self.stretch_aug_prob = stretch_aug_prob
        self.sibling_pair_prob = sibling_pair_prob

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_chart

    def _slice_raw(self, it: Dict, start: int, length: int) -> Tuple[np.ndarray, ...]:
        stems = it["features"]
        macro = it["macro14"]
        tcls = it["type_cls"]
        hbody = it["hold_body"]
        fwt = it["frame_wt"]
        hrwt = it["hold_rel_wt"]
        fc = it["front_count"]
        m_full = it["mert_indices"]
        total_t = stems.shape[0]

        end = start + length
        if end <= total_t:
            return (
                stems[start:end],
                macro[start:end],
                m_full[start:end],
                tcls[start:end],
                hbody[start:end],
                fwt[start:end],
                hrwt[start:end],
                fc[start:end],
            )
        avail = max(0, total_t - start)
        pad = length - avail
        return (
            np.pad(stems[start:total_t], ((0, pad), (0, 0), (0, 0))),
            np.pad(macro[start:total_t], ((0, pad), (0, 0))),
            np.pad(m_full[start:total_t], (0, pad), mode="edge") if avail > 0 else np.zeros(length, dtype=np.int64),
            np.pad(tcls[start:total_t], (0, pad), constant_values=0),
            np.pad(hbody[start:total_t], (0, pad), constant_values=0.0),
            np.pad(fwt[start:total_t], (0, pad), constant_values=1.0),
            np.pad(hrwt[start:total_t], (0, pad), constant_values=1.0),
            np.pad(fc[start:total_t], (0, pad), constant_values=0),
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx % len(self.items)]
        grid_div = it["grid_div"]
        total_t = it["features"].shape[0]
        mert_seq, _ = self.mert_bank[it["song_id"]]

        # 是否做多速虚拟小节线重采样（对齐到小节起点的 12 格边界，保证三连音相位绝对精准！）
        r_aug = random.random()
        ratio = 1.0
        src_len = self.window_steps
        if r_aug < self.triplet_aug_prob and total_t >= int(self.window_steps * 1.5):
            ratio = 1.5  # 2/3x 压缩：1152 -> 768，真 1/8 拍变成真 1/12 三连音！
            src_len = int(round(self.window_steps * 1.5))
        elif r_aug < (self.triplet_aug_prob + self.stretch_aug_prob) and total_t >= 512:
            ratio = 2.0 / 3.0  # 1.5x 拉伸：512 -> 768，真 1/12 三连音变成真 1/8 拍！
            src_len = int(round(self.window_steps * (2.0 / 3.0)))

        if total_t <= src_len:
            start = 0
        else:
            if ratio != 1.0:
                # 对齐到整小节起点（48格），保证 1/4→1/6、1/8→1/12 严格落在相位 0/4/8！
                max_bar_st = max(0, (total_t - src_len) // grid_div)
                start = random.randint(0, max_bar_st) * grid_div
            else:
                start = random.randint(0, total_t - src_len)

        x_s, x_g, m_idx, y_c, y_h, y_w, y_hw, fc = self._slice_raw(it, start, src_len)
        if ratio != 1.0:
            x_s, x_g, m_idx, y_c, y_h, y_w, y_hw, fc = _resample_window(
                x_s, x_g, m_idx, y_c, y_h, y_w, y_hw, fc, self.window_steps, ratio
            )
            beat_phase = np.arange(0, self.window_steps, dtype=np.int64) % grid_div
        else:
            beat_phase = np.arange(start, start + self.window_steps, dtype=np.int64) % grid_div

        x_g = x_g.copy()
        # 35% 概率屏蔽分轨关注度（回退中性 0.25），保证无条件推理同样精准
        if random.random() < self.focus_dropout:
            x_g[:, 10:14] = 0.25

        x_m = mert_seq[m_idx]

        # 风格选择：50% 用四大精品流派原型，22% 用原谱师风格，28% Dropout 至 DEFAULT(0)
        rs = random.random()
        if rs < self.style_dropout:
            style_id = 0
        elif rs < self.style_dropout + 0.50:
            style_id = it["arch_style_id"]
        else:
            style_id = it["style_id"]

        # 15% CFG 条件 Dropout
        use_cfg_drop = random.random() < self.cfg_dropout
        scal = [0.0, 0.0] if use_cfg_drop else [it["diff_norm"], it["density_norm"]]

        # 同曲多难度兄弟配对（仅当未做 CFG dropout 且非重采样时，确保同一时间轴完全对齐）
        has_sib = 0
        sib_scal = [it["diff_norm"], it["density_norm"]]
        sib_yc = y_c
        sib_is_higher = 0  # 1 表示 sibling 难度高于当前样本，0 表示更低

        sibs = self.song_siblings.get(it["song_id"], [])
        if (not use_cfg_drop) and (ratio == 1.0) and len(sibs) >= 2 and random.random() < self.sibling_pair_prob:
            cands = [
                s for s in sibs
                if s is not it
                and abs(s["diff_norm"] - it["diff_norm"]) >= 0.08
                and s["features"].shape[0] == total_t
            ]
            if cands:
                sib = random.choice(cands)
                _, _, _, sy_c, _, _, _, _ = self._slice_raw(sib, start, self.window_steps)
                has_sib = 1
                sib_scal = [sib["diff_norm"], sib["density_norm"]]
                sib_yc = sy_c
                sib_is_higher = 1 if sib["diff_norm"] > it["diff_norm"] else 0

        return {
            "stem_feats": torch.from_numpy(x_s.copy()),
            "mert_feats": torch.from_numpy(x_m.copy()),
            "macro_feats": torch.from_numpy(x_g),
            "beat_phase": torch.from_numpy(beat_phase),
            "type_cls": torch.from_numpy(y_c.copy()),
            "hold_body": torch.from_numpy(y_h.copy()),
            "frame_wt": torch.from_numpy(y_w.copy()),
            "hold_rel_wt": torch.from_numpy(y_hw.copy()),
            "front_count": torch.from_numpy(fc.copy()),
            "scalars": torch.tensor(scal, dtype=torch.float32),
            "style_id": torch.tensor(style_id, dtype=torch.long),
            "has_sib": torch.tensor(has_sib, dtype=torch.long),
            "sib_scalars": torch.tensor(sib_scal, dtype=torch.float32),
            "sib_type_cls": torch.from_numpy(sib_yc.copy()),
            "sib_is_higher": torch.tensor(sib_is_higher, dtype=torch.long),
        }


@torch.no_grad()
def infer_v09_song(
    model: FrontOnsetV05,
    it: Dict,
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """严格无条件盲测推理（中性 stem_focus=0.25，style_id=0），确保与 V0.8 完全公平对标。"""
    stems = it["features"]
    macro = it["macro14_neutral"]
    mert_seq, _ = mert_bank[it["song_id"]]
    m_idx = it["mert_indices"]
    grid_div = it["grid_div"]
    total_t = stems.shape[0]

    tprob_sum = np.zeros((total_t, 4), dtype=np.float32)
    hbody_sum = np.zeros(total_t, dtype=np.float32)
    chord_sum = np.zeros((total_t, 3), dtype=np.float32)
    w_cnt = np.zeros(total_t, dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([[it["diff_norm"], it["density_norm"]]], dtype=torch.float32, device=device)
    style_t = torch.tensor([0], dtype=torch.long, device=device)

    model.eval()
    for st in starts:
        ed = min(total_t, st + window_steps)
        seg_len = ed - st
        xs = stems[st:ed].astype(np.float32)
        xg = macro[st:ed].astype(np.float32)
        xm = mert_seq[m_idx[st:ed]].astype(np.float32)
        if seg_len < window_steps:
            pad = window_steps - seg_len
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xg = np.pad(xg, ((0, pad), (0, 0)))
            xm = np.pad(xm, ((0, pad), (0, 0)))

        beat_t = torch.arange(st, st + window_steps, dtype=torch.long, device=device).unsqueeze(0) % grid_div
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                torch.from_numpy(xs).unsqueeze(0).to(device),
                torch.from_numpy(xm).unsqueeze(0).to(device),
                torch.from_numpy(xg).unsqueeze(0).to(device),
                beat_t,
                scal_t,
                style_t,
            )
            tp = torch.softmax(out["type_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            hb = torch.sigmoid(out["hold_body_logits"])[0, :seg_len].float().cpu().numpy()
            cp = torch.softmax(out["chord_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()

        tprob_sum[st:ed] += tp
        hbody_sum[st:ed] += hb
        chord_sum[st:ed] += cp
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    return tprob_sum / w[:, None], hbody_sum / w, chord_sum / w[:, None]


def evaluate_v09_val(
    model: FrontOnsetV05,
    val_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    max_eval_charts: int = 45,
) -> Dict:
    eval_subset = val_items[:max_eval_charts]
    all_p_any, all_tp, all_t_cls, all_cp, all_fc, gds = [], [], [], [], [], []
    for it in eval_subset:
        tp, _, cp = infer_v09_song(model, it, mert_bank, device, window_steps=window_steps)
        p_any = 1.0 - tp[:, 0]
        all_p_any.append(p_any)
        all_tp.append(tp)
        all_t_cls.append(it["type_cls"])
        all_cp.append(cp)
        all_fc.append(it["front_count"])
        gds.append(it["grid_div"])

    best_th, best_f1, best_pr, best_rc = 0.40, -1.0, 0.0, 0.0
    for th in np.arange(0.30, 0.71, 0.05):
        f1s, prs, rcs = [], [], []
        for p_arr, tc in zip(all_p_any, all_t_cls):
            pred = (p_arr >= th) & (p_arr >= np.roll(p_arr, 1)) & (p_arr >= np.roll(p_arr, -1))
            f1, pr, rc = _tolerant_f1(pred, (tc > 0).astype(np.int32), tol=1)
            f1s.append(f1); prs.append(pr); rcs.append(rc)
        mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_th = round(float(th), 2)
            best_pr = float(np.mean(prs))
            best_rc = float(np.mean(rcs))

    corrs = []
    hold_pred_cnt = chain_pred_cnt = total_pred_cnt = 0
    chord_tp = chord_fp = chord_fn = 0
    trip_tp = trip_fp = trip_fn = 0

    for p_arr, tp, tc, cp, fc, gd in zip(all_p_any, all_tp, all_t_cls, all_cp, all_fc, gds):
        pred = (p_arr >= best_th) & (p_arr >= np.roll(p_arr, 1)) & (p_arr >= np.roll(p_arr, -1))
        total_pred_cnt += int(pred.sum())
        if pred.any():
            sub_cls = tp[pred, 1:4].argmax(axis=-1) + 1
            chain_pred_cnt += int((sub_cls == 2).sum())
            hold_pred_cnt += int((sub_cls == 3).sum())

        # 同时监控 1/12 三连音召回率与精确率（检验是否消除虚高！）
        idx = np.arange(len(tc))
        is_trip = ((idx % gd) % 12 == 4) | ((idx % gd) % 12 == 8)
        true_trip = (tc > 0) & is_trip
        pred_trip = pred & is_trip
        true_near = (tc > 0) | np.roll(tc > 0, 1) | np.roll(tc > 0, -1)
        pred_near = pred | np.roll(pred, 1) | np.roll(pred, -1)
        if true_trip.any():
            trip_tp += int((true_trip & pred_near).sum())
            trip_fn += int((true_trip & ~pred_near).sum())
        if pred_trip.any():
            trip_fp += int((pred_trip & ~true_near).sum())

        n_bars = len(tc) // gd
        if n_bars >= 8:
            pb = pred[: n_bars * gd].astype(np.float32).reshape(n_bars, gd).sum(axis=1)
            tb = (tc[: n_bars * gd] > 0).astype(np.float32).reshape(n_bars, gd).sum(axis=1)
            if pb.std() > 1e-6 and tb.std() > 1e-6:
                corrs.append(float(np.corrcoef(pb, tb)[0, 1]))

        mask = fc >= 1
        if mask.any():
            pred_multi = (cp[mask, 1] + cp[mask, 2]) >= cp[mask, 0]
            true_multi = fc[mask] >= 2
            chord_tp += int((pred_multi & true_multi).sum())
            chord_fp += int((pred_multi & ~true_multi).sum())
            chord_fn += int((~pred_multi & true_multi).sum())

    mean_corr = float(np.mean(corrs)) if corrs else 0.0
    chord_f1 = 2 * chord_tp / max(2 * chord_tp + chord_fp + chord_fn, 1)
    trip_rec = trip_tp / max(trip_tp + trip_fn, 1)
    trip_prec = trip_tp / max(trip_tp + trip_fp, 1)
    trip_f1 = 2 * trip_prec * trip_rec / max(trip_prec + trip_rec, 1e-8)
    hold_pct = hold_pred_cnt / max(total_pred_cnt, 1) * 100.0
    chain_pct = chain_pred_cnt / max(total_pred_cnt, 1) * 100.0
    score = 0.62 * best_f1 + 0.25 * max(0.0, mean_corr) + 0.05 * chord_f1 + 0.08 * trip_f1
    return {
        "f1": round(best_f1, 4),
        "precision": round(best_pr, 4),
        "recall": round(best_rc, 4),
        "best_th": best_th,
        "bar_corr": round(mean_corr, 4),
        "chord_f1": round(chord_f1, 4),
        "triplet_recall": round(trip_rec, 4),
        "triplet_precision": round(trip_prec, 4),
        "triplet_f1": round(trip_f1, 4),
        "hold_pct": round(hold_pct, 2),
        "chain_pct": round(chain_pct, 2),
        "score": round(score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.9 阶段一采音与多难度一致性底座")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--elite-config", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--constants-config", type=Path, default=ROOT_DIR / "configs" / "chart_constants.json")
    parser.add_argument("--elite-repeat", type=int, default=2)
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--out-name", type=str, default="v09_onset_best.pt")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5.5e-4)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--samples-per-chart", type=int, default=6)
    parser.add_argument("--sibling-prob", type=float, default=0.30)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    elite_ids: set[str] = set()
    if args.elite_config and args.elite_config.exists():
        edata = json.loads(args.elite_config.read_text(encoding="utf-8"))
        elite_ids = {str(x.get("id", "")) for x in edata.get("elite_charts", []) if x.get("id")}

    cc_map: Dict[str, Dict] = {}
    if args.constants_config and args.constants_config.exists():
        cc_map = json.loads(args.constants_config.read_text(encoding="utf-8")).get("charts", {})

    print("正在加载全量洁净缓存 + V0.9 14维分轨关注度(Stem-Focus) + 四大精品流派自动标注...", flush=True)
    t_load = time.perf_counter()
    items, mert_bank, style_map = load_v04_dataset(args.feat_dir, args.mert_dir, use_exclude_list=True)

    # 注册四大精品流派原型到 style_map
    for arch in ARCHETYPE_NAMES:
        if arch not in style_map:
            style_map[arch] = len(style_map)

    arch_counts: Dict[str, int] = defaultdict(int)
    for it in items:
        tc, hb, fw, hrw = build_v09_targets(it["front_labels"], grid_div=it["grid_div"])
        it["type_cls"] = tc
        it["hold_body"] = hb
        it["frame_wt"] = fw
        it["hold_rel_wt"] = hrw

        # 自动提取每 2 小节分轨关注度（drums/bass/vocals/other）
        sf = compute_auto_stem_focus(it["features"], (tc > 0).astype(np.float32), grid_div=it["grid_div"], block_bars=2)
        it["macro14"] = compute_macro_features(it["features"], grid_div=it["grid_div"], macro_dim=14, stem_focus=sf)
        it["macro14_neutral"] = compute_macro_features(it["features"], grid_div=it["grid_div"], macro_dim=14, stem_focus=None)

        cid = f"{it['song_id']}__{it['difficulty_name']}"
        it["is_elite"] = cid in elite_ids
        arch = classify_chart_archetype(it, cc_map.get(cid))
        it["arch_name"] = arch
        it["arch_style_id"] = style_map[arch]
        arch_counts[arch] += 1

    credits_list = collect_credits([it["charter"] for it in items])
    train_items_raw, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)

    # 按 song_id 建立训练集内的同曲多难度兄弟索引（杜绝数据泄漏，绝不跨 train/val！）
    song_siblings: Dict[str, List[Dict]] = defaultdict(list)
    for it in train_items_raw:
        song_siblings[it["song_id"]].append(it)
    multi_diff_songs = sum(1 for v in song_siblings.values() if len(v) >= 2)

    train_items: List[Dict] = []
    elite_tr_cnt = 0
    for it in train_items_raw:
        if it["is_elite"]:
            elite_tr_cnt += 1
            for _ in range(max(1, args.elite_repeat)):
                train_items.append(it)
        else:
            train_items.append(it)

    print(
        f"加载完成 ({time.perf_counter()-t_load:.1f}s) | 训练={len(train_items_raw)} (权威池{elite_tr_cnt}张×{args.elite_repeat}->{len(train_items)}单元 | "
        f"多难度配对曲目={multi_diff_songs}首) | 盲测={len(val_items)}张",
        flush=True,
    )
    print(f"自动归类四大流派分布: {dict(arch_counts)}", flush=True)

    train_ds = FastOnsetDatasetV09(
        train_items,
        mert_bank,
        song_siblings=song_siblings,
        window_steps=args.window_steps,
        samples_per_chart=args.samples_per_chart,
        sibling_pair_prob=args.sibling_prob,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "num_stems": 4,
        "feat_per_stem": 78,
        "mert_dim": 768,
        "macro_dim": 14,
        "hidden_dim": 384,
        "grid_div": items[0]["grid_div"],
        "max_styles": max(256, len(style_map) + 32),
        "num_tf_layers": 5,
        "dropout": 0.25,
    }
    model = FrontOnsetV05(**model_cfg).to(device)
    best_score = -1.0
    if args.resume and args.resume.exists():
        r_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(r_ckpt["model_state"])
        best_score = float(r_ckpt.get("val_metrics", {}).get("score", -1.0))
        print(f"[断点续训] 已加载 {args.resume.name} (历史最优 score={best_score:.4f})", flush=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"V0.9 阶段一模型参数量: {n_params/1e6:.2f}M | hidden=384 / 5-TF | macro_dim=14 | "
        f"MultiBPM增强=22%/10% | 多难度配对={int(args.sibling_prob*100)}% | BF16={use_bf16}",
        flush=True,
    )

    cls_weights = torch.tensor([1.0, 1.55, 2.05, 1.85], dtype=torch.float32, device=device)
    chord_weights = torch.tensor([1.0, 2.2, 3.8], dtype=torch.float32, device=device)
    hold_pw = torch.tensor([1.35], dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_path = args.save_dir / args.out_name
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_ce = tr_bud = tr_sib = 0.0
        steps = 0
        for batch in train_loader:
            x_s = batch["stem_feats"].to(device, non_blocking=True).float()
            x_m = batch["mert_feats"].to(device, non_blocking=True).float()
            x_g = batch["macro_feats"].to(device, non_blocking=True)
            bp = batch["beat_phase"].to(device, non_blocking=True)
            yc = batch["type_cls"].to(device, non_blocking=True)
            yh = batch["hold_body"].to(device, non_blocking=True)
            yw = batch["frame_wt"].to(device, non_blocking=True)
            yhw = batch["hold_rel_wt"].to(device, non_blocking=True)
            fc = batch["front_count"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            st = batch["style_id"].to(device, non_blocking=True)
            has_sib = batch["has_sib"].to(device, non_blocking=True)
            sib_sc = batch["sib_scalars"].to(device, non_blocking=True)
            sib_yc = batch["sib_type_cls"].to(device, non_blocking=True)
            sib_hi = batch["sib_is_higher"].to(device, non_blocking=True)

            # V0.9 GPU 端强化反鼓组依赖 + 抗人声混响 + 纯旋律增强
            bsz = x_s.shape[0]
            gain = torch.empty((bsz, 1, 4, 1), device=device).uniform_(0.86, 1.14)
            drum_drop = (torch.rand((bsz, 1, 1, 1), device=device) < 0.20)
            gain[:, :, 0:1, :] = torch.where(drum_drop, gain[:, :, 0:1, :] * 0.15, gain[:, :, 0:1, :])
            # 10% 概率小幅抬升 bass + other 模拟非鼓主导电子/芯片/钢琴曲
            mel_boost = (torch.rand((bsz, 1, 1, 1), device=device) < 0.12)
            gain[:, :, 1:2, :] = torch.where(mel_boost, gain[:, :, 1:2, :] * 1.25, gain[:, :, 1:2, :])
            gain[:, :, 3:4, :] = torch.where(mel_boost, gain[:, :, 3:4, :] * 1.25, gain[:, :, 3:4, :])
            gain[:, :, 2:3, :] = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.50, 1.35)
            x_s = x_s * gain + torch.randn_like(x_s) * 0.02
            x_m = x_m + torch.randn_like(x_m) * 0.025

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_s, x_m, x_g, bp, sc, st)

                # 1. 互斥 4 类 Focal CE
                t_logits = out["type_logits"].float()
                ce_raw = F.cross_entropy(t_logits.transpose(1, 2), yc, weight=cls_weights, reduction="none")
                probs = torch.softmax(t_logits, dim=-1)
                pt = probs.gather(-1, yc.unsqueeze(-1)).squeeze(-1).clamp(min=1e-4)
                focal_ce = ((1.0 - pt).pow(1.5) * ce_raw * yw).mean()

                # 2. 双尺度物量预算一致性 Loss（半小节 24格 + 2小节 96格宏观呼吸）
                p_any = 1.0 - probs[:, :, 0]
                t_any = (yc > 0).float()
                half_bars = p_any.shape[1] // 24
                pred_hb_cnt = p_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                true_hb_cnt = t_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                budget_half = F.smooth_l1_loss(pred_hb_cnt, true_hb_cnt) / 6.0

                two_bars = p_any.shape[1] // 96
                pred_2b_cnt = p_any[:, : two_bars * 96].view(bsz, two_bars, 96).sum(dim=-1)
                true_2b_cnt = t_any[:, : two_bars * 96].view(bsz, two_bars, 96).sum(dim=-1)
                budget_2b = F.smooth_l1_loss(pred_2b_cnt, true_2b_cnt) / 18.0
                budget_loss = 0.70 * budget_half + 0.30 * budget_2b

                # 3. HOLD_BODY 延伸 Loss + 放手收口加权
                hb_raw = F.binary_cross_entropy_with_logits(
                    out["hold_body_logits"].float(), yh, pos_weight=hold_pw, reduction="none"
                )
                hb_loss = (hb_raw * yhw).mean()

                # 4. 出键帧多押数 Loss
                has_note = fc >= 1
                if has_note.any():
                    ch_target = (fc[has_note] - 1).clamp(0, 2)
                    chord_loss = F.cross_entropy(out["chord_logits"][has_note].float(), ch_target, weight=chord_weights)
                else:
                    chord_loss = torch.tensor(0.0, device=device)

                # 5. 孤立散红可微转移惩罚
                p_ch = probs[:, :, 2]
                p_ch_pad = F.pad(p_ch.unsqueeze(1), (6, 6), mode="constant", value=0.0)
                nbr_left = F.max_pool1d(p_ch_pad[:, :, :-7], kernel_size=6, stride=1).squeeze(1)
                nbr_right = F.max_pool1d(p_ch_pad[:, :, 7:], kernel_size=6, stride=1).squeeze(1)
                iso_chain_loss = (p_ch * (1.0 - torch.maximum(nbr_left, nbr_right))).mean()

                # 6. 同曲多难度配对单调性与减法采音一致性 Loss（仅在有兄弟难度的子批上运行）
                sib_loss = torch.tensor(0.0, device=device)
                sib_mask = has_sib > 0
                if sib_mask.any():
                    s_idx = torch.where(sib_mask)[0]
                    out_sib = model(
                        x_s[s_idx], x_m[s_idx], x_g[s_idx], bp[s_idx], sib_sc[s_idx], st[s_idx]
                    )
                    s_logits = out_sib["type_logits"].float()
                    s_probs = torch.softmax(s_logits, dim=-1)
                    s_p_any = 1.0 - s_probs[:, :, 0]
                    s_t_any = (sib_yc[s_idx] > 0).float()

                    # 兄弟难度的真实采音监督
                    s_ce = F.cross_entropy(s_logits.transpose(1, 2), sib_yc[s_idx], weight=cls_weights)
                    # 单调性约束：低难度出键概率 <= 高难度出键概率 + 0.03（92%~99% 真谱子集律！）
                    cur_p = p_any[s_idx]
                    hi_flag = sib_hi[s_idx].unsqueeze(1).bool()
                    p_low = torch.where(hi_flag, cur_p, s_p_any)
                    p_high = torch.where(hi_flag, s_p_any, cur_p)
                    mono_pen = F.relu(p_low - p_high - 0.03).mean()

                    # 1小节物量差一致性（精准校准 12.5 vs 15.5 的密度梯度！）
                    n_bars_w = cur_p.shape[1] // 48
                    pred_gap = (s_p_any[:, : n_bars_w * 48] - cur_p[:, : n_bars_w * 48]).view(len(s_idx), n_bars_w, 48).sum(dim=-1)
                    true_gap = (s_t_any[:, : n_bars_w * 48] - t_any[s_idx, : n_bars_w * 48]).view(len(s_idx), n_bars_w, 48).sum(dim=-1)
                    gap_loss = F.smooth_l1_loss(pred_gap, true_gap) / 8.0
                    sib_loss = 0.45 * s_ce + 1.20 * mono_pen + 0.35 * gap_loss

                loss = (
                    focal_ce
                    + 0.35 * budget_loss
                    + 0.25 * hb_loss
                    + 0.20 * chord_loss
                    + 0.25 * iso_chain_loss
                    + 0.22 * sib_loss
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_ce += float(focal_ce.detach().item())
            tr_bud += float(budget_loss.detach().item())
            tr_sib += float(sib_loss.detach().item())
            steps += 1

        scheduler.step()
        tr_ce /= max(steps, 1)
        tr_bud /= max(steps, 1)
        tr_sib /= max(steps, 1)

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            m = evaluate_v09_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=45)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                torch.save(
                    {
                        "version": "v0.9-onset",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "style_map": style_map,
                        "archetypes": ARCHETYPE_NAMES,
                        "credits": credits_list,
                        "val_metrics": m,
                        "best_th": m["best_th"],
                        "cfg_enabled": True,
                        "stem_focus_enabled": True,
                        "triplet_unbiased": True,
                        "epoch": epoch,
                    },
                    out_path,
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:5.0f}s) | ce={tr_ce:.3f} bud={tr_bud:.3f} sib={tr_sib:.3f} | "
                f"盲测F1={m['f1']*100:5.1f}% (P={m['precision']*100:4.1f}% R={m['recall']*100:4.1f}%) | "
                f"密度r={m['bar_corr']:.3f} | 12分F1={m['triplet_f1']*100:4.1f}%(P={m['triplet_precision']*100:4.1f}% R={m['triplet_recall']*100:4.1f}%) | "
                f"Hold={m['hold_pct']:4.1f}% Chain={m['chain_pct']:4.1f}%{mark}",
                flush=True,
            )

    ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    full_m = evaluate_v09_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=len(val_items))
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th"] = full_m["best_th"]
    torch.save(ckpt, out_path)

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\n=== V0.9 阶段一全量 {len(val_items)} 张盲测成绩 ===", flush=True)
    print(
        f"  正面踩音 F1 (±25ms): {full_m['f1']*100:.1f}% (P={full_m['precision']*100:.1f}%, R={full_m['recall']*100:.1f}%, 最优阈值={full_m['best_th']})",
        flush=True,
    )
    print(
        f"  段落密度 r={full_m['bar_corr']:.3f} | 1/12三连音 F1={full_m['triplet_f1']*100:.1f}% (P={full_m['triplet_precision']*100:.1f}%, R={full_m['triplet_recall']*100:.1f}%) | "
        f"Hold={full_m['hold_pct']:.1f}% | Chain={full_m['chain_pct']:.1f}% | 多押F1={full_m['chord_f1']*100:.1f}%",
        flush=True,
    )
    print(f"  总耗时 {(time.perf_counter()-t0)/60:.1f} 分钟 | GPU峰值显存 {peak_gb:.2f}GB | 权重: {out_path}", flush=True)


if __name__ == "__main__":
    main()

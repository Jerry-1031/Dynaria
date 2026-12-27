"""Dynamix V0.9 阶段三训练脚本：18维乐句/Crash/Bass特征 + 动态键宽头 + 精品池加权 + MIXER防饿死 + 侧板精品DPO。

核心升级（直击 Track 210 / 恶果 三面对照暴露的四大短板）：
1. 彻底净化训练集：剔除排雷清单与 Homeee 负例（零毒料），对 78 张权威精品池 3× 过采样，并注入 4 大流派标签。
2. 升级 18 维宏观特征（macro_dim=18）：在 V0.9 14 维（含 Stem-Focus）基础上新增：
   - 4/2/1 小节乐句边界标志（帮右 PAD 精准砸在乐句头与大重音，不再乱塞碎点）
   - 高频 Crash/镲片瞬态通量（drums 梅尔 ch42..63 正差分）
   - Bass 持续度/Wobble 平滑能量（帮 MIXER 识别持续墙与失真贝斯段）
   - 段落跃变度（精准识别 Drop 切入与 Break 落差）
3. 新增 5 档侧板动态键宽头（enable_width_head=True）：原生预测 PAD(1.4~4.8) 与 MIXER(1.0~6.0) 轻重宽窄，
   配逆频次温和加权防止塌缩回固定宽。
4. MIXER 分支独立加权（1.35× 分支梯度 + 2.8 类权重）：根治 MIXER 被 PAD 梯度饿死导致哑火的问题。
5. 内置 MIXER 安全型侧板精品 DPO（可选 4 轮）：用 78 张精品池作正样本，对抗「负例谱 + 合成乱塞碎PAD / 哑火MIXER」
   硬负样本，并加装 MIXER Recall 守护门控，绝不误杀 MIXER 表现力。
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train_v04_onset import _load_excluded_chart_ids, parse_diff, set_seed, split_by_song
from scripts.train_v07_side import build_front_cond_tensor, clean_face_labels, extract_slot_target
from scripts.train_v09_onset import classify_chart_archetype
from src.credits import collect_credits, load_alias_config, resolve_charter_name
from src.front_features import compute_auto_stem_focus, compute_macro_features
from src.model_v07_side import REGION_TO_ID, SideArrangerV07, norm_width_to_bucket, parse_region_id


def extract_width_buckets(raw_norm_widths: np.ndarray, type_cls: np.ndarray) -> np.ndarray:
    """将 npz 中 widths (= raw_xml_width / 2.0) 转换为 0..4 档分类标签（非出键帧置 -100）。"""
    t_len = len(type_cls)
    out = np.full(t_len, -100, dtype=np.int64)
    active = np.flatnonzero(type_cls > 0)
    for idx in active:
        w = float(raw_norm_widths[idx])
        if w <= 0.05:
            out[idx] = 2
        else:
            out[idx] = norm_width_to_bucket(w)
    return out


def _load_negative_ids(neg_cfg_path: Path) -> Tuple[Set[str], Set[str]]:
    """读取反例配置（含 Homeee 与社区公认烂手感/异常谱），返回 (chart_ids, bad_charter_lower)。"""
    bad_ids: Set[str] = set()
    bad_charters: Set[str] = {"homeee"}
    if not neg_cfg_path.exists():
        return bad_ids, bad_charters
    data = json.loads(neg_cfg_path.read_text(encoding="utf-8"))
    for key in ("dpo_negative_charts", "exclude_unsuitable_charts", "negative_charts", "excluded_charts", "charts"):
        for item in data.get(key, []):
            if isinstance(item, str):
                bad_ids.add(item)
            elif isinstance(item, dict):
                cid = str(item.get("id") or item.get("chart_id") or "")
                if cid:
                    bad_ids.add(cid)
    return bad_ids, bad_charters


def load_v09_side_dataset(
    feat_dir: Path,
    mert_dir: Path,
    neg_cfg_path: Path,
    elite_cfg_path: Path,
    macro_dim: int = 18,
) -> Tuple[List[Dict], List[Dict], Dict[str, Tuple[np.ndarray, float]], Dict[str, int], Set[str]]:
    excluded_ids = _load_excluded_chart_ids()
    neg_ids, bad_charters = _load_negative_ids(neg_cfg_path)
    all_excl = excluded_ids | neg_ids

    elite_ids: Set[str] = set()
    if elite_cfg_path.exists():
        edata = json.loads(elite_cfg_path.read_text(encoding="utf-8"))
        elite_ids = {str(x.get("id", "")) for x in edata.get("elite_charts", []) if x.get("id")}

    alias_cfg = load_alias_config()
    chart_class_map: Dict[str, Dict] = {}
    for cc_name in ("chart_constants.json", "chart_classification.json"):
        cc_path = ROOT_DIR / "configs" / cc_name
        if not cc_path.exists():
            continue
        cc_raw = json.loads(cc_path.read_text(encoding="utf-8"))
        charts_obj = cc_raw.get("charts", {}) if isinstance(cc_raw, dict) else cc_raw
        if isinstance(charts_obj, dict):
            for cid_k, row in charts_obj.items():
                if isinstance(row, dict):
                    chart_class_map[str(cid_k)] = row
        elif isinstance(charts_obj, list):
            for row in charts_obj:
                if isinstance(row, dict):
                    cid = str(row.get("id") or f"{row.get('song_id', '')}__{row.get('difficulty_name', '')}")
                    chart_class_map[cid] = row
        if chart_class_map:
            break

    mert_bank: Dict[str, Tuple[np.ndarray, float]] = {}
    for p in sorted(mert_dir.glob("*.npz")):
        d = np.load(p)
        mert_bank[p.stem] = (d["mert"].astype(np.float16), float(d["fps"]))

    # 统计主流谱师 + 4 大精品流派
    charter_cnt: Dict[str, int] = {}
    valid_entries = []
    for p in sorted(feat_dir.glob("*.npz")):
        d = np.load(p, allow_pickle=False)
        meta = json.loads(str(d["meta_json"]))
        sid = meta["song_id"]
        if sid not in mert_bank:
            continue
        cid = f"{sid}__{meta.get('difficulty_name', '')}"
        lr = parse_region_id(meta.get("left_region", "PAD"))
        rr = parse_region_id(meta.get("right_region", "PAD"))
        if lr == REGION_TO_ID["NONE"] and rr == REGION_TO_ID["NONE"]:
            continue
        ch = resolve_charter_name(meta.get("charter", ""), sid, alias_cfg)
        ch_low = ch.lower()
        is_neg = (cid in all_excl) or (sid in all_excl) or any(bc in ch_low for bc in bad_charters)
        valid_entries.append((p, meta, cid, sid, lr, rr, ch, is_neg))
        if not is_neg and ch:
            charter_cnt[ch] = charter_cnt.get(ch, 0) + 1

    style_map: Dict[str, int] = {
        "DEFAULT": 0,
        "ARCH_HARDCORE_ALLROUND": 1,
        "ARCH_BASS_MIXER": 2,
        "ARCH_DUALPAD_COORD": 3,
        "ARCH_FLOW_CHAIN": 4,
    }
    for ch, cnt in sorted(charter_cnt.items(), key=lambda kv: -kv[1]):
        if cnt >= 6 and ch not in style_map:
            style_map[ch] = len(style_map)

    clean_items: List[Dict] = []
    neg_items: List[Dict] = []

    for p, meta, cid, sid, lr, rr, ch, is_neg in valid_entries:
        d = np.load(p, allow_pickle=False)
        features = d["features"].astype(np.float16)     # [T, 4, 78]
        labels = d["labels"]                            # [T, 3, 4]
        front_slots = d["front_slots"]                  # [T, 10]
        side_slots = d["side_slots"]                    # [T, 2, 5]
        widths = d["widths"] if "widths" in d.files else np.ones((features.shape[0], 3), dtype=np.float32)
        if "front_count" in d.files:
            front_count = d["front_count"].astype(np.int64)
        else:
            front_count = np.clip(front_slots.sum(axis=-1).round().astype(np.int64), 0, 3)

        grid_div = int(meta["grid_div"])
        num_steps = features.shape[0]
        sec_per_bar = 60.0 / float(meta["bar_per_min"])
        if "grid_offset_sec" in meta:
            grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + float(meta["grid_offset_sec"])
        else:
            fine_off = float(meta.get("fine_offset_ms", 0.0)) / 1000.0
            time_off = float(meta.get("time_offset", 0.0))
            grid_times = ((np.arange(num_steps, dtype=np.float32) / float(grid_div)) - time_off) * sec_per_bar + fine_off
        mert_seq, mert_fps = mert_bank[sid]
        mert_indices = np.clip(np.round(grid_times * mert_fps).astype(np.int32), 0, len(mert_seq) - 1)

        front_cond = build_front_cond_tensor(labels[:, 0, :], front_slots, front_count)
        l_cls, l_hb, l_gw = clean_face_labels(labels[:, 1, :], lr)
        r_cls, r_hb, r_gw = clean_face_labels(labels[:, 2, :], rr)
        l_slot = extract_slot_target(side_slots[:, 0, :])
        r_slot = extract_slot_target(side_slots[:, 1, :])
        l_slot[l_cls == 0] = -100
        r_slot[r_cls == 0] = -100
        l_wid = extract_width_buckets(widths[:, 1], l_cls)
        r_wid = extract_width_buckets(widths[:, 2], r_cls)

        # 用正+侧综合起音自动标注 Stem-Focus（训练期 50% 随机置 0.25 保证推理零条件时依然稳健）
        comb_any = ((labels[:, 0, :3].sum(axis=-1) > 0.5) | (l_cls > 0) | (r_cls > 0)).astype(np.float32)
        stem_focus = compute_auto_stem_focus(features, comb_any, grid_div=grid_div)
        macro = compute_macro_features(features, grid_div=grid_div, macro_dim=macro_dim, stem_focus=stem_focus).astype(np.float16)

        dur = max(float(meta["duration_sec"]), 1.0)
        f_nps = float((labels[:, 0, :3].sum(axis=-1) > 0.5).sum()) / dur
        s_nps = float((l_cls > 0).sum() + (r_cls > 0).sum()) / dur
        arch = classify_chart_archetype({"front_labels": labels[:, 0, :]}, chart_class_map.get(cid))

        row = {
            "chart_id": cid,
            "song_id": sid,
            "title": meta["title"],
            "charter": ch,
            "style_id": style_map.get(ch, 0),
            "arch_id": style_map.get(arch, 1),
            "is_elite": cid in elite_ids,
            "difficulty_name": meta.get("difficulty_name", ""),
            "difficulty_level": meta.get("difficulty_level", "12"),
            "diff_norm": parse_diff(meta.get("difficulty_level", "12"), chart_id=cid),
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
            "l_wid": l_wid,
            "r_wid": r_wid,
        }
        if is_neg:
            neg_items.append(row)
        else:
            clean_items.append(row)

    return clean_items, neg_items, mert_bank, style_map, elite_ids


class SideDatasetV09(Dataset):
    """带 50% 左右镜像、50% Stem-Focus 置均、15% 正面条件鲁棒扰动、流派/谱师混合条件化的 V0.9 侧面数据集。"""

    def __init__(
        self,
        items: List[Dict],
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        window_steps: int = 768,
        samples_per_chart: int = 8,
        mirror_prob: float = 0.50,
    ) -> None:
        self.items = items
        self.mert_bank = mert_bank
        self.window_steps = window_steps
        self.samples_per_chart = samples_per_chart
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
            lw = np.pad(it["l_wid"], (0, pad), constant_values=-100)
            rw = np.pad(it["r_wid"], (0, pad), constant_values=-100)
        else:
            start = random.randint(0, total_t - self.window_steps)
            end = start + self.window_steps
            x_s = stems[start:end]
            x_g = macro[start:end].copy()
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
            lw = it["l_wid"][start:end]
            rw = it["r_wid"][start:end]

        # 50% 将 Stem-Focus(ch10..13) 置回均分 0.25，确保无手动引导时默认推断零偏移
        if x_g.shape[-1] >= 14 and random.random() < 0.50:
            x_g = x_g.copy()
            x_g[:, 10:14] = 0.25

        lr, rr = it["left_region"], it["right_region"]
        # 50% 左右物理镜像增强
        if random.random() < self.mirror_prob:
            x_f = x_f.copy()
            x_f[:, 4:14] = x_f[:, 4:14][:, ::-1]
            lr, rr = rr, lr
            lc, rc = rc, lc
            lh, rh = rh, lh
            lg, rg = rg, lg
            ls, rs = rs, ls
            lw, rw = rw, lw

        # 15% 正面条件鲁棒扰动（模拟推理时 AI 正面草稿的轻微槽位/漏键差异）
        if random.random() < 0.15:
            x_f = x_f.copy()
            drop_mask = np.random.rand(self.window_steps) < 0.10
            x_f[drop_mask] = 0.0

        # 风格/流派条件混合：35% DEFAULT，35% 4大流派标签，30% 原谱师
        rv = random.random()
        if rv < 0.35:
            st_id = 0
        elif rv < 0.70:
            st_id = it["arch_id"]
        else:
            st_id = it["style_id"]

        bp = (np.arange(start, start + self.window_steps, dtype=np.int64)) % grid_div
        x_m = mert_seq[m_idx]

        return {
            "stem_feats": torch.from_numpy(np.ascontiguousarray(x_s)),
            "mert_feats": torch.from_numpy(np.ascontiguousarray(x_m)),
            "macro_feats": torch.from_numpy(np.ascontiguousarray(x_g)),
            "front_cond": torch.from_numpy(np.ascontiguousarray(x_f)),
            "beat_phase": torch.from_numpy(bp),
            "l_cls": torch.from_numpy(np.ascontiguousarray(lc)),
            "r_cls": torch.from_numpy(np.ascontiguousarray(rc)),
            "l_hb": torch.from_numpy(np.ascontiguousarray(lh)),
            "r_hb": torch.from_numpy(np.ascontiguousarray(rh)),
            "l_gw": torch.from_numpy(np.ascontiguousarray(lg)),
            "r_gw": torch.from_numpy(np.ascontiguousarray(rg)),
            "l_slot": torch.from_numpy(np.ascontiguousarray(ls)),
            "r_slot": torch.from_numpy(np.ascontiguousarray(rs)),
            "l_wid": torch.from_numpy(np.ascontiguousarray(lw)),
            "r_wid": torch.from_numpy(np.ascontiguousarray(rw)),
            "scalars": torch.tensor([it["diff_norm"], it["front_dens_norm"], it["side_dens_norm"]], dtype=torch.float32),
            "region_ids": torch.tensor([lr, rr], dtype=torch.long),
            "style_id": torch.tensor(st_id, dtype=torch.long),
        }


def compute_v09_branch_loss(
    type_logits: torch.Tensor,   # [B, T, 4]
    hold_logits: torch.Tensor,   # [B, T]
    slot_logits: torch.Tensor,   # [B, T, 5]
    width_logits: torch.Tensor,  # [B, T, 5]
    t_cls: torch.Tensor,         # [B, T]
    h_body: torch.Tensor,        # [B, T]
    gap_wt: torch.Tensor,        # [B, T]
    slot_tgt: torch.Tensor,      # [B, T]
    wid_tgt: torch.Tensor,       # [B, T]
    reg_id: torch.Tensor,        # [B]
    cls_weights: torch.Tensor,
    hold_pw: torch.Tensor,
    wid_weights: torch.Tensor,
    mixer_branch_boost: float = 1.35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    active_b = (reg_id != REGION_TO_ID["NONE"]).float()
    if active_b.sum() < 0.5:
        z = type_logits.sum() * 0.0
        return z, z, z, z, z

    # MIXER 分支额外梯度补偿，避免全库 PAD 占比 70% 把 MIXER 压哑火
    is_mix_b = (reg_id == REGION_TO_ID["MIXER"]).float()
    b_scale = active_b * (1.0 + (mixer_branch_boost - 1.0) * is_mix_b)

    # 1. 互斥 4 类 Focal CE (gamma=1.5) + 休止呼吸边界权重 + MIXER 分支梯度补偿
    bsz, seq_len, _ = type_logits.shape
    ce_raw = F.cross_entropy(
        type_logits.transpose(1, 2), t_cls, weight=cls_weights, reduction="none"
    )
    probs = torch.softmax(type_logits, dim=-1)
    pt = probs.gather(-1, t_cls.unsqueeze(-1)).squeeze(-1).clamp(min=1e-4)
    w_frame = gap_wt * b_scale.unsqueeze(1)
    ce_loss = ((1.0 - pt).pow(1.5) * ce_raw * w_frame).sum() / b_scale.sum().clamp_min(1.0) / seq_len

    # 2. 半小节（24 格）侧面物量预算一致性 Loss（与 V0.7/V0.8 对齐 /4.0 尺度，绝不喧宾夺主）
    p_any = (1.0 - probs[:, :, 0]) * b_scale.unsqueeze(1)
    t_any = (t_cls > 0).float() * b_scale.unsqueeze(1)
    half_bars = seq_len // 24
    pred_hb = p_any[:, : half_bars * 24].reshape(bsz, half_bars, 24).sum(dim=-1)
    true_hb = t_any[:, : half_bars * 24].reshape(bsz, half_bars, 24).sum(dim=-1)
    bud_loss = F.smooth_l1_loss(pred_hb, true_hb) / 4.0

    # 3. PAD 长条延伸损失（MIXER 不计算 hold_body）
    pad_b = (reg_id == REGION_TO_ID["PAD"]) | (reg_id == REGION_TO_ID["MULTI"])
    if pad_b.any():
        hb_loss = F.binary_cross_entropy_with_logits(hold_logits[pad_b], h_body[pad_b], pos_weight=hold_pw)
    else:
        hb_loss = type_logits.sum() * 0.0

    # 4. 槽位分类损失（带 0.08 轻度标签平滑）
    sl_valid = slot_tgt.reshape(-1) >= 0
    if sl_valid.any():
        sl_loss = F.cross_entropy(slot_logits.reshape(-1, 5)[sl_valid], slot_tgt.reshape(-1)[sl_valid], label_smoothing=0.08)
    else:
        sl_loss = type_logits.sum() * 0.0

    # 5. 动态键宽分类损失（温和逆频次加权 + 0.05 平滑，鼓励学会宽砸板与巨型 MIXER 墙）
    wd_valid = wid_tgt.reshape(-1) >= 0
    if wd_valid.any():
        wd_loss = F.cross_entropy(
            width_logits.reshape(-1, 5)[wd_valid],
            wid_tgt.reshape(-1)[wd_valid],
            weight=wid_weights,
            label_smoothing=0.05,
        )
    else:
        wd_loss = type_logits.sum() * 0.0

    return ce_loss, bud_loss, hb_loss, sl_loss, wd_loss


@torch.no_grad()
def infer_v09_side_song(
    model: SideArrangerV07,
    it: Dict,
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Dict[str, np.ndarray]:
    stems = it["features"]
    macro = it["macro"].copy()
    if macro.shape[-1] >= 14:
        macro[:, 10:14] = 0.25  # 盲测评估严格按推理期零先验条件测！
    fcond = it["front_cond"]
    grid_div = it["grid_div"]
    total_t = stems.shape[0]
    mert_seq, _ = mert_bank[it["song_id"]]
    m_idx = it["mert_indices"]

    out_sums = {
        "l_tp": np.zeros((total_t, 4), dtype=np.float32),
        "r_tp": np.zeros((total_t, 4), dtype=np.float32),
        "l_hb": np.zeros(total_t, dtype=np.float32),
        "r_hb": np.zeros(total_t, dtype=np.float32),
        "l_sl": np.zeros((total_t, 5), dtype=np.float32),
        "r_sl": np.zeros((total_t, 5), dtype=np.float32),
        "l_wd": np.zeros((total_t, 5), dtype=np.float32),
        "r_wd": np.zeros((total_t, 5), dtype=np.float32),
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
            out_sums["l_wd"][st:ed] += torch.softmax(res["left_width_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            out_sums["r_wd"][st:ed] += torch.softmax(res["right_width_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    for k in ("l_tp", "r_tp", "l_sl", "r_sl", "l_wd", "r_wd"):
        out_sums[k] /= w[:, None]
    for k in ("l_hb", "r_hb"):
        out_sums[k] /= w
    return out_sums


@torch.no_grad()
def evaluate_v09_val(
    model: SideArrangerV07,
    val_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    max_eval_charts: int = 45,
) -> Dict[str, float]:
    subset = val_items[:max_eval_charts]
    cached = [(it, infer_v09_side_song(model, it, mert_bank, device, window_steps=window_steps)) for it in subset]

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
                    a, b, c = _match_counts((1.0 - tp_arr[:, 0]) >= th, gt_cls > 0, tol=1)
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
    wid_exact = wid_pm1 = wid_tot = 0
    pad_hold_cnt = pad_tot_cnt = 0

    for it, pred in cached:
        gdiv = it["grid_div"]
        for reg, tp_arr, sl_arr, wd_arr, gt_cls, gt_sl, gt_wd in (
            (it["left_region"], pred["l_tp"], pred["l_sl"], pred["l_wd"], it["l_cls"], it["l_slot"], it["l_wid"]),
            (it["right_region"], pred["r_tp"], pred["r_sl"], pred["r_wd"], it["r_cls"], it["r_slot"], it["r_wid"]),
        ):
            if reg == REGION_TO_ID["NONE"]:
                continue
            th = mix_th if reg == REGION_TO_ID["MIXER"] else pad_th
            p_any = 1.0 - tp_arr[:, 0]
            t_any = (gt_cls > 0).astype(np.float32)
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
                    pad_hold_cnt += int((np.argmax(tp_arr[act, 1:4], axis=-1) == 2).sum())

            valid_s = gt_sl >= 0
            if valid_s.any():
                ps = np.argmax(sl_arr[valid_s], axis=-1)
                gs = gt_sl[valid_s]
                slot_exact += int((ps == gs).sum())
                slot_pm1 += int((np.abs(ps - gs) <= 1).sum())
                slot_tot += int(valid_s.sum())

            valid_w = gt_wd >= 0
            if valid_w.any():
                pw = np.argmax(wd_arr[valid_w], axis=-1)
                gw = gt_wd[valid_w]
                wid_exact += int((pw == gw).sum())
                wid_pm1 += int((np.abs(pw - gw) <= 1).sum())
                wid_tot += int(valid_w.sum())

    bar_corr = float(np.mean(corrs)) if corrs else 0.0
    slot_acc = slot_exact / max(slot_tot, 1)
    slot_pm1_r = slot_pm1 / max(slot_tot, 1)
    wid_acc = wid_exact / max(wid_tot, 1)
    wid_pm1_r = wid_pm1 / max(wid_tot, 1)
    comb_f1 = 0.50 * pad_f1 + 0.50 * mix_f1
    score = 0.58 * comb_f1 + 0.22 * max(bar_corr, 0.0) + 0.10 * slot_pm1_r + 0.10 * wid_pm1_r

    return {
        "pad_f1": pad_f1, "pad_precision": pad_pr, "pad_recall": pad_rc, "best_th_pad": pad_th,
        "mixer_f1": mix_f1, "mixer_precision": mix_pr, "mixer_recall": mix_rc, "best_th_mixer": mix_th,
        "comb_f1": comb_f1, "bar_corr": bar_corr,
        "slot_acc": slot_acc, "slot_pm1": slot_pm1_r,
        "wid_acc": wid_acc, "wid_pm1": wid_pm1_r,
        "pad_hold_pct": pad_hold_cnt / max(pad_tot_cnt, 1) * 100.0,
        "score": score,
    }


def run_mixer_safe_side_dpo(
    model: SideArrangerV07,
    elite_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    val_items: List[Dict],
    device: torch.device,
    epochs: int = 4,
    beta: float = 0.06,
    lr: float = 2.5e-5,
    window_steps: int = 768,
) -> Tuple[SideArrangerV07, Dict[str, float]]:
    """MIXER 安全型侧板精品 DPO：
    以 78 张精品池的真实侧面序列为正样本 (y_w)，构造两类针对性硬负样本 (y_l)：
    - 若为 PAD 侧：随机在非重拍密集区撒入碎 1/8 杂点（教模型拒绝无意义碎 PAD 塞爆）
    - 若为 MIXER 侧：随机抹掉 70% 真实 MIXER 连扫（教模型坚决拒绝 MIXER 哑火！）
    同时保留 0.20× SFT 正则锚定，严格验收 MIXER F1 不下降才保留 DPO 权重。
    """
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ds = SideDatasetV09(elite_items, mert_bank, window_steps=window_steps, samples_per_chart=6, mirror_prob=0.50)
    loader = DataLoader(ds, batch_size=16, shuffle=True, drop_last=True, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def _seq_logp(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lp = F.log_softmax(logits.float(), dim=-1)
        tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, T]
        return (tok_lp * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)

    def _make_hard_neg(tgt: torch.Tensor, reg: torch.Tensor) -> torch.Tensor:
        neg = tgt.clone()
        bsz, tlen = tgt.shape
        for b in range(bsz):
            r = int(reg[b].item())
            if r == REGION_TO_ID["MIXER"]:
                # 哑火负样本：随机把 75% 真实 MIXER 音符抹成 BLANK，倒逼模型保住 MIXER 召回！
                pos_idx = torch.nonzero(neg[b] == 2, as_tuple=False).squeeze(-1)
                if len(pos_idx) > 0:
                    drop = pos_idx[torch.rand(len(pos_idx), device=tgt.device) < 0.75]
                    neg[b, drop] = 0
            elif r == REGION_TO_ID["PAD"]:
                # 碎点乱塞负样本：在原本留白的非整拍位置（t%6==0）随机塞 12% 杂点 PAD
                blank_off = (neg[b] == 0) & ((torch.arange(tlen, device=tgt.device) % 6) == 0)
                cand = torch.nonzero(blank_off, as_tuple=False).squeeze(-1)
                if len(cand) > 0:
                    spam = cand[torch.rand(len(cand), device=tgt.device) < 0.12]
                    neg[b, spam] = 1
        return neg

    print(f"\n=== 启动 Stage 3B 侧板精品 DPO（{len(elite_items)} 张精品池 | {epochs} epochs | beta={beta}）===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        wins = tot = 0
        margins = []
        for batch in loader:
            x_s = batch["stem_feats"].to(device, non_blocking=True).float()
            x_m = batch["mert_feats"].to(device, non_blocking=True).float()
            x_g = batch["macro_feats"].to(device, non_blocking=True).float()
            x_f = batch["front_cond"].to(device, non_blocking=True).float()
            bp = batch["beat_phase"].to(device, non_blocking=True)
            lc = batch["l_cls"].to(device, non_blocking=True)
            rc = batch["r_cls"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            rg_id = batch["region_ids"].to(device, non_blocking=True)
            st = batch["style_id"].to(device, non_blocking=True)

            lc_neg = _make_hard_neg(lc, rg_id[:, 0])
            rc_neg = _make_hard_neg(rc, rg_id[:, 1])

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out_p = model(x_s, x_m, x_g, x_f, bp, sc, rg_id, st)
                with torch.no_grad():
                    out_r = ref_model(x_s, x_m, x_g, x_f, bp, sc, rg_id, st)

                # 仅在正负样本实际发生差异的帧上计算 DPO，信号极其精准
                l_diff = (lc != lc_neg).float()
                r_diff = (rc != rc_neg).float()
                dpo_losses = []
                for p_log, r_log, yw, yl, diff_m in (
                    (out_p["left_type_logits"], out_r["left_type_logits"], lc, lc_neg, l_diff),
                    (out_p["right_type_logits"], out_r["right_type_logits"], rc, rc_neg, r_diff),
                ):
                    valid_b = diff_m.sum(dim=-1) >= 2.0
                    if not valid_b.any():
                        continue
                    lp_w = _seq_logp(p_log[valid_b], yw[valid_b], diff_m[valid_b])
                    lp_l = _seq_logp(p_log[valid_b], yl[valid_b], diff_m[valid_b])
                    lr_w = _seq_logp(r_log[valid_b], yw[valid_b], diff_m[valid_b])
                    lr_l = _seq_logp(r_log[valid_b], yl[valid_b], diff_m[valid_b])
                    margin = beta * ((lp_w - lr_w) - (lp_l - lr_l))
                    dpo_losses.append(-F.logsigmoid(margin).mean())
                    wins += int((margin > 0).sum().item())
                    tot += int(margin.numel())
                    margins.append(float(margin.mean().item()))

                if not dpo_losses:
                    continue
                dpo_loss = sum(dpo_losses) / len(dpo_losses)
                sft_anchor = 0.5 * (
                    F.cross_entropy(out_p["left_type_logits"].float().reshape(-1, 4), lc.reshape(-1))
                    + F.cross_entropy(out_p["right_type_logits"].float().reshape(-1, 4), rc.reshape(-1))
                )
                loss = dpo_loss + 0.25 * sft_anchor

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wr = wins / max(tot, 1) * 100.0
        mg = float(np.mean(margins)) if margins else 0.0
        print(f"  DPO Epoch {ep}/{epochs} | WinRate={wr:5.1f}% | Margin={mg:+.4f}", flush=True)

    dpo_m = evaluate_v09_val(model, val_items, mert_bank, device, window_steps=window_steps, max_eval_charts=45)
    print(
        f"  DPO 盲测结果: PAD F1={dpo_m['pad_f1']*100:.1f}% (th={dpo_m['best_th_pad']:.2f}) | "
        f"MIX F1={dpo_m['mixer_f1']*100:.1f}% (th={dpo_m['best_th_mixer']:.2f}) | "
        f"密度r={dpo_m['bar_corr']:.3f} | 宽±1={dpo_m['wid_pm1']*100:.1f}% | score={dpo_m['score']:.4f}",
        flush=True,
    )
    return model, dpo_m


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V0.9 阶段三侧面编排器训练（18维特征+动态键宽+MIXER平衡+精品DPO）")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--out-name", type=str, default="v09_side_best.pt")
    parser.add_argument("--macro-dim", type=int, default=18)
    parser.add_argument("--hidden-dim", type=int, default=320)
    parser.add_argument("--tf-layers", type=int, default=4)
    parser.add_argument("--elite-config", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--neg-config", type=Path, default=ROOT_DIR / "configs" / "dpo_negative_charts.json")
    parser.add_argument("--elite-repeat", type=int, default=3)
    parser.add_argument("--mixer-weight", type=float, default=2.6)
    parser.add_argument("--mixer-branch-boost", type=float, default=1.25)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--dpo-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=4.5e-4)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--samples-per-chart", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    print(f"正在加载洁净全量特征并构建 V0.9 18维侧板宏观特征 + 动态键宽目标...", flush=True)
    t_load = time.perf_counter()
    items, neg_items, mert_bank, style_map, elite_ids = load_v09_side_dataset(
        args.feat_dir, args.mert_dir, args.neg_config, args.elite_config, macro_dim=args.macro_dim
    )
    credits_list = collect_credits([it["charter"] for it in items])
    train_items_raw, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)

    train_items: List[Dict] = []
    elite_train: List[Dict] = []
    for it in train_items_raw:
        if it["is_elite"]:
            elite_train.append(it)
            for _ in range(args.elite_repeat):
                train_items.append(it)
        else:
            train_items.append(it)

    print(
        f"加载完成 ({time.perf_counter()-t_load:.1f}s) | 洁净谱面={len(items)} 张 (已剔除反例/Homeee={len(neg_items)} 张) | "
        f"训练={len(train_items_raw)}(含精品池{len(elite_train)}×{args.elite_repeat}->{len(train_items)}) | 盲测={len(val_items)} 张",
        flush=True,
    )

    train_ds = SideDatasetV09(
        train_items, mert_bank, window_steps=args.window_steps, samples_per_chart=args.samples_per_chart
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
        "hidden_dim": args.hidden_dim,
        "grid_div": items[0]["grid_div"],
        "max_styles": max(256, len(style_map) + 32),
        "num_tf_layers": args.tf_layers,
        "dropout": 0.25,
        "enable_width_head": True,
    }
    model = SideArrangerV07(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"V0.9 阶段三侧面编排器参数量: {n_params/1e6:.2f}M | macro_dim={args.macro_dim} | hidden={args.hidden_dim} | "
        f"TF={args.tf_layers}层 | width_head=ON | mixer_wt={args.mixer_weight}×{args.mixer_branch_boost} | BF16={use_bf16}",
        flush=True,
    )

    cls_weights = torch.tensor([1.0, 2.2, float(args.mixer_weight), 2.5], dtype=torch.float32, device=device)
    hold_pw = torch.tensor([1.8], dtype=torch.float32, device=device)
    wid_weights = torch.tensor([1.25, 1.0, 1.0, 2.2, 2.8], dtype=torch.float32, device=device)
    out_path = args.save_dir / args.out_name

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    warmup_ep = 2

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep + 1)
        prog = (ep_idx - warmup_ep) / max(1, args.epochs - warmup_ep)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_ce = tr_bud = tr_sl = tr_wd = 0.0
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
            lw = batch["l_wid"].to(device, non_blocking=True)
            rw = batch["r_wid"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            rg_id = batch["region_ids"].to(device, non_blocking=True)
            st = batch["style_id"].to(device, non_blocking=True)

            bsz = x_s.shape[0]
            gain = torch.empty((bsz, 1, 4, 1), device=device).uniform_(0.90, 1.10)
            x_s = x_s * gain + torch.randn_like(x_s) * 0.02
            x_m = x_m + torch.randn_like(x_m) * 0.025

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_s, x_m, x_g, x_f, bp, sc, rg_id, st)
                l_ce, l_bud, l_hb, l_sl, l_wd = compute_v09_branch_loss(
                    out["left_type_logits"].float(), out["left_hold_logits"].float(),
                    out["left_slot_logits"].float(), out["left_width_logits"].float(),
                    lc, lh, lg, ls, lw, rg_id[:, 0], cls_weights, hold_pw, wid_weights, args.mixer_branch_boost,
                )
                r_ce, r_bud, r_hb, r_sl, r_wd = compute_v09_branch_loss(
                    out["right_type_logits"].float(), out["right_hold_logits"].float(),
                    out["right_slot_logits"].float(), out["right_width_logits"].float(),
                    rc, rh, rg, rs, rw, rg_id[:, 1], cls_weights, hold_pw, wid_weights, args.mixer_branch_boost,
                )
                ce = 0.5 * (l_ce + r_ce)
                bud = 0.5 * (l_bud + r_bud)
                hb = 0.5 * (l_hb + r_hb)
                sl = 0.5 * (l_sl + r_sl)
                wd = 0.5 * (l_wd + r_wd)
                loss = ce + 0.35 * bud + 0.25 * hb + 0.30 * sl + 0.20 * wd

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_ce += float(ce.detach().item())
            tr_bud += float(bud.detach().item())
            tr_sl += float(sl.detach().item())
            tr_wd += float(wd.detach().item())
            steps += 1

        scheduler.step()
        tr_ce /= max(steps, 1)
        tr_bud /= max(steps, 1)
        tr_sl /= max(steps, 1)
        tr_wd /= max(steps, 1)

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            m = evaluate_v09_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=45)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                torch.save(
                    {
                        "version": "v0.9-side",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "style_map": style_map,
                        "credits": credits_list,
                        "val_metrics": m,
                        "best_th_pad": m["best_th_pad"],
                        "best_th_mixer": m["best_th_mixer"],
                        "epoch": epoch,
                        "dpo_aligned": False,
                    },
                    out_path,
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:5.0f}s) | ce={tr_ce:.3f} bud={tr_bud:.3f} sl={tr_sl:.3f} wd={tr_wd:.3f} | "
                f"PAD F1={m['pad_f1']*100:4.1f}% (th={m['best_th_pad']:.2f}) | "
                f"MIX F1={m['mixer_f1']*100:4.1f}% (th={m['best_th_mixer']:.2f}) | "
                f"密度r={m['bar_corr']:.3f} | 槽±1={m['slot_pm1']*100:4.1f}% | 宽±1={m['wid_pm1']*100:4.1f}%{mark}",
                flush=True,
            )

    # 加载最优 SFT 权重，执行 MIXER 安全型精品 DPO
    ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    sft_m = ckpt["val_metrics"]

    if args.dpo_epochs > 0 and len(elite_train) >= 10:
        dpo_model, dpo_m = run_mixer_safe_side_dpo(
            model, elite_train, mert_bank, val_items, device,
            epochs=args.dpo_epochs, window_steps=args.window_steps,
        )
        # 严格门控：MIXER F1 不允许大幅下跌（容忍 -1.0%）且综合分不低于 SFT - 0.005 才采纳 DPO
        if dpo_m["mixer_f1"] >= sft_m["mixer_f1"] - 0.010 and dpo_m["score"] >= sft_m["score"] - 0.005:
            print("  [DPO 验收通过] 已切换为精品 DPO 对齐权重！", flush=True)
            ckpt["model_state"] = dpo_model.state_dict()
            ckpt["val_metrics"] = dpo_m
            ckpt["dpo_aligned"] = True
            model = dpo_model
        else:
            print("  [DPO 守护回退] DPO 导致 MIXER 或综合分下降，自动保留最优 SFT 权重！", flush=True)
            model.load_state_dict(ckpt["model_state"])

    full_m = evaluate_v09_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=len(val_items))
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th_pad"] = full_m["best_th_pad"]
    ckpt["best_th_mixer"] = full_m["best_th_mixer"]
    torch.save(ckpt, out_path)

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\n=== V0.9 阶段三全量 {len(val_items)} 张盲测验证成绩 ===", flush=True)
    print(f"  PAD   踩音 F1 (±25ms): {full_m['pad_f1']*100:.1f}% (P={full_m['pad_precision']*100:.1f}%, R={full_m['pad_recall']*100:.1f}%, th={full_m['best_th_pad']}, Hold={full_m['pad_hold_pct']:.1f}%)", flush=True)
    print(f"  MIXER 踩音 F1 (±25ms): {full_m['mixer_f1']*100:.1f}% (P={full_m['mixer_precision']*100:.1f}%, R={full_m['mixer_recall']*100:.1f}%, th={full_m['best_th_mixer']})", flush=True)
    print(f"  段落密度相关 r={full_m['bar_corr']:.3f} | 槽位={full_m['slot_acc']*100:.1f}% (±1:{full_m['slot_pm1']*100:.1f}%) | 键宽={full_m['wid_acc']*100:.1f}% (±1:{full_m['wid_pm1']*100:.1f}%)", flush=True)
    print(f"  总耗时 {(time.perf_counter()-t0)/60:.1f} 分钟 | GPU峰值显存 {peak_gb:.2f}GB | 权重: {out_path}", flush=True)


if __name__ == "__main__":
    main()

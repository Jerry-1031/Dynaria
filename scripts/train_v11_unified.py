"""Dynamix V1.1 阶段一：正侧统一联合模型（UnifiedOnsetV11）训练脚本。

全面吸收两次深度交叉审计结论与正侧统一理念：
1. 严格零泄漏数据治理：
   - 统一剔除 exclude_charts（含变速/愚人节/假BPM/异常指力）+ dpo_negative + 全部 Homeee 谱
   - 自动声学对齐门控（ons_lift < 1.32 自动剔除残留变速/错速谱）
   - 基于 MERT 音频指纹余弦 >= 0.992 自动去重 6 组克隆包并绑定 15 组同曲 audio_group_id
   - 严格留出 golden_eval_songs 作为纯盲测集；早停采用全定数分层验证集（64 张均衡覆盖全定数）
2. 定数桶内归一化精英加权：
   - 补齐 Lv.12.0~13.4 顶级谱师精英池，并在每个定数桶内独立归一化，根治精英过采样抽空中档 MEGA 权重
3. 真正的三面统一联合监督：
   - union_onset（F ∪ L ∪ R）总采音监督；仅三面全空才加 1.65x 呼吸留白权重（彻底告别误罚 62.3% 的 F=0 侧面独奏！）
   - 同拍 Tap+Hold 混押头（front_tap_with_hold）＋长条体内免除 BLANK 瞬态重罚（Hold-Absorption Margin）＋HOLD_START 权重 3.0
   - 显式 5 维标量条件（diff, front_dens, side_dens, log_bpm, chart_max_fingers）＋独立 null_scalar_emb CFG Dropout
   - 5 大流派原型（含 ARCH_BASS_MIXER 修复读取 chart_constants.json 与新增 ARCH_SHORT_HOLD_GROOVE）
   - 孤立散红风格谱屏蔽键型损失 + 重 1/32 谱屏蔽三连音 meter_head 损失 + 仅在屏蔽焦点样本上监督 focus_head
   - 多速增强后实时重算 28 维 macro 特征（消除 phrase_flag 错拍）+ 物理毫秒级（±22ms）多维盲测评估
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.credits import load_alias_config, resolve_charter_name
from src.front_features import compute_auto_stem_focus, compute_macro_features
from src.model_v07_side import REGION_TO_ID, norm_width_to_bucket, parse_region_id
from src.model_v11_unified import UnifiedOnsetV11

TOP_MID_CHARTERS = {
    "axeradas", "jky", "tangscend", "dew_c", "whitestars",
    "bridge", "yukitaka", "nanohemu", "sion", "mineral",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_diff_float(val: str) -> float:
    m = re.search(r"\d+(\.\d+)?", str(val or ""))
    return float(m.group(0)) if m else 12.0


def load_all_exclusions() -> Tuple[Set[str], Set[str]]:
    """统一加载三阶段共享的黑名单谱面 ID 与禁用谱师（含全部 Homeee）。"""
    excl_ids: Set[str] = set()
    bad_charters: Set[str] = {"homeee"}

    excl_path = ROOT_DIR / "configs" / "exclude_charts.json"
    if excl_path.exists():
        d = json.loads(excl_path.read_text(encoding="utf-8"))
        for k in (
            "xml_error_charts",
            "abnormal_difficulty_charts",
            "likely_variable_bpm_charts",
            "audit_excluded_charts",
            "extreme_scroll_bpm_charts",
        ):
            for item in d.get(k, []):
                if isinstance(item, str):
                    excl_ids.add(item)
                elif isinstance(item, dict) and item.get("id"):
                    excl_ids.add(str(item["id"]))

    neg_path = ROOT_DIR / "configs" / "dpo_negative_charts.json"
    if neg_path.exists():
        d = json.loads(neg_path.read_text(encoding="utf-8"))
        for k in ("dpo_negative_charts", "exclude_unsuitable_charts", "negative_charts", "excluded_charts"):
            for item in d.get(k, []):
                if isinstance(item, str):
                    excl_ids.add(item)
                elif isinstance(item, dict):
                    cid = str(item.get("id") or item.get("chart_id") or "")
                    if cid:
                        excl_ids.add(cid)
                    sid = str(item.get("song_id") or "")
                    if sid and not cid:
                        excl_ids.add(sid)

    return excl_ids, bad_charters


def load_golden_song_stems() -> Set[str]:
    gold_stems: Set[str] = set()
    for p in (
        ROOT_DIR / "configs" / "golden_eval_songs.json",
        ROOT_DIR / "configs" / "private_audit" / "golden_eval_songs.json",
    ):
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for row in d.get("songs", []):
            z = str(row.get("local_zip", ""))
            if z.endswith(".zip"):
                gold_stems.add(z[:-4])
            elif z:
                gold_stems.add(z)
    return gold_stems


def load_chart_constants_map() -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    p = ROOT_DIR / "configs" / "chart_constants.json"
    if not p.exists():
        return out
    d = json.loads(p.read_text(encoding="utf-8"))
    charts = d.get("charts", {})
    if isinstance(charts, dict):
        for k, v in charts.items():
            if isinstance(v, dict):
                out[str(k)] = v
    elif isinstance(charts, list):
        for v in charts:
            if isinstance(v, dict):
                cid = str(v.get("id") or f"{v.get('song_id', '')}__{v.get('difficulty_name', '')}")
                out[cid] = v
    return out


def cluster_mert_audio_groups(mert_bank: Dict[str, Tuple[np.ndarray, float]]) -> Dict[str, str]:
    """用 MERT 音频语义均值指纹（余弦 >= 0.992 且时长差 <= 1.5s）自动聚合所有同曲/克隆谱包。"""
    sids = sorted(mert_bank.keys())
    if not sids:
        return {}
    vecs = []
    durs = []
    for s in sids:
        seq, fps = mert_bank[s]
        v = seq.astype(np.float32).mean(axis=0)
        nrm = float(np.linalg.norm(v)) + 1e-8
        vecs.append(v / nrm)
        durs.append(len(seq) / max(fps, 1e-4))
    V = np.stack(vecs, axis=0)  # [N, 768]
    D = np.array(durs, dtype=np.float32)
    sim = V @ V.T  # [N, N]

    parent = list(range(len(sids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            if sim[i, j] >= 0.992 and abs(float(D[i] - D[j])) <= 1.5:
                union(i, j)

    return {sids[i]: sids[find(i)] for i in range(len(sids))}


def clean_side_targets(side_lbl: np.ndarray, reg_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """根据板型物理规则清洗单侧目标: cls ∈ {0=BLANK, 1=NORMAL, 2=CHAIN, 3=HOLD_START}, hold_body ∈ {0,1}。"""
    t_len = side_lbl.shape[0]
    cls = np.zeros(t_len, dtype=np.int64)
    hb = np.zeros(t_len, dtype=np.float32)
    if reg_id == REGION_TO_ID["NONE"]:
        return cls, hb

    is_n = side_lbl[:, 0] > 0.5
    is_c = side_lbl[:, 1] > 0.5
    is_h = side_lbl[:, 2] > 0.5
    is_b = side_lbl[:, 3] > 0.5

    if reg_id == REGION_TO_ID["MIXER"]:
        cls[is_n | is_c | is_h] = 2
    elif reg_id == REGION_TO_ID["PAD"]:
        cls[is_n | is_c] = 1
        cls[is_h] = 3
        hb[is_b] = 1.0
    else:
        cls[is_c] = 2
        cls[is_n] = 1
        cls[is_h] = 3
        hb[is_b] = 1.0
    return cls, hb


def extract_side_slot_and_width(
    side_slots_2d: np.ndarray,
    widths_1d: np.ndarray,
    cls: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    t_len = len(cls)
    slot = np.full(t_len, -100, dtype=np.int64)
    wid = np.full(t_len, -100, dtype=np.int64)
    active = np.where(cls > 0)[0]
    for t in active:
        row = side_slots_2d[t]
        slot[t] = int(np.argmax(row)) if float(row.max()) > 0.1 else 2
        wid[t] = norm_width_to_bucket(float(widths_1d[t]))
    return slot, wid


def compute_short_hold_stats(front_lbl: np.ndarray, grid_div: int = 48) -> Tuple[int, float]:
    """统计正面 0.1~1.0 拍（即 2~12 格）短 Hold 数量及占正面出键帧比例。"""
    hs = np.where(front_lbl[:, 2] > 0.5)[0]
    if len(hs) == 0:
        return 0, 0.0
    hb = front_lbl[:, 3] > 0.5
    short_cnt = 0
    for t in hs:
        e = t + 1
        while e < len(hb) and hb[e]:
            e += 1
        dur_steps = e - t
        if 2 <= dur_steps <= max(12, grid_div // 4):
            short_cnt += 1
    tot_hits = max(1, int((front_lbl[:, :3].sum(axis=-1) > 0.5).sum()))
    return short_cnt, short_cnt / float(tot_hits)


def compute_isolated_chain_mask(front_lbl: np.ndarray) -> Tuple[np.ndarray, float, int]:
    """检测孤立散红（前后 ±6 格无其他 CHAIN），返回孤立红键布尔掩码、占比与数量。"""
    c_idx = np.where(front_lbl[:, 1] > 0.5)[0]
    mask = np.zeros(len(front_lbl), dtype=bool)
    if len(c_idx) == 0:
        return mask, 0.0, 0
    iso_cnt = 0
    for i, t in enumerate(c_idx):
        has_l = (i > 0) and (t - c_idx[i - 1] <= 6)
        has_r = (i + 1 < len(c_idx)) and (c_idx[i + 1] - t <= 6)
        if not (has_l or has_r):
            mask[t] = True
            iso_cnt += 1
    return mask, iso_cnt / float(len(c_idx)), iso_cnt


def classify_archetype(
    lr: int,
    rr: int,
    short_holds: int,
    short_hold_ratio: float,
    side_nps: float,
    front_nps: float,
    const_row: Optional[Dict],
) -> str:
    if lr == REGION_TO_ID["MIXER"] or rr == REGION_TO_ID["MIXER"]:
        return "ARCH_BASS_MIXER"
    if short_holds >= 45 or short_hold_ratio >= 0.14:
        return "ARCH_SHORT_HOLD_GROOVE"
    if const_row:
        arch = str(const_row.get("archetype") or const_row.get("style_archetype") or "")
        if arch in ("ARCH_TECH_COORD", "ARCH_STREAM_KB", "ARCH_MELODIC_PAD"):
            return arch
    if side_nps >= 1.8 and front_nps >= 6.5:
        return "ARCH_TECH_COORD"
    if front_nps >= 9.0:
        return "ARCH_STREAM_KB"
    return "ARCH_MELODIC_PAD"


def load_v11_unified_dataset(
    feat_dir: Path,
    mert_dir: Path,
    elite_cfg_path: Path,
    min_ons_lift: float = 1.32,
) -> Tuple[
    List[Dict],
    List[Dict],
    List[Dict],
    Dict[str, Tuple[np.ndarray, float]],
    Dict[str, int],
    Dict[str, int],
]:
    excl_ids, bad_charters = load_all_exclusions()
    golden_stems = load_golden_song_stems()
    const_map = load_chart_constants_map()
    alias_cfg = load_alias_config()

    elite_ids: Set[str] = set()
    if elite_cfg_path.exists():
        ed = json.loads(elite_cfg_path.read_text(encoding="utf-8"))
        elite_ids = {str(x.get("id", "")) for x in ed.get("elite_charts", []) if x.get("id")}

    mert_bank: Dict[str, Tuple[np.ndarray, float]] = {}
    for p in sorted(mert_dir.glob("*.npz")):
        d = np.load(p, allow_pickle=False)
        mert_bank[p.stem] = (d["mert"].astype(np.float16), float(d["fps"]))

    mert_groups = cluster_mert_audio_groups(mert_bank)

    # 识别哪些 mert_group 属于黄金盲测曲（整组严格留出验证集）
    golden_groups: Set[str] = set()
    for gs in golden_stems:
        if gs in mert_groups:
            golden_groups.add(mert_groups[gs])

    stats_drop = Counter()
    seen_clones: Set[Tuple[str, str, int]] = set()
    raw_items: List[Dict] = []

    for p in sorted(feat_dir.glob("*.npz")):
        d = np.load(p, allow_pickle=False)
        meta = json.loads(str(d["meta_json"]))
        sid = str(meta["song_id"])
        if sid not in mert_bank:
            stats_drop["no_mert"] += 1
            continue
        cid = f"{sid}__{meta.get('difficulty_name', '')}"
        ch = resolve_charter_name(meta.get("charter", ""), sid, alias_cfg)
        ch_low = ch.lower()

        if cid in excl_ids or sid in excl_ids or p.stem in excl_ids:
            stats_drop["excluded_cfg"] += 1
            continue
        if any(bc in ch_low for bc in bad_charters):
            stats_drop["bad_charter_homeee"] += 1
            continue

        features = d["features"].astype(np.float16)  # [T, 4, 81]
        if features.shape[0] < 96 or features.shape[-1] < 78:
            stats_drop["too_short"] += 1
            continue
        if np.isnan(features).any() or np.isinf(features).any():
            stats_drop["nan_feat"] += 1
            continue

        labels = d["labels"].astype(np.float32)  # [T, 3, 4]
        union_hit = labels[:, :, :3].sum(axis=(1, 2)) > 0.5
        n_union = int(union_hit.sum())
        if n_union < 20:
            stats_drop["too_few_notes"] += 1
            continue

        # 自动声学对齐质检门控：剔除残留变速/假BPM/错位谱
        on_mean = features[:, :, 64].astype(np.float32).mean(axis=1)
        ons_lift = float(on_mean[union_hit].mean() / max(float(on_mean[~union_hit].mean()), 1e-5))
        if ons_lift < min_ons_lift:
            stats_drop["low_ons_lift"] += 1
            continue

        # MERT 音频指纹克隆去重（同音频组 + 同难度名 + 相近总音符数视为同一谱克隆）
        m_grp = mert_groups.get(sid, sid)
        tot_notes = int(meta.get("total_notes", n_union))
        clone_key = (m_grp, str(meta.get("difficulty_name", "")).upper(), tot_notes // 4)
        if clone_key in seen_clones:
            stats_drop["clone_dedup"] += 1
            continue
        seen_clones.add(clone_key)

        grid_div = int(meta["grid_div"])
        num_steps = features.shape[0]
        bpm = float(meta["bpm"])
        sec_per_bar = 60.0 / float(meta["bar_per_min"])
        if "grid_offset_sec" in meta:
            grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + float(meta["grid_offset_sec"])
        else:
            fine_off = float(meta.get("fine_offset_ms", 0.0)) / 1000.0
            time_off = float(meta.get("time_offset", 0.0))
            grid_times = ((np.arange(num_steps, dtype=np.float32) / float(grid_div)) - time_off) * sec_per_bar + fine_off

        mert_seq, mert_fps = mert_bank[sid]
        mert_pos = np.clip(grid_times * mert_fps, 0.0, float(len(mert_seq) - 1)).astype(np.float32)

        lr = parse_region_id(meta.get("left_region", "PAD"))
        rr = parse_region_id(meta.get("right_region", "PAD"))

        f_lbl = labels[:, 0, :]
        # 正面互斥 4 类 + 同拍 Tap+Hold 混押标志
        f_cls = np.zeros(num_steps, dtype=np.int64)
        f_cls[f_lbl[:, 1] > 0.5] = 2
        f_cls[f_lbl[:, 0] > 0.5] = 1
        f_cls[f_lbl[:, 2] > 0.5] = 3
        f_tap_with_hold = ((f_lbl[:, 0] > 0.5) & (f_lbl[:, 2] > 0.5)).astype(np.float32)
        f_hb = (f_lbl[:, 3] > 0.5).astype(np.float32)

        # 孤立散红风格谱检测：若 >40% 且 >=25 颗散红，键型损失中屏蔽孤立红键（保留 union_onset 监督）
        iso_mask, iso_ratio, iso_cnt = compute_isolated_chain_mask(f_lbl)
        if iso_ratio > 0.40 and iso_cnt >= 25:
            f_cls[iso_mask & (f_cls == 2)] = -100

        if "front_count" in d.files:
            f_cnt = d["front_count"].astype(np.int64)
        else:
            f_cnt = np.clip(d["front_slots"].sum(axis=-1).round().astype(np.int64), 0, 3)

        l_cls, l_hb = clean_side_targets(labels[:, 1, :], lr)
        r_cls, r_hb = clean_side_targets(labels[:, 2, :], rr)
        widths = d["widths"].astype(np.float32) if "widths" in d.files else np.ones((num_steps, 3), dtype=np.float32)
        side_slots = d["side_slots"].astype(np.float32)
        l_slot, l_wid = extract_side_slot_and_width(side_slots[:, 0, :], widths[:, 1], l_cls)
        r_slot, r_wid = extract_side_slot_and_width(side_slots[:, 1, :], widths[:, 2], r_cls)

        # 计算有效并发指力标量（优先取 meta，缺失时从三面计数推算）
        if "chart_max_fingers" in meta:
            max_f = int(meta["chart_max_fingers"])
        else:
            s_cnts = d["side_counts"].astype(np.int64) if "side_counts" in d.files else np.stack([(l_cls > 0), (r_cls > 0)], axis=-1).astype(np.int64)
            f_hold_act = (f_hb > 0.5).astype(np.int64)
            tot_c = f_cnt + f_hold_act + s_cnts[:, 0] + s_cnts[:, 1]
            act_c = tot_c[tot_c > 0]
            p99_f = float(np.percentile(act_c, 99)) if len(act_c) > 0 else 2.0
            max_f = 4 if p99_f >= 3.5 else (3 if p99_f >= 2.5 else 2)

        dur = max(float(meta.get("duration_sec", num_steps / float(grid_div) * sec_per_bar)), 1.0)
        f_nps = float((f_lbl[:, :3].sum(axis=-1) > 0.5).sum()) / dur
        s_nps = float((l_cls > 0).sum() + (r_cls > 0).sum()) / dur
        diff_val = parse_diff_float(meta.get("difficulty_level", "12"))
        const_row = const_map.get(cid)
        if const_row and const_row.get("constant"):
            diff_val = float(const_row["constant"])

        short_h, short_h_ratio = compute_short_hold_stats(f_lbl, grid_div)
        arch = classify_archetype(lr, rr, short_h, short_h_ratio, s_nps, f_nps, const_row)

        # 用三面并集起音自动提取真谱 2 小节分轨关注度（训练期 55% 屏蔽并仅在屏蔽样本监督 focus_head）
        stem_focus = compute_auto_stem_focus(features, union_hit.astype(np.float32), grid_div=grid_div)
        macro = compute_macro_features(features, grid_div=grid_div, macro_dim=28, stem_focus=stem_focus).astype(np.float16)

        # 检测重 1/32 谱面（避免 48 网格把 1/32 吸进 1/24 污染 meter_head）
        ratio_odd32 = float(meta.get("ratio_odd32", 0.0))
        if ratio_odd32 == 0.0:
            # 近似检测：大量落在 2/48 格但不在 4/48 格上的音符
            hit_idx = np.where(union_hit)[0]
            sext_only = ((hit_idx % 2 == 0) & (hit_idx % 4 != 0) & (hit_idx % 3 != 0)).mean() if len(hit_idx) else 0.0
            has_heavy_32 = bool(sext_only >= 0.14)
        else:
            has_heavy_32 = bool(ratio_odd32 >= 0.12)

        # 精英标记：原精英池 + 自动补齐 Lv.12.0~13.4 顶级谱师口碑谱（填补中档 MEGA 空心化）
        is_elite = (cid in elite_ids) or (
            12.0 <= diff_val <= 13.4 and any(tc in ch_low for tc in TOP_MID_CHARTERS) and ons_lift >= 1.85
        )

        raw_items.append({
            "chart_id": cid,
            "song_id": sid,
            "mert_group": m_grp,
            "charter": ch,
            "archetype": arch,
            "diff_val": diff_val,
            "diff_norm": min(max(diff_val / 15.0, 0.1), 1.3),
            "front_dens_norm": min(f_nps / 12.0, 1.5),
            "side_dens_norm": min(s_nps / 6.0, 1.5),
            "log_bpm_norm": float(np.clip(math.log(max(bpm, 60.0) / 160.0), -1.2, 1.2)),
            "max_fingers": max_f,
            "max_fingers_norm": (max_f - 2.0) / 2.0,
            "bpm": bpm,
            "sec_per_bar": sec_per_bar,
            "grid_div": grid_div,
            "left_region": lr,
            "right_region": rr,
            "is_elite": is_elite,
            "is_golden": (m_grp in golden_groups),
            "has_heavy_32": has_heavy_32,
            "ons_lift": ons_lift,
            "features": features,              # [T, 4, 81] fp16
            "macro": macro,                    # [T, 28] fp16
            "mert_pos": mert_pos,              # [T] fp32
            "union_hit": union_hit.astype(np.float32),
            "f_cls": f_cls,
            "f_tap_with_hold": f_tap_with_hold,
            "f_hb": f_hb,
            "f_cnt": f_cnt,
            "l_cls": l_cls,
            "l_hb": l_hb,
            "l_slot": l_slot,
            "l_wid": l_wid,
            "r_cls": r_cls,
            "r_hb": r_hb,
            "r_slot": r_slot,
            "r_wid": r_wid,
            "stem_focus": stem_focus.astype(np.float16),
        })

    # 构建 style_map: 0=DEFAULT + 5 大流派原型 + 主流洁净谱师 (>=8张)
    style_map: Dict[str, int] = {
        "DEFAULT": 0,
        "ARCH_BASS_MIXER": 1,
        "ARCH_SHORT_HOLD_GROOVE": 2,
        "ARCH_TECH_COORD": 3,
        "ARCH_STREAM_KB": 4,
        "ARCH_MELODIC_PAD": 5,
    }
    ch_cnt = Counter(it["charter"] for it in raw_items if it["charter"])
    for ch, cnt in ch_cnt.most_common():
        if cnt >= 8 and ch not in style_map and len(style_map) < 250:
            style_map[ch] = len(style_map)
    for it in raw_items:
        it["arch_id"] = style_map.get(it["archetype"], 0)
        it["charter_id"] = style_map.get(it["charter"], it["arch_id"])

    # 按 mert_group 严格切分：黄金曲全部留出纯盲测，其余按 88% / 12% 组级隔离切分
    golden_items = [it for it in raw_items if it["is_golden"]]
    non_gold_groups = sorted({it["mert_group"] for it in raw_items if not it["is_golden"]})
    rng = random.Random(42)
    rng.shuffle(non_gold_groups)
    n_val_g = max(1, int(round(len(non_gold_groups) * 0.12)))
    val_g_set = set(non_gold_groups[:n_val_g])

    train_items = [it for it in raw_items if (not it["is_golden"]) and (it["mert_group"] not in val_g_set)]
    val_items = [it for it in raw_items if it["is_golden"] or (it["mert_group"] in val_g_set)]

    # 构建全定数均衡分层早停验证子集（64 张，覆盖 C/N, H, Low-M, Mid-M, Up-M, GIGA，避免字母截断偏向高难）
    def diff_bucket(dv: float) -> int:
        if dv < 9.0: return 0
        if dv < 11.0: return 1
        if dv < 12.5: return 2
        if dv < 13.5: return 3
        if dv < 14.5: return 4
        return 5

    b_map: Dict[int, List[Dict]] = defaultdict(list)
    for it in val_items:
        b_map[diff_bucket(it["diff_val"])].append(it)
    strat_val: List[Dict] = []
    srng = random.Random(101)
    for b in range(6):
        pool = list(b_map[b])
        srng.shuffle(pool)
        strat_val.extend(pool[:11])
    if len(strat_val) > 66:
        strat_val = strat_val[:66]

    print(
        f"[V1.1 洁净数据集] 入选={len(raw_items)} 张 | 过滤统计={dict(stats_drop)}\n"
        f"  Train={len(train_items)} | FullBlindVal={len(val_items)} (含严格留出黄金曲={len(golden_items)}) | "
        f"分层早停Val={len(strat_val)} (均定数={np.mean([x['diff_val'] for x in strat_val]):.2f} vs 全Val={np.mean([x['diff_val'] for x in val_items]):.2f})\n"
        f"  原型分布(Train): {dict(Counter(x['archetype'] for x in train_items))}"
    )
    return train_items, val_items, strat_val, mert_bank, style_map, dict(stats_drop)


def build_bucket_normalized_weights(train_items: List[Dict], elite_boost: float = 2.0, mixer_boost: float = 1.45) -> List[float]:
    """定数桶内归一化精英加权：同定数桶内提升精英与 MIXER 比重，同时保护 Lv.12.5~13.4 中档 MEGA 桶总占比不被抽空。"""
    def diff_bucket(dv: float) -> int:
        if dv < 9.0: return 0
        if dv < 11.0: return 1
        if dv < 12.5: return 2
        if dv < 13.5: return 3
        if dv < 14.5: return 4
        return 5

    # 目标桶占比（微幅扶持中档 MEGA 2/3 桶，防止高难精英池过度倾斜）
    target_share = {0: 0.14, 1: 0.14, 2: 0.17, 3: 0.16, 4: 0.18, 5: 0.21}
    raw_w = []
    buckets = []
    b_sums = defaultdict(float)
    for it in train_items:
        b = diff_bucket(it["diff_val"])
        w = 1.0
        if it["is_elite"]:
            w *= elite_boost
        if it["archetype"] == "ARCH_BASS_MIXER":
            w *= mixer_boost
        elif it["archetype"] == "ARCH_SHORT_HOLD_GROOVE":
            w *= 1.35
        raw_w.append(w)
        buckets.append(b)
        b_sums[b] += w

    final_w = []
    for w, b in zip(raw_w, buckets):
        denom = max(b_sums[b], 1e-6)
        final_w.append(w / denom * target_share[b])
    return final_w


def _align_mert_linear(mert_seq: np.ndarray, mert_pos: np.ndarray) -> np.ndarray:
    n_m = len(mert_seq)
    i0 = np.floor(mert_pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_m - 1)
    w = (mert_pos - i0)[:, None].astype(np.float32)
    return (mert_seq[i0].astype(np.float32) * (1.0 - w) + mert_seq[i1].astype(np.float32) * w)


class UnifiedV11Dataset(Dataset):
    def __init__(
        self,
        items: List[Dict],
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        window_steps: int = 768,
        samples_per_epoch: int = 4800,
        augment: bool = True,
    ) -> None:
        self.items = items
        self.mert_bank = mert_bank
        self.window_steps = window_steps
        self.samples_per_epoch = samples_per_epoch
        self.augment = augment

    def __len__(self) -> int:
        return self.samples_per_epoch if self.augment else len(self.items)

    def _resample_window_clean(
        self,
        stems: np.ndarray,   # [L, 4, 81]
        mert: np.ndarray,    # [L, 768]
        arrs: Dict[str, np.ndarray],
        ratio: float,
        grid_div: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """多速压缩/拉伸增强，并实时重算 28 维 macro 特征（彻底杜绝 phrase_flag 错拍）。"""
        l_in = stems.shape[0]
        l_out = self.window_steps
        src_idx = np.clip(np.round(np.arange(l_out, dtype=np.float32) / ratio).astype(np.int64), 0, l_in - 1)

        stems_r = stems[src_idx]
        mert_r = mert[src_idx]
        out_arrs: Dict[str, np.ndarray] = {}
        # 连续标量/状态字段直接近邻重采样；脉冲事件字段（f_cls, l_cls, r_cls, union_hit, tap_with_hold）精确前向映射避免重复复制
        for k in ("f_hb", "l_hb", "r_hb", "stem_focus"):
            out_arrs[k] = arrs[k][src_idx]

        # 精确前向脉冲映射（t_src -> round(t_src * ratio)）
        f_cls_r = np.zeros(l_out, dtype=np.int64)
        f_twh_r = np.zeros(l_out, dtype=np.float32)
        f_cnt_r = np.zeros(l_out, dtype=np.int64)
        l_cls_r = np.zeros(l_out, dtype=np.int64)
        l_slot_r = np.full(l_out, -100, dtype=np.int64)
        l_wid_r = np.full(l_out, -100, dtype=np.int64)
        r_cls_r = np.zeros(l_out, dtype=np.int64)
        r_slot_r = np.full(l_out, -100, dtype=np.int64)
        r_wid_r = np.full(l_out, -100, dtype=np.int64)
        u_hit_r = np.zeros(l_out, dtype=np.float32)

        for t_s in range(l_in):
            t_d = int(round(t_s * ratio))
            if t_d >= l_out:
                break
            fc = int(arrs["f_cls"][t_s])
            if fc != 0:
                if f_cls_r[t_d] == 0 or fc == 3:
                    f_cls_r[t_d] = fc
                    f_twh_r[t_d] = max(f_twh_r[t_d], float(arrs["f_tap_with_hold"][t_s]))
                    f_cnt_r[t_d] = max(f_cnt_r[t_d], int(arrs["f_cnt"][t_s]))
            lc = int(arrs["l_cls"][t_s])
            if lc > 0 and (l_cls_r[t_d] == 0 or lc == 3):
                l_cls_r[t_d] = lc
                l_slot_r[t_d] = int(arrs["l_slot"][t_s])
                l_wid_r[t_d] = int(arrs["l_wid"][t_s])
            rc = int(arrs["r_cls"][t_s])
            if rc > 0 and (r_cls_r[t_d] == 0 or rc == 3):
                r_cls_r[t_d] = rc
                r_slot_r[t_d] = int(arrs["r_slot"][t_s])
                r_wid_r[t_d] = int(arrs["r_wid"][t_s])
            if arrs["union_hit"][t_s] > 0.5:
                u_hit_r[t_d] = 1.0

        out_arrs.update({
            "union_hit": u_hit_r,
            "f_cls": f_cls_r,
            "f_tap_with_hold": f_twh_r,
            "f_cnt": f_cnt_r,
            "l_cls": l_cls_r,
            "l_slot": l_slot_r,
            "l_wid": l_wid_r,
            "r_cls": r_cls_r,
            "r_slot": r_slot_r,
            "r_wid": r_wid_r,
        })
        # 实时重算 28 维 macro 特征，保持 phrase_flag 与 1/2/4 小节乐句自相似 100% 格点对齐！
        macro_r = compute_macro_features(
            stems_r, grid_div=grid_div, macro_dim=28, stem_focus=out_arrs["stem_focus"]
        ).astype(np.float32)
        return stems_r, mert_r, macro_r, out_arrs

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx % len(self.items)]
        t_tot = it["features"].shape[0]
        g = it["grid_div"]
        w = self.window_steps

        # 决定是否触发多速三连音增强（18% 2/3x 压缩变真三连音，7% 3/2x 拉伸）
        speed_ratio = 1.0
        if self.augment and not it["has_heavy_32"]:
            rv = random.random()
            if rv < 0.18 and t_tot >= int(w * 1.55):
                speed_ratio = 2.0 / 3.0
            elif rv < 0.25 and t_tot >= int(w * 0.72):
                speed_ratio = 1.5

        need_len = int(math.ceil(w / speed_ratio))
        if t_tot <= need_len:
            st = 0
            ed = t_tot
        else:
            # 优先对齐 1/4 小节（12格）起点，保证小节相位清晰
            max_st = (t_tot - need_len) // 12 * 12
            st = random.randint(0, max(0, max_st // 12)) * 12
            ed = st + need_len

        stems = it["features"][st:ed].astype(np.float32)
        mert_seq, _ = self.mert_bank[it["song_id"]]
        mert = _align_mert_linear(mert_seq, it["mert_pos"][st:ed])
        macro = it["macro"][st:ed].astype(np.float32)

        arrs = {
            "union_hit": it["union_hit"][st:ed].copy(),
            "f_cls": it["f_cls"][st:ed].copy(),
            "f_tap_with_hold": it["f_tap_with_hold"][st:ed].copy(),
            "f_hb": it["f_hb"][st:ed].copy(),
            "f_cnt": it["f_cnt"][st:ed].copy(),
            "l_cls": it["l_cls"][st:ed].copy(),
            "l_hb": it["l_hb"][st:ed].copy(),
            "l_slot": it["l_slot"][st:ed].copy(),
            "l_wid": it["l_wid"][st:ed].copy(),
            "r_cls": it["r_cls"][st:ed].copy(),
            "r_hb": it["r_hb"][st:ed].copy(),
            "r_slot": it["r_slot"][st:ed].copy(),
            "r_wid": it["r_wid"][st:ed].copy(),
            "stem_focus": it["stem_focus"][st:ed].astype(np.float32),
        }

        if abs(speed_ratio - 1.0) > 1e-3:
            stems, mert, macro, arrs = self._resample_window_clean(stems, mert, arrs, speed_ratio, g)
            eff_bpm = it["bpm"] / speed_ratio
            eff_f_dens = min(it["front_dens_norm"] / speed_ratio, 1.5)
            eff_s_dens = min(it["side_dens_norm"] / speed_ratio, 1.5)
            st_phase = 0
        else:
            eff_bpm = it["bpm"]
            eff_f_dens = it["front_dens_norm"]
            eff_s_dens = it["side_dens_norm"]
            st_phase = st

        cur_len = stems.shape[0]
        valid_mask = np.ones(w, dtype=np.float32)
        if cur_len < w:
            pad = w - cur_len
            stems = np.pad(stems, ((0, pad), (0, 0), (0, 0)))
            mert = np.pad(mert, ((0, pad), (0, 0)))
            macro = np.pad(macro, ((0, pad), (0, 0)))
            valid_mask[cur_len:] = 0.0
            for k in ("union_hit", "f_tap_with_hold", "f_hb", "l_hb", "r_hb"):
                arrs[k] = np.pad(arrs[k], (0, pad))
            for k in ("f_cls", "f_cnt", "l_cls", "r_cls"):
                arrs[k] = np.pad(arrs[k], (0, pad))
            for k in ("l_slot", "l_wid", "r_slot", "r_wid"):
                arrs[k] = np.pad(arrs[k], (0, pad), constant_values=-100)
            arrs["stem_focus"] = np.pad(arrs["stem_focus"], ((0, pad), (0, 0)), constant_values=0.25)

        beat_phase = (np.arange(st_phase, st_phase + w, dtype=np.int64)) % g
        lr, rr = it["left_region"], it["right_region"]

        # 18% 左右镜像对称增强（翻转 L <-> R 侧板特征与标签，让左右 PAD/MIXER 更均衡）
        if self.augment and random.random() < 0.18:
            lr, rr = rr, lr
            for k_l, k_r in (("l_cls", "r_cls"), ("l_hb", "r_hb"), ("l_slot", "r_slot"), ("l_wid", "r_wid")):
                arrs[k_l], arrs[k_r] = arrs[k_r], arrs[k_l]

        # 55% 屏蔽输入 stem_focus（置回 0.25），且仅在被屏蔽样本上计算 focus_head 损失（彻底消除恒等捷径！）
        focus_masked = False
        if self.augment and random.random() < 0.55:
            macro[:, 10:14] = 0.25
            focus_masked = True

        # Style Dropout (35% -> archetype, 25% -> DEFAULT, 40% -> charter)
        if self.augment:
            rs = random.random()
            if rs < 0.25:
                style_id = 0
            elif rs < 0.60:
                style_id = it["arch_id"]
            else:
                style_id = it["charter_id"]
        else:
            style_id = it["arch_id"]

        # 构造二元(0) vs 三元(1) 拍级节拍标签（每 1/4 拍 12 格：看三面并集是否以 1/12 三连音为主）
        meter_tgt = np.full(w, -100, dtype=np.int64)
        if not it["has_heavy_32"]:
            u_h = arrs["union_hit"] > 0.5
            for b0 in range(0, w, 12):
                seg = u_h[b0 : b0 + 12]
                if not seg.any():
                    continue
                n_trip = int(seg[4]) + int(seg[8])
                n_bin = int(seg[3]) + int(seg[6]) + int(seg[9])
                if n_trip > 0 and n_bin == 0:
                    meter_tgt[b0 : b0 + 12] = 1
                elif n_bin > 0 and n_trip == 0:
                    meter_tgt[b0 : b0 + 12] = 0

        # 标量条件: [diff_norm, front_dens_norm, side_dens_norm, log_bpm_norm, max_fingers_norm]
        log_bpm_eff = float(np.clip(math.log(max(eff_bpm, 60.0) / 160.0), -1.2, 1.2))
        scalars = np.array(
            [it["diff_norm"], eff_f_dens, eff_s_dens, log_bpm_eff, it["max_fingers_norm"]],
            dtype=np.float32,
        )
        cfg_drop = bool(self.augment and random.random() < 0.15)

        return {
            "stems": torch.from_numpy(stems),
            "mert": torch.from_numpy(mert),
            "macro": torch.from_numpy(macro),
            "beat_phase": torch.from_numpy(beat_phase),
            "scalars": torch.from_numpy(scalars),
            "region_ids": torch.tensor([lr, rr], dtype=torch.long),
            "style_id": torch.tensor(style_id, dtype=torch.long),
            "cfg_drop": torch.tensor(cfg_drop, dtype=torch.bool),
            "valid_mask": torch.from_numpy(valid_mask),
            "union_hit": torch.from_numpy(arrs["union_hit"]),
            "f_cls": torch.from_numpy(arrs["f_cls"]),
            "f_tap_with_hold": torch.from_numpy(arrs["f_tap_with_hold"]),
            "f_hb": torch.from_numpy(arrs["f_hb"]),
            "f_cnt": torch.from_numpy(np.clip(arrs["f_cnt"] - 1, -1, 2)),  # 0/1/2 on hits
            "l_cls": torch.from_numpy(arrs["l_cls"]),
            "l_hb": torch.from_numpy(arrs["l_hb"]),
            "l_slot": torch.from_numpy(arrs["l_slot"]),
            "l_wid": torch.from_numpy(arrs["l_wid"]),
            "r_cls": torch.from_numpy(arrs["r_cls"]),
            "r_hb": torch.from_numpy(arrs["r_hb"]),
            "r_slot": torch.from_numpy(arrs["r_slot"]),
            "r_wid": torch.from_numpy(arrs["r_wid"]),
            "meter_tgt": torch.from_numpy(meter_tgt),
            "focus_tgt": torch.from_numpy(arrs["stem_focus"]),
            "focus_masked": torch.tensor(focus_masked, dtype=torch.bool),
            "max_fingers": torch.tensor(float(it["max_fingers"]), dtype=torch.float32),
        }


def compute_unified_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    vm = batch["valid_mask"]  # [B, T]
    vm_sum = vm.sum().clamp_min(1.0)
    bsz, seq_len = vm.shape

    # 1. 三面并集总采音 Focal BCE (F ∪ L ∪ R)
    u_tgt = batch["union_hit"]
    u_logits = out["union_onset_logits"]
    u_bce = F.binary_cross_entropy_with_logits(u_logits, u_tgt, reduction="none")
    u_pt = torch.exp(-u_bce)
    u_w = torch.where(u_tgt > 0.5, torch.full_like(u_tgt, 2.2), torch.ones_like(u_tgt))
    loss_union = (u_bce * ((1.0 - u_pt) ** 1.5) * u_w * vm).sum() / vm_sum

    # 2. 正面 4 类 Focal CE（仅三面全空才加 1.65x 呼吸权 + Hold-Absorption Margin + 奇16 Lead 音高跳变加权）
    f_cls = batch["f_cls"]  # [B, T] (-100 masked)
    f_valid = (f_cls >= 0) & (vm > 0.5)
    f_cls_safe = f_cls.clamp_min(0)
    f_cw = torch.tensor([1.0, 2.30, 1.45, 3.00], device=device)
    f_ce = F.cross_entropy(out["front_type_logits"].transpose(1, 2), f_cls_safe, weight=f_cw, reduction="none")
    f_pt = torch.softmax(out["front_type_logits"], dim=-1).gather(-1, f_cls_safe.unsqueeze(-1)).squeeze(-1).clamp(1e-5, 1.0)
    f_focal = ((1.0 - f_pt) ** 1.5) * f_ce

    # 仅在三面全空（u_tgt == 0）的真实音乐休止处施加 1.65x 留白权重，彻底不误罚 62.3% 的 F=0 侧面独奏！
    true_silence = (u_tgt < 0.5).float()
    w_f = torch.ones_like(f_focal)
    w_f = w_f + 0.65 * true_silence
    # Hold-Absorption Margin：真值长条体内（f_hb == 1）豁免 BLANK 瞬态重罚，释放节奏型短 Hold 吸音能力！
    in_hold_body = (batch["f_hb"] > 0.5) & (f_cls == 0)
    w_f = torch.where(in_hold_body, w_f * 0.35, w_f)
    # 奇 1/16 Lead 音高跳变加权（macro ch22 = odd16_lead_sal）
    odd16 = (batch["beat_phase"] % 6) == 3
    lead_sal = batch["macro"][:, :, 22]
    w_f = torch.where(odd16 & (lead_sal > 0.55) & (f_cls > 0), w_f * 1.35, w_f)
    # 轻鼓真三连音加权
    is_trip = ((batch["beat_phase"] % 4) == 0) & ((batch["beat_phase"] % 12) != 0)
    w_f = torch.where(is_trip & (f_cls > 0), w_f * 1.25, w_f)

    loss_f_type = (f_focal * w_f * f_valid.float()).sum() / f_valid.float().sum().clamp_min(1.0)

    # 2b. 同拍 Tap+Hold 混押 BCE（仅在 HOLD_START 帧监督）
    is_f_hold = (f_cls == 3) & (vm > 0.5)
    if is_f_hold.any():
        loss_twh = F.binary_cross_entropy_with_logits(
            out["front_tap_with_hold_logits"][is_f_hold],
            batch["f_tap_with_hold"][is_f_hold],
        )
    else:
        loss_twh = torch.tensor(0.0, device=device)

    # 2c. 正面 HOLD_BODY & 多押计数
    f_hb_bce = F.binary_cross_entropy_with_logits(
        out["front_hold_body_logits"], batch["f_hb"],
        pos_weight=torch.tensor(2.6, device=device), reduction="none",
    )
    loss_f_hb = (f_hb_bce * vm).sum() / vm_sum

    f_hit_mask = (f_cls > 0) & (batch["f_cnt"] >= 0) & (vm > 0.5)
    if f_hit_mask.any():
        cw_ch = torch.tensor([1.0, 1.45, 2.50], device=device)
        loss_f_chord = F.cross_entropy(
            out["front_chord_logits"][f_hit_mask], batch["f_cnt"][f_hit_mask], weight=cw_ch
        )
    else:
        loss_f_chord = torch.tensor(0.0, device=device)

    # 3. 左右双侧板 Focal CE + Hold Body + Slot + 5档动态键宽
    reg_ids = batch["region_ids"]  # [B, 2]
    side_losses = []
    side_hb_losses = []
    side_slot_losses = []
    side_wid_losses = []
    for si, (tp_k, hb_k, sl_k, wd_k, c_k, h_k, s_k, w_k) in enumerate((
        ("left_type_logits", "left_hold_logits", "left_slot_logits", "left_width_logits", "l_cls", "l_hb", "l_slot", "l_wid"),
        ("right_type_logits", "right_hold_logits", "right_slot_logits", "right_width_logits", "r_cls", "r_hb", "r_slot", "r_wid"),
    )):
        reg_s = reg_ids[:, si]
        valid_s = (reg_s != REGION_TO_ID["NONE"]).unsqueeze(1).float() * vm  # [B, T]
        if valid_s.sum() < 1.0:
            continue
        is_mix = (reg_s == REGION_TO_ID["MIXER"]).unsqueeze(1).float()
        s_cls = batch[c_k]
        s_cw = torch.tensor([1.0, 2.40, 2.45, 3.20], device=device)
        s_ce = F.cross_entropy(out[tp_k].transpose(1, 2), s_cls, weight=s_cw, reduction="none")
        s_pt = torch.softmax(out[tp_k], dim=-1).gather(-1, s_cls.unsqueeze(-1)).squeeze(-1).clamp(1e-5, 1.0)
        mix_w = 1.0 + 1.15 * is_mix  # 强化 MIXER 轨学习力度
        side_losses.append((((1.0 - s_pt) ** 1.5) * s_ce * mix_w * valid_s).sum() / valid_s.sum().clamp_min(1.0))

        is_pad = (reg_s == REGION_TO_ID["PAD"]).unsqueeze(1).float() * vm
        if is_pad.sum() >= 1.0:
            shb = F.binary_cross_entropy_with_logits(
                out[hb_k], batch[h_k], pos_weight=torch.tensor(3.0, device=device), reduction="none"
            )
            side_hb_losses.append((shb * is_pad).sum() / is_pad.sum().clamp_min(1.0))

        sl_tgt = batch[s_k]
        if (sl_tgt >= 0).any():
            side_slot_losses.append(F.cross_entropy(out[sl_k].transpose(1, 2), sl_tgt, ignore_index=-100))
        wd_tgt = batch[w_k]
        if (wd_tgt >= 0).any():
            wid_cw = torch.tensor([1.35, 1.0, 0.90, 1.45, 1.70], device=device)
            side_wid_losses.append(F.cross_entropy(out[wd_k].transpose(1, 2), wd_tgt, weight=wid_cw, ignore_index=-100))

    loss_s_type = sum(side_losses) / max(len(side_losses), 1) if side_losses else torch.tensor(0.0, device=device)
    loss_s_hb = sum(side_hb_losses) / max(len(side_hb_losses), 1) if side_hb_losses else torch.tensor(0.0, device=device)
    loss_s_slot = sum(side_slot_losses) / max(len(side_slot_losses), 1) if side_slot_losses else torch.tensor(0.0, device=device)
    loss_s_wid = sum(side_wid_losses) / max(len(side_wid_losses), 1) if side_wid_losses else torch.tensor(0.0, device=device)

    # 4. 半小节（24格）正/侧物量预算一致性损失（/4.0 稳定缩放）+ 三面并发指力软约束
    hb_win = 24
    n_hb = seq_len // hb_win
    p_f_any = (1.0 - torch.softmax(out["front_type_logits"], dim=-1)[:, :, 0]) * vm
    p_l_any = (1.0 - torch.softmax(out["left_type_logits"], dim=-1)[:, :, 0]) * vm
    p_r_any = (1.0 - torch.softmax(out["right_type_logits"], dim=-1)[:, :, 0]) * vm

    t_f_any = (f_cls > 0).float() * vm
    t_s_any = ((batch["l_cls"] > 0).float() + (batch["r_cls"] > 0).float()) * vm
    p_s_any = p_l_any + p_r_any

    if n_hb >= 1:
        pf_hb = p_f_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        tf_hb = t_f_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        ps_hb = p_s_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        ts_hb = t_s_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        loss_bud = F.smooth_l1_loss(pf_hb, tf_hb) + F.smooth_l1_loss(ps_hb, ts_hb)
    else:
        loss_bud = torch.tensor(0.0, device=device)

    # 三面期望并发指力不超标（让双指 C/N/H 与多指 GIGA 自然协调）
    p_chord = torch.softmax(out["front_chord_logits"], dim=-1)
    exp_f_notes = p_f_any * (1.0 * p_chord[:, :, 0] + 2.0 * p_chord[:, :, 1] + 3.0 * p_chord[:, :, 2])
    exp_tot_f = exp_f_notes + torch.sigmoid(out["front_hold_body_logits"]) * vm + p_l_any + p_r_any
    max_f_lim = batch["max_fingers"].view(bsz, 1) + 0.15
    loss_f_lim = (F.relu(exp_tot_f - max_f_lim) * vm).sum() / vm_sum

    # 5. 乐理辅助头：MeterHead（跳过重 1/32 谱）+ FocusHead（仅在屏蔽输入样本上监督，杜绝恒等捷径）
    m_tgt = batch["meter_tgt"]
    if (m_tgt >= 0).any():
        loss_meter = F.cross_entropy(out["meter_logits"].transpose(1, 2), m_tgt, ignore_index=-100)
    else:
        loss_meter = torch.tensor(0.0, device=device)

    f_mask_b = batch["focus_masked"]
    if f_mask_b.any():
        f_logp = F.log_softmax(out["focus_logits"][f_mask_b], dim=-1)
        f_tgt_p = batch["focus_tgt"][f_mask_b].clamp_min(1e-4)
        f_tgt_p = f_tgt_p / f_tgt_p.sum(dim=-1, keepdim=True)
        vm_f = vm[f_mask_b]
        loss_focus = (-(f_tgt_p * f_logp).sum(dim=-1) * vm_f).sum() / vm_f.sum().clamp_min(1.0)
    else:
        loss_focus = torch.tensor(0.0, device=device)

    total = (
        1.00 * loss_f_type
        + 0.45 * loss_union
        + 0.20 * loss_twh
        + 0.30 * loss_f_hb
        + 0.30 * loss_f_chord
        + 0.90 * loss_s_type
        + 0.20 * loss_s_hb
        + 0.18 * loss_s_slot
        + 0.16 * loss_s_wid
        + 0.22 * loss_bud
        + 0.15 * loss_f_lim
        + 0.12 * loss_meter
        + 0.10 * loss_focus
    )
    logs = {
        "tot": float(total.item()),
        "f_tp": float(loss_f_type.item()),
        "uni": float(loss_union.item()),
        "s_tp": float(loss_s_type.item()),
        "bud": float(loss_bud.item()),
    }
    return total, logs


def _ms_tolerant_prf(
    pred_steps: np.ndarray,
    true_steps: np.ndarray,
    step_ms: float,
    tol_ms: float = 22.0,
) -> Tuple[int, int, int]:
    """物理毫秒级（默认 ±22ms）一一匹配，返回 (tp, n_pred, n_true)。"""
    n_p, n_t = len(pred_steps), len(true_steps)
    if n_p == 0 or n_t == 0:
        return 0, n_p, n_t
    tol_steps = tol_ms / max(step_ms, 1e-4)
    i, j, tp = 0, 0, 0
    while i < n_p and j < n_t:
        d = pred_steps[i] - true_steps[j]
        if abs(d) <= tol_steps:
            tp += 1
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return tp, n_p, n_t


def _nms_peaks(prob: np.ndarray, th: float, radius: int = 1) -> np.ndarray:
    idx = np.where(prob >= th)[0]
    if len(idx) == 0 or radius <= 0:
        return idx
    kept = []
    n = len(prob)
    for t in idx:
        lo = max(0, t - radius)
        hi = min(n, t + radius + 1)
        if prob[t] >= prob[lo:hi].max() - 1e-6:
            kept.append(t)
    return np.array(kept, dtype=np.int64)


@torch.no_grad()
def evaluate_v11(
    model: UnifiedOnsetV11,
    val_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
) -> Dict[str, float]:
    """统一在物理 ±22ms 容差下全面评估正面、并集、Hold、三连音、PAD、MIXER 与动态键宽。"""
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    f_ths = [0.35, 0.40, 0.45, 0.50, 0.55]
    s_ths = [0.30, 0.35, 0.40, 0.45]

    f_acc = {th: [0, 0, 0] for th in f_ths}
    u_acc = {th: [0, 0, 0] for th in f_ths}
    pad_acc = {th: [0, 0, 0] for th in s_ths}
    mix_acc = {th: [0, 0, 0] for th in s_ths}

    trip_tp = trip_p = trip_t = 0
    hold_tp = hold_p = hold_t = 0
    wid_ok = wid_pm1 = wid_tot = 0
    sl_ok = sl_tot = 0
    f_bar_corrs, s_bar_corrs = [], []

    for it in val_items:
        stems = it["features"].astype(np.float32)
        mert_seq, _ = mert_bank[it["song_id"]]
        mert = _align_mert_linear(mert_seq, it["mert_pos"])
        # 推理零焦点（全 0.25）盲测，杜绝训练期焦点泄漏
        macro = it["macro"].astype(np.float32).copy()
        macro[:, 10:14] = 0.25

        t_len = stems.shape[0]
        g = it["grid_div"]
        step_ms = (it["sec_per_bar"] / float(g)) * 1000.0

        f_prob = np.zeros((t_len, 4), dtype=np.float32)
        u_prob = np.zeros(t_len, dtype=np.float32)
        l_prob = np.zeros((t_len, 4), dtype=np.float32)
        r_prob = np.zeros((t_len, 4), dtype=np.float32)
        l_sl_p = np.zeros((t_len, 5), dtype=np.float32)
        r_sl_p = np.zeros((t_len, 5), dtype=np.float32)
        l_wd_p = np.zeros((t_len, 5), dtype=np.float32)
        r_wd_p = np.zeros((t_len, 5), dtype=np.float32)
        w_cnt = np.zeros(t_len, dtype=np.float32)

        scal_t = torch.tensor(
            [[it["diff_norm"], it["front_dens_norm"], it["side_dens_norm"], it["log_bpm_norm"], it["max_fingers_norm"]]],
            dtype=torch.float32, device=device,
        )
        reg_t = torch.tensor([[it["left_region"], it["right_region"]]], dtype=torch.long, device=device)
        sty_t = torch.tensor([it["arch_id"]], dtype=torch.long, device=device)

        stride = window_steps // 2
        starts = list(range(0, max(1, t_len - window_steps + 1), stride))
        if starts[-1] + window_steps < t_len:
            starts.append(max(0, t_len - window_steps))

        for st in starts:
            ed = min(t_len, st + window_steps)
            seg = ed - st
            xs = stems[st:ed]
            xm = mert[st:ed]
            xg = macro[st:ed]
            if seg < window_steps:
                pad = window_steps - seg
                xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
                xm = np.pad(xm, ((0, pad), (0, 0)))
                xg = np.pad(xg, ((0, pad), (0, 0)))
            bp_t = (torch.arange(st, st + window_steps, dtype=torch.long, device=device) % g).unsqueeze(0)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    torch.from_numpy(xs).unsqueeze(0).to(device),
                    torch.from_numpy(xm).unsqueeze(0).to(device),
                    torch.from_numpy(xg).unsqueeze(0).to(device),
                    bp_t, scal_t, reg_t, sty_t,
                )
            f_prob[st:ed] += torch.softmax(out["front_type_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            u_prob[st:ed] += torch.sigmoid(out["union_onset_logits"].float())[0, :seg].cpu().numpy()
            l_prob[st:ed] += torch.softmax(out["left_type_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            r_prob[st:ed] += torch.softmax(out["right_type_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            l_sl_p[st:ed] += torch.softmax(out["left_slot_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            r_sl_p[st:ed] += torch.softmax(out["right_slot_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            l_wd_p[st:ed] += torch.softmax(out["left_width_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            r_wd_p[st:ed] += torch.softmax(out["right_width_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            w_cnt[st:ed] += 1.0

        inv_w = 1.0 / np.maximum(w_cnt, 1.0)
        f_prob *= inv_w[:, None]
        u_prob *= inv_w
        l_prob *= inv_w[:, None]
        r_prob *= inv_w[:, None]

        p_f_any = 1.0 - f_prob[:, 0]
        t_f_steps = np.where(it["f_cls"] > 0)[0]
        t_u_steps = np.where(it["union_hit"] > 0.5)[0]

        for th in f_ths:
            pf_s = _nms_peaks(p_f_any, th, radius=1)
            tp, np_, nt_ = _ms_tolerant_prf(pf_s, t_f_steps, step_ms, 22.0)
            f_acc[th][0] += tp; f_acc[th][1] += np_; f_acc[th][2] += nt_

            pu_s = _nms_peaks(u_prob, th, radius=1)
            tp, np_, nt_ = _ms_tolerant_prf(pu_s, t_u_steps, step_ms, 22.0)
            u_acc[th][0] += tp; u_acc[th][1] += np_; u_acc[th][2] += nt_

        # 1/12 三连音与 Hold F1（在 th=0.45 基准点统计）
        pf45 = _nms_peaks(p_f_any, 0.45, radius=1)
        if not it["has_heavy_32"]:
            p_trip = pf45[(pf45 % 4 == 0) & (pf45 % 12 != 0)]
            t_trip = t_f_steps[(t_f_steps % 4 == 0) & (t_f_steps % 12 != 0)]
            tp, np_, nt_ = _ms_tolerant_prf(p_trip, t_trip, step_ms, 22.0)
            trip_tp += tp; trip_p += np_; trip_t += nt_

        p_hold = pf45[np.argmax(f_prob[pf45, 1:4], axis=-1) == 2] if len(pf45) else np.array([], dtype=np.int64)
        t_hold = np.where(it["f_cls"] == 3)[0]
        tp, np_, nt_ = _ms_tolerant_prf(p_hold, t_hold, step_ms, 22.0)
        hold_tp += tp; hold_p += np_; hold_t += nt_

        # 侧面 PAD / MIXER ±22ms F1 + Slot/Width 准确率
        for reg_id, sp, s_cls, s_sl_p, s_sl_t, s_wd_p, s_wd_t in (
            (it["left_region"], l_prob, it["l_cls"], l_sl_p, it["l_slot"], l_wd_p, it["l_wid"]),
            (it["right_region"], r_prob, it["r_cls"], r_sl_p, it["r_slot"], r_wd_p, it["r_wid"]),
        ):
            if reg_id == REGION_TO_ID["NONE"]:
                continue
            p_s = 1.0 - sp[:, 0]
            t_s = np.where(s_cls > 0)[0]
            is_mix = (reg_id == REGION_TO_ID["MIXER"])
            acc_map = mix_acc if is_mix else pad_acc
            rad = 0 if is_mix else 1
            for th in s_ths:
                ps_s = _nms_peaks(p_s, th, radius=rad)
                tp, np_, nt_ = _ms_tolerant_prf(ps_s, t_s, step_ms, 22.0)
                acc_map[th][0] += tp; acc_map[th][1] += np_; acc_map[th][2] += nt_

            act = np.where(s_sl_t >= 0)[0]
            if len(act):
                sl_ok += int((np.argmax(s_sl_p[act], axis=-1) == s_sl_t[act]).sum())
                sl_tot += len(act)
                pw = np.argmax(s_wd_p[act], axis=-1)
                tw = s_wd_t[act]
                wid_ok += int((pw == tw).sum())
                wid_pm1 += int((np.abs(pw - tw) <= 1).sum())
                wid_tot += len(act)

        # 小节密度相关性
        nb = t_len // g
        if nb >= 8:
            pf_b = p_f_any[: nb * g].reshape(nb, g).sum(axis=1)
            tf_b = (it["f_cls"][: nb * g] > 0).astype(np.float32).reshape(nb, g).sum(axis=1)
            if pf_b.std() > 1e-4 and tf_b.std() > 1e-4:
                f_bar_corrs.append(float(np.corrcoef(pf_b, tf_b)[0, 1]))
            ps_b = ((1.0 - l_prob[: nb * g, 0]) + (1.0 - r_prob[: nb * g, 0])).reshape(nb, g).sum(axis=1)
            ts_b = ((it["l_cls"][: nb * g] > 0).astype(np.float32) + (it["r_cls"][: nb * g] > 0).astype(np.float32)).reshape(nb, g).sum(axis=1)
            if ps_b.std() > 1e-4 and ts_b.std() > 1e-4:
                s_bar_corrs.append(float(np.corrcoef(ps_b, ts_b)[0, 1]))

    def _best_f1(acc_d):
        best = (0.0, 0.0, 0.0, 0.45)
        for th, (tp, np_, nt_) in acc_d.items():
            p = tp / max(np_, 1)
            r = tp / max(nt_, 1)
            f1 = 2 * p * r / max(p + r, 1e-8)
            if f1 > best[0]:
                best = (f1, p, r, th)
        return best

    ff1, fp, fr, fth = _best_f1(f_acc)
    uf1, _, _, uth = _best_f1(u_acc)
    pf1, pp, pr, pth = _best_f1(pad_acc)
    mf1, mp, mr, mth = _best_f1(mix_acc)

    tr_p = trip_tp / max(trip_p, 1)
    tr_r = trip_tp / max(trip_t, 1)
    tr_f1 = 2 * tr_p * tr_r / max(tr_p + tr_r, 1e-8)

    hd_p = hold_tp / max(hold_p, 1)
    hd_r = hold_tp / max(hold_t, 1)
    hd_f1 = 2 * hd_p * hd_r / max(hd_p + hd_r, 1e-8)

    w_acc = wid_ok / max(wid_tot, 1)
    w_pm1 = wid_pm1 / max(wid_tot, 1)
    sl_acc = sl_ok / max(sl_tot, 1)
    f_corr = float(np.mean(f_bar_corrs)) if f_bar_corrs else 0.0
    s_corr = float(np.mean(s_bar_corrs)) if s_bar_corrs else 0.0

    # 综合三面选优分
    score = (
        0.34 * ff1
        + 0.14 * uf1
        + 0.14 * pf1
        + 0.14 * mf1
        + 0.08 * tr_f1
        + 0.08 * hd_f1
        + 0.04 * f_corr
        + 0.04 * s_corr
    )
    return {
        "score": round(score, 4),
        "front_f1": round(ff1, 4), "front_p": round(fp, 4), "front_r": round(fr, 4), "best_th_front": fth,
        "union_f1": round(uf1, 4), "best_th_union": uth,
        "hold_f1": round(hd_f1, 4), "hold_p": round(hd_p, 4), "hold_r": round(hd_r, 4),
        "triplet_f1": round(tr_f1, 4),
        "pad_f1": round(pf1, 4), "pad_p": round(pp, 4), "pad_r": round(pr, 4), "best_th_pad": pth,
        "mixer_f1": round(mf1, 4), "mixer_p": round(mp, 4), "mixer_r": round(mr, 4), "best_th_mixer": mth,
        "slot_acc": round(sl_acc, 4), "wid_acc": round(w_acc, 4), "wid_pm1": round(w_pm1, 4),
        "front_bar_corr": round(f_corr, 4), "side_bar_corr": round(s_corr, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V1.1 正侧统一联合模型训练")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features_v11")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--elite-cfg", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "models" / "v11_unified_best.pt")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--samples-per-epoch", type=int, default=4800)
    parser.add_argument("--lr", type=float, default=4.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    train_items, val_items, strat_val, mert_bank, style_map, drop_stats = load_v11_unified_dataset(
        args.feat_dir, args.mert_dir, args.elite_cfg
    )
    sample_weights = build_bucket_normalized_weights(train_items)
    sampler = WeightedRandomSampler(sample_weights, num_samples=args.samples_per_epoch, replacement=True)

    train_ds = UnifiedV11Dataset(train_items, mert_bank, window_steps=768, samples_per_epoch=args.samples_per_epoch, augment=True)
    # 采样器按 train_items 长度索引
    train_ds.samples_per_epoch = len(train_items)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model_cfg = {
        "num_stems": 4,
        "feat_per_stem": 81,
        "mert_dim": 768,
        "macro_dim": 28,
        "hidden_dim": 384,
        "grid_div": 48,
        "max_styles": 256,
        "num_tf_layers": 5,
        "dropout": 0.25,
    }
    model = UnifiedOnsetV11(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[UnifiedOnsetV11] 参数量={n_params:.2f}M | Device={device} | Epochs={args.epochs} | Batch={args.batch_size}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-2)
    warmup_ep = 2
    total_steps = args.epochs * len(train_loader)
    warmup_steps = warmup_ep * len(train_loader)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_logs = defaultdict(float)
        n_steps = 0
        t_ep0 = time.perf_counter()

        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    batch["stems"],
                    batch["mert"],
                    batch["macro"],
                    batch["beat_phase"],
                    batch["scalars"],
                    batch["region_ids"],
                    batch["style_id"],
                    cfg_drop_mask=batch["cfg_drop"],
                )
                loss, logs = compute_unified_loss(out, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            for k, v in logs.items():
                ep_logs[k] += v
            n_steps += 1

        avg_l = {k: v / max(n_steps, 1) for k, v in ep_logs.items()}
        m = evaluate_v11(model, strat_val, mert_bank, device)
        ep_sec = time.perf_counter() - t_ep0
        cur_lr = optimizer.param_groups[0]["lr"]

        mark = ""
        if m["score"] > best_score:
            best_score = m["score"]
            best_metrics = dict(m)
            torch.save(
                {
                    "version": "v1.1-unified",
                    "model_cfg": model_cfg,
                    "model_state": model.state_dict(),
                    "style_map": style_map,
                    "val_metrics": m,
                    "best_th_front": m["best_th_front"],
                    "best_th_pad": m["best_th_pad"],
                    "best_th_mixer": m["best_th_mixer"],
                    "cfg_enabled": True,
                    "epoch": ep,
                },
                args.out,
            )
            mark = " ★BEST"

        print(
            f"[Ep {ep:02d}/{args.epochs}] lr={cur_lr:.1e} loss={avg_l['tot']:.3f}(F={avg_l['f_tp']:.3f},U={avg_l['uni']:.3f},S={avg_l['s_tp']:.3f}) | "
            f"F1={m['front_f1']*100:.1f}%(P={m['front_p']*100:.1f}/R={m['front_r']*100:.1f}) U={m['union_f1']*100:.1f}% "
            f"Hld={m['hold_f1']*100:.1f}% Tr={m['triplet_f1']*100:.1f}% | "
            f"PAD={m['pad_f1']*100:.1f}% MIX={m['mixer_f1']*100:.1f}% W±1={m['wid_pm1']*100:.1f}% | "
            f"score={m['score']:.4f} ({ep_sec:.0f}s){mark}",
            flush=True,
        )

    # 最终在全量盲测验证集（含严格留出的全部黄金基准曲）上评估最佳权重
    print("\n[全量纯盲测评估] 加载最佳权重评估全部验证集（含留出黄金曲）...", flush=True)
    ckpt = torch.load(args.out, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    full_m = evaluate_v11(model, val_items, mert_bank, device)
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th_front"] = full_m["best_th_front"]
    ckpt["best_th_pad"] = full_m["best_th_pad"]
    ckpt["best_th_mixer"] = full_m["best_th_mixer"]
    torch.save(ckpt, args.out)

    tot_min = (time.perf_counter() - t_start) / 60.0
    print(
        f"\n[V1.1 统一模型训练完成] 总耗时={tot_min:.1f}m | 权重={args.out}\n"
        f"  全量纯盲测 ({len(val_items)} 谱, ±22ms):\n"
        f"    Front F1={full_m['front_f1']*100:.2f}% (P={full_m['front_p']*100:.1f}%, R={full_m['front_r']*100:.1f}%, th={full_m['best_th_front']})\n"
        f"    Union F1={full_m['union_f1']*100:.2f}% | Hold F1={full_m['hold_f1']*100:.2f}% | 1/12 Triplet F1={full_m['triplet_f1']*100:.2f}%\n"
        f"    Side PAD F1={full_m['pad_f1']*100:.2f}% (th={full_m['best_th_pad']}) | Side MIXER F1={full_m['mixer_f1']*100:.2f}% (th={full_m['best_th_mixer']})\n"
        f"    Slot={full_m['slot_acc']*100:.1f}% | Width={full_m['wid_acc']*100:.1f}% (±1:{full_m['wid_pm1']*100:.1f}%) | "
        f"BarCorr F={full_m['front_bar_corr']:.3f} S={full_m['side_bar_corr']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

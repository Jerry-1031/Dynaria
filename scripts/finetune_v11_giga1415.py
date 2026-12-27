"""Dynamix V1.1.5 高难专精微调脚本（GIGA 14~15 专属精修，从 v11_unified_best.pt 热启动）。

精准解决实战暴露的三大高难短板：
1. 样本聚焦高难主力区（Lv.13.5 ~ 16.2，约 350 张洁净高难＋全部高难精英标杆）：
   - 不再让 Lv.1~10 低难与 Lv.14~15 高难互相摊薄容量，把全部表征聚焦于高难多声部 Lead/Bass 采音与正侧协调；
2. 根治后半段塞爆（连续3押 + MIXER 过密长墙）：
   - 正面 3 押类权重从 2.50 压回 1.15，并新增「连续 3 押抑制损失」，把 3 押留给强重拍／大乐句头；
   - MIXER 侧板精准率强化（BLANK 权 1.35 vs MIXER 正例权 1.65，消除 600 颗满墙过召回）＋严格半小节 MIXER 物量预算；
3. 挂上零显存增量的半格 +1/32 红键爆发头（front_mid32_chain_head）：
   - 从 data/raw 原始 XML 精准提取每张高难谱真实奇 1/32 红滑键（(3k+1.5)/48）作为监督，
     原生学会人工谱师在 Bass 扫频与 Drop 前拉升的 3~6 颗 1/32 短红滑条！
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.preprocess_v11 import auto_normalize_chart_timing
from scripts.train_v11_unified import (
    UnifiedV11Dataset,
    _align_mert_linear,
    _ms_tolerant_prf,
    _nms_peaks,
    load_v11_unified_dataset,
    set_seed,
)
from src.chart_parser import load_chart_from_zip
from src.model_v07_side import REGION_TO_ID
from src.model_v11_unified import UnifiedOnsetV11


def extract_mid32_chain_bank(
    raw_dir: Path,
    target_cids: set[str],
    grid_div: int = 48,
) -> Dict[str, np.ndarray]:
    """从原始 .zip XML 提取每张高难谱的奇 1/32 红键位置列表（步索引 3k，代表在 (3k+1.5)/48 处有 CHAIN）。"""
    out: Dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    for zp in sorted(raw_dir.rglob("*.zip")):
        if "test" in [pt.lower() for pt in zp.relative_to(raw_dir).parts[:-1]]:
            continue
        sid = zp.stem
        # 快速预检是否含目标曲目
        if not any(c.startswith(sid + "__") for c in target_cids):
            continue
        try:
            charts, _ = load_chart_from_zip(zp)
        except Exception:
            continue
        for c in charts:
            cid = f"{sid}__{c.difficulty_name}"
            if cid not in target_cids:
                continue
            auto_normalize_chart_timing(c)
            steps = []
            for n in c.notes:
                if n.face != "front" or n.note_type != "CHAIN":
                    continue
                pos48 = float(n.start_bar) * float(grid_div)
                # 检验是否落在奇 1/32 位置：3k + 1.5（容差 ±0.35 格）
                k16 = int(math.floor(pos48 / 3.0))
                if abs(pos48 - (k16 * 3.0 + 1.5)) <= 0.35 and k16 >= 0:
                    steps.append(k16 * 3)
            if steps:
                out[cid] = np.array(sorted(set(steps)), dtype=np.int64)
    print(f"[+1/32红键提取] 扫描完成 ({time.perf_counter()-t0:.1f}s) | 含真实1/32红滑条的高难谱={len(out)}/{len(target_cids)}", flush=True)
    return out


class Giga1415Dataset(UnifiedV11Dataset):
    def __init__(
        self,
        items: List[Dict],
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        mid32_bank: Dict[str, np.ndarray],
        window_steps: int = 768,
        samples_per_epoch: int = 3600,
    ) -> None:
        super().__init__(items, mert_bank, window_steps=window_steps, samples_per_epoch=samples_per_epoch, augment=True)
        self.mid32_bank = mid32_bank

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx % len(self.items)]
        t_tot = it["features"].shape[0]
        g = it["grid_div"]
        w = self.window_steps

        # 温和三连音增强（12% 2/3x 压缩，防止破坏高难主体的 1/16 与 1/32 分布）
        speed_ratio = 1.0
        if (not it["has_heavy_32"]) and random.random() < 0.12 and t_tot >= int(w * 1.55):
            speed_ratio = 2.0 / 3.0

        need_len = int(math.ceil(w / speed_ratio))
        if t_tot <= need_len:
            st, ed = 0, t_tot
        else:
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

        mid32_tgt = np.zeros(w, dtype=np.float32)
        mid32_valid = np.zeros(w, dtype=np.float32)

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
            # 仅在原速窗口监督 +1/32 红键头（只对 1/16 正格 step%3==0 有效）
            cur_l = min(w, ed - st)
            for t_rel in range(0, cur_l):
                if ((st + t_rel) % 3) == 0:
                    mid32_valid[t_rel] = 1.0
            m_arr = self.mid32_bank.get(it["chart_id"])
            if m_arr is not None and len(m_arr):
                rel = m_arr[(m_arr >= st) & (m_arr < st + cur_l)] - st
                mid32_tgt[rel] = 1.0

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
        if random.random() < 0.18:
            lr, rr = rr, lr
            for k_l, k_r in (("l_cls", "r_cls"), ("l_hb", "r_hb"), ("l_slot", "r_slot"), ("l_wid", "r_wid")):
                arrs[k_l], arrs[k_r] = arrs[k_r], arrs[k_l]

        focus_masked = False
        if random.random() < 0.60:
            macro[:, 10:14] = 0.25
            focus_masked = True

        rs = random.random()
        style_id = 0 if rs < 0.25 else (it["arch_id"] if rs < 0.65 else it["charter_id"])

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

        log_bpm_eff = float(np.clip(math.log(max(eff_bpm, 60.0) / 160.0), -1.2, 1.2))
        scalars = np.array(
            [it["diff_norm"], eff_f_dens, eff_s_dens, log_bpm_eff, it["max_fingers_norm"]],
            dtype=np.float32,
        )
        cfg_drop = bool(random.random() < 0.15)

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
            "f_cnt": torch.from_numpy(np.clip(arrs["f_cnt"] - 1, -1, 2)),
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
            "mid32_tgt": torch.from_numpy(mid32_tgt),
            "mid32_valid": torch.from_numpy(mid32_valid),
        }


def compute_giga1415_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """高难 14~15 专精防塞爆损失：
    1. 精确压制 3 押滥发（3 押权重 2.50 -> 1.15 + 连续 3 押平滑惩罚）；
    2. 强化 MIXER 精确率（BLANK 权 1.35 vs MIXER 1.65，大幅降低 MIXER 600 颗满墙误报）；
    3. 精准监督 +1/32 半格红键爆发头（仅 1/16 正格有效，Focal BCE）。
    """
    vm = batch["valid_mask"]
    vm_sum = vm.sum().clamp_min(1.0)
    bsz, seq_len = vm.shape

    # 1. 三面并集总采音
    u_tgt = batch["union_hit"]
    u_bce = F.binary_cross_entropy_with_logits(out["union_onset_logits"], u_tgt, reduction="none")
    u_pt = torch.exp(-u_bce)
    u_w = torch.where(u_tgt > 0.5, torch.full_like(u_tgt, 2.0), torch.ones_like(u_tgt))
    loss_union = (u_bce * ((1.0 - u_pt) ** 1.5) * u_w * vm).sum() / vm_sum

    # 2. 正面 4 类 Focal CE（高难精确率略提，BLANK=1.12 防弱拍虚塞）
    f_cls = batch["f_cls"]
    f_valid = (f_cls >= 0) & (vm > 0.5)
    f_cls_safe = f_cls.clamp_min(0)
    f_cw = torch.tensor([1.12, 2.15, 1.50, 2.90], device=device)
    f_ce = F.cross_entropy(out["front_type_logits"].transpose(1, 2), f_cls_safe, weight=f_cw, reduction="none")
    f_pt = torch.softmax(out["front_type_logits"], dim=-1).gather(-1, f_cls_safe.unsqueeze(-1)).squeeze(-1).clamp(1e-5, 1.0)
    f_focal = ((1.0 - f_pt) ** 1.5) * f_ce

    true_silence = (u_tgt < 0.5).float()
    w_f = 1.0 + 0.70 * true_silence
    in_hold_body = (batch["f_hb"] > 0.5) & (f_cls == 0)
    w_f = torch.where(in_hold_body, w_f * 0.35, w_f)
    odd16 = (batch["beat_phase"] % 6) == 3
    lead_sal = batch["macro"][:, :, 22]
    w_f = torch.where(odd16 & (lead_sal > 0.50) & (f_cls > 0), w_f * 1.45, w_f)
    is_trip = ((batch["beat_phase"] % 4) == 0) & ((batch["beat_phase"] % 12) != 0)
    w_f = torch.where(is_trip & (f_cls > 0), w_f * 1.25, w_f)
    loss_f_type = (f_focal * w_f * f_valid.float()).sum() / f_valid.float().sum().clamp_min(1.0)

    # 2b. 同拍 Tap+Hold & Hold Body
    is_f_hold = (f_cls == 3) & (vm > 0.5)
    loss_twh = F.binary_cross_entropy_with_logits(
        out["front_tap_with_hold_logits"][is_f_hold], batch["f_tap_with_hold"][is_f_hold]
    ) if is_f_hold.any() else torch.tensor(0.0, device=device)

    f_hb_bce = F.binary_cross_entropy_with_logits(
        out["front_hold_body_logits"], batch["f_hb"],
        pos_weight=torch.tensor(2.5, device=device), reduction="none",
    )
    loss_f_hb = (f_hb_bce * vm).sum() / vm_sum

    # 2c. 克制 3 押的多押头损失（3 押权重从 2.50 压回 1.15，且惩罚非真值帧的连续 3 押倾向）
    f_hit_mask = (f_cls > 0) & (batch["f_cnt"] >= 0) & (vm > 0.5)
    if f_hit_mask.any():
        cw_ch = torch.tensor([1.05, 1.35, 1.15], device=device)
        loss_f_chord = F.cross_entropy(out["front_chord_logits"][f_hit_mask], batch["f_cnt"][f_hit_mask], weight=cw_ch)
    else:
        loss_f_chord = torch.tensor(0.0, device=device)

    # 连续 3 押防塞爆正则：惩罚任意相邻 1/8 小节内两处同时高预测 3 押（真谱本身连续 3 押除外）
    p_3 = torch.softmax(out["front_chord_logits"], dim=-1)[:, :, 2] * (1.0 - torch.softmax(out["front_type_logits"], dim=-1)[:, :, 0])
    true_3 = ((batch["f_cnt"] == 2) & (f_cls > 0)).float()
    p3_win = F.avg_pool1d(p_3.unsqueeze(1), kernel_size=12, stride=6).squeeze(1) * 12.0
    t3_win = F.avg_pool1d(true_3.unsqueeze(1), kernel_size=12, stride=6).squeeze(1) * 12.0
    loss_triple_spam = F.relu(p3_win - torch.clamp(t3_win, min=0.65)).mean()

    # 2d. 半格 +1/32 红键爆发头（Focal BCE）
    m32_v = batch["mid32_valid"] * vm
    if m32_v.sum() >= 1.0 and "front_mid32_chain_logits" in out:
        m32_t = batch["mid32_tgt"]
        m32_bce = F.binary_cross_entropy_with_logits(out["front_mid32_chain_logits"], m32_t, reduction="none")
        m32_pt = torch.exp(-m32_bce)
        m32_w = torch.where(m32_t > 0.5, torch.full_like(m32_t, 5.0), torch.ones_like(m32_t))
        loss_mid32 = (m32_bce * ((1.0 - m32_pt) ** 1.5) * m32_w * m32_v).sum() / m32_v.sum().clamp_min(1.0)
    else:
        loss_mid32 = torch.tensor(0.0, device=device)

    # 3. 侧板精准化损失（收紧 MIXER 过召回：BLANK=1.35, MIXER CHAIN=1.65）
    reg_ids = batch["region_ids"]
    side_losses, side_hb_losses, side_slot_losses, side_wid_losses = [], [], [], []
    for si, (tp_k, hb_k, sl_k, wd_k, c_k, h_k, s_k, w_k) in enumerate((
        ("left_type_logits", "left_hold_logits", "left_slot_logits", "left_width_logits", "l_cls", "l_hb", "l_slot", "l_wid"),
        ("right_type_logits", "right_hold_logits", "right_slot_logits", "right_width_logits", "r_cls", "r_hb", "r_slot", "r_wid"),
    )):
        reg_s = reg_ids[:, si]
        valid_s = (reg_s != REGION_TO_ID["NONE"]).unsqueeze(1).float() * vm
        if valid_s.sum() < 1.0:
            continue
        is_mix = (reg_s == REGION_TO_ID["MIXER"]).unsqueeze(1).float()
        s_cls = batch[c_k]
        s_cw = torch.tensor([1.35, 2.15, 1.65, 2.90], device=device)
        s_ce = F.cross_entropy(out[tp_k].transpose(1, 2), s_cls, weight=s_cw, reduction="none")
        s_pt = torch.softmax(out[tp_k], dim=-1).gather(-1, s_cls.unsqueeze(-1)).squeeze(-1).clamp(1e-5, 1.0)
        mix_w = 1.0 + 0.65 * is_mix
        side_losses.append((((1.0 - s_pt) ** 1.5) * s_ce * mix_w * valid_s).sum() / valid_s.sum().clamp_min(1.0))

        is_pad = (reg_s == REGION_TO_ID["PAD"]).unsqueeze(1).float() * vm
        if is_pad.sum() >= 1.0:
            shb = F.binary_cross_entropy_with_logits(out[hb_k], batch[h_k], pos_weight=torch.tensor(2.8, device=device), reduction="none")
            side_hb_losses.append((shb * is_pad).sum() / is_pad.sum().clamp_min(1.0))
        if (batch[s_k] >= 0).any():
            side_slot_losses.append(F.cross_entropy(out[sl_k].transpose(1, 2), batch[s_k], ignore_index=-100))
        if (batch[w_k] >= 0).any():
            wid_cw = torch.tensor([1.30, 1.0, 0.90, 1.40, 1.65], device=device)
            side_wid_losses.append(F.cross_entropy(out[wd_k].transpose(1, 2), batch[w_k], weight=wid_cw, ignore_index=-100))

    loss_s_type = sum(side_losses) / max(len(side_losses), 1) if side_losses else torch.tensor(0.0, device=device)
    loss_s_hb = sum(side_hb_losses) / max(len(side_hb_losses), 1) if side_hb_losses else torch.tensor(0.0, device=device)
    loss_s_slot = sum(side_slot_losses) / max(len(side_slot_losses), 1) if side_slot_losses else torch.tensor(0.0, device=device)
    loss_s_wid = sum(side_wid_losses) / max(len(side_wid_losses), 1) if side_wid_losses else torch.tensor(0.0, device=device)

    # 4. 严格半小节正／侧物量预算（防止高潮塞爆）
    hb_win = 24
    n_hb = seq_len // hb_win
    p_f_any = (1.0 - torch.softmax(out["front_type_logits"], dim=-1)[:, :, 0]) * vm
    p_l_any = (1.0 - torch.softmax(out["left_type_logits"], dim=-1)[:, :, 0]) * vm
    p_r_any = (1.0 - torch.softmax(out["right_type_logits"], dim=-1)[:, :, 0]) * vm
    t_f_any = (f_cls > 0).float() * vm
    t_l_any = (batch["l_cls"] > 0).float() * vm
    t_r_any = (batch["r_cls"] > 0).float() * vm

    if n_hb >= 1:
        pf_hb = p_f_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        tf_hb = t_f_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        pl_hb = p_l_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        tl_hb = t_l_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        pr_hb = p_r_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        tr_hb = t_r_any[:, : n_hb * hb_win].view(bsz, n_hb, hb_win).sum(dim=-1) / 4.0
        loss_bud = F.smooth_l1_loss(pf_hb, tf_hb) + 1.2 * (F.smooth_l1_loss(pl_hb, tl_hb) + F.smooth_l1_loss(pr_hb, tr_hb))
    else:
        loss_bud = torch.tensor(0.0, device=device)

    # 5. 辅助头
    loss_meter = F.cross_entropy(out["meter_logits"].transpose(1, 2), batch["meter_tgt"], ignore_index=-100) if (batch["meter_tgt"] >= 0).any() else torch.tensor(0.0, device=device)
    f_mask_b = batch["focus_masked"]
    if f_mask_b.any():
        f_logp = F.log_softmax(out["focus_logits"][f_mask_b], dim=-1)
        f_tgt_p = batch["focus_tgt"][f_mask_b].clamp_min(1e-4)
        f_tgt_p = f_tgt_p / f_tgt_p.sum(dim=-1, keepdim=True)
        loss_focus = (-(f_tgt_p * f_logp).sum(dim=-1) * vm[f_mask_b]).sum() / vm[f_mask_b].sum().clamp_min(1.0)
    else:
        loss_focus = torch.tensor(0.0, device=device)

    total = (
        1.00 * loss_f_type
        + 0.45 * loss_union
        + 0.20 * loss_twh
        + 0.28 * loss_f_hb
        + 0.32 * loss_f_chord
        + 0.25 * loss_triple_spam
        + 0.35 * loss_mid32
        + 0.90 * loss_s_type
        + 0.18 * loss_s_hb
        + 0.16 * loss_s_slot
        + 0.15 * loss_s_wid
        + 0.30 * loss_bud
        + 0.10 * loss_meter
        + 0.08 * loss_focus
    )
    return total, {
        "tot": float(total.item()),
        "f_tp": float(loss_f_type.item()),
        "s_tp": float(loss_s_type.item()),
        "m32": float(loss_mid32.item()),
        "t3": float(loss_triple_spam.item()),
    }


@torch.no_grad()
def evaluate_giga1415(
    model: UnifiedOnsetV11,
    val_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    mid32_bank: Dict[str, np.ndarray],
    device: torch.device,
    window_steps: int = 768,
) -> Dict[str, float]:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    f_ths = [0.35, 0.40, 0.45, 0.50]
    s_ths = [0.35, 0.40, 0.45, 0.50]
    f_acc = {th: [0, 0, 0] for th in f_ths}
    u_acc = {th: [0, 0, 0] for th in f_ths}
    pad_acc = {th: [0, 0, 0] for th in s_ths}
    mix_acc = {th: [0, 0, 0] for th in s_ths}
    m32_tp = m32_p = m32_t = 0
    h_tp = h_p = h_t = 0
    tr_tp = tr_p = tr_t = 0

    for it in val_items:
        stems = it["features"].astype(np.float32)
        mert_seq, _ = mert_bank[it["song_id"]]
        mert = _align_mert_linear(mert_seq, it["mert_pos"])
        macro = it["macro"].astype(np.float32).copy()
        macro[:, 10:14] = 0.25

        t_len = stems.shape[0]
        g = it["grid_div"]
        step_ms = (it["sec_per_bar"] / float(g)) * 1000.0

        f_prob = np.zeros((t_len, 4), dtype=np.float32)
        u_prob = np.zeros(t_len, dtype=np.float32)
        l_prob = np.zeros((t_len, 4), dtype=np.float32)
        r_prob = np.zeros((t_len, 4), dtype=np.float32)
        m32_prob = np.zeros(t_len, dtype=np.float32)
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
            xs, xm, xg = stems[st:ed], mert[st:ed], macro[st:ed]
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
            if "front_mid32_chain_logits" in out:
                m32_prob[st:ed] += torch.sigmoid(out["front_mid32_chain_logits"].float())[0, :seg].cpu().numpy()
            w_cnt[st:ed] += 1.0

        inv_w = 1.0 / np.maximum(w_cnt, 1.0)
        f_prob *= inv_w[:, None]; u_prob *= inv_w; l_prob *= inv_w[:, None]; r_prob *= inv_w[:, None]; m32_prob *= inv_w

        p_f_any = 1.0 - f_prob[:, 0]
        t_f_steps = np.where(it["f_cls"] > 0)[0]
        t_u_steps = np.where(it["union_hit"] > 0.5)[0]
        for th in f_ths:
            tp, np_, nt_ = _ms_tolerant_prf(_nms_peaks(p_f_any, th, 1), t_f_steps, step_ms, 22.0)
            f_acc[th][0] += tp; f_acc[th][1] += np_; f_acc[th][2] += nt_
            tp, np_, nt_ = _ms_tolerant_prf(_nms_peaks(u_prob, th, 1), t_u_steps, step_ms, 22.0)
            u_acc[th][0] += tp; u_acc[th][1] += np_; u_acc[th][2] += nt_

        pf45 = _nms_peaks(p_f_any, 0.45, 1)
        if not it["has_heavy_32"]:
            tp, np_, nt_ = _ms_tolerant_prf(pf45[(pf45 % 4 == 0) & (pf45 % 12 != 0)], t_f_steps[(t_f_steps % 4 == 0) & (t_f_steps % 12 != 0)], step_ms, 22.0)
            tr_tp += tp; tr_p += np_; tr_t += nt_
        p_h = pf45[np.argmax(f_prob[pf45, 1:4], axis=-1) == 2] if len(pf45) else np.array([], dtype=np.int64)
        tp, np_, nt_ = _ms_tolerant_prf(p_h, np.where(it["f_cls"] == 3)[0], step_ms, 22.0)
        h_tp += tp; h_p += np_; h_t += nt_

        # +1/32 红键 F1
        gt32 = mid32_bank.get(it["chart_id"], np.zeros(0, dtype=np.int64))
        gt32 = gt32[gt32 < t_len]
        pred32 = np.where((np.arange(t_len) % 3 == 0) & (m32_prob >= 0.48))[0]
        tp, np_, nt_ = _ms_tolerant_prf(pred32, gt32, step_ms, 30.0)
        m32_tp += tp; m32_p += np_; m32_t += nt_

        for reg_id, sp, s_cls in ((it["left_region"], l_prob, it["l_cls"]), (it["right_region"], r_prob, it["r_cls"])):
            if reg_id == REGION_TO_ID["NONE"]:
                continue
            p_s = 1.0 - sp[:, 0]
            t_s = np.where(s_cls > 0)[0]
            is_mix = reg_id == REGION_TO_ID["MIXER"]
            acc_map = mix_acc if is_mix else pad_acc
            for th in s_ths:
                tp, np_, nt_ = _ms_tolerant_prf(_nms_peaks(p_s, th, 0 if is_mix else 1), t_s, step_ms, 22.0)
                acc_map[th][0] += tp; acc_map[th][1] += np_; acc_map[th][2] += nt_

    def _best(acc_d):
        best = (0.0, 0.0, 0.0, 0.45)
        for th, (tp, np_, nt_) in acc_d.items():
            p = tp / max(np_, 1); r = tp / max(nt_, 1)
            f1 = 2 * p * r / max(p + r, 1e-8)
            if f1 > best[0]: best = (f1, p, r, th)
        return best

    ff1, fp, fr, fth = _best(f_acc)
    uf1, _, _, _ = _best(u_acc)
    pf1, pp, pr, pth = _best(pad_acc)
    mf1, mp, mr, mth = _best(mix_acc)
    hf1 = 2 * h_tp / max(h_p + h_t, 1)
    trf1 = 2 * tr_tp / max(tr_p + tr_t, 1)
    m32_f1 = 2 * m32_tp / max(m32_p + m32_t, 1)
    score = 0.36 * ff1 + 0.14 * uf1 + 0.14 * pf1 + 0.16 * mf1 + 0.08 * hf1 + 0.06 * trf1 + 0.06 * m32_f1
    return {
        "score": round(score, 4),
        "front_f1": round(ff1, 4), "front_p": round(fp, 4), "front_r": round(fr, 4), "best_th_front": fth,
        "union_f1": round(uf1, 4), "hold_f1": round(hf1, 4), "triplet_f1": round(trf1, 4),
        "mid32_f1": round(m32_f1, 4), "mid32_p": round(m32_tp / max(m32_p, 1), 4), "mid32_r": round(m32_tp / max(m32_t, 1), 4),
        "pad_f1": round(pf1, 4), "pad_p": round(pp, 4), "best_th_pad": pth,
        "mixer_f1": round(mf1, 4), "mixer_p": round(mp, 4), "best_th_mixer": mth,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V1.1.5 GIGA 14~15 高难专精微调")
    parser.add_argument("--base-ckpt", type=Path, default=ROOT_DIR / "models" / "v11_unified_best.pt")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "models" / "v11_unified_giga1415.pt")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features_v11")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--elite-cfg", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--min-diff", type=float, default=13.4)
    parser.add_argument("--max-diff", type=float, default=16.3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--samples-per-epoch", type=int, default=3200)
    parser.add_argument("--lr", type=float, default=1.4e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_all, val_all, _, mert_bank, _, _ = load_v11_unified_dataset(
        args.feat_dir, args.mert_dir, args.elite_cfg
    )
    train_hi = [it for it in train_all if args.min_diff <= it["diff_val"] <= args.max_diff]
    val_hi = [it for it in val_all if args.min_diff <= it["diff_val"] <= args.max_diff]

    # 对齐预训练底座的 style_map 保证嵌入 ID 100% 一致
    base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    style_map = base_ckpt["style_map"]
    for it in train_hi + val_hi:
        it["arch_id"] = style_map.get(it["archetype"], 0)
        it["charter_id"] = style_map.get(it["charter"], it["arch_id"])

    target_cids = {it["chart_id"] for it in train_hi + val_hi}
    mid32_bank = extract_mid32_chain_bank(args.raw_dir, target_cids)

    print(
        f"[GIGA 14~15 专精池] Train={len(train_hi)} (精英={sum(1 for x in train_hi if x['is_elite'])}) | "
        f"PureBlindVal={len(val_hi)} (均定数={np.mean([x['diff_val'] for x in val_hi]):.2f}) | "
        f"原型={dict(Counter(x['archetype'] for x in train_hi))}",
        flush=True,
    )

    # 精英 2.0x + MIXER 1.35x + 短Hold流派 1.35x 温和加权
    weights = []
    for it in train_hi:
        w = 2.0 if it["is_elite"] else 1.0
        if it["archetype"] == "ARCH_BASS_MIXER":
            w *= 1.35
        elif it["archetype"] == "ARCH_SHORT_HOLD_GROOVE":
            w *= 1.35
        weights.append(w)

    sampler = WeightedRandomSampler(weights, num_samples=args.samples_per_epoch, replacement=True)
    train_ds = Giga1415Dataset(train_hi, mert_bank, mid32_bank, window_steps=768, samples_per_epoch=len(train_hi))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=(device.type == "cuda"), drop_last=True)

    model_cfg = dict(base_ckpt["model_cfg"])
    model_cfg["enable_mid32_head"] = True
    model = UnifiedOnsetV11(**model_cfg).to(device)
    missing, unexpected = model.load_state_dict(base_ckpt["model_state"], strict=False)
    print(f"[热启动加载] base={args.base_ckpt.name} | 新增头={missing} | unexpected={unexpected}", flush=True)

    # 新头用 3x 学习率快速对齐，主干用温和微调学习率保住通用泛化
    new_params = [p for n, p in model.named_parameters() if "mid32" in n]
    base_params = [p for n, p in model.named_parameters() if "mid32" not in n]
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": args.lr}, {"params": new_params, "lr": args.lr * 4.0}],
        weight_decay=1.5e-2,
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # 先测 Epoch 0 底座在高难纯盲测集上的起跑线
    m0 = evaluate_giga1415(model, val_hi, mert_bank, mid32_bank, device)
    print(
        f"[Ep 00 底座基线] F1={m0['front_f1']*100:.2f}%(P={m0['front_p']*100:.1f}/R={m0['front_r']*100:.1f}) "
        f"U={m0['union_f1']*100:.1f}% Hld={m0['hold_f1']*100:.1f}% | "
        f"PAD={m0['pad_f1']*100:.1f}%(P={m0['pad_p']*100:.1f}) MIX={m0['mixer_f1']*100:.1f}%(P={m0['mixer_p']*100:.1f}) | score={m0['score']:.4f}",
        flush=True,
    )

    best_score = -1.0
    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_l = defaultdict(float)
        n_st = 0
        t0 = time.perf_counter()
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    batch["stems"], batch["mert"], batch["macro"], batch["beat_phase"],
                    batch["scalars"], batch["region_ids"], batch["style_id"],
                    cfg_drop_mask=batch["cfg_drop"],
                )
                loss, logs = compute_giga1415_loss(out, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            for k, v in logs.items():
                ep_l[k] += v
            n_st += 1

        avg_l = {k: v / max(n_st, 1) for k, v in ep_l.items()}
        m = evaluate_giga1415(model, val_hi, mert_bank, mid32_bank, device)
        mark = ""
        if m["score"] > best_score:
            best_score = m["score"]
            torch.save(
                {
                    "version": "v1.1.5-unified-giga1415",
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
            f"[Ep {ep:02d}/{args.epochs}] loss={avg_l['tot']:.3f}(F={avg_l['f_tp']:.3f},S={avg_l['s_tp']:.3f},m32={avg_l['m32']:.3f},t3={avg_l['t3']:.3f}) | "
            f"F1={m['front_f1']*100:.2f}%(P={m['front_p']*100:.1f}/R={m['front_r']*100:.1f}) U={m['union_f1']*100:.1f}% "
            f"Hld={m['hold_f1']*100:.1f}% 1/32={m['mid32_f1']*100:.1f}% | "
            f"PAD={m['pad_f1']*100:.1f}%(P={m['pad_p']*100:.1f}) MIX={m['mixer_f1']*100:.1f}%(P={m['mixer_p']*100:.1f}) | "
            f"score={m['score']:.4f} ({time.perf_counter()-t0:.0f}s){mark}",
            flush=True,
        )

    print(f"\n[GIGA 14~15 专精微调完成] 总耗时={(time.perf_counter()-t_start)/60:.1f}m | 权重={args.out}", flush=True)


if __name__ == "__main__":
    main()

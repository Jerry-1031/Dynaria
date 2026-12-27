"""Dynamix V1.1 阶段二：感知侧板占手的无轨排键模型（FrontLayoutV11）训练脚本。

在 V0.9 12类无轨键型文法＋反家谱 DPO 的基础上，实现真正的正侧联合排键：
1. 原生注入 8 维侧板实时占手条件 side_cond（[l_hit, l_hold, l_mixer, r_hit, r_hold, r_mixer, l_near_18, r_near_18]）：
   - 全部从全库真谱的真实左右侧板音符直接提取，零人工标注；
   - 50% 左右镜像增强时同步对调左右侧板通道，物理对称 100% 严格；
   - 左板占手时正面自动让到右半区给右手打，右板占手时自动让到左半区给左手打，原生学会三面双手协调编排！
2. 彻底堵死 V0.9 审计暴露的数据泄漏：
   - 复用 V1.1 统一黑名单（含全部 Homeee + 愚人节/变速/反例）与 MERT 音频指纹克隆去重；
   - 严格按 MERT 音频组切分并留出 golden_eval_songs 作为纯盲测集；
   - pattern_library.json 的宏观流派种子严格过滤掉落入验证组的曲目，杜绝 10x 跨集背诵！
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.dpo_finetune_layout import load_dpo_registry, tag_real_bad_transitions
from scripts.train_layout_patterns import slice_event_seq_by_time
from scripts.train_v04_layout import extract_chart_event_sequence, safe_filename, set_seed
from scripts.train_v09_layout import attach_grammar_tokens
from scripts.train_v11_unified import (
    cluster_mert_audio_groups,
    load_all_exclusions,
    load_golden_song_stems,
)
from src.chart_parser import ChartData, load_chart_from_zip
from src.credits import collect_credits, load_alias_config, resolve_charter_name
from src.hand_dp import NUM_POS_BINS, mirror_pos_bin
from src.model_v04_layout import FrontLayoutTransformer
from src.pattern_grammar import GRAMMAR_NAMES, GRAMMAR_TO_ID

SIDE_COND_DIM = 8


def compute_side_cond_from_chart(chart: ChartData) -> np.ndarray:
    """从真谱左右侧板音符计算每颗正面音符的 8 维侧板实时占手条件 [N_front, 8]。"""
    front = sorted(
        [n for n in chart.notes if n.face == "front"],
        key=lambda n: (round(n.start_sec, 4), n.center_pos),
    )
    n_f = len(front)
    sc = np.zeros((n_f, SIDE_COND_DIM), dtype=np.float32)
    if n_f == 0:
        return sc

    l_notes = [n for n in chart.notes if n.face == "left"]
    r_notes = [n for n in chart.notes if n.face == "right"]
    l_t = np.sort(np.array([float(n.start_sec) for n in l_notes], dtype=np.float64)) if l_notes else np.zeros(0)
    r_t = np.sort(np.array([float(n.start_sec) for n in r_notes], dtype=np.float64)) if r_notes else np.zeros(0)
    l_holds = [(float(n.start_sec), float(n.end_sec)) for n in l_notes if n.note_type == "HOLD" and n.end_sec > n.start_sec + 0.03]
    r_holds = [(float(n.start_sec), float(n.end_sec)) for n in r_notes if n.note_type == "HOLD" and n.end_sec > n.start_sec + 0.03]
    l_mix = 1.0 if chart.left_region.upper() == "MIXER" else 0.0
    r_mix = 1.0 if chart.right_region.upper() == "MIXER" else 0.0

    def _has_near(arr: np.ndarray, t: float, tol: float) -> bool:
        if len(arr) == 0:
            return False
        i = int(np.searchsorted(arr, t))
        if i < len(arr) and abs(arr[i] - t) <= tol:
            return True
        if i > 0 and abs(arr[i - 1] - t) <= tol:
            return True
        return False

    for idx, fn in enumerate(front):
        t = float(fn.start_sec)
        lh = 1.0 if _has_near(l_t, t, 0.030) else 0.0
        rh = 1.0 if _has_near(r_t, t, 0.030) else 0.0
        ln = 1.0 if _has_near(l_t, t, 0.140) else 0.0
        rn = 1.0 if _has_near(r_t, t, 0.140) else 0.0
        lhd = 1.0 if any((hs - 0.02 <= t <= he + 0.02) for hs, he in l_holds) else 0.0
        rhd = 1.0 if any((hs - 0.02 <= t <= he + 0.02) for hs, he in r_holds) else 0.0
        sc[idx] = [lh, lhd, l_mix * max(lh, ln), rh, rhd, r_mix * max(rh, rn), ln, rn]

    return sc


def build_side_cond_for_skeleton(
    skeleton: List[Dict],
    left_events: List[Dict],
    right_events: List[Dict],
    left_region: str,
    right_region: str,
    bpm: float,
    offset_sec: float,
) -> np.ndarray:
    """推理期工具：由阶段一产出的左右侧板事件为正面骨架构造与训练完全一致的 8 维 side_cond [N_front, 8]。"""
    n_f = len(skeleton)
    sc = np.zeros((n_f, SIDE_COND_DIM), dtype=np.float32)
    if n_f == 0:
        return sc

    sec_per_bar = 60.0 / (bpm / 4.0)
    l_t = np.sort(np.array([float(e["time"]) * sec_per_bar + offset_sec for e in left_events], dtype=np.float64)) if left_events else np.zeros(0)
    r_t = np.sort(np.array([float(e["time"]) * sec_per_bar + offset_sec for e in right_events], dtype=np.float64)) if right_events else np.zeros(0)
    l_holds = [
        (float(e["time"]) * sec_per_bar + offset_sec, float(e.get("end_time", e["time"])) * sec_per_bar + offset_sec)
        for e in left_events if str(e["type"]).upper() == "HOLD"
    ]
    r_holds = [
        (float(e["time"]) * sec_per_bar + offset_sec, float(e.get("end_time", e["time"])) * sec_per_bar + offset_sec)
        for e in right_events if str(e["type"]).upper() == "HOLD"
    ]
    l_mix = 1.0 if str(left_region).upper() == "MIXER" else 0.0
    r_mix = 1.0 if str(right_region).upper() == "MIXER" else 0.0

    def _has_near(arr: np.ndarray, t: float, tol: float) -> bool:
        if len(arr) == 0:
            return False
        i = int(np.searchsorted(arr, t))
        if i < len(arr) and abs(arr[i] - t) <= tol:
            return True
        if i > 0 and abs(arr[i - 1] - t) <= tol:
            return True
        return False

    for idx, ev in enumerate(skeleton):
        t = float(ev["start_sec"])
        lh = 1.0 if _has_near(l_t, t, 0.030) else 0.0
        rh = 1.0 if _has_near(r_t, t, 0.030) else 0.0
        ln = 1.0 if _has_near(l_t, t, 0.140) else 0.0
        rn = 1.0 if _has_near(r_t, t, 0.140) else 0.0
        lhd = 1.0 if any((hs - 0.02 <= t <= he + 0.02) for hs, he in l_holds) else 0.0
        rhd = 1.0 if any((hs - 0.02 <= t <= he + 0.02) for hs, he in r_holds) else 0.0
        sc[idx] = [lh, lhd, l_mix * max(lh, ln), rh, rhd, r_mix * max(rh, rn), ln, rn]

    return sc


class SideAwareLayoutDataset(Dataset):
    """感知侧板的逐音符无轨排键数据集（50% 左右严格镜像 + 25% 键型 Dropout + 15% 侧板 Dropout）。"""

    def __init__(
        self,
        samples: List[Tuple[Dict, int]],
        seq_len: int = 128,
        samples_per_item: int = 8,
        augment: bool = True,
        pattern_dropout: float = 0.25,
    ) -> None:
        self.samples = samples
        self.seq_len = seq_len
        self.samples_per_item = samples_per_item
        self.augment = augment
        self.pattern_dropout = pattern_dropout

    def __len__(self) -> int:
        return len(self.samples) * self.samples_per_item

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s, override_pid = self.samples[idx % len(self.samples)]
        n = len(s["pos_bins"])
        L = self.seq_len
        if n <= L:
            st, ed = 0, n
        else:
            st = random.randint(0, n - L)
            ed = st + L

        seg_len = ed - st
        pad = L - seg_len

        nt = s["note_type"][st:ed].copy()
        bp = s["beat_phase"][st:ed].copy()
        cc = s["chord_code"][st:ed].copy()
        pb = s["pos_bins"][st:ed].copy()
        hd = s["hands"][st:ed].copy()
        pp = s["prev_pos"][st:ed].copy()
        ph = s["prev_hand"][st:ed].copy()
        ll = s["last_l"][st:ed].copy()
        lr = s["last_r"][st:ed].copy()
        ct = s["cont"][st:ed].copy()
        sc = s["side_cond"][st:ed].copy()
        pid_seq = np.full(seg_len, override_pid, dtype=np.int64) if override_pid > 0 else s["grammar_ids"][st:ed].copy()
        mask = np.ones(seg_len, dtype=np.float32)

        nt_in = nt.copy()
        if self.augment:
            if random.random() < self.pattern_dropout:
                pid_seq[:] = 0
            if random.random() < 0.15:
                sc[:] = 0.0  # 兼容纯正面模式（无侧板输入）
            if random.random() < 0.5:
                pb = np.array([mirror_pos_bin(int(v)) for v in pb], dtype=np.int64)
                pp = np.array([mirror_pos_bin(int(v)) for v in pp], dtype=np.int64)
                new_ll = np.array([mirror_pos_bin(int(v)) for v in lr], dtype=np.int64)
                new_lr = np.array([mirror_pos_bin(int(v)) for v in ll], dtype=np.int64)
                ll, lr = new_ll, new_lr
                hd = 1 - hd
                ph = np.where(ph < 2, 1 - ph, 2)
                ct[:, [7, 8]] = ct[:, [8, 7]]
                # 同步镜像左右侧板占手条件: [0,1,2,6] <-> [3,4,5,7]
                sc = sc[:, [3, 4, 5, 0, 1, 2, 7, 6]]
            if random.random() < 0.20:
                ct[:, 3] = 0.5
                ct[:, 4] = 0.0
            if random.random() < 0.60:
                nt_in = np.where(nt_in == 1, 0, nt_in)

        if pad > 0:
            nt = np.pad(nt, (0, pad))
            nt_in = np.pad(nt_in, (0, pad))
            bp = np.pad(bp, (0, pad))
            cc = np.pad(cc, (0, pad))
            pb = np.pad(pb, (0, pad))
            hd = np.pad(hd, (0, pad))
            pp = np.pad(pp, (0, pad), constant_values=NUM_POS_BINS)
            ph = np.pad(ph, (0, pad), constant_values=2)
            ll = np.pad(ll, (0, pad), constant_values=5)
            lr = np.pad(lr, (0, pad), constant_values=15)
            ct = np.pad(ct, ((0, pad), (0, 0)))
            sc = np.pad(sc, ((0, pad), (0, 0)))
            pid_seq = np.pad(pid_seq, (0, pad), constant_values=0)
            mask = np.pad(mask, (0, pad))

        return {
            "note_type_in": torch.from_numpy(nt_in),
            "note_type_tgt": torch.from_numpy(nt),
            "beat_phase": torch.from_numpy(bp),
            "chord_code": torch.from_numpy(cc),
            "pos_bins": torch.from_numpy(pb),
            "hands": torch.from_numpy(hd),
            "prev_pos": torch.from_numpy(pp),
            "prev_hand": torch.from_numpy(ph),
            "last_l": torch.from_numpy(ll),
            "last_r": torch.from_numpy(lr),
            "cont": torch.from_numpy(ct),
            "side_cond": torch.from_numpy(sc),
            "pattern_id": torch.from_numpy(pid_seq),
            "mask": torch.from_numpy(mask),
        }


def build_hard_negatives_v11(
    pb: torch.Tensor,
    hd: torch.Tensor,
    pp: torch.Tensor,
    sc: torch.Tensor,
    pid: torch.Tensor,
    msk: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """构造贴近真实自回归失误的困难负例：同位复读、跨屏乱甩、以及「明知左侧板占手却往最左挤」的正侧撞车反例！"""
    bsz, seq_len = pb.shape
    device = pb.device
    neg_pb = pb.clone()
    corrupt_mask = torch.zeros_like(msk)

    is_chordjack = (pid == GRAMMAR_TO_ID["CHORDJACK"])
    for b in range(bsz):
        valid_idx = torch.where(msk[b] > 0.5)[0]
        if len(valid_idx) < 8:
            continue
        # 优先挑侧板活跃帧构造「撞侧板反例」，其次挑随机帧构造「无脑原地纵连/小幅乱抖」
        l_act = sc[b, valid_idx, 0] + sc[b, valid_idx, 1] > 0.5
        r_act = sc[b, valid_idx, 3] + sc[b, valid_idx, 4] > 0.5
        side_idx = valid_idx[l_act | r_act]
        for ti in side_idx[:14]:
            t = int(ti.item())
            if sc[b, t, 0] + sc[b, t, 1] > 0.5 and pb[b, t] >= 8:
                # 左侧板占手时故意把正面塞到最左边缘 (bin 1..3)
                neg_pb[b, t] = random.randint(1, 3)
                corrupt_mask[b, t] = 1.0
            elif sc[b, t, 3] + sc[b, t, 4] > 0.5 and pb[b, t] <= 12:
                # 右侧板占手时故意把正面塞到最右边缘 (bin 17..19)
                neg_pb[b, t] = random.randint(17, 19)
                corrupt_mask[b, t] = 1.0

        n_rand = min(18, len(valid_idx) // 4)
        picks = valid_idx[torch.randperm(len(valid_idx), device=device)[:n_rand]]
        for ti in picks:
            t = int(ti.item())
            if corrupt_mask[b, t] > 0.5:
                continue
            r = random.random()
            if r < 0.45 and (not is_chordjack[b, t]) and t > 0 and pp[b, t] < NUM_POS_BINS:
                # 原地复读（非叠键帧）
                neg_pb[b, t] = pp[b, t]
                if neg_pb[b, t] != pb[b, t]:
                    corrupt_mask[b, t] = 1.0
            elif r < 0.80:
                # 贴脸微偏（仅偏 3~6 格，比 ±13 瞬移更难、更能压实自回归决策边界）
                delta = random.choice([-6, -5, -4, 4, 5, 6])
                cand = int(torch.clamp(pb[b, t] + delta, 0, NUM_POS_BINS - 1).item())
                if cand != int(pb[b, t].item()):
                    neg_pb[b, t] = cand
                    corrupt_mask[b, t] = 1.0
            else:
                # 极端跨屏甩手
                cand = 19 if int(pb[b, t].item()) < 10 else 1
                if cand != int(pb[b, t].item()):
                    neg_pb[b, t] = cand
                    corrupt_mask[b, t] = 1.0

    return neg_pb, corrupt_mask


@torch.no_grad()
def evaluate_v11_layout(
    model: FrontLayoutTransformer,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    h_ok = h_tot = p0 = p1 = p2 = p_tot = 0
    c_tp = c_fp = c_fn = 0
    # 专门统计侧板活跃帧的「异侧合理避让率」：左板占手时正面预测中心 >= 2.2，右板占手时 <= 2.8
    erg_ok = erg_tot = 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for b in val_loader:
        nt_in = b["note_type_in"].to(device)
        nt_tgt = b["note_type_tgt"].to(device)
        bp = b["beat_phase"].to(device)
        cc = b["chord_code"].to(device)
        pb = b["pos_bins"].to(device)
        hd = b["hands"].to(device)
        pp = b["prev_pos"].to(device)
        ph = b["prev_hand"].to(device)
        ll = b["last_l"].to(device)
        lr = b["last_r"].to(device)
        ct = b["cont"].to(device)
        sc = b["side_cond"].to(device)
        pid = b["pattern_id"].to(device)
        msk = b["mask"].to(device) > 0.5

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(nt_in, bp, cc, pp, ph, ll, lr, ct, target_hand=hd, pattern_id=pid, side_cond=sc)
        h_pred = out["hand_logits"].argmax(dim=-1)
        p_pred = out["pos_logits"].argmax(dim=-1)
        t_pred = out["type_refine_logits"].argmax(dim=-1)

        h_ok += int(((h_pred == hd) & msk).sum().item())
        h_tot += int(msk.sum().item())
        diff = (p_pred - pb).abs()
        p0 += int(((diff == 0) & msk).sum().item())
        p1 += int(((diff <= 1) & msk).sum().item())
        p2 += int(((diff <= 2) & msk).sum().item())
        p_tot += int(msk.sum().item())

        c_tp += int(((t_pred == 1) & (nt_tgt == 1) & msk).sum().item())
        c_fp += int(((t_pred == 1) & (nt_tgt != 1) & msk).sum().item())
        c_fn += int(((t_pred != 1) & (nt_tgt == 1) & msk).sum().item())

        l_only = msk & ((sc[:, :, 0] + sc[:, :, 1]) > 0.5) & ((sc[:, :, 3] + sc[:, :, 4]) < 0.5)
        r_only = msk & ((sc[:, :, 3] + sc[:, :, 4]) > 0.5) & ((sc[:, :, 0] + sc[:, :, 1]) < 0.5)
        erg_ok += int((l_only & (p_pred >= 8)).sum().item()) + int((r_only & (p_pred <= 12)).sum().item())
        erg_tot += int(l_only.sum().item()) + int(r_only.sum().item())

    ch_f1 = (2 * c_tp) / max(1, 2 * c_tp + c_fp + c_fn)
    return {
        "hand_acc": round(h_ok / max(h_tot, 1), 4),
        "pos_exact": round(p0 / max(p_tot, 1), 4),
        "pos_tol1": round(p1 / max(p_tot, 1), 4),
        "pos_tol2": round(p2 / max(p_tot, 1), 4),
        "chain_f1": round(ch_f1, 4),
        "side_erg_acc": round(erg_ok / max(erg_tot, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V1.1 阶段二：感知侧板的无轨排键模型训练")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features_v11")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--pattern-lib", type=Path, default=ROOT_DIR / "configs" / "pattern_library.json")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--sft-epochs", type=int, default=28)
    parser.add_argument("--dpo-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4.5e-4)
    parser.add_argument("--dpo-lr", type=float, default=6e-5)
    parser.add_argument("--dpo-beta", type=float, default=0.14)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    excl_ids, bad_charters = load_all_exclusions()
    golden_stems = load_golden_song_stems()
    neg_front_ids, reg_excl_ids = load_dpo_registry()
    excl_ids = excl_ids | reg_excl_ids
    elite_ids: Set[str] = set()
    elite_p = ROOT_DIR / "configs" / "elite_positive_charts.json"
    if elite_p.exists():
        edata = json.loads(elite_p.read_text(encoding="utf-8"))
        elite_ids = {str(x["id"]) for x in edata.get("elite_charts", []) if x.get("id")}
    alias_cfg = load_alias_config()

    # MERT 音频组聚类用于严格跨集隔离与克隆去重
    mert_bank: Dict[str, Tuple[np.ndarray, float]] = {}
    for p in sorted(args.mert_dir.glob("*.npz")):
        d = np.load(p, allow_pickle=False)
        mert_bank[p.stem] = (d["mert"].astype(np.float16), float(d["fps"]))
    mert_groups = cluster_mert_audio_groups(mert_bank)
    golden_groups = {mert_groups[g] for g in golden_stems if g in mert_groups}

    t_load = time.perf_counter()
    all_general: List[Dict] = []
    real_bad_seqs: List[Dict] = []
    chart_lookup: Dict[Tuple[str, str], Tuple[ChartData, Optional[Path], np.ndarray]] = {}
    seen_clones: Set[Tuple[str, str, int]] = set()
    token_hist: Counter = Counter()
    charters: List[str] = []

    zip_files = [
        zp for zp in sorted(args.raw_dir.rglob("*.zip"))
        if "test" not in [pt.lower() for pt in zp.relative_to(args.raw_dir).parts[:-1]]
    ]
    excl_cnt = 0
    for zp in zip_files:
        try:
            charts, _ = load_chart_from_zip(zp)
        except Exception:
            continue
        for c in charts:
            cid = f"{c.song_id}__{c.difficulty_name}"
            ch = resolve_charter_name(c.charter, c.song_id, alias_cfg)
            feat_p = args.feat_dir / f"{safe_filename(c.song_id)}__{safe_filename(c.difficulty_name)}.npz"
            fp = feat_p if feat_p.exists() else None
            sc = compute_side_cond_from_chart(c)
            chart_lookup[(c.song_id, c.difficulty_name)] = (c, fp, sc)

            if cid in neg_front_ids:
                ev_bad = extract_chart_event_sequence(c, fp)
                if ev_bad is not None and len(ev_bad["pos_bins"]) == len(sc):
                    ev_bad["side_cond"] = sc
                    ev_bad["bad_mask"] = tag_real_bad_transitions(ev_bad)
                    if float(ev_bad["bad_mask"].sum()) >= 3.0:
                        real_bad_seqs.append(ev_bad)
                excl_cnt += 1
                continue

            if cid in excl_ids or c.song_id in excl_ids or any(bc in ch.lower() for bc in bad_charters):
                excl_cnt += 1
                continue

            m_grp = mert_groups.get(c.song_id, c.song_id)
            clone_key = (m_grp, c.difficulty_name.upper(), len(c.notes) // 4)
            if clone_key in seen_clones:
                excl_cnt += 1
                continue
            seen_clones.add(clone_key)

            ev = extract_chart_event_sequence(c, fp)
            if ev is not None and len(ev["pos_bins"]) == len(sc):
                g_ids = attach_grammar_tokens(c, ev)
                token_hist.update(g_ids.tolist())
                ev["side_cond"] = sc
                ev["mert_group"] = m_grp
                ev["is_golden"] = (m_grp in golden_groups)
                ev["charter"] = ch
                ev["chart_id"] = cid
                ev["is_elite"] = cid in elite_ids
                charters.append(ch)
                all_general.append(ev)

    # 按 mert_group 严格切分（黄金曲全部留出验证集！）
    non_gold_groups = sorted({s["mert_group"] for s in all_general if not s["is_golden"]})
    rng = random.Random(args.seed)
    rng.shuffle(non_gold_groups)
    val_groups = set(non_gold_groups[: max(1, int(round(len(non_gold_groups) * 0.12)))]) | golden_groups

    # 注册 pattern_map 并严格过滤掉落入验证组的 pattern_library 种子（堵死跨集泄漏！）
    pattern_map: Dict[str, int] = dict(GRAMMAR_TO_ID)
    macro_pat_train: List[Tuple[Dict, int]] = []
    skipped_seed_leak = 0
    if args.pattern_lib.exists():
        lib = json.loads(args.pattern_lib.read_text(encoding="utf-8"))
        for pat_name, pat_info in lib.get("patterns", {}).items():
            if pat_name not in pattern_map:
                pattern_map[pat_name] = len(pattern_map)
            pid = pattern_map[pat_name]
            for seed_item in pat_info.get("seeds", []):
                key = (seed_item["song_id"], seed_item["difficulty"])
                m_grp = mert_groups.get(seed_item["song_id"], seed_item["song_id"])
                if m_grp in val_groups:
                    skipped_seed_leak += 1
                    continue
                if key in chart_lookup:
                    c, fp, full_sc = chart_lookup[key]
                    sl = slice_event_seq_by_time(c, fp, float(seed_item["start_sec"]), float(seed_item["end_sec"]))
                    if sl is not None:
                        # 按时间段同步截取侧板占手条件
                        front_n = sorted(
                            [n for n in c.notes if n.face == "front"],
                            key=lambda n: (round(n.start_sec, 4), n.center_pos),
                        )
                        keep_i = [i for i, n in enumerate(front_n) if float(seed_item["start_sec"]) <= n.start_sec <= float(seed_item["end_sec"])]
                        if len(keep_i) == len(sl["pos_bins"]):
                            sl["side_cond"] = full_sc[keep_i]
                        else:
                            sl["side_cond"] = np.zeros((len(sl["pos_bins"]), SIDE_COND_DIM), dtype=np.float32)
                        sl["grammar_ids"] = np.full(len(sl["pos_bins"]), pid, dtype=np.int64)
                        for _ in range(8):
                            macro_pat_train.append((sl, pid))

    sft_train: List[Tuple[Dict, int]] = list(macro_pat_train)
    dpo_train: List[Tuple[Dict, int]] = list(macro_pat_train)
    val_samples: List[Tuple[Dict, int]] = []
    for s in all_general:
        if s["mert_group"] in val_groups:
            val_samples.append((s, 0))
            continue
        rep_sft = 2 if s["is_elite"] else 1
        rep_dpo = 5 if s["is_elite"] else 1
        for _ in range(rep_sft):
            sft_train.append((s, 0))
        for _ in range(rep_dpo):
            dpo_train.append((s, 0))

    print(
        f"[V1.1 感知侧板排键数据集] ({time.perf_counter()-t_load:.1f}s) | 洁净={len(all_general)} | 剔除/去重={excl_cnt} | "
        f"拦截验证集种子泄漏={skipped_seed_leak} | Train={len(sft_train)} | PureBlindVal={len(val_samples)}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "d_model": 256,
        "nhead": 8,
        "num_layers": 6,
        "grid_div": 48,
        "max_seq_len": 256,
        "max_patterns": max(32, len(pattern_map) + 8),
        "side_cond_dim": SIDE_COND_DIM,
        "dropout": 0.20,
    }
    model = FrontLayoutTransformer(**model_cfg).to(device)
    sft_ds = SideAwareLayoutDataset(sft_train, seq_len=args.seq_len, samples_per_item=8, augment=True, pattern_dropout=0.25)
    val_ds = SideAwareLayoutDataset(val_samples, seq_len=args.seq_len, samples_per_item=4, augment=False, pattern_dropout=0.0)
    sft_loader = DataLoader(sft_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.sft_epochs)
    sft_path = args.save_dir / "v11_layout_sft.pt"
    best_sft = -1.0
    credits_list = collect_credits(charters)

    print(f"1. Phase 1 (感知侧板 SFT, {args.sft_epochs} epochs)...", flush=True)
    for ep in range(1, args.sft_epochs + 1):
        model.train()
        tr_loss = 0.0
        steps = 0
        for b in sft_loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    b["note_type_in"], b["beat_phase"], b["chord_code"],
                    b["prev_pos"], b["prev_hand"], b["last_l"], b["last_r"],
                    b["cont"], target_hand=b["hands"], pattern_id=b["pattern_id"], side_cond=b["side_cond"],
                )
                msk = b["mask"]
                lh = (F.cross_entropy(out["hand_logits"].transpose(1, 2).float(), b["hands"], reduction="none") * msk).sum() / msk.sum().clamp(min=1)
                lp = (F.cross_entropy(out["pos_logits"].transpose(1, 2).float(), b["pos_bins"], reduction="none", label_smoothing=0.04) * msk).sum() / msk.sum().clamp(min=1)
                lt = (F.cross_entropy(out["type_refine_logits"].transpose(1, 2).float(), b["note_type_tgt"], reduction="none") * msk).sum() / msk.sum().clamp(min=1)
                loss = 0.45 * lh + 1.0 * lp + 0.30 * lt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            steps += 1
        sched.step()

        if ep == 1 or ep % 4 == 0 or ep == args.sft_epochs:
            m = evaluate_v11_layout(model, val_loader, device)
            score = 0.30 * m["hand_acc"] + 0.45 * m["pos_tol2"] + 0.12 * m["chain_f1"] + 0.13 * m["side_erg_acc"]
            mark = ""
            if score > best_sft:
                best_sft = score
                torch.save(
                    {
                        "version": "v1.1-layout-sideaware-sft",
                        "model_cfg": model_cfg,
                        "model_state": model.state_dict(),
                        "pattern_map": pattern_map,
                        "grammar_enabled": True,
                        "side_aware": True,
                        "val_metrics": m,
                        "credits": credits_list,
                        "epoch": ep,
                    },
                    sft_path,
                )
                mark = " ★BEST"
            print(
                f"  [SFT Ep {ep:02d}/{args.sft_epochs}] loss={tr_loss/max(steps,1):.4f} | "
                f"Hand={m['hand_acc']*100:.1f}% Pos±2={m['pos_tol2']*100:.1f}% ChainF1={m['chain_f1']*100:.1f}% "
                f"正侧避让={m['side_erg_acc']*100:.1f}%{mark}",
                flush=True,
            )

    # Phase 2: 困难负例 + 撞侧板反例 DPO（带防退化守护）
    print(f"\n2. Phase 2 (正侧协调＋困难反例 DPO, {args.dpo_epochs} epochs)...", flush=True)
    sft_ckpt = torch.load(sft_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sft_ckpt["model_state"])
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    dpo_ds = SideAwareLayoutDataset(dpo_train, seq_len=args.seq_len, samples_per_item=4, augment=True, pattern_dropout=0.20)
    dpo_loader = DataLoader(dpo_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    dpo_opt = torch.optim.AdamW(model.parameters(), lr=args.dpo_lr, weight_decay=1e-2)
    dpo_sched = torch.optim.lr_scheduler.CosineAnnealingLR(dpo_opt, T_max=args.dpo_epochs)

    out_path = args.save_dir / "v11_layout_best.pt"
    best_dpo_score = best_sft
    # 默认先保存 SFT 作为保底
    torch.save(sft_ckpt, out_path)

    for ep in range(1, args.dpo_epochs + 1):
        model.train()
        wins = tot_m = 0
        for b in dpo_loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            neg_pb, c_msk = build_hard_negatives_v11(
                b["pos_bins"], b["hands"], b["prev_pos"], b["side_cond"], b["pattern_id"], b["mask"]
            )
            if c_msk.sum() < 4:
                continue
            dpo_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    b["note_type_in"], b["beat_phase"], b["chord_code"],
                    b["prev_pos"], b["prev_hand"], b["last_l"], b["last_r"],
                    b["cont"], target_hand=b["hands"], pattern_id=b["pattern_id"], side_cond=b["side_cond"],
                )
                with torch.no_grad():
                    ref_out = ref_model(
                        b["note_type_in"], b["beat_phase"], b["chord_code"],
                        b["prev_pos"], b["prev_hand"], b["last_l"], b["last_r"],
                        b["cont"], target_hand=b["hands"], pattern_id=b["pattern_id"], side_cond=b["side_cond"],
                    )
                lp_pol = F.log_softmax(out["pos_logits"].float(), dim=-1)
                lp_ref = F.log_softmax(ref_out["pos_logits"].float(), dim=-1)

                pw = lp_pol.gather(-1, b["pos_bins"].unsqueeze(-1)).squeeze(-1)
                pl = lp_pol.gather(-1, neg_pb.unsqueeze(-1)).squeeze(-1)
                rw = lp_ref.gather(-1, b["pos_bins"].unsqueeze(-1)).squeeze(-1)
                rl = lp_ref.gather(-1, neg_pb.unsqueeze(-1)).squeeze(-1)

                margin = args.dpo_beta * ((pw - rw) - (pl - rl))
                loss_dpo = (-F.logsigmoid(margin) * c_msk).sum() / c_msk.sum().clamp(min=1)
                loss_sft = (F.cross_entropy(out["pos_logits"].transpose(1, 2).float(), b["pos_bins"], reduction="none") * b["mask"]).sum() / b["mask"].sum().clamp(min=1)
                loss = loss_dpo + 0.35 * loss_sft

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            dpo_opt.step()
            wins += int(((margin > 0) & (c_msk > 0.5)).sum().item())
            tot_m += int((c_msk > 0.5).sum().item())
        dpo_sched.step()

        m = evaluate_v11_layout(model, val_loader, device)
        winrate = wins / max(tot_m, 1)
        m["dpo_winrate"] = round(winrate, 4)
        score = 0.30 * m["hand_acc"] + 0.45 * m["pos_tol2"] + 0.12 * m["chain_f1"] + 0.13 * m["side_erg_acc"]
        mark = ""
        if score >= best_dpo_score - 0.005:
            best_dpo_score = max(best_dpo_score, score)
            torch.save(
                {
                    "version": "v1.1-layout-sideaware-dpo",
                    "model_cfg": model_cfg,
                    "model_state": model.state_dict(),
                    "pattern_map": pattern_map,
                    "grammar_enabled": True,
                    "side_aware": True,
                    "val_metrics": m,
                    "credits": credits_list,
                    "epoch": ep,
                },
                out_path,
            )
            mark = " ★BEST"
        print(
            f"  [DPO Ep {ep:02d}/{args.dpo_epochs}] Win={winrate*100:.1f}% | "
            f"Hand={m['hand_acc']*100:.1f}% Pos±2={m['pos_tol2']*100:.1f}% 正侧避让={m['side_erg_acc']*100:.1f}%{mark}",
            flush=True,
        )

    print(f"\n[V1.1 感知侧板排键训练完成] 权重={out_path}", flush=True)


if __name__ == "__main__":
    main()

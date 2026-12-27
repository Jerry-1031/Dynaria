"""Dynamix V0.8 阶段一训练脚本：Reb精确小数定数 + Bass/Lead无鼓感知 + 1/12三连音与1/32爆发强化 + CFG无分类器引导。

针对 210 BPM 谱师精修对照拆解出的 5 大核心痛点全面重构：
1. 10维宏观特征（新增 Bass 局部冲击、Bass/Other 归一化起音包络、无鼓段 Bass/Lead 接管标志），
   配合 GPU 端「15% 随机衰减鼓组」与「人声抖动」增强，根治电子 Bass 段与无鼓 Lead 段失聪、减少人声残响误采。
2. 细粒度节拍权重：对真实 1/12 三连音（phase%12∈{4,8}）给予 1.75x 召回加权，对高速 1/16~1/32 连打给予 1.35x 加权，
   且休止呼吸权重仅加在真正「前后均留白」的乐句断点，绝不误杀 12 分三连音与 32 分连打！
3. 清脆 Hold 放手边界：将 hold_pw 从 2.2 降至 1.35，并在真实 Hold 结束后的 2 帧给予 2.2x 放手收口惩罚，
   根治 V0.5 长条过长（0.36 bar → 0.21 bar）与黄条塞黄条倾向。
4. 945 张 Reb+2025 精确小数定数 + 15% CFG 条件 Dropout + 79 张权威正样本池 2x 加权 + 自动剔除 44 张反例/变速/愚人节谱。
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

from scripts.train_v04_onset import _tolerant_f1, load_v04_dataset, set_seed, split_by_song
from src.credits import collect_credits
from src.front_features import compute_macro_features
from src.model_v05_onset import FrontOnsetV05


def build_v08_targets(front_labels: np.ndarray, grid_div: int = 48) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """构建 V0.8 监督目标：
    - type_cls:    [T] int64   (0=BLANK, 1=NORMAL, 2=CHAIN, 3=HOLD_START)
    - hold_body:   [T] float32
    - frame_wt:    [T] float32 细粒度节拍与乐句呼吸权重（1/12三连音×1.75、高速连打×1.35、真断句空拍×1.8）
    - hold_rel_wt: [T] float32 Hold 放手收口权重（真实 Hold 结束后 2 帧权重 ×2.2，防止拖尾过长）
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
    # 1. 真乐句断点空拍（刚打完音符且接下来 4 格内也确实无音符）：加权 1.8x 学会呼吸刹车，同时绝不压制连打/三连音间隙！
    true_phrase_gap = (type_cls == 0) & (prev6 > 0) & (next4 == 0)
    frame_wt[true_phrase_gap] = 1.8

    # 2. 1/12 三连音真音符召回强化（phase % 12 in {4, 8}，对应 1/48 网格里的纯三连音格）
    phase = idx % grid_div
    is_triplet_phase = (phase % 12 == 4) | (phase % 12 == 8)
    frame_wt[(type_cls > 0) & is_triplet_phase] = 1.75

    # 3. 高速 1/16~1/32 连打与碎红音符强化（前 3 格内已有音符）
    prev3 = csum[idx] - csum[np.maximum(0, idx - 3)]
    is_fast_run = (type_cls > 0) & (prev3 > 0) & (~is_triplet_phase)
    frame_wt[is_fast_run] = np.maximum(frame_wt[is_fast_run], 1.35)

    # 4. Hold 放手收口边界权重：真实 Hold 结束后的 1~2 帧强制拉回 0，杜绝拖尾过长
    hold_rel_wt = np.ones(t_len, dtype=np.float32)
    hb_bool = hold_body > 0.5
    if t_len > 2:
        ended_1 = (~hb_bool[1:]) & hb_bool[:-1]
        hold_rel_wt[1:][ended_1] = 2.2
        ended_2 = (~hb_bool[2:]) & (~hb_bool[1:-1]) & hb_bool[:-2]
        hold_rel_wt[2:][ended_2] = 1.8

    return type_cls, hold_body, frame_wt, hold_rel_wt


class FastOnsetDatasetV08(Dataset):
    """V0.8 10维宏观特征 + 15% CFG 条件 Dropout 高速切片数据集。"""

    def __init__(
        self,
        items: List[Dict],
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        window_steps: int = 768,
        samples_per_chart: int = 8,
        style_dropout: float = 0.30,
        cfg_dropout: float = 0.15,
    ) -> None:
        self.items = items
        self.mert_bank = mert_bank
        self.window_steps = window_steps
        self.samples_per_chart = samples_per_chart
        self.style_dropout = style_dropout
        self.cfg_dropout = cfg_dropout

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_chart

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx % len(self.items)]
        stems = it["features"]         # [T, 4, 78] float16
        macro = it["macro10"]          # [T, 10] float32
        tcls = it["type_cls"]          # [T] int64
        hbody = it["hold_body"]        # [T] float32
        fwt = it["frame_wt"]           # [T] float32
        hrwt = it["hold_rel_wt"]       # [T] float32
        fcount = it["front_count"]     # [T] int64
        grid_div = it["grid_div"]
        total_t = stems.shape[0]

        mert_seq, _ = self.mert_bank[it["song_id"]]
        m_idx_full = it["mert_indices"]

        if total_t <= self.window_steps:
            start = 0
            pad = self.window_steps - total_t
            x_s = np.pad(stems, ((0, pad), (0, 0), (0, 0)))
            x_g = np.pad(macro, ((0, pad), (0, 0)))
            y_c = np.pad(tcls, (0, pad), constant_values=0)
            y_h = np.pad(hbody, (0, pad), constant_values=0.0)
            y_w = np.pad(fwt, (0, pad), constant_values=1.0)
            y_hw = np.pad(hrwt, (0, pad), constant_values=1.0)
            fc = np.pad(fcount, (0, pad), constant_values=0)
            m_idx = np.pad(m_idx_full, (0, pad), mode="edge")
        else:
            start = random.randint(0, total_t - self.window_steps)
            end = start + self.window_steps
            x_s = stems[start:end]
            x_g = macro[start:end]
            y_c = tcls[start:end]
            y_h = hbody[start:end]
            y_w = fwt[start:end]
            y_hw = hrwt[start:end]
            fc = fcount[start:end]
            m_idx = m_idx_full[start:end]

        x_m = mert_seq[m_idx]
        beat_phase = (np.arange(start, start + self.window_steps, dtype=np.int64)) % grid_div
        style_id = 0 if random.random() < self.style_dropout else it["style_id"]

        # 15% CFG 条件 Dropout（将 diff_norm / density_norm 置零），让推理支持精确 CFG 难度引导
        if random.random() < self.cfg_dropout:
            scal = [0.0, 0.0]
        else:
            scal = [it["diff_norm"], it["density_norm"]]

        return {
            "stem_feats": torch.from_numpy(x_s.copy()),
            "mert_feats": torch.from_numpy(x_m.copy()),
            "macro_feats": torch.from_numpy(x_g.copy()),
            "beat_phase": torch.from_numpy(beat_phase),
            "type_cls": torch.from_numpy(y_c.copy()),
            "hold_body": torch.from_numpy(y_h.copy()),
            "frame_wt": torch.from_numpy(y_w.copy()),
            "hold_rel_wt": torch.from_numpy(y_hw.copy()),
            "front_count": torch.from_numpy(fc.copy()),
            "scalars": torch.tensor(scal, dtype=torch.float32),
            "style_id": torch.tensor(style_id, dtype=torch.long),
        }


@torch.no_grad()
def infer_v08_song(
    model: FrontOnsetV05,
    it: Dict,
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    stems = it["features"]
    macro = it["macro10"]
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


def evaluate_v08_val(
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
        tp, _, cp = infer_v08_song(model, it, mert_bank, device, window_steps=window_steps)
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
    trip_tp = trip_fn = 0

    for p_arr, tp, tc, cp, fc, gd in zip(all_p_any, all_tp, all_t_cls, all_cp, all_fc, gds):
        pred = (p_arr >= best_th) & (p_arr >= np.roll(p_arr, 1)) & (p_arr >= np.roll(p_arr, -1))
        total_pred_cnt += int(pred.sum())
        if pred.any():
            sub_cls = tp[pred, 1:4].argmax(axis=-1) + 1
            chain_pred_cnt += int((sub_cls == 2).sum())
            hold_pred_cnt += int((sub_cls == 3).sum())

        # 专门监控 1/12 三连音召回率！
        idx = np.arange(len(tc))
        is_trip = ((idx % gd) % 12 == 4) | ((idx % gd) % 12 == 8)
        true_trip = (tc > 0) & is_trip
        if true_trip.any():
            pred_near = pred | np.roll(pred, 1) | np.roll(pred, -1)
            trip_tp += int((true_trip & pred_near).sum())
            trip_fn += int((true_trip & ~pred_near).sum())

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
    hold_pct = hold_pred_cnt / max(total_pred_cnt, 1) * 100.0
    chain_pct = chain_pred_cnt / max(total_pred_cnt, 1) * 100.0
    score = 0.65 * best_f1 + 0.25 * max(0.0, mean_corr) + 0.05 * chord_f1 + 0.05 * trip_rec
    return {
        "f1": round(best_f1, 4),
        "precision": round(best_pr, 4),
        "recall": round(best_rc, 4),
        "best_th": best_th,
        "bar_corr": round(mean_corr, 4),
        "chord_f1": round(chord_f1, 4),
        "triplet_recall": round(trip_rec, 4),
        "hold_pct": round(hold_pct, 2),
        "chain_pct": round(chain_pct, 2),
        "score": round(score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.8 阶段一采音与密度底座")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--elite-config", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--elite-repeat", type=int, default=2)
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--out-name", type=str, default="v08_onset_best.pt")
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--samples-per-chart", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    elite_ids: set[str] = set()
    if args.elite_config and args.elite_config.exists():
        edata = json.loads(args.elite_config.read_text(encoding="utf-8"))
        elite_ids = {str(x.get("id", "")) for x in edata.get("elite_charts", []) if x.get("id")}

    print("正在加载全量洁净缓存 + 945张Reb/2025精确小数定数 + V0.8 10维Bass/Lead宏观特征...", flush=True)
    t_load = time.perf_counter()
    items, mert_bank, style_map = load_v04_dataset(args.feat_dir, args.mert_dir, use_exclude_list=True)
    for it in items:
        it["macro10"] = compute_macro_features(it["features"], grid_div=it["grid_div"], macro_dim=10)
        tc, hb, fw, hrw = build_v08_targets(it["front_labels"], grid_div=it["grid_div"])
        it["type_cls"] = tc
        it["hold_body"] = hb
        it["frame_wt"] = fw
        it["hold_rel_wt"] = hrw
        cid = f"{it['song_id']}__{it['difficulty_name']}"
        it["is_elite"] = cid in elite_ids

    credits_list = collect_credits([it["charter"] for it in items])
    train_items_raw, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)

    # 权威 79 张正样本池在训练集内加权 2x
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
        f"加载完成 ({time.perf_counter()-t_load:.1f}s) | 原始训练={len(train_items_raw)} (含权威池{elite_tr_cnt}张×{args.elite_repeat} -> {len(train_items)}单元) | 盲测={len(val_items)} 张",
        flush=True,
    )

    train_ds = FastOnsetDatasetV08(
        train_items,
        mert_bank,
        window_steps=args.window_steps,
        samples_per_chart=args.samples_per_chart,
        cfg_dropout=0.15,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "num_stems": 4,
        "feat_per_stem": 78,
        "mert_dim": 768,
        "macro_dim": 10,
        "hidden_dim": 320,
        "grid_div": items[0]["grid_div"],
        "max_styles": max(256, len(style_map) + 32),
        "num_tf_layers": 4,
        "dropout": 0.25,
    }
    model = FrontOnsetV05(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"V0.8 阶段一模型参数量: {n_params/1e6:.2f}M | macro_dim=10 | CFG=15% | BF16={use_bf16}", flush=True)

    # 4类均衡权重：轻提 CHAIN 召回 (1.95->2.05)，微收 HOLD_START 偏置 (2.15->1.85) + hold_pw (2.2->1.35) 杜绝过长黄条
    cls_weights = torch.tensor([1.0, 1.55, 2.05, 1.85], dtype=torch.float32, device=device)
    chord_weights = torch.tensor([1.0, 2.2, 3.8], dtype=torch.float32, device=device)
    hold_pw = torch.tensor([1.35], dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    out_path = args.save_dir / args.out_name
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_ce = tr_bud = tr_hb = 0.0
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

            # V0.8 GPU 端反鼓组依赖 + 抗人声残响在线增强
            bsz = x_s.shape[0]
            gain = torch.empty((bsz, 1, 4, 1), device=device).uniform_(0.88, 1.12)
            # 15% 概率随机衰减鼓组（stem 0），逼迫模型从 bass(1) 和 other(3) 读取真实瞬态！
            drum_drop = (torch.rand((bsz, 1, 1, 1), device=device) < 0.15)
            gain[:, :, 0:1, :] = torch.where(drum_drop, gain[:, :, 0:1, :] * 0.25, gain[:, :, 0:1, :])
            # 独立人声增益扰动 [0.55, 1.35]，抑制对人声/FX混响瞬态的误采
            gain[:, :, 2:3, :] = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.55, 1.35)
            x_s = x_s * gain + torch.randn_like(x_s) * 0.02
            x_m = x_m + torch.randn_like(x_m) * 0.025

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_s, x_m, x_g, bp, sc, st)

                # 1. 互斥 4 类 Focal CE + 1/12三连音/1/32连打/真断句权重
                t_logits = out["type_logits"].float()
                ce_raw = F.cross_entropy(t_logits.transpose(1, 2), yc, weight=cls_weights, reduction="none")
                probs = torch.softmax(t_logits, dim=-1)
                pt = probs.gather(-1, yc.unsqueeze(-1)).squeeze(-1).clamp(min=1e-4)
                focal_ce = ((1.0 - pt).pow(1.5) * ce_raw * yw).mean()

                # 2. 半小节（24格）物量预算一致性 Loss
                p_any = 1.0 - probs[:, :, 0]
                t_any = (yc > 0).float()
                half_bars = p_any.shape[1] // 24
                pred_hb_cnt = p_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                true_hb_cnt = t_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                budget_loss = F.smooth_l1_loss(pred_hb_cnt, true_hb_cnt) / 6.0

                # 3. HOLD_BODY 延伸 Loss + 放手收口边界加权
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
                p_ch_nbr = torch.maximum(nbr_left, nbr_right)
                iso_chain_loss = (p_ch * (1.0 - p_ch_nbr)).mean()

                loss = focal_ce + 0.35 * budget_loss + 0.25 * hb_loss + 0.20 * chord_loss + 0.25 * iso_chain_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_ce += float(focal_ce.detach().item())
            tr_bud += float(budget_loss.detach().item())
            tr_hb += float(hb_loss.detach().item())
            steps += 1

        scheduler.step()
        tr_ce /= max(steps, 1)
        tr_bud /= max(steps, 1)

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            m = evaluate_v08_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=45)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                torch.save(
                    {
                        "version": "v0.8-onset",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "style_map": style_map,
                        "credits": credits_list,
                        "val_metrics": m,
                        "best_th": m["best_th"],
                        "cfg_enabled": True,
                        "epoch": epoch,
                    },
                    out_path,
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:5.0f}s) | ce={tr_ce:.3f} bud={tr_bud:.3f} | "
                f"盲测F1={m['f1']*100:5.1f}% (P={m['precision']*100:4.1f}% R={m['recall']*100:4.1f}%) | "
                f"密度r={m['bar_corr']:.3f} | 12分R={m['triplet_recall']*100:4.1f}% | Hold={m['hold_pct']:4.1f}% Chain={m['chain_pct']:4.1f}%{mark}",
                flush=True,
            )

    ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    full_m = evaluate_v08_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=len(val_items))
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th"] = full_m["best_th"]
    torch.save(ckpt, out_path)

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\n=== V0.8 阶段一全量 {len(val_items)} 张盲测成绩 ===", flush=True)
    print(
        f"  正面踩音 F1 (±25ms): {full_m['f1']*100:.1f}% (P={full_m['precision']*100:.1f}%, R={full_m['recall']*100:.1f}%, 最优阈值={full_m['best_th']})",
        flush=True,
    )
    print(
        f"  段落密度 r={full_m['bar_corr']:.3f} | 1/12三连音召回={full_m['triplet_recall']*100:.1f}% | "
        f"Hold={full_m['hold_pct']:.1f}% | Chain={full_m['chain_pct']:.1f}% | 多押F1={full_m['chord_f1']*100:.1f}%",
        flush=True,
    )
    print(f"  总耗时 {(time.perf_counter()-t0)/60:.1f} 分钟 | GPU峰值显存 {peak_gb:.2f}GB | 权重: {out_path}", flush=True)


if __name__ == "__main__":
    main()

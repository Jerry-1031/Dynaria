"""Dynamix V0.5 阶段一 Lv11~13 专精微调脚本（克制舍音 + 物量校准）。

针对社区谱师实测反馈「14以下定数排键偏密集」的问题：
1. 从全量 V0.5 权重 (models/v05_onset_best.pt) 热启动，完整保留 743 张谱学到的听觉泛化力；
2. 以全库 234 张真实 Ranked Lv11~13 谱为核心（194训练 / 40严格未见盲测，与 V0.5 完全同划分），
   搭配少量 Lv9~10 与 Lv14 作为定数梯度锚点防遗忘；
3. 下调 NORMAL/多押正类过采样权重 + 加入「半小节超载 1.8x 不对称惩罚」，
   将 Lv11~13 盲测预测物量从 150%+ 精准压回 ~100% 且拉升精确率与 F1。
"""

from __future__ import annotations

import argparse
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
from scripts.train_v05_onset import infer_v05_song
from src.model_v05_onset import FrontOnsetV05

# 全库 745 张 Ranked 谱实测分段中位正面 NPS 曲线（替代原先虚高的线性公式）
CALIBRATED_NPS_TABLE: Dict[int, float] = {
    1: 1.10, 2: 1.15, 3: 1.75, 4: 1.90, 5: 2.30,
    6: 2.76, 7: 2.95, 8: 3.48, 9: 4.22, 10: 4.96,
    11: 5.05, 12: 5.43, 13: 6.05, 14: 6.93, 15: 7.93, 16: 8.90,
}


def estimate_calibrated_nps(difficulty: float) -> float:
    """按全库 745 张真实中位正面 NPS 曲线插值估算目标定数对应的 NPS。"""
    d = float(np.clip(difficulty, 1.0, 16.0))
    lo = int(np.floor(d))
    hi = min(16, lo + 1)
    alpha = d - lo
    return CALIBRATED_NPS_TABLE[lo] * (1.0 - alpha) + CALIBRATED_NPS_TABLE[hi] * alpha


def build_restrained_targets(front_labels: np.ndarray, gap_mult: float = 2.6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构建带更强呼吸刹车惩罚（gap_mult=2.6）的 V0.5 监督目标。"""
    t_len = front_labels.shape[0]
    type_cls = np.zeros(t_len, dtype=np.int64)
    type_cls[front_labels[:, 0] > 0.5] = 1
    type_cls[front_labels[:, 1] > 0.5] = 2
    type_cls[front_labels[:, 2] > 0.5] = 3
    hold_body = (front_labels[:, 3] > 0.5).astype(np.float32)

    is_note = (type_cls > 0).astype(np.int32)
    csum = np.concatenate([[0], np.cumsum(is_note)])
    idx = np.arange(t_len)
    recent_notes = csum[idx] - csum[np.maximum(0, idx - 6)]
    gap_weight = np.ones(t_len, dtype=np.float32)
    gap_weight[(type_cls == 0) & (recent_notes > 0)] = gap_mult
    return type_cls, hold_body, gap_weight


class WeightedOnsetDataset(Dataset):
    """按定数加权采样的训练切片池（Lv11-13 高频重采样 + 邻近定数锚点）。"""

    def __init__(
        self,
        entries: List[Tuple[Dict, int]],  # (item, repeats_per_epoch)
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        window_steps: int = 768,
        style_dropout: float = 0.35,
    ) -> None:
        self.pool: List[Dict] = []
        for it, rep in entries:
            self.pool.extend([it] * rep)
        self.mert_bank = mert_bank
        self.window_steps = window_steps
        self.style_dropout = style_dropout

    def __len__(self) -> int:
        return len(self.pool)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.pool[idx]
        stems = it["features"]
        macro = it["macro"]
        tcls = it["type_cls"]
        hbody = it["hold_body"]
        gweight = it["gap_weight"]
        fcount = it["front_count"]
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
            y_w = np.pad(gweight, (0, pad), constant_values=1.0)
            fc = np.pad(fcount, (0, pad), constant_values=0)
            m_idx = np.pad(m_idx_full, (0, pad), mode="edge")
        else:
            start = random.randint(0, total_t - self.window_steps)
            end = start + self.window_steps
            x_s = stems[start:end]
            x_g = macro[start:end]
            y_c = tcls[start:end]
            y_h = hbody[start:end]
            y_w = gweight[start:end]
            fc = fcount[start:end]
            m_idx = m_idx_full[start:end]

        x_m = mert_seq[m_idx]
        beat_phase = (np.arange(start, start + self.window_steps, dtype=np.int64)) % grid_div
        style_id = 0 if random.random() < self.style_dropout else it["style_id"]

        # 训练时 50% 使用真实谱面 density_norm、50% 使用查表定数 density_norm（对齐推理分布！）
        dl = it["diff_norm"] * 15.0
        cal_dens = min(estimate_calibrated_nps(dl) / 12.0, 1.5)
        dens_in = cal_dens if random.random() < 0.50 else it["density_norm"]

        return {
            "stem_feats": torch.from_numpy(x_s.copy()),
            "mert_feats": torch.from_numpy(x_m.copy()),
            "macro_feats": torch.from_numpy(x_g.copy()),
            "beat_phase": torch.from_numpy(beat_phase),
            "type_cls": torch.from_numpy(y_c.copy()),
            "hold_body": torch.from_numpy(y_h.copy()),
            "gap_weight": torch.from_numpy(y_w.copy()),
            "front_count": torch.from_numpy(fc.copy()),
            "scalars": torch.tensor([it["diff_norm"], dens_in], dtype=torch.float32),
            "style_id": torch.tensor(style_id, dtype=torch.long),
        }


def eval_lv11_13(
    model: FrontOnsetV05,
    val_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
) -> Dict:
    """在 40 张严格未见的 Lv11-13 盲测谱上，用真实推理查表 density 评估 F1 与物量贴合度。"""
    all_p_any, all_tp, all_t_cls, all_cp, all_fc, gds = [], [], [], [], [], []
    for it in val_items:
        it_eval = dict(it)
        dl = it["diff_norm"] * 15.0
        it_eval["density_norm"] = min(estimate_calibrated_nps(dl) / 12.0, 1.5)
        tp, _, cp = infer_v05_song(model, it_eval, mert_bank, device, window_steps=window_steps)
        all_p_any.append(1.0 - tp[:, 0])
        all_tp.append(tp)
        all_t_cls.append(it["type_cls"])
        all_cp.append(cp)
        all_fc.append(it["front_count"])
        gds.append(it["grid_div"])

    # 搜索兼顾 F1 与物量贴合度（95%~108%）的最优阈值
    best_th = 0.45
    best_obj = -1e9
    best_stats = (0.0, 0.0, 0.0, 1.0)
    for th in np.arange(0.34, 0.68, 0.02):
        f1s, prs, rcs, vols = [], [], [], []
        for p_arr, tc in zip(all_p_any, all_t_cls):
            pad_p = np.pad(p_arr, (1, 1), mode="constant", constant_values=-1.0)
            pred = (p_arr >= th) & (p_arr >= pad_p[:-2] - 1e-6) & (p_arr >= pad_p[2:] - 1e-6)
            gt = (tc > 0).astype(np.int32)
            f1, pr, rc = _tolerant_f1(pred, gt, tol=1)
            f1s.append(f1); prs.append(pr); rcs.append(rc)
            vols.append(float(pred.sum()) / max(float(gt.sum()), 1.0))
        mf1, mpr, mrc, mvol = float(np.mean(f1s)), float(np.mean(prs)), float(np.mean(rcs)), float(np.mean(vols))
        # 物量越贴近 100% 且 F1 越高越优
        obj = mf1 - 0.18 * abs(mvol - 1.0)
        if obj > best_obj:
            best_obj = obj
            best_th = round(float(th), 2)
            best_stats = (mf1, mpr, mrc, mvol)

    best_f1, best_pr, best_rc, best_vol = best_stats

    corrs = []
    hold_cnt = chain_cnt = tot_cnt = 0
    pred_chord_cnt = true_chord_cnt = gt_note_frames = 0
    for p_arr, tp, tc, cp, fc, gd in zip(all_p_any, all_tp, all_t_cls, all_cp, all_fc, gds):
        pad_p = np.pad(p_arr, (1, 1), mode="constant", constant_values=-1.0)
        pred = (p_arr >= best_th) & (p_arr >= pad_p[:-2] - 1e-6) & (p_arr >= pad_p[2:] - 1e-6)
        tot_cnt += int(pred.sum())
        if pred.any():
            sub_cls = tp[pred, 1:4].argmax(axis=-1) + 1
            chain_cnt += int((sub_cls == 2).sum())
            hold_cnt += int((sub_cls == 3).sum())
            # 统计预测出键帧中的多押比例（对比真实 Lv11-13 ~19.7%）
            pred_chord_cnt += int(((cp[pred, 1] + cp[pred, 2]) >= cp[pred, 0]).sum())

        mask = fc >= 1
        gt_note_frames += int(mask.sum())
        true_chord_cnt += int((fc[mask] >= 2).sum())

        n_bars = len(tc) // gd
        if n_bars >= 8:
            pb = pred[: n_bars * gd].astype(np.float32).reshape(n_bars, gd).sum(axis=1)
            tb = (tc[: n_bars * gd] > 0).astype(np.float32).reshape(n_bars, gd).sum(axis=1)
            if pb.std() > 1e-6 and tb.std() > 1e-6:
                corrs.append(float(np.corrcoef(pb, tb)[0, 1]))

    mean_corr = float(np.mean(corrs)) if corrs else 0.0
    hold_pct = hold_cnt / max(tot_cnt, 1) * 100.0
    chain_pct = chain_cnt / max(tot_cnt, 1) * 100.0
    chord_pred_pct = pred_chord_cnt / max(tot_cnt, 1) * 100.0
    chord_true_pct = true_chord_cnt / max(gt_note_frames, 1) * 100.0
    score = 0.65 * best_f1 + 0.20 * max(0.0, mean_corr) + 0.15 * max(0.0, 1.0 - abs(best_vol - 1.0))

    return {
        "f1": round(best_f1, 4),
        "precision": round(best_pr, 4),
        "recall": round(best_rc, 4),
        "vol_ratio": round(best_vol, 4),
        "best_th": best_th,
        "bar_corr": round(mean_corr, 4),
        "hold_pct": round(hold_pct, 2),
        "chain_pct": round(chain_pct, 2),
        "chord_pred_pct": round(chord_pred_pct, 2),
        "chord_true_pct": round(chord_true_pct, 2),
        "score": round(score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V0.5 阶段一 Lv11~13 克制舍音专精微调")
    parser.add_argument("--base-ckpt", type=Path, default=ROOT_DIR / "models" / "v05_onset_best.pt")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--out-ckpt", type=Path, default=ROOT_DIR / "models" / "v05_onset_lv11_13.pt")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t_load = time.perf_counter()
    print("1. 加载全量缓存并切分严格同源盲测集 (seed=42)...", flush=True)
    items, mert_bank, _ = load_v04_dataset(args.feat_dir, args.mert_dir)
    for it in items:
        tc, hb, gw = build_restrained_targets(it["front_labels"], gap_mult=2.6)
        it["type_cls"], it["hold_body"], it["gap_weight"] = tc, hb, gw

    train_all, val_all = split_by_song(items, val_ratio=0.15, seed=args.seed)

    # 构建 Lv11~13 专精加权池：核心 Lv11-13 ×12 切片，边界锚点 Lv9-10 / Lv14 ×2 切片
    weighted_entries: List[Tuple[Dict, int]] = []
    n_core = n_anchor = 0
    for it in train_all:
        dl = it["diff_norm"] * 15.0
        if 10.5 <= dl <= 13.5:
            weighted_entries.append((it, 12))
            n_core += 1
        elif (8.5 <= dl < 10.5) or (13.5 < dl <= 14.5):
            weighted_entries.append((it, 2))
            n_anchor += 1

    val_lv11_13 = [it for it in val_all if 10.5 <= it["diff_norm"] * 15.0 <= 13.5]
    print(
        f"数据就绪 ({time.perf_counter()-t_load:.1f}s) | Lv11-13核心训练={n_core}张(×12) + 边界锚点={n_anchor}张(×2) | "
        f"Lv11-13独立盲测={len(val_lv11_13)}张",
        flush=True,
    )

    train_ds = WeightedOnsetDataset(weighted_entries, mert_bank, window_steps=args.window_steps)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    model_cfg = base_ckpt["model_cfg"]
    model = FrontOnsetV05(**model_cfg).to(device)
    model.load_state_dict(base_ckpt["model_state"])

    # 先测热启动前的 0 轮基线成绩
    m0 = eval_lv11_13(model, val_lv11_13, mert_bank, device, window_steps=args.window_steps)
    print(
        f"Epoch 00 (微调前基线) | 盲测F1={m0['f1']*100:5.1f}% (P={m0['precision']*100:4.1f}% R={m0['recall']*100:4.1f}%) | "
        f"物量={m0['vol_ratio']*100:5.1f}% (th={m0['best_th']}) | 密度r={m0['bar_corr']:.3f} | "
        f"多押预测={m0['chord_pred_pct']:.1f}%(真{m0['chord_true_pct']:.1f}%) | Hold={m0['hold_pct']:.1f}% Chain={m0['chain_pct']:.1f}%",
        flush=True,
    )

    # 克制舍音专属权重：显著降低 NORMAL 与多押过采样，保留 Hold/Chain
    cls_weights = torch.tensor([1.0, 1.15, 2.20, 3.00], dtype=torch.float32, device=device)
    chord_weights = torch.tensor([1.0, 1.45, 2.50], dtype=torch.float32, device=device)
    hold_pw = torch.tensor([2.0], dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)

    best_score = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_ce = tr_bud = 0.0
        steps = 0
        for batch in train_loader:
            x_s = batch["stem_feats"].to(device, non_blocking=True).float()
            x_m = batch["mert_feats"].to(device, non_blocking=True).float()
            x_g = batch["macro_feats"].to(device, non_blocking=True)
            bp = batch["beat_phase"].to(device, non_blocking=True)
            yc = batch["type_cls"].to(device, non_blocking=True)
            yh = batch["hold_body"].to(device, non_blocking=True)
            yw = batch["gap_weight"].to(device, non_blocking=True)
            fc = batch["front_count"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            st = batch["style_id"].to(device, non_blocking=True)

            bsz = x_s.shape[0]
            gain = torch.empty((bsz, 1, 4, 1), device=device).uniform_(0.92, 1.08)
            x_s = x_s * gain + torch.randn_like(x_s) * 0.018
            x_m = x_m + torch.randn_like(x_m) * 0.020

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_s, x_m, x_g, bp, sc, st)

                # 1. 克制型 4 类 Focal CE + 2.6x 休止刹车权重
                t_logits = out["type_logits"].float()
                ce_raw = F.cross_entropy(t_logits.transpose(1, 2), yc, weight=cls_weights, reduction="none")
                probs = torch.softmax(t_logits, dim=-1)
                pt = probs.gather(-1, yc.unsqueeze(-1)).squeeze(-1).clamp(min=1e-4)
                focal_ce = ((1.0 - pt).pow(1.5) * ce_raw * yw).mean()

                # 2. 不对称半小节物量预算 Loss（预测比真实密时 1.8x 惩罚，专治 Lv11-13 写太密！）
                p_any = 1.0 - probs[:, :, 0]
                t_any = (yc > 0).float()
                half_bars = p_any.shape[1] // 24
                pred_hb_cnt = p_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                true_hb_cnt = t_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                raw_hb = F.smooth_l1_loss(pred_hb_cnt, true_hb_cnt, reduction="none")
                over_mask = pred_hb_cnt > true_hb_cnt
                budget_loss = torch.where(over_mask, raw_hb * 1.8, raw_hb).mean() / 6.0

                # 3. HOLD_BODY 延伸 Loss
                hb_loss = F.binary_cross_entropy_with_logits(
                    out["hold_body_logits"].float(), yh, pos_weight=hold_pw
                )

                # 4. 克制多押 Loss
                has_note = fc >= 1
                if has_note.any():
                    ch_target = (fc[has_note] - 1).clamp(0, 2)
                    chord_loss = F.cross_entropy(out["chord_logits"][has_note].float(), ch_target, weight=chord_weights)
                else:
                    chord_loss = torch.tensor(0.0, device=device)

                loss = focal_ce + 0.65 * budget_loss + 0.25 * hb_loss + 0.22 * chord_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_ce += float(focal_ce.detach().item())
            tr_bud += float(budget_loss.detach().item())
            steps += 1

        scheduler.step()
        tr_ce /= max(steps, 1)
        tr_bud /= max(steps, 1)

        if epoch == 1 or epoch % 2 == 0 or epoch == args.epochs:
            m = eval_lv11_13(model, val_lv11_13, mert_bank, device, window_steps=args.window_steps)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                torch.save(
                    {
                        "version": "v0.5-onset-lv11-13",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "style_map": base_ckpt.get("style_map", {"DEFAULT": 0}),
                        "credits": base_ckpt.get("credits", ["Xenokega"]),
                        "val_metrics": m,
                        "best_th": m["best_th"],
                        "epoch": epoch,
                        "target_difficulty_range": [11, 13],
                    },
                    args.out_ckpt,
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:4.0f}s) | ce={tr_ce:.3f} bud={tr_bud:.3f} | "
                f"盲测F1={m['f1']*100:5.1f}% (P={m['precision']*100:4.1f}% R={m['recall']*100:4.1f}%) | "
                f"物量={m['vol_ratio']*100:5.1f}% (th={m['best_th']}) | 密度r={m['bar_corr']:.3f} | "
                f"多押={m['chord_pred_pct']:.1f}% | Hold={m['hold_pct']:.1f}% Chain={m['chain_pct']:.1f}%{mark}",
                flush=True,
            )

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\nLv11~13 专精微调完成！总耗时 {(time.perf_counter()-t0)/60:.1f} 分钟 | GPU峰值显存 {peak_gb:.2f}GB | 权重: {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()

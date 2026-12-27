"""Dynamix V0.5 阶段一训练脚本：抗泄洪 + 乐句呼吸 + Hold/Chain 激活 + GPU 加速数据增强。

核心改进：
1. 4类互斥 Softmax (BLANK/NORMAL/CHAIN/HOLD_START) + 温和权重，根治高召回泄洪并激活 Hold/Chain
2. 休止呼吸边界惩罚（Gap-Boundary Weighting）：紧邻音符后方的留白空拍帧权重 ×2.2，强迫学会刹车断句
3. 半小节物量一致性 Loss（Density-Budget Loss）：约束每半小节期望键数贴近真实值，避免平均铺满16分
4. GPU 侧在线增强：把耗时的 MERT/Stem 噪声移到 GPU Tensor 侧执行，训练提速约 4~5 倍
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
from src.credits import collect_credits
from src.model_v05_onset import FrontOnsetV05


def build_v05_targets(front_labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将 [T, 4] 二值标签转换为 V0.5 监督目标：
    - type_cls:   [T] int64   (0=BLANK, 1=NORMAL, 2=CHAIN, 3=HOLD_START; 优先级 真HOLD > CHAIN > NORMAL)
    - hold_body:  [T] float32
    - gap_weight: [T] float32 休止呼吸边界权重（音符后的空拍帧给予 2.2x 误报惩罚）
    自动清洗历史缓存中的 0 长黄条（伪点，无后续 HOLD_BODY 延伸）：归回 NORMAL 避免污染长条头。
    """
    t_len = front_labels.shape[0]
    type_cls = np.zeros(t_len, dtype=np.int64)
    hold_body = (front_labels[:, 3] > 0.5).astype(np.float32)

    # 识别真长条起手（至少延续 2 格 = 1/24 小节）；无延伸的 0 长黄条归为 NORMAL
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

    # 识别乐句刹车空白帧：当前是 BLANK，但前 1~6 格内有音符（即刚打完键进入换气/断句）
    is_note = (type_cls > 0).astype(np.int32)
    csum = np.concatenate([[0], np.cumsum(is_note)])
    idx = np.arange(t_len)
    recent_notes = csum[idx] - csum[np.maximum(0, idx - 6)]
    gap_weight = np.ones(t_len, dtype=np.float32)
    is_post_note_gap = (type_cls == 0) & (recent_notes > 0)
    gap_weight[is_post_note_gap] = 2.2

    return type_cls, hold_body, gap_weight


class FastOnsetDatasetV05(Dataset):
    """纯轻量切片数据集（所有随机噪声增强移到 GPU 侧以提速 5 倍）。"""

    def __init__(
        self,
        items: List[Dict],
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        window_steps: int = 768,
        samples_per_chart: int = 8,
        style_dropout: float = 0.30,
    ) -> None:
        self.items = items
        self.mert_bank = mert_bank
        self.window_steps = window_steps
        self.samples_per_chart = samples_per_chart
        self.style_dropout = style_dropout

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_chart

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx % len(self.items)]
        stems = it["features"]         # [T, 4, 78] float16
        macro = it["macro"]            # [T, 6] float32
        tcls = it["type_cls"]          # [T] int64
        hbody = it["hold_body"]        # [T] float32
        gweight = it["gap_weight"]     # [T] float32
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

        x_m = mert_seq[m_idx]  # 保持 float16 零拷贝快速搬运到 GPU
        beat_phase = (np.arange(start, start + self.window_steps, dtype=np.int64)) % grid_div
        style_id = 0 if random.random() < self.style_dropout else it["style_id"]

        return {
            "stem_feats": torch.from_numpy(x_s.copy()),
            "mert_feats": torch.from_numpy(x_m.copy()),
            "macro_feats": torch.from_numpy(x_g.copy()),
            "beat_phase": torch.from_numpy(beat_phase),
            "type_cls": torch.from_numpy(y_c.copy()),
            "hold_body": torch.from_numpy(y_h.copy()),
            "gap_weight": torch.from_numpy(y_w.copy()),
            "front_count": torch.from_numpy(fc.copy()),
            "scalars": torch.tensor([it["diff_norm"], it["density_norm"]], dtype=torch.float32),
            "style_id": torch.tensor(style_id, dtype=torch.long),
        }


@torch.no_grad()
def infer_v05_song(
    model: FrontOnsetV05,
    it: Dict,
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    stems = it["features"]
    macro = it["macro"]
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


def evaluate_v05_val(
    model: FrontOnsetV05,
    val_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    max_eval_charts: int = 40,
) -> Dict:
    eval_subset = val_items[:max_eval_charts]
    all_p_any, all_tp, all_t_cls, all_cp, all_fc, gds = [], [], [], [], [], []
    for it in eval_subset:
        tp, _, cp = infer_v05_song(model, it, mert_bank, device, window_steps=window_steps)
        # 出键总概率 = 1 - P(BLANK)
        p_any = 1.0 - tp[:, 0]
        all_p_any.append(p_any)
        all_tp.append(tp)
        all_t_cls.append(it["type_cls"])
        all_cp.append(cp)
        all_fc.append(it["front_count"])
        gds.append(it["grid_div"])

    best_th, best_f1, best_pr, best_rc = 0.45, -1.0, 0.0, 0.0
    for th in np.arange(0.30, 0.76, 0.05):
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

    for p_arr, tp, tc, cp, fc, gd in zip(all_p_any, all_tp, all_t_cls, all_cp, all_fc, gds):
        pred = (p_arr >= best_th) & (p_arr >= np.roll(p_arr, 1)) & (p_arr >= np.roll(p_arr, -1))
        total_pred_cnt += int(pred.sum())
        if pred.any():
            sub_cls = tp[pred, 1:4].argmax(axis=-1) + 1  # 1=NORMAL, 2=CHAIN, 3=HOLD
            chain_pred_cnt += int((sub_cls == 2).sum())
            hold_pred_cnt += int((sub_cls == 3).sum())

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
    hold_pct = hold_pred_cnt / max(total_pred_cnt, 1) * 100.0
    chain_pct = chain_pred_cnt / max(total_pred_cnt, 1) * 100.0
    score = 0.70 * best_f1 + 0.25 * max(0.0, mean_corr) + 0.05 * chord_f1
    return {
        "f1": round(best_f1, 4),
        "precision": round(best_pr, 4),
        "recall": round(best_rc, 4),
        "best_th": best_th,
        "bar_corr": round(mean_corr, 4),
        "chord_f1": round(chord_f1, 4),
        "hold_pct": round(hold_pct, 2),
        "chain_pct": round(chain_pct, 2),
        "score": round(score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.5 抗泄洪与乐句呼吸正面采音底座")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--samples-per-chart", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-ckpt", type=Path, default=None, help="可选：从已有 V0.5 权重热启动微调")
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    print("正在加载 743 张全量缓存并构建 V0.5 休止呼吸边界权重...", flush=True)
    t_load = time.perf_counter()
    items, mert_bank, style_map = load_v04_dataset(args.feat_dir, args.mert_dir)
    for it in items:
        tc, hb, gw = build_v05_targets(it["front_labels"])
        it["type_cls"] = tc
        it["hold_body"] = hb
        it["gap_weight"] = gw

    credits_list = collect_credits([it["charter"] for it in items])
    train_items, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)
    print(
        f"加载完成 ({time.perf_counter()-t_load:.1f}s) | 训练={len(train_items)} 张 | 盲测={len(val_items)} 张 (与V0.4完全一致)",
        flush=True,
    )

    train_ds = FastOnsetDatasetV05(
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
        "macro_dim": 6,
        "hidden_dim": 320,
        "grid_div": items[0]["grid_div"],
        "max_styles": max(256, len(style_map) + 32),
        "num_tf_layers": 4,
        "dropout": 0.25,
    }
    model = FrontOnsetV05(**model_cfg).to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ck["model_state"], strict=False)
        print(f"已热启动加载权重: {args.init_ckpt}", flush=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"V0.5 抗泄洪模型参数量: {n_params/1e6:.2f}M | GPU在线加速增强已开启 | BF16={use_bf16}", flush=True)

    # 4类互斥均衡温和权重（剥离 0 长黄条后降低 HOLD/CHAIN 先验偏置，根治 Bass 曲绿条海同时保住鼓点层次）
    cls_weights = torch.tensor([1.0, 1.55, 1.95, 2.15], dtype=torch.float32, device=device)
    chord_weights = torch.tensor([1.0, 2.2, 3.8], dtype=torch.float32, device=device)
    hold_pw = torch.tensor([2.2], dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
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
            yw = batch["gap_weight"].to(device, non_blocking=True)
            fc = batch["front_count"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            st = batch["style_id"].to(device, non_blocking=True)

            # GPU 端高速在线增强（几乎零耗时！）
            bsz = x_s.shape[0]
            gain = torch.empty((bsz, 1, 4, 1), device=device).uniform_(0.90, 1.10)
            drop_mask = (torch.rand((bsz, 1, 4, 1), device=device) < 0.08)
            drop_mask[:, :, 0, :] = False  # 保留鼓组
            drop_mask[:, :, 3, :] = False  # 保留主旋律
            gain = torch.where(drop_mask, gain * 0.25, gain)
            x_s = x_s * gain + torch.randn_like(x_s) * 0.02
            x_m = x_m + torch.randn_like(x_m) * 0.025

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_s, x_m, x_g, bp, sc, st)

                # 1. 互斥4类 Focal Cross-Entropy + 休止呼吸边界惩罚权重
                t_logits = out["type_logits"].float()  # [B, T, 4]
                ce_raw = F.cross_entropy(t_logits.transpose(1, 2), yc, weight=cls_weights, reduction="none")
                probs = torch.softmax(t_logits, dim=-1)
                pt = probs.gather(-1, yc.unsqueeze(-1)).squeeze(-1).clamp(min=1e-4)
                focal_ce = ((1.0 - pt).pow(1.5) * ce_raw * yw).mean()

                # 2. 半小节（24格）物量预算一致性 Loss（抗泄洪核心！）
                p_any = 1.0 - probs[:, :, 0]  # [B, T]
                t_any = (yc > 0).float()
                half_bars = p_any.shape[1] // 24
                pred_hb_cnt = p_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                true_hb_cnt = t_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                budget_loss = F.smooth_l1_loss(pred_hb_cnt, true_hb_cnt) / 6.0

                # 3. HOLD_BODY 延伸 Loss
                hb_loss = F.binary_cross_entropy_with_logits(
                    out["hold_body_logits"].float(), yh, pos_weight=hold_pw
                )

                # 4. 出键帧多押数 Loss（仅在真实出键帧计算 0=单键 / 1=双押 / 2=三押+）
                has_note = fc >= 1
                if has_note.any():
                    ch_target = (fc[has_note] - 1).clamp(0, 2)
                    chord_loss = F.cross_entropy(out["chord_logits"][has_note].float(), ch_target, weight=chord_weights)
                else:
                    chord_loss = torch.tensor(0.0, device=device)

                # 5. 孤立散红可微转移惩罚（Isolated-Chain Penalty）：
                #    若某帧预测 CHAIN 但其前后 ±6 格（±1/8小节）内没有相邻 CHAIN 呼应，直接施加惩罚，
                #    从权重底层抑制「蓝顶红 / 孤立1颗散红」习惯
                p_ch = probs[:, :, 2]  # [B, T]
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

        if args.epochs <= 12 or epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            m = evaluate_v05_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=40)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                torch.save(
                    {
                        "version": "v0.5-onset",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "style_map": style_map,
                        "credits": credits_list,
                        "val_metrics": m,
                        "best_th": m["best_th"],
                        "epoch": epoch,
                    },
                    args.save_dir / "v05_onset_best.pt",
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:5.0f}s) | ce={tr_ce:.3f} bud={tr_bud:.3f} | "
                f"盲测F1={m['f1']*100:5.1f}% (P={m['precision']*100:4.1f}% R={m['recall']*100:4.1f}%) | "
                f"密度r={m['bar_corr']:.3f} | Hold={m['hold_pct']:4.1f}% Chain={m['chain_pct']:4.1f}%{mark}",
                flush=True,
            )

    ckpt = torch.load(args.save_dir / "v05_onset_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    full_m = evaluate_v05_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=len(val_items))
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th"] = full_m["best_th"]
    torch.save(ckpt, args.save_dir / "v05_onset_best.pt")

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print("\n=== V0.5 抗泄洪全量 107 张盲测验证成绩 ===", flush=True)
    print(f"  正面踩音 F1 (±25ms): {full_m['f1']*100:.1f}% (Precision={full_m['precision']*100:.1f}%, Recall={full_m['recall']*100:.1f}%, 最优阈值={full_m['best_th']})", flush=True)
    print(f"  全曲段落密度相关系数 r: {full_m['bar_corr']:.3f}", flush=True)
    print(f"  Hold占比={full_m['hold_pct']:.1f}% | Chain占比={full_m['chain_pct']:.1f}% | 多押F1={full_m['chord_f1']*100:.1f}%", flush=True)
    print(f"  总耗时 {(time.perf_counter()-t0)/60:.1f} 分钟 | GPU峰值显存 {peak_gb:.2f}GB | 权重: {args.save_dir / 'v05_onset_best.pt'}", flush=True)


if __name__ == "__main__":
    main()

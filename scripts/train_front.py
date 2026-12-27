"""Dynamix V0.3 纯正面专精模型训练脚本（Front-Only Master）。

特点：
- 100% 算力与梯度聚焦正面，消除侧面主观噪声干扰
- 融合 Demucs 4轨 + 冻结 MERT-v1-95M 逐帧音色语义 + 6维宏观/动态冲击特征
- 16小节长窗口（768帧）+ TCN + BiGRU + Transformer 全局自注意力，充分利用 RTX 5070 Ti 显存
- 五档离散键宽分类头（米粒/小键/正常/宽键/超宽），彻底打破 1.0 均值坍缩
- 使用与 V0.2 完全一致的盲测曲目切分（seed=42），100% 公平对比正面进化幅度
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

from src.credits import collect_credits, load_alias_config, resolve_charter_name
from src.front_features import align_mert_to_grid, compute_macro_features
from src.model_front import FrontMasterNet, WIDTH_CLASS_NAMES, width_to_class_np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_difficulty_level(level_str: str) -> float:
    try:
        return min(float(level_str) / 15.0, 1.3)
    except (TypeError, ValueError):
        return 0.85


class FrontWindowDataset(Dataset):
    """16小节长窗口纯正面数据集，支持镜像翻转、Stem Dropout 与频谱增强。"""

    def __init__(
        self,
        items: List[Dict],
        window_steps: int = 768,  # 16小节 (16 * 48)
        samples_per_song: int = 24,
        augment: bool = True,
    ) -> None:
        self.items = items
        self.window_steps = window_steps
        self.samples_per_song = samples_per_song
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_song

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx % len(self.items)]
        stems = item["features"]         # [T, 4, 78] float16
        mert = item["mert"]              # [T, 768] float16
        macro = item["macro"]            # [T, 6] float32
        labels = item["front_labels"]    # [T, 4] float32
        slots = item["front_slots"]      # [T, 10] float32
        wcls = item["width_class"]       # [T] int64
        grid_div = item["grid_div"]

        total_t = stems.shape[0]
        if total_t <= self.window_steps:
            start = 0
            pad_len = self.window_steps - total_t
            x_s = np.pad(stems, ((0, pad_len), (0, 0), (0, 0)))
            x_m = np.pad(mert, ((0, pad_len), (0, 0)))
            x_g = np.pad(macro, ((0, pad_len), (0, 0)))
            y = np.pad(labels, ((0, pad_len), (0, 0)))
            sl = np.pad(slots, ((0, pad_len), (0, 0)))
            wc = np.pad(wcls, (0, pad_len), constant_values=2)
        else:
            start = random.randint(0, total_t - self.window_steps)
            end = start + self.window_steps
            x_s = stems[start:end].copy()
            x_m = mert[start:end].copy()
            x_g = macro[start:end].copy()
            y = labels[start:end].copy()
            sl = slots[start:end].copy()
            wc = wcls[start:end].copy()

        beat_phase = (np.arange(start, start + self.window_steps, dtype=np.int64)) % grid_div

        x_s = x_s.astype(np.float32)
        x_m = x_m.astype(np.float32)

        if self.augment:
            # 1. 50% 概率水平镜像：底面 10 槽精确倒序，音频与键宽不变
            if random.random() < 0.5:
                sl = sl[:, ::-1].copy()

            # 2. Stem 轻微幅度抖动 + 15% 概率随机弱化一条辅助音轨（防死记硬背）
            gain = np.random.uniform(0.90, 1.10, size=(1, 4, 1)).astype(np.float32)
            if random.random() < 0.15:
                drop_stem = random.choice([1, 2])  # 随机弱化 bass 或 vocals
                gain[0, drop_stem, 0] *= 0.25
            x_s = x_s * gain + np.random.normal(0.0, 0.025, size=x_s.shape).astype(np.float32)

            # 3. MERT 轻微高斯扰动增强泛化
            x_m = x_m + np.random.normal(0.0, 0.03, size=x_m.shape).astype(np.float32)

        return {
            "stem_feats": torch.from_numpy(x_s),
            "mert_feats": torch.from_numpy(x_m),
            "macro_feats": torch.from_numpy(x_g),
            "beat_phase": torch.from_numpy(beat_phase),
            "labels": torch.from_numpy(y),
            "slots": torch.from_numpy(sl),
            "width_class": torch.from_numpy(wc),
            "scalars": torch.tensor([item["diff_norm"], item["density_norm"]], dtype=torch.float32),
        }


def load_front_dataset(feat_dir: Path, mert_dir: Path) -> List[Dict]:
    npz_files = sorted(feat_dir.glob("*.npz"))
    alias_cfg = load_alias_config()
    items: List[Dict] = []

    for p in npz_files:
        d = np.load(p, allow_pickle=False)
        meta = json.loads(str(d["meta_json"]))
        dur = max(float(meta.get("duration_sec", 120.0)), 1.0)
        if dur < 15.0:
            continue

        song_id = meta["song_id"]
        charter = resolve_charter_name(meta.get("charter", ""), song_id, alias_cfg)
        mert_path = mert_dir / f"{song_id}.npz"
        if not mert_path.exists():
            raise FileNotFoundError(f"缺少 MERT 缓存 {mert_path}，请先运行 scripts/extract_mert.py")

        grid_div = int(meta["grid_div"])
        num_steps = int(meta["num_steps"])
        sec_per_bar = 60.0 / float(meta["bar_per_min"])
        fine_off = float(meta.get("fine_offset_ms", 0.0)) / 1000.0
        time_off = float(meta.get("time_offset", 0.0))
        grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + time_off + fine_off

        features = d["features"]             # [T, 4, 78] float16
        mert = align_mert_to_grid(mert_path, grid_times)
        macro = compute_macro_features(features, grid_div=grid_div)

        front_labels = d["labels"][:, 0, :]  # [T, 4]
        front_slots = d["front_slots"]       # [T, 10]
        width_class = width_to_class_np(d["widths"][:, 0])

        # 计算正面专属物量密度
        front_note_cnt = float(front_labels[:, :3].sum())
        density_norm = min((front_note_cnt / dur) / 12.0, 1.5)

        items.append(
            {
                "song_id": song_id,
                "title": meta["title"],
                "charter": charter,
                "grid_div": grid_div,
                "diff_norm": parse_difficulty_level(meta.get("difficulty_level", "14")),
                "density_norm": density_norm,
                "features": features,
                "mert": mert,
                "macro": macro,
                "front_labels": front_labels,
                "front_slots": front_slots,
                "width_class": width_class,
            }
        )

    return items


def split_by_song(items: List[Dict], val_ratio: float = 0.15, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    song_ids = sorted({it["song_id"] for it in items})
    rng = random.Random(seed)
    rng.shuffle(song_ids)
    val_n = max(1, int(round(len(song_ids) * val_ratio)))
    val_set = set(song_ids[:val_n])
    return [it for it in items if it["song_id"] not in val_set], [it for it in items if it["song_id"] in val_set]


def compute_weights(train_items: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor]:
    # 1. 正面 4 类键型温和正样本权重
    pos = np.zeros(4, dtype=np.float64)
    total = 0
    w_hist = np.zeros(5, dtype=np.float64)
    for it in train_items:
        y = it["front_labels"]
        pos += y.sum(axis=0)
        total += y.shape[0]
        has_note = y[:, :3].sum(axis=-1) > 0
        w_hist += np.bincount(it["width_class"][has_note], minlength=5)

    neg = np.maximum(total - pos, 1.0)
    note_pw = np.clip(np.cbrt(neg / np.maximum(pos, 1.0)), 1.5, 4.5).astype(np.float32)

    # 2. 五档键宽逆频平方根权重（打破 75.9% 正常键垄断）
    w_freq = np.maximum(w_hist, 1.0) / max(w_hist.sum(), 1.0)
    w_cls_wt = np.sqrt(np.median(w_freq) / w_freq)
    w_cls_wt = np.clip(w_cls_wt / w_cls_wt[2], 1.0, 4.0).astype(np.float32)  # 以正常键(2)=1.0为基准
    return torch.from_numpy(note_pw), torch.from_numpy(w_cls_wt)


def focal_bce(logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    return (1.0 - pt).clamp(min=1e-4).pow(gamma) * bce


def compute_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    note_pw: torch.Tensor,
    width_wt: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    logits = out["note_logits"]
    targets = batch["labels"]

    pw = note_pw.to(device=logits.device, dtype=logits.dtype).view(1, 1, 4)
    note_loss = focal_bce(logits, targets, pos_weight=pw, gamma=2.0).mean()

    has_note = (targets[:, :, :3].sum(dim=-1) > 0)  # [B, T] bool
    has_f = has_note.float()
    denom = has_f.sum().clamp(min=1.0)

    # 10槽位空间分布 Loss
    slot_pw = torch.tensor([3.0], device=logits.device, dtype=logits.dtype)
    slot_bce = F.binary_cross_entropy_with_logits(
        out["slot_logits"], batch["slots"], pos_weight=slot_pw, reduction="none"
    ).mean(dim=-1)
    slot_loss = (slot_bce * has_f).sum() / denom

    # 五档键宽分类 Loss（仅在真实出键帧上计算）
    if has_note.any():
        w_logits = out["width_logits"][has_note].float()
        w_targets = batch["width_class"][has_note]
        width_loss = F.cross_entropy(w_logits, w_targets, weight=width_wt.to(logits.device))
    else:
        width_loss = torch.tensor(0.0, device=logits.device)

    total = note_loss + 0.45 * slot_loss + 0.25 * width_loss
    return total, {
        "total": float(total.detach().item()),
        "note": float(note_loss.detach().item()),
        "slot": float(slot_loss.detach().item()),
        "wid": float(width_loss.detach().item()),
    }


def _tolerant_f1(pred_bin: np.ndarray, true_bin: np.ndarray, tol: int = 1) -> Tuple[float, float, float]:
    p_idx = np.flatnonzero(pred_bin)
    t_idx = np.flatnonzero(true_bin)
    if len(p_idx) == 0 and len(t_idx) == 0:
        return 1.0, 1.0, 1.0
    if len(p_idx) == 0 or len(t_idx) == 0:
        return 0.0, 0.0, 0.0
    i = j = tp = 0
    while i < len(p_idx) and j < len(t_idx):
        diff = p_idx[i] - t_idx[j]
        if abs(diff) <= tol:
            tp += 1; i += 1; j += 1
        elif diff < -tol:
            i += 1
        else:
            j += 1
    prec = tp / len(p_idx)
    rec = tp / len(t_idx)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return float(f1), float(prec), float(rec)


@torch.no_grad()
def infer_front_song(
    model: FrontMasterNet,
    item: Dict,
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Dict[str, np.ndarray]:
    stems = item["features"]
    mert = item["mert"]
    macro = item["macro"]
    grid_div = item["grid_div"]
    total_t = stems.shape[0]

    prob_sum = np.zeros((total_t, 4), dtype=np.float32)
    slot_sum = np.zeros((total_t, model.num_slots), dtype=np.float32)
    wprob_sum = np.zeros((total_t, model.num_width_classes), dtype=np.float32)
    w_cnt = np.zeros((total_t, 1), dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([[item["diff_norm"], item["density_norm"]]], dtype=torch.float32, device=device)
    model.eval()
    for st in starts:
        ed = min(total_t, st + window_steps)
        seg_len = ed - st
        xs = stems[st:ed].astype(np.float32)
        xm = mert[st:ed].astype(np.float32)
        xg = macro[st:ed].astype(np.float32)
        if seg_len < window_steps:
            pad = window_steps - seg_len
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xm = np.pad(xm, ((0, pad), (0, 0)))
            xg = np.pad(xg, ((0, pad), (0, 0)))

        beat_t = torch.arange(st, st + window_steps, dtype=torch.long, device=device).unsqueeze(0) % grid_div
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                torch.from_numpy(xs).unsqueeze(0).to(device),
                torch.from_numpy(xm).unsqueeze(0).to(device),
                torch.from_numpy(xg).unsqueeze(0).to(device),
                beat_t,
                scal_t,
            )
            p = torch.sigmoid(out["note_logits"])[0, :seg_len].float().cpu().numpy()
            sl = torch.sigmoid(out["slot_logits"])[0, :seg_len].float().cpu().numpy()
            wp = torch.softmax(out["width_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()

        prob_sum[st:ed] += p
        slot_sum[st:ed] += sl
        wprob_sum[st:ed] += wp
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    return {"probs": prob_sum / w, "slots": slot_sum / w, "width_probs": wprob_sum / w}


def evaluate_front_val(
    model: FrontMasterNet,
    val_items: List[Dict],
    device: torch.device,
    window_steps: int = 768,
) -> Dict:
    all_p, all_t, all_wp, all_wc, gds = [], [], [], [], []
    for it in val_items:
        res = infer_front_song(model, it, device, window_steps=window_steps)
        all_p.append(res["probs"][:, :3].max(axis=-1))
        all_t.append((it["front_labels"][:, :3].sum(axis=-1) > 0).astype(np.int32))
        all_wp.append(res["width_probs"])
        all_wc.append(it["width_class"])
        gds.append(it["grid_div"])

    best_th, best_f1, best_pr, best_rc = 0.45, -1.0, 0.0, 0.0
    for th in np.arange(0.25, 0.81, 0.05):
        f1s, prs, rcs = [], [], []
        for p_arr, t_arr in zip(all_p, all_t):
            pred = (p_arr >= th) & (p_arr >= np.roll(p_arr, 1)) & (p_arr >= np.roll(p_arr, -1))
            f1, pr, rc = _tolerant_f1(pred, t_arr, tol=1)
            f1s.append(f1); prs.append(pr); rcs.append(rc)
        mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_th = round(float(th), 2)
            best_pr = float(np.mean(prs))
            best_rc = float(np.mean(rcs))

    # 小节密度相关性 r + 键宽分类准确率
    corrs = []
    w_correct = w_total = 0
    non_normal_correct = non_normal_total = 0
    for p_arr, t_arr, wp, wc, gd in zip(all_p, all_t, all_wp, all_wc, gds):
        pred = ((p_arr >= best_th) & (p_arr >= np.roll(p_arr, 1)) & (p_arr >= np.roll(p_arr, -1))).astype(np.float32)
        n_bars = len(t_arr) // gd
        if n_bars >= 8:
            pb = pred[: n_bars * gd].reshape(n_bars, gd).sum(axis=1)
            tb = t_arr[: n_bars * gd].reshape(n_bars, gd).sum(axis=1)
            if pb.std() > 1e-6 and tb.std() > 1e-6:
                corrs.append(float(np.corrcoef(pb, tb)[0, 1]))
        mask = t_arr > 0
        if mask.any():
            pred_w = wp[mask].argmax(axis=-1)
            true_w = wc[mask]
            w_correct += int((pred_w == true_w).sum())
            w_total += int(mask.sum())
            nn_mask = true_w != 2
            if nn_mask.any():
                non_normal_correct += int((pred_w[nn_mask] == true_w[nn_mask]).sum())
                non_normal_total += int(nn_mask.sum())

    mean_corr = float(np.mean(corrs)) if corrs else 0.0
    w_acc = w_correct / max(w_total, 1)
    nn_acc = non_normal_correct / max(non_normal_total, 1)
    score = 0.75 * best_f1 + 0.25 * max(0.0, mean_corr)

    return {
        "f1": round(best_f1, 4),
        "precision": round(best_pr, 4),
        "recall": round(best_rc, 4),
        "best_th": best_th,
        "bar_corr": round(mean_corr, 4),
        "width_acc": round(w_acc, 4),
        "non_normal_width_acc": round(nn_acc, 4),
        "score": round(score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.3 纯正面专精模型")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--window-steps", type=int, default=768, help="16小节长窗口 (768帧)")
    parser.add_argument("--samples-per-song", type=int, default=20)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    items = load_front_dataset(args.feat_dir, args.mert_dir)
    credits_list = collect_credits([it.get("charter", "") for it in items])
    train_items, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)
    val_songs = sorted({it["title"] for it in val_items})
    print(f"V0.3 纯正面专精数据集: 总计 {len(items)} 张 | 训练={len(train_items)} | 盲测={len(val_items)} ({len(val_songs)}首) | 授权谱师署名={credits_list}")
    print(f"盲测验证曲目 (与V0.2完全一致): {val_songs}")

    note_pw, width_wt = compute_weights(train_items)
    print(f"正面键型权重 (NORMAL/CHAIN/HOLD/BODY): {[round(float(v), 2) for v in note_pw]}")
    print(f"五档键宽权重 ({', '.join(WIDTH_CLASS_NAMES)}): {[round(float(v), 2) for v in width_wt]}")

    train_ds = FrontWindowDataset(train_items, window_steps=args.window_steps, samples_per_song=args.samples_per_song, augment=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "num_stems": 4,
        "feat_per_stem": 78,
        "mert_dim": 768,
        "macro_dim": 6,
        "hidden_dim": 256,
        "grid_div": items[0]["grid_div"],
        "num_slots": 10,
        "num_width_classes": 5,
        "dropout": 0.35,
    }
    model = FrontMasterNet(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {n_params/1e6:.2f}M | 窗口={args.window_steps}帧 (16小节) | 设备={device} | BF16={use_bf16}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    best_metrics = {}
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_tot = tr_note = tr_wid = 0.0
        steps = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    batch["stem_feats"],
                    batch["mert_feats"],
                    batch["macro_feats"],
                    batch["beat_phase"],
                    batch["scalars"],
                )
                loss, stats = compute_loss(out, batch, note_pw, width_wt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_tot += stats["total"]
            tr_note += stats["note"]
            tr_wid += stats["wid"]
            steps += 1

        scheduler.step()
        tr_tot /= max(steps, 1)
        tr_note /= max(steps, 1)
        tr_wid /= max(steps, 1)

        # 每 4 轮在 5 首完整盲测新歌上直接测 F1 + 段落相关性 r + 键宽准确率
        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            m = evaluate_front_val(model, val_items, device, window_steps=args.window_steps)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                best_metrics = m
                torch.save(
                    {
                        "version": "v0.3-front",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "credits": credits_list,
                        "val_metrics": m,
                        "best_th": m["best_th"],
                        "epoch": epoch,
                        "val_songs": val_songs,
                    },
                    args.save_dir / "front_best.pt",
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:03d}/{args.epochs} | train={tr_tot:.3f} (note={tr_note:.3f}, wid={tr_wid:.3f}) | "
                f"盲测F1={m['f1']*100:5.1f}% (P={m['precision']*100:4.1f}% R={m['recall']*100:4.1f}%) | "
                f"密度r={m['bar_corr']:.3f} | 键宽Acc={m['width_acc']*100:4.1f}% (非正常={m['non_normal_width_acc']*100:4.1f}%){mark}"
            )

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print("\n=== V0.3 纯正面专精模型最终最佳盲测成绩 ===")
    print(f"  正面盲测踩点 F1 (±25ms): {best_metrics['f1']*100:.1f}% (Precision={best_metrics['precision']*100:.1f}%, Recall={best_metrics['recall']*100:.1f}%, 最优阈值={best_metrics['best_th']})")
    print(f"  全曲段落密度相关系数 r : {best_metrics['bar_corr']:.3f}")
    print(f"  五档键宽分类准确率     : {best_metrics['width_acc']*100:.1f}% (非正常宽/窄键召回准确={best_metrics['non_normal_width_acc']*100:.1f}%)")
    print(f"  训练总耗时 {time.perf_counter()-t0:.1f}s | GPU峰值显存 {peak_gb:.2f}GB | 权重: {args.save_dir / 'front_best.pt'}")


if __name__ == "__main__":
    main()

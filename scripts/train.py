"""Dynamix 三面写谱模型训练脚本（V0.2 升级版）。

核心修复与升级：
1. 修复 V0.1 区域掩码分母漏乘时间长度 T 的严重缩放 Bug
2. 引入 Focal BCE Loss (gamma=2.0) + 温和类别权重，压制安静/过渡段误报与侧面过密
3. 引入多槽位空间热力图监督（底面10槽 + 侧面5槽），支持左右镜像精确翻转，彻底消灭均值坍缩
4. 支持 --merge-styles 合并同一位谱师的不同马甲名，集中小样本统计力
5. 盲测验证集同时汇报三面 F1 + 全曲小节密度相关系数 r + 自动标定分面最优阈值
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
from src.model import DynamixChartNet

FACES = ["front", "left", "right"]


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


class DynamixWindowDataset(Dataset):
    """随机滑动窗口数据集，支持多槽位精确左右镜像与 Style Dropout。"""

    def __init__(
        self,
        items: List[Dict],
        window_steps: int = 384,
        samples_per_song: int = 24,
        augment: bool = True,
        style_dropout: float = 0.25,
    ) -> None:
        self.items = items
        self.window_steps = window_steps
        self.samples_per_song = samples_per_song
        self.augment = augment
        self.style_dropout = style_dropout

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_song

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx % len(self.items)]
        feats = item["features"]          # [T, 4, 78] float16
        labels = item["labels"]           # [T, 3, 4] float32
        f_slots = item["front_slots"]     # [T, 10] float32
        s_slots = item["side_slots"]      # [T, 2, 5] float32
        widths = item["widths"]           # [T, 3] float32
        grid_div = item["grid_div"]

        total_t = feats.shape[0]
        if total_t <= self.window_steps:
            start = 0
            pad_len = self.window_steps - total_t
            x = np.pad(feats, ((0, pad_len), (0, 0), (0, 0)))
            y = np.pad(labels, ((0, pad_len), (0, 0), (0, 0)))
            fs = np.pad(f_slots, ((0, pad_len), (0, 0)))
            ss = np.pad(s_slots, ((0, pad_len), (0, 0), (0, 0)))
            wid = np.pad(widths, ((0, pad_len), (0, 0)), constant_values=1.0)
        else:
            start = random.randint(0, total_t - self.window_steps)
            end = start + self.window_steps
            x = feats[start:end].copy()
            y = labels[start:end].copy()
            fs = f_slots[start:end].copy()
            ss = s_slots[start:end].copy()
            wid = widths[start:end].copy()

        beat_phase = (np.arange(start, start + self.window_steps, dtype=np.int64)) % grid_div
        left_reg = item["left_region_id"]
        right_reg = item["right_region_id"]
        style_id = item["style_id"]

        if self.augment:
            # 1. 左右镜像增强（50%概率）：底面槽位精确倒序 + 左右面完全互换
            if random.random() < 0.5:
                y = y[:, [0, 2, 1], :].copy()
                fs = fs[:, ::-1].copy()
                ss = ss[:, [1, 0], :].copy()
                wid = wid[:, [0, 2, 1]].copy()
                left_reg, right_reg = right_reg, left_reg

            # 2. Style Dropout
            if random.random() < self.style_dropout:
                style_id = 0

            # 3. 声学微扰（轻微噪声 + 通道幅度抖动，增强泛化防过拟合）
            x = x.astype(np.float32)
            gain = np.random.uniform(0.92, 1.08, size=(1, 4, 1)).astype(np.float32)
            x = x * gain + np.random.normal(0.0, 0.025, size=x.shape).astype(np.float32)
        else:
            x = x.astype(np.float32)

        return {
            "features": torch.from_numpy(x),
            "beat_phase": torch.from_numpy(beat_phase),
            "labels": torch.from_numpy(y),
            "front_slots": torch.from_numpy(fs),
            "side_slots": torch.from_numpy(ss),
            "widths": torch.from_numpy(wid),
            "left_region": torch.tensor(left_reg, dtype=torch.long),
            "right_region": torch.tensor(right_reg, dtype=torch.long),
            "style_id": torch.tensor(style_id, dtype=torch.long),
            "scalars": torch.tensor([item["diff_norm"], item["density_norm"]], dtype=torch.float32),
        }


def load_all_features(feat_dir: Path, merge_styles: bool = False) -> Tuple[List[Dict], Dict[str, int]]:
    npz_files = sorted(feat_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"未在 {feat_dir} 找到预处理特征 (.npz)，请先运行 scripts/preprocess.py")

    style_map: Dict[str, int] = {"DEFAULT": 0}
    alias_cfg = load_alias_config()
    items: List[Dict] = []

    for p in npz_files:
        d = np.load(p, allow_pickle=False)
        if "front_slots" not in d.files:
            raise RuntimeError(f"{p.name} 缺少多槽位标签，请先重新运行 scripts/preprocess.py")

        meta = json.loads(str(d["meta_json"]))
        charter = resolve_charter_name(meta.get("charter", ""), meta["song_id"], alias_cfg)
        if merge_styles:
            style_id = 0
        else:
            if charter:
                if charter not in style_map:
                    style_map[charter] = len(style_map)
                style_id = style_map[charter]
            else:
                style_id = 0

        dur = max(float(meta.get("duration_sec", 120.0)), 1.0)
        # 过滤极短整活音频（<15秒，如 3 秒测试/玩梗曲）避免拉偏统计，但保留有效曲目
        if dur < 15.0:
            print(f"[过滤过短曲目] {meta['title']} ({dur:.1f}s)")
            continue

        nps = float(meta.get("note_count", 600)) / dur
        density_norm = min(nps / 15.0, 1.5)

        items.append(
            {
                "path": str(p),
                "song_id": meta["song_id"],
                "title": meta["title"],
                "charter": charter,
                "difficulty_name": meta.get("difficulty_name", "GIGA"),
                "grid_div": int(meta["grid_div"]),
                "left_region_id": int(meta["left_region_id"]),
                "right_region_id": int(meta["right_region_id"]),
                "style_id": style_id,
                "diff_norm": parse_difficulty_level(meta.get("difficulty_level", "14")),
                "density_norm": density_norm,
                "features": d["features"],
                "labels": d["labels"],
                "front_slots": d["front_slots"],
                "side_slots": d["side_slots"],
                "widths": d["widths"],
            }
        )

    return items, style_map


def split_by_song(items: List[Dict], val_ratio: float = 0.15, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """严格按 song_id 划分训练集和盲测验证集。"""
    song_ids = sorted({it["song_id"] for it in items})
    if len(song_ids) < 5:
        return items, items

    rng = random.Random(seed)
    rng.shuffle(song_ids)
    val_n = max(1, int(round(len(song_ids) * val_ratio)))
    val_set = set(song_ids[:val_n])

    train_items = [it for it in items if it["song_id"] not in val_set]
    val_items = [it for it in items if it["song_id"] in val_set]
    return train_items, val_items


def compute_mild_pos_weights(train_items: List[Dict]) -> torch.Tensor:
    """温和类别正样本权重：用立方根阻尼 + 合理上限，兼顾召回与精确率。"""
    pos_counts = np.zeros((3, 4), dtype=np.float64)
    total_frames = 0
    for it in train_items:
        y = it["labels"]
        pos_counts += y.sum(axis=0)
        total_frames += y.shape[0]
    pos_counts[1] = pos_counts[2] = 0.5 * (pos_counts[1] + pos_counts[2])

    neg_counts = np.maximum(total_frames - pos_counts, 1.0)
    ratio = neg_counts / np.maximum(pos_counts, 1.0)
    # 立方根阻尼（比 V0.1 平方根温和得多，防止侧面与安静段乱报假阳性）
    weights = np.clip(np.cbrt(ratio), 1.5, 5.5).astype(np.float32)
    return torch.from_numpy(weights)  # [3, 4]


def build_region_mask(left_region: torch.Tensor, right_region: torch.Tensor) -> torch.Tensor:
    bsz = left_region.shape[0]
    mask = torch.ones((bsz, 1, 3, 4), device=left_region.device, dtype=torch.float32)
    for fi, reg in ((1, left_region), (2, right_region)):
        is_pad = (reg == 0).view(bsz, 1)
        is_mix = (reg == 1).view(bsz, 1)
        mask[:, :, fi, 1] = torch.where(is_pad, 0.0, mask[:, :, fi, 1])
        mask[:, :, fi, 0] = torch.where(is_mix, 0.0, mask[:, :, fi, 0])
        mask[:, :, fi, 2] = torch.where(is_mix, 0.0, mask[:, :, fi, 2])
        mask[:, :, fi, 3] = torch.where(is_mix, 0.0, mask[:, :, fi, 3])
    return mask


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal BCE：压低大量简单无键帧的梯度权重，聚焦难样本与精确起音点。"""
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    focal_factor = (1.0 - pt).clamp(min=1e-4).pow(gamma)
    return focal_factor * bce


def compute_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    pos_weights: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    logits = out["logits"]          # [B, T, 3, 4]
    targets = batch["labels"]       # [B, T, 3, 4]

    pw = pos_weights.to(device=logits.device, dtype=logits.dtype).view(1, 1, 3, 4)
    raw_focal = focal_bce_with_logits(logits, targets, pos_weight=pw, gamma=2.0)

    # 修复 V0.1 关键 Bug：必须按完整 [B, T, 3, 4] 掩码元素个数求均值！
    reg_mask = build_region_mask(batch["left_region"], batch["right_region"]).to(logits.dtype)
    reg_mask_full = reg_mask.expand_as(raw_focal)
    note_loss = (raw_focal * reg_mask_full).sum() / reg_mask_full.sum().clamp(min=1.0)

    # 空间槽位 Loss：仅在真实出键帧上监督底面 10 槽与侧面 5 槽分布
    front_has = (targets[:, :, 0, :3].sum(dim=-1) > 0).float()  # [B, T]
    f_pw = torch.tensor([3.0], device=logits.device, dtype=logits.dtype)
    f_bce = F.binary_cross_entropy_with_logits(
        out["front_slot_logits"], batch["front_slots"], pos_weight=f_pw, reduction="none"
    ).mean(dim=-1)
    front_slot_loss = (f_bce * front_has).sum() / front_has.sum().clamp(min=1.0)

    side_has = (targets[:, :, 1:, :3].sum(dim=-1) > 0).float()  # [B, T, 2]
    s_pw = torch.tensor([2.5], device=logits.device, dtype=logits.dtype)
    s_bce = F.binary_cross_entropy_with_logits(
        out["side_slot_logits"], batch["side_slots"], pos_weight=s_pw, reduction="none"
    ).mean(dim=-1)
    side_slot_loss = (s_bce * side_has).sum() / side_has.sum().clamp(min=1.0)

    # 宽度回归 Loss
    note_mask = (targets[:, :, :, :3].sum(dim=-1) > 0).float()
    wid_loss = (F.smooth_l1_loss(out["wid_pred"], batch["widths"], reduction="none") * note_mask).sum() / note_mask.sum().clamp(min=1.0)

    total = note_loss + 0.5 * front_slot_loss + 0.35 * side_slot_loss + 0.2 * wid_loss
    return total, {
        "total": float(total.detach().item()),
        "note": float(note_loss.detach().item()),
        "fslot": float(front_slot_loss.detach().item()),
        "sslot": float(side_slot_loss.detach().item()),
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
            tp += 1
            i += 1
            j += 1
        elif diff < -tol:
            i += 1
        else:
            j += 1

    prec = tp / len(p_idx)
    rec = tp / len(t_idx)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return float(f1), float(prec), float(rec)


def evaluate_full_songs(
    model: DynamixChartNet,
    val_items: List[Dict],
    device: torch.device,
    window_steps: int = 384,
    stride_steps: int = 192,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], float]:
    from scripts.generate import sliding_window_infer

    all_probs = {f: [] for f in FACES}
    all_trues = {f: [] for f in FACES}
    grid_divs = []

    for it in val_items:
        res = sliding_window_infer(
            model=model,
            features=it["features"],
            grid_div=it["grid_div"],
            left_region_id=it["left_region_id"],
            right_region_id=it["right_region_id"],
            style_id=0,
            diff_norm=it["diff_norm"],
            density_norm=it["density_norm"],
            device=device,
            window_steps=window_steps,
            stride_steps=stride_steps,
        )
        probs = res["probs"]
        for fi, reg_id in ((1, it["left_region_id"]), (2, it["right_region_id"])):
            if reg_id == 0:
                probs[:, fi, 1] = 0.0
            elif reg_id == 1:
                probs[:, fi, 0] = 0.0
                probs[:, fi, 2] = 0.0

        y_true = it["labels"]
        grid_divs.append(it["grid_div"])
        for fi, fname in enumerate(FACES):
            all_probs[fname].append(probs[:, fi, :3].max(axis=-1))
            all_trues[fname].append((y_true[:, fi, :3].sum(axis=-1) > 0).astype(np.int32))

    best_thresholds: Dict[str, float] = {}
    metrics: Dict[str, Dict[str, float]] = {}

    for fname in FACES:
        best_th = 0.50
        best_f1 = -1.0
        best_pr = (0.0, 0.0)
        for th in np.arange(0.25, 0.86, 0.05):
            f1s, precs, recs = [], [], []
            for p_arr, t_arr in zip(all_probs[fname], all_trues[fname]):
                pred = (p_arr >= th) & (p_arr >= np.roll(p_arr, 1)) & (p_arr >= np.roll(p_arr, -1))
                f1, pr, rc = _tolerant_f1(pred, t_arr, tol=1)
                f1s.append(f1)
                precs.append(pr)
                recs.append(rc)
            mean_f1 = float(np.mean(f1s))
            if mean_f1 > best_f1:
                best_f1 = mean_f1
                best_th = round(float(th), 2)
                best_pr = (float(np.mean(precs)), float(np.mean(recs)))

        best_thresholds[fname] = best_th
        metrics[fname] = {
            "f1": round(best_f1, 4),
            "precision": round(best_pr[0], 4),
            "recall": round(best_pr[1], 4),
            "best_th": best_th,
        }

    # 计算盲测曲目的平均小节级密度相关系数 r（检验段落留白与高潮起伏是否贴合）
    corrs = []
    for idx in range(len(val_items)):
        gd = grid_divs[idx]
        p_f = all_probs["front"][idx]
        t_f = all_trues["front"][idx]
        th = best_thresholds["front"]
        pred = ((p_f >= th) & (p_f >= np.roll(p_f, 1)) & (p_f >= np.roll(p_f, -1))).astype(np.float32)
        n_bars = len(t_f) // gd
        if n_bars >= 8:
            p_bar = pred[: n_bars * gd].reshape(n_bars, gd).sum(axis=1)
            t_bar = t_f[: n_bars * gd].reshape(n_bars, gd).sum(axis=1)
            if p_bar.std() > 1e-6 and t_bar.std() > 1e-6:
                corrs.append(float(np.corrcoef(p_bar, t_bar)[0, 1]))
    mean_corr = float(np.mean(corrs)) if corrs else 0.0

    return best_thresholds, metrics, mean_corr


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.2 多槽位三面写谱模型")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--window-steps", type=int, default=384)
    parser.add_argument("--samples-per-song", type=int, default=24)
    parser.add_argument("--style-dropout", type=float, default=0.25)
    parser.add_argument("--merge-styles", action="store_true", help="将全部马甲合并为默认通用谱风（单谱师数据集推荐开启）")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    items, style_map = load_all_features(args.feat_dir, merge_styles=args.merge_styles)
    credits_list = collect_credits([it.get("charter", "") for it in items])
    grid_div = items[0]["grid_div"]
    train_items, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)
    val_songs = sorted({it["title"] for it in val_items})
    print(
        f"共加载 {len(items)} 张谱面 | 训练集={len(train_items)} 张 | "
        f"盲测验证集={len(val_items)} 张 ({len(val_songs)} 首曲目)"
    )
    print(f"谱风映射: {style_map}")
    print(f"盲测验证曲目: {val_songs}")

    pos_weights = compute_mild_pos_weights(train_items)
    print("温和类别权重 (front/left/right x NORMAL/CHAIN/HOLD/BODY):")
    for fi, fname in enumerate(FACES):
        print(f"  {fname:>5}: {[round(float(v), 2) for v in pos_weights[fi]]}")

    train_ds = DynamixWindowDataset(
        train_items,
        window_steps=args.window_steps,
        samples_per_song=args.samples_per_song,
        augment=True,
        style_dropout=args.style_dropout,
    )
    val_ds = DynamixWindowDataset(
        val_items,
        window_steps=args.window_steps,
        samples_per_song=8,
        augment=False,
        style_dropout=0.0,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "num_stems": 4,
        "feat_per_stem": 78,
        "hidden_dim": 256,
        "grid_div": grid_div,
        "num_front_slots": 10,
        "num_side_slots": 5,
        "max_styles": max(64, len(style_map) + 16),
        "dropout": 0.35,
    }
    model = DynamixChartNet(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {n_params / 1e6:.2f}M | 设备: {device} | BF16: {use_bf16}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val = float("inf")
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_steps = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    batch["features"],
                    batch["beat_phase"],
                    batch["left_region"],
                    batch["right_region"],
                    batch["style_id"],
                    batch["scalars"],
                )
                loss, _ = compute_loss(out, batch, pos_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.detach().item())
            n_steps += 1

        scheduler.step()
        tr_loss /= max(n_steps, 1)

        model.eval()
        val_total = val_note = val_fslot = 0.0
        v_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        batch["features"],
                        batch["beat_phase"],
                        batch["left_region"],
                        batch["right_region"],
                        batch["style_id"],
                        batch["scalars"],
                    )
                    _, stats = compute_loss(out, batch, pos_weights)
                val_total += stats["total"]
                val_note += stats["note"]
                val_fslot += stats["fslot"]
                v_steps += 1

        val_total /= max(v_steps, 1)
        val_note /= max(v_steps, 1)
        val_fslot /= max(v_steps, 1)

        if val_total < best_val:
            best_val = val_total
            torch.save(
                {
                    "version": "v0.2",
                    "model_state": model.state_dict(),
                    "model_cfg": model_cfg,
                    "style_map": style_map,
                    "credits": credits_list,
                    "best_val_loss": best_val,
                    "epoch": epoch,
                    "val_songs": val_songs,
                },
                args.save_dir / "best.pt",
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train={tr_loss:.4f} | val={val_total:.4f} (note={val_note:.4f}, fslot={val_fslot:.4f}) | "
                f"best={best_val:.4f}"
            )

    best_ckpt = torch.load(args.save_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    best_thresholds, val_metrics, mean_corr = evaluate_full_songs(model, val_items, device, args.window_steps)
    best_ckpt["best_thresholds"] = best_thresholds
    best_ckpt["val_metrics"] = val_metrics
    best_ckpt["mean_bar_corr"] = round(mean_corr, 4)
    torch.save(best_ckpt, args.save_dir / "best.pt")

    elapsed = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print("\n=== V0.2 盲测验证集整曲评估 (±1格/±25ms 踩点容差) ===")
    for fname in FACES:
        m = val_metrics[fname]
        print(
            f"  {fname:>5}面 | F1={m['f1']*100:5.1f}% | "
            f"Precision={m['precision']*100:5.1f}% | Recall={m['recall']*100:5.1f}% | "
            f"最优阈值={m['best_th']}"
        )
    print(f"  全曲小节密度平均相关系数 r = {mean_corr:.3f}")
    print(f"\n训练完成！耗时 {elapsed:.1f}s | GPU峰值显存 {peak_gb:.2f}GB | 最优权重: {args.save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

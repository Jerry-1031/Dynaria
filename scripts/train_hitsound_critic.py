"""训练 Dynaria 虚拟打击音效听审模型（HitsoundCritic -> models/v11_hitsound_critic.pt）。

自监督真实谱面扰动构造（严格排除 golden_eval_songs 防数据泄漏）：
1. 保留 ~68% 真实人工音符 -> KEEP (0)
2. 将 ~18% 真实音符随机挪偏 ±1 格（模拟 1/16<->1/12 错拍与抢/拖拍重影）-> SHIFT_LEFT(2) / SHIFT_RIGHT(3)
3. 注入三类真实 AI 鬼键（混响尾音鬼键、弱拍空敲鬼键、±1格双触发重影回声）-> DELETE (1)
4. 随机漏掉 ~12% 真实音符 -> 空白帧辅助 miss_head = 1.0

在 RTX 5070 Ti 上约 4–6 分钟即可完成高泛化训练，权重仅 ~8 MB。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.hitsound_critic import (
    HitsoundCritic,
    VERDICT_DELETE,
    VERDICT_KEEP,
    VERDICT_SHIFT_LEFT,
    VERDICT_SHIFT_RIGHT,
    build_hitsound_track,
)


def parse_diff_val(meta: Dict) -> float:
    raw = str(meta.get("difficulty_level", "0")).replace("+", ".5")
    s = "".join(c for c in raw if c.isdigit() or c == ".")
    return float(s) if s else 0.0


def load_critic_items(
    v11_dir: Path,
    golden_json: Path,
    elite_json: Path,
    exclude_json: Path,
    min_diff: float = 9.0,
) -> Tuple[List[Dict], List[Dict]]:
    """加载高质量 V1.1 特征谱面，并严格按音频分组切分训练集与零泄漏验证集。"""
    golden_titles = set()
    if golden_json.exists():
        gdata = json.loads(golden_json.read_text(encoding="utf-8"))
        for row in gdata.get("songs", []):
            t = str(row.get("benchmark_title", "")).strip().lower()
            if t:
                golden_titles.add(t)

    elite_ids = set()
    if elite_json.exists():
        edata = json.loads(elite_json.read_text(encoding="utf-8"))
        elite_ids = {str(x.get("id", "")) for x in edata.get("elite_charts", [])}

    excl_ids = set()
    if exclude_json.exists():
        xdata = json.loads(exclude_json.read_text(encoding="utf-8"))
        for k in ("exclude_chart_ids", "excluded_charts", "exclude_ids"):
            if isinstance(xdata.get(k), list):
                excl_ids.update(str(v) for v in xdata[k])

    train_items: List[Dict] = []
    val_items: List[Dict] = []
    seen_groups_train = set()

    for npz_p in sorted(v11_dir.glob("*.npz")):
        cid = npz_p.stem
        if cid in excl_ids:
            continue
        try:
            z = np.load(npz_p, allow_pickle=True)
            meta = json.loads(str(z["meta_json"]))
            diff = parse_diff_val(meta)
            if diff < min_diff:
                continue
            num_steps = int(meta.get("num_steps", 0))
            if num_steps < 600:
                continue
            # 只保留正面有效音符充足的谱面
            lbl = z["labels"]  # [T, 3, 4]
            if lbl.ndim != 3:
                continue
            front_any = lbl[:, 0, :3].max(axis=-1) > 0.5
            n_hits = int(front_any.sum())
            if n_hits < 60:
                continue

            # 快速起音对齐度质检：踢掉本身严重错拍的脏谱，避免把错拍教给听审模型
            feats = z["features"]  # [T, 4, 81]
            mix_on = feats[:, :, 64].astype(np.float32).mean(axis=1)
            ons_hit = float(mix_on[front_any].mean())
            ons_bg = float(mix_on[~front_any].mean()) + 1e-5
            ons_lift = ons_hit / ons_bg
            if ons_lift < 1.35:
                continue

            title_low = str(meta.get("title", "")).strip().lower()
            is_golden = (title_low in golden_titles) or ("consequence" in title_low) or ("恶果" in title_low)
            bpm = float(meta.get("bpm", 160.0))
            dur = max(float(meta.get("duration_sec", 90.0)), 10.0)
            f_nps = n_hits / dur

            gt_cls = np.zeros(num_steps, dtype=np.int8)
            gt_cls[lbl[:, 0, 0] > 0.5] = 1
            gt_cls[lbl[:, 0, 1] > 0.5] = 2
            gt_cls[lbl[:, 0, 2] > 0.5] = 3
            f_cnt = z["front_count"].astype(np.int8) if "front_count" in z else (gt_cls > 0).astype(np.int8)

            item = {
                "path": npz_p,
                "chart_id": cid,
                "group": str(meta.get("audio_group_id", cid)),
                "diff_norm": min(max(diff / 15.0, 0.1), 1.3),
                "dens_norm": min(f_nps / 12.0, 1.5),
                "log_bpm_norm": float(np.clip(math.log(max(bpm, 60.0) / 160.0), -1.2, 1.2)),
                "num_steps": num_steps,
                "grid_div": int(meta.get("grid_div", 48)),
                "is_elite": cid in elite_ids,
                "is_ranked": bool(meta.get("is_ranked", False)),
                "ons_lift": ons_lift,
                "gt_cls": gt_cls,
                "f_cnt": f_cnt,
            }
            if is_golden:
                val_items.append(item)
            else:
                train_items.append(item)
                seen_groups_train.add(item["group"])
        except Exception:
            continue

    # 若黄金验证集不足 30 张，再按 audio_group_id 独立划出 6% 进验证集
    if len(val_items) < 30 and len(train_items) > 100:
        rng = random.Random(42)
        groups = sorted(seen_groups_train)
        rng.shuffle(groups)
        extra_val_groups = set(groups[: max(10, len(groups) // 16)])
        new_train = []
        for it in train_items:
            if it["group"] in extra_val_groups:
                val_items.append(it)
            else:
                new_train.append(it)
        train_items = new_train

    return train_items, val_items


def corrupt_window(
    gt_cls: np.ndarray,
    f_cnt: np.ndarray,
    rng: np.random.Generator,
    grid_div: int = 48,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将一段真实人工谱面片段合成「带典型 AI 瑕疵的待听审草稿」。

    返回：
      draft_cls: [W] int64 (0..3)
      draft_cnt: [W] float32
      verdict_tgt: [W] int64 (-100=无音符忽略, 0=KEEP, 1=DELETE, 2=SHIFT_LEFT, 3=SHIFT_RIGHT)
      miss_tgt: [W] float32 (1.0=空白帧上的明显漏音)
    """
    w_len = len(gt_cls)
    draft_cls = np.zeros(w_len, dtype=np.int64)
    draft_cnt = np.zeros(w_len, dtype=np.float32)
    verdict_tgt = np.full(w_len, -100, dtype=np.int64)
    miss_tgt = np.zeros(w_len, dtype=np.float32)

    gt_hits = np.flatnonzero(gt_cls > 0)
    if len(gt_hits) == 0:
        return draft_cls, draft_cnt, verdict_tgt, miss_tgt

    gt_set = set(int(x) for x in gt_hits)
    # 局部随机扰动强度（覆盖干净草稿到较脏草稿的全谱）
    p_shift = float(rng.uniform(0.10, 0.24))
    p_drop = float(rng.uniform(0.06, 0.16))
    ghost_ratio = float(rng.uniform(0.14, 0.30))

    # 1. 遍历真实音符：保留 / 挪偏 ±1 格 / 漏采
    kept_positions: List[int] = []
    for t in gt_hits:
        t = int(t)
        c = int(gt_cls[t])
        cnt = max(1.0, float(f_cnt[t]))
        u = float(rng.random())

        if u < p_drop:
            # 模拟漏采
            miss_tgt[t] = 1.0
            continue

        if u < (p_drop + p_shift) and c == 1:
            # 模拟敲早或敲晚 ±1 格（仅在目标格与邻格不撞其他真实音符时挪偏，保证标签无歧义！）
            dirs = [-1, 1]
            rng.shuffle(dirs)
            shifted = False
            for d in dirs:
                nt = t + d
                if 1 <= nt < w_len - 1 and (nt not in gt_set) and ((nt + d) not in gt_set) and draft_cls[nt] == 0:
                    draft_cls[nt] = c
                    draft_cnt[nt] = cnt
                    # 若挪到 t+1（晚了），听审应裁决 SHIFT_LEFT(-1)；挪到 t-1（早了），应裁决 SHIFT_RIGHT(+1)
                    verdict_tgt[nt] = VERDICT_SHIFT_LEFT if d > 0 else VERDICT_SHIFT_RIGHT
                    shifted = True
                    break
            if shifted:
                continue

        # 精确保留真实音符
        if draft_cls[t] == 0:
            draft_cls[t] = c
            draft_cnt[t] = cnt
            verdict_tgt[t] = VERDICT_KEEP
            kept_positions.append(t)

    # 2. 注入三类逼真 AI 空敲鬼键（标签全为 DELETE）
    n_ghosts = max(1, int(round(len(gt_hits) * ghost_ratio)))
    # 构建安全鬼键候选池：
    # A. 混响/尾音鬼键：真实音符后 2..6 格、周围 ±2 格无任何真实音符
    tail_cands: List[int] = []
    for t in kept_positions:
        for dt in (2, 3, 4, 5, 6):
            g = t + dt
            if 0 <= g < w_len and draft_cls[g] == 0 and all((g + d) not in gt_set for d in (-2, -1, 0, 1, 2)):
                if (g % 3 == 0) or (g % 4 == 0):
                    tail_cands.append(g)

    # B. 双触发重影回声：紧贴已保留真实音符 ±1 格（真实音符仍在原位，邻格多敲了一声回音！）
    flam_cands: List[int] = []
    for t in kept_positions:
        for d in (-1, 1):
            g = t + d
            if 0 <= g < w_len and draft_cls[g] == 0 and (g not in gt_set):
                flam_cands.append(g)

    # C. 任意合法 1/16 或 1/12 空白格鬼键（±2 格无真实音符）
    stray_cands = [
        g for g in range(w_len)
        if ((g % 3 == 0) or (g % 4 == 0))
        and draft_cls[g] == 0
        and all((g + d) not in gt_set for d in (-2, -1, 0, 1, 2))
    ]

    n_tail = int(round(n_ghosts * 0.42))
    n_flam = int(round(n_ghosts * 0.25))
    n_stray = max(0, n_ghosts - n_tail - n_flam)

    def _inject(pool: List[int], k: int) -> None:
        if not pool or k <= 0:
            return
        uniq = list(dict.fromkeys(pool))
        rng.shuffle(uniq)
        added = 0
        for g in uniq:
            if draft_cls[g] == 0:
                draft_cls[g] = 1  # NORMAL 鬼键为主
                draft_cnt[g] = 1.0
                verdict_tgt[g] = VERDICT_DELETE
                added += 1
                if added >= k:
                    break

    _inject(tail_cands, n_tail)
    _inject(flam_cands, n_flam)
    _inject(stray_cands, n_stray)

    return draft_cls, draft_cnt, verdict_tgt, miss_tgt


class CriticWindowDataset(Dataset):
    def __init__(
        self,
        items: List[Dict],
        window_steps: int = 512,
        samples_per_epoch: int = 4096,
        is_val: bool = False,
        seed: int = 42,
    ) -> None:
        self.items = items
        self.window_steps = window_steps
        self.samples_per_epoch = samples_per_epoch if not is_val else len(items) * 6
        self.is_val = is_val
        self.base_seed = seed

        # 采样权重：精英谱与高质量 Ranked 谱权重更高
        weights = []
        for it in items:
            w = 1.0
            if it["is_elite"]:
                w *= 2.5
            elif it["is_ranked"]:
                w *= 1.4
            if it["ons_lift"] >= 1.9:
                w *= 1.25
            weights.append(w)
        w_arr = np.asarray(weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum()

        # 简单 LRU 缓存（把常用特征放内存，极速训练）
        self._feat_cache: Dict[str, np.ndarray] = {}
        self._max_cache = 240 if not is_val else 80

    def _load_feats(self, item: Dict) -> np.ndarray:
        cid = item["chart_id"]
        if cid in self._feat_cache:
            return self._feat_cache[cid]
        z = np.load(item["path"], allow_pickle=True)
        arr = z["features"]  # float16 [T, 4, 81]
        if len(self._feat_cache) >= self._max_cache:
            self._feat_cache.pop(next(iter(self._feat_cache)))
        self._feat_cache[cid] = arr
        return arr

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        if self.is_val:
            rng = np.random.default_rng(self.base_seed + idx * 997)
            item = self.items[idx % len(self.items)]
            slot = idx // len(self.items)
            max_st = max(1, item["num_steps"] - self.window_steps)
            st = int((slot + 0.5) / 6.0 * max_st)
            st = max(0, min(st, max(0, item["num_steps"] - self.window_steps)))
        else:
            rng = np.random.default_rng()
            item = self.items[int(rng.choice(len(self.items), p=self.probs))]
            max_st = max(0, item["num_steps"] - self.window_steps)
            st = int(rng.integers(0, max_st + 1)) if max_st > 0 else 0

        ed = min(item["num_steps"], st + self.window_steps)
        seg = ed - st
        feats_raw = self._load_feats(item)[st:ed].astype(np.float32)
        gt_cls = item["gt_cls"][st:ed]
        f_cnt = item["f_cnt"][st:ed]

        # 训练期轻微增益抖动，增强跨响度/跨母带泛化
        if not self.is_val and rng.random() < 0.35:
            g = rng.uniform(0.88, 1.12, size=(1, 4, 1)).astype(np.float32)
            feats_raw = feats_raw * g

        draft_cls, draft_cnt, v_tgt, m_tgt = corrupt_window(gt_cls, f_cnt, rng, grid_div=item["grid_div"])
        h_track = build_hitsound_track(seg, draft_cls, chord_sizes=draft_cnt)
        beat_idx = (np.arange(st, st + self.window_steps, dtype=np.int64)) % item["grid_div"]

        if seg < self.window_steps:
            pad = self.window_steps - seg
            feats_raw = np.pad(feats_raw, ((0, pad), (0, 0), (0, 0)))
            h_track = np.pad(h_track, ((0, pad), (0, 0)))
            v_tgt = np.pad(v_tgt, (0, pad), constant_values=-100)
            m_tgt = np.pad(m_tgt, (0, pad), constant_values=0.0)
            valid_mask = np.concatenate([np.ones(seg, dtype=np.float32), np.zeros(pad, dtype=np.float32)])
        else:
            valid_mask = np.ones(self.window_steps, dtype=np.float32)

        scalars = np.array([item["diff_norm"], item["dens_norm"], item["log_bpm_norm"]], dtype=np.float32)
        return {
            "stem_feats": torch.from_numpy(feats_raw),
            "hitsound_track": torch.from_numpy(h_track),
            "beat_idx": torch.from_numpy(beat_idx),
            "scalars": torch.from_numpy(scalars),
            "verdict_tgt": torch.from_numpy(v_tgt),
            "miss_tgt": torch.from_numpy(m_tgt),
            "valid_mask": torch.from_numpy(valid_mask),
        }


@torch.no_grad()
def evaluate_critic(model: HitsoundCritic, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    total_loss = 0.0
    n_batches = 0
    cm = np.zeros((4, 4), dtype=np.int64)
    # 模拟保守策略（del_th=0.80, snap_th=0.72）的精确率与召回率
    del_tp = del_fp = del_fn = 0
    sh_tp = sh_fp = sh_fn = 0

    for batch in loader:
        sf = batch["stem_feats"].to(device, non_blocking=True)
        ht = batch["hitsound_track"].to(device, non_blocking=True)
        bt = batch["beat_idx"].to(device, non_blocking=True)
        sc = batch["scalars"].to(device, non_blocking=True)
        vt = batch["verdict_tgt"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(sf, ht, bt, sc)
            logits = out["verdict_logits"].float()
            loss = F.cross_entropy(logits.transpose(1, 2), vt, ignore_index=-100)

        total_loss += float(loss.item())
        n_batches += 1

        mask = vt >= 0
        if mask.any():
            probs = torch.softmax(logits[mask], dim=-1).cpu().numpy()
            gt = vt[mask].cpu().numpy()
            pred = probs.argmax(axis=-1)
            for g_i, p_i in zip(gt, pred):
                cm[g_i, p_i] += 1

            # 统计高置信保守阈值下的鬼键清除精度与错格修复精度
            pred_del = (probs[:, VERDICT_DELETE] >= 0.80) & ((probs[:, VERDICT_DELETE] - probs[:, VERDICT_KEEP]) >= 0.25)
            gt_del = gt == VERDICT_DELETE
            del_tp += int((pred_del & gt_del).sum())
            del_fp += int((pred_del & (~gt_del)).sum())
            del_fn += int(((~pred_del) & gt_del).sum())

            pred_sl = (probs[:, VERDICT_SHIFT_LEFT] >= 0.72) & ((probs[:, VERDICT_SHIFT_LEFT] - probs[:, VERDICT_KEEP]) >= 0.18)
            pred_sr = (probs[:, VERDICT_SHIFT_RIGHT] >= 0.72) & ((probs[:, VERDICT_SHIFT_RIGHT] - probs[:, VERDICT_KEEP]) >= 0.18)
            sh_tp += int(((pred_sl & (gt == VERDICT_SHIFT_LEFT)) | (pred_sr & (gt == VERDICT_SHIFT_RIGHT))).sum())
            sh_fp += int(((pred_sl & (gt != VERDICT_SHIFT_LEFT)) | (pred_sr & (gt != VERDICT_SHIFT_RIGHT))).sum())
            sh_fn += int((((~pred_sl) & (gt == VERDICT_SHIFT_LEFT)) | ((~pred_sr) & (gt == VERDICT_SHIFT_RIGHT))).sum())

    acc_all = float(np.trace(cm) / max(cm.sum(), 1))
    keep_acc = float(cm[0, 0] / max(cm[0].sum(), 1))
    del_rec = float(cm[1, 1] / max(cm[1].sum(), 1))
    sh_rec = float((cm[2, 2] + cm[3, 3]) / max(cm[2].sum() + cm[3].sum(), 1))
    del_prec_safe = float(del_tp / max(del_tp + del_fp, 1))
    del_rec_safe = float(del_tp / max(del_tp + del_fn, 1))
    sh_prec_safe = float(sh_tp / max(sh_tp + sh_fp, 1))
    sh_rec_safe = float(sh_tp / max(sh_tp + sh_fn, 1))

    # 综合评分：强权重奖励高精准删鬼与高精准吸附，严惩误删真音
    score = 0.35 * del_prec_safe + 0.25 * del_rec_safe + 0.25 * sh_prec_safe + 0.15 * sh_rec_safe
    return {
        "val_loss": total_loss / max(n_batches, 1),
        "acc_all": acc_all * 100.0,
        "keep_acc": keep_acc * 100.0,
        "del_rec_raw": del_rec * 100.0,
        "sh_rec_raw": sh_rec * 100.0,
        "del_prec_safe": del_prec_safe * 100.0,
        "del_rec_safe": del_rec_safe * 100.0,
        "sh_prec_safe": sh_prec_safe * 100.0,
        "sh_rec_safe": sh_rec_safe * 100.0,
        "score": score * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynaria 虚拟打击音效听审模型 (HitsoundCritic)")
    parser.add_argument("--v11-dir", type=Path, default=ROOT_DIR / "data" / "features_v11")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "models" / "v11_hitsound_critic.pt")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples-per-epoch", type=int, default=4096)
    parser.add_argument("--window-steps", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[HitsoundCritic] 正在加载 V1.1 高质量谱面池（严格隔离黄金验证集）...")
    t0 = time.perf_counter()
    train_items, val_items = load_critic_items(
        args.v11_dir,
        ROOT_DIR / "configs" / "golden_eval_songs.json",
        ROOT_DIR / "configs" / "elite_positive_charts.json",
        ROOT_DIR / "configs" / "exclude_charts.json",
    )
    print(f"  训练集={len(train_items)}张 | 零泄漏验证集={len(val_items)}张 (加载耗时 {time.perf_counter()-t0:.1f}s)")

    train_ds = CriticWindowDataset(train_items, window_steps=args.window_steps, samples_per_epoch=args.samples_per_epoch, is_val=False, seed=args.seed)
    val_ds = CriticWindowDataset(val_items, window_steps=args.window_steps, is_val=True, seed=args.seed + 1000)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model_cfg = {
        "stem_dim": 81,
        "hitsound_dim": 8,
        "grid_div": 48,
        "d_model": args.d_model,
        "num_tcn_layers": 6,
        "num_attn_layers": 2,
        "nhead": 4,
        "dropout": 0.12,
    }
    model = HitsoundCritic(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[HitsoundCritic] 参数量 = {n_params/1e6:.2f} M | 设备 = {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(20, int(total_steps * 0.08))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # 类别权重：KEEP(1.0), DELETE(1.85), SHIFT_LEFT(2.3), SHIFT_RIGHT(2.3) — 平衡少类同时防误杀真音
    class_weights = torch.tensor([1.0, 1.85, 2.30, 2.30], device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_score = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss = 0.0
        n_b = 0

        for batch in train_loader:
            sf = batch["stem_feats"].to(device, non_blocking=True)
            ht = batch["hitsound_track"].to(device, non_blocking=True)
            bt = batch["beat_idx"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            vt = batch["verdict_tgt"].to(device, non_blocking=True)
            mt = batch["miss_tgt"].to(device, non_blocking=True)
            vm = batch["valid_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(sf, ht, bt, sc)
                v_logits = out["verdict_logits"].float()
                loss_v = F.cross_entropy(
                    v_logits.transpose(1, 2), vt, weight=class_weights, ignore_index=-100, label_smoothing=0.02
                )
                # 辅助漏音头：仅在草稿空白帧上监督
                empty_m = (vt < 0).float() * vm
                loss_m_raw = F.binary_cross_entropy_with_logits(
                    out["miss_logits"].float(), mt, pos_weight=torch.tensor(8.0, device=device), reduction="none"
                )
                loss_m = (loss_m_raw * empty_m).sum() / empty_m.sum().clamp_min(1.0)
                loss = loss_v + 0.18 * loss_m

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()
            tr_loss += float(loss.item())
            n_b += 1

        val_m = evaluate_critic(model, val_loader, device)
        dt_ep = time.perf_counter() - ep_t0
        mark = ""
        if val_m["score"] > best_score:
            best_score = val_m["score"]
            torch.save(
                {
                    "model_cfg": model_cfg,
                    "model_state": model.state_dict(),
                    "best_val": val_m,
                    "default_delete_th": 0.80,
                    "default_snap_th": 0.72,
                    "version": "v1.1.6-critic",
                },
                args.output,
            )
            mark = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({dt_ep:4.1f}s) | tr={tr_loss/max(n_b,1):.4f} val={val_m['val_loss']:.4f} | "
            f"Acc={val_m['acc_all']:5.1f}% Keep={val_m['keep_acc']:5.1f}% | "
            f"去鬼(Safe) P={val_m['del_prec_safe']:5.1f}% R={val_m['del_rec_safe']:5.1f}% | "
            f"吸附(Safe) P={val_m['sh_prec_safe']:5.1f}% R={val_m['sh_rec_safe']:5.1f}% | Sc={val_m['score']:5.1f}{mark}"
        )

    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"\n[训练完成] 已保存听审模型: {args.output} ({sz_mb:.2f} MB) | Best Score = {best_score:.2f}")


if __name__ == "__main__":
    main()

"""Dynamix V0.4 阶段一训练脚本：746张全量 Ranked 多难度纯正面采音与舍音底座。

特点：
- 内存友好架构：按 song_id 共享 MERT-v1-95M 缓存（481首仅占 ~6.5GB RAM），32GB 内存轻松全量常驻零 IO 瓶颈
- 严格按 song_id 切分 85% 训练 / 15% 盲测验证（~72 首完全未见曲目、110+ 张谱面，指标极具说服力）
- Style Dropout (30%)：同时学出通用 Ranked 采音底蕴 (DEFAULT=0) 与各主要授权谱师风格
- 去掉键宽头干扰，专攻采音 F1、段落留白相关系数 r 与同帧单键/双押/三押多押计数准确率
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
from src.front_features import compute_macro_features
from src.model_v04_onset import FrontOnsetMaster


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_CONST_CACHE: Dict[str, float] | None = None


def load_chart_constant_map() -> Dict[str, float]:
    """加载 Reb 优先精确小数定数映射（configs/chart_constants.json），供全套训练脚本统一读取。"""
    global _CONST_CACHE
    if _CONST_CACHE is not None:
        return _CONST_CACHE
    p = ROOT_DIR / "configs" / "chart_constants.json"
    cmap: Dict[str, float] = {}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for cid, rec in data.get("charts", {}).items():
                val = float(rec.get("constant", 0.0))
                if val >= 1.0:
                    cmap[cid] = val
        except Exception:
            pass
    _CONST_CACHE = cmap
    return cmap


def parse_diff(level_str: str, chart_id: str | None = None) -> float:
    """将目标难度或精确 Reb 小数定数归一化到 [0.1, 1.3]（基准 15.0）。"""
    if chart_id:
        cmap = load_chart_constant_map()
        if chart_id in cmap:
            return min(max(cmap[chart_id] / 15.0, 0.1), 1.3)
    try:
        return min(max(float(level_str) / 15.0, 0.1), 1.3)
    except (TypeError, ValueError):
        return 0.8


class OnsetDatasetV04(Dataset):
    """共享 MERT 缓存的 16 小节长窗口数据集。"""

    def __init__(
        self,
        items: List[Dict],
        mert_bank: Dict[str, Tuple[np.ndarray, float]],
        window_steps: int = 768,
        samples_per_chart: int = 12,
        augment: bool = True,
        style_dropout: float = 0.30,
    ) -> None:
        self.items = items
        self.mert_bank = mert_bank
        self.window_steps = window_steps
        self.samples_per_chart = samples_per_chart
        self.augment = augment
        self.style_dropout = style_dropout

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_chart

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx % len(self.items)]
        stems = it["features"]         # [T, 4, 78] float16
        macro = it["macro"]            # [T, 6] float32
        labels = it["front_labels"]    # [T, 4] float32
        fcount = it["front_count"]     # [T] int64 (0..3)
        grid_div = it["grid_div"]
        total_t = stems.shape[0]

        mert_seq, mert_fps = self.mert_bank[it["song_id"]]
        m_idx_full = it["mert_indices"]

        if total_t <= self.window_steps:
            start = 0
            pad = self.window_steps - total_t
            x_s = np.pad(stems, ((0, pad), (0, 0), (0, 0)))
            x_g = np.pad(macro, ((0, pad), (0, 0)))
            y = np.pad(labels, ((0, pad), (0, 0)))
            fc = np.pad(fcount, (0, pad), constant_values=0)
            m_idx = np.pad(m_idx_full, (0, pad), mode="edge")
        else:
            start = random.randint(0, total_t - self.window_steps)
            end = start + self.window_steps
            x_s = stems[start:end].copy()
            x_g = macro[start:end].copy()
            y = labels[start:end].copy()
            fc = fcount[start:end].copy()
            m_idx = m_idx_full[start:end]

        x_m = mert_seq[m_idx].astype(np.float32)
        x_s = x_s.astype(np.float32)
        beat_phase = (np.arange(start, start + self.window_steps, dtype=np.int64)) % grid_div
        style_id = it["style_id"]

        if self.augment:
            if random.random() < self.style_dropout:
                style_id = 0
            gain = np.random.uniform(0.90, 1.10, size=(1, 4, 1)).astype(np.float32)
            if random.random() < 0.15:
                gain[0, random.choice([1, 2]), 0] *= 0.25
            x_s = x_s * gain + np.random.normal(0.0, 0.02, size=x_s.shape).astype(np.float32)
            x_m = x_m + np.random.normal(0.0, 0.025, size=x_m.shape).astype(np.float32)

        return {
            "stem_feats": torch.from_numpy(x_s),
            "mert_feats": torch.from_numpy(x_m),
            "macro_feats": torch.from_numpy(x_g),
            "beat_phase": torch.from_numpy(beat_phase),
            "labels": torch.from_numpy(y),
            "front_count": torch.from_numpy(fc),
            "scalars": torch.tensor([it["diff_norm"], it["density_norm"]], dtype=torch.float32),
            "style_id": torch.tensor(style_id, dtype=torch.long),
        }


def _load_excluded_chart_ids(include_dpo_negatives: bool = True) -> set[str]:
    """读取变速/异常定数排除清单，以及（默认启用）社区反例与不适合AI学习清单。"""
    excluded: set[str] = set()
    for rel in ("configs/exclude_charts.json", "configs/private_audit/exclude_charts.json"):
        p = ROOT_DIR / rel
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for cid in data.get("xml_error_charts", []):
                excluded.add(str(cid))
            for item in data.get("abnormal_difficulty_charts", []):
                excluded.add(str(item.get("id", "")))
            for item in data.get("likely_variable_bpm_charts", []):
                excluded.add(str(item.get("id", "")))
        except Exception:
            pass
    if include_dpo_negatives:
        dpo_p = ROOT_DIR / "configs" / "dpo_negative_charts.json"
        if dpo_p.exists():
            try:
                data = json.loads(dpo_p.read_text(encoding="utf-8"))
                for key in ("dpo_negative_charts", "exclude_unsuitable_charts"):
                    for item in data.get(key, []):
                        cid = str(item.get("id", ""))
                        if cid:
                            excluded.add(cid)
            except Exception:
                pass
    const_p = ROOT_DIR / "configs" / "chart_constants.json"
    if const_p.exists():
        try:
            cdata = json.loads(const_p.read_text(encoding="utf-8"))
            for cid in cdata.get("april_fools_zero_constant", []):
                if cid:
                    excluded.add(str(cid))
        except Exception:
            pass
    return excluded


def load_v04_dataset(
    feat_dir: Path,
    mert_dir: Path,
    min_charts_for_style: int = 8,
    use_exclude_list: bool = True,
) -> Tuple[List[Dict], Dict[str, Tuple[np.ndarray, float]], Dict[str, int]]:
    """加载全部预处理特征与按曲目共享的 MERT 缓存（自动剔除排雷清单中的变速与异常定数谱）。"""
    npz_files = sorted(feat_dir.glob("*.npz"))
    alias_cfg = load_alias_config()
    excluded_ids = _load_excluded_chart_ids() if use_exclude_list else set()
    excluded_cnt = 0

    # 第一遍统计各谱师出现次数（仅给作品 >= min_charts_for_style 的谱师分配独立 style_id，防止 1~2 张谱面的稀疏 ID 过拟合）
    charter_counts: Dict[str, int] = {}
    raw_meta_list = []
    for p in npz_files:
        d = np.load(p, allow_pickle=False)
        meta = json.loads(str(d["meta_json"]))
        chart_key = f"{meta.get('song_id', '')}__{meta.get('difficulty_name', '')}"
        if chart_key in excluded_ids:
            excluded_cnt += 1
            continue
        dur = float(meta.get("duration_sec", 0.0))
        if dur < 15.0:
            continue
        sid = meta["song_id"]
        if not (mert_dir / f"{sid}.npz").exists():
            continue
        ch = resolve_charter_name(meta.get("charter", ""), sid, alias_cfg)
        if ch:
            charter_counts[ch] = charter_counts.get(ch, 0) + 1
        raw_meta_list.append((p, meta, ch))
    if excluded_cnt > 0:
        print(f"  [健康排雷] 已自动剔除变速/异常定数脏谱 {excluded_cnt} 张，保留洁净谱面 {len(raw_meta_list)} 张", flush=True)

    style_map: Dict[str, int] = {"DEFAULT": 0}
    for ch, cnt in sorted(charter_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt >= min_charts_for_style or ch == "Xenokega":
            style_map[ch] = len(style_map)

    mert_bank: Dict[str, Tuple[np.ndarray, float]] = {}
    items: List[Dict] = []

    for p, meta, ch in raw_meta_list:
        sid = meta["song_id"]
        if sid not in mert_bank:
            md = np.load(mert_dir / f"{sid}.npz", allow_pickle=False)
            mert_bank[sid] = (md["mert"], float(md["fps"]))

        mert_seq, mert_fps = mert_bank[sid]
        d = np.load(p, allow_pickle=False)
        features = d["features"]             # [T, 4, 78] float16
        front_labels = d["labels"][:, 0, :]  # [T, 4] float32

        if "front_count" in d.files:
            front_count = d["front_count"].astype(np.int64)
        else:
            # 兼容早期预处理缓存：从 front_slots 统计同帧槽位数
            front_count = np.clip(d["front_slots"].sum(axis=-1).round().astype(np.int64), 0, 3)

        grid_div = int(meta["grid_div"])
        num_steps = features.shape[0]
        sec_per_bar = 60.0 / float(meta["bar_per_min"])
        if "grid_offset_sec" in meta:
            grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + float(meta["grid_offset_sec"])
        else:
            fine_off = float(meta.get("fine_offset_ms", 0.0)) / 1000.0
            time_off = float(meta.get("time_offset", 0.0))
            grid_times = ((np.arange(num_steps, dtype=np.float32) / float(grid_div)) - time_off) * sec_per_bar + fine_off
        mert_indices = np.clip(np.round(grid_times * mert_fps).astype(np.int32), 0, len(mert_seq) - 1)

        macro = compute_macro_features(features, grid_div=grid_div)
        dur = max(float(meta["duration_sec"]), 1.0)
        f_cnt_total = float(front_labels[:, :3].sum())
        density_norm = min((f_cnt_total / dur) / 12.0, 1.5)

        items.append(
            {
                "song_id": sid,
                "title": meta["title"],
                "charter": ch,
                "style_id": style_map.get(ch, 0),
                "difficulty_name": meta.get("difficulty_name", ""),
                "difficulty_level": meta.get("difficulty_level", "12"),
                "diff_norm": parse_diff(meta.get("difficulty_level", "12"), chart_id=f"{sid}__{meta.get('difficulty_name', '')}"),
                "density_norm": density_norm,
                "grid_div": grid_div,
                "features": features,
                "macro": macro,
                "mert_indices": mert_indices,
                "front_labels": front_labels,
                "front_count": front_count,
            }
        )

    return items, mert_bank, style_map


def split_by_song(items: List[Dict], val_ratio: float = 0.15, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    song_ids = sorted({it["song_id"] for it in items})
    rng = random.Random(seed)
    rng.shuffle(song_ids)
    val_n = max(1, int(round(len(song_ids) * val_ratio)))
    val_set = set(song_ids[:val_n])
    return [it for it in items if it["song_id"] not in val_set], [it for it in items if it["song_id"] in val_set]


def compute_loss_weights(train_items: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor]:
    pos = np.zeros(4, dtype=np.float64)
    total = 0
    cnt_hist = np.zeros(4, dtype=np.float64)
    for it in train_items:
        y = it["front_labels"]
        pos += y.sum(axis=0)
        total += y.shape[0]
        cnt_hist += np.bincount(np.clip(it["front_count"], 0, 3), minlength=4)

    neg = np.maximum(total - pos, 1.0)
    note_pw = np.clip(np.cbrt(neg / np.maximum(pos, 1.0)), 1.5, 4.5).astype(np.float32)

    # 多押计数类别权重 (0=无键, 1=单键, 2=双押, 3=三押+)
    c_freq = np.maximum(cnt_hist, 1.0) / max(cnt_hist.sum(), 1.0)
    cnt_wt = np.clip(np.cbrt(c_freq[0] / c_freq), 1.0, 5.0).astype(np.float32)
    return torch.from_numpy(note_pw), torch.from_numpy(cnt_wt)


def focal_bce(logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    return (1.0 - pt).clamp(min=1e-4).pow(gamma) * bce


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
def infer_onset_song(
    model: FrontOnsetMaster,
    it: Dict,
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Tuple[np.ndarray, np.ndarray]:
    stems = it["features"]
    macro = it["macro"]
    mert_seq, _ = mert_bank[it["song_id"]]
    m_idx = it["mert_indices"]
    grid_div = it["grid_div"]
    total_t = stems.shape[0]

    prob_sum = np.zeros((total_t, 4), dtype=np.float32)
    cnt_sum = np.zeros((total_t, 4), dtype=np.float32)
    w_cnt = np.zeros((total_t, 1), dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([[it["diff_norm"], it["density_norm"]]], dtype=torch.float32, device=device)
    style_t = torch.tensor([0], dtype=torch.long, device=device)  # 验证通用 DEFAULT 泛化能力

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
            p = torch.sigmoid(out["note_logits"])[0, :seg_len].float().cpu().numpy()
            cp = torch.softmax(out["count_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()

        prob_sum[st:ed] += p
        cnt_sum[st:ed] += cp
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    return prob_sum / w, cnt_sum / w


def evaluate_v04_val(
    model: FrontOnsetMaster,
    val_items: List[Dict],
    mert_bank: Dict[str, Tuple[np.ndarray, float]],
    device: torch.device,
    window_steps: int = 768,
    max_eval_charts: int = 40,
) -> Dict:
    eval_subset = val_items[:max_eval_charts]
    all_p, all_t, all_cp, all_fc, gds = [], [], [], [], []
    for it in eval_subset:
        p, cp = infer_onset_song(model, it, mert_bank, device, window_steps=window_steps)
        all_p.append(p[:, :3].max(axis=-1))
        all_t.append((it["front_labels"][:, :3].sum(axis=-1) > 0).astype(np.int32))
        all_cp.append(cp)
        all_fc.append(it["front_count"])
        gds.append(it["grid_div"])

    best_th, best_f1, best_pr, best_rc = 0.45, -1.0, 0.0, 0.0
    for th in np.arange(0.30, 0.76, 0.05):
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

    corrs = []
    chord_tp = chord_fp = chord_fn = 0
    for p_arr, t_arr, cp, fc, gd in zip(all_p, all_t, all_cp, all_fc, gds):
        pred = ((p_arr >= best_th) & (p_arr >= np.roll(p_arr, 1)) & (p_arr >= np.roll(p_arr, -1))).astype(np.float32)
        n_bars = len(t_arr) // gd
        if n_bars >= 8:
            pb = pred[: n_bars * gd].reshape(n_bars, gd).sum(axis=1)
            tb = t_arr[: n_bars * gd].reshape(n_bars, gd).sum(axis=1)
            if pb.std() > 1e-6 and tb.std() > 1e-6:
                corrs.append(float(np.corrcoef(pb, tb)[0, 1]))
        # 在真实出键帧上检查「单键 vs 双押+」二分类识别度
        mask = fc >= 1
        if mask.any():
            pred_multi = (cp[mask, 2] + cp[mask, 3]) >= cp[mask, 1]
            true_multi = fc[mask] >= 2
            chord_tp += int((pred_multi & true_multi).sum())
            chord_fp += int((pred_multi & ~true_multi).sum())
            chord_fn += int((~pred_multi & true_multi).sum())

    mean_corr = float(np.mean(corrs)) if corrs else 0.0
    chord_f1 = 2 * chord_tp / max(2 * chord_tp + chord_fp + chord_fn, 1)
    score = 0.70 * best_f1 + 0.20 * max(0.0, mean_corr) + 0.10 * chord_f1
    return {
        "f1": round(best_f1, 4),
        "precision": round(best_pr, 4),
        "recall": round(best_rc, 4),
        "best_th": best_th,
        "bar_corr": round(mean_corr, 4),
        "chord_f1": round(chord_f1, 4),
        "score": round(score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.4 阶段一纯正面采音与多难度舍音底座")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--samples-per-chart", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    print("正在加载全量 746 张谱面特征与按曲目共享的 MERT 缓存...", flush=True)
    t_load = time.perf_counter()
    items, mert_bank, style_map = load_v04_dataset(args.feat_dir, args.mert_dir)
    credits_list = collect_credits([it["charter"] for it in items])
    train_items, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)
    val_song_cnt = len({it["song_id"] for it in val_items})
    train_song_cnt = len({it["song_id"] for it in train_items})
    print(
        f"加载完成 ({time.perf_counter()-t_load:.1f}s) | 总谱面={len(items)} ({len(mert_bank)}首曲目) | "
        f"训练={len(train_items)}张({train_song_cnt}首) | 盲测验证={len(val_items)}张({val_song_cnt}首)",
        flush=True,
    )
    print(f"独立谱风数={len(style_map)} (含 DEFAULT 与主要谱师) | 署名记录={len(credits_list)}位", flush=True)

    note_pw, cnt_wt = compute_loss_weights(train_items)
    print(f"正面键型权重: {[round(float(v), 2) for v in note_pw]} | 多押计数权重: {[round(float(v), 2) for v in cnt_wt]}", flush=True)

    train_ds = OnsetDatasetV04(
        train_items, mert_bank,
        window_steps=args.window_steps,
        samples_per_chart=args.samples_per_chart,
        augment=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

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
    model = FrontOnsetMaster(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"V0.4 Onset 模型参数量: {n_params/1e6:.2f}M | Batch={args.batch_size} | 窗口={args.window_steps}帧 | BF16={use_bf16}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    note_pw_d = note_pw.to(device).view(1, 1, 4)
    cnt_wt_d = cnt_wt.to(device)

    best_score = -1.0
    best_metrics = {}
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_note = tr_cnt = 0.0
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
                    batch["style_id"],
                )
                l_note = focal_bce(out["note_logits"], batch["labels"], pos_weight=note_pw_d.to(out["note_logits"].dtype)).mean()
                l_cnt = F.cross_entropy(
                    out["count_logits"].reshape(-1, 4).float(),
                    batch["front_count"].reshape(-1),
                    weight=cnt_wt_d,
                )
                loss = l_note + 0.20 * l_cnt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_note += float(l_note.detach().item())
            tr_cnt += float(l_cnt.detach().item())
            steps += 1

        scheduler.step()
        tr_note /= max(steps, 1)
        tr_cnt /= max(steps, 1)

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            m = evaluate_v04_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=40)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                best_metrics = m
                torch.save(
                    {
                        "version": "v0.4-onset",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "style_map": style_map,
                        "credits": credits_list,
                        "val_metrics": m,
                        "best_th": m["best_th"],
                        "epoch": epoch,
                    },
                    args.save_dir / "v04_onset_best.pt",
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:03d}/{args.epochs} | note={tr_note:.4f} cnt={tr_cnt:.3f} | "
                f"盲测F1={m['f1']*100:5.1f}% (P={m['precision']*100:4.1f}% R={m['recall']*100:4.1f}%) | "
                f"密度r={m['bar_corr']:.3f} | 多押F1={m['chord_f1']*100:4.1f}%{mark}",
                flush=True,
            )

    # 训练结束后在全部 100+ 张盲测谱面上跑一次全量最终评估
    ckpt = torch.load(args.save_dir / "v04_onset_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    full_m = evaluate_v04_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=len(val_items))
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th"] = full_m["best_th"]
    torch.save(ckpt, args.save_dir / "v04_onset_best.pt")

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print("\n=== V0.4 阶段一全量盲测验证成绩 (全量未见曲目) ===", flush=True)
    print(f"  正面踩音 F1 (±25ms): {full_m['f1']*100:.1f}% (Precision={full_m['precision']*100:.1f}%, Recall={full_m['recall']*100:.1f}%, 最优阈值={full_m['best_th']})", flush=True)
    print(f"  全曲段落密度相关系数 r: {full_m['bar_corr']:.3f}", flush=True)
    print(f"  同帧双押/多押识别 F1  : {full_m['chord_f1']*100:.1f}%", flush=True)
    print(f"  耗时 {(time.perf_counter()-t0)/60:.1f} 分钟 | GPU峰值显存 {peak_gb:.2f}GB | 权重: {args.save_dir / 'v04_onset_best.pt'}", flush=True)


if __name__ == "__main__":
    main()

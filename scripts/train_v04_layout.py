"""Dynamix V0.4 阶段二训练脚本：事件级无轨手序自回归排键模型。

直接从全部 746 张明文 Ranked 谱面提取 ~54 万颗正面音符事件（50%左右镜像等效 ~108 万颗）：
- 使用 DP 自动拆手（assign_hands_front）零成本生成左右手监督标签
- 自动挂载已预处理特征中的旋律音高（Chroma 质心）与能量线索（缺失或 20% 概率 Dropout 增强鲁棒性）
- 严格按 song_id 划分 85% 训练 / 15% 盲测验证，保存至 models/v04_layout_best.pt
"""

from __future__ import annotations

import argparse
import json
import random
import re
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

from src.chart_parser import ChartData, load_chart_from_zip
from src.credits import collect_credits, load_alias_config, resolve_charter_name
from src.hand_dp import (
    FrontNoteBrief,
    NUM_POS_BINS,
    assign_hands_front,
    mirror_pos_bin,
    pos_to_bin,
)
from src.model_v04_layout import FrontLayoutTransformer

TYPE_TO_ID = {"NORMAL": 0, "CHAIN": 1, "HOLD": 2}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_filename(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip()


def infer_diff_norm(chart: ChartData) -> float:
    from scripts.train_v04_onset import load_chart_constant_map
    cmap = load_chart_constant_map()
    cid = f"{chart.song_id}__{chart.difficulty_name}"
    if cid in cmap:
        return min(max(cmap[cid] / 15.0, 0.1), 1.3)
    m = re.search(r"(\d+)", str(chart.difficulty_level) or chart.difficulty_name)
    if m:
        return min(max(float(m.group(1)) / 15.0, 0.1), 1.3)
    return 0.85


def extract_chart_event_sequence(
    chart: ChartData,
    feat_npz_path: Path | None,
    grid_div: int = 48,
) -> Dict[str, np.ndarray] | None:
    front = [n for n in chart.notes if n.face == "front"]
    if len(front) < 24:
        return None

    # 按时间排序，同拍按横坐标从左到右排
    front.sort(key=lambda n: (round(n.start_sec, 4), n.center_pos))
    briefs = [
        FrontNoteBrief(n.start_sec, n.end_sec, n.start_bar, n.center_pos, n.note_type)
        for n in front
    ]
    hands = assign_hands_front(briefs)

    # 若存在预处理特征，取出旋律音高质心与综合能量曲线
    pitch_curve = None
    energy_curve = None
    if feat_npz_path is not None and feat_npz_path.exists():
        d = np.load(feat_npz_path, allow_pickle=False)
        X = d["features"].astype(np.float32)  # [T, 4, 78]
        chroma = 0.4 * X[:, 2, 66:78] + 0.6 * X[:, 3, 66:78]
        bins = np.arange(12, dtype=np.float32)[None, :]
        pitch_curve = (chroma * bins).sum(axis=1) / (chroma.sum(axis=1) + 1e-6) / 11.0
        energy_curve = X[:, :, 65].mean(axis=1)

    n_ev = len(front)
    note_type = np.zeros(n_ev, dtype=np.int64)
    beat_phase = np.zeros(n_ev, dtype=np.int64)
    chord_code = np.zeros(n_ev, dtype=np.int64)
    pos_bins = np.zeros(n_ev, dtype=np.int64)
    hand_arr = np.array(hands, dtype=np.int64)
    cont = np.zeros((n_ev, 9), dtype=np.float32)

    # 按同帧分组计算 chord_size & chord_idx
    groups: List[List[int]] = []
    cur = [0]
    for i in range(1, n_ev):
        if abs(front[i].start_sec - front[cur[0]].start_sec) <= 0.015:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)

    chord_info = [(1, 0)] * n_ev
    for g in groups:
        csz = min(len(g), 3)
        for k, idx in enumerate(g):
            chord_info[idx] = (csz, min(k, 2))

    diff_norm = infer_diff_norm(chart)
    prev_pitch = 0.5
    hold_end = [-10.0, -10.0]

    for i, note in enumerate(front):
        note_type[i] = TYPE_TO_ID.get(note.note_type, 0)
        beat_phase[i] = int(round(note.start_bar * grid_div)) % grid_div
        csz, cidx = chord_info[i]
        chord_code[i] = (csz - 1) * 3 + cidx
        pos_bins[i] = pos_to_bin(note.center_pos)

        dt_ms = (note.start_sec - front[i - 1].start_sec) * 1000.0 if i > 0 else 500.0
        dt_ms = max(0.0, dt_ms)
        log_dt = float(np.log1p(dt_ms / 100.0))
        is_same = 1.0 if (i > 0 and dt_ms <= 15.0) else 0.0
        hold_dur = min(max(note.end_sec - note.start_sec, 0.0), 4.0) / 4.0

        pitch = 0.5
        energy = 0.5
        if pitch_curve is not None:
            g_idx = int(np.clip(round(note.start_bar * grid_div), 0, len(pitch_curve) - 1))
            pitch = float(pitch_curve[g_idx])
            energy = float(np.clip(energy_curve[g_idx], 0.0, 1.5))
        dpitch = pitch - prev_pitch
        prev_pitch = pitch

        l_hold_act = 1.0 if note.start_sec < hold_end[0] else 0.0
        r_hold_act = 1.0 if note.start_sec < hold_end[1] else 0.0

        cont[i] = [log_dt, is_same, hold_dur, pitch, dpitch, energy, diff_norm, l_hold_act, r_hold_act]

        if note.note_type == "HOLD":
            h = int(hand_arr[i])
            hold_end[h] = max(hold_end[h], note.end_sec - 0.02)

    # 预先生成因果历史轨迹 (prev_pos, prev_hand, last_l_pos, last_r_pos)
    prev_pos = np.full(n_ev, NUM_POS_BINS, dtype=np.int64)
    prev_hand = np.full(n_ev, 2, dtype=np.int64)
    last_l = np.full(n_ev, 5, dtype=np.int64)   # 初始左手 1.5
    last_r = np.full(n_ev, 15, dtype=np.int64)  # 初始右手 3.5

    cur_l, cur_r = 5, 15
    for i in range(n_ev):
        last_l[i] = cur_l
        last_r[i] = cur_r
        if i > 0:
            prev_pos[i] = pos_bins[i - 1]
            prev_hand[i] = hand_arr[i - 1]
        if hand_arr[i] == 0:
            cur_l = int(pos_bins[i])
        else:
            cur_r = int(pos_bins[i])

    return {
        "song_id": chart.song_id,
        "title": chart.title,
        "charter": chart.charter,
        "note_type": note_type,
        "beat_phase": beat_phase,
        "chord_code": chord_code,
        "pos_bins": pos_bins,
        "hands": hand_arr,
        "prev_pos": prev_pos,
        "prev_hand": prev_hand,
        "last_l": last_l,
        "last_r": last_r,
        "cont": cont,
    }


class LayoutEventDataset(Dataset):
    """事件级窗口数据集，支持 50% 完美左右镜像（坐标翻转 + 左右手互换）。"""

    def __init__(
        self,
        seqs: List[Dict],
        seq_len: int = 128,
        samples_per_chart: int = 12,
        augment: bool = True,
    ) -> None:
        self.seqs = seqs
        self.seq_len = seq_len
        self.samples_per_chart = samples_per_chart
        self.augment = augment

    def __len__(self) -> int:
        return len(self.seqs) * self.samples_per_chart

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.seqs[idx % len(self.seqs)]
        n = len(s["pos_bins"])
        L = self.seq_len

        if n <= L:
            st = 0
            ed = n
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
        mask = np.ones(seg_len, dtype=np.float32)

        if self.augment:
            # 50% 左右镜像翻转：坐标倒序 + 左右手互换 + Hold状态互换
            if random.random() < 0.5:
                pb = np.array([mirror_pos_bin(int(v)) for v in pb], dtype=np.int64)
                pp = np.array([mirror_pos_bin(int(v)) for v in pp], dtype=np.int64)
                new_ll = np.array([mirror_pos_bin(int(v)) for v in lr], dtype=np.int64)
                new_lr = np.array([mirror_pos_bin(int(v)) for v in ll], dtype=np.int64)
                ll, lr = new_ll, new_lr
                hd = 1 - hd
                ph = np.where(ph < 2, 1 - ph, 2)
                ct[:, [7, 8]] = ct[:, [8, 7]]
                # 镜像时反转音高走向偏置的耦合，保持音高独立性

            # 20% 音频音高线索 Dropout（增强无音高或纯鼓段排键稳健性）
            if random.random() < 0.20:
                ct[:, 3] = 0.5
                ct[:, 4] = 0.0

        if pad > 0:
            nt = np.pad(nt, (0, pad))
            bp = np.pad(bp, (0, pad))
            cc = np.pad(cc, (0, pad))
            pb = np.pad(pb, (0, pad))
            hd = np.pad(hd, (0, pad))
            pp = np.pad(pp, (0, pad), constant_values=NUM_POS_BINS)
            ph = np.pad(ph, (0, pad), constant_values=2)
            ll = np.pad(ll, (0, pad), constant_values=5)
            lr = np.pad(lr, (0, pad), constant_values=15)
            ct = np.pad(ct, ((0, pad), (0, 0)))
            mask = np.pad(mask, (0, pad))

        return {
            "note_type": torch.from_numpy(nt),
            "beat_phase": torch.from_numpy(bp),
            "chord_code": torch.from_numpy(cc),
            "pos_bins": torch.from_numpy(pb),
            "hands": torch.from_numpy(hd),
            "prev_pos": torch.from_numpy(pp),
            "prev_hand": torch.from_numpy(ph),
            "last_l": torch.from_numpy(ll),
            "last_r": torch.from_numpy(lr),
            "cont": torch.from_numpy(ct),
            "mask": torch.from_numpy(mask),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.4 阶段二事件级无轨手序排键模型")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    alias_cfg = load_alias_config()

    print("正在从全量明文谱面提取正面事件流并运行 DP 自动拆手...", flush=True)
    t_load = time.perf_counter()
    zips = sorted(args.raw_dir.rglob("*.zip"))
    seqs: List[Dict] = []
    charters: List[str] = []

    for zp in zips:
        try:
            charts, _ = load_chart_from_zip(zp)
        except Exception:
            continue
        for c in charts:
            feat_p = args.feat_dir / f"{safe_filename(c.song_id)}__{safe_filename(c.difficulty_name)}.npz"
            ev = extract_chart_event_sequence(c, feat_p if feat_p.exists() else None)
            if ev is not None:
                ch = resolve_charter_name(c.charter, c.song_id, alias_cfg)
                ev["charter"] = ch
                charters.append(ch)
                seqs.append(ev)

    credits_list = collect_credits(charters)
    total_events = sum(len(s["pos_bins"]) for s in seqs)

    song_ids = sorted({s["song_id"] for s in seqs})
    rng = random.Random(args.seed)
    rng.shuffle(song_ids)
    val_set = set(song_ids[: max(1, int(round(len(song_ids) * args.val_ratio)))])
    train_seqs = [s for s in seqs if s["song_id"] not in val_set]
    val_seqs = [s for s in seqs if s["song_id"] in val_set]

    print(
        f"提取与拆手完成 ({time.perf_counter()-t_load:.1f}s) | 谱面={len(seqs)} 张 | "
        f"总正面事件={total_events:,} 颗 | 训练={len(train_seqs)} 张 | 盲测={len(val_seqs)} 张",
        flush=True,
    )

    train_ds = LayoutEventDataset(train_seqs, seq_len=args.seq_len, samples_per_chart=12, augment=True)
    val_ds = LayoutEventDataset(val_seqs, seq_len=args.seq_len, samples_per_chart=6, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "d_model": 256,
        "nhead": 8,
        "num_layers": 6,
        "grid_div": 48,
        "max_seq_len": max(256, args.seq_len),
        "dropout": 0.2,
    }
    model = FrontLayoutTransformer(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"V0.4 Layout 因果模型参数量: {n_params/1e6:.2f}M | 序列窗={args.seq_len}颗音符 | BF16={use_bf16}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        steps = 0
        for b in train_loader:
            b = {k: v.to(device) for k, v in b.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    b["note_type"], b["beat_phase"], b["chord_code"],
                    b["prev_pos"], b["prev_hand"], b["last_l"], b["last_r"], b["cont"],
                    target_hand=b["hands"],
                )
                m = b["mask"]
                denom = m.sum().clamp(min=1.0)
                l_hand = (F.cross_entropy(out["hand_logits"].transpose(1, 2).float(), b["hands"], reduction="none") * m).sum() / denom
                l_pos = (F.cross_entropy(out["pos_logits"].transpose(1, 2).float(), b["pos_bins"], reduction="none", label_smoothing=0.05) * m).sum() / denom
                loss = l_pos + 0.5 * l_hand
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.detach().item())
            steps += 1
        scheduler.step()
        tr_loss /= max(steps, 1)

        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            model.eval()
            v_loss = 0.0
            v_steps = 0
            hand_ok = pos_top1 = pos_near = total_tok = 0
            with torch.no_grad():
                for b in val_loader:
                    b = {k: v.to(device) for k, v in b.items()}
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(
                            b["note_type"], b["beat_phase"], b["chord_code"],
                            b["prev_pos"], b["prev_hand"], b["last_l"], b["last_r"], b["cont"],
                            target_hand=b["hands"],
                        )
                        m = b["mask"]
                        denom = m.sum().clamp(min=1.0)
                        l_hand = (F.cross_entropy(out["hand_logits"].transpose(1, 2).float(), b["hands"], reduction="none") * m).sum() / denom
                        l_pos = (F.cross_entropy(out["pos_logits"].transpose(1, 2).float(), b["pos_bins"], reduction="none") * m).sum() / denom
                        v_loss += float((l_pos + 0.5 * l_hand).item())
                        v_steps += 1

                        valid = m > 0.5
                        p_hand = out["hand_logits"].argmax(dim=-1)[valid]
                        t_hand = b["hands"][valid]
                        p_pos = out["pos_logits"].argmax(dim=-1)[valid]
                        t_pos = b["pos_bins"][valid]
                        hand_ok += int((p_hand == t_hand).sum().item())
                        pos_top1 += int((p_pos == t_pos).sum().item())
                        pos_near += int(((p_pos - t_pos).abs() <= 2).sum().item())  # ±0.4 单位内
                        total_tok += int(valid.sum().item())

            v_loss /= max(v_steps, 1)
            h_acc = hand_ok / max(total_tok, 1) * 100.0
            p1_acc = pos_top1 / max(total_tok, 1) * 100.0
            pn_acc = pos_near / max(total_tok, 1) * 100.0
            mark = ""
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                torch.save(
                    {
                        "version": "v0.4-layout",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "credits": credits_list,
                        "val_metrics": {
                            "val_loss": round(v_loss, 4),
                            "hand_acc": round(h_acc, 2),
                            "pos_top1": round(p1_acc, 2),
                            "pos_near_04": round(pn_acc, 2),
                        },
                        "epoch": epoch,
                    },
                    args.save_dir / "v04_layout_best.pt",
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:03d}/{args.epochs} | train={tr_loss:.3f} | val={v_loss:.3f} | "
                f"盲测左右手Acc={h_acc:5.1f}% | 精确落点={p1_acc:4.1f}% | ±0.4误差内={pn_acc:5.1f}%{mark}",
                flush=True,
            )

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\nV0.4 阶段二无轨排键训练完成！耗时 {time.perf_counter()-t0:.1f}s | GPU峰值显存 {peak_gb:.2f}GB | 权重: {args.save_dir / 'v04_layout_best.pt'}", flush=True)


if __name__ == "__main__":
    main()

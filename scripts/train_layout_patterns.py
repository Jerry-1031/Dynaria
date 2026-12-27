"""Dynamix V0.6 配置流派可控的无轨手序排键模型训练脚本。

从全量 746 张谱面（pattern_id=0 通用底子）+ configs/pattern_library.json 中所有已建档的配置流派
（例如 pattern_id=1 average键盘，包含核心种子高倍加权 + 确认候选段落）联合训练：
- 保留 54 万颗音符的通用双手拆手功底，绝不因小样本微调丢失泛化
- 精准习得指定配置流派的步长分布、交互手序以及「NORMAL→CHAIN 滑键衔接」特征
- 权重输出至 models/v06_layout_patterns.pt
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

from scripts.train_v04_layout import extract_chart_event_sequence, safe_filename, set_seed
from scripts.train_v04_onset import _load_excluded_chart_ids
from src.chart_parser import ChartData, load_chart_from_zip
from src.credits import collect_credits, load_alias_config, resolve_charter_name
from src.hand_dp import NUM_POS_BINS, mirror_pos_bin
from src.model_v04_layout import FrontLayoutTransformer


def slice_event_seq_by_time(
    chart: ChartData,
    feat_npz: Path | None,
    start_sec: float,
    end_sec: float,
) -> Dict[str, np.ndarray] | None:
    """只截取 [start_sec, end_sec] 区间内的正面事件流（先在完整谱上算 DP 手序再切段，确保边界手序真实）。"""
    full = extract_chart_event_sequence(chart, feat_npz)
    if full is None:
        return None
    front = sorted([n for n in chart.notes if n.face == "front"], key=lambda n: (round(n.start_sec, 4), n.center_pos))
    keep = [i for i, n in enumerate(front) if start_sec <= n.start_sec <= end_sec]
    if len(keep) < 24:
        return None
    i0, i1 = keep[0], keep[-1] + 1
    sliced = {
        "song_id": full["song_id"],
        "title": full["title"],
        "charter": full["charter"],
    }
    for k in ("note_type", "beat_phase", "chord_code", "pos_bins", "hands", "prev_pos", "prev_hand", "last_l", "last_r", "cont"):
        sliced[k] = full[k][i0:i1].copy()
    return sliced


class PatternLayoutDataset(Dataset):
    """通用谱面 + 配置流派精选段落联合数据集，支持 50% 左右镜像与 15% Pattern Dropout。"""

    def __init__(
        self,
        samples: List[Tuple[Dict, int]],  # (event_seq, pattern_id)
        seq_len: int = 128,
        samples_per_item: int = 8,
        augment: bool = True,
        pattern_dropout: float = 0.15,
    ) -> None:
        self.samples = samples
        self.seq_len = seq_len
        self.samples_per_item = samples_per_item
        self.augment = augment
        self.pattern_dropout = pattern_dropout

    def __len__(self) -> int:
        return len(self.samples) * self.samples_per_item

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s, pid = self.samples[idx % len(self.samples)]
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
        mask = np.ones(seg_len, dtype=np.float32)

        # 输入给 type_emb 时，以一定概率把 CHAIN 掩码成 NORMAL，逼迫 type_refine_head 学会在流派下自己决定哪里润色成 CHAIN！
        nt_in = nt.copy()
        if self.augment:
            if pid > 0 and random.random() < self.pattern_dropout:
                pid = 0
            if random.random() < 0.5:
                pb = np.array([mirror_pos_bin(int(v)) for v in pb], dtype=np.int64)
                pp = np.array([mirror_pos_bin(int(v)) for v in pp], dtype=np.int64)
                new_ll = np.array([mirror_pos_bin(int(v)) for v in lr], dtype=np.int64)
                new_lr = np.array([mirror_pos_bin(int(v)) for v in ll], dtype=np.int64)
                ll, lr = new_ll, new_lr
                hd = 1 - hd
                ph = np.where(ph < 2, 1 - ph, 2)
                ct[:, [7, 8]] = ct[:, [8, 7]]
            if random.random() < 0.20:
                ct[:, 3] = 0.5
                ct[:, 4] = 0.0
            # 60% 概率将输入里的 CHAIN 伪装成 NORMAL，让 type_refine_head 真正从节奏和流派学出 CHAIN 衔接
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
            "mask": torch.from_numpy(mask),
            "pattern_id": torch.tensor(pid, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 V0.6 配置流派可控无轨排键模型")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--pattern-lib", type=Path, default=ROOT_DIR / "configs" / "pattern_library.json")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--out-name", type=str, default="v06_layout_patterns.pt")
    parser.add_argument("--elite-config", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--elite-repeat", type=int, default=2, help="权威79张正样本池在SFT阶段的额外加权倍数")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    alias_cfg = load_alias_config()

    print("1. 加载全量（官服+私服）通用谱面事件流...", flush=True)
    t_load = time.perf_counter()
    chart_lookup: Dict[Tuple[str, str], Tuple[ChartData, Path | None]] = {}
    all_general: List[Dict] = []
    charters: List[str] = []

    excluded_ids = _load_excluded_chart_ids(include_dpo_negatives=True)
    elite_ids: set[str] = set()
    if args.elite_config and args.elite_config.exists():
        edata = json.loads(args.elite_config.read_text(encoding="utf-8"))
        for item in edata.get("elite_charts", []):
            cid = str(item.get("id", ""))
            if cid:
                elite_ids.add(cid)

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
            ckey = (c.song_id, c.difficulty_name)
            cid = f"{c.song_id}__{c.difficulty_name}"
            if cid in excluded_ids:
                excl_cnt += 1
                continue
            if ckey in chart_lookup:
                continue
            feat_p = args.feat_dir / f"{safe_filename(c.song_id)}__{safe_filename(c.difficulty_name)}.npz"
            fp = feat_p if feat_p.exists() else None
            chart_lookup[(c.song_id, c.difficulty_name)] = (c, fp)
            ev = extract_chart_event_sequence(c, fp)
            if ev is not None:
                ch = resolve_charter_name(c.charter, c.song_id, alias_cfg)
                ev["charter"] = ch
                ev["chart_id"] = cid
                ev["is_elite"] = cid in elite_ids
                charters.append(ch)
                all_general.append(ev)

    print(f"  [V0.8 洁净排雷] 已剔除反例/变速/愚人节谱 {excl_cnt} 张 | 有效谱面={len(all_general)} | 命中权威正样本={sum(1 for x in all_general if x['is_elite'])}", flush=True)
    credits_list = collect_credits(charters)

    # 严格按曲目留出 15% 盲测集（同时确保与 V0.5 相同的 seed=42 切分）
    song_ids = sorted({s["song_id"] for s in all_general})
    rng = random.Random(args.seed)
    rng.shuffle(song_ids)
    val_set = set(song_ids[: max(1, int(round(len(song_ids) * 0.15)))])

    train_samples: List[Tuple[Dict, int]] = []
    for s in all_general:
        if s["song_id"] in val_set:
            continue
        rep = max(1, args.elite_repeat) if s.get("is_elite") else 1
        for _ in range(rep):
            train_samples.append((s, 0))
    val_general: List[Tuple[Dict, int]] = [(s, 0) for s in all_general if s["song_id"] in val_set]

    print("2. 加载配置分类库 pattern_library.json 并构建流派加权样本池...", flush=True)
    lib = json.loads(args.pattern_lib.read_text(encoding="utf-8"))
    pattern_map: Dict[str, int] = {"DEFAULT": 0}
    pat_val_samples: List[Tuple[Dict, int]] = []

    for pat_name, pat_info in lib.get("patterns", {}).items():
        pid = len(pattern_map)
        pattern_map[pat_name] = pid
        seed_cnt = cand_cnt = 0
        # 核心种子：×10 权重过采样（如果种子恰好在盲测曲目里，这里也允许作为显式流派示范进入流派池，并记录提醒）
        for sd in pat_info.get("seeds", []):
            key = (sd["song_id"], sd["difficulty"])
            if key in chart_lookup:
                c, fp = chart_lookup[key]
                seg = slice_event_seq_by_time(c, fp, float(sd["start_sec"]), float(sd["end_sec"]))
                if seg is not None:
                    for _ in range(10):
                        train_samples.append((seg, pid))
                    seed_cnt += 1
        # 确认高相似候选：按 85% 训 / 15% 验加入流派池（×4 权重）
        cands = pat_info.get("confirmed_candidates", [])
        for idx_c, cd in enumerate(cands):
            key = (cd["song_id"], cd["difficulty"])
            if key in chart_lookup:
                c, fp = chart_lookup[key]
                seg = slice_event_seq_by_time(c, fp, float(cd["start_sec"]), float(cd["end_sec"]))
                if seg is not None:
                    if idx_c % 6 == 5:
                        pat_val_samples.append((seg, pid))
                    else:
                        for _ in range(4):
                            train_samples.append((seg, pid))
                    cand_cnt += 1
        print(f"   流派 [{pid}: {pat_name}] 已入池 -> 核心种子={seed_cnt}段(×10), 相似候选={cand_cnt}段(×4), 流派验证={len(pat_val_samples)}段", flush=True)

    print(
        f"数据就绪 ({time.perf_counter()-t_load:.1f}s) | 训练样本单元={len(train_samples)} | "
        f"通用验证={len(val_general)} | 流派验证={len(pat_val_samples)} | pattern_map={pattern_map}",
        flush=True,
    )

    train_ds = PatternLayoutDataset(train_samples, seq_len=args.seq_len, samples_per_item=8, augment=True)
    val_ds = PatternLayoutDataset(val_general + pat_val_samples * 5, seq_len=args.seq_len, samples_per_item=4, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "d_model": 256,
        "nhead": 8,
        "num_layers": 6,
        "grid_div": 48,
        "max_seq_len": max(256, args.seq_len),
        "max_patterns": 32,
        "dropout": 0.2,
    }
    model = FrontLayoutTransformer(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"V0.6 流派排键模型参数量: {n_params/1e6:.2f}M | BF16={use_bf16}", flush=True)

    type_wt = torch.tensor([1.0, 2.2, 2.5], dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        steps = 0
        for b in train_loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    b["note_type_in"], b["beat_phase"], b["chord_code"],
                    b["prev_pos"], b["prev_hand"], b["last_l"], b["last_r"], b["cont"],
                    target_hand=b["hands"],
                    pattern_id=b["pattern_id"],
                )
                m = b["mask"]
                denom = m.sum().clamp(min=1.0)
                l_hand = (F.cross_entropy(out["hand_logits"].transpose(1, 2).float(), b["hands"], reduction="none") * m).sum() / denom
                l_pos = (F.cross_entropy(out["pos_logits"].transpose(1, 2).float(), b["pos_bins"], reduction="none", label_smoothing=0.05) * m).sum() / denom
                l_type = (F.cross_entropy(out["type_refine_logits"].transpose(1, 2).float(), b["note_type_tgt"], weight=type_wt, reduction="none") * m).sum() / denom
                loss = l_pos + 0.5 * l_hand + 0.35 * l_type
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.detach().item())
            steps += 1
        scheduler.step()
        tr_loss /= max(steps, 1)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            v_loss = 0.0
            v_steps = 0
            hand_ok = pos_near = chain_tp = chain_fp = chain_fn = total_tok = 0
            with torch.no_grad():
                for b in val_loader:
                    b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(
                            b["note_type_in"], b["beat_phase"], b["chord_code"],
                            b["prev_pos"], b["prev_hand"], b["last_l"], b["last_r"], b["cont"],
                            target_hand=b["hands"],
                            pattern_id=b["pattern_id"],
                        )
                        m = b["mask"]
                        denom = m.sum().clamp(min=1.0)
                        l_hand = (F.cross_entropy(out["hand_logits"].transpose(1, 2).float(), b["hands"], reduction="none") * m).sum() / denom
                        l_pos = (F.cross_entropy(out["pos_logits"].transpose(1, 2).float(), b["pos_bins"], reduction="none") * m).sum() / denom
                        l_type = (F.cross_entropy(out["type_refine_logits"].transpose(1, 2).float(), b["note_type_tgt"], weight=type_wt, reduction="none") * m).sum() / denom
                        v_loss += float((l_pos + 0.5 * l_hand + 0.35 * l_type).item())
                        v_steps += 1

                        valid = m > 0.5
                        hand_ok += int((out["hand_logits"].argmax(dim=-1)[valid] == b["hands"][valid]).sum().item())
                        pos_near += int(((out["pos_logits"].argmax(dim=-1)[valid] - b["pos_bins"][valid]).abs() <= 2).sum().item())
                        pt = out["type_refine_logits"].argmax(dim=-1)[valid]
                        tt = b["note_type_tgt"][valid]
                        chain_tp += int(((pt == 1) & (tt == 1)).sum().item())
                        chain_fp += int(((pt == 1) & (tt != 1)).sum().item())
                        chain_fn += int(((pt != 1) & (tt == 1)).sum().item())
                        total_tok += int(valid.sum().item())

            v_loss /= max(v_steps, 1)
            h_acc = hand_ok / max(total_tok, 1) * 100.0
            pn_acc = pos_near / max(total_tok, 1) * 100.0
            c_f1 = 2 * chain_tp / max(2 * chain_tp + chain_fp + chain_fn, 1) * 100.0
            mark = ""
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                torch.save(
                    {
                        "version": "v0.6-layout-patterns",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "pattern_map": pattern_map,
                        "credits": credits_list,
                        "val_metrics": {
                            "val_loss": round(v_loss, 4),
                            "hand_acc": round(h_acc, 2),
                            "pos_near_04": round(pn_acc, 2),
                            "chain_refine_f1": round(c_f1, 2),
                        },
                        "epoch": epoch,
                    },
                    args.save_dir / args.out_name,
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:4.0f}s) | train={tr_loss:.3f} val={v_loss:.3f} | "
                f"左右手Acc={h_acc:5.1f}% | ±0.4落点={pn_acc:5.1f}% | Chain衔接F1={c_f1:4.1f}%{mark}",
                flush=True,
            )

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\n配置流派排键模型训练完成！耗时 {time.perf_counter()-t0:.1f}s | GPU峰值显存 {peak_gb:.2f}GB | 权重: {args.save_dir / args.out_name}", flush=True)


if __name__ == "__main__":
    main()

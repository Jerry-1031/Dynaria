"""Dynamix V0.9 阶段二一体化训练脚本：无轨 12 类《齐民要术》×Dynamix 逐音符键型 SFT + 精英反家谱 DPO。

核心特性（完全尊重 Dynamix 无轨连续几何，不硬套 4K 定轨）：
1. 自动对全量洁净曲库（剔除 44 张脏谱/反例）逐音符标注 12 类无轨键型：
   DEFAULT / JUMPTRILL(对拍) / SPLITTRILL(对切) / CHORDJACK(叠键拍砖) /
   ROLL_INOUT(内外滚) / STAIRCASE(楼梯折返) / STREAM_SS(单乱交互) /
   JUMPSTREAM(双押切JS) / HANDSTREAM(三押切HS) / TECH_BROKEN(断切多级乱) /
   LN_TECH(压条密度/短Hold阶梯) / CHAIN_WAVE(红键滑梯)
   外加保留 pattern_library.json 的宏观流派（如 average键盘），实现微观键型与宏观流派全兼容！
2. Phase 1（SFT，30轮）：权威 79 张精品池 ×2、50% 左右镜像、25% 键型 Dropout，训练逐音符 [B, L] 键型条件排键模型；
3. Phase 2（精英反家谱 DPO，8轮）：加载 19 张社区真实烂手感反例谱 + 合成 4 类反例（在 CHORDJACK 帧智能豁免合理纵连），
   权威精品池 ×6 收口，最终输出至 models/v09_layout_best.pt（grammar_enabled=True）。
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.dpo_finetune_layout import RealBadLayoutDataset, load_dpo_registry, tag_real_bad_transitions
from scripts.train_layout_patterns import slice_event_seq_by_time
from scripts.train_v04_layout import extract_chart_event_sequence, safe_filename, set_seed
from src.chart_parser import ChartData, load_chart_from_zip
from src.credits import collect_credits, load_alias_config, resolve_charter_name
from src.hand_dp import NUM_POS_BINS, mirror_pos_bin
from src.model_v04_layout import FrontLayoutTransformer
from src.pattern_grammar import GRAMMAR_NAMES, GRAMMAR_TO_ID, tag_chart_grammar_tokens


def attach_grammar_tokens(chart: ChartData, ev: Dict[str, np.ndarray]) -> np.ndarray:
    """与 extract_chart_event_sequence 完全同序提取正面事件属性并打上逐音符无轨键型 ID。"""
    front = sorted(
        [n for n in chart.notes if n.face == "front"],
        key=lambda n: (round(n.start_sec, 4), n.center_pos),
    )
    bars = np.array([float(n.start_bar) for n in front], dtype=np.float32)
    end_bars = np.array([float(n.end_bar) for n in front], dtype=np.float32)
    centers = np.array([float(n.center_pos) for n in front], dtype=np.float32)
    widths = np.array([float(n.width) for n in front], dtype=np.float32)
    ntypes = ev["note_type"]
    g_ids = tag_chart_grammar_tokens(bars, end_bars, centers, widths, ntypes, bpm=float(chart.bpm))
    ev["grammar_ids"] = g_ids
    return g_ids


class GrammarLayoutDataset(Dataset):
    """逐音符无轨键型条件排键数据集（50% 镜像 + 25% 键型 Dropout + 60% CHAIN 掩码润色学习）。"""

    def __init__(
        self,
        samples: List[Tuple[Dict, int]],  # (ev, override_pid: 0=使用逐音符grammar_ids, >0=宏观流派如average键盘)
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
        if override_pid > 0:
            pid_seq = np.full(seg_len, override_pid, dtype=np.int64)
        else:
            pid_seq = s["grammar_ids"][st:ed].copy()
        mask = np.ones(seg_len, dtype=np.float32)

        nt_in = nt.copy()
        if self.augment:
            if random.random() < self.pattern_dropout:
                pid_seq[:] = 0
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
            "pattern_id": torch.from_numpy(pid_seq),
            "mask": torch.from_numpy(mask),
        }


@torch.no_grad()
def evaluate_sft(model: FrontLayoutTransformer, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    h_ok = p_exact = p_tol1 = p_tol2 = tot = 0
    ch_tp = ch_fp = ch_fn = 0
    for b in loader:
        nt_in = b["note_type_in"].to(device, non_blocking=True)
        nt_tgt = b["note_type_tgt"].to(device, non_blocking=True)
        bp = b["beat_phase"].to(device, non_blocking=True)
        cc = b["chord_code"].to(device, non_blocking=True)
        pb = b["pos_bins"].to(device, non_blocking=True)
        hd = b["hands"].to(device, non_blocking=True)
        pp = b["prev_pos"].to(device, non_blocking=True)
        ph = b["prev_hand"].to(device, non_blocking=True)
        ll = b["last_l"].to(device, non_blocking=True)
        lr = b["last_r"].to(device, non_blocking=True)
        ct = b["cont"].to(device, non_blocking=True)
        pid = b["pattern_id"].to(device, non_blocking=True)
        msk = b["mask"].to(device, non_blocking=True) > 0.5

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(nt_in, bp, cc, pp, ph, ll, lr, ct, target_hand=hd, pattern_id=pid)

        pred_h = out["hand_logits"].argmax(dim=-1)
        pred_p = out["pos_logits"].argmax(dim=-1)
        h_ok += int(((pred_h == hd) & msk).sum().item())
        diff = (pred_p - pb).abs()
        p_exact += int(((diff == 0) & msk).sum().item())
        p_tol1 += int(((diff <= 1) & msk).sum().item())
        p_tol2 += int(((diff <= 2) & msk).sum().item())
        tot += int(msk.sum().item())
        if "type_refine_logits" in out:
            pt = out["type_refine_logits"].argmax(dim=-1)
            pc = (pt == 1) & msk
            tc = (nt_tgt == 1) & msk
            ch_tp += int((pc & tc).sum().item())
            ch_fp += int((pc & ~tc).sum().item())
            ch_fn += int((~pc & tc).sum().item())

    tot = max(tot, 1)
    ch_f1 = 2 * ch_tp / max(2 * ch_tp + ch_fp + ch_fn, 1)
    return {
        "hand_acc": round(h_ok / tot, 4),
        "pos_exact": round(p_exact / tot, 4),
        "pos_tol1": round(p_tol1 / tot, 4),
        "pos_tol2": round(p_tol2 / tot, 4),
        "chain_f1": round(ch_f1, 4),
    }


def synthesize_grammar_aware_rejected(
    pb_w: torch.Tensor,
    hd_w: torch.Tensor,
    nt_w: torch.Tensor,
    pp: torch.Tensor,
    ll: torch.Tensor,
    lr: torch.Tensor,
    pid: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """键型感知 DPO 负样本合成：在 CHORDJACK 帧智能豁免合理叠键，严打扭手/狂甩/无理由硬纵连/散红。"""
    device = pb_w.device
    B, L = pb_w.shape
    pb_l = pb_w.clone()
    hd_l = hd_w.clone()
    nt_l = nt_w.clone()

    sel = (torch.rand((B, L), device=device) < 0.35) & (mask > 0.5)
    r = torch.rand((B, L), device=device)
    is_cj = (pid == GRAMMAR_TO_ID["CHORDJACK"])

    # Mode 0 (22%): 左右手反交叉扭手（类米协调）
    m0 = sel & (r < 0.22)
    cross_l = (lr + 3).clamp(0, NUM_POS_BINS - 1)
    cross_r = (ll - 3).clamp(0, NUM_POS_BINS - 1)
    pb_l = torch.where(m0 & (hd_w == 0), cross_l, pb_l)
    pb_l = torch.where(m0 & (hd_w == 1), cross_r, pb_l)

    # Mode 1 (22%): 高速跨屏狂甩手 (|dx| >= 12 bins)
    m1 = sel & (r >= 0.22) & (r < 0.44) & (pp < NUM_POS_BINS)
    far_pos = torch.where(pp < 10, (pp + 13).clamp(0, NUM_POS_BINS - 1), (pp - 13).clamp(0, NUM_POS_BINS - 1))
    pb_l = torch.where(m1, far_pos, pb_l)

    # Mode 2 (34%): 非叠键段的无理由高速硬纵连（CHORDJACK 段不误杀合理叠键）
    m2 = sel & (r >= 0.44) & (r < 0.78) & (pp < NUM_POS_BINS) & (~is_cj)
    pb_l = torch.where(m2, pp.clamp(0, NUM_POS_BINS - 1), pb_l)

    # Mode 3 (22%): 蓝顶红 / 孤立散红
    m3 = sel & (r >= 0.78) & (nt_w == 0)
    nt_l = torch.where(m3, torch.ones_like(nt_l), nt_l)

    changed = (pb_l != pb_w) | (hd_l != hd_w) | (nt_l != nt_w)
    return pb_l, hd_l, nt_l, (changed & (mask > 0.5)).float()


def compute_logp_per_token(
    model: FrontLayoutTransformer,
    nt_in: torch.Tensor,
    bp: torch.Tensor,
    cc: torch.Tensor,
    pp: torch.Tensor,
    ph: torch.Tensor,
    ll: torch.Tensor,
    lr: torch.Tensor,
    ct: torch.Tensor,
    pid: torch.Tensor,
    tgt_hd: torch.Tensor,
    tgt_pb: torch.Tensor,
    tgt_nt: torch.Tensor,
) -> torch.Tensor:
    out = model(nt_in, bp, cc, pp, ph, ll, lr, ct, target_hand=tgt_hd, pattern_id=pid)
    lp_h = F.log_softmax(out["hand_logits"].float(), dim=-1).gather(-1, tgt_hd.unsqueeze(-1)).squeeze(-1)
    lp_p = F.log_softmax(out["pos_logits"].float(), dim=-1).gather(-1, tgt_pb.unsqueeze(-1)).squeeze(-1)
    lp_t = F.log_softmax(out["type_refine_logits"].float(), dim=-1).gather(-1, tgt_nt.unsqueeze(-1)).squeeze(-1)
    return 0.30 * lp_h + 0.55 * lp_p + 0.15 * lp_t


@torch.no_grad()
def evaluate_dpo_winrate(
    model: FrontLayoutTransformer,
    ref_model: FrontLayoutTransformer,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    ref_model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    wins = tot = 0
    margin_sum = 0.0
    for b in loader:
        nt_in = b["note_type_in"].to(device, non_blocking=True)
        nt_w = b["note_type_tgt"].to(device, non_blocking=True)
        bp = b["beat_phase"].to(device, non_blocking=True)
        cc = b["chord_code"].to(device, non_blocking=True)
        pb_w = b["pos_bins"].to(device, non_blocking=True)
        hd_w = b["hands"].to(device, non_blocking=True)
        pp = b["prev_pos"].to(device, non_blocking=True)
        ph = b["prev_hand"].to(device, non_blocking=True)
        ll = b["last_l"].to(device, non_blocking=True)
        lr = b["last_r"].to(device, non_blocking=True)
        ct = b["cont"].to(device, non_blocking=True)
        pid = b["pattern_id"].to(device, non_blocking=True)
        msk = b["mask"].to(device, non_blocking=True)

        pb_l, hd_l, nt_l, pmask = synthesize_grammar_aware_rejected(pb_w, hd_w, nt_w, pp, ll, lr, pid, msk)
        if pmask.sum().item() < 1:
            continue
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pi_w = compute_logp_per_token(model, nt_in, bp, cc, pp, ph, ll, lr, ct, pid, hd_w, pb_w, nt_w)
            pi_l = compute_logp_per_token(model, nt_in, bp, cc, pp, ph, ll, lr, ct, pid, hd_l, pb_l, nt_l)
            rf_w = compute_logp_per_token(ref_model, nt_in, bp, cc, pp, ph, ll, lr, ct, pid, hd_w, pb_w, nt_w)
            rf_l = compute_logp_per_token(ref_model, nt_in, bp, cc, pp, ph, ll, lr, ct, pid, hd_l, pb_l, nt_l)
        diff = (pi_w - rf_w) - (pi_l - rf_l)
        valid = pmask > 0.5
        wins += int((diff[valid] > 0).sum().item())
        tot += int(valid.sum().item())
        margin_sum += float(diff[valid].sum().item())
    return wins / max(tot, 1), margin_sum / max(tot, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Dynamix V0.9 阶段二（12类无轨键型 SFT + 精英反家谱 DPO）")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--pattern-lib", type=Path, default=ROOT_DIR / "configs" / "pattern_library.json")
    parser.add_argument("--elite-config", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--out-name", type=str, default="v09_layout_best.pt")
    parser.add_argument("--sft-epochs", type=int, default=28)
    parser.add_argument("--dpo-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--dpo-lr", type=float, default=1.2e-4)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    alias_cfg = load_alias_config()
    neg_front_ids, excluded_ids = load_dpo_registry()

    elite_ids: set[str] = set()
    if args.elite_config and args.elite_config.exists():
        edata = json.loads(args.elite_config.read_text(encoding="utf-8"))
        elite_ids = {str(x["id"]) for x in edata.get("elite_charts", []) if x.get("id")}

    print("1. 扫描全库洁净谱面并自动标注 12 类无轨《齐民要术》×Dynamix 逐音符键型...", flush=True)
    t_load = time.perf_counter()
    chart_lookup: Dict[Tuple[str, str], Tuple[ChartData, Path | None]] = {}
    all_general: List[Dict] = []
    real_bad_seqs: List[Dict] = []
    charters: List[str] = []
    token_hist = Counter()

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
            if ckey in chart_lookup:
                continue
            feat_p = args.feat_dir / f"{safe_filename(c.song_id)}__{safe_filename(c.difficulty_name)}.npz"
            fp = feat_p if feat_p.exists() else None
            chart_lookup[ckey] = (c, fp)

            if cid in neg_front_ids:
                ev_bad = extract_chart_event_sequence(c, fp)
                if ev_bad is not None:
                    ev_bad["bad_mask"] = tag_real_bad_transitions(ev_bad)
                    if float(ev_bad["bad_mask"].sum()) >= 3.0:
                        real_bad_seqs.append(ev_bad)
                excl_cnt += 1
                continue
            if cid in excluded_ids:
                excl_cnt += 1
                continue

            ev = extract_chart_event_sequence(c, fp)
            if ev is not None:
                g_ids = attach_grammar_tokens(c, ev)
                token_hist.update(g_ids.tolist())
                ch = resolve_charter_name(c.charter, c.song_id, alias_cfg)
                ev["charter"] = ch
                ev["chart_id"] = cid
                ev["is_elite"] = cid in elite_ids
                charters.append(ch)
                all_general.append(ev)

    total_notes = sum(token_hist.values())
    print(
        f"加载完成 ({time.perf_counter()-t_load:.1f}s) | 洁净谱={len(all_general)} (精品池={sum(1 for x in all_general if x['is_elite'])}) | "
        f"剔除={excl_cnt} (真实反例谱={len(real_bad_seqs)}) | 总正面音符={total_notes:,}",
        flush=True,
    )
    print("  [12类无轨键型全库自动标注分布]:", flush=True)
    for idx, name in enumerate(GRAMMAR_NAMES):
        cnt = token_hist[idx]
        print(f"    {idx:2d}. {name:12s}: {cnt:7,d} ({cnt/max(1,total_notes)*100:5.2f}%)", flush=True)

    credits_list = collect_credits(charters)

    # 注册 pattern_map：0..11 为 12 类无轨微观/段落键型，12+ 保留 pattern_library.json 宏观流派（如 average键盘）
    pattern_map: Dict[str, int] = dict(GRAMMAR_TO_ID)
    macro_pat_train: List[Tuple[Dict, int]] = []
    if args.pattern_lib.exists():
        lib = json.loads(args.pattern_lib.read_text(encoding="utf-8"))
        for pat_name, pat_info in lib.get("patterns", {}).items():
            if pat_name not in pattern_map:
                pattern_map[pat_name] = len(pattern_map)
            pid = pattern_map[pat_name]
            for seed_item in pat_info.get("seeds", []):
                key = (seed_item["song_id"], seed_item["difficulty"])
                if key in chart_lookup:
                    c, fp = chart_lookup[key]
                    sl = slice_event_seq_by_time(c, fp, float(seed_item["start_sec"]), float(seed_item["end_sec"]))
                    if sl is not None:
                        sl["grammar_ids"] = np.full(len(sl["pos_bins"]), pid, dtype=np.int64)
                        for _ in range(10):
                            macro_pat_train.append((sl, pid))

    song_ids = sorted({s["song_id"] for s in all_general})
    rng = random.Random(args.seed)
    rng.shuffle(song_ids)
    val_set = set(song_ids[: max(1, int(round(len(song_ids) * 0.15)))])

    sft_train: List[Tuple[Dict, int]] = list(macro_pat_train)
    dpo_train: List[Tuple[Dict, int]] = list(macro_pat_train)
    val_samples: List[Tuple[Dict, int]] = []
    for s in all_general:
        if s["song_id"] in val_set:
            val_samples.append((s, 0))
            continue
        rep_sft = 2 if s["is_elite"] else 1
        rep_dpo = 6 if s["is_elite"] else 1
        for _ in range(rep_sft):
            sft_train.append((s, 0))
        for _ in range(rep_dpo):
            dpo_train.append((s, 0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "d_model": 256,
        "nhead": 8,
        "num_layers": 6,
        "grid_div": 48,
        "max_seq_len": 256,
        "max_patterns": max(32, len(pattern_map) + 8),
        "dropout": 0.20,
    }
    model = FrontLayoutTransformer(**model_cfg).to(device)
    print(f"2. 启动 Phase 1 (逐音符无轨键型 SFT, {args.sft_epochs} epochs) | pattern_map={len(pattern_map)}类", flush=True)

    sft_ds = GrammarLayoutDataset(sft_train, seq_len=args.seq_len, samples_per_item=8, augment=True, pattern_dropout=0.25)
    val_ds = GrammarLayoutDataset(val_samples, seq_len=args.seq_len, samples_per_item=4, augment=False, pattern_dropout=0.0)
    sft_loader = DataLoader(sft_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.sft_epochs)
    sft_path = args.save_dir / "v09_layout_sft.pt"
    best_sft = -1.0
    t0 = time.perf_counter()

    for ep in range(1, args.sft_epochs + 1):
        model.train()
        tr_loss = 0.0
        steps = 0
        for b in sft_loader:
            nt_in = b["note_type_in"].to(device, non_blocking=True)
            nt_tgt = b["note_type_tgt"].to(device, non_blocking=True)
            bp = b["beat_phase"].to(device, non_blocking=True)
            cc = b["chord_code"].to(device, non_blocking=True)
            pb = b["pos_bins"].to(device, non_blocking=True)
            hd = b["hands"].to(device, non_blocking=True)
            pp = b["prev_pos"].to(device, non_blocking=True)
            ph = b["prev_hand"].to(device, non_blocking=True)
            ll = b["last_l"].to(device, non_blocking=True)
            lr = b["last_r"].to(device, non_blocking=True)
            ct = b["cont"].to(device, non_blocking=True)
            pid = b["pattern_id"].to(device, non_blocking=True)
            msk = b["mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(nt_in, bp, cc, pp, ph, ll, lr, ct, target_hand=hd, pattern_id=pid)
                lh = (F.cross_entropy(out["hand_logits"].transpose(1, 2).float(), hd, reduction="none") * msk).sum() / msk.sum().clamp(min=1)
                lp = (F.cross_entropy(out["pos_logits"].transpose(1, 2).float(), pb, reduction="none", label_smoothing=0.04) * msk).sum() / msk.sum().clamp(min=1)
                lt = (F.cross_entropy(out["type_refine_logits"].transpose(1, 2).float(), nt_tgt, reduction="none") * msk).sum() / msk.sum().clamp(min=1)
                loss = 0.45 * lh + 1.0 * lp + 0.30 * lt

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.detach().item())
            steps += 1
        sched.step()

        if ep == 1 or ep % 4 == 0 or ep == args.sft_epochs:
            m = evaluate_sft(model, val_loader, device)
            score = 0.35 * m["hand_acc"] + 0.50 * m["pos_tol2"] + 0.15 * m["chain_f1"]
            mark = ""
            if score > best_sft:
                best_sft = score
                torch.save(
                    {
                        "version": "v0.9-layout-sft",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "pattern_map": pattern_map,
                        "grammar_enabled": True,
                        "credits": credits_list,
                        "val_metrics": m,
                        "epoch": ep,
                    },
                    sft_path,
                )
                mark = " *BEST*"
            print(
                f"  [SFT] Ep {ep:02d}/{args.sft_epochs} ({time.perf_counter()-t0:4.0f}s) | loss={tr_loss/max(steps,1):.3f} | "
                f"Hand={m['hand_acc']*100:5.1f}% | ±0.4={m['pos_tol2']*100:5.1f}% (±0.2={m['pos_tol1']*100:5.1f}%) | ChainF1={m['chain_f1']*100:5.1f}%{mark}",
                flush=True,
            )

    # =========================================================================
    # Phase 2: 精英反家谱 DPO 对齐（以最佳 SFT 为参考模型，CHORDJACK 智能豁免）
    # =========================================================================
    print(f"\n3. 启动 Phase 2 (精英反家谱 DPO 对齐, {args.dpo_epochs} epochs, 精品池 6x + 真实反例 {len(real_bad_seqs)} 张)...", flush=True)
    sft_ckpt = torch.load(sft_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sft_ckpt["model_state"])
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    dpo_ds = GrammarLayoutDataset(dpo_train, seq_len=args.seq_len, samples_per_item=4, augment=True, pattern_dropout=0.25)
    dpo_loader = DataLoader(dpo_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    bad_loader = DataLoader(RealBadLayoutDataset(real_bad_seqs, seq_len=args.seq_len, samples_per_item=16), batch_size=16, shuffle=True, drop_last=True) if real_bad_seqs else None
    bad_iter = iter(bad_loader) if bad_loader is not None else None

    opt_dpo = torch.optim.AdamW(model.parameters(), lr=args.dpo_lr, weight_decay=1e-2)
    sched_dpo = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dpo, T_max=args.dpo_epochs)

    base_win, base_mgn = evaluate_dpo_winrate(model, ref_model, val_loader, device)
    print(f"  [DPO 基线] WinRate={base_win*100:.1f}% | Margin={base_mgn:+.3f}", flush=True)

    out_path = args.save_dir / args.out_name
    best_dpo_score = -1e9
    for ep in range(1, args.dpo_epochs + 1):
        model.train()
        dpo_l_sum = 0.0
        steps = 0
        for b in dpo_loader:
            nt_in = b["note_type_in"].to(device, non_blocking=True)
            nt_w = b["note_type_tgt"].to(device, non_blocking=True)
            bp = b["beat_phase"].to(device, non_blocking=True)
            cc = b["chord_code"].to(device, non_blocking=True)
            pb_w = b["pos_bins"].to(device, non_blocking=True)
            hd_w = b["hands"].to(device, non_blocking=True)
            pp = b["prev_pos"].to(device, non_blocking=True)
            ph = b["prev_hand"].to(device, non_blocking=True)
            ll = b["last_l"].to(device, non_blocking=True)
            lr = b["last_r"].to(device, non_blocking=True)
            ct = b["cont"].to(device, non_blocking=True)
            pid = b["pattern_id"].to(device, non_blocking=True)
            msk = b["mask"].to(device, non_blocking=True)

            pb_l, hd_l, nt_l, pmask = synthesize_grammar_aware_rejected(pb_w, hd_w, nt_w, pp, ll, lr, pid, msk)
            opt_dpo.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pi_w = compute_logp_per_token(model, nt_in, bp, cc, pp, ph, ll, lr, ct, pid, hd_w, pb_w, nt_w)
                pi_l = compute_logp_per_token(model, nt_in, bp, cc, pp, ph, ll, lr, ct, pid, hd_l, pb_l, nt_l)
                with torch.no_grad():
                    rf_w = compute_logp_per_token(ref_model, nt_in, bp, cc, pp, ph, ll, lr, ct, pid, hd_w, pb_w, nt_w)
                    rf_l = compute_logp_per_token(ref_model, nt_in, bp, cc, pp, ph, ll, lr, ct, pid, hd_l, pb_l, nt_l)

                logits_diff = args.beta * ((pi_w - rf_w) - (pi_l - rf_l))
                dpo_loss = (-F.logsigmoid(logits_diff) * pmask).sum() / pmask.sum().clamp(min=1.0)
                # 温和 SFT 锚定防止模型漂移
                sft_anchor = (-pi_w * msk).sum() / msk.sum().clamp(min=1.0)
                loss = dpo_loss + 0.18 * sft_anchor

                # 通道 B：社区真实反例坏帧压制
                if bad_iter is not None:
                    try:
                        bb = next(bad_iter)
                    except StopIteration:
                        bad_iter = iter(bad_loader)
                        bb = next(bad_iter)
                    b_nt = bb["note_type"].to(device, non_blocking=True)
                    b_bp = bb["beat_phase"].to(device, non_blocking=True)
                    b_cc = bb["chord_code"].to(device, non_blocking=True)
                    b_pb = bb["pos_bins"].to(device, non_blocking=True)
                    b_hd = bb["hands"].to(device, non_blocking=True)
                    b_pp = bb["prev_pos"].to(device, non_blocking=True)
                    b_ph = bb["prev_hand"].to(device, non_blocking=True)
                    b_ll = bb["last_l"].to(device, non_blocking=True)
                    b_lr = bb["last_r"].to(device, non_blocking=True)
                    b_ct = bb["cont"].to(device, non_blocking=True)
                    b_bm = bb["bad_mask"].to(device, non_blocking=True)
                    b_pid = torch.zeros_like(b_nt)
                    if b_bm.sum().item() >= 1.0:
                        pi_b = compute_logp_per_token(model, b_nt, b_bp, b_cc, b_pp, b_ph, b_ll, b_lr, b_ct, b_pid, b_hd, b_pb, b_nt)
                        with torch.no_grad():
                            rf_b = compute_logp_per_token(ref_model, b_nt, b_bp, b_cc, b_pp, b_ph, b_ll, b_lr, b_ct, b_pid, b_hd, b_pb, b_nt)
                        # 压低坏帧相对 ref 的对数似然
                        bad_pen = (-F.logsigmoid(-args.beta * (pi_b - rf_b)) * b_bm).sum() / b_bm.sum().clamp(min=1.0)
                        loss = loss + 0.25 * bad_pen

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_dpo.step()
            dpo_l_sum += float(dpo_loss.detach().item())
            steps += 1
        sched_dpo.step()

        if ep == 1 or ep % 2 == 0 or ep == args.dpo_epochs:
            win, mgn = evaluate_dpo_winrate(model, ref_model, val_loader, device)
            sm = evaluate_sft(model, val_loader, device)
            sc = win + 0.25 * sm["pos_tol2"] + 0.15 * sm["hand_acc"]
            mark = ""
            if sc > best_dpo_score:
                best_dpo_score = sc
                torch.save(
                    {
                        "version": "v0.9-layout-grammar-dpo",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "pattern_map": pattern_map,
                        "grammar_names": GRAMMAR_NAMES,
                        "grammar_enabled": True,
                        "credits": credits_list,
                        "val_metrics": {**sm, "dpo_winrate": round(win, 4), "dpo_margin": round(mgn, 4)},
                        "epoch": ep,
                    },
                    out_path,
                )
                mark = " *BEST*"
            print(
                f"  [DPO] Ep {ep:02d}/{args.dpo_epochs} ({time.perf_counter()-t0:4.0f}s) | dpo={dpo_l_sum/max(steps,1):.3f} | "
                f"WinRate={win*100:5.1f}% (Margin={mgn:+.3f}) | Hand={sm['hand_acc']*100:5.1f}% | ±0.4={sm['pos_tol2']*100:5.1f}%{mark}",
                flush=True,
            )

    print(f"\n=== Stage2 V0.9 训练完毕 ({(time.perf_counter()-t0)/60:.1f} 分钟) | 最终权重: {out_path} ===", flush=True)


if __name__ == "__main__":
    main()

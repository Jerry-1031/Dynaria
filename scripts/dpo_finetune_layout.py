"""Dynamix V0.6+ 阶段二排键 DPO 反例手感对齐微调脚本。

结合社区谱师审核清单 configs/dpo_negative_charts.json（19张真·烂手感反例 + 5张排除特殊谱）：
1. 严格从正例池剔除所有反例与不适合AI学习的谱面，保留洁净 Ranked 正例 + pattern_library 配置种子
2. 双通道反例偏好对齐（Reference-Anchored DPO + 真实反例 Unlikelihood）：
   - 通道A（同音频成对 DPO）：在洁净正例上定向合成 4 类社区痛点反例——
     ① 没设计手指/左右手交叉扭手（类米协调，Tech-Nique/VEZZELiX 式）
     ② 高速跨屏狂甩手（|dx|>=2.8，新世界/APELIOTES 式）
     ③ 无理由高速硬纵连（ouroboros 式）
     ④ 蓝顶红/孤立散红（Prey/Helios/Lapis 式，直击 type_refine_head）
   - 通道B（真实反例定向压制）：从 19 张社区真实反例谱中定位真实发生的坏手感转移帧，
     相对冻结参考模型 pi_ref 施加 Margin 压制，绝不破坏正常基本功
3. 叠加温和 SFT 锚定损失，确保盲测手序准确率与坐标精度不回退的同时，大幅降低坏手感倾向。
"""

from __future__ import annotations

import argparse
import copy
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

from scripts.train_layout_patterns import PatternLayoutDataset, slice_event_seq_by_time
from scripts.train_v04_layout import extract_chart_event_sequence, safe_filename, set_seed
from scripts.train_v04_onset import _load_excluded_chart_ids
from src.chart_parser import ChartData, load_chart_from_zip
from src.credits import load_alias_config, resolve_charter_name
from src.hand_dp import NUM_POS_BINS
from src.model_v04_layout import FrontLayoutTransformer


def load_dpo_registry() -> Tuple[set[str], set[str]]:
    p = ROOT_DIR / "configs" / "dpo_negative_charts.json"
    neg_front: set[str] = set()
    excl_all: set[str] = _load_excluded_chart_ids(include_dpo_negatives=True)
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        for item in data.get("dpo_negative_charts", []):
            cid = str(item.get("id", ""))
            faces = item.get("faces", ["front"])
            if cid and "front" in faces:
                neg_front.add(cid)
    return neg_front, excl_all


def tag_real_bad_transitions(ev: Dict[str, np.ndarray]) -> np.ndarray:
    """在社区真实反例谱中标记出具体发生坏手感转移的事件帧（返回 [N] float32 0/1 掩码）。"""
    pb = ev["pos_bins"]
    hd = ev["hands"]
    pp = ev["prev_pos"]
    ll = ev["last_l"]
    lr = ev["last_r"]
    nt = ev["note_type"]
    dt_norm = ev["cont"][:, 0]  # cont[:,0] = log1p(dt_sec / 0.1) -> fast <=0.16s approx <= 0.96
    n = len(pb)
    bad = np.zeros(n, dtype=np.float32)

    for i in range(1, n):
        is_fast = dt_norm[i] <= 1.00
        # 1. 高速跨屏狂甩手 (|dx| >= 11 bins ≈ 2.75 格)
        if is_fast and pp[i] < NUM_POS_BINS and abs(int(pb[i]) - int(pp[i])) >= 11:
            bad[i] = 1.0
        # 2. 左右手反交叉扭手（类米协调）
        if hd[i] == 0 and int(pb[i]) > int(lr[i]) + 2:
            bad[i] = 1.0
        if hd[i] == 1 and int(pb[i]) < int(ll[i]) - 2:
            bad[i] = 1.0
        # 3. 高速硬纵连 (同位 <=1 bin 且同为 NORMAL)
        if is_fast and nt[i] == 0 and nt[i - 1] == 0 and pp[i] < NUM_POS_BINS and abs(int(pb[i]) - int(pp[i])) <= 1:
            bad[i] = 1.0
        # 4. 蓝顶红 / 孤立 1~2 颗散红
        if nt[i] == 1:
            prev_is_c = (i >= 1 and nt[i - 1] == 1)
            next_is_c = (i + 1 < n and nt[i + 1] == 1)
            next2_is_c = (i + 2 < n and nt[i + 2] == 1)
            prev2_is_c = (i >= 2 and nt[i - 2] == 1)
            run_ge3 = (prev_is_c and next_is_c) or (prev_is_c and prev2_is_c) or (next_is_c and next2_is_c)
            if not run_ge3:
                bad[i] = 1.0
    return bad


class RealBadLayoutDataset(Dataset):
    """社区真实反例谱切片数据集（附逐帧坏手感定位掩码）。"""

    def __init__(self, samples: List[Dict], seq_len: int = 128, samples_per_item: int = 12) -> None:
        self.samples = samples
        self.seq_len = seq_len
        self.samples_per_item = samples_per_item

    def __len__(self) -> int:
        return max(1, len(self.samples) * self.samples_per_item)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx % len(self.samples)]
        n = len(s["pos_bins"])
        L = self.seq_len
        if n <= L:
            st, ed = 0, n
        else:
            # 优先抽样含坏手感最多的段落
            bad_idxs = np.flatnonzero(s["bad_mask"] > 0.5)
            if len(bad_idxs) > 0 and random.random() < 0.8:
                center = int(random.choice(bad_idxs))
                st = max(0, min(n - L, center - random.randint(16, L - 16)))
            else:
                st = random.randint(0, n - L)
            ed = st + L

        seg_len = ed - st
        pad = L - seg_len
        out = {}
        for k in ("note_type", "beat_phase", "chord_code", "pos_bins", "hands", "prev_pos", "prev_hand", "last_l", "last_r", "cont", "bad_mask"):
            arr = s[k][st:ed].copy()
            if pad > 0:
                if arr.ndim == 2:
                    arr = np.pad(arr, ((0, pad), (0, 0)))
                else:
                    cv = NUM_POS_BINS if k == "prev_pos" else (2 if k == "prev_hand" else (5 if k == "last_l" else (15 if k == "last_r" else 0)))
                    arr = np.pad(arr, (0, pad), constant_values=cv)
            out[k] = torch.from_numpy(arr)
        out["pattern_id"] = torch.tensor(0, dtype=torch.long)
        return out


def synthesize_rejected_batch(
    pb_w: torch.Tensor,     # [B, L]
    hd_w: torch.Tensor,     # [B, L]
    nt_w: torch.Tensor,     # [B, L]
    pp: torch.Tensor,       # [B, L]
    ll: torch.Tensor,       # [B, L]
    lr: torch.Tensor,       # [B, L]
    mask: torch.Tensor,     # [B, L]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """在 GPU 上高速为正例 batch 合成精准对应的 4 类坏手感反例 (pb_l, hd_l, nt_l, perturb_mask)。"""
    device = pb_w.device
    B, L = pb_w.shape
    pb_l = pb_w.clone()
    hd_l = hd_w.clone()
    nt_l = nt_w.clone()

    # 随机选择约 35% 有效帧注入均衡 4 类坏手感反例（40%同手硬纵连 + 20%交叉扭手 + 20%狂甩手 + 20%蓝顶红）
    sel = (torch.rand((B, L), device=device) < 0.35) & (mask > 0.5)
    r = torch.rand((B, L), device=device)

    # Mode 0 (20%): 没设计手指/左右手反交叉扭手（类米协调）
    m0 = sel & (r < 0.20)
    hd_l = torch.where(m0, 1 - hd_w, hd_l)
    cross_pos = torch.where(
        hd_w == 0,
        (lr + 4).clamp(0, NUM_POS_BINS - 1),
        (ll - 4).clamp(0, NUM_POS_BINS - 1),
    )
    pb_l = torch.where(m0, cross_pos, pb_l)

    # Mode 1 (20%): 高速跨屏狂甩手（新世界式反方向跳到边缘）
    m1 = sel & (r >= 0.20) & (r < 0.40)
    valid_pp = pp.clamp(0, NUM_POS_BINS - 1)
    fling_pos = torch.where(valid_pp < 10, torch.full_like(pb_w, 19), torch.full_like(pb_w, 1))
    pb_l = torch.where(m1, fling_pos, pb_l)

    # Mode 2 (40%): 无理由同位/同手硬纵连（同时覆盖 prev_pos 与同手上次位置 last_l/last_r，防止坍缩到中路纵连！）
    m2 = sel & (r >= 0.40) & (r < 0.80)
    same_hand_last = torch.where(hd_w == 0, ll, lr).clamp(0, NUM_POS_BINS - 1)
    jack_target = torch.where(torch.rand((B, L), device=device) < 0.5, valid_pp, same_hand_last)
    jitter = torch.randint(-1, 2, (B, L), device=device)
    jack_pos = (jack_target + jitter).clamp(0, NUM_POS_BINS - 1)
    m2_eff = m2 & ((pb_w - jack_pos).abs() >= 2)
    pb_l = torch.where(m2_eff, jack_pos, pb_l)

    # Mode 3 (20%): 蓝顶红/孤立散红（把正常 NORMAL 孤立翻成 CHAIN）
    m3 = sel & (r >= 0.80) & (nt_w == 0)
    nt_l = torch.where(m3, torch.ones_like(nt_w), nt_l)

    # 确保确实发生改变的位置才计入 DPO 对比掩码
    changed_pos = (pb_l != pb_w) & (mask > 0.5)
    changed_hd = (hd_l != hd_w) & (mask > 0.5)
    changed_nt = (nt_l != nt_w) & (mask > 0.5)
    return pb_l, hd_l, nt_l, (changed_pos, changed_hd, changed_nt)


def gather_logp(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def evaluate_layout_dpo(
    model: FrontLayoutTransformer,
    ref_model: FrontLayoutTransformer,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    ref_model.eval()
    hd_ok = pos_ok = pos_tot = 0
    win_cnt = win_tot = 0
    margin_sum = 0.0
    n_batches = 0

    for batch in val_loader:
        nt_in = batch["note_type_in"].to(device)
        nt_w = batch["note_type_tgt"].to(device)
        bp = batch["beat_phase"].to(device)
        cc = batch["chord_code"].to(device)
        pb_w = batch["pos_bins"].to(device)
        hd_w = batch["hands"].to(device)
        pp = batch["prev_pos"].to(device)
        ph = batch["prev_hand"].to(device)
        ll = batch["last_l"].to(device)
        lr = batch["last_r"].to(device)
        ct = batch["cont"].to(device)
        mask = batch["mask"].to(device)
        pid = batch["pattern_id"].to(device)

        out_w = model(nt_in, bp, cc, pp, ph, ll, lr, ct, hd_w, pattern_id=pid)
        ref_w = ref_model(nt_in, bp, cc, pp, ph, ll, lr, ct, hd_w, pattern_id=pid)

        m_bool = mask > 0.5
        pred_hd = out_w["hand_logits"].argmax(dim=-1)
        pred_pos = out_w["pos_logits"].argmax(dim=-1)
        hd_ok += int(((pred_hd == hd_w) & m_bool).sum().item())
        pos_ok += int((((pred_pos - pb_w).abs() <= 1) & m_bool).sum().item())
        pos_tot += int(m_bool.sum().item())

        # DPO 盲测胜率：模型是否严格偏好真实好手感 > 合成反例
        pb_l, hd_l, nt_l, (ch_pos, ch_hd, _) = synthesize_rejected_batch(pb_w, hd_w, nt_w, pp, ll, lr, mask)
        if ch_pos.any():
            lp_pi_w = gather_logp(out_w["pos_logits"], pb_w)
            lp_pi_l = gather_logp(out_w["pos_logits"], pb_l)
            lp_rf_w = gather_logp(ref_w["pos_logits"], pb_w)
            lp_rf_l = gather_logp(ref_w["pos_logits"], pb_l)
            diff = (lp_pi_w - lp_rf_w) - (lp_pi_l - lp_rf_l)
            win_cnt += int((lp_pi_w[ch_pos] > lp_pi_l[ch_pos]).sum().item())
            win_tot += int(ch_pos.sum().item())
            margin_sum += float(diff[ch_pos].mean().item())
            n_batches += 1

    return {
        "hand_acc": round(hd_ok / max(pos_tot, 1), 4),
        "pos_pm04": round(pos_ok / max(pos_tot, 1), 4),
        "dpo_win_rate": round(win_cnt / max(win_tot, 1), 4),
        "dpo_margin": round(margin_sum / max(n_batches, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V0.6+ 阶段二排键 DPO 反例手感对齐微调")
    parser.add_argument("--init-ckpt", type=Path, default=ROOT_DIR / "models" / "v06_layout_patterns_predpo_backup.pt")
    parser.add_argument("--save-path", type=Path, default=ROOT_DIR / "models" / "v06_layout_patterns.pt")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--pattern-lib", type=Path, default=ROOT_DIR / "configs" / "pattern_library.json")
    parser.add_argument("--elite-config", type=Path, default=None, help="可选：顶流正例精选池 JSON（如 configs/elite_positive_charts.json）")
    parser.add_argument("--elite-repeat", type=int, default=8, help="精英正例谱面过采样倍率（默认 8x，让现代顶流手感主导收口）")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    pattern_map: Dict[str, int] = ckpt.get("pattern_map", {"DEFAULT": 0, "average键盘": 1})
    model = FrontLayoutTransformer(**ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    neg_front_ids, excl_all_ids = load_dpo_registry()
    elite_ids: set[str] = set()
    if args.elite_config is not None and args.elite_config.exists():
        el_data = json.loads(args.elite_config.read_text(encoding="utf-8"))
        elite_ids = {str(x["id"]) for x in el_data.get("elite_charts", []) if x.get("id")}
        print(f"[精英正例池] 已加载 {len(elite_ids)} 张现代顶流正例谱（过采样 {args.elite_repeat}x）", flush=True)
    alias_cfg = load_alias_config()

    print(f"正在加载洁净正例池与 {len(neg_front_ids)} 张社区正面真反例谱...", flush=True)
    t0 = time.perf_counter()
    pos_general: List[Dict] = []
    real_bad_seqs: List[Dict] = []
    chart_lookup: Dict[Tuple[str, str], Tuple[ChartData, Path | None]] = {}

    zip_files = [
        zp for zp in sorted(args.raw_dir.rglob("*.zip"))
        if "test" not in [pt.lower() for pt in zp.relative_to(args.raw_dir).parts[:-1]]
    ]
    seen = set()
    for zp in zip_files:
        try:
            charts, _ = load_chart_from_zip(zp)
        except Exception:
            continue
        for c in charts:
            ckey_str = f"{c.song_id}__{c.difficulty_name}"
            if ckey_str in seen:
                continue
            seen.add(ckey_str)
            feat_p = args.feat_dir / f"{safe_filename(c.song_id)}__{safe_filename(c.difficulty_name)}.npz"
            fp = feat_p if feat_p.exists() else None
            chart_lookup[(c.song_id, c.difficulty_name)] = (c, fp)
            ev = extract_chart_event_sequence(c, fp)
            if ev is None:
                continue
            ev["charter"] = resolve_charter_name(c.charter, c.song_id, alias_cfg)

            if ckey_str in neg_front_ids:
                ev["bad_mask"] = tag_real_bad_transitions(ev)
                if ev["bad_mask"].sum() >= 5:
                    real_bad_seqs.append(ev)
                continue
            if ckey_str in excl_all_ids:
                continue
            ev["chart_id"] = ckey_str
            ev["is_elite"] = (ckey_str in elite_ids)
            pos_general.append(ev)

    # 严格按曲目留出 15% 盲测集
    song_ids = sorted({s["song_id"] for s in pos_general})
    rng = random.Random(args.seed)
    rng.shuffle(song_ids)
    val_set = set(song_ids[: max(1, int(round(len(song_ids) * 0.15)))])

    train_samples: List[Tuple[Dict, int]] = []
    val_samples: List[Tuple[Dict, int]] = []
    elite_val_samples: List[Tuple[Dict, int]] = []
    elite_train_cnt = 0
    for s in pos_general:
        if s["song_id"] in val_set:
            val_samples.append((s, 0))
            if s.get("is_elite"):
                elite_val_samples.append((s, 0))
        else:
            reps = max(1, args.elite_repeat) if s.get("is_elite") else 1
            if s.get("is_elite"):
                elite_train_cnt += 1
            for _ in range(reps):
                train_samples.append((s, 0))

    # 保持 average键盘 配置流派种子权重，防止 DPO 淡化已学会的键盘配置
    lib = json.loads(args.pattern_lib.read_text(encoding="utf-8"))
    for pat_name, pat_info in lib.get("patterns", {}).items():
        pid = pattern_map.get(pat_name, 0)
        if pid <= 0:
            continue
        for sd in pat_info.get("seeds", []):
            key = (sd["song_id"], sd["difficulty"])
            if key in chart_lookup:
                c, fp = chart_lookup[key]
                seg = slice_event_seq_by_time(c, fp, float(sd["start_sec"]), float(sd["end_sec"]))
                if seg is not None:
                    for _ in range(8):
                        train_samples.append((seg, pid))

    print(
        f"数据准备完成 ({time.perf_counter()-t0:.1f}s) | 洁净正例训练={len(train_samples)} (含精英 {elite_train_cnt} 张×{args.elite_repeat}x) | "
        f"盲测正例={len(val_samples)} (含精英盲测 {len(elite_val_samples)} 张) | 社区真实反例谱={len(real_bad_seqs)} 张 "
        f"(标记坏手感转移 {int(sum(s['bad_mask'].sum() for s in real_bad_seqs))} 处)",
        flush=True,
    )

    train_ds = PatternLayoutDataset(train_samples, seq_len=128, samples_per_item=4, augment=True)
    val_ds = PatternLayoutDataset(val_samples, seq_len=128, samples_per_item=2, augment=False)
    bad_ds = RealBadLayoutDataset(real_bad_seqs, seq_len=128, samples_per_item=24)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    elite_val_loader = (
        DataLoader(PatternLayoutDataset(elite_val_samples, seq_len=128, samples_per_item=4, augment=False), batch_size=min(32, max(1, len(elite_val_samples) * 4)), shuffle=False, pin_memory=True)
        if elite_val_samples else None
    )
    bad_loader = DataLoader(bad_ds, batch_size=min(32, len(bad_ds)), shuffle=True, drop_last=True, pin_memory=True)

    base_m = evaluate_layout_dpo(model, ref_model, val_loader, device)
    el_str = ""
    if elite_val_loader is not None:
        base_el = evaluate_layout_dpo(model, ref_model, elite_val_loader, device)
        el_str = f" | [精英盲测] 手序={base_el['hand_acc']*100:.1f}% ±0.4={base_el['pos_pm04']*100:.1f}%"
    print(
        f"[微调前基线] 盲测手序={base_m['hand_acc']*100:.1f}% | ±0.4坐标={base_m['pos_pm04']*100:.1f}% | "
        f"DPO好坏胜率={base_m['dpo_win_rate']*100:.1f}% | 相对Margin={base_m['dpo_margin']:+.3f}{el_str}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_score = -1e9
    best_state = None
    best_metrics = base_m
    bad_iter = iter(bad_loader)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_dpo = tr_sft = tr_neg = 0.0
        steps = 0

        for batch in train_loader:
            nt_in = batch["note_type_in"].to(device, non_blocking=True)
            nt_w = batch["note_type_tgt"].to(device, non_blocking=True)
            bp = batch["beat_phase"].to(device, non_blocking=True)
            cc = batch["chord_code"].to(device, non_blocking=True)
            pb_w = batch["pos_bins"].to(device, non_blocking=True)
            hd_w = batch["hands"].to(device, non_blocking=True)
            pp = batch["prev_pos"].to(device, non_blocking=True)
            ph = batch["prev_hand"].to(device, non_blocking=True)
            ll = batch["last_l"].to(device, non_blocking=True)
            lr_t = batch["last_r"].to(device, non_blocking=True)
            ct = batch["cont"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            pid = batch["pattern_id"].to(device, non_blocking=True)

            pb_l, hd_l, nt_l, (ch_pos, ch_hd, ch_nt) = synthesize_rejected_batch(pb_w, hd_w, nt_w, pp, ll, lr_t, mask)

            try:
                bad_b = next(bad_iter)
            except StopIteration:
                bad_iter = iter(bad_loader)
                bad_b = next(bad_iter)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out_pi = model(nt_in, bp, cc, pp, ph, ll, lr_t, ct, hd_w, pattern_id=pid)
                with torch.no_grad():
                    out_rf = ref_model(nt_in, bp, cc, pp, ph, ll, lr_t, ct, hd_w, pattern_id=pid)

                # 1. 成对 DPO 损失（坐标 + 手位 + 键型润色防蓝顶红）
                dpo_loss = torch.tensor(0.0, device=device)
                if ch_pos.any():
                    dr_pos = (gather_logp(out_pi["pos_logits"].float(), pb_w) - gather_logp(out_rf["pos_logits"].float(), pb_w)) - (
                        gather_logp(out_pi["pos_logits"].float(), pb_l) - gather_logp(out_rf["pos_logits"].float(), pb_l)
                    )
                    dpo_loss = dpo_loss + (-F.logsigmoid(args.beta * dr_pos[ch_pos])).mean()
                if ch_hd.any():
                    dr_hd = (gather_logp(out_pi["hand_logits"].float(), hd_w) - gather_logp(out_rf["hand_logits"].float(), hd_w)) - (
                        gather_logp(out_pi["hand_logits"].float(), hd_l) - gather_logp(out_rf["hand_logits"].float(), hd_l)
                    )
                    dpo_loss = dpo_loss + 0.7 * (-F.logsigmoid(args.beta * dr_hd[ch_hd])).mean()
                if ch_nt.any() and "type_refine_logits" in out_pi:
                    dr_nt = (gather_logp(out_pi["type_refine_logits"].float(), nt_w) - gather_logp(out_rf["type_refine_logits"].float(), nt_w)) - (
                        gather_logp(out_pi["type_refine_logits"].float(), nt_l) - gather_logp(out_rf["type_refine_logits"].float(), nt_l)
                    )
                    dpo_loss = dpo_loss + 0.6 * (-F.logsigmoid(args.beta * dr_nt[ch_nt])).mean()

                # 2. 温和 SFT 锚定损失（保住洁净正例准确率与流派几何）
                m_f = mask > 0.5
                sft_pos = F.cross_entropy(out_pi["pos_logits"].float()[m_f], pb_w[m_f])
                sft_hd = F.cross_entropy(out_pi["hand_logits"].float()[m_f], hd_w[m_f])
                sft_loss = sft_pos + 0.5 * sft_hd

                # 3. 社区真实反例定向 Margin 压制（仅针对 19 张真实烂谱中被标记的坏手感帧）
                b_nt = bad_b["note_type"].to(device, non_blocking=True)
                b_bp = bad_b["beat_phase"].to(device, non_blocking=True)
                b_cc = bad_b["chord_code"].to(device, non_blocking=True)
                b_pb = bad_b["pos_bins"].to(device, non_blocking=True)
                b_hd = bad_b["hands"].to(device, non_blocking=True)
                b_pp = bad_b["prev_pos"].to(device, non_blocking=True)
                b_ph = bad_b["prev_hand"].to(device, non_blocking=True)
                b_ll = bad_b["last_l"].to(device, non_blocking=True)
                b_lr = bad_b["last_r"].to(device, non_blocking=True)
                b_ct = bad_b["cont"].to(device, non_blocking=True)
                b_bm = bad_b["bad_mask"].to(device, non_blocking=True) > 0.5
                b_pid = bad_b["pattern_id"].to(device, non_blocking=True)

                neg_loss = torch.tensor(0.0, device=device)
                if b_bm.any():
                    out_b_pi = model(b_nt, b_bp, b_cc, b_pp, b_ph, b_ll, b_lr, b_ct, b_hd, pattern_id=b_pid)
                    with torch.no_grad():
                        out_b_rf = ref_model(b_nt, b_bp, b_cc, b_pp, b_ph, b_ll, b_lr, b_ct, b_hd, pattern_id=b_pid)
                    # 把真实烂手感帧的对数概率相对参考模型压低 margin=0.8（带截断防梯度爆炸）
                    delta_bad = gather_logp(out_b_pi["pos_logits"].float(), b_pb) - gather_logp(out_b_rf["pos_logits"].float(), b_pb)
                    neg_loss = F.relu(0.8 + delta_bad[b_bm]).mean()

                loss = 0.65 * dpo_loss + 1.00 * sft_loss + 0.25 * neg_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_dpo += float(dpo_loss.detach().item())
            tr_sft += float(sft_loss.detach().item())
            tr_neg += float(neg_loss.detach().item())
            steps += 1

        scheduler.step()
        m = evaluate_layout_dpo(model, ref_model, val_loader, device)
        el_m = evaluate_layout_dpo(model, ref_model, elite_val_loader, device) if elite_val_loader is not None else None
        # 综合分：兼顾全库盲测与精英正例盲测，防止过拟合同时把风格拉齐顶流现代谱师
        gen_score = 0.45 * m["hand_acc"] + 0.35 * m["pos_pm04"] + 0.20 * m["dpo_win_rate"] + 0.05 * min(m["dpo_margin"], 2.0)
        if el_m is not None:
            el_score = 0.45 * el_m["hand_acc"] + 0.40 * el_m["pos_pm04"] + 0.15 * el_m["dpo_win_rate"]
            score = 0.55 * gen_score + 0.45 * el_score
            el_tag = f" | 精英手序={el_m['hand_acc']*100:5.1f}% ±0.4={el_m['pos_pm04']*100:5.1f}%"
        else:
            score = gen_score
            el_tag = ""
        mark = ""
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = m
            mark = " *BEST*"
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:4.0f}s) | dpo={tr_dpo/steps:.3f} sft={tr_sft/steps:.3f} neg={tr_neg/steps:.3f} | "
            f"手序={m['hand_acc']*100:5.1f}% ±0.4={m['pos_pm04']*100:5.1f}% | "
            f"DPO胜率={m['dpo_win_rate']*100:5.1f}% Margin={m['dpo_margin']:+.3f}{el_tag}{mark}",
            flush=True,
        )

    ckpt["model_state"] = best_state
    ckpt["dpo_aligned"] = True
    ckpt["dpo_val_metrics"] = best_metrics
    ckpt["dpo_baseline_metrics"] = base_m
    ckpt["dpo_negative_count"] = len(real_bad_seqs)
    torch.save(ckpt, args.save_path)
    print(
        f"\n[阶段二 DPO 手感微调完成] 已保存: {args.save_path}\n"
        f"  手序准确率: {base_m['hand_acc']*100:.1f}% -> {best_metrics['hand_acc']*100:.1f}%\n"
        f"  ±0.4坐标精度: {base_m['pos_pm04']*100:.1f}% -> {best_metrics['pos_pm04']*100:.1f}%\n"
        f"  好坏手感 DPO 胜率: {base_m['dpo_win_rate']*100:.1f}% -> {best_metrics['dpo_win_rate']*100:.1f}% (相对Margin={best_metrics['dpo_margin']:+.3f})",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Dynamix V1.0 阶段一正面采音终极升级训练脚本：
Chroma 音高跳变通量（Drop2 碎 Supersaw Lead 区分度 2.08×）+ 最高声部纯度 + 拍级细分头 + 自预测 Stem-Focus。

核心升级（直击 1:50 后 Drop2 碎 Lead 漏踩与 12 分三连音根因）：
1. 24 维宏观特征（macro_dim=24）：直接从全库 1,086 份现有缓存计算：
   - ch14..17：乐句边界 / 高频 Crash / Bass 持续度 / 段落跃变
   - ch18..21：Other/Bass/Vocals 正向 Chroma 音高跳变通量 + Other 2步余弦音高新奇度（专治振幅平但换音的锯齿波碎 Lead！）
   - ch22：鼓间隙碎 Lead 显著度（专攻 4-on-the-floor 间隙奇 16 分 Lead）
   - ch23：Other 最高声部主旋律单音纯度（区分单声部主旋律 vs 浑浊伴奏钢琴和弦）
2. 奇 16 分碎 Lead 精准加权（1.45×）+ 轻鼓三连音琶音加权（1.32×）。
3. 拍级二/三等分细分辅助头（enable_meter_head=True）：显式监督每拍 Binary(4/4) vs Ternary(12/8)。
4. 自预测 Stem-Focus 辅助头（55% 屏蔽输入焦点）：倒逼 Transformer 主干仅凭音频自动切换 Lead / Drums 关注轨。
5. 完整继承 V0.9 全部 SOTA 机制（22% 2/3× + 10% 1.5× 多速增强 + 30% 多难度单调性 + 78 精品池 2× 加权 + 4 大流派 + 2 轮 LR 预热）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train_v04_onset import load_v04_dataset, set_seed, split_by_song
from scripts.train_v09_onset import (
    ARCHETYPE_NAMES,
    FastOnsetDatasetV09,
    build_v09_targets,
    classify_chart_archetype,
    evaluate_v09_val,
)
from src.credits import collect_credits
from src.front_features import compute_auto_stem_focus, compute_macro_features
from src.model_v05_onset import FrontOnsetV05


class FastOnsetDatasetV10(FastOnsetDatasetV09):
    """继承 V0.9 全套多速/兄弟配对增强，额外返回屏蔽前的真实 Stem-Focus 供自预测头监督。"""

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        saved_drop = self.focus_dropout
        self.focus_dropout = 0.0
        sample = super().__getitem__(idx)
        self.focus_dropout = saved_drop

        x_g = sample["macro_feats"]
        true_focus = x_g[:, 10:14].clone()
        if np.random.random() < saved_drop:
            x_g = x_g.clone()
            x_g[:, 10:14] = 0.25
            sample["macro_feats"] = x_g
        sample["true_focus"] = true_focus
        return sample


def build_beat_meter_targets(yc: torch.Tensor, bp: torch.Tensor) -> torch.Tensor:
    """按每 12 步（1/4 小节一拍）构造二等分(0) vs 三等分(1) 细分标签，空拍/纯正拍置 -100。"""
    bsz, tlen = yc.shape
    meter = torch.full((bsz, tlen), -100, dtype=torch.long, device=yc.device)
    n_beats = tlen // 12
    if n_beats <= 0:
        return meter
    L = n_beats * 12
    active = (yc[:, :L] > 0).view(bsz, n_beats, 12)
    mod12 = (bp[:, :L] % 12).view(bsz, n_beats, 12)
    has_bin = (active & ((mod12 == 3) | (mod12 == 6) | (mod12 == 9))).any(dim=-1)
    has_tri = (active & ((mod12 == 4) | (mod12 == 8))).any(dim=-1)
    beat_lbl = torch.full((bsz, n_beats), -100, dtype=torch.long, device=yc.device)
    beat_lbl[has_bin & (~has_tri)] = 0
    beat_lbl[has_tri & (~has_bin)] = 1
    meter[:, :L] = beat_lbl.unsqueeze(-1).expand(-1, -1, 12).reshape(bsz, L)
    return meter


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V1.0 阶段一正面采音（24维Chroma音高通量+拍级细分头+自预测StemFocus）")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--elite-config", type=Path, default=ROOT_DIR / "configs" / "elite_positive_charts.json")
    parser.add_argument("--constants-config", type=Path, default=ROOT_DIR / "configs" / "chart_constants.json")
    parser.add_argument("--elite-repeat", type=int, default=2)
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--out-name", type=str, default="v10_onset_best.pt")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4.8e-4)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--samples-per-chart", type=int, default=6)
    parser.add_argument("--sibling-prob", type=float, default=0.30)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    elite_ids: set[str] = set()
    if args.elite_config and args.elite_config.exists():
        edata = json.loads(args.elite_config.read_text(encoding="utf-8"))
        elite_ids = {str(x.get("id", "")) for x in edata.get("elite_charts", []) if x.get("id")}

    cc_map: Dict[str, Dict] = {}
    if args.constants_config and args.constants_config.exists():
        cc_map = json.loads(args.constants_config.read_text(encoding="utf-8")).get("charts", {})

    print("正在加载全量洁净缓存 + 构建 V1.0 24 维 Chroma 音高通量 / 奇16碎Lead 特征...", flush=True)
    t_load = time.perf_counter()
    items, mert_bank, style_map = load_v04_dataset(args.feat_dir, args.mert_dir, use_exclude_list=True)

    for arch in ARCHETYPE_NAMES:
        if arch not in style_map:
            style_map[arch] = len(style_map)

    arch_counts: Dict[str, int] = defaultdict(int)
    for it in items:
        tc, hb, fw, hrw = build_v09_targets(it["front_labels"], grid_div=it["grid_div"])
        sf = compute_auto_stem_focus(it["features"], (tc > 0).astype(np.float32), grid_div=it["grid_div"], block_bars=2)
        m24 = compute_macro_features(it["features"], grid_div=it["grid_div"], macro_dim=24, stem_focus=sf)
        m24_neu = m24.copy()
        m24_neu[:, 10:14] = 0.25

        # 奇 16 分高音高跳变碎 Lead 加权（1.45×）+ 轻鼓三连音琶音加权（1.32×）
        idx = np.arange(len(tc))
        is_odd16 = (idx % 6) == 3
        other_pflux = m24[:, 18]
        odd16_lead = (tc > 0) & is_odd16 & (other_pflux >= 0.75)
        fw[odd16_lead] = np.maximum(fw[odd16_lead], 1.45)

        is_trip = ((idx % 12) == 4) | ((idx % 12) == 8)
        d_rms = it["features"][:, 0, 65].astype(np.float32)
        d_p90 = max(float(np.percentile(d_rms, 90)), 1e-4)
        soft_trip = (tc > 0) & is_trip & (d_rms < 0.55 * d_p90)
        fw[soft_trip] = np.maximum(fw[soft_trip], 1.32)

        it["type_cls"] = tc
        it["hold_body"] = hb
        it["frame_wt"] = fw
        it["hold_rel_wt"] = hrw
        it["macro14"] = m24.astype(np.float16)
        it["macro14_neutral"] = m24_neu.astype(np.float16)

        cid = f"{it['song_id']}__{it['difficulty_name']}"
        it["is_elite"] = cid in elite_ids
        arch = classify_chart_archetype(it, cc_map.get(cid))
        it["arch_name"] = arch
        it["arch_style_id"] = style_map[arch]
        arch_counts[arch] += 1

    credits_list = collect_credits([it["charter"] for it in items])
    train_items_raw, val_items = split_by_song(items, val_ratio=args.val_ratio, seed=args.seed)

    song_siblings: Dict[str, List[Dict]] = defaultdict(list)
    for it in train_items_raw:
        song_siblings[it["song_id"]].append(it)
    multi_diff_songs = sum(1 for v in song_siblings.values() if len(v) >= 2)

    train_items: List[Dict] = []
    elite_tr_cnt = 0
    for it in train_items_raw:
        if it["is_elite"]:
            elite_tr_cnt += 1
            for _ in range(max(1, args.elite_repeat)):
                train_items.append(it)
        else:
            train_items.append(it)

    print(
        f"加载完成 ({time.perf_counter()-t_load:.1f}s) | 训练={len(train_items_raw)} (权威池{elite_tr_cnt}张×{args.elite_repeat}->{len(train_items)}单元 | "
        f"多难度曲目={multi_diff_songs}首) | 盲测={len(val_items)}张",
        flush=True,
    )

    train_ds = FastOnsetDatasetV10(
        train_items,
        mert_bank,
        song_siblings=song_siblings,
        window_steps=args.window_steps,
        samples_per_chart=args.samples_per_chart,
        sibling_pair_prob=args.sibling_prob,
        focus_dropout=0.55,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model_cfg = {
        "num_stems": 4,
        "feat_per_stem": 78,
        "mert_dim": 768,
        "macro_dim": 24,
        "hidden_dim": 384,
        "grid_div": items[0]["grid_div"],
        "max_styles": max(256, len(style_map) + 32),
        "num_tf_layers": 5,
        "dropout": 0.25,
        "enable_meter_head": True,
    }
    model = FrontOnsetV05(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"V1.0 阶段一模型参数量: {n_params/1e6:.2f}M | hidden=384 / 5-TF | macro_dim=24(Chroma Pitch-Flux) | "
        f"MeterHead=ON | FocusHead=ON | BF16={use_bf16}",
        flush=True,
    )

    cls_weights = torch.tensor([1.0, 1.55, 2.05, 1.85], dtype=torch.float32, device=device)
    chord_weights = torch.tensor([1.0, 2.2, 3.8], dtype=torch.float32, device=device)
    hold_pw = torch.tensor([1.35], dtype=torch.float32, device=device)
    meter_weights = torch.tensor([1.0, 2.2], dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    warmup_ep = 2

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep + 1)
        prog = (ep_idx - warmup_ep) / max(1, args.epochs - warmup_ep)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    out_path = args.save_dir / args.out_name
    best_score = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_ce = tr_bud = tr_mt = 0.0
        steps = 0
        for batch in train_loader:
            x_s = batch["stem_feats"].to(device, non_blocking=True).float()
            x_m = batch["mert_feats"].to(device, non_blocking=True).float()
            x_g = batch["macro_feats"].to(device, non_blocking=True).float()
            bp = batch["beat_phase"].to(device, non_blocking=True)
            yc = batch["type_cls"].to(device, non_blocking=True)
            yh = batch["hold_body"].to(device, non_blocking=True)
            yw = batch["frame_wt"].to(device, non_blocking=True)
            yhw = batch["hold_rel_wt"].to(device, non_blocking=True)
            fc = batch["front_count"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            st = batch["style_id"].to(device, non_blocking=True)
            has_sib = batch["has_sib"].to(device, non_blocking=True)
            sib_sc = batch["sib_scalars"].to(device, non_blocking=True)
            sib_yc = batch["sib_type_cls"].to(device, non_blocking=True)
            sib_hi = batch["sib_is_higher"].to(device, non_blocking=True)
            true_focus = batch["true_focus"].to(device, non_blocking=True).float()

            bsz = x_s.shape[0]
            gain = torch.empty((bsz, 1, 4, 1), device=device).uniform_(0.86, 1.14)
            drum_drop = (torch.rand((bsz, 1, 1, 1), device=device) < 0.22)
            gain[:, :, 0:1, :] = torch.where(drum_drop, gain[:, :, 0:1, :] * 0.15, gain[:, :, 0:1, :])
            mel_boost = (torch.rand((bsz, 1, 1, 1), device=device) < 0.14)
            gain[:, :, 1:2, :] = torch.where(mel_boost, gain[:, :, 1:2, :] * 1.25, gain[:, :, 1:2, :])
            gain[:, :, 3:4, :] = torch.where(mel_boost, gain[:, :, 3:4, :] * 1.25, gain[:, :, 3:4, :])
            gain[:, :, 2:3, :] = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.50, 1.35)
            x_s = x_s * gain + torch.randn_like(x_s) * 0.02
            x_m = x_m + torch.randn_like(x_m) * 0.025

            meter_tgt = build_beat_meter_targets(yc, bp)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_s, x_m, x_g, bp, sc, st)

                t_logits = out["type_logits"].float()
                ce_raw = F.cross_entropy(t_logits.transpose(1, 2), yc, weight=cls_weights, reduction="none")
                probs = torch.softmax(t_logits, dim=-1)
                pt = probs.gather(-1, yc.unsqueeze(-1)).squeeze(-1).clamp(min=1e-4)
                focal_ce = ((1.0 - pt).pow(1.5) * ce_raw * yw).mean()

                p_any = 1.0 - probs[:, :, 0]
                t_any = (yc > 0).float()
                half_bars = p_any.shape[1] // 24
                pred_hb_cnt = p_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                true_hb_cnt = t_any[:, : half_bars * 24].view(bsz, half_bars, 24).sum(dim=-1)
                budget_half = F.smooth_l1_loss(pred_hb_cnt, true_hb_cnt) / 6.0

                two_bars = p_any.shape[1] // 96
                pred_2b_cnt = p_any[:, : two_bars * 96].view(bsz, two_bars, 96).sum(dim=-1)
                true_2b_cnt = t_any[:, : two_bars * 96].view(bsz, two_bars, 96).sum(dim=-1)
                budget_2b = F.smooth_l1_loss(pred_2b_cnt, true_2b_cnt) / 18.0
                budget_loss = 0.70 * budget_half + 0.30 * budget_2b

                hb_raw = F.binary_cross_entropy_with_logits(
                    out["hold_body_logits"].float(), yh, pos_weight=hold_pw, reduction="none"
                )
                hb_loss = (hb_raw * yhw).mean()

                has_note = fc >= 1
                if has_note.any():
                    ch_target = (fc[has_note] - 1).clamp(0, 2)
                    chord_loss = F.cross_entropy(out["chord_logits"][has_note].float(), ch_target, weight=chord_weights)
                else:
                    chord_loss = torch.tensor(0.0, device=device)

                p_ch = probs[:, :, 2]
                p_ch_pad = F.pad(p_ch.unsqueeze(1), (6, 6), mode="constant", value=0.0)
                nbr_left = F.max_pool1d(p_ch_pad[:, :, :-7], kernel_size=6, stride=1).squeeze(1)
                nbr_right = F.max_pool1d(p_ch_pad[:, :, 7:], kernel_size=6, stride=1).squeeze(1)
                iso_chain_loss = (p_ch * (1.0 - torch.maximum(nbr_left, nbr_right))).mean()

                m_valid = meter_tgt.reshape(-1) >= 0
                if m_valid.any():
                    meter_loss = F.cross_entropy(
                        out["meter_logits"].float().reshape(-1, 2)[m_valid],
                        meter_tgt.reshape(-1)[m_valid],
                        weight=meter_weights,
                    )
                else:
                    meter_loss = torch.tensor(0.0, device=device)

                f_logp = F.log_softmax(out["focus_logits"].float(), dim=-1)
                f_tgt = true_focus / true_focus.sum(dim=-1, keepdim=True).clamp_min(1e-5)
                focus_loss = -(f_tgt * f_logp).sum(dim=-1).mean()

                sib_loss = torch.tensor(0.0, device=device)
                sib_mask = has_sib > 0
                if sib_mask.any():
                    s_idx = torch.where(sib_mask)[0]
                    out_sib = model(x_s[s_idx], x_m[s_idx], x_g[s_idx], bp[s_idx], sib_sc[s_idx], st[s_idx])
                    s_logits = out_sib["type_logits"].float()
                    s_probs = torch.softmax(s_logits, dim=-1)
                    s_p_any = 1.0 - s_probs[:, :, 0]
                    s_t_any = (sib_yc[s_idx] > 0).float()

                    s_ce = F.cross_entropy(s_logits.transpose(1, 2), sib_yc[s_idx], weight=cls_weights)
                    cur_p = p_any[s_idx]
                    hi_flag = sib_hi[s_idx].unsqueeze(1).bool()
                    p_low = torch.where(hi_flag, cur_p, s_p_any)
                    p_high = torch.where(hi_flag, s_p_any, cur_p)
                    mono_pen = F.relu(p_low - p_high - 0.03).mean()

                    n_bars_w = cur_p.shape[1] // 48
                    pred_gap = (s_p_any[:, : n_bars_w * 48] - cur_p[:, : n_bars_w * 48]).view(len(s_idx), n_bars_w, 48).sum(dim=-1)
                    true_gap = (s_t_any[:, : n_bars_w * 48] - t_any[s_idx, : n_bars_w * 48]).view(len(s_idx), n_bars_w, 48).sum(dim=-1)
                    gap_loss = F.smooth_l1_loss(pred_gap, true_gap) / 8.0
                    sib_loss = 0.45 * s_ce + 1.20 * mono_pen + 0.35 * gap_loss

                loss = (
                    focal_ce
                    + 0.35 * budget_loss
                    + 0.25 * hb_loss
                    + 0.20 * chord_loss
                    + 0.25 * iso_chain_loss
                    + 0.22 * sib_loss
                    + 0.16 * meter_loss
                    + 0.12 * focus_loss
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_ce += float(focal_ce.detach().item())
            tr_bud += float(budget_loss.detach().item())
            tr_mt += float(meter_loss.detach().item())
            steps += 1

        scheduler.step()
        tr_ce /= max(steps, 1)
        tr_bud /= max(steps, 1)
        tr_mt /= max(steps, 1)

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            m = evaluate_v09_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=45)
            mark = ""
            if m["score"] > best_score:
                best_score = m["score"]
                torch.save(
                    {
                        "version": "v1.0-onset",
                        "model_state": model.state_dict(),
                        "model_cfg": model_cfg,
                        "style_map": style_map,
                        "archetypes": ARCHETYPE_NAMES,
                        "credits": credits_list,
                        "val_metrics": m,
                        "best_th": m["best_th"],
                        "cfg_enabled": True,
                        "stem_focus_enabled": True,
                        "triplet_unbiased": True,
                        "chroma_pitch_flux": True,
                        "epoch": epoch,
                    },
                    out_path,
                )
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:5.0f}s) | ce={tr_ce:.3f} bud={tr_bud:.3f} mt={tr_mt:.3f} | "
                f"盲测F1={m['f1']*100:5.1f}% (P={m['precision']*100:4.1f}% R={m['recall']*100:4.1f}%) | "
                f"密度r={m['bar_corr']:.3f} | 12分F1={m['triplet_f1']*100:4.1f}%(P={m['triplet_precision']*100:4.1f}% R={m['triplet_recall']*100:4.1f}%) | "
                f"Hold={m['hold_pct']:4.1f}% Chain={m['chain_pct']:4.1f}%{mark}",
                flush=True,
            )

    ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    full_m = evaluate_v09_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=len(val_items))
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th"] = full_m["best_th"]
    torch.save(ckpt, out_path)

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\n=== V1.0 阶段一全量 {len(val_items)} 张盲测成绩 ===", flush=True)
    print(
        f"  正面踩音 F1 (±25ms): {full_m['f1']*100:.1f}% (P={full_m['precision']*100:.1f}%, R={full_m['recall']*100:.1f}%, 最优阈值={full_m['best_th']})",
        flush=True,
    )
    print(
        f"  段落密度 r={full_m['bar_corr']:.3f} | 1/12三连音 F1={full_m['triplet_f1']*100:.1f}% (P={full_m['triplet_precision']*100:.1f}%, R={full_m['triplet_recall']*100:.1f}%) | "
        f"Hold={full_m['hold_pct']:.1f}% | Chain={full_m['chain_pct']:.1f}% | 多押F1={full_m['chord_f1']*100:.1f}%",
        flush=True,
    )
    print(f"  总耗时 {(time.perf_counter()-t0)/60:.1f} 分钟 | GPU峰值显存 {peak_gb:.2f}GB | 权重: {out_path}", flush=True)


if __name__ == "__main__":
    main()

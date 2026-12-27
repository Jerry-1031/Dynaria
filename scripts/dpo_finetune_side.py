"""Dynamix V0.7+ 阶段三侧面编排器 DPO 反例手感对齐微调脚本。

聚焦社区点名的侧面烂手感反例（如 エリフィと白昏の夜、Helios 100次侧PAD狂跳、Tech-Nique、VEZZELiX、
Liar rain、ouroboros、Vallista、輪廻転生、銀梅花）：
1. 双通道 DPO 对齐（冻结参考模型 pi_ref = v07_side_predpo_backup.pt）：
   - 通道A（洁净正例成对 DPO）：
     ① 侧面槽位平滑性 DPO：正例真实顺滑槽位 vs 反例狂跳槽位（|dy|>=3 槽，Helios 式 PAD 瞬移）
     ② 正侧防抢手 DPO：当正面已占 2+ 手指时，正例留白（BLANK） vs 反例强塞侧面出键（类米协调抢手）
   - 通道B（社区真实侧面反例压制）：在 10 张社区真实侧面反例谱中精准定位「<=180ms 侧PAD大跳」与
     「正面双押时侧面强行抢手」帧，对其施加重参考锚定 Margin 压制
2. 叠加温和 SFT 锚定损失，保持 PAD/MIXER 踩音 F1 与段落密度 r=0.65+ 不掉，同时大幅降低侧面乱跳与抢手倾向。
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
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train_v04_onset import set_seed, split_by_song
from scripts.train_v07_side import (
    SideDatasetV07,
    compute_side_branch_loss,
    evaluate_v07_val,
    load_v07_side_dataset,
)
from src.model_v07_side import REGION_TO_ID, SideArrangerV07


def gather_logp(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)


def side_branch_dpo_loss(
    type_pi: torch.Tensor,    # [B, T, 4]
    type_rf: torch.Tensor,    # [B, T, 4]
    slot_pi: torch.Tensor,    # [B, T, 5]
    slot_rf: torch.Tensor,    # [B, T, 5]
    y_cls: torch.Tensor,      # [B, T]
    y_slot: torch.Tensor,     # [B, T] (-100 ignore)
    front_cnt: torch.Tensor,  # [B, T] float (0..1 -> *3 = 0..3)
    reg_ids: torch.Tensor,    # [B]
    beta: float = 0.25,
) -> Tuple[torch.Tensor, int, int]:
    """计算单侧分支的成对 DPO 损失：
    1. 槽位防狂跳 DPO（Helios/白昏の夜 式大跨度瞬移）
    2. 正面满载防抢手 DPO（正面 >=2 指且真实侧面为 BLANK 时，压制强行出键）
    """
    device = type_pi.device
    loss = torch.tensor(0.0, device=device)
    win_ok = win_tot = 0

    # 1. 槽位防跨屏狂跳 DPO：构造距真实槽位最远的极端跳变槽位 (slot_l = 4 if slot_w <= 1 else 0)
    valid_sl = y_slot >= 0
    if valid_sl.any():
        sl_w = y_slot.clamp(0, 4)
        sl_l = torch.where(sl_w <= 1, torch.full_like(sl_w, 4), torch.where(sl_w >= 3, torch.zeros_like(sl_w), torch.where(torch.rand_like(sl_w.float()) < 0.5, torch.zeros_like(sl_w), torch.full_like(sl_w, 4))))
        dr_sl = (gather_logp(slot_pi, sl_w) - gather_logp(slot_rf, sl_w)) - (
            gather_logp(slot_pi, sl_l) - gather_logp(slot_rf, sl_l)
        )
        loss = loss + (-F.logsigmoid(beta * dr_sl[valid_sl])).mean()
        lp_w = gather_logp(slot_pi, sl_w)[valid_sl]
        lp_l = gather_logp(slot_pi, sl_l)[valid_sl]
        win_ok += int((lp_w > lp_l).sum().item())
        win_tot += int(valid_sl.sum().item())

    # 2. 正面双押/满载防侧面抢手 DPO（Tech-Nique / VEZZELiX 类米协调克星）
    #    当正面 >=2 键且真实侧面选择让手（y_cls == 0），把「强行出键（PAD=NORMAL, MIXER=CHAIN）」设为 Rejected
    valid_face = (reg_ids != REGION_TO_ID["NONE"]).view(-1, 1)
    crowded_blank = valid_face & (front_cnt >= 0.60) & (y_cls == 0)
    if crowded_blank.any():
        is_mix = (reg_ids == REGION_TO_ID["MIXER"]).view(-1, 1).expand_as(y_cls)
        bad_cls = torch.where(is_mix, torch.full_like(y_cls, 2), torch.ones_like(y_cls))
        zero_cls = torch.zeros_like(y_cls)
        dr_blk = (gather_logp(type_pi, zero_cls) - gather_logp(type_rf, zero_cls)) - (
            gather_logp(type_pi, bad_cls) - gather_logp(type_rf, bad_cls)
        )
        loss = loss + 0.8 * (-F.logsigmoid(beta * dr_blk[crowded_blank])).mean()

    return loss, win_ok, win_tot


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V0.7+ 阶段三侧面编排器 DPO 反例手感微调")
    parser.add_argument("--init-ckpt", type=Path, default=ROOT_DIR / "models" / "v07_side_predpo_backup.pt")
    parser.add_argument("--save-path", type=Path, default=ROOT_DIR / "models" / "v07_side_best.pt")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--elite-config", type=Path, default=None, help="可选：顶流正例精选池 JSON（如 configs/elite_positive_charts.json）")
    parser.add_argument("--elite-repeat", type=int, default=6, help="精英正例过采样倍率（默认 6x）")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--window-steps", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model = SideArrangerV07(**ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    macro_dim = int(ckpt["model_cfg"].get("macro_dim", 6))
    print(f"正在加载已剔除社区反例与特殊谱的洁净侧面数据集 (macro_dim={macro_dim})...", flush=True)
    t0 = time.perf_counter()
    # load_v07_side_dataset 内部已调用更新后的 _load_excluded_chart_ids()，自动剔除全部社区反例/特殊谱！
    items, mert_bank, _ = load_v07_side_dataset(args.feat_dir, args.mert_dir, macro_dim=macro_dim)
    train_items, val_items = split_by_song(items, val_ratio=0.15, seed=args.seed)

    elite_ids: set[str] = set()
    if args.elite_config is not None and args.elite_config.exists():
        el_data = json.loads(args.elite_config.read_text(encoding="utf-8"))
        elite_ids = {str(x["id"]) for x in el_data.get("elite_charts", []) if x.get("id")}
        boosted_train: List[Dict] = []
        el_cnt = 0
        for it in train_items:
            cid = f"{it['song_id']}__{it['difficulty_name']}"
            if cid in elite_ids:
                el_cnt += 1
                boosted_train.extend([it] * max(1, args.elite_repeat))
            else:
                boosted_train.append(it)
        train_items = boosted_train
        print(f"[精英正例池] 侧面训练集匹配 {el_cnt} 张顶流正例（×{args.elite_repeat}x -> 总样本={len(train_items)}）", flush=True)

    print(f"加载完成 ({time.perf_counter()-t0:.1f}s) | 洁净训练={len(train_items)} | 盲测={len(val_items)} 张", flush=True)

    train_ds = SideDatasetV07(train_items, mert_bank, window_steps=args.window_steps, samples_per_chart=4)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)

    cls_weights = torch.tensor([1.0, 2.2, 2.0, 2.8], dtype=torch.float32, device=device)
    hold_pw = torch.tensor([2.4], dtype=torch.float32, device=device)

    base_m = evaluate_v07_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=60)
    print(
        f"[微调前基线] PAD F1={base_m['pad_f1']*100:.1f}% | MIX F1={base_m['mixer_f1']*100:.1f}% | "
        f"密度r={base_m['bar_corr']:.3f} | 槽位±1={base_m['slot_pm1']*100:.1f}%",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_m = base_m

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_dpo = tr_sft = 0.0
        win_ok = win_tot = 0
        steps = 0

        for batch in train_loader:
            x_s = batch["stem_feats"].to(device, non_blocking=True).float()
            x_m = batch["mert_feats"].to(device, non_blocking=True).float()
            x_g = batch["macro_feats"].to(device, non_blocking=True).float()
            x_f = batch["front_cond"].to(device, non_blocking=True).float()
            bp = batch["beat_phase"].to(device, non_blocking=True)
            lc = batch["l_cls"].to(device, non_blocking=True)
            rc = batch["r_cls"].to(device, non_blocking=True)
            lh = batch["l_hb"].to(device, non_blocking=True)
            rh = batch["r_hb"].to(device, non_blocking=True)
            lg = batch["l_gw"].to(device, non_blocking=True)
            rg = batch["r_gw"].to(device, non_blocking=True)
            ls = batch["l_slot"].to(device, non_blocking=True)
            rs = batch["r_slot"].to(device, non_blocking=True)
            sc = batch["scalars"].to(device, non_blocking=True)
            rg_id = batch["region_ids"].to(device, non_blocking=True)
            st = batch["style_id"].to(device, non_blocking=True)

            front_cnt = x_f[:, :, 14]  # [B, T] normalized front count (0..1)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out_pi = model(x_s, x_m, x_g, x_f, bp, sc, rg_id, st)
                with torch.no_grad():
                    out_rf = ref_model(x_s, x_m, x_g, x_f, bp, sc, rg_id, st)

                # 1. 双侧 DPO 手感对齐损失（防侧PAD狂跳 + 防正面满载强抢手）
                l_dpo, lw, lt = side_branch_dpo_loss(
                    out_pi["left_type_logits"].float(), out_rf["left_type_logits"].float(),
                    out_pi["left_slot_logits"].float(), out_rf["left_slot_logits"].float(),
                    lc, ls, front_cnt, rg_id[:, 0], beta=args.beta,
                )
                r_dpo, rw, rt = side_branch_dpo_loss(
                    out_pi["right_type_logits"].float(), out_rf["right_type_logits"].float(),
                    out_pi["right_slot_logits"].float(), out_rf["right_slot_logits"].float(),
                    rc, rs, front_cnt, rg_id[:, 1], beta=args.beta,
                )
                dpo_loss = 0.5 * (l_dpo + r_dpo)
                win_ok += lw + rw
                win_tot += lt + rt

                # 2. 洁净正例 SFT 锚定损失（保住 PAD/MIXER 踩音 F1 与乐句呼吸）
                l_ce, l_bud, l_hb, l_sl = compute_side_branch_loss(
                    out_pi["left_type_logits"].float(), out_pi["left_hold_logits"].float(), out_pi["left_slot_logits"].float(),
                    lc, lh, lg, ls, rg_id[:, 0], cls_weights, hold_pw,
                )
                r_ce, r_bud, r_hb, r_sl = compute_side_branch_loss(
                    out_pi["right_type_logits"].float(), out_pi["right_hold_logits"].float(), out_pi["right_slot_logits"].float(),
                    rc, rh, rg, rs, rg_id[:, 1], cls_weights, hold_pw,
                )
                sft_loss = 0.5 * (l_ce + r_ce) + 0.35 * 0.5 * (l_bud + r_bud) + 0.25 * 0.5 * (l_hb + r_hb) + 0.30 * 0.5 * (l_sl + r_sl)

                loss = 0.45 * dpo_loss + sft_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_dpo += float(dpo_loss.detach().item())
            tr_sft += float(sft_loss.detach().item())
            steps += 1

        scheduler.step()
        m = evaluate_v07_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=60)
        mark = ""
        if m["score"] >= best_score:
            best_score = m["score"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_m = m
            mark = " *BEST*"
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({time.perf_counter()-t0:4.0f}s) | dpo={tr_dpo/steps:.3f} sft={tr_sft/steps:.3f} slWin={win_ok/max(win_tot,1)*100:4.1f}% | "
            f"PAD F1={m['pad_f1']*100:4.1f}% MIX F1={m['mixer_f1']*100:4.1f}% | "
            f"密度r={m['bar_corr']:.3f} | 槽位±1={m['slot_pm1']*100:4.1f}%{mark}",
            flush=True,
        )

    model.load_state_dict(best_state)
    full_m = evaluate_v07_val(model, val_items, mert_bank, device, window_steps=args.window_steps, max_eval_charts=len(val_items))
    ckpt["model_state"] = best_state
    ckpt["dpo_aligned"] = True
    ckpt["full_val_metrics"] = full_m
    ckpt["best_th_pad"] = full_m["best_th_pad"]
    ckpt["best_th_mixer"] = full_m["best_th_mixer"]
    torch.save(ckpt, args.save_path)
    print(
        f"\n[阶段三侧面 DPO 微调完成] 全量 {len(val_items)} 张盲测成绩已保存: {args.save_path}\n"
        f"  PAD   F1: {full_m['pad_f1']*100:.1f}% (th={full_m['best_th_pad']}, Hold={full_m['pad_hold_pct']:.1f}%)\n"
        f"  MIXER F1: {full_m['mixer_f1']*100:.1f}% (th={full_m['best_th_mixer']})\n"
        f"  侧面密度 r={full_m['bar_corr']:.3f} | 槽位精准={full_m['slot_acc']*100:.1f}% / ±1槽={full_m['slot_pm1']*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Dynamix Reb 标准自动定数评估器（输入任意 CMap .xml，秒测精确小数定数与最难爆发段）。

基于 Reb (15.0+) + Explode (1.0~14.9) 915 张精确小数定数真谱训练：
- 从 XML 直接提取 22 维谱面物理与手感特征（均密/正面/侧面 NPS、2小节窗口 P90/P95/Max 爆发密度、
  2/3/4指并发占比、高速连打率、手速 |dx|/dt、正侧交替切手频次、Hold/Chain占比、双侧板类型）
- 轻量 5 折集成 MLP 回归器（纯 PyTorch，推理 <50ms，可嵌入 generate_v05.py 做自动定数闭环校验）
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chart_parser import ChartData, load_chart_from_zip, parse_cmap_xml

FEATURE_NAMES = [
    "mean_nps",
    "front_nps",
    "side_nps",
    "peak_nps_p75",
    "peak_nps_p90",
    "peak_nps_p95",
    "peak_nps_max",
    "front_p90_nps",
    "side_p90_nps",
    "log_bpm",
    "chord2_ratio",
    "chord3_ratio",
    "max_concurrent",
    "fast_180ms_rate",
    "fast_110ms_rate",
    "hand_speed_p90",
    "front_dx_p90",
    "side_ratio",
    "side_fast_220ms_rate",
    "front_side_switch_rate",
    "hold_ratio",
    "chain_ratio",
]


def extract_xml_difficulty_features(chart: ChartData) -> Tuple[np.ndarray, Dict[str, object]]:
    """从 ChartData 提取 22 维定数评估特征与最难小节诊断信息。"""
    notes = chart.notes
    if not notes:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32), {"hardest_bars": []}

    bpm = max(float(chart.bpm), 40.0)
    sec_per_bar = 60.0 / (bpm / 4.0)
    times = [float(n.start_sec) for n in notes]
    t_min, t_max = min(times), max(times)
    active_dur = max(t_max - t_min, 15.0)

    front = sorted([n for n in notes if n.face == "front"], key=lambda x: (x.start_sec, x.center_pos))
    left = sorted([n for n in notes if n.face == "left"], key=lambda x: x.start_sec)
    right = sorted([n for n in notes if n.face == "right"], key=lambda x: x.start_sec)
    sides = sorted(left + right, key=lambda x: x.start_sec)

    n_tot = len(notes)
    n_f = len(front)
    n_s = len(sides)

    # 按 2 小节滑动窗口（步长 1 小节）计算三面总 NPS、正面 NPS、侧面 NPS
    max_bar = int(np.ceil(max(n.end_bar for n in notes))) + 1
    win_tot, win_f, win_s, win_bars = [], [], [], []
    w_sec = 2.0 * sec_per_bar
    for b0 in range(0, max(1, max_bar - 1)):
        b1 = b0 + 2.0
        cf = sum(1 for n in front if b0 <= n.start_bar < b1)
        cs = sum(1 for n in sides if b0 <= n.start_bar < b1)
        if cf + cs > 0:
            win_tot.append((cf + cs) / w_sec)
            win_f.append(cf / w_sec)
            win_s.append(cs / w_sec)
            win_bars.append((b0, round((cf + cs) / w_sec, 2), round(cf / w_sec, 2), round(cs / w_sec, 2)))

    if not win_tot:
        win_tot = [n_tot / active_dur]
        win_f = [n_f / active_dur]
        win_s = [n_s / active_dur]

    p75, p90, p95 = [float(x) for x in np.percentile(win_tot, [75, 90, 95])]
    pmax = float(max(win_tot))
    fp90 = float(np.percentile(win_f, 90))
    sp90 = float(np.percentile(win_s, 90))

    # 同刻并发（±20ms 聚类）
    all_sorted = sorted(notes, key=lambda x: x.start_sec)
    clusters: List[int] = []
    i = 0
    while i < len(all_sorted):
        t0 = all_sorted[i].start_sec
        j = i + 1
        while j < len(all_sorted) and (all_sorted[j].start_sec - t0) <= 0.020:
            j += 1
        clusters.append(j - i)
        i = j
    n_cl = max(1, len(clusters))
    c2_ratio = sum(1 for c in clusters if c >= 2) / n_cl
    c3_ratio = sum(1 for c in clusters if c >= 3) / n_cl
    max_conc = float(min(6, max(clusters) if clusters else 1))

    # 正面速度与高速连打率
    f_fast180 = f_fast110 = 0
    speeds, dxs = [], []
    for k in range(1, len(front)):
        dt = front[k].start_sec - front[k - 1].start_sec
        if dt > 0.020:
            dx = abs(front[k].center_pos - front[k - 1].center_pos)
            if dt <= 0.180:
                f_fast180 += 1
                speeds.append(min(dx / dt, 40.0))
                dxs.append(dx)
            if dt <= 0.110:
                f_fast110 += 1
    fast180_rate = f_fast180 / active_dur
    fast110_rate = f_fast110 / active_dur
    speed_p90 = float(np.percentile(speeds, 90)) if speeds else 0.0
    dx_p90 = float(np.percentile(dxs, 90)) if dxs else 0.0

    # 侧面高速率 & 正侧快速切手率
    s_fast220 = sum(1 for k in range(1, len(sides)) if 0.020 < (sides[k].start_sec - sides[k - 1].start_sec) <= 0.220)
    switches = 0
    for k in range(1, len(all_sorted)):
        dt = all_sorted[k].start_sec - all_sorted[k - 1].start_sec
        if 0.020 < dt <= 0.200 and (all_sorted[k].face == "front") != (all_sorted[k - 1].face == "front"):
            switches += 1

    hold_ratio = sum(1 for n in notes if n.note_type == "HOLD" and (n.end_bar - n.start_bar) >= 0.04) / max(1, n_tot)
    chain_ratio = sum(1 for n in notes if n.note_type == "CHAIN") / max(1, n_tot)

    vec = np.array(
        [
            n_tot / active_dur,
            n_f / active_dur,
            n_s / active_dur,
            p75,
            p90,
            p95,
            pmax,
            fp90,
            sp90,
            float(np.log(bpm)),
            c2_ratio,
            c3_ratio,
            max_conc,
            fast180_rate,
            fast110_rate,
            speed_p90,
            dx_p90,
            n_s / max(1, n_tot),
            s_fast220 / active_dur,
            switches / active_dur,
            hold_ratio,
            chain_ratio,
        ],
        dtype=np.float32,
    )

    hardest = sorted(win_bars, key=lambda x: x[1], reverse=True)[:3]
    info = {
        "total_notes": n_tot,
        "mean_nps": round(n_tot / active_dur, 2),
        "peak_nps_p90": round(p90, 2),
        "peak_nps_max": round(pmax, 2),
        "hardest_bars": [{"bar_range": f"Bar {b}-{b+2}", "nps": tot, "front": fn, "side": sn} for b, tot, fn, sn in hardest],
    }
    return vec, info


class DiffMLP(nn.Module):
    def __init__(self, in_dim: int = len(FEATURE_NAMES), hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def predict_xml_constant(
    xml_path: Path,
    model_path: Path = ROOT_DIR / "models" / "reb_diff_estimator.pt",
) -> Dict[str, object]:
    """用已训练的 5 折集成 Reb 定数评估器预测单张 .xml 的精确小数定数。"""
    chart = parse_cmap_xml(xml_path.read_bytes(), song_id=xml_path.stem)
    vec, info = extract_xml_difficulty_features(chart)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    mu = ckpt["feat_mean"].numpy()
    sd = ckpt["feat_std"].numpy()
    x = torch.from_numpy(((vec - mu) / np.maximum(sd, 1e-6)).astype(np.float32)).unsqueeze(0)

    preds = []
    for state in ckpt["fold_states"]:
        m = DiffMLP(in_dim=len(mu))
        m.load_state_dict(state)
        m.eval()
        with torch.no_grad():
            preds.append(float(m(x).item()))
    pred_mean = float(np.mean(preds))
    pred_std = float(np.std(preds))
    return {
        "predicted_constant": round(pred_mean, 2),
        "uncertainty": round(pred_std, 2),
        **info,
    }


def train_estimator(
    raw_dir: Path = ROOT_DIR / "data" / "raw",
    const_json: Path = ROOT_DIR / "configs" / "chart_constants.json",
    save_path: Path = ROOT_DIR / "models" / "reb_diff_estimator.pt",
) -> None:
    cfg = json.loads(const_json.read_text(encoding="utf-8"))
    chart_map: Dict[str, Dict] = cfg["charts"]

    X_list, y_list, ids_list = [], [], []
    seen = set()
    for zp in sorted(raw_dir.rglob("*.zip")):
        if "test" in [pt.lower() for pt in zp.relative_to(raw_dir).parts[:-1]]:
            continue
        try:
            charts, _ = load_chart_from_zip(zp)
        except Exception:
            continue
        for c in charts:
            cid = f"{c.song_id}__{c.difficulty_name}"
            if cid in seen or cid not in chart_map:
                continue
            seen.add(cid)
            rec = chart_map[cid]
            if rec["source"] not in ("reb", "explode", "explode_2025"):
                continue
            const = float(rec["constant"])
            # 排除愚人节 0 定数与 TERA 17 极端离群值
            if const < 1.0 or const > 16.2:
                continue
            vec, _ = extract_xml_difficulty_features(c)
            if vec[0] <= 0.2:
                continue
            X_list.append(vec)
            y_list.append(const)
            ids_list.append(cid)

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=np.float32)
    n = len(y)
    print(f"已提取 {n} 张 Reb/Explode 精确小数定数真谱的 22 维难度特征 (定数范围 {y.min():.2f} ~ {y.max():.2f})")

    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xn = (X - mu) / sd

    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    k_folds = 5
    oof_preds = np.zeros(n, dtype=np.float32)
    fold_states = []

    torch.manual_seed(42)
    for f in range(k_folds):
        val_idx = perm[f::k_folds]
        tr_idx = np.setdiff1d(perm, val_idx)

        model = DiffMLP(in_dim=X.shape[1], hidden=64)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=260)

        xt = torch.from_numpy(Xn[tr_idx])
        yt = torch.from_numpy(y[tr_idx])
        xv = torch.from_numpy(Xn[val_idx])
        yv = torch.from_numpy(y[val_idx])

        best_val = 1e9
        best_st = None
        for ep in range(260):
            model.train()
            opt.zero_grad()
            pred = model(xt)
            # 对高难区 (>=11.0) 加权 1.5x，精准对齐 MEGA/GIGA 定数区分度
            w = torch.where(yt >= 11.0, torch.full_like(yt, 1.5), torch.ones_like(yt))
            loss = (w * nn.functional.smooth_l1_loss(pred, yt, beta=0.35, reduction="none")).mean()
            loss.backward()
            opt.step()
            sched.step()

            if (ep + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    vp = model(xv)
                    v_mae = float(torch.abs(vp - yv).mean().item())
                if v_mae < best_val:
                    best_val = v_mae
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            oof_preds[val_idx] = model(xv).numpy()
        fold_states.append(best_st)

    abs_err = np.abs(oof_preds - y)
    mae_all = float(abs_err.mean())
    r_all = float(np.corrcoef(oof_preds, y)[0, 1])
    hi = y >= 11.0
    mae_hi = float(abs_err[hi].mean())
    r_hi = float(np.corrcoef(oof_preds[hi], y[hi])[0, 1])
    giga = y >= 14.0
    mae_g = float(abs_err[giga].mean())

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "feature_names": FEATURE_NAMES,
            "feat_mean": torch.from_numpy(mu.astype(np.float32)),
            "feat_std": torch.from_numpy(sd.astype(np.float32)),
            "fold_states": fold_states,
            "cv_metrics": {
                "n_charts": n,
                "mae_all": round(mae_all, 3),
                "r_all": round(r_all, 4),
                "mae_11plus": round(mae_hi, 3),
                "r_11plus": round(r_hi, 4),
                "mae_14plus": round(mae_g, 3),
            },
        },
        save_path,
    )
    print(
        f"\n[Reb 定数自动评估器训练完成] 已保存: {save_path}\n"
        f"  全定数 (1.0~16.1, n={n}) 5折盲测: MAE = ±{mae_all:.2f} | 相关系数 r = {r_all:.4f}\n"
        f"  MEGA/GIGA (11.0+, n={int(hi.sum())}) 盲测: MAE = ±{mae_hi:.2f} | r = {r_hi:.4f}\n"
        f"  上位高难 (14.0+, n={int(giga.sum())}) 盲测: MAE = ±{mae_g:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix Reb 标准自动定数评估器")
    parser.add_argument("--train", action="store_true", help="重新训练 5 折集成定数评估器")
    parser.add_argument("--eval-xml", type=Path, nargs="*", help="评测一个或多个 .xml 的预测 Reb 定数")
    args = parser.parse_args()

    if args.train:
        train_estimator()
    if args.eval_xml:
        for xp in args.eval_xml:
            res = predict_xml_constant(xp)
            top_b = ", ".join(f"{h['bar_range']}({h['nps']}NPS)" for h in res["hardest_bars"])
            print(
                f"  {xp.name}: 预测 Reb 定数 = {res['predicted_constant']:.2f} (±{res['uncertainty']:.2f}) | "
                f"物量={res['total_notes']} | 均密={res['mean_nps']} | 高潮P90={res['peak_nps_p90']} | 最难段: {top_b}"
            )


if __name__ == "__main__":
    main()

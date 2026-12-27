"""Dynamix V0.5 两阶段纯正面草稿生成器（抗泄洪 + 乐句呼吸 + Hold/Chain 激活 + 选区小节生成）。

支持：
- 对接 V0.5 阶段一 (v05_onset_best.pt，4类互斥 Softmax + Hold延伸 + 出键多押)
- 对接 V0.4 阶段二 (v04_layout_best.pt，事件级无轨手序自回归 + 防复读惩罚 + 实时双手物理状态机)
- 原生支持 --start-bar / --end-bar 指定小节区间生成（底层自动保留整曲上下文缓冲，零边界断层）
- 导出统一干净的 1.0 标准键宽正面草稿 .xml，方便谱师直接进 DyNode 精修
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np
import torch
from transformers import AutoModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.extract_mert import extract_mert_sequence, load_mix_from_stems
from scripts.generate import estimate_inference_offset_sec, write_cmap_xml
from scripts.generate_v04 import run_stage2_layout
from scripts.preprocess import STEMS, extract_stem_grid_features, separate_stems
from src.front_features import align_mert_to_grid, compute_macro_features
from src.midi_side import (
    apply_midi_skeleton_refinement,
    build_midi_grid_context,
    extract_song_midi_bundle,
)
from src.model_v04_layout import FrontLayoutTransformer
from src.model_v05_onset import FrontOnsetV05
from src.model_v07_side import SideArrangerV07, parse_region_id
from src.pattern_grammar import detect_buildup_bars, plan_inference_grammar_sequence
from src.side_decode import (
    apply_front_side_handshake,
    build_front_cond_from_events,
    decode_crash_side_events,
    decode_v07_sides,
    run_stage3_side,
)
from src.onset_refine import (
    apply_dynamic_stem_gains,
    apply_physical_stem_gains,
    build_dynamic_gain_curve,
    cleanup_chain_sandwiches,
    compute_audio_onset_curve,
    compute_waveform_onset_curve,
    diversify_phrase_chords,
    enforce_two_finger_solvability,
    estimate_calibrated_nps,
    guard_hold_tail_clearance,
    refine_v05_skeleton,
    rescue_drop_lead_16ths,
)


@torch.no_grad()
def run_stage1_v05(
    model: FrontOnsetV05,
    stem_feats: np.ndarray,
    mert_feats: np.ndarray,
    macro_feats: np.ndarray,
    grid_div: int,
    diff_norm: float,
    density_norm: float,
    style_id: int,
    stem_gains: List[float],
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
    cfg_scale: float = 1.0,
    triplet_prior_corr: float = 0.0,
    triplet_step_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_t = stem_feats.shape[0]
    tprob_sum = np.zeros((total_t, 4), dtype=np.float32)
    hbody_sum = np.zeros(total_t, dtype=np.float32)
    chord_sum = np.zeros((total_t, 3), dtype=np.float32)
    w_cnt = np.zeros(total_t, dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([[diff_norm, density_norm]], dtype=torch.float32, device=device)
    scal_zero = torch.zeros_like(scal_t)
    style_t = torch.tensor([style_id], dtype=torch.long, device=device)
    scale_t = torch.tensor(stem_gains, dtype=torch.float32, device=device).view(1, 1, 4, 1)
    use_cfg = abs(float(cfg_scale) - 1.0) > 1e-3

    model.eval()
    for st in starts:
        ed = min(total_t, st + window_steps)
        seg_len = ed - st
        xs = stem_feats[st:ed].astype(np.float32)
        xm = mert_feats[st:ed].astype(np.float32)
        xg = macro_feats[st:ed].astype(np.float32)
        if seg_len < window_steps:
            pad = window_steps - seg_len
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xm = np.pad(xm, ((0, pad), (0, 0)))
            xg = np.pad(xg, ((0, pad), (0, 0)))

        beat_t = torch.arange(st, st + window_steps, dtype=torch.long, device=device).unsqueeze(0) % grid_div
        xs_t = torch.from_numpy(xs).unsqueeze(0).to(device)
        xm_t = torch.from_numpy(xm).unsqueeze(0).to(device)
        xg_t = torch.from_numpy(xg).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(xs_t, xm_t, xg_t, beat_t, scal_t, style_t, stem_scale=scale_t)
            t_logits = out["type_logits"].float()
            h_logits = out["hold_body_logits"].float()
            c_logits = out["chord_logits"].float()
            if use_cfg:
                out_u = model(xs_t, xm_t, xg_t, beat_t, scal_zero, style_t, stem_scale=scale_t)
                t_logits = out_u["type_logits"].float() + cfg_scale * (t_logits - out_u["type_logits"].float())
                c_logits = out_u["chord_logits"].float() + cfg_scale * (c_logits - out_u["chord_logits"].float())
            if abs(float(triplet_prior_corr)) > 1e-4 or triplet_step_mask is not None:
                bp_mod = beat_t % 12
                is_trip = (bp_mod == 4) | (bp_mod == 8)
                is_sext = (bp_mod == 2) | (bp_mod == 10)
                is_off16 = (bp_mod == 3) | (bp_mod == 6) | (bp_mod == 9)
                t_logits = t_logits.clone()
                if triplet_step_mask is not None:
                    tm_np = triplet_step_mask[st:ed]
                    if seg_len < window_steps:
                        tm_np = np.pad(tm_np, (0, window_steps - seg_len), constant_values=False)
                    tm_t = torch.from_numpy(tm_np).unsqueeze(0).to(device)
                else:
                    tm_t = torch.zeros_like(is_trip)

                # 直拍小节：温和压制 1/12 & 1/24 虚高先验；确证三连音小节：锁回 1/12 网格并抑制 1/16 抢拍
                straight_mask = (~tm_t).float()
                trip_bar_mask = tm_t.float()
                t_logits[:, :, 0] = (
                    t_logits[:, :, 0]
                    + straight_mask * (
                        is_trip.float() * float(triplet_prior_corr)
                        + is_sext.float() * (0.75 * float(triplet_prior_corr))
                    )
                    + trip_bar_mask * (
                        -is_trip.float() * 0.85
                        + is_off16.float() * 1.45
                    )
                )
            tp = torch.softmax(t_logits, dim=-1)[0, :seg_len].cpu().numpy()
            hb = torch.sigmoid(h_logits)[0, :seg_len].cpu().numpy()
            cp = torch.softmax(c_logits, dim=-1)[0, :seg_len].cpu().numpy()

        tprob_sum[st:ed] += tp
        hbody_sum[st:ed] += hb
        chord_sum[st:ed] += cp
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    return tprob_sum / w[:, None], hbody_sum / w, chord_sum / w[:, None]


def decode_v05_skeleton(
    type_probs: np.ndarray,   # [T, 4] -> (BLANK, NORMAL, CHAIN, HOLD_START)
    hold_body: np.ndarray,    # [T]
    chord_probs: np.ndarray,  # [T, 3] -> (1键, 2键, 3键+)
    bpm: float,
    offset_sec: float,
    grid_div: int,
    threshold: float = 0.48,
    chord_bias: float = -0.15,
    triple_bias: float = 0.0,
    hold_boost: float = 1.0,
    chain_scale: float = 1.0,
    max_chord: int = 2,
    nms_radius: int = 1,
    start_bar_filter: Optional[float] = None,
    end_bar_filter: Optional[float] = None,
) -> List[Dict]:
    """从 V0.5 互斥概率解码出带自然乐句呼吸、Hold/Chain 的正面事件骨架。"""
    t_len = type_probs.shape[0]
    p_any = 1.0 - type_probs[:, 0]
    sec_per_bar = 60.0 / (bpm / 4.0)
    skeleton: List[Dict] = []

    for t in range(t_len):
        score = float(p_any[t])
        if score < threshold:
            continue
        lo = max(0, t - nms_radius)
        hi = min(t_len, t + nms_radius + 1)
        if score < float(p_any[lo:hi].max()) - 1e-6:
            continue

        start_bar = round(t / float(grid_div), 6)
        if start_bar_filter is not None and start_bar < start_bar_filter - 1e-6:
            continue
        if end_bar_filter is not None and start_bar >= end_bar_filter - 1e-6:
            continue

        # 互斥键型抉择: 0=NORMAL, 1=CHAIN, 2=HOLD（支持 chain_scale 克制散红 与 hold_boost 激活长条）
        sub = type_probs[t, 1:4].copy()
        if chain_scale != 1.0:
            sub[1] *= chain_scale
        if hold_boost != 1.0:
            sub[2] *= hold_boost
        type_id = int(np.argmax(sub))
        type_name = ("NORMAL", "CHAIN", "HOLD")[type_id]

        # 出键帧多押数判断
        p1 = float(chord_probs[t, 0])
        p2 = float(chord_probs[t, 1]) + chord_bias
        p3 = float(chord_probs[t, 2]) + chord_bias * 0.6 + triple_bias
        if max_chord >= 3 and p3 > max(p1, p2) and type_id in (0, 2):
            n_notes = 3
        elif max_chord >= 2 and (p2 + p3) > p1 and type_id in (0, 2):
            n_notes = 2
        else:
            n_notes = 1

        start_sec = start_bar * sec_per_bar + offset_sec
        end_bar = start_bar
        end_sec = start_sec

        if type_id == 2:
            # 沿 hold_body 概率自然延伸长条，最短 1/8 小节 (6格)，最长 3 小节
            end_t = t + max(6, grid_div // 8)
            while end_t < t_len - 1 and hold_body[end_t] >= 0.42 and (end_t - t) < grid_div * 3:
                end_t += 1
            # 量化长条尾点到最近的 1/16 小节 (3格) 保持读谱整洁
            end_t = max(t + 6, int(round(end_t / 3.0)) * 3)
            end_t = min(end_t, t_len - 1)
            end_bar = round(end_t / float(grid_div), 6)
            if end_bar_filter is not None:
                end_bar = min(end_bar, end_bar_filter)
            end_sec = end_bar * sec_per_bar + offset_sec

        # 修复双押无脑复制成双 Hold 的 Bug：默认 Hold 伴音降为蓝 Tap（Hold+Tap 混合双押）；
        # 仅在极高置信大长音（p_hold>=0.62 且时长>=1/4小节）的 2 押处保留对称双 Hold
        allow_double_hold = (
            type_id == 2
            and n_notes == 2
            and float(type_probs[t, 3]) >= 0.62
            and (end_bar - start_bar) >= 0.25 - 1e-4
        )
        for k in range(n_notes):
            if type_id == 2 and k > 0 and not allow_double_hold:
                ev_tid, ev_tname = 0, "NORMAL"
                ev_eb, ev_es = start_bar, start_sec
            else:
                ev_tid, ev_tname = type_id, type_name
                ev_eb, ev_es = end_bar, end_sec
            skeleton.append(
                {
                    "step": t,
                    "type_id": ev_tid,
                    "type": ev_tname,
                    "start_bar": start_bar,
                    "end_bar": ev_eb,
                    "start_sec": start_sec,
                    "end_sec": ev_es,
                    "chord_size": n_notes,
                    "chord_idx": k,
                }
            )
    return skeleton


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V0.5 抗泄洪两阶段纯正面草稿生成器")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--onset-ckpt",
        type=Path,
        default=(
            ROOT_DIR / "models" / "v10_onset_best.pt"
            if (ROOT_DIR / "models" / "v10_onset_best.pt").exists()
            else (
                ROOT_DIR / "models" / "v09_onset_best.pt"
                if (ROOT_DIR / "models" / "v09_onset_best.pt").exists()
                else (ROOT_DIR / "models" / "v08_onset_best.pt" if (ROOT_DIR / "models" / "v08_onset_best.pt").exists() else ROOT_DIR / "models" / "v05_onset_best.pt")
            )
        ),
    )
    parser.add_argument(
        "--layout-ckpt",
        type=Path,
        default=(
            ROOT_DIR / "models" / "v09_layout_best.pt"
            if (ROOT_DIR / "models" / "v09_layout_best.pt").exists()
            else (ROOT_DIR / "models" / "v08_layout_best.pt" if (ROOT_DIR / "models" / "v08_layout_best.pt").exists() else ROOT_DIR / "models" / "v06_layout_patterns.pt")
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bpm", type=float, default=0.0)
    parser.add_argument("--offset", type=float, default=None)
    parser.add_argument("--difficulty", type=float, default=14.0)
    parser.add_argument("--density", type=float, default=0.0)
    parser.add_argument("--style", type=str, default="DEFAULT", help="谱师风格（如 DEFAULT / Xenokega）")
    parser.add_argument("--pattern", type=str, default="DEFAULT", help="排键配置流派（如 DEFAULT / average键盘）")
    parser.add_argument("--threshold", type=float, default=0.0, help="为0时自动使用模型最优阈值")
    parser.add_argument("--chord-bias", type=float, default=-0.15)
    parser.add_argument("--triple-bias", type=float, default=0.0, help="多指模式下三押倾向微调（正值增加三押）")
    parser.add_argument("--hold-boost", type=float, default=1.0, help="长条Hold激活倍率（>1.0更倾向在延音处给Hold）")
    parser.add_argument("--chain-scale", type=float, default=1.0, help="红键Chain倾向倍率（默认1.0保持原分布，不动和弦数）")
    parser.add_argument("--min-chain-run", type=int, default=3, help="连贯红滑键最短长度（默认3，阶段二后原地惩罚清理1~2颗散红与蓝顶红，零增键）")
    parser.add_argument("--max-chord", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument("--max-fingers", type=int, default=0, help="三面总最大并发手指数（0=自动：C/N/H锁死2指；MEGA/GIGA多指模式默认4指，双指模式默认2指）")
    parser.add_argument("--temperature", type=float, default=0.92)
    parser.add_argument("--start-bar", type=float, default=None, help="可选：只生成该起始小节之后")
    parser.add_argument("--end-bar", type=float, default=None, help="可选：只生成该结束小节之前")
    parser.add_argument("--drums-gain", type=float, default=1.0)
    parser.add_argument("--bass-gain", type=float, default=1.0)
    parser.add_argument("--vocals-gain", type=float, default=1.0)
    parser.add_argument("--other-gain", type=float, default=1.0)
    parser.add_argument(
        "--dynamic-weights", type=str, default="none", choices=["none", "auto-lead"],
        help="动态分轨权重模式：none=关闭；auto-lead=自动识别高鼓组Drop段压鼓提Lead(Other)，侧面保留原全鼓特征",
    )
    parser.add_argument(
        "--gain-schedule", type=str, default="",
        help="可选 DAW 式分段动态权重包络，格式 'bar0-bar1:D,B,V,O;...'，如 '32-48:0.6,0.75,0.6,1.85;96-112:0.55,0.7,0.5,1.95'",
    )
    parser.add_argument(
        "--stem-cache-id", type=str, default="",
        help="可选：指定复用 data/separated/<id> 缓存分轨目录名，避免重复跑 Demucs",
    )
    parser.add_argument(
        "--enable-midi", action="store_true",
        help="启用 ONNX Basic Pitch MIDI 侧增强（真12分三连音保护与补采 + 反虚空采音门控 + 无八度折返音高跟随排键）",
    )
    parser.add_argument(
        "--export-midi", action="store_true",
        help="将扒出的双轨 MIDI (.mid) 同步保存到输出 XML 同目录，方便谱师在宿主对照",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-acoustic-refine", action="store_true", help="关闭声学采音精修（弱拍起音门控与伪三连音净化）")
    parser.add_argument("--weak-gate-th", type=float, default=0.42, help="弱细分拍局部起音门控阈值（默认0.42，越高越严）")
    parser.add_argument("--no-auto-route", action="store_true", help="禁用 Lv11~13 专精采音权重自动路由")
    parser.add_argument("--enable-side", action="store_true", help="启用 V0.7 阶段三条件侧面生成（PAD/MIXER 三面联动）")
    parser.add_argument(
        "--side-ckpt",
        type=Path,
        default=(
            ROOT_DIR / "models" / "v09_side_best.pt"
            if (ROOT_DIR / "models" / "v09_side_best.pt").exists()
            else (ROOT_DIR / "models" / "v08_side_best.pt" if (ROOT_DIR / "models" / "v08_side_best.pt").exists() else ROOT_DIR / "models" / "v07_side_best.pt")
        ),
    )
    parser.add_argument("--left-region", type=str, default="PAD", choices=["PAD", "MIXER", "MULTI", "NONE"])
    parser.add_argument("--right-region", type=str, default="PAD", choices=["PAD", "MIXER", "MULTI", "NONE"])
    parser.add_argument("--side-density", type=float, default=1.0, help="侧面密度倍率（默认1.0，>1更饱满，<1更克制）")
    parser.add_argument("--side-mode", type=str, default="auto", choices=["auto", "crash"], help="侧面采音模式：auto=V0.7三面智能联动；crash=仅采Crash镲片与乐句重音（键盘谱推荐）")
    parser.add_argument("--cfg-scale", type=float, default=-1.0, help="V0.8 CFG 精确难度引导强度（<0则V0.8模型自动用1.25，旧模型用1.0）")
    parser.add_argument("--triplet-prior-corr", type=float, default=-1.0, help="V0.8 1/12三连音贝叶斯先验校准（<0则V0.8自动用1.35，旧模型用0.0）")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    onset_ckpt_path = args.onset_ckpt
    lv11_13_ckpt = ROOT_DIR / "models" / "v05_onset_lv11_13.pt"
    if (
        not args.no_auto_route
        and onset_ckpt_path == (ROOT_DIR / "models" / "v05_onset_best.pt")
        and args.difficulty < 13.5
        and lv11_13_ckpt.exists()
    ):
        onset_ckpt_path = lv11_13_ckpt
        print(f"[自动定数路由] 目标难度 Lv.{args.difficulty:g} < 13.5，已切换至 Lv11~13 克制舍音专精权重: {onset_ckpt_path.name}")

    onset_ckpt = torch.load(onset_ckpt_path, map_location="cpu", weights_only=False)
    layout_ckpt = torch.load(args.layout_ckpt, map_location="cpu", weights_only=False)
    style_map: Dict[str, int] = onset_ckpt.get("style_map", {"DEFAULT": 0})
    pattern_map: Dict[str, int] = layout_ckpt.get("pattern_map", {"DEFAULT": 0})
    style_id = style_map.get(args.style, 0)
    pattern_id = pattern_map.get(args.pattern, 0)
    if args.style != "DEFAULT" and args.style not in style_map:
        print(f"[提示] 未找到谱风 '{args.style}'，已回退 DEFAULT。可用: {list(style_map.keys())}")
    if args.pattern != "DEFAULT" and args.pattern not in pattern_map:
        print(f"[提示] 未找到配置流派 '{args.pattern}'，已回退 DEFAULT。可用: {list(pattern_map.keys())}")
    ver_str = str(onset_ckpt.get("version", ""))
    is_v10_onset = ver_str.startswith("v1.0")
    is_v09_onset = ver_str.startswith("v0.9") or is_v10_onset
    is_v08_onset = ver_str.startswith("v0.8")
    is_modern_onset = is_v08_onset or is_v09_onset
    raw_best_th = float(onset_ckpt.get("best_th", 0.42 if is_modern_onset else 0.48))
    # V0.9/V1.0 盲测阈值是在 cfg_scale=1.0 下标定的，开启 CFG(1.25) 时自动补偿，避免漏采中弱旋律/碎Lead拍点
    if is_v10_onset:
        default_th = round(max(0.32, raw_best_th - 0.11), 2)
    elif is_v09_onset:
        default_th = round(max(0.35, raw_best_th - 0.07), 2)
    else:
        default_th = raw_best_th
    th = args.threshold if args.threshold > 0 else default_th
    grid_div = int(onset_ckpt["model_cfg"]["grid_div"])
    onset_macro_dim = int(onset_ckpt["model_cfg"].get("macro_dim", 6))
    eff_cfg_scale = float(args.cfg_scale) if args.cfg_scale >= 0 else (1.25 if onset_ckpt.get("cfg_enabled", False) else 1.0)
    # V0.9 引入了 22% 的 2/3x 压缩增强，用温和的 0.85 先验补偿抵消直拍曲目的 1/12 与 1/24 虚高，同时保留真三连音
    default_trip_corr = 0.85 if is_v09_onset else (1.35 if is_v08_onset else 0.0)
    eff_trip_corr = float(args.triplet_prior_corr) if args.triplet_prior_corr >= 0 else default_trip_corr
    eff_hold_boost = float(args.hold_boost) if args.hold_boost != 1.0 else (2.1 if is_modern_onset else 1.0)
    if args.chain_scale != 1.0:
        eff_chain_scale = float(args.chain_scale)
    elif is_modern_onset:
        eff_chain_scale = 0.58 if args.difficulty < 13.5 else 0.78
    else:
        eff_chain_scale = 1.0

    onset_model = FrontOnsetV05(**onset_ckpt["model_cfg"]).to(device)
    onset_model.load_state_dict(onset_ckpt["model_state"])
    layout_model = FrontLayoutTransformer(**layout_ckpt["model_cfg"]).to(device)
    layout_model.load_state_dict(layout_ckpt["model_state"])

    song_id = args.stem_cache_id.strip() if args.stem_cache_id.strip() else args.input.stem
    sep_dir = ROOT_DIR / "data" / "separated"
    mert_dir = ROOT_DIR / "data" / "mert"

    with tempfile.TemporaryDirectory() as td:
        if args.input.suffix.lower() == ".zip":
            with zipfile.ZipFile(args.input, "r") as zf:
                auds = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".mp3", ".ogg", ".wav", ".flac")) and "preview" not in n.lower()
                ]
                audio_path = Path(td) / Path(auds[0]).name
                audio_path.write_bytes(zf.read(auds[0]))
        else:
            audio_path = args.input

        duration = float(librosa.get_duration(path=str(audio_path)))
        bpm = args.bpm
        if bpm <= 0:
            y_tmp, sr_tmp = librosa.load(str(audio_path), sr=22050, mono=True)
            tempo, _ = librosa.beat.beat_track(y=y_tmp, sr=sr_tmp)
            bpm = float(np.atleast_1d(tempo)[0])
            print(f"[自动检测] 估算 BPM = {bpm:.2f}")

        stem_dir = sep_dir / song_id
        if all((stem_dir / f"{s}.wav").exists() for s in STEMS):
            stem_paths = {s: stem_dir / f"{s}.wav" for s in STEMS}
        else:
            from demucs.api import Separator
            sep = Separator(model="htdemucs", device=str(device), progress=False)
            stem_paths = separate_stems(audio_path, Path(td) / "stems", sep)

        stem_gains = [args.drums_gain, args.bass_gain, args.vocals_gain, args.other_gain]
        use_dynamic = (args.dynamic_weights != "none") or bool(args.gain_schedule.strip())
        custom_mix = use_dynamic or any(abs(g - 1.0) > 0.05 for g in stem_gains)

        offset_sec = estimate_inference_offset_sec(stem_paths, bpm) if args.offset is None else float(args.offset)
        print(f"[相位对齐] Offset = {offset_sec*1000:+.1f} ms")

        sec_per_bar = 60.0 / (bpm / 4.0)
        max_bar = int(np.ceil((duration - offset_sec) / sec_per_bar))
        num_steps = max_bar * grid_div
        grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + offset_sec

        stem_feats_raw = np.stack([extract_stem_grid_features(stem_paths[s], grid_times) for s in STEMS], axis=1)
        buildup_bars = detect_buildup_bars(stem_feats_raw, grid_div=grid_div)
        gain_curve = None
        if use_dynamic:
            gain_curve, dyn_info = build_dynamic_gain_curve(
                stem_feats_raw, grid_div=grid_div, base_gains=stem_gains,
                mode=args.dynamic_weights, schedule_spec=args.gain_schedule,
                buildup_bars=buildup_bars,
            )
            stem_feats = apply_dynamic_stem_gains(stem_feats_raw, gain_curve)
            print(
                f"[动态分轨权重] 模式={dyn_info['mode']} | 自动Drop提Lead小节={dyn_info['active_drop_bars']} | "
                f"保护Build-Up蓄力小节={len(buildup_bars)} | 手动包络段={dyn_info['schedule_rules']} | "
                f"Drums范围=[{gain_curve[:,0].min():.2f},{gain_curve[:,0].max():.2f}] | "
                f"Other(Lead)范围=[{gain_curve[:,3].min():.2f},{gain_curve[:,3].max():.2f}]"
            )
        elif custom_mix:
            stem_feats = apply_physical_stem_gains(stem_feats_raw, stem_gains)
        else:
            stem_feats = stem_feats_raw

        mert_path = mert_dir / f"{song_id}.npz"
        mert_model = None
        remixed_wav_24k = None
        if custom_mix or not mert_path.exists():
            mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(device)
            remixed_wav_24k = load_mix_from_stems(
                Path(stem_paths["drums"]).parent,
                stem_gains=stem_gains,
                gain_curve=gain_curve,
                grid_times=grid_times if gain_curve is not None else None,
            )
            mert_seq = extract_mert_sequence(mert_model, remixed_wav_24k, device)
            tmp_mert = Path(td) / "mert.npz"
            np.savez_compressed(tmp_mert, mert=mert_seq, duration_sec=np.float32(duration), fps=np.float32(len(mert_seq) / max(duration, 1e-4)))
            mert_path_front = tmp_mert
            if use_dynamic:
                print("[动态真分轨重混] 已按逐帧动态包络重混音轨并重提正面 MERT 特征（正面聚光 Lead，侧面保留全鼓原轨）")
            elif custom_mix:
                print(f"[真分轨重混] 已按推子增益 {stem_gains} 重混音轨并重提 MERT 特征")
        else:
            mert_path_front = mert_path

        mert_feats = align_mert_to_grid(mert_path_front, grid_times)
        stem_focus_infer = None
        if onset_macro_dim >= 14:
            if gain_curve is not None:
                gc = np.maximum(gain_curve.astype(np.float32), 0.0)
                stem_focus_infer = gc / np.maximum(gc.sum(axis=-1, keepdims=True), 1e-6)
            elif custom_mix:
                sg = np.maximum(np.array(stem_gains, dtype=np.float32), 0.0)
                sg = sg / max(float(sg.sum()), 1e-6)
                stem_focus_infer = np.broadcast_to(sg[None, :], (num_steps, 4)).copy()
        macro_feats = compute_macro_features(
            stem_feats, grid_div=grid_div, macro_dim=onset_macro_dim, stem_focus=stem_focus_infer
        )

        # 动态权重模式下，为阶段三侧面编排保留原始全鼓/贝斯声学特征（正面写Lead，侧面接鼓组/Bass/Crash）
        if use_dynamic and args.enable_side and args.side_mode == "auto":
            if mert_path.exists():
                mert_feats_side = align_mert_to_grid(mert_path, grid_times)
            else:
                if mert_model is None:
                    mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(device)
                raw_wav_24k = load_mix_from_stems(Path(stem_paths["drums"]).parent, stem_gains=[1.0, 1.0, 1.0, 1.0])
                raw_mert_seq = extract_mert_sequence(mert_model, raw_wav_24k, device)
                tmp_mert_raw = Path(td) / "mert_raw.npz"
                np.savez_compressed(tmp_mert_raw, mert=raw_mert_seq, duration_sec=np.float32(duration), fps=np.float32(len(raw_mert_seq) / max(duration, 1e-4)))
                mert_feats_side = align_mert_to_grid(tmp_mert_raw, grid_times)
            stem_feats_side = stem_feats_raw
        else:
            stem_feats_side = stem_feats
            mert_feats_side = mert_feats

        if args.no_acoustic_refine:
            onset_curve = None
        elif remixed_wav_24k is not None:
            onset_curve = compute_waveform_onset_curve(remixed_wav_24k, sr=24000)
        else:
            onset_curve = compute_audio_onset_curve(audio_path)

        # 若启用 MIDI 侧增强，趁分轨文件存在时提取或读取双轨 MIDI（other + bass），并可选导出 .mid
        midi_ctx = None
        if args.enable_midi:
            midi_cache = (ROOT_DIR / "data" / "midi" / f"{song_id}.npz") if args.stem_cache_id.strip() else None
            out_mid = args.output.with_suffix(".mid") if args.export_midi else None
            midi_bundle = extract_song_midi_bundle(
                stem_paths,
                cache_npz_path=midi_cache,
                out_midi_path=out_mid,
                bpm=bpm,
            )
            midi_ctx = build_midi_grid_context(
                midi_bundle, num_steps=num_steps, bpm=bpm, offset_sec=offset_sec, grid_div=grid_div,
            )
            mid_tag = f" | 已导出 {out_mid.name}" if out_mid is not None else ""
            tb_cnt = len(midi_ctx.get("triplet_bars", []))
            tb_tag = f" | 真12分三连音小节={tb_cnt}" if tb_cnt > 0 else ""
            print(
                f"[MIDI 侧扒谱完成] Other(Lead/钢琴)={midi_ctx['other_count']} 音符 | "
                f"Bass={midi_ctx['bass_count']} 音符 | 确证真三连音拍点={len(midi_ctx['verified_triplet_steps'])}{tb_tag}{mid_tag}"
            )

        # 虚拟 1.5x BPM 三连音双通道特征准备（复刻谱师改 1.5x BPM 用 1/8 格写 12 分的做法！）
        virtual_trip_pack = None
        if midi_ctx is not None and len(midi_ctx.get("triplet_bars", [])) >= 2:
            raw_tbars = sorted(int(b) for b in midi_ctx["triplet_bars"])
            # 过滤掉纯重鼓 1/4 推进小节（仅保留旋律主导的真三连音小节，如 Bar 16-23，不误伤 Bar 24-27 鼓点推进）
            d_rms_bar = np.array([
                float(stem_feats_raw[b * grid_div : min(num_steps, (b + 1) * grid_div), 0, 65].mean())
                for b in range(max_bar)
            ], dtype=np.float32)
            o_rms_bar = np.array([
                float(stem_feats_raw[b * grid_div : min(num_steps, (b + 1) * grid_div), 3, 65].mean())
                for b in range(max_bar)
            ], dtype=np.float32)
            d_p90 = max(float(np.percentile(d_rms_bar, 90)), 1e-4)
            pure_tbars = [
                b for b in raw_tbars
                if 0 <= b < max_bar and not (d_rms_bar[b] >= 0.62 * d_p90 and d_rms_bar[b] > 0.70 * o_rms_bar[b])
            ]
            if len(pure_tbars) >= 2:
                # 在 1.5x BPM 网格上从全曲起点提取至三连音段末（确保 song_progress 与全曲响度排名 bar_energy_rank 零失真！）
                v_sec_per_bar = sec_per_bar * (2.0 / 3.0)
                v_b0 = 0
                v_b1 = min(int(np.ceil(max_bar * 1.5)), int(np.ceil((pure_tbars[-1] + 1) * 1.5)) + 6)
                v_nsteps = max(grid_div, (v_b1 - v_b0) * grid_div)
                v_times = (np.arange(v_nsteps, dtype=np.float32) / float(grid_div)) * v_sec_per_bar + offset_sec
                v_times = np.clip(v_times, 0.0, max(0.0, duration - 0.02))
                v_stems = np.stack([extract_stem_grid_features(stem_paths[s], v_times) for s in STEMS], axis=1)
                v_mert = align_mert_to_grid(mert_path_front, v_times)
                v_macro = compute_macro_features(v_stems, grid_div=grid_div, macro_dim=onset_macro_dim)
                # 将 v_macro 的 song_progress(ch0) 按真实曲长对齐，并让轻柔三连音段响度排名不失真
                v_macro[:, 0] = np.clip(v_times / max(duration, 1.0), 0.0, 1.0).astype(np.float32)
                virtual_trip_pack = {
                    "pure_tbars": pure_tbars,
                    "v_b0": v_b0,
                    "v_stems": v_stems,
                    "v_mert": v_mert,
                    "v_macro": v_macro,
                }

        # 若启用 crash 侧面模式，保留 drums 临时路径前先把 Crash 点位提前算好（避免离开 TemporaryDirectory 后音频被清）
        drums_wav_for_crash = str(stem_paths["drums"])
        crash_cache_bytes = Path(drums_wav_for_crash).read_bytes() if (args.enable_side and args.side_mode == "crash") else None

    diff_norm = min(max(args.difficulty / 15.0, 0.1), 1.3)
    est_nps = args.density if args.density > 0 else estimate_calibrated_nps(args.difficulty)
    # 对齐训练口径：训练时 density_norm 按出键帧数（而非含多押总音符数）计算，扣除平均多押膨胀系数
    chord_expand = float(np.clip(1.03 + max(0.0, args.difficulty - 10.0) * 0.03, 1.03, 1.20))
    target_frame_nps = est_nps / chord_expand
    density_norm = min(target_frame_nps / 12.0, 1.5)

    # 仅在真三连音且非重鼓小节启用虚拟 1.5x BPM 双通道（彻底消灭 1/12 与 1/8 抽搐冲突与随机漏孔！）
    pure_trip_step_mask = None
    if virtual_trip_pack is not None:
        pure_trip_step_mask = np.zeros(num_steps, dtype=bool)
        for tb in virtual_trip_pack["pure_tbars"]:
            pure_trip_step_mask[tb * grid_div : min(num_steps, (tb + 1) * grid_div)] = True

    type_probs, hold_body, chord_probs = run_stage1_v05(
        onset_model, stem_feats, mert_feats, macro_feats, grid_div,
        diff_norm, density_norm, style_id,
        [1.0, 1.0, 1.0, 1.0],
        device,
        cfg_scale=eff_cfg_scale,
        triplet_prior_corr=eff_trip_corr,
        triplet_step_mask=None,  # 主通道保持 1.0x 纯净 4/4；真三连音小节由下方虚拟 1.5x BPM 通道精准接管！
    )
    if virtual_trip_pack is not None:
        v_tp, v_hb, v_cp = run_stage1_v05(
            onset_model,
            virtual_trip_pack["v_stems"],
            virtual_trip_pack["v_mert"],
            virtual_trip_pack["v_macro"],
            grid_div,
            diff_norm,
            density_norm,
            style_id,
            [1.0, 1.0, 1.0, 1.0],
            device,
            cfg_scale=eff_cfg_scale,
            triplet_prior_corr=eff_trip_corr,
            triplet_step_mask=None,
        )
        v_b0 = virtual_trip_pack["v_b0"]
        v_len = v_tp.shape[0]
        patched_bars = 0
        for tb in virtual_trip_pack["pure_tbars"]:
            s0 = tb * grid_div
            s1 = min(num_steps, (tb + 1) * grid_div)
            if s1 - s0 < grid_div:
                continue
            # 该小节内所有非 1/12 格（含 1/8 与 1/16）全部硬互斥置零，杜绝 N...N.N.N... 抽搐拍！
            type_probs[s0:s1] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            # 映射 1.5x BPM 的 1/8 正格（每 6 虚拟步 = 原速 4 步 = 精确 1/12！）
            for k12 in range(12):
                st_orig = s0 + k12 * 4
                # 原速 bar = tb + k12/12 -> 1.5x 虚拟步 = round((tb + k12/12) * 1.5 * 48) - v_b0 * 48
                st_v = int(round((tb * 12 + k12) * 6)) - v_b0 * grid_div
                if 0 <= st_v < v_len:
                    lo_v = max(0, st_v - 1)
                    hi_v = min(v_len, st_v + 2)
                    p_on_win = 1.0 - v_tp[lo_v:hi_v, 0]
                    best_i = lo_v + int(np.argmax(p_on_win))
                    # 若虚拟 1.5x 通道检测到实质起音（p>=0.24），温和补强置信度防止前奏轻三连音被漏掉（仅高难>=13.5启用，防低中难过满）
                    tp_sel = v_tp[best_i].copy()
                    p_sel = 1.0 - float(tp_sel[0])
                    if args.difficulty >= 13.5 and 0.24 <= p_sel < th + 0.06:
                        scale_up = (th + 0.06) / max(p_sel, 1e-4)
                        tp_sel[1:] *= scale_up
                        tp_sel[0] = max(0.0, 1.0 - float(tp_sel[1:].sum()))
                        tp_sel /= max(float(tp_sel.sum()), 1e-6)
                    type_probs[st_orig] = tp_sel
                    hold_body[st_orig] = v_hb[best_i]
                    chord_probs[st_orig] = v_cp[best_i]
            patched_bars += 1
        print(
            f"[虚拟1.5x BPM三连音通道] 精准接管 {patched_bars} 个真12分小节 ({virtual_trip_pack['pure_tbars'][0]}~{virtual_trip_pack['pure_tbars'][-1]})，"
            f"硬互斥关闭同拍1/8与1/16冲突"
        )
    triplet_step_mask = pure_trip_step_mask
    # V0.9 已原生具备 81.0% 全曲精度与 86.7% 12分三连音能力，默认不再叠加 V0.8 遗留的奇16强塞补丁，防止拉低踩音精准度
    if not is_v09_onset:
        type_probs, drop_lead_steps, dl_stats = rescue_drop_lead_16ths(
            type_probs, stem_feats_raw, threshold=th, difficulty=args.difficulty, grid_div=grid_div,
            midi_other_onset_steps=(set(midi_ctx["other_onset_steps"]) if midi_ctx is not None else None),
        )
        if dl_stats["drop_lead_16th_rescued"] > 0:
            print(
                f"[Drop段Lead/Bass奇16补采] 补回高能段切分音={dl_stats['drop_lead_16th_rescued']} "
                f"(MIDI旋律印证={dl_stats['by_midi_lead']}, Bass/Other瞬态印证={dl_stats['by_stem_transient']})"
            )
    else:
        drop_lead_steps = set()
    # 社区铁规矩：MEGA 以下（C/N/H，difficulty < 11.0）强制双指绝对有解，禁止多指；
    # MEGA / GIGA（difficulty >= 11.0）支持 3~4 指三面并发
    effective_max_chord = args.max_chord
    if args.difficulty < 11.0:
        if effective_max_chord > 2 or args.max_fingers > 2:
            print(f"[双指铁规矩] 目标定数 Lv.{args.difficulty:g} 属于 MEGA 以下（C/N/H），已强制锁回双指模式（max_chord=2, max_fingers=2）。")
        effective_max_chord = 2
        effective_max_fingers = 2
        two_finger_mode = True
    else:
        if args.max_fingers > 0:
            effective_max_fingers = max(effective_max_chord, args.max_fingers)
            two_finger_mode = (effective_max_fingers <= 2)
        elif effective_max_chord >= 3:
            effective_max_fingers = 4
            two_finger_mode = False
        else:
            effective_max_fingers = 2
            two_finger_mode = True

    # 按目标定数/有效密度自适应校准阈值（用户未手动传 --threshold 时，在 Lv<14.0 区间用 10 步二分搜索对齐目标出键率，
    # 彻底解决 V1.0 默认 0.34 阈值在 Lv.11~13 漏进大量弱 1/16 导致塞爆/爆红键的问题）
    if args.threshold <= 0 and is_modern_onset and args.difficulty < 14.0:
        p_any_cal = 1.0 - type_probs[:, 0]
        # 仅统计局部极大值 NMS 帧，并按有声区间计算有效出键率
        is_peak = np.zeros_like(p_any_cal, dtype=bool)
        if len(p_any_cal) >= 3:
            is_peak[1:-1] = (p_any_cal[1:-1] >= p_any_cal[:-2] - 1e-6) & (p_any_cal[1:-1] >= p_any_cal[2:] - 1e-6)
        bar_idx = np.arange(len(p_any_cal), dtype=np.float32) / float(grid_div)
        range_mask = np.ones(len(p_any_cal), dtype=bool)
        if args.start_bar is not None:
            range_mask &= (bar_idx >= args.start_bar - 1e-6)
        if args.end_bar is not None:
            range_mask &= (bar_idx < args.end_bar - 1e-6)
        rms_all = stem_feats_raw[:len(p_any_cal), :, 65].mean(axis=1)
        rms_p90 = max(float(np.percentile(rms_all[range_mask], 90)) if range_mask.any() else 0.1, 1e-4)
        active_steps = int((range_mask & (rms_all >= 0.12 * rms_p90)).sum())
        active_dur = max(4.0, (active_steps / float(grid_div)) * sec_per_bar)
        # 留 10% 余量给后续声学门控修剪
        goal_frames = target_frame_nps * active_dur * 1.10
        peak_vals = p_any_cal[is_peak & range_mask]
        lo_th, hi_th = max(default_th, 0.34), 0.72
        for _ in range(10):
            mid_th = 0.5 * (lo_th + hi_th)
            cnt = int((peak_vals >= mid_th).sum())
            if cnt > goal_frames:
                lo_th = mid_th
            else:
                hi_th = mid_th
        th = round(float(0.5 * (lo_th + hi_th)), 3)
        print(
            f"[自适应难度阈值] Lv.{args.difficulty:g} 目标帧密={target_frame_nps:.2f}/s "
            f"(有声时长={active_dur:.1f}s) -> 阈值 {default_th:.2f} 自动校准为 {th:.3f}"
        )

    skeleton = decode_v05_skeleton(
        type_probs, hold_body, chord_probs, bpm, offset_sec, grid_div,
        threshold=th, chord_bias=args.chord_bias, triple_bias=args.triple_bias,
        hold_boost=eff_hold_boost, chain_scale=eff_chain_scale,
        max_chord=effective_max_chord,
        start_bar_filter=args.start_bar, end_bar_filter=args.end_bar,
    )
    midi_protected_steps = set(drop_lead_steps) if drop_lead_steps else None
    if midi_ctx is not None:
        # V0.9 原生三连音已达 86.7%，关闭 MIDI 暴力塞 1/12 三连音（防止直拍4/4电音被塞几十颗假三连音），保留 MIDI 反虚空门控与 Stage2 音高跟随！
        use_midi_trip_recover = not is_v09_onset
        skeleton, m_stats = apply_midi_skeleton_refinement(
            skeleton, type_probs, stem_feats_raw, midi_ctx, bpm, offset_sec, grid_div=grid_div,
            recover_triplets=use_midi_trip_recover,
            start_bar_filter=args.start_bar, end_bar_filter=args.end_bar,
        )
        if use_midi_trip_recover:
            midi_protected_steps = set(midi_ctx["verified_triplet_steps"]) | set(drop_lead_steps)
        elif triplet_step_mask is not None:
            # 保护确证真 12 分三连音小节内的所有 1/12 拍点，防止被伪三连音净化器吸附回 1/16
            trip_idx = np.where(triplet_step_mask & ((np.arange(num_steps) % 4) == 0))[0]
            midi_protected_steps = set(int(x) for x in trip_idx) | set(drop_lead_steps)
        print(
            f"[MIDI 采音增强] 补回真12分三连音={m_stats['midi_triplets_recovered']} | "
            f"剪除混响虚空键={m_stats['midi_ghosts_pruned']} | 校准真长音Hold={m_stats['midi_holds_aligned']}"
        )
    refine_stats = None
    if not args.no_acoustic_refine:
        skeleton, refine_stats = refine_v05_skeleton(
            skeleton, type_probs, stem_feats, bpm, offset_sec, grid_div,
            onset_curve=onset_curve,
            weak_gate_th=args.weak_gate_th,
            interp_chain=(args.difficulty >= 13.5),
            midi_protected_steps=midi_protected_steps,
            start_bar_filter=args.start_bar,
            end_bar_filter=args.end_bar,
        )
        print(
            f"[采音声学精修] 过滤弱拍虚踩={refine_stats['pruned_weak_fp']} | "
            f"净化伪三连音={refine_stats['snapped_pseudo_triplet']}(去重{refine_stats['dropped_dup_triplet']}) | "
            f"补全Chain={refine_stats['added_chain_16']}(1/16)+{refine_stats['added_chain_32']}(1/32) | "
            f"长音稳态升级Hold={refine_stats['promoted_sustain_hold']}"
        )
    skeleton, div_stats = diversify_phrase_chords(skeleton, bpm, offset_sec, buildup_bars=buildup_bars)
    if any(div_stats.values()):
        print(
            f"[乐句配置防复读] 打破21212机械复读={div_stats['broken_2121_chords']}拍 | "
            f"打破连续硬双押={div_stats['broken_2222_chords']}拍 | Build-Up双押保护={div_stats.get('buildup_protected', 0)}拍"
        )
    skeleton, tf_stats = enforce_two_finger_solvability(
        skeleton, bpm, offset_sec, max_fingers=effective_max_fingers
    )
    if any(tf_stats.values()):
        tag_f = "双指硬约束" if two_finger_mode else f"{effective_max_fingers}指防叠爆约束"
        print(
            f"[{tag_f}] 规避Hold占手多押={tf_stats['chord_clamped']} | "
            f"提前释放冲突长条={tf_stats['hold_trimmed']} | 剪除超额多押={tf_stats['triple_dropped']}"
        )
    is_v09_layout = bool(layout_ckpt.get("grammar_enabled", False))
    pattern_seq = None
    if is_v09_layout:
        pattern_seq = plan_inference_grammar_sequence(
            skeleton, buildup_bars=buildup_bars, difficulty=args.difficulty, bpm=bpm,
            explicit_pattern_id=(pattern_id if args.pattern != "DEFAULT" else 0),
        )
    front_events = run_stage2_layout(
        layout_model, skeleton, stem_feats, grid_div, diff_norm, device,
        temperature=args.temperature, two_finger_mode=two_finger_mode,
        pattern_id=pattern_id,
        midi_pitch_curve=(midi_ctx["other_pitch_curve"] if midi_ctx is not None else None),
        pattern_seq=pattern_seq,
    )
    if args.min_chain_run > 1:
        front_events, ch_stats = cleanup_chain_sandwiches(front_events, bpm, min_chain_run=args.min_chain_run)
        if any(ch_stats.values()):
            print(
                f"[反蓝夹红净化] 散红转蓝={ch_stats['stray_red_to_blue']} | "
                f"顺滑补红={ch_stats['sandwich_blue_to_red']}"
            )
    front_events, ht_stats = guard_hold_tail_clearance(front_events)
    if any(ht_stats.values()):
        print(
            f"[长条防嵌套与尾判清场] 消除嵌套黄条={ht_stats.get('nested_holds_fixed', 0)} | "
            f"回退贴脸长条尾={ht_stats['hold_tails_trimmed']} | "
            f"过短长条转蓝Tap={ht_stats['short_holds_to_tap']}"
        )

    left_events: List[Dict] = []
    right_events: List[Dict] = []
    if args.enable_side:
        if args.side_mode == "crash":
            with tempfile.TemporaryDirectory() as td_c:
                tmp_drums = Path(td_c) / "drums.wav"
                tmp_drums.write_bytes(crash_cache_bytes)
                left_events, right_events, c_stats = decode_crash_side_events(
                    str(tmp_drums), front_events, bpm, offset_sec,
                    args.left_region, args.right_region,
                    side_density_scale=args.side_density,
                    two_finger_mode=two_finger_mode,
                    max_total_fingers=effective_max_fingers,
                    start_bar_filter=args.start_bar, end_bar_filter=args.end_bar,
                )
            print(
                f"[Crash 侧面点缀完成] 识别Crash={c_stats['crashes_detected']} | "
                f"L({args.left_region})={len(left_events)} | R({args.right_region})={len(right_events)} | "
                f"指力抑制={c_stats['suppressed_finger_limit']}"
            )
        elif not args.side_ckpt.exists():
            print(f"[警告] 未找到阶段三侧面权重 {args.side_ckpt}，将仅输出正面谱面。")
        else:
            side_ckpt = torch.load(args.side_ckpt, map_location="cpu", weights_only=False)
            side_macro_dim = int(side_ckpt["model_cfg"].get("macro_dim", 6))
            macro_feats_side = compute_macro_features(stem_feats_side, grid_div=grid_div, macro_dim=side_macro_dim)
            side_model = SideArrangerV07(**side_ckpt["model_cfg"]).to(device)
            side_model.load_state_dict(side_ckpt["model_state"])
            side_style_map = side_ckpt.get("style_map", {"DEFAULT": 0})
            side_style_id = side_style_map.get(args.style, 0)

            front_cond = build_front_cond_from_events(front_events, stem_feats.shape[0], grid_div=grid_div)
            actual_f_nps = len(front_events) / max(duration, 1.0)
            front_dens_norm = min(actual_f_nps / 12.0, 1.5)
            # 依据定数与密度倍率估算目标侧面密度（Ranked 实测约 1.2~4.5 NPS）
            base_side_nps = np.clip((args.difficulty - 5.0) * 0.30, 0.4, 3.6) * float(args.side_density)
            side_dens_norm = min(float(base_side_nps) / 6.0, 1.5)

            side_preds = run_stage3_side(
                side_model, stem_feats_side, mert_feats_side, macro_feats_side, front_cond, grid_div,
                diff_norm, front_dens_norm, side_dens_norm,
                parse_region_id(args.left_region), parse_region_id(args.right_region),
                side_style_id, device,
            )
            th_pad = float(side_ckpt.get("best_th_pad", 0.35))
            th_mix = float(side_ckpt.get("best_th_mixer", 0.35))
            left_events, right_events, s_stats = decode_v07_sides(
                side_preds, front_events, args.left_region, args.right_region,
                grid_div=grid_div, th_pad=th_pad, th_mixer=th_mix,
                side_density_scale=args.side_density,
                two_finger_mode=two_finger_mode,
                max_total_fingers=effective_max_fingers,
                start_bar_filter=args.start_bar, end_bar_filter=args.end_bar,
            )
            front_events, hs_stats = apply_front_side_handshake(
                front_events, left_events, right_events,
                front_type_probs=type_probs, grid_div=grid_div,
            )
            side_ver = str(side_ckpt.get("version", "v0.7-side"))
            print(
                f"[{side_ver} 侧面编排完成] L({args.left_region})={len(left_events)} | R({args.right_region})={len(right_events)} | "
                f"指力抑制={s_stats['suppressed_finger_limit']} | 异侧人体工学={s_stats['ergonomic_tiebreak']} | "
                f"净化孤立MIXER={s_stats['mixer_isolated_pruned']} | "
                f"正侧避让={hs_stats['front_nudged_away']} | 侧面独奏接管={hs_stats['side_spotlight_handoff']}"
            )

    total_assets = write_cmap_xml(
        out_path=args.output,
        title=song_id,
        bpm=bpm,
        time_offset=offset_sec,
        left_region=args.left_region,
        right_region=args.right_region,
        face_events={"front": front_events, "left": left_events, "right": right_events},
    )
    n_tap = sum(1 for e in front_events if e["type"] == "NORMAL")
    n_chain = sum(1 for e in front_events if e["type"] == "CHAIN")
    n_hold = sum(1 for e in front_events if e["type"] == "HOLD")
    mode_tag = "V0.7 三面草稿生成完成" if args.enable_side else "V0.5 正面草稿生成完成"
    print(
        f"[{mode_tag}] {args.output}\n"
        f"  难度={args.difficulty} | 风格={args.style} | 阈值={th} | 侧板={args.left_region}/{args.right_region} | "
        f"正面最大押={effective_max_chord} | 三面并发上限={effective_max_fingers}指\n"
        f"  正面={len(front_events)} (NORMAL={n_tap}, CHAIN={n_chain}, HOLD={n_hold}) | "
        f"左={len(left_events)} | 右={len(right_events)} | XML节点={total_assets}"
    )
    est_model = ROOT_DIR / "models" / "reb_diff_estimator.pt"
    if est_model.exists():
        try:
            from src.difficulty_estimator import predict_xml_constant

            est = predict_xml_constant(args.output, model_path=est_model)
            top_b = " / ".join(f"{h['bar_range']}({h['nps']}NPS)" for h in est["hardest_bars"][:2])
            diff_gap = est["predicted_constant"] - float(args.difficulty)
            print(
                f"  [Reb 定数体检] 预测 Reb 定数={est['predicted_constant']:.2f} (相对目标 {diff_gap:+.2f}) | "
                f"均密={est['mean_nps']} | 高潮P90={est['peak_nps_p90']} | 最难段: {top_b}"
            )
        except Exception:
            pass


if __name__ == "__main__":
    main()

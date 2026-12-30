"""Dynamix V1.1 两阶段三面统一推理生成器（UnifiedOnsetV11 -> 感知侧板 FrontLayoutV11）。

相比 V1.0 三阶段割裂管线的核心跃升：
1. 阶段一 UnifiedOnsetV11 一次前向同时输出正面与左右双侧骨架（共享 81维声学 + MERT线性插值 + 28维乐句自相似特征），
   内置独立 null_scalar_emb 真实 CFG、log_bpm、chart_max_fingers 与 MeterHead/FocusHead 推理激活；
2. 先完成正侧联合骨架解码（含自适应定数二分阈值、同拍 Hold+Tap 混押、MIXER 迟滞平台与动态键宽），
   再把精确的 8 维左右侧板实时占手条件 side_cond 直接喂给阶段二 FrontLayoutV11，
   让正面每一颗音符的左右手与横坐标从诞生之初就与左右侧板天然协调避让；
3. 虚拟 1.5x BPM 三连音双通道由 MIDI 与模型原生 MeterHead 联合门控，支持单拍级精准接管而不误杀混拍小节。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from scripts.preprocess import STEMS, extract_4stems_v11_from_paths, separate_stems
from scripts.preprocess_v11 import extract_mert_overlap
from scripts.train_v11_layout import build_side_cond_for_skeleton
from src.front_features import align_mert_to_grid, compute_macro_features
from src.hf_weights import ensure_dynaria_weight
from src.hitsound_critic import HitsoundCritic, apply_hitsound_critic_to_skeleton
from src.midi_side import (
    apply_midi_skeleton_refinement,
    build_midi_grid_context,
    build_vocal_aware_pitch_curve,
    extract_song_midi_bundle,
)
from src.model_v04_layout import FrontLayoutTransformer
from src.model_v07_side import parse_region_id
from src.model_v11_unified import UnifiedOnsetV11
from src.onset_refine import (
    apply_dynamic_stem_gains,
    apply_physical_stem_gains,
    build_dynamic_gain_curve,
    cleanup_chain_sandwiches,
    compute_audio_onset_curve,
    compute_waveform_onset_curve,
    diversify_phrase_chords,
    enforce_two_finger_solvability,
    enhance_chain_mechanics_and_climax_relief,
    estimate_accurate_bpm,
    estimate_calibrated_nps,
    guard_hold_tail_clearance,
    refine_v05_skeleton,
)
from src.pattern_grammar import detect_buildup_bars, plan_inference_grammar_sequence
from src.side_decode import (
    apply_front_side_handshake,
    decode_v07_sides,
    shape_mixer_anti_afk_trajectories,
)


@torch.no_grad()
def run_stage1_unified_v11(
    model: UnifiedOnsetV11,
    stem_feats: np.ndarray,   # [T, 4, 81]
    mert_feats: np.ndarray,   # [T, 768]
    macro_feats: np.ndarray,  # [T, 28]
    grid_div: int,
    scalars_5: List[float],   # [diff_norm, front_dens_norm, side_dens_norm, log_bpm_norm, max_fingers_norm]
    left_region_id: int,
    right_region_id: int,
    style_id: int,
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
    cfg_scale: float = 1.25,
    triplet_prior_corr: float = 0.65,
) -> Dict[str, np.ndarray]:
    """滑窗运行 UnifiedOnsetV11，使用独立 null_scalar_emb 做无畸变 CFG 推理，返回全三面概率字典。"""
    total_t = stem_feats.shape[0]
    acc = {
        "front_type": np.zeros((total_t, 4), dtype=np.float32),
        "front_twh": np.zeros(total_t, dtype=np.float32),
        "front_hold": np.zeros(total_t, dtype=np.float32),
        "front_chord": np.zeros((total_t, 3), dtype=np.float32),
        "front_mid32": np.zeros(total_t, dtype=np.float32),
        "union_onset": np.zeros(total_t, dtype=np.float32),
        "left_type": np.zeros((total_t, 4), dtype=np.float32),
        "right_type": np.zeros((total_t, 4), dtype=np.float32),
        "left_hold": np.zeros(total_t, dtype=np.float32),
        "right_hold": np.zeros(total_t, dtype=np.float32),
        "left_slot": np.zeros((total_t, 5), dtype=np.float32),
        "right_slot": np.zeros((total_t, 5), dtype=np.float32),
        "left_width": np.zeros((total_t, 5), dtype=np.float32),
        "right_width": np.zeros((total_t, 5), dtype=np.float32),
        "meter_prob": np.zeros((total_t, 2), dtype=np.float32),
        "focus_prob": np.zeros((total_t, 4), dtype=np.float32),
    }
    w_cnt = np.zeros(total_t, dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([scalars_5], dtype=torch.float32, device=device)
    reg_t = torch.tensor([[left_region_id, right_region_id]], dtype=torch.long, device=device)
    sty_t = torch.tensor([style_id], dtype=torch.long, device=device)
    use_cfg = abs(float(cfg_scale) - 1.0) > 1e-3
    drop_false = torch.tensor([False], dtype=torch.bool, device=device)
    drop_true = torch.tensor([True], dtype=torch.bool, device=device)

    model.eval()
    for st in starts:
        ed = min(total_t, st + window_steps)
        seg = ed - st
        xs = stem_feats[st:ed].astype(np.float32)
        xm = mert_feats[st:ed].astype(np.float32)
        xg = macro_feats[st:ed].astype(np.float32)
        if seg < window_steps:
            pad = window_steps - seg
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xm = np.pad(xm, ((0, pad), (0, 0)))
            xg = np.pad(xg, ((0, pad), (0, 0)))

        beat_t = (torch.arange(st, st + window_steps, dtype=torch.long, device=device) % grid_div).unsqueeze(0)
        xs_t = torch.from_numpy(xs).unsqueeze(0).to(device)
        xm_t = torch.from_numpy(xm).unsqueeze(0).to(device)
        xg_t = torch.from_numpy(xg).unsqueeze(0).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(xs_t, xm_t, xg_t, beat_t, scal_t, reg_t, sty_t, cfg_drop_mask=drop_false)
            ft = out["front_type_logits"].float()
            fh = out["front_hold_body_logits"].float()
            fc = out["front_chord_logits"].float()
            lt = out["left_type_logits"].float()
            rt = out["right_type_logits"].float()
            if use_cfg:
                out_u = model(xs_t, xm_t, xg_t, beat_t, scal_t, reg_t, sty_t, cfg_drop_mask=drop_true)
                ft = out_u["front_type_logits"].float() + cfg_scale * (ft - out_u["front_type_logits"].float())
                fh = out_u["front_hold_body_logits"].float() + cfg_scale * (fh - out_u["front_hold_body_logits"].float())
                fc = out_u["front_chord_logits"].float() + cfg_scale * (fc - out_u["front_chord_logits"].float())
                lt = out_u["left_type_logits"].float() + min(cfg_scale, 1.20) * (lt - out_u["left_type_logits"].float())
                rt = out_u["right_type_logits"].float() + min(cfg_scale, 1.20) * (rt - out_u["right_type_logits"].float())

            # 结合模型自身 MeterHead 软门控抑制直拍格上的伪三连音先验（三元拍不抑制）
            meter_p = torch.softmax(out["meter_logits"].float(), dim=-1)  # [1, W, 2]
            if triplet_prior_corr > 1e-4:
                is_trip = ((beat_t % 4) == 0) & ((beat_t % 12) != 0)
                is_sext = ((beat_t % 2) == 0) & ((beat_t % 4) != 0) & ((beat_t % 3) != 0)
                straight_w = (1.0 - meter_p[:, :, 1]).clamp(0.0, 1.0)
                ft[:, :, 0] = ft[:, :, 0] + straight_w * (
                    is_trip.float() * float(triplet_prior_corr) + is_sext.float() * (0.75 * float(triplet_prior_corr))
                )

            acc["front_type"][st:ed] += torch.softmax(ft, dim=-1)[0, :seg].cpu().numpy()
            acc["front_twh"][st:ed] += torch.sigmoid(out["front_tap_with_hold_logits"].float())[0, :seg].cpu().numpy()
            acc["front_hold"][st:ed] += torch.sigmoid(fh)[0, :seg].cpu().numpy()
            acc["front_chord"][st:ed] += torch.softmax(fc, dim=-1)[0, :seg].cpu().numpy()
            if "front_mid32_chain_logits" in out:
                acc["front_mid32"][st:ed] += torch.sigmoid(out["front_mid32_chain_logits"].float())[0, :seg].cpu().numpy()
            acc["union_onset"][st:ed] += torch.sigmoid(out["union_onset_logits"].float())[0, :seg].cpu().numpy()
            acc["left_type"][st:ed] += torch.softmax(lt, dim=-1)[0, :seg].cpu().numpy()
            acc["right_type"][st:ed] += torch.softmax(rt, dim=-1)[0, :seg].cpu().numpy()
            acc["left_hold"][st:ed] += torch.sigmoid(out["left_hold_logits"].float())[0, :seg].cpu().numpy()
            acc["right_hold"][st:ed] += torch.sigmoid(out["right_hold_logits"].float())[0, :seg].cpu().numpy()
            acc["left_slot"][st:ed] += torch.softmax(out["left_slot_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            acc["right_slot"][st:ed] += torch.softmax(out["right_slot_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            acc["left_width"][st:ed] += torch.softmax(out["left_width_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            acc["right_width"][st:ed] += torch.softmax(out["right_width_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            acc["meter_prob"][st:ed] += meter_p[0, :seg].cpu().numpy()
            acc["focus_prob"][st:ed] += torch.softmax(out["focus_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            w_cnt[st:ed] += 1.0

    inv_w = 1.0 / np.maximum(w_cnt, 1.0)
    for k, v in acc.items():
        acc[k] = v * (inv_w[:, None] if v.ndim == 2 else inv_w)
    return acc


def decode_v11_front_skeleton(
    front_type: np.ndarray,
    front_twh: np.ndarray,
    front_hold: np.ndarray,
    front_chord: np.ndarray,
    bpm: float,
    offset_sec: float,
    grid_div: int,
    threshold: float = 0.44,
    chord_bias: float = -0.15,
    triple_bias: float = -0.08,
    hold_boost: float = 1.35,
    chain_scale: float = 0.78,
    max_chord: int = 2,
    nms_radius: int = 1,
    front_mid32: Optional[np.ndarray] = None,
    mid32_th: float = 0.52,
    start_bar_filter: Optional[float] = None,
    end_bar_filter: Optional[float] = None,
) -> List[Dict]:
    """V1.1.5 正面骨架解码（同拍 Hold+Tap 混押 + 克制连续3押 + 原生 +1/32 半格红键扫频爆发）。"""
    t_len = front_type.shape[0]
    p_any = 1.0 - front_type[:, 0]
    sec_per_bar = 60.0 / (bpm / 4.0)
    skeleton: List[Dict] = []
    last_triple_t = -999
    active_steps: set[int] = set()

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

        sub = front_type[t, 1:4].copy()
        sub[1] *= chain_scale
        sub[2] *= hold_boost
        type_id = int(np.argmax(sub))
        type_name = ("NORMAL", "CHAIN", "HOLD")[type_id]

        p1 = float(front_chord[t, 0])
        p2 = float(front_chord[t, 1]) + chord_bias
        p3 = float(front_chord[t, 2]) + chord_bias * 0.6 + triple_bias
        # 严格禁止连续3押塞爆：3押仅在强拍（1/8或1/4）且距上次3押 >= 1/4小节（12格）时允许释放
        can_triple = (max_chord >= 3) and ((t % 6) == 0) and ((t - last_triple_t) >= 12)
        if can_triple and p3 > max(p1, p2) and type_id in (0, 2):
            n_notes = 3
            last_triple_t = t
        elif max_chord >= 2 and (p2 + p3) > p1 and type_id in (0, 2):
            n_notes = 2
        else:
            n_notes = 1
        active_steps.add(t)

        # 同拍 Tap+Hold 混押头激活：即使 chord_head 判单键，只要模型高置信认为本拍是 Hold+Tap 混押且允许双押即补一颗蓝键
        is_twh = (type_id == 2) and (float(front_twh[t]) >= 0.50) and (max_chord >= 2)
        if is_twh and n_notes == 1:
            n_notes = 2

        start_sec = start_bar * sec_per_bar + offset_sec
        end_bar = start_bar
        end_sec = start_sec

        if type_id == 2:
            # 支持 1/16~1/8 短 Hold（最短 3 格 = 1/16 小节 = 0.25 拍），最长 3 小节
            min_h = max(3, grid_div // 16)
            end_t = t + min_h
            while end_t < t_len - 1 and front_hold[end_t] >= 0.42 and (end_t - t) < grid_div * 3:
                end_t += 1
            end_t = max(t + min_h, int(round(end_t / 3.0)) * 3)
            end_t = min(end_t, t_len - 1)
            end_bar = round(end_t / float(grid_div), 6)
            if end_bar_filter is not None:
                end_bar = min(end_bar, end_bar_filter)
            end_sec = end_bar * sec_per_bar + offset_sec

        allow_double_hold = (
            type_id == 2
            and n_notes == 2
            and not is_twh
            and float(front_type[t, 3]) >= 0.65
            and (end_bar - start_bar) >= 0.25 - 1e-4
        )
        for k in range(n_notes):
            if type_id == 2 and k > 0 and not allow_double_hold:
                ev_tid, ev_tname = 0, "NORMAL"
                ev_eb, ev_es = start_bar, start_sec
            else:
                ev_tid, ev_tname = type_id, type_name
                ev_eb, ev_es = end_bar, end_sec
            skeleton.append({
                "step": t,
                "type_id": ev_tid,
                "type": ev_tname,
                "start_bar": start_bar,
                "end_bar": ev_eb,
                "start_sec": start_sec,
                "end_sec": ev_es,
                "chord_size": n_notes,
                "chord_idx": k,
            })

    # V1.1.5 原生半格 +1/32 红键爆发补入（仅在 1/16 正格且两端存在音符或连续 1/32 爆发时生效，杜绝孤立散红）
    if front_mid32 is not None and len(front_mid32) == t_len:
        mid_hits = [
            t for t in range(0, t_len - 3, 3)
            if float(front_mid32[t]) >= mid32_th
            and ((t in active_steps) or ((t + 3) in active_steps) or (t + 3 < t_len and float(front_mid32[t + 3]) >= mid32_th))
        ]
        # 过滤仅 1 颗且两边都没红键的孤立点
        mid_set = set(mid_hits)
        added_32 = 0
        for t in mid_hits:
            has_adj_mid = ((t - 3) in mid_set) or ((t + 3) in mid_set)
            if not has_adj_mid and float(front_mid32[t]) < min(0.75, mid32_th + 0.16):
                continue
            b32 = round((t + 1.5) / float(grid_div), 6)
            if start_bar_filter is not None and b32 < start_bar_filter - 1e-6:
                continue
            if end_bar_filter is not None and b32 >= end_bar_filter - 1e-6:
                continue
            s32 = b32 * sec_per_bar + offset_sec
            skeleton.append({
                "step": t + 1,
                "type_id": 1,
                "type": "CHAIN",
                "start_bar": b32,
                "end_bar": b32,
                "start_sec": s32,
                "end_sec": s32,
                "chord_size": 1,
                "chord_idx": 0,
            })
            added_32 += 1
        if added_32 > 0:
            skeleton.sort(key=lambda e: (e["start_bar"], e["chord_idx"]))

    return skeleton


def write_dynode_json(
    out_path: Path,
    title: str,
    bpm: float,
    offset_sec: float,
    left_region: str,
    right_region: str,
    difficulty: float,
    face_events: Dict[str, List[Dict]],
    bar_index_base: int = 1,
    start_bar_0: Optional[float] = None,
    end_bar_0: Optional[float] = None,
) -> int:
    """导出 DyNode 原生数据结构 JSON（1-based/0-based 小节、毫秒偏移、中心点坐标、Hold 头部+时长）。"""
    bar_per_min = float(bpm) / 4.0
    sec_per_bar = 60.0 / bar_per_min
    bar_shift = float(bar_index_base)

    faces_out: Dict[str, List[Dict]] = {"front": [], "left": [], "right": []}
    flat_notes: List[Dict] = []

    for face in ("front", "left", "right"):
        for ev in face_events.get(face, []):
            ntype = str(ev["type"]).upper()
            t0_bar = float(ev["time"])
            t1_bar = float(ev.get("end_time", t0_bar)) if ntype == "HOLD" else t0_bar
            dur_bar = max(0.0, t1_bar - t0_bar)
            left_pos = float(ev["pos"])
            wid = float(ev["wid"])
            center_pos = left_pos + 0.5 * wid
            vis_wid = wid if face == "front" else wid * 0.5

            time_ms = (t0_bar * sec_per_bar + float(offset_sec)) * 1000.0
            dur_ms = dur_bar * sec_per_bar * 1000.0

            rec = {
                "face": face,
                "type": ntype,
                "bar": round(t0_bar + bar_shift, 6),
                "end_bar": round(t1_bar + bar_shift, 6),
                "duration_bar": round(dur_bar, 6),
                "time_ms": round(time_ms, 2),
                "duration_ms": round(dur_ms, 2),
                "pos": round(center_pos, 4),
                "center_pos": round(center_pos, 4),
                "left_pos": round(left_pos, 4),
                "width": round(wid, 4),
                "visual_width": round(vis_wid, 4),
            }
            faces_out[face].append(rec)
            flat_notes.append(rec)

    face_order = {"front": 0, "left": 1, "right": 2}
    flat_notes.sort(key=lambda n: (n["bar"], face_order[n["face"]], n["center_pos"]))

    payload = {
        "schema_version": "dynaria-dynode-v1",
        "bar_index_base": int(bar_index_base),
        "position_mode": "center",
        "meta": {
            "title": title,
            "bpm": round(float(bpm), 4),
            "bar_per_min": round(bar_per_min, 4),
            "offset_ms": round(float(offset_sec) * 1000.0, 2),
            "offset_sec": round(float(offset_sec), 6),
            "left_region": left_region,
            "right_region": right_region,
            "difficulty": round(float(difficulty), 2),
            "start_bar": (round(start_bar_0 + bar_shift, 6) if start_bar_0 is not None else None),
            "end_bar": (round(end_bar_0 + bar_shift, 6) if end_bar_0 is not None else None),
            "total_notes": len(flat_notes),
            "front_notes": len(faces_out["front"]),
            "left_notes": len(faces_out["left"]),
            "right_notes": len(faces_out["right"]),
        },
        "notes": flat_notes,
        "faces": faces_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(flat_notes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V1.2 两阶段三面统一谱面生成器（支持 DyNode 工具化原生兼容接口）")
    parser.add_argument("--input", type=Path, required=True, help="输入音频 (.mp3/.wav/.ogg/.flac) 或 .zip")
    parser.add_argument("--output", type=Path, default=None, help="输出标准 Dynamix CMap .xml 路径（与 --output-json 至少提供一个）")
    parser.add_argument("--output-json", type=Path, default=None, help="可选：额外导出 DyNode 原生格式 JSON（中心坐标 / 毫秒偏移 / Hold 头部+时长 / 可选 1-based 小节）")
    parser.add_argument("--title", type=str, default="", help="XML 曲目名 m_path（默认取 stem-cache-id 或文件名）")
    parser.add_argument("--stem-cache-id", type=str, default="", help="复用 data/separated/<id> 缓存目录名")
    parser.add_argument("--bpm", type=float, default=0.0, help="曲目 BPM（<=0 自动检测）")
    parser.add_argument("--offset", type=float, default=None, help="首拍偏移秒数（默认自动对齐；若同时提供 --offset-ms 则以 --offset-ms 为准）")
    parser.add_argument("--offset-ms", type=float, default=None, help="首拍偏移毫秒数（DyNode 兼容单位，如 44 或 -135）")
    parser.add_argument("--bar-index-base", type=int, default=0, choices=[0, 1], help="小节编号基准：0=标准XML从0起（默认），1=DyNode从1起（第一小节=1）")
    parser.add_argument("--dynode-compat", action="store_true", help="一键开启 DyNode 兼容模式（等价于 --bar-index-base 1，JSON 输出采用 1-based 小节、中心坐标与 Hold 时长）")
    parser.add_argument("--difficulty", type=float, default=14.5, help="目标 Reb 定数（如 12.0 / 14.5 / 15.1）")
    parser.add_argument("--density", type=float, default=0.0, help="目标正面 NPS（<=0 自动查表）")
    parser.add_argument("--style", type=str, default="DEFAULT", help="流派原型（DEFAULT/ARCH_BASS_MIXER/ARCH_SHORT_HOLD_GROOVE/ARCH_TECH_COORD/ARCH_STREAM_KB/ARCH_MELODIC_PAD 或谱师名）")
    parser.add_argument("--pattern", type=str, default="DEFAULT", help="阶段二强制全局键型（默认 DEFAULT 自动逐乐句规划）")
    parser.add_argument("--left-region", type=str, default="PAD", choices=["PAD", "MIXER", "MULTI", "NONE"])
    parser.add_argument("--right-region", type=str, default="PAD", choices=["PAD", "MIXER", "MULTI", "NONE"])
    parser.add_argument("--side-density", type=float, default=0.88, help="侧面密度倍率")
    parser.add_argument("--max-chord", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--max-fingers", type=int, default=4, help="三面最大并发指力（Lv<11 强制 2）")
    parser.add_argument("--threshold", type=float, default=0.0, help="手动正面阈值（<=0 启用全定数自适应二分校准）")
    parser.add_argument("--chord-bias", type=float, default=-0.15)
    parser.add_argument("--triple-bias", type=float, default=-0.08)
    parser.add_argument("--hold-boost", type=float, default=1.35)
    parser.add_argument("--chain-scale", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.82)
    parser.add_argument("--cfg-scale", type=float, default=1.25)
    parser.add_argument("--enable-midi", action="store_true", help="启用 ONNX Basic Pitch MIDI 音高引导与三连音校验")
    parser.add_argument("--dynamic-weights", type=str, default="none", choices=["none", "auto-lead"])
    parser.add_argument("--gain-schedule", type=str, default="")
    parser.add_argument("--start-bar", type=float, default=None)
    parser.add_argument("--end-bar", type=float, default=None)
    parser.add_argument("--unified-ckpt", type=Path, default=None, help="阶段一权重（默认>=13.5自动路由GIGA14-15专精版，否则用通用V1.1）")
    parser.add_argument("--layout-ckpt", type=Path, default=ROOT_DIR / "models" / "v11_layout_best.pt")
    parser.add_argument("--critic-ckpt", type=Path, default=ROOT_DIR / "models" / "v11_hitsound_critic.pt", help="虚拟打击音效听审模型权重")
    parser.add_argument("--disable-critic", action="store_true", help="关闭虚拟打击音效听审后处理")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output is None and args.output_json is None:
        parser.error("必须至少指定 --output（.xml）或 --output-json（DyNode JSON）之一。")

    # DyNode 兼容参数归一化（不破坏标准 CMap XML 0-based 规范）
    bar_index_base = 1 if args.dynode_compat else int(args.bar_index_base)
    if args.offset_ms is not None:
        args.offset = float(args.offset_ms) / 1000.0
    if bar_index_base == 1:
        if args.start_bar is not None:
            args.start_bar = float(args.start_bar) - 1.0
        if args.end_bar is not None:
            args.end_bar = float(args.end_bar) - 1.0
        if args.start_bar is not None or args.end_bar is not None:
            print(
                f"[DyNode 1-based 小节换算] 输入小节 [{(args.start_bar + 1.0) if args.start_bar is not None else '-'}, "
                f"{(args.end_bar + 1.0) if args.end_bar is not None else '-'}] -> 内部 0-based [{args.start_bar}, {args.end_bar}]"
            )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_dir = ROOT_DIR / "models"
    if args.unified_ckpt is None:
        want_name = "v11_unified_giga1415.pt" if args.difficulty >= 13.5 else "v11_unified_best.pt"
        uni_ckpt_path = ensure_dynaria_weight(want_name, models_dir, required=True)
    else:
        uni_ckpt_path = args.unified_ckpt
    print(f"[V1.1 权重路由] 阶段一={uni_ckpt_path.name}")
    uni_ckpt = torch.load(uni_ckpt_path, map_location="cpu", weights_only=False)
    if args.layout_ckpt.exists():
        lay_ckpt_path = args.layout_ckpt
    else:
        lay_ckpt_path = ensure_dynaria_weight("v11_layout_best.pt", models_dir, required=True)
    lay_ckpt = torch.load(lay_ckpt_path, map_location="cpu", weights_only=False)

    uni_model = UnifiedOnsetV11(**uni_ckpt["model_cfg"]).to(device)
    uni_model.load_state_dict(uni_ckpt["model_state"])
    lay_model = FrontLayoutTransformer(**lay_ckpt["model_cfg"]).to(device)
    lay_model.load_state_dict(lay_ckpt["model_state"])

    critic_model = None
    critic_del_th, critic_snap_th = 0.80, 0.72
    if not args.disable_critic:
        c_path = args.critic_ckpt if args.critic_ckpt.exists() else ensure_dynaria_weight("v11_hitsound_critic.pt", models_dir, required=False)
        if c_path.exists():
            c_ck = torch.load(c_path, map_location="cpu", weights_only=False)
            critic_model = HitsoundCritic(**c_ck["model_cfg"]).to(device).eval()
            critic_model.load_state_dict(c_ck["model_state"])
            critic_del_th = float(c_ck.get("default_delete_th", 0.80))
            critic_snap_th = float(c_ck.get("default_snap_th", 0.72))
            print(f"[虚拟打击音效听审] 已加载 {c_path.name} (去鬼阈值={critic_del_th:.2f} | 吸附阈值={critic_snap_th:.2f})")

    style_map = uni_ckpt.get("style_map", {"DEFAULT": 0})
    pattern_map = lay_ckpt.get("pattern_map", {"DEFAULT": 0})
    # 自动根据左右板型选择合适默认原型（如含 MIXER 则自动启用 ARCH_BASS_MIXER）
    if args.style == "DEFAULT" and ("MIXER" in (args.left_region, args.right_region)) and "ARCH_BASS_MIXER" in style_map:
        style_id = style_map["ARCH_BASS_MIXER"]
        eff_style_name = "ARCH_BASS_MIXER(auto)"
    else:
        style_id = style_map.get(args.style, 0)
        eff_style_name = args.style
    pattern_id = pattern_map.get(args.pattern, 0)

    grid_div = int(uni_ckpt["model_cfg"]["grid_div"])
    song_id = args.stem_cache_id.strip() if args.stem_cache_id.strip() else args.input.stem
    xml_title = args.title.strip() if args.title.strip() else song_id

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
            bpm = estimate_accurate_bpm(str(audio_path))
            print(f"[高精度自动检测] BPM = {bpm:.2f}")

        stem_dir = sep_dir / song_id
        if all((stem_dir / f"{s}.wav").exists() for s in STEMS):
            stem_paths = {s: stem_dir / f"{s}.wav" for s in STEMS}
        else:
            from demucs.api import Separator
            sep = Separator(model="htdemucs", device=str(device), progress=False)
            stem_paths = separate_stems(audio_path, Path(td) / "stems", sep)

        offset_sec = estimate_inference_offset_sec(stem_paths, bpm) if args.offset is None else float(args.offset)
        # 训练期 preprocess_v11.py 通过 fine_offset_sec 将四轨起音峰值精确锁在格点 step 0；
        # 推理期即使用户手动传了 XML --offset（如 MP3 无填充偏移 +44ms），也自动在 ±35ms 内为 Demucs 特征网格对齐真实瞬态峰，
        # 彻底杜绝 MP3 编码填充导致特征晚 1/48 格（dr_pk_mod12=1）而引发的漏采与伪三连音！
        sec_per_bar = 60.0 / (bpm / 4.0)
        if args.offset is not None:
            auto_demucs_off = estimate_inference_offset_sec(stem_paths, bpm)
            beat_sec = sec_per_bar / 4.0
            delta = ((auto_demucs_off - offset_sec + 0.5 * beat_sec) % beat_sec) - 0.5 * beat_sec
            feat_offset_sec = offset_sec + delta if abs(delta) <= 0.038 else offset_sec
        else:
            feat_offset_sec = offset_sec
        print(
            f"[V1.1 相位对齐] BPM={bpm:.2f} | XML Offset={offset_sec*1000:+.1f}ms | "
            f"Demucs特征对齐={feat_offset_sec*1000:+.1f}ms (Δ={(feat_offset_sec-offset_sec)*1000:+.1f}ms)"
        )

        max_bar = int(np.ceil((duration - feat_offset_sec) / sec_per_bar))
        num_steps = max_bar * grid_div
        grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + feat_offset_sec
        grid_times = np.clip(grid_times, 0.0, max(0.0, duration - 0.02))

        stem_feats_raw = extract_4stems_v11_from_paths(stem_paths, grid_times)  # [T, 4, 81]
        use_dynamic = (args.dynamic_weights != "none") or bool(args.gain_schedule.strip())
        if use_dynamic:
            gain_curve, _ = build_dynamic_gain_curve(
                stem_feats_raw[:, :, :78], grid_div=grid_div, base_gains=[1.0, 1.0, 1.0, 1.0],
                mode=args.dynamic_weights, schedule_spec=args.gain_schedule,
            )
            stem_feats = apply_dynamic_stem_gains(stem_feats_raw[:, :, :78], gain_curve)
            stem_feats = np.concatenate([stem_feats, stem_feats_raw[:, :, 78:81]], axis=-1)
        else:
            stem_feats = stem_feats_raw

        mert_path = mert_dir / f"{song_id}.npz"
        if mert_path.exists():
            mert_feats = align_mert_to_grid(mert_path, grid_times)
        else:
            mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(device)
            mert_seq, mert_dur = extract_mert_overlap(audio_path, mert_model, device)
            tmp_mert = Path(td) / "mert_tmp.npz"
            np.savez_compressed(tmp_mert, mert=mert_seq, duration_sec=np.float32(mert_dur), fps=np.float32(len(mert_seq) / max(mert_dur, 1e-4)))
            mert_feats = align_mert_to_grid(tmp_mert, grid_times)
            del mert_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        macro_feats = compute_macro_features(stem_feats, grid_div=grid_div, macro_dim=28, stem_focus=None)
        # 用 Demucs 四轨合成波形计算起音包络，与 stem_feats / feat_offset_sec 保持 0.0ms 同源时钟
        stem_mix_wav = load_mix_from_stems(Path(stem_paths["drums"]).parent, stem_gains=[1.0, 1.0, 1.0, 1.0])
        onset_curve = compute_waveform_onset_curve(stem_mix_wav, sr=24000)

        midi_ctx = None
        if args.enable_midi:
            midi_cache = (ROOT_DIR / "data" / "midi" / f"{song_id}.npz") if args.stem_cache_id.strip() else None
            midi_bundle = extract_song_midi_bundle(stem_paths, cache_npz_path=midi_cache, bpm=bpm)
            midi_ctx = build_midi_grid_context(midi_bundle, num_steps=num_steps, bpm=bpm, offset_sec=feat_offset_sec, grid_div=grid_div)
            print(f"[MIDI 侧] Other={midi_ctx['other_count']} | Bass={midi_ctx['bass_count']} | Vocals={midi_ctx.get('vocals_count', 0)} | 真三连音小节={len(midi_ctx.get('triplet_bars', []))}")

        # 准备虚拟 1.5x BPM 三连音双通道（当 MIDI 检出真三连音小节时）
        virtual_trip_pack = None
        if midi_ctx is not None and len(midi_ctx.get("triplet_bars", [])) >= 2:
            raw_tbars = sorted(int(b) for b in midi_ctx["triplet_bars"])
            d_rms_bar = np.array([float(stem_feats_raw[b * grid_div : min(num_steps, (b + 1) * grid_div), 0, 65].mean()) for b in range(max_bar)])
            o_rms_bar = np.array([float(stem_feats_raw[b * grid_div : min(num_steps, (b + 1) * grid_div), 3, 65].mean()) for b in range(max_bar)])
            d_p90 = max(float(np.percentile(d_rms_bar, 90)), 1e-4)
            pure_tbars = [b for b in raw_tbars if 0 <= b < max_bar and not (d_rms_bar[b] >= 0.62 * d_p90 and d_rms_bar[b] > 0.70 * o_rms_bar[b])]
            if len(pure_tbars) >= 2:
                v_sec_per_bar = sec_per_bar * (2.0 / 3.0)
                v_b1 = min(int(np.ceil(max_bar * 1.5)), int(np.ceil((pure_tbars[-1] + 1) * 1.5)) + 6)
                v_nsteps = max(grid_div, v_b1 * grid_div)
                v_times = np.clip((np.arange(v_nsteps, dtype=np.float32) / float(grid_div)) * v_sec_per_bar + feat_offset_sec, 0.0, max(0.0, duration - 0.02))
                v_stems = extract_4stems_v11_from_paths(stem_paths, v_times)
                v_mert = align_mert_to_grid(mert_path if mert_path.exists() else tmp_mert, v_times)
                v_macro = compute_macro_features(v_stems, grid_div=grid_div, macro_dim=28)
                v_macro[:, 0] = np.clip(v_times / max(duration, 1.0), 0.0, 1.0).astype(np.float32)
                virtual_trip_pack = {"pure_tbars": pure_tbars, "v_stems": v_stems, "v_mert": v_mert, "v_macro": v_macro}

    # 计算 5 维标量条件（严格对齐训练口径）
    effective_max_chord = 2 if args.difficulty < 11.0 else args.max_chord
    effective_max_fingers = 2 if args.difficulty < 11.0 else max(effective_max_chord, args.max_fingers)
    two_finger_mode = effective_max_fingers <= 2

    diff_norm = min(max(args.difficulty / 15.0, 0.1), 1.3)
    est_nps = args.density if args.density > 0 else estimate_calibrated_nps(args.difficulty)
    chord_expand = float(np.clip(1.03 + max(0.0, args.difficulty - 10.0) * 0.03, 1.03, 1.20))
    target_frame_nps = est_nps / chord_expand
    front_dens_norm = min(target_frame_nps / 12.0, 1.5)
    base_side_nps = np.clip((args.difficulty - 5.0) * 0.30, 0.4, 3.6) * float(args.side_density)
    side_dens_norm = min(float(base_side_nps) / 6.0, 1.5)
    log_bpm_norm = float(np.clip(math.log(max(bpm, 60.0) / 160.0), -1.2, 1.2))
    max_fingers_norm = (min(4, max(2, effective_max_fingers)) - 2.0) / 2.0
    scalars_5 = [diff_norm, front_dens_norm, side_dens_norm, log_bpm_norm, max_fingers_norm]

    l_reg = parse_region_id(args.left_region)
    r_reg = parse_region_id(args.right_region)

    preds = run_stage1_unified_v11(
        uni_model, stem_feats, mert_feats, macro_feats, grid_div,
        scalars_5, l_reg, r_reg, style_id, device,
        cfg_scale=args.cfg_scale,
    )

    # 虚拟 1.5x BPM 三连音通道（由 MIDI + MeterHead 联合单拍级门控）
    pure_trip_step_mask = None
    if virtual_trip_pack is not None:
        v_scal = list(scalars_5)
        v_scal[3] = float(np.clip(math.log(max(bpm * 1.5, 60.0) / 160.0), -1.2, 1.2))
        v_preds = run_stage1_unified_v11(
            uni_model, virtual_trip_pack["v_stems"], virtual_trip_pack["v_mert"], virtual_trip_pack["v_macro"],
            grid_div, v_scal, l_reg, r_reg, style_id, device, cfg_scale=args.cfg_scale, triplet_prior_corr=0.0,
        )
        v_ft = v_preds["front_type"]
        v_fh = v_preds["front_hold"]
        v_fc = v_preds["front_chord"]
        v_len = v_ft.shape[0]
        pure_trip_step_mask = np.zeros(num_steps, dtype=bool)
        patched_beats = 0
        for tb in virtual_trip_pack["pure_tbars"]:
            s0 = tb * grid_div
            s1 = min(num_steps, (tb + 1) * grid_div)
            if s1 - s0 < grid_div:
                continue
            # 拍级（12格）门控：只要 MeterHead 不强烈判纯直拍（P_ternary >= 0.25）即精准切换三连音
            for q in range(4):
                qs = s0 + q * 12
                qe = qs + 12
                # 拍级（12格）门控：仅在主通道 MeterHead 极强烈判直拍（<0.10）且正面已排满 4 颗直拍时跳过，其余精准接管 1/12 三连音
                if float(preds["meter_prob"][qs:qe, 1].mean()) < 0.10 and float(preds["front_type"][qs:qe, 1:].sum()) > 2.4:
                    continue
                pure_trip_step_mask[qs:qe] = True
                preds["front_type"][qs:qe] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                for k3 in range(3):
                    k12 = q * 3 + k3
                    st_orig = s0 + k12 * 4
                    st_v = int(round((tb * 12 + k12) * 6))
                    if 0 <= st_v < v_len:
                        lo_v, hi_v = max(0, st_v - 1), min(v_len, st_v + 2)
                        best_i = lo_v + int(np.argmax(1.0 - v_ft[lo_v:hi_v, 0]))
                        tp_sel = v_ft[best_i].copy()
                        p_sel = 1.0 - float(tp_sel[0])
                        if args.difficulty >= 13.5 and 0.24 <= p_sel < 0.44:
                            scale_up = 0.44 / max(p_sel, 1e-4)
                            tp_sel[1:] *= scale_up
                            tp_sel[0] = max(0.0, 1.0 - float(tp_sel[1:].sum()))
                            tp_sel /= max(float(tp_sel.sum()), 1e-6)
                        preds["front_type"][st_orig] = tp_sel
                        preds["front_hold"][st_orig] = v_fh[best_i]
                        preds["front_chord"][st_orig] = v_fc[best_i]
                patched_beats += 1
        print(f"[虚拟1.5x三连音通道] 拍级联合门控接管 {patched_beats} 拍")

    # 1. 全定数自适应正面阈值（用户未手动传 --threshold 时，用 10 步二分搜索对齐目标出键帧密）
    p_any_cal = 1.0 - preds["front_type"][:, 0]
    rms_all = stem_feats_raw[:len(p_any_cal), :, 65].mean(axis=1)
    rms_p90 = max(float(np.percentile(rms_all, 90)), 1e-4)
    active_dur = max(4.0, (int((rms_all >= 0.12 * rms_p90).sum()) / float(grid_div)) * sec_per_bar)

    if args.threshold > 0:
        th_f = float(args.threshold)
    elif args.difficulty >= 14.2:
        # GIGA 14.2+ 保持高召回采音（避免被均值 NPS 表过度掐断 210+ BPM 高能 Drop 旋律）
        th_f = round(max(0.32, float(uni_ckpt.get("best_th_front", 0.50)) - 0.14), 3)
        print(f"[GIGA 正面阈值] Lv.{args.difficulty:g} -> 阈值={th_f:.3f}")
    else:
        is_pk = np.zeros_like(p_any_cal, dtype=bool)
        if len(p_any_cal) >= 3:
            is_pk[1:-1] = (p_any_cal[1:-1] >= p_any_cal[:-2] - 1e-6) & (p_any_cal[1:-1] >= p_any_cal[2:] - 1e-6)
        goal_frames = target_frame_nps * active_dur * 1.06
        pk_vals = p_any_cal[is_pk]
        lo_t, hi_t = 0.34, 0.76
        for _ in range(10):
            mid = 0.5 * (lo_t + hi_t)
            if int((pk_vals >= mid).sum()) > goal_frames:
                lo_t = mid
            else:
                hi_t = mid
        th_f = round(0.5 * (lo_t + hi_t), 3)
        print(f"[自适应正面阈值] Lv.{args.difficulty:g} 目标帧密={target_frame_nps:.2f}/s (有声={active_dur:.1f}s) -> 阈值={th_f:.3f}")

    eff_chain_scale = args.chain_scale if args.chain_scale != 1.0 else (0.58 if args.difficulty < 13.5 else 0.78)

    # 1. 解码正面骨架（全程与 Demucs 同源 feat_offset_sec 对齐，导出 XML 时用 offset_sec）
    # 折衷防误采策略：仅对「模型已过线 + p_union>=0.45 + MIDI 旋律印证」的连奏 Lead 拍点免于振幅弱门控误杀；
    # 对奇 1/16 临界 Lead（0.24 <= p_front < th_f），须满足四重严苛锁（p_union>=0.36 + MIDI + nov2>=0.50 + mixOn>=0.85）才补回
    front_type_use = preds["front_type"].copy()
    # 正侧概率夹缝兜底（Union-Onset 保护）：防止 1/8 强拍在正/侧分流时两头均差一点过线而导致整小节发空
    rescued_crack = 0
    if args.left_region != "NONE" or args.right_region != "NONE":
        p_fr_c = 1.0 - front_type_use[:, 0]
        p_un_c = preds["union_onset"]
        p_l_c = 1.0 - preds["left_type"][:, 0]
        p_r_c = 1.0 - preds["right_type"][:, 0]
        u_gate = max(0.54, th_f + 0.16)
        f_floor = max(0.24, th_f - 0.10)
        for t in range(0, num_steps, 6):
            if p_fr_c[t] >= th_f or p_fr_c[t] < f_floor:
                continue
            if float(p_un_c[t]) < u_gate:
                continue
            lo_s, hi_s = max(0, t - 1), min(num_steps, t + 2)
            if float(p_l_c[lo_s:hi_s].max()) >= 0.45 or float(p_r_c[lo_s:hi_s].max()) >= 0.45:
                continue
            target_p = min(0.88, th_f + 0.025)
            sub = front_type_use[t, 1:4].copy()
            ss = float(sub.sum())
            if ss <= 1e-6:
                sub = np.array([1.0, 0.0, 0.0], dtype=np.float32); ss = 1.0
            front_type_use[t, 0] = 1.0 - target_p
            front_type_use[t, 1:4] = sub * (target_p / ss)
            rescued_crack += 1
        if rescued_crack > 0:
            print(f"[正侧夹缝并集兜底] 抢救两头落空 1/8 强拍 {rescued_crack} 拍")

    rescued_odd16 = 0
    if args.difficulty >= 13.5 and midi_ctx is not None:
        o_midi_set = set(midi_ctx["other_onset_steps"])
        p_fr_raw = 1.0 - front_type_use[:, 0]
        p_un_raw = preds["union_onset"]
        nov2_arr = macro_feats[:, 19]
        ot_on_arr = stem_feats_raw[:, 3, 64]
        for t in range(3, num_steps - 3, 6):
            # 仅奇 1/16 (step % 6 == 3)
            if p_fr_raw[t] >= th_f or p_fr_raw[t] < max(0.24, th_f - 0.08):
                continue
            if float(p_un_raw[t]) < max(0.36, th_f + 0.03):
                continue
            if float(nov2_arr[t]) < 0.50 or float(ot_on_arr[t]) < 0.40:
                continue
            if not any((t + d) in o_midi_set for d in (-1, 0, 1)):
                continue
            # 局部极大值且不与紧邻格冲突
            if p_fr_raw[t] < max(p_fr_raw[t - 1], p_fr_raw[t + 1]) - 1e-5:
                continue
            target_p = min(0.90, th_f + 0.03)
            sub = front_type_use[t, 1:4].copy()
            sub[2] *= 0.4
            ss = float(sub.sum())
            if ss <= 1e-6:
                sub = np.array([1.0, 0.0, 0.0], dtype=np.float32); ss = 1.0
            front_type_use[t, 0] = 1.0 - target_p
            front_type_use[t, 1:4] = sub * (target_p / ss)
            rescued_odd16 += 1
        if rescued_odd16 > 0:
            print(f"[四重锁奇1/16 Lead补回] 仅严格四证合一补回 {rescued_odd16} 拍")

    skeleton = decode_v11_front_skeleton(
        front_type_use, preds["front_twh"], preds["front_hold"], preds["front_chord"],
        bpm, feat_offset_sec, grid_div,
        threshold=th_f, chord_bias=args.chord_bias, triple_bias=args.triple_bias,
        hold_boost=args.hold_boost, chain_scale=eff_chain_scale,
        max_chord=effective_max_chord,
        front_mid32=(preds["front_mid32"] if uni_model.enable_mid32_head else None),
        start_bar_filter=args.start_bar, end_bar_filter=args.end_bar,
    )
    midi_protected_steps: set[int] = set()
    if midi_ctx is not None:
        skeleton, m_stats = apply_midi_skeleton_refinement(
            skeleton, front_type_use, stem_feats_raw, midi_ctx, bpm, feat_offset_sec,
            grid_div=grid_div, recover_triplets=False,
            start_bar_filter=args.start_bar, end_bar_filter=args.end_bar,
        )
        if pure_trip_step_mask is not None:
            trip_idx = np.where(pure_trip_step_mask & ((np.arange(num_steps) % 4) == 0))[0]
            midi_protected_steps |= set(int(x) for x in trip_idx)
        # 保护「模型已过线 + p_union>=0.45 + 真实音高切换(nov2>=0.30) + MIDI 旋律印证」的连奏 Lead 音符，
        # 既防止纯振幅弱门控误杀连奏 Lead，又过滤掉无音高变化的混响尾音（防误采）
        o_midi_set = set(midi_ctx["other_onset_steps"])
        v_midi_set = set(midi_ctx.get("vocals_onset_steps", set()))
        p_un_raw = preds["union_onset"]
        nov2_arr = macro_feats[:, 19]
        v_share_arr = stem_feats_raw[:, 2, 78] if stem_feats_raw.shape[-1] >= 79 else np.zeros(num_steps, dtype=np.float32)
        for ev in skeleton:
            st = int(ev["step"])
            if 0 <= st < num_steps and float(p_un_raw[st]) >= 0.45:
                is_other_lead = float(nov2_arr[st]) >= 0.30 and any((st + d) in o_midi_set for d in (-1, 0, 1))
                is_vocal_syll = float(v_share_arr[st]) >= 0.22 and any((st + d) in v_midi_set for d in (-1, 0, 1))
                if is_other_lead or is_vocal_syll:
                    midi_protected_steps.add(st)

    skeleton, ref_stats = refine_v05_skeleton(
        skeleton, front_type_use, stem_feats[:, :, :78], bpm, feat_offset_sec, grid_div,
        onset_curve=onset_curve, interp_chain=(args.difficulty >= 13.5),
        midi_protected_steps=(midi_protected_steps if midi_protected_steps else None),
        start_bar_filter=args.start_bar, end_bar_filter=args.end_bar,
    )
    buildup_bars = detect_buildup_bars(stem_feats_raw, grid_div=grid_div)
    skeleton, _ = diversify_phrase_chords(skeleton, bpm, feat_offset_sec, buildup_bars=buildup_bars)
    if critic_model is not None:
        skeleton, cr_stats = apply_hitsound_critic_to_skeleton(
            skeleton,
            critic_model,
            stem_feats_raw,
            front_type_use,
            bpm=bpm,
            offset_sec=feat_offset_sec,
            difficulty=args.difficulty,
            grid_div=grid_div,
            device=device,
            delete_th=max(critic_del_th, 0.84),
            snap_th=max(critic_snap_th, 0.78),
            miss_th=0.86,
            stage1_th=th_f,
            midi_protected_steps=(midi_protected_steps if midi_protected_steps else None),
            skip_miss_mask=pure_trip_step_mask,
            start_bar_filter=args.start_bar,
            end_bar_filter=args.end_bar,
        )
        print(
            f"[虚拟打击音效听审] 审校={int(cr_stats['evaluated_beats'])}拍 | 剪除鬼键={int(cr_stats['deleted_ghosts'])} | "
            f"错格吸附(左-1/右+1)={int(cr_stats['snapped_left'])}/{int(cr_stats['snapped_right'])} | "
            f"双证补漏={int(cr_stats['rescued_misses'])} | 平均对齐度={cr_stats['mean_keep_prob']*100:.1f}%"
        )
    skeleton, _ = enforce_two_finger_solvability(
        skeleton,
        bpm,
        feat_offset_sec,
        max_fingers=effective_max_fingers,
        max_front_fingers_during_hold=(2 if args.difficulty < 14.0 else 3),
    )

    # 2. 自适应校准左右侧板阈值（避免端到端 th=0.30 过度召回导致侧面塞爆）
    #    目标总侧板密度: PAD/PAD 约 0.5~1.6 NPS（按定数平滑递增），含 MIXER 约 1.0~2.6 NPS
    def _calibrate_side_th(prob_list: List[np.ndarray], goal_cnt: float, is_mixer_side: bool, lo_b: float, hi_b: float) -> float:
        vals_all = []
        for pa in prob_list:
            if is_mixer_side:
                # MIXER 允许 1/16 正格连扫
                vals_all.append(pa[::3])
            else:
                pk = np.zeros_like(pa, dtype=bool)
                if len(pa) >= 3:
                    pk[1:-1] = (pa[1:-1] >= pa[:-2] - 1e-6) & (pa[1:-1] >= pa[2:] - 1e-6)
                vals_all.append(pa[pk])
        if not vals_all:
            return 0.45
        arr = np.concatenate(vals_all)
        lo_s, hi_s = lo_b, hi_b
        for _ in range(10):
            mid = 0.5 * (lo_s + hi_s)
            if int((arr >= mid).sum()) > goal_cnt:
                lo_s = mid
            else:
                hi_s = mid
        return round(0.5 * (lo_s + hi_s), 3)

    p_l_any = 1.0 - preds["left_type"][:, 0]
    p_r_any = 1.0 - preds["right_type"][:, 0]
    pad_probs = ([p_l_any] if args.left_region in ("PAD", "MULTI") else []) + ([p_r_any] if args.right_region in ("PAD", "MULTI") else [])
    mix_probs = ([p_l_any] if args.left_region == "MIXER" else []) + ([p_r_any] if args.right_region == "MIXER" else [])

    # 单侧 PAD 目标密度（V1.2 对齐真实人工统计口径，根治 MIXER+PAD 下 PAD 发空）：
    # - MIXER+PAD 中真实单侧 PAD 中位数 0.79~1.15 NPS（Lv.13≈0.76, Lv.14.5≈0.98）
    # - PAD+PAD 中单侧 PAD 保持均衡舒适区间（Lv.13≈0.62, Lv.14.5≈0.78）
    is_mix_plus_pad = (len(pad_probs) == 1) and (len(mix_probs) == 1)
    if is_mix_plus_pad:
        per_pad_nps = float(np.clip(0.48 + max(0.0, args.difficulty - 10.0) * 0.11, 0.45, 1.15)) * float(args.side_density)
    else:
        per_pad_nps = float(np.clip(0.36 + max(0.0, args.difficulty - 10.0) * 0.095, 0.32, 0.92)) * float(args.side_density)
    per_mix_nps = float(np.clip(0.38 + max(0.0, args.difficulty - 10.0) * 0.12, 0.35, 1.15)) * float(args.side_density)
    mix_lo = 0.36 if args.difficulty < 13.5 else 0.46
    th_pad = _calibrate_side_th(pad_probs, per_pad_nps * len(pad_probs) * active_dur * 1.18, False, 0.28, 0.84) if pad_probs else 0.45
    th_mix = _calibrate_side_th(mix_probs, per_mix_nps * len(mix_probs) * active_dur * 0.95, True, mix_lo, 0.90) if mix_probs else 0.50
    print(f"[自适应侧面阈值] th_pad={th_pad:.3f} | th_mix={th_mix:.3f}")

    pseudo_front = [
        {"type": e["type"], "time": e["start_bar"], "end_time": e["end_bar"], "pos": 2.0, "wid": 1.0}
        for e in skeleton
    ]
    side_preds_compat = {
        "l_tp": preds["left_type"], "r_tp": preds["right_type"],
        "l_hb": preds["left_hold"], "r_hb": preds["right_hold"],
        "l_sl": preds["left_slot"], "r_sl": preds["right_slot"],
        "l_wd": preds["left_width"], "r_wd": preds["right_width"],
    }
    left_events, right_events, s_stats = decode_v07_sides(
        side_preds_compat, pseudo_front, args.left_region, args.right_region,
        grid_div=grid_div, th_pad=th_pad, th_mixer=th_mix,
        side_density_scale=1.0,
        two_finger_mode=two_finger_mode,
        max_total_fingers=effective_max_fingers,
        start_bar_filter=args.start_bar, end_bar_filter=args.end_bar,
    )
    # MIXER 音高/频谱质心驱动动态大滑轨 + V1.2 人声自适应主旋律音高曲线（人声段跟唱排键）
    midi_pc = build_vocal_aware_pitch_curve(midi_ctx, stem_feats_raw)
    left_events, l_mix_stats = shape_mixer_anti_afk_trajectories(
        left_events, args.left_region, stem_feats_raw, grid_div=grid_div, midi_pitch_curve=midi_pc,
    )
    right_events, r_mix_stats = shape_mixer_anti_afk_trajectories(
        right_events, args.right_region, stem_feats_raw, grid_div=grid_div, midi_pitch_curve=midi_pc,
    )
    mix_broken = l_mix_stats["mixer_afk_runs_broken"] + r_mix_stats["mixer_afk_runs_broken"]
    mix_shaped = l_mix_stats["mixer_runs_shaped"] + r_mix_stats["mixer_runs_shaped"]
    if mix_shaped > 0:
        print(f"[MIXER 防放置动态滑轨] 塑形 {mix_shaped} 段（打破静止放置 {mix_broken} 段）")

    # 3. 阶段二感知侧板无轨排键：把精确左右侧板占手条件 side_cond 喂给 FrontLayoutV11！
    side_cond = build_side_cond_for_skeleton(
        skeleton, left_events, right_events, args.left_region, args.right_region, bpm, feat_offset_sec
    )
    is_grammar = bool(lay_ckpt.get("grammar_enabled", False))
    pattern_seq = plan_inference_grammar_sequence(
        skeleton, buildup_bars=buildup_bars, difficulty=args.difficulty, bpm=bpm,
        explicit_pattern_id=(pattern_id if args.pattern != "DEFAULT" else 0),
    ) if is_grammar else None

    front_events = run_stage2_layout(
        lay_model, skeleton, stem_feats[:, :, :78], grid_div, diff_norm, device,
        temperature=args.temperature, two_finger_mode=two_finger_mode,
        pattern_id=pattern_id,
        midi_pitch_curve=midi_pc,
        pattern_seq=pattern_seq,
        side_cond=side_cond,
    )
    # 释放正面 CHAIN「无需点击、按住即触发」特性 + 高密尾杀/单手占手期 Tap->蓝起红滑减负
    side_mix_bars = (
        ([float(e["time"]) for e in left_events] if args.left_region == "MIXER" else [])
        + ([float(e["time"]) for e in right_events] if args.right_region == "MIXER" else [])
    )
    front_events, ch_stats = enhance_chain_mechanics_and_climax_relief(
        front_events, bpm=bpm, stem_feats_raw=stem_feats_raw, grid_div=grid_div,
        difficulty=args.difficulty, side_busy_bars=side_mix_bars,
    )
    if ch_stats["climax_runs_converted"] > 0 or ch_stats["front_afk_chains_expanded"] > 0:
        print(
            f"[正面 CHAIN 机制优化] 尾杀/高密蓝起红滑={ch_stats['climax_runs_converted']}段"
            f"(转红{ch_stats['climax_taps_to_chains']}颗) | 起点顺滑衔接={ch_stats['tap_hold_chain_linked']} | "
            f"反放置展开={ch_stats['front_afk_chains_expanded']}"
        )
    front_events, _ = cleanup_chain_sandwiches(front_events, bpm, min_chain_run=3)
    front_events, hs_stats = apply_front_side_handshake(
        front_events, left_events, right_events,
        front_type_probs=preds["front_type"], grid_div=grid_div,
    )
    front_events, hold_guard_stats = guard_hold_tail_clearance(front_events)
    if hold_guard_stats.get("hold_body_overlaps_fixed", 0) > 0:
        print(f"[黄条体防碰撞终审] 自动修正黄条体碰撞={hold_guard_stats['hold_body_overlaps_fixed']}处")

    face_events_all = {"front": front_events, "left": left_events, "right": right_events}
    total_assets = 0
    if args.output is not None:
        total_assets = write_cmap_xml(
            out_path=args.output,
            title=xml_title,
            bpm=bpm,
            time_offset=offset_sec,
            left_region=args.left_region,
            right_region=args.right_region,
            face_events=face_events_all,
        )
    json_notes_cnt = 0
    if args.output_json is not None:
        json_notes_cnt = write_dynode_json(
            out_path=args.output_json,
            title=xml_title,
            bpm=bpm,
            offset_sec=offset_sec,
            left_region=args.left_region,
            right_region=args.right_region,
            difficulty=args.difficulty,
            face_events=face_events_all,
            bar_index_base=bar_index_base,
            start_bar_0=args.start_bar,
            end_bar_0=args.end_bar,
        )
    n_tap = sum(1 for e in front_events if e["type"] == "NORMAL")
    n_chain = sum(1 for e in front_events if e["type"] == "CHAIN")
    n_hold = sum(1 for e in front_events if e["type"] == "HOLD")
    out_desc = " + ".join(
        ([str(args.output)] if args.output is not None else [])
        + ([f"{args.output_json} (DyNode JSON, base={bar_index_base}, notes={json_notes_cnt})"] if args.output_json is not None else [])
    )
    print(
        f"[V1.2 三面统一生成完成] {out_desc}\n"
        f"  曲目={xml_title} | 定数={args.difficulty} | 原型={eff_style_name} | 阈值={th_f} | 侧板={args.left_region}/{args.right_region}\n"
        f"  正面={len(front_events)} (蓝={n_tap}, 红={n_chain}, 黄={n_hold}) | 左={len(left_events)} | 右={len(right_events)} | XML节点={total_assets}\n"
        f"  正侧避让={hs_stats['front_nudged_away']} | 侧面独奏接管={hs_stats['side_spotlight_handoff']} | 感知侧板模型={'V1.1' if lay_ckpt.get('side_aware') else 'V0.9'}"
    )
    est_model = ensure_dynaria_weight("reb_diff_estimator.pt", models_dir, required=False)
    if args.output is not None and est_model.exists():
        try:
            from src.difficulty_estimator import predict_xml_constant
            est = predict_xml_constant(args.output, model_path=est_model)
            top_b = " / ".join(f"{h['bar_range']}({h['nps']}NPS)" for h in est["hardest_bars"][:2])
            print(
                f"  [Reb 定数体检] 预测 Reb 定数={est['predicted_constant']:.2f} (相对目标 {est['predicted_constant']-args.difficulty:+.2f}) | "
                f"均密={est['mean_nps']} | 高潮P90={est['peak_nps_p90']} | 最难段: {top_b}"
            )
        except Exception:
            pass


if __name__ == "__main__":
    main()

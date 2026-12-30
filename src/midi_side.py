"""Dynamix MIDI 侧模块：基于 ONNX 版 Basic Pitch 的多轨扒谱、特征网格化与采音/排键增强。

核心职责：
1. 轻量化 ONNX 推理（零 TensorFlow 依赖）：对 Demucs 分离出的 other（钢琴/Lead/弦乐）与 bass 轨提取
   离散 MIDI 音符（起止时间、连续音高、力度），单曲约 2~3 秒，支持缓存 .npz 与导出 .mid。
2. 构建 [T, 16] 对齐 1/48 小节网格的 MIDI 特征张量，直接为下一代 V0.8 频谱+MIDI 双路训练做好数据底座。
3. 免重训即刻生效的四大谱面增强：
   - 真 12 分/三连音保护与漏音补采（阻止伪三连音净化误杀真实钢琴 12 分，并补回漏掉的连续 12 分跑动）
   - MIDI 反虚空采音门控（无鼓瞬态且无 MIDI 音符起音的混响/电台底噪虚空键精准剪除）
   - MIDI 真长音 Hold 对齐（按真实延音时值校准 Hold）
   - 无八度折返的连续音高轮廓曲线（喂给 Stage 2 排键模型实现自然「音高跟随」）
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


def _get_onnx_model_path() -> Path:
    """获取 basic-pitch 内置的 ICASSP 2022 ONNX 模型路径。"""
    from basic_pitch import ICASSP_2022_MODEL_PATH

    mp = Path(ICASSP_2022_MODEL_PATH)
    onnx_path = mp.parent / "nmp.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"未找到 basic-pitch ONNX 权重: {onnx_path}")
    return onnx_path


def transcribe_stem_onnx(
    wav_path: Path,
    onset_threshold: float = 0.50,
    frame_threshold: float = 0.30,
    minimum_note_length_ms: float = 55.0,
    minimum_frequency: Optional[float] = 32.7,
    maximum_frequency: Optional[float] = 3520.0,
) -> np.ndarray:
    """用 ONNX 版 Basic Pitch 将单条音轨转成 [N, 4] 数组：(start_sec, end_sec, pitch_midi, amplitude)。"""
    prev_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.ERROR)
    try:
        from basic_pitch.inference import predict

        onnx_path = _get_onnx_model_path()
        _, _, note_events = predict(
            str(wav_path),
            model_or_model_path=str(onnx_path),
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=minimum_note_length_ms,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
        )
    finally:
        logging.getLogger().setLevel(prev_level)

    if not note_events:
        return np.zeros((0, 4), dtype=np.float32)

    rows = [
        (float(ev[0]), float(ev[1]), float(ev[2]), float(ev[3]))
        for ev in note_events
        if float(ev[1]) > float(ev[0]) + 0.01
    ]
    if not rows:
        return np.zeros((0, 4), dtype=np.float32)
    arr = np.asarray(rows, dtype=np.float32)
    order = np.argsort(arr[:, 0])
    return arr[order]


def export_bundle_to_midi(
    midi_bundle: Dict[str, np.ndarray],
    out_midi_path: Path,
    bpm: float = 120.0,
) -> Path:
    """将扒出的 other (Lead/Piano) 与 bass 轨导出为标准双轨 .mid 文件，方便谱师在宿主中对照。"""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(max(40.0, bpm)))
    # Track 0: Acoustic Grand Piano / Lead (program 0)
    inst_other = pretty_midi.Instrument(program=0, name="Other_Lead_Piano")
    for s, e, p, a in midi_bundle.get("other", np.zeros((0, 4))):
        vel = int(np.clip(round(float(a) * 127.0), 20, 127))
        inst_other.notes.append(
            pretty_midi.Note(velocity=vel, pitch=int(np.clip(round(p), 21, 108)), start=float(s), end=float(e))
        )
    pm.instruments.append(inst_other)

    # Track 1: Synth Bass 1 (program 38)
    inst_bass = pretty_midi.Instrument(program=38, name="Bass")
    for s, e, p, a in midi_bundle.get("bass", np.zeros((0, 4))):
        vel = int(np.clip(round(float(a) * 127.0), 20, 127))
        inst_bass.notes.append(
            pretty_midi.Note(velocity=vel, pitch=int(np.clip(round(p), 21, 84)), start=float(s), end=float(e))
        )
    pm.instruments.append(inst_bass)

    out_midi_path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(out_midi_path))
    return out_midi_path


def extract_song_midi_bundle(
    stem_paths: Dict[str, Path],
    cache_npz_path: Optional[Path] = None,
    out_midi_path: Optional[Path] = None,
    bpm: float = 120.0,
    force_recompute: bool = False,
) -> Dict[str, np.ndarray]:
    """提取或读取缓存的歌曲三轨（other + bass + vocals）MIDI 音符包。"""
    need_vocals = ("vocals" in stem_paths) and Path(stem_paths["vocals"]).exists()
    if cache_npz_path is not None and cache_npz_path.exists() and not force_recompute:
        data = np.load(cache_npz_path)
        bundle = {
            "other": data["other"].astype(np.float32),
            "bass": data["bass"].astype(np.float32),
        }
        if "vocals" in data:
            bundle["vocals"] = data["vocals"].astype(np.float32)
        elif need_vocals:
            vocals_notes = transcribe_stem_onnx(
                stem_paths["vocals"],
                onset_threshold=0.45,
                frame_threshold=0.30,
                minimum_note_length_ms=60.0,
                minimum_frequency=80.0,
                maximum_frequency=1800.0,
            )
            bundle["vocals"] = vocals_notes
            np.savez_compressed(cache_npz_path, other=bundle["other"], bass=bundle["bass"], vocals=vocals_notes)
        else:
            bundle["vocals"] = np.zeros((0, 4), dtype=np.float32)
    else:
        other_notes = transcribe_stem_onnx(
            stem_paths["other"],
            onset_threshold=0.46,
            frame_threshold=0.28,
            minimum_note_length_ms=50.0,
            minimum_frequency=45.0,
            maximum_frequency=3520.0,
        )
        bass_notes = transcribe_stem_onnx(
            stem_paths["bass"],
            onset_threshold=0.52,
            frame_threshold=0.34,
            minimum_note_length_ms=65.0,
            minimum_frequency=30.0,
            maximum_frequency=360.0,
        )
        if need_vocals:
            vocals_notes = transcribe_stem_onnx(
                stem_paths["vocals"],
                onset_threshold=0.45,
                frame_threshold=0.30,
                minimum_note_length_ms=60.0,
                minimum_frequency=80.0,
                maximum_frequency=1800.0,
            )
        else:
            vocals_notes = np.zeros((0, 4), dtype=np.float32)
        bundle = {"other": other_notes, "bass": bass_notes, "vocals": vocals_notes}
        if cache_npz_path is not None:
            cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_npz_path, other=other_notes, bass=bass_notes, vocals=vocals_notes)

    if out_midi_path is not None:
        export_bundle_to_midi(bundle, out_midi_path, bpm=bpm)
    return bundle


def build_midi_grid_context(
    midi_bundle: Dict[str, np.ndarray],
    num_steps: int,
    bpm: float,
    offset_sec: float,
    grid_div: int = 48,
) -> Dict[str, object]:
    """将原始 MIDI 事件对齐到 1/48 小节网格，输出 [T, 16] 神经网络特征与推理精修上下文。"""
    sec_per_bar = 60.0 / (bpm / 4.0)
    feats = np.zeros((num_steps, 16), dtype=np.float32)

    def _fill_track(notes: np.ndarray, ch_off: int, poly_div: float, pitch_lo: float, pitch_span: float):
        onset_steps: Set[int] = set()
        triplet_steps: Set[int] = set()
        step_pitches: Dict[int, List[Tuple[float, float, float]]] = {}
        pitch_sum = np.zeros(num_steps, dtype=np.float32)
        pitch_w = np.zeros(num_steps, dtype=np.float32)
        min_p = np.full(num_steps, 127.0, dtype=np.float32)
        max_p = np.full(num_steps, 0.0, dtype=np.float32)

        for s_sec, e_sec, pitch, amp in notes:
            s_bar = (float(s_sec) - offset_sec) / sec_per_bar
            e_bar = (float(e_sec) - offset_sec) / sec_per_bar
            s_exact = s_bar * grid_div
            s_idx = int(round(s_exact))
            if s_idx < 0 or s_idx >= num_steps:
                continue
            e_idx = int(np.clip(round(e_bar * grid_div), s_idx, num_steps - 1))
            dur_bar = max(0.0, e_bar - s_bar)

            # 网格吸附精度检查（误差 <= 0.48 格，即约 ±11ms@210BPM）
            snap_err = abs(s_exact - s_idx)
            m48 = s_idx % grid_div
            is_trip = (snap_err <= 0.48) and (m48 % 2 == 0) and (m48 % 3 != 0)

            onset_steps.add(s_idx)
            if is_trip and amp >= 0.28:
                triplet_steps.add(s_idx)
            step_pitches.setdefault(s_idx, []).append((float(pitch), float(amp), float(dur_bar)))

            feats[s_idx, ch_off + 0] = max(feats[s_idx, ch_off + 0], float(amp))
            feats[s_idx : e_idx + 1, ch_off + 1] += 1.0
            feats[s_idx, ch_off + 4] = max(feats[s_idx, ch_off + 4], min(dur_bar / 2.0, 1.5))
            if is_trip:
                feats[s_idx, ch_off + 5] = max(feats[s_idx, ch_off + 5], float(amp))
            feats[s_idx, ch_off + 6] = max(feats[s_idx, ch_off + 6], float(amp))

            w = float(amp) * (1.0 + 0.015 * float(pitch))
            pitch_sum[s_idx : e_idx + 1] += float(pitch) * w
            pitch_w[s_idx : e_idx + 1] += w
            min_p[s_idx : e_idx + 1] = np.minimum(min_p[s_idx : e_idx + 1], float(pitch))
            max_p[s_idx : e_idx + 1] = np.maximum(max_p[s_idx : e_idx + 1], float(pitch))

        # 归一化复调数、连续主旋律音高（无八度折返）与音高差分
        feats[:, ch_off + 1] = np.clip(feats[:, ch_off + 1] / poly_div, 0.0, 2.0)
        p_norm = np.full(num_steps, 0.5, dtype=np.float32)
        last_p = 0.5
        for t in range(num_steps):
            if pitch_w[t] > 1e-6:
                raw_p = pitch_sum[t] / pitch_w[t]
                last_p = float(np.clip((raw_p - pitch_lo) / pitch_span, 0.0, 1.0))
            p_norm[t] = last_p
        feats[:, ch_off + 2] = p_norm
        dp = np.zeros(num_steps, dtype=np.float32)
        prev_op = p_norm[0]
        for t in range(num_steps):
            if feats[t, ch_off + 0] > 0.0:
                dp[t] = float(np.clip((p_norm[t] - prev_op) * 3.0, -1.0, 1.0))
                prev_op = p_norm[t]
        feats[:, ch_off + 3] = dp

        # 通道 +7: other 存局部起音密度，bass 存和弦跨度
        if ch_off == 0:
            win = max(12, grid_div // 2)
            kernel = np.ones(win, dtype=np.float32) / float(win)
            feats[:, ch_off + 7] = np.convolve((feats[:, ch_off + 0] > 0.25).astype(np.float32), kernel, mode="same") * 8.0
        else:
            spread = np.where(max_p > min_p, (max_p - min_p) / 24.0, 0.0)
            feats[:, ch_off + 7] = np.clip(spread, 0.0, 1.5)

        return onset_steps, triplet_steps, step_pitches, p_norm

    o_steps, o_trip_steps, o_step_map, o_pitch_curve = _fill_track(
        midi_bundle.get("other", np.zeros((0, 4), dtype=np.float32)),
        ch_off=0, poly_div=4.0, pitch_lo=36.0, pitch_span=54.0,
    )
    b_steps, b_trip_steps, b_step_map, b_pitch_curve = _fill_track(
        midi_bundle.get("bass", np.zeros((0, 4), dtype=np.float32)),
        ch_off=8, poly_div=3.0, pitch_lo=28.0, pitch_span=32.0,
    )

    # V1.2 新增：独立解析 vocals 轨人声吐字起音与连续人声音高曲线（不改动原 [T, 16] 维度）
    v_notes = midi_bundle.get("vocals", np.zeros((0, 4), dtype=np.float32))
    v_steps: Set[int] = set()
    v_pitch_sum = np.zeros(num_steps, dtype=np.float32)
    v_pitch_w = np.zeros(num_steps, dtype=np.float32)
    v_active = np.zeros(num_steps, dtype=np.float32)
    for s_sec, e_sec, pitch, amp in v_notes:
        s_bar = (float(s_sec) - offset_sec) / sec_per_bar
        e_bar = (float(e_sec) - offset_sec) / sec_per_bar
        s_idx = int(round(s_bar * grid_div))
        if s_idx < 0 or s_idx >= num_steps:
            continue
        e_idx = int(np.clip(round(e_bar * grid_div), s_idx, num_steps - 1))
        if float(amp) >= 0.28:
            v_steps.add(s_idx)
        v_pitch_sum[s_idx : e_idx + 1] += float(pitch) * float(amp)
        v_pitch_w[s_idx : e_idx + 1] += float(amp)
        v_active[s_idx : e_idx + 1] = 1.0
    v_pitch_curve = np.full(num_steps, 0.5, dtype=np.float32)
    last_vp = 0.5
    for t in range(num_steps):
        if v_pitch_w[t] > 1e-6:
            last_vp = float(np.clip((v_pitch_sum[t] / v_pitch_w[t] - 48.0) / 36.0, 0.0, 1.0))
        v_pitch_curve[t] = last_vp

    # 识别连续的真 12 分/24 分旋律三连音簇（允许相邻间隔为 4/48=1/12 或 2/48=1/24 或跨越 1 拍）
    sorted_all_o = sorted(o_steps)
    verified_triplet_steps: Set[int] = set()
    for t in sorted(o_trip_steps):
        # 检查前后 1/4 小节（±12 格）内是否存在等距 1/12 (4格) 或 1/24 (2格) 的相邻 MIDI 起音
        has_prev_12 = any((t - d) in o_steps for d in (4, 8))
        has_next_12 = any((t + d) in o_steps for d in (4, 8))
        has_prev_24 = (t - 2) in o_steps
        has_next_24 = (t + 2) in o_steps
        # 只要前后形成连贯三连音阶，或本点本身幅值够强且落在精确 1/12 格上，即视为真三连音
        strong_12 = (t % 4 == 0) and (feats[t, 5] >= 0.42)
        if (has_prev_12 and has_next_12) or (has_prev_24 and has_next_24) or strong_12:
            verified_triplet_steps.add(t)

    # 汇总所有 MIDI 起音秒数（用于快速 ±38ms 反虚空校验，含人声吐字）
    all_onsets_sec = []
    for key in ("other", "bass", "vocals"):
        arr = midi_bundle.get(key, np.zeros((0, 4), dtype=np.float32))
        if len(arr):
            all_onsets_sec.append(arr[arr[:, 3] >= 0.24, 0])
    midi_onset_secs = np.sort(np.concatenate(all_onsets_sec)) if all_onsets_sec else np.zeros((0,), dtype=np.float32)

    # 段落级真 12 分三连音检测（带 MIDI 零相位自校准，避免 1/12 乐句被 1/16 网格抢走或被误净化）
    num_bars = max(1, int(np.ceil(num_steps / float(grid_div))))
    triplet_step_mask = np.zeros(num_steps, dtype=bool)
    triplet_bars: List[int] = []
    other_arr = midi_bundle.get("other", np.zeros((0, 4), dtype=np.float32))
    if len(other_arr) >= 16:
        beat_sec = sec_per_bar / 4.0
        # 复调和弦去重：同一时刻 ±20ms 内的多个和弦音合并为 1 个起音事件，防止单个三和弦误触发三连音判定
        raw_ts = np.sort(other_arr[:, 0])
        dedup_ts = []
        for tt in raw_ts:
            if not dedup_ts or (float(tt) - dedup_ts[-1]) >= 0.020:
                dedup_ts.append(float(tt))
        o_ts = np.array(dedup_ts, dtype=np.float32)
        ph_all = ((o_ts - offset_sec) % beat_sec) / beat_sec
        hist60, _ = np.histogram(ph_all, bins=60, range=(0.0, 1.0))
        cand_bins = list(range(0, 12)) + list(range(48, 60))
        best_b = max(cand_bins, key=lambda b: int(hist60[b]))
        lag_beat = (best_b + 0.5) / 60.0
        if lag_beat > 0.5:
            lag_beat -= 1.0
        eff_off = offset_sec + lag_beat * beat_sec

        bar_n12 = np.zeros(num_bars, dtype=np.float32)
        bar_n16 = np.zeros(num_bars, dtype=np.float32)
        for bi in range(num_bars):
            t0 = eff_off + bi * sec_per_bar
            t1 = t0 + sec_per_bar
            m = (o_ts >= t0) & (o_ts < t1)
            if not np.any(m):
                continue
            ph = ((o_ts[m] - eff_off) % beat_sec) / beat_sec
            d12 = np.minimum(
                np.minimum(np.abs(ph - 1.0 / 3.0), 1.0 - np.abs(ph - 1.0 / 3.0)),
                np.minimum(np.abs(ph - 2.0 / 3.0), 1.0 - np.abs(ph - 2.0 / 3.0)),
            )
            d16 = np.minimum.reduce([
                np.minimum(np.abs(ph - 0.25), 1.0 - np.abs(ph - 0.25)),
                np.minimum(np.abs(ph - 0.50), 1.0 - np.abs(ph - 0.50)),
                np.minimum(np.abs(ph - 0.75), 1.0 - np.abs(ph - 0.75)),
            ])
            bar_n12[bi] = float((d12 <= 0.055).sum())
            bar_n16[bi] = float((d16 <= 0.055).sum())

        # 按 2 小节滑动窗口计算 12 分 vs 16/8 分比例，彻底杜绝单小节噪声误触发
        for bi in range(num_bars):
            lo_b = max(0, bi - 1)
            hi_b = min(num_bars, bi + 2)
            n12_w = float(bar_n12[lo_b:hi_b].sum())
            n16_w = float(bar_n16[lo_b:hi_b].sum())
            # 要求本小节自身也有实质 12 分音符（>=3）且局部窗口优势显著（>=1.55x）
            ratio = (n12_w / 2.0) / ((n16_w / 3.0) + 0.5)
            if bar_n12[bi] >= 3.0 and n12_w >= 8.0 and ratio >= 1.55:
                triplet_bars.append(bi)
                s0 = bi * grid_div
                s1 = min(num_steps, (bi + 1) * grid_div)
                triplet_step_mask[s0:s1] = True

    return {
        "features": feats,                          # [T, 16]
        "other_pitch_curve": o_pitch_curve,         # [T] 无八度折返连续音高
        "bass_pitch_curve": b_pitch_curve,          # [T]
        "vocals_pitch_curve": v_pitch_curve,        # [T] 人声旋律音高曲线（V1.2）
        "vocals_active": v_active,                  # [T] 人声 MIDI 活跃掩码
        "other_onset_steps": o_steps,
        "bass_onset_steps": b_steps,
        "vocals_onset_steps": v_steps,
        "other_step_map": o_step_map,
        "bass_step_map": b_step_map,
        "verified_triplet_steps": verified_triplet_steps,
        "triplet_step_mask": triplet_step_mask,     # [T] bool：确证真 12 分三连音乐句小节
        "triplet_bars": triplet_bars,               # List[int]
        "midi_onset_secs": midi_onset_secs,
        "other_count": int(len(midi_bundle.get("other", []))),
        "bass_count": int(len(midi_bundle.get("bass", []))),
        "vocals_count": int(len(v_notes)),
    }


def build_vocal_aware_pitch_curve(
    midi_ctx: Optional[Dict[str, object]],
    stem_feats_raw: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """V1.2 人声自适应主旋律音高曲线：人声主导时平滑切换跟随人声高低音，器乐段跟随 Lead/Other。"""
    if midi_ctx is None:
        return None
    o_pc = midi_ctx.get("other_pitch_curve")
    v_pc = midi_ctx.get("vocals_pitch_curve")
    v_act = midi_ctx.get("vocals_active")
    if o_pc is None:
        return v_pc
    if v_pc is None or v_act is None or stem_feats_raw is None or stem_feats_raw.shape[-1] < 79:
        return o_pc
    n = min(len(o_pc), len(v_pc), len(stem_feats_raw))
    v_share = stem_feats_raw[:n, 2, 78].astype(np.float32)
    o_share = stem_feats_raw[:n, 3, 78].astype(np.float32)
    # 仅在人声真实活跃（MIDI有音高且响度占比显著）时平滑切入人声音高权重
    w_v = np.clip((v_share / (v_share + o_share + 1e-4) - 0.30) * 1.8, 0.0, 0.85) * v_act[:n]
    blended = (1.0 - w_v) * o_pc[:n] + w_v * v_pc[:n]
    return blended.astype(np.float32)


def apply_midi_skeleton_refinement(
    skeleton: List[Dict],
    type_probs: np.ndarray,
    stem_feats: np.ndarray,
    midi_ctx: Dict[str, object],
    bpm: float,
    offset_sec: float,
    grid_div: int = 48,
    recover_triplets: bool = True,
    anti_ghost: bool = True,
    start_bar_filter: Optional[float] = None,
    end_bar_filter: Optional[float] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """利用 MIDI 离散起音与音高对 Stage 1 骨架执行「补真12分 + 剪混响虚空键」。"""
    stats = {
        "midi_triplets_recovered": 0,
        "midi_ghosts_pruned": 0,
        "midi_holds_aligned": 0,
    }
    if not skeleton:
        return skeleton, stats

    t_len = type_probs.shape[0]
    p_any = 1.0 - type_probs[:, 0]
    sec_per_bar = 60.0 / (bpm / 4.0)
    midi_feats: np.ndarray = midi_ctx["features"]
    verified_trips: Set[int] = midi_ctx["verified_triplet_steps"]
    midi_onset_secs: np.ndarray = midi_ctx["midi_onset_secs"]
    o_step_map: Dict[int, List[Tuple[float, float, float]]] = midi_ctx["other_step_map"]

    # 按 step 聚合当前骨架
    by_step: Dict[int, List[Dict]] = {}
    for ev in skeleton:
        st = int(np.clip(round(float(ev["start_bar"]) * grid_div), 0, t_len - 1))
        by_step.setdefault(st, []).append(ev)

    # 1. MIDI 反虚空采音门控：剪除「既无鼓/贝斯瞬态、又无任何 MIDI 音符起音」的混响/白噪虚空键
    if anti_ghost and len(midi_onset_secs) > 0:
        drums_ons = stem_feats[:, 0, 64]
        drums_rms = stem_feats[:, 0, 65]
        bass_ons = stem_feats[:, 1, 64]
        voc_ons = stem_feats[:, 2, 64]
        d_rms_med = max(float(np.percentile(drums_rms, 55)), 0.08)

        new_by_step: Dict[int, List[Dict]] = {}
        for st in sorted(by_step.keys()):
            evs = by_step[st]
            bar = st / float(grid_div)
            sec = bar * sec_per_bar + offset_sec
            conf = float(p_any[st])
            # 保护高置信节点、Hold 长条、连贯 Chain 滑键、整拍重音
            is_hold = any(e["type_id"] == 2 for e in evs)
            is_chain = all(e["type_id"] == 1 for e in evs)
            is_downbeat = (st % (grid_div // 4) == 0)

            lo = max(0, st - 1)
            hi = min(t_len, st + 2)
            d_o = float(drums_ons[lo:hi].max())
            b_o = float(bass_ons[lo:hi].max())
            v_o = float(voc_ons[lo:hi].max())
            d_r = float(drums_rms[max(0, st - 12) : min(t_len, st + 12)].mean())

            # 检查 ±40ms 内是否有任何 MIDI 音符起音
            pos = int(np.searchsorted(midi_onset_secs, sec))
            has_midi = False
            for j in (pos - 1, pos):
                if 0 <= j < len(midi_onset_secs) and abs(float(midi_onset_secs[j]) - sec) <= 0.040:
                    has_midi = True
                    break

            # 在鼓组不强（Break / Intro / Outro / 轻柔间奏）或弱细分拍上，若四轨无瞬态且无 MIDI 起音，判定为混响虚空键
            in_sparse_drum = d_r < 0.85 * d_rms_med
            no_perc_transient = (d_o < 0.28) and (b_o < 0.26) and (v_o < 0.34)
            is_weak_sub = (st % (grid_div // 8) != 0)

            should_prune = False
            if (not has_midi) and (not is_hold) and no_perc_transient:
                if in_sparse_drum and (not is_downbeat) and conf < 0.62:
                    should_prune = True
                elif is_weak_sub and (not is_chain) and conf < 0.50 and d_o < 0.22:
                    should_prune = True

            if should_prune:
                stats["midi_ghosts_pruned"] += len(evs)
                continue
            new_by_step[st] = evs
        by_step = new_by_step

    # 2. 逐拍 1/12 三连音 vs 1/8 直拍仲裁器（解决 Stage1 把真 12 分坍缩成 1/8 或吸歪成 1/16 的老问题）
    if recover_triplets:
        step_amp_strict: Dict[int, float] = {}
        for st_m, notes_m in o_step_map.items():
            if notes_m:
                step_amp_strict[st_m] = max(a for _, a, _ in notes_m)

        # 按四分音符拍 q = 0, 12, 24, ... 逐拍仲裁
        q_step = grid_div // 4  # 12
        for q in range(0, t_len - q_step + 1, q_step):
            bar_q = q / float(grid_div)
            if start_bar_filter is not None and bar_q < start_bar_filter - 1e-6:
                continue
            if end_bar_filter is not None and bar_q >= end_bar_filter - 1e-6:
                continue

            a4 = step_amp_strict.get(q + 4, 0.0)
            a8 = step_amp_strict.get(q + 8, 0.0)
            a3 = step_amp_strict.get(q + 3, 0.0)
            a6 = step_amp_strict.get(q + 6, 0.0)
            a9 = step_amp_strict.get(q + 9, 0.0)
            trip_sc = a4 + a8
            dup_sc = a3 + a6 + a9

            # 情况A：完整的双音三连音拍（q+4 与 q+8 均清晰有 MIDI 音符，且明显强于直拍）
            is_full_trip = (a4 >= 0.30 and a8 >= 0.30 and trip_sc > dup_sc * 1.25)
            # 情况B：单侧强 12 分音（>=0.42）且直拍完全静音，且 Stage1 在拍内原本有键（只是吸歪到 1/8 或 1/16）
            has_stage1_inner = any((q + d) in by_step for d in (3, 4, 5, 6, 7, 8, 9))
            is_shifted_trip = (max(a4, a8) >= 0.42 and dup_sc < 0.15 and has_stage1_inner)

            if not (is_full_trip or is_shifted_trip):
                continue

            # 若拍内有被 Stage1 坍缩歪掉的非 Hold/非 Chain 蓝键（位于 q+3, q+5, q+6, q+7, q+9），先清理再落真 12 分
            has_locked_inner = any(
                (q + d) in by_step and any(e["type_id"] in (1, 2) for e in by_step[q + d])
                for d in (3, 5, 6, 7, 9)
            )
            if has_locked_inner:
                continue

            for d in (3, 5, 6, 7, 9):
                by_step.pop(q + d, None)

            for offset_12, amp_12 in ((4, a4), (8, a8)):
                if amp_12 < 0.30:
                    continue
                st_t = q + offset_12
                verified_trips.add(st_t)
                if st_t in by_step:
                    for e in by_step[st_t]:
                        e["_midi_protected"] = True
                    continue
                bar_t = round(st_t / float(grid_div), 6)
                sec_t = bar_t * sec_per_bar + offset_sec
                by_step[st_t] = [
                    {
                        "step": st_t,
                        "type_id": 0,
                        "type": "NORMAL",
                        "start_bar": bar_t,
                        "end_bar": bar_t,
                        "start_sec": sec_t,
                        "end_sec": sec_t,
                        "chord_size": 1,
                        "chord_idx": 0,
                        "_midi_protected": True,
                    }
                ]
                stats["midi_triplets_recovered"] += 1

    # 3. MIDI 真长音 Hold 校准：若某单蓝键处 MIDI 检测到清晰单音长延音 (>=0.45小节) 且后面留空，适度升级为 Hold
    sorted_steps = sorted(by_step.keys())
    for i, st in enumerate(sorted_steps):
        evs = by_step[st]
        if len(evs) != 1 or evs[0]["type_id"] != 0:
            continue
        notes_here = o_step_map.get(st, [])
        if not notes_here:
            continue
        best_p, best_amp, best_dur = max(notes_here, key=lambda x: x[1] * (0.5 + x[2]))
        if best_amp < 0.55 or best_dur < 0.45:
            continue
        next_st = sorted_steps[i + 1] if i + 1 < len(sorted_steps) else t_len
        gap_bar = (next_st - st) / float(grid_div)
        if gap_bar >= 0.45 and float(type_probs[st, 3]) >= 0.12:
            # 安全留出 1/8 小节尾判间隙
            target_dur = min(best_dur, gap_bar - 0.125, 1.5)
            if target_dur >= 0.25:
                end_steps = max(12, int(round((target_dur * grid_div) / 3.0)) * 3)
                end_bar = round((st + end_steps) / float(grid_div), 6)
                if end_bar_filter is not None:
                    end_bar = min(end_bar, end_bar_filter)
                evs[0]["type_id"] = 2
                evs[0]["type"] = "HOLD"
                evs[0]["end_bar"] = end_bar
                evs[0]["end_sec"] = end_bar * sec_per_bar + offset_sec
                stats["midi_holds_aligned"] += 1

    out: List[Dict] = []
    for st in sorted(by_step.keys()):
        out.extend(by_step[st])
    return out, stats

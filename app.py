"""Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手（中文 WebUI）。

核心能力：
- 阶段一 UnifiedOnsetV11 三面统一联合模型（Lv.13.5+ 自动路由 GIGA 14–15 专精权重与 +1/32 红滑键头）
- 阶段二感知侧板 FrontLayoutV11 无轨自回归排键 + DPO 手感偏好对齐
- 自动解耦 Demucs 特征瞬态对齐与 XML Offset，消除 MP3 编码偏移导致的漏采
- 支持 ONNX Basic Pitch MIDI 引导与虚拟 1.5x BPM 三连音双通道
- 内置 MIXER 音高驱动防放置动态滑轨与高密尾杀「蓝起红滑（Tap→Chain）」减负
- 自动运行 Reb 定数体检、DynaChartView 实时渲染预览，支持一键下载 .xml 与试玩 .zip
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# 1. 优先挂载自带 tools 目录（ffmpeg.exe / DynaChartView.exe）
TOOLS_DIR = ROOT_DIR / "tools"
if TOOLS_DIR.exists():
    os.environ["PATH"] = str(TOOLS_DIR) + os.pathsep + os.environ.get("PATH", "")

# 2. 默认把 HuggingFace 缓存收敛在便携目录内的 hf_cache/；仅当离线模型齐全时才强制离线模式
LOCAL_HF_CACHE = ROOT_DIR / "hf_cache"
os.environ.setdefault("HF_HOME", str(LOCAL_HF_CACHE))
if (LOCAL_HF_CACHE / "hub" / "models--m-a-p--MERT-v1-95M").exists() and (LOCAL_HF_CACHE / "hub" / "models--adefossez--HTDemucs").exists():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel

from scripts.chart_parser_safe import try_read_zip_bpm
from scripts.extract_mert import extract_mert_sequence, load_mix_from_stems
from scripts.generate import estimate_inference_offset_sec, write_cmap_xml
from scripts.generate_v04 import run_stage2_layout
from scripts.generate_v11 import decode_v11_front_skeleton, run_stage1_unified_v11
from scripts.preprocess import STEMS, extract_4stems_v11_from_paths, separate_stems
from scripts.preprocess_v11 import extract_mert_overlap
from scripts.render_compare import clip_xml_bytes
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
    apply_physical_stem_gains,
    cleanup_chain_sandwiches,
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
    decode_crash_side_events,
    decode_v07_sides,
    shape_mixer_anti_afk_trajectories,
)

CACHE_DIR = ROOT_DIR / "workspace_cache"
OUT_DIR = ROOT_DIR / "outputs" / "webui"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNI_BASE_CKPT = ROOT_DIR / "models" / "v11_unified_best.pt"
UNI_GIGA_CKPT = ROOT_DIR / "models" / "v11_unified_giga1415.pt"
LAYOUT_CKPT = ROOT_DIR / "models" / "v11_layout_best.pt"
CRITIC_CKPT = ROOT_DIR / "models" / "v11_hitsound_critic.pt"
REB_EST_CKPT = ROOT_DIR / "models" / "reb_diff_estimator.pt"
RENDERER_EXE = TOOLS_DIR / "DynaChartView.exe"

TIME_SIG_BEATS = {
    "4/4（常规四拍）": 4.0,
    "3/4（三拍/华尔兹）": 3.0,
    "6/8（复二拍/三拍感）": 3.0,
    "5/4（五拍）": 5.0,
}

# 全局常驻核心模型（合计 ~135MB，CPU 与 4GB+ N卡均可流畅常驻）
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_UNI_BASE: Optional[UnifiedOnsetV11] = None
_UNI_GIGA: Optional[UnifiedOnsetV11] = None
_LAYOUT_MODEL: Optional[FrontLayoutTransformer] = None
_CRITIC_MODEL: Optional[HitsoundCritic] = None
_CRITIC_DEL_TH: float = 0.80
_CRITIC_SNAP_TH: float = 0.72
_STYLE_MAP: Dict[str, int] = {"DEFAULT": 0}
_BASE_BEST_TH: float = 0.50
_GIGA_BEST_TH: float = 0.46
_GRID_DIV: int = 48
_GRAMMAR_ENABLED: bool = False
_SIDE_AWARE_LAYOUT: bool = False


def init_core_models() -> None:
    global _UNI_BASE, _UNI_GIGA, _LAYOUT_MODEL, _CRITIC_MODEL, _CRITIC_DEL_TH, _CRITIC_SNAP_TH, _STYLE_MAP
    global _BASE_BEST_TH, _GIGA_BEST_TH, _GRID_DIV, _GRAMMAR_ENABLED, _SIDE_AWARE_LAYOUT
    if _UNI_BASE is not None or _UNI_GIGA is not None:
        return

    models_dir = ROOT_DIR / "models"
    base_p = ensure_dynaria_weight("v11_unified_best.pt", models_dir, required=False)
    giga_p = ensure_dynaria_weight("v11_unified_giga1415.pt", models_dir, required=False)
    lay_p = ensure_dynaria_weight("v11_layout_best.pt", models_dir, required=True)
    critic_p = ensure_dynaria_weight("v11_hitsound_critic.pt", models_dir, required=False)
    ensure_dynaria_weight("reb_diff_estimator.pt", models_dir, required=False)

    if base_p.exists():
        ck = torch.load(base_p, map_location="cpu", weights_only=False)
        _STYLE_MAP = ck.get("style_map", {"DEFAULT": 0})
        _BASE_BEST_TH = float(ck.get("best_th_front", 0.50))
        _GRID_DIV = int(ck["model_cfg"]["grid_div"])
        _UNI_BASE = UnifiedOnsetV11(**ck["model_cfg"]).to(_DEVICE).eval()
        _UNI_BASE.load_state_dict(ck["model_state"])

    if giga_p.exists():
        ck_g = torch.load(giga_p, map_location="cpu", weights_only=False)
        if not _STYLE_MAP or len(_STYLE_MAP) <= 1:
            _STYLE_MAP = ck_g.get("style_map", {"DEFAULT": 0})
        _GIGA_BEST_TH = float(ck_g.get("best_th_front", 0.46))
        _GRID_DIV = int(ck_g["model_cfg"]["grid_div"])
        _UNI_GIGA = UnifiedOnsetV11(**ck_g["model_cfg"]).to(_DEVICE).eval()
        _UNI_GIGA.load_state_dict(ck_g["model_state"])

    if _UNI_BASE is None and _UNI_GIGA is None:
        raise FileNotFoundError(
            "未在 models/ 目录找到 v11_unified_best.pt 或 v11_unified_giga1415.pt，且自动下载失败。"
        )

    lay_ck = torch.load(lay_p, map_location="cpu", weights_only=False)
    _GRAMMAR_ENABLED = bool(lay_ck.get("grammar_enabled", False))
    _SIDE_AWARE_LAYOUT = bool(lay_ck.get("side_aware", False))
    _LAYOUT_MODEL = FrontLayoutTransformer(**lay_ck["model_cfg"]).to(_DEVICE).eval()
    _LAYOUT_MODEL.load_state_dict(lay_ck["model_state"])

    if critic_p.exists():
        c_ck = torch.load(critic_p, map_location="cpu", weights_only=False)
        _CRITIC_DEL_TH = float(c_ck.get("default_delete_th", 0.80))
        _CRITIC_SNAP_TH = float(c_ck.get("default_snap_th", 0.72))
        _CRITIC_MODEL = HitsoundCritic(**c_ck["model_cfg"]).to(_DEVICE).eval()
        _CRITIC_MODEL.load_state_dict(c_ck["model_state"])


def _safe_stem(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", name).strip() or "song"


def _file_md5_short(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def prepare_audio_from_upload(file_path: str) -> Tuple[Path, str, float, Optional[float]]:
    """处理上传的音频或 .zip，返回（本地音频路径、曲目名、时长秒、若zip内含xml则返回原BPM）。"""
    p = Path(file_path)
    orig_name = _safe_stem(p.stem)
    zip_bpm: Optional[float] = None

    if p.suffix.lower() == ".zip":
        zip_bpm = try_read_zip_bpm(p)
        key = _file_md5_short(p)
        dst_dir = CACHE_DIR / f"upload_{key}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            auds = [
                n for n in zf.namelist()
                if n.lower().endswith((".mp3", ".ogg", ".wav", ".flac")) and "preview" not in Path(n).name.lower()
            ]
            if not auds:
                raise gr.Error("该压缩包中未找到有效音频文件（支持.mp3/.ogg/.wav/.flac）。")
            aud_name = Path(auds[0]).name
            out_audio = dst_dir / aud_name
            if not out_audio.exists():
                out_audio.write_bytes(zf.read(auds[0]))
        dur = float(librosa.get_duration(path=str(out_audio)))
        return out_audio, orig_name, dur, zip_bpm

    dur = float(librosa.get_duration(path=str(p)))
    return p, orig_name, dur, None


def ensure_song_cache(audio_path: Path, progress=None) -> Tuple[Dict[str, Path], Path, Path, bool]:
    """确保歌曲已完成 Demucs 四轨分离与 MERT-v1-95M 提取并缓存（串行释放显存兼容4GB N卡与纯CPU）。"""
    key = _file_md5_short(audio_path)
    song_cache = CACHE_DIR / f"song_{key}"
    stem_dir = song_cache / "stems"
    mert_path = song_cache / "mert_v2.npz"
    midi_path = song_cache / "midi.npz"

    stems_ready = all((stem_dir / f"{s}.wav").exists() for s in STEMS)
    mert_ready = mert_path.exists()
    if stems_ready and mert_ready:
        return {s: stem_dir / f"{s}.wav" for s in STEMS}, mert_path, midi_path, True

    song_cache.mkdir(parents=True, exist_ok=True)
    if not stems_ready:
        if progress is not None:
            progress(0.15, desc="首次导入该曲：正在执行 HTDemucs 四轨分离（之后自动缓存）…")
        from demucs.api import Separator
        sep = Separator(model="htdemucs", device=str(_DEVICE), progress=False)
        separate_stems(audio_path, stem_dir, sep)
        del sep
        gc.collect()
        if _DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    if not mert_ready:
        if progress is not None:
            progress(0.55, desc="首次导入该曲：正在提取 MERT 音乐语义表征…")
        mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(_DEVICE)
        mert_seq, dur = extract_mert_overlap(audio_path, mert_model, _DEVICE)
        np.savez_compressed(
            mert_path,
            mert=mert_seq,
            duration_sec=np.float32(dur),
            fps=np.float32(len(mert_seq) / max(dur, 1e-4)),
        )
        del mert_model
        gc.collect()
        if _DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    return {s: stem_dir / f"{s}.wav" for s in STEMS}, mert_path, midi_path, False


def on_file_uploaded(file_path: Optional[str], time_sig_label: str):
    if not file_path:
        return gr.update(), gr.update(), "请先上传一首音频（.mp3/.ogg/.wav/.flac）或Dynamix谱面.zip。"
    try:
        audio_path, song_name, dur, zip_bpm = prepare_audio_from_upload(file_path)
    except Exception as exc:
        return gr.update(), gr.update(), f"读取文件失败：{exc}"

    bpm_val = zip_bpm
    src_hint = "已从压缩包谱面读取原始BPM"
    if not bpm_val or bpm_val <= 0:
        bpm_val = round(estimate_accurate_bpm(str(audio_path)), 2)
        src_hint = "高精度自动估算BPM（已过滤常见4/3倍与1.5倍谐波误差，若需半速/倍速可点下方×2或×0.5）"

    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    total_bars = int(np.ceil(dur / (60.0 / (bpm_val / beats_per_bar))))
    info = (
        f"已载入曲目：**{song_name}**｜时长`{dur:.1f}`秒｜约`{total_bars}`小节\n\n"
        f"{src_hint}：`{bpm_val}` BPM。建议先点「一键自动对齐鼓点Offset」或试听4–8小节核对节拍。"
    )
    return bpm_val, min(max(8, total_bars // 3), max(8, total_bars - 8)), info


def auto_detect_offset_action(file_path: Optional[str], bpm: float, progress=gr.Progress()):
    if not file_path:
        raise gr.Error("请先上传音频或.zip文件。")
    if bpm <= 10:
        raise gr.Error("请先填写有效的BPM（大于10）。")
    audio_path, _, _, _ = prepare_audio_from_upload(file_path)
    stem_paths, _, _, hit = ensure_song_cache(audio_path, progress=progress)
    progress(0.85, desc="正在分析鼓点起音包络以对齐首拍 Offset…")
    off_sec = estimate_inference_offset_sec(stem_paths, float(bpm))
    off_ms = round(off_sec * 1000.0, 1)
    cache_msg = "（命中缓存）" if hit else "（已完成分轨与特征缓存，后续生成将大幅提速）"
    return off_ms, f"自动鼓点对齐完成：建议Offset = **`{off_ms:+.1f} ms`**{cache_msg}"


def preview_bar_audio(
    file_path: Optional[str],
    bpm: float,
    time_sig_label: str,
    offset_ms: float,
    start_bar: float,
    end_bar: float,
    with_metronome: bool,
):
    if not file_path:
        raise gr.Error("请先上传音频文件。")
    if bpm <= 10:
        raise gr.Error("请填写有效的BPM。")
    if end_bar <= start_bar:
        raise gr.Error("结束小节必须大于起始小节。")
    if (end_bar - start_bar) > 32:
        raise gr.Error("单次试听区间建议不超过32小节。")

    audio_path, song_name, dur, _ = prepare_audio_from_upload(file_path)
    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    bar_per_min = float(bpm) / beats_per_bar
    sec_per_bar = 60.0 / bar_per_min
    off_sec = float(offset_ms) / 1000.0

    t_start = max(0.0, start_bar * sec_per_bar + off_sec)
    t_end = min(dur, end_bar * sec_per_bar + off_sec)
    if t_end <= t_start + 0.1:
        raise gr.Error(f"选定区间[{start_bar}, {end_bar}]超出了歌曲总时长（{dur:.1f}秒）。")

    sr = 22050
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True, offset=t_start, duration=(t_end - t_start))

    if with_metronome:
        beat_sec = 60.0 / float(bpm)
        click_len = int(0.032 * sr)
        t_c = np.arange(click_len, dtype=np.float32) / sr
        env = np.exp(-t_c * 95.0)
        hi_click = 0.45 * np.sin(2 * np.pi * 1200.0 * t_c) * env
        lo_click = 0.28 * np.sin(2 * np.pi * 800.0 * t_c) * env

        n_beats = int(np.ceil((end_bar - start_bar) * beats_per_bar))
        first_beat_idx = int(round(start_bar * beats_per_bar))
        y = y.copy()
        for b in range(n_beats):
            abs_beat = first_beat_idx + b
            b_time = (abs_beat * beat_sec + off_sec) - t_start
            s_idx = int(round(b_time * sr))
            if 0 <= s_idx < len(y):
                clk = hi_click if (abs_beat % int(round(beats_per_bar)) == 0) else lo_click
                end_idx = min(len(y), s_idx + len(clk))
                y[s_idx:end_idx] = np.clip(y[s_idx:end_idx] + clk[: end_idx - s_idx], -1.0, 1.0)

    out_wav = OUT_DIR / f"preview_{_safe_stem(song_name)}_{int(start_bar)}_{int(end_bar)}.wav"
    sf.write(str(out_wav), y, sr, subtype="PCM_16")
    status = f"正在试听：**第{start_bar:g}~{end_bar:g}小节**（{t_start:.2f}s~{t_end:.2f}s，节拍器：{'开' if with_metronome else '关'}）"
    return str(out_wav), status


def render_preview_png(xml_path: Path, start_bar: float, end_bar: float) -> Optional[str]:
    if not RENDERER_EXE.exists():
        return None
    span = max(2.0, min(16.0, end_bar - start_bar))
    e_bar = start_bar + span
    out_png = xml_path.with_suffix(".png")
    with tempfile.TemporaryDirectory() as td:
        tmp_xml = Path(td) / "clip.xml"
        tmp_xml.write_bytes(clip_xml_bytes(xml_path.read_bytes(), start_bar, e_bar))
        cmd = [
            str(RENDERER_EXE),
            str(tmp_xml),
            str(out_png),
            "--scale", "0.30",
            "--speed", "0.42",
            "--page-limit", str(int(np.ceil(span)) + 1),
            "--bar-span", "1",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", check=False)
        if res.returncode == 0 and out_png.exists():
            return str(out_png)
    return None


def _calibrate_side_th(
    prob_list: List[np.ndarray], goal_cnt: float, is_mixer_side: bool, lo_b: float, hi_b: float
) -> float:
    vals_all = []
    for pa in prob_list:
        if is_mixer_side:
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


def generate_chart_action(
    file_path: Optional[str],
    bpm: float,
    time_sig_label: str,
    offset_ms: float,
    difficulty: float,
    style_choice: str,
    threshold_override: float,
    chord_bias: float,
    temperature: float,
    max_fingers_in: int,
    max_chord_in: int,
    drums_gain: float,
    bass_gain: float,
    vocals_gain: float,
    other_gain: float,
    start_bar: float,
    end_bar: float,
    enable_midi: bool = True,
    enable_chain_relief: bool = True,
    enable_critic: bool = True,
    side_mode: str = "三面统一模型（V1.1.5 推荐）",
    left_region: str = "MIXER",
    right_region: str = "PAD",
    side_density: float = 1.0,
    range_only: bool = False,
    progress=gr.Progress(),
):
    if not file_path:
        raise gr.Error("请先上传音频文件或谱面.zip。")
    if bpm <= 10:
        raise gr.Error("请填写有效的BPM。")
    if range_only and end_bar <= start_bar:
        raise gr.Error("选区生成模式下，结束小节必须大于起始小节。")

    t0 = time.perf_counter()

    def _prog(val: float, desc: str = "") -> None:
        if progress is not None:
            progress(val, desc=desc)

    init_core_models()
    audio_path, song_name, dur, _ = prepare_audio_from_upload(file_path)

    # 1. 确保分轨与 MERT 缓存
    stem_paths, mert_path, midi_cache_path, cache_hit = ensure_song_cache(audio_path, progress=progress)

    # 2. 自动或手动 Offset + Demucs 特征相位解耦锁峰
    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    bar_per_min = float(bpm) / beats_per_bar
    sec_per_bar = 60.0 / bar_per_min
    equiv_bpm = bar_per_min * 4.0

    if offset_ms is None:
        _prog(0.64, desc="正在自动对齐首拍 Offset…")
        xml_off_sec = estimate_inference_offset_sec(stem_paths, equiv_bpm)
        feat_off_sec = xml_off_sec
    else:
        xml_off_sec = float(offset_ms) / 1000.0
        auto_demucs_off = estimate_inference_offset_sec(stem_paths, equiv_bpm)
        beat_sec = sec_per_bar / 4.0
        delta = ((auto_demucs_off - xml_off_sec + 0.5 * beat_sec) % beat_sec) - 0.5 * beat_sec
        feat_off_sec = xml_off_sec + delta if abs(delta) <= 0.038 else xml_off_sec

    # 3. 提取 V1.1 81维四轨特征、MERT 线性插值与 28维宏观特征
    _prog(0.70, desc="正在提取 V1.1 四轨81维声学特征与乐句宏特征…")
    max_bar = min(int(np.ceil((dur - feat_off_sec) / sec_per_bar)), 1000)
    num_steps = max(_GRID_DIV, max_bar * _GRID_DIV)
    grid_times = (np.arange(num_steps, dtype=np.float32) / float(_GRID_DIV)) * sec_per_bar + feat_off_sec
    grid_times = np.clip(grid_times, 0.0, max(0.0, dur - 0.02))

    stem_feats_raw = extract_4stems_v11_from_paths(stem_paths, grid_times)
    stem_gains = [float(drums_gain), float(bass_gain), float(vocals_gain), float(other_gain)]
    custom_mix = any(abs(g - 1.0) > 0.05 for g in stem_gains)

    if custom_mix:
        _prog(0.74, desc="正在按四轨推子重混声部并刷新 MERT 特征…")
        sf78 = apply_physical_stem_gains(stem_feats_raw[:, :, :78], stem_gains)
        stem_feats = np.concatenate([sf78, stem_feats_raw[:, :, 78:81]], axis=-1)
        mix_wav_24k = load_mix_from_stems(Path(stem_paths["drums"]).parent, stem_gains=stem_gains)
        mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(_DEVICE)
        mert_seq = extract_mert_sequence(mert_model, mix_wav_24k, _DEVICE)
        del mert_model
        if _DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory() as td_m:
            tmp_m = Path(td_m) / "mert_custom.npz"
            np.savez_compressed(tmp_m, mert=mert_seq, duration_sec=np.float32(dur), fps=np.float32(len(mert_seq) / max(dur, 1e-4)))
            mert_feats = align_mert_to_grid(tmp_m, grid_times)
    else:
        stem_feats = stem_feats_raw
        mix_wav_24k = load_mix_from_stems(Path(stem_paths["drums"]).parent, stem_gains=[1.0, 1.0, 1.0, 1.0])
        mert_feats = align_mert_to_grid(mert_path, grid_times)

    macro_feats = compute_macro_features(stem_feats, grid_div=_GRID_DIV, macro_dim=28, stem_focus=None)
    onset_curve = compute_waveform_onset_curve(mix_wav_24k, sr=24000)

    # 4. 可选 ONNX Basic Pitch MIDI 引导与虚拟 1.5x 三连音通道准备
    midi_ctx = None
    midi_note = "已关闭"
    if enable_midi:
        try:
            _prog(0.78, desc="正在提取 ONNX Basic Pitch MIDI 音高与三连音校验…")
            midi_bundle = extract_song_midi_bundle(stem_paths, cache_npz_path=midi_cache_path, bpm=equiv_bpm)
            midi_ctx = build_midi_grid_context(
                midi_bundle, num_steps=num_steps, bpm=equiv_bpm, offset_sec=feat_off_sec, grid_div=_GRID_DIV
            )
            midi_note = f"已启用（Other={midi_ctx['other_count']}，真三连音小节={len(midi_ctx.get('triplet_bars', []))}）"
        except Exception as exc:
            midi_ctx = None
            midi_note = f"跳过（{exc}）"

    # 5. 路由阶段一模型（>=13.5 自动路由 GIGA 14–15 专精权重）
    use_giga = (float(difficulty) >= 13.5) and (_UNI_GIGA is not None)
    uni_model = _UNI_GIGA if use_giga else (_UNI_BASE if _UNI_BASE is not None else _UNI_GIGA)
    routed_name = "v11_unified_giga1415（GIGA 14–15 专精）" if use_giga else "v11_unified_best（通用底模）"
    ckpt_best_th = _GIGA_BEST_TH if use_giga else _BASE_BEST_TH

    # 原型与板型参数
    l_reg_str = "NONE" if "关闭" in str(side_mode) else str(left_region)
    r_reg_str = "NONE" if "关闭" in str(side_mode) else str(right_region)
    l_reg = parse_region_id(l_reg_str)
    r_reg = parse_region_id(r_reg_str)

    style_key = style_choice.split("（")[0].strip()
    if style_key == "AUTO":
        if ("MIXER" in (l_reg_str, r_reg_str)) and ("ARCH_BASS_MIXER" in _STYLE_MAP):
            style_id = _STYLE_MAP["ARCH_BASS_MIXER"]
            eff_style = "ARCH_BASS_MIXER（自动）"
        else:
            style_id = _STYLE_MAP.get("DEFAULT", 0)
            eff_style = "DEFAULT（自动）"
    else:
        style_id = _STYLE_MAP.get(style_key, 0)
        eff_style = style_key

    effective_max_chord = 2 if float(difficulty) < 11.0 else int(max_chord_in)
    effective_max_fingers = 2 if float(difficulty) < 11.0 else max(effective_max_chord, int(max_fingers_in))
    two_finger_mode = effective_max_fingers <= 2

    diff_norm = min(max(float(difficulty) / 15.0, 0.1), 1.3)
    est_nps = estimate_calibrated_nps(float(difficulty))
    chord_expand = float(np.clip(1.03 + max(0.0, float(difficulty) - 10.0) * 0.03, 1.03, 1.20))
    target_frame_nps = est_nps / chord_expand
    front_dens_norm = min(target_frame_nps / 12.0, 1.5)
    base_side_nps = np.clip((float(difficulty) - 5.0) * 0.30, 0.4, 3.6) * float(side_density)
    side_dens_norm = min(float(base_side_nps) / 6.0, 1.5)
    log_bpm_norm = float(np.clip(math.log(max(equiv_bpm, 60.0) / 160.0), -1.2, 1.2))
    max_fingers_norm = (min(4, max(2, effective_max_fingers)) - 2.0) / 2.0
    scalars_5 = [diff_norm, front_dens_norm, side_dens_norm, log_bpm_norm, max_fingers_norm]

    _prog(0.83, desc=f"阶段一：运行 {routed_name} 三面联合推理…")
    preds = run_stage1_unified_v11(
        uni_model, stem_feats, mert_feats, macro_feats, _GRID_DIV,
        scalars_5, l_reg, r_reg, style_id, _DEVICE, cfg_scale=1.25,
    )

    # 虚拟 1.5x BPM 三连音双通道（拍级 MeterHead 门控）
    pure_trip_step_mask = None
    patched_trip_beats = 0
    if midi_ctx is not None and len(midi_ctx.get("triplet_bars", [])) >= 2:
        raw_tbars = sorted(int(b) for b in midi_ctx["triplet_bars"])
        d_rms_bar = np.array([float(stem_feats_raw[b * _GRID_DIV : min(num_steps, (b + 1) * _GRID_DIV), 0, 65].mean()) for b in range(max_bar)])
        o_rms_bar = np.array([float(stem_feats_raw[b * _GRID_DIV : min(num_steps, (b + 1) * _GRID_DIV), 3, 65].mean()) for b in range(max_bar)])
        d_p90 = max(float(np.percentile(d_rms_bar, 90)), 1e-4)
        pure_tbars = [b for b in raw_tbars if 0 <= b < max_bar and not (d_rms_bar[b] >= 0.62 * d_p90 and d_rms_bar[b] > 0.70 * o_rms_bar[b])]
        if len(pure_tbars) >= 2:
            v_sec_per_bar = sec_per_bar * (2.0 / 3.0)
            v_b1 = min(int(np.ceil(max_bar * 1.5)), int(np.ceil((pure_tbars[-1] + 1) * 1.5)) + 6)
            v_nsteps = max(_GRID_DIV, v_b1 * _GRID_DIV)
            v_times = np.clip((np.arange(v_nsteps, dtype=np.float32) / float(_GRID_DIV)) * v_sec_per_bar + feat_off_sec, 0.0, max(0.0, dur - 0.02))
            v_stems = extract_4stems_v11_from_paths(stem_paths, v_times)
            v_mert = align_mert_to_grid(mert_path, v_times)
            v_macro = compute_macro_features(v_stems, grid_div=_GRID_DIV, macro_dim=28)
            v_macro[:, 0] = np.clip(v_times / max(dur, 1.0), 0.0, 1.0).astype(np.float32)
            v_scal = list(scalars_5)
            v_scal[3] = float(np.clip(math.log(max(equiv_bpm * 1.5, 60.0) / 160.0), -1.2, 1.2))
            v_preds = run_stage1_unified_v11(
                uni_model, v_stems, v_mert, v_macro, _GRID_DIV,
                v_scal, l_reg, r_reg, style_id, _DEVICE, cfg_scale=1.25, triplet_prior_corr=0.0,
            )
            v_ft, v_fh, v_fc = v_preds["front_type"], v_preds["front_hold"], v_preds["front_chord"]
            v_len = v_ft.shape[0]
            pure_trip_step_mask = np.zeros(num_steps, dtype=bool)
            for tb in pure_tbars:
                s0 = tb * _GRID_DIV
                s1 = min(num_steps, (tb + 1) * _GRID_DIV)
                if s1 - s0 < _GRID_DIV:
                    continue
                for q in range(4):
                    qs, qe = s0 + q * 12, s0 + (q + 1) * 12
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
                            if float(difficulty) >= 13.5 and 0.24 <= p_sel < 0.44:
                                tp_sel[1:] *= (0.44 / max(p_sel, 1e-4))
                                tp_sel[0] = max(0.0, 1.0 - float(tp_sel[1:].sum()))
                                tp_sel /= max(float(tp_sel.sum()), 1e-6)
                            preds["front_type"][st_orig] = tp_sel
                            preds["front_hold"][st_orig] = v_fh[best_i]
                            preds["front_chord"][st_orig] = v_fc[best_i]
                    patched_trip_beats += 1

    # 6. 自适应阈值 + 防误采保守补回 + 正面骨架解码
    p_any_cal = 1.0 - preds["front_type"][:, 0]
    rms_all = stem_feats_raw[:len(p_any_cal), :, 65].mean(axis=1)
    rms_p90 = max(float(np.percentile(rms_all, 90)), 1e-4)
    active_dur = max(4.0, (int((rms_all >= 0.12 * rms_p90).sum()) / float(_GRID_DIV)) * sec_per_bar)

    if float(threshold_override) > 0.05:
        th_f = float(threshold_override)
    elif float(difficulty) >= 14.2:
        th_f = round(max(0.32, ckpt_best_th - 0.14), 3)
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

    front_type_use = preds["front_type"].copy()
    if l_reg_str != "NONE" or r_reg_str != "NONE":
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
                sub = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                ss = 1.0
            front_type_use[t, 0] = 1.0 - target_p
            front_type_use[t, 1:4] = sub * (target_p / ss)

    if float(difficulty) >= 13.5 and midi_ctx is not None:
        o_midi_set = set(midi_ctx["other_onset_steps"])
        p_fr_raw = 1.0 - front_type_use[:, 0]
        p_un_raw = preds["union_onset"]
        nov2_arr = macro_feats[:, 19]
        ot_on_arr = stem_feats_raw[:, 3, 64]
        for t in range(3, num_steps - 3, 6):
            if p_fr_raw[t] >= th_f or p_fr_raw[t] < max(0.24, th_f - 0.08):
                continue
            if float(p_un_raw[t]) < max(0.36, th_f + 0.03):
                continue
            if float(nov2_arr[t]) < 0.50 or float(ot_on_arr[t]) < 0.40:
                continue
            if not any((t + d) in o_midi_set for d in (-1, 0, 1)):
                continue
            if p_fr_raw[t] < max(p_fr_raw[t - 1], p_fr_raw[t + 1]) - 1e-5:
                continue
            target_p = min(0.90, th_f + 0.03)
            sub = front_type_use[t, 1:4].copy()
            sub[2] *= 0.4
            ss = float(sub.sum())
            if ss <= 1e-6:
                sub = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                ss = 1.0
            front_type_use[t, 0] = 1.0 - target_p
            front_type_use[t, 1:4] = sub * (target_p / ss)

    s_filter = float(start_bar) if range_only else None
    e_filter = float(end_bar) if range_only else None
    eff_chain_scale = 0.58 if float(difficulty) < 13.5 else 0.78

    skeleton = decode_v11_front_skeleton(
        front_type_use, preds["front_twh"], preds["front_hold"], preds["front_chord"],
        equiv_bpm, feat_off_sec, _GRID_DIV,
        threshold=th_f, chord_bias=float(chord_bias), triple_bias=-0.10,
        hold_boost=1.35, chain_scale=eff_chain_scale,
        max_chord=effective_max_chord,
        front_mid32=(preds["front_mid32"] if uni_model.enable_mid32_head else None),
        start_bar_filter=s_filter, end_bar_filter=e_filter,
    )

    midi_protected_steps: set[int] = set()
    if midi_ctx is not None:
        skeleton, _ = apply_midi_skeleton_refinement(
            skeleton, front_type_use, stem_feats_raw, midi_ctx, equiv_bpm, feat_off_sec,
            grid_div=_GRID_DIV, recover_triplets=False,
            start_bar_filter=s_filter, end_bar_filter=e_filter,
        )
        if pure_trip_step_mask is not None:
            trip_idx = np.where(pure_trip_step_mask & ((np.arange(num_steps) % 4) == 0))[0]
            midi_protected_steps |= set(int(x) for x in trip_idx)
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

    skeleton, _ = refine_v05_skeleton(
        skeleton, front_type_use, stem_feats[:, :, :78], equiv_bpm, feat_off_sec, _GRID_DIV,
        onset_curve=onset_curve, interp_chain=(float(difficulty) >= 13.5),
        midi_protected_steps=(midi_protected_steps if midi_protected_steps else None),
        start_bar_filter=s_filter, end_bar_filter=e_filter,
    )
    buildup_bars = detect_buildup_bars(stem_feats_raw, grid_div=_GRID_DIV)
    skeleton, _ = diversify_phrase_chords(skeleton, equiv_bpm, feat_off_sec, buildup_bars=buildup_bars)
    critic_txt = ""
    if enable_critic and _CRITIC_MODEL is not None:
        _prog(0.86, desc="虚拟打击音效听审：正在双证自检去鬼键、错格吸附与显眼补漏…")
        skeleton, cr_stats = apply_hitsound_critic_to_skeleton(
            skeleton,
            _CRITIC_MODEL,
            stem_feats_raw,
            front_type_use,
            bpm=equiv_bpm,
            offset_sec=feat_off_sec,
            difficulty=float(difficulty),
            grid_div=_GRID_DIV,
            device=_DEVICE,
            delete_th=max(_CRITIC_DEL_TH, 0.84),
            snap_th=max(_CRITIC_SNAP_TH, 0.78),
            miss_th=0.86,
            stage1_th=th_f,
            midi_protected_steps=(midi_protected_steps if midi_protected_steps else None),
            skip_miss_mask=pure_trip_step_mask,
            start_bar_filter=s_filter,
            end_bar_filter=e_filter,
        )
        critic_txt = (
            f"｜听审去鬼`{int(cr_stats['deleted_ghosts'])}`·吸附`{int(cr_stats['snapped_left']+cr_stats['snapped_right'])}`·"
            f"补漏`{int(cr_stats['rescued_misses'])}`（对齐度`{cr_stats['mean_keep_prob']*100:.1f}%`）"
        )
    skeleton, _ = enforce_two_finger_solvability(
        skeleton,
        equiv_bpm,
        feat_off_sec,
        max_fingers=effective_max_fingers,
        max_front_fingers_during_hold=(2 if float(difficulty) < 14.0 else 3),
    )

    # 7. 左右双侧解码 + MIXER 防放置动态滑轨
    _prog(0.88, desc="正在解码左右侧板并生成防放置动态滑轨…")
    left_events: List[Dict] = []
    right_events: List[Dict] = []
    mix_stats_txt = ""
    midi_pc = build_vocal_aware_pitch_curve(midi_ctx, stem_feats_raw)

    if "关闭" not in str(side_mode):
        pseudo_front = [
            {"type": e["type"], "time": e["start_bar"], "end_time": e["end_bar"], "pos": 2.0, "wid": 1.0}
            for e in skeleton
        ]
        if "Crash" in str(side_mode):
            left_events, right_events, _ = decode_crash_side_events(
                str(stem_paths["drums"]), pseudo_front, equiv_bpm, feat_off_sec,
                l_reg_str, r_reg_str,
                side_density_scale=float(side_density), two_finger_mode=two_finger_mode,
                start_bar_filter=s_filter, end_bar_filter=e_filter,
            )
        else:
            p_l_any = 1.0 - preds["left_type"][:, 0]
            p_r_any = 1.0 - preds["right_type"][:, 0]
            pad_probs = ([p_l_any] if l_reg_str in ("PAD", "MULTI") else []) + ([p_r_any] if r_reg_str in ("PAD", "MULTI") else [])
            mix_probs = ([p_l_any] if l_reg_str == "MIXER" else []) + ([p_r_any] if r_reg_str == "MIXER" else [])
            is_mix_plus_pad = (len(pad_probs) == 1) and (len(mix_probs) == 1)
            if is_mix_plus_pad:
                per_pad_nps = float(np.clip(0.48 + max(0.0, float(difficulty) - 10.0) * 0.11, 0.45, 1.15)) * float(side_density)
            else:
                per_pad_nps = float(np.clip(0.36 + max(0.0, float(difficulty) - 10.0) * 0.095, 0.32, 0.92)) * float(side_density)
            per_mix_nps = float(np.clip(0.38 + max(0.0, float(difficulty) - 10.0) * 0.12, 0.35, 1.15)) * float(side_density)
            mix_lo = 0.36 if float(difficulty) < 13.5 else 0.46
            th_pad = _calibrate_side_th(pad_probs, per_pad_nps * len(pad_probs) * active_dur * 1.18, False, 0.28, 0.84) if pad_probs else 0.45
            th_mix = _calibrate_side_th(mix_probs, per_mix_nps * len(mix_probs) * active_dur * 0.95, True, mix_lo, 0.90) if mix_probs else 0.50

            side_preds_compat = {
                "l_tp": preds["left_type"], "r_tp": preds["right_type"],
                "l_hb": preds["left_hold"], "r_hb": preds["right_hold"],
                "l_sl": preds["left_slot"], "r_sl": preds["right_slot"],
                "l_wd": preds["left_width"], "r_wd": preds["right_width"],
            }
            left_events, right_events, _ = decode_v07_sides(
                side_preds_compat, pseudo_front, l_reg_str, r_reg_str,
                grid_div=_GRID_DIV, th_pad=th_pad, th_mixer=th_mix,
                side_density_scale=1.0, two_finger_mode=two_finger_mode,
                max_total_fingers=effective_max_fingers,
                start_bar_filter=s_filter, end_bar_filter=e_filter,
            )
            left_events, l_ms = shape_mixer_anti_afk_trajectories(
                left_events, l_reg_str, stem_feats_raw, grid_div=_GRID_DIV, midi_pitch_curve=midi_pc
            )
            right_events, r_ms = shape_mixer_anti_afk_trajectories(
                right_events, r_reg_str, stem_feats_raw, grid_div=_GRID_DIV, midi_pitch_curve=midi_pc
            )
            tot_m = l_ms["mixer_runs_shaped"] + r_ms["mixer_runs_shaped"]
            if tot_m > 0:
                mix_stats_txt = f"（MIXER防放置滑轨塑形`{tot_m}`段）"

    # 8. 阶段二：感知侧板无轨自回归排键 + 正面 CHAIN 尾杀减负
    _prog(0.92, desc="阶段二：运行感知侧板无轨自回归排键与红键顺滑优化…")
    side_cond = build_side_cond_for_skeleton(
        skeleton, left_events, right_events, l_reg_str, r_reg_str, equiv_bpm, feat_off_sec
    )
    pattern_seq = plan_inference_grammar_sequence(
        skeleton, buildup_bars=buildup_bars, difficulty=float(difficulty), bpm=equiv_bpm, explicit_pattern_id=0
    ) if _GRAMMAR_ENABLED else None

    front_events = run_stage2_layout(
        _LAYOUT_MODEL, skeleton, stem_feats[:, :, :78], _GRID_DIV, diff_norm, _DEVICE,
        temperature=float(temperature), two_finger_mode=two_finger_mode,
        pattern_id=0, midi_pitch_curve=midi_pc, pattern_seq=pattern_seq, side_cond=side_cond,
    )
    ch_stats_txt = ""
    if enable_chain_relief:
        side_mix_bars = (
            ([float(e["time"]) for e in left_events] if l_reg_str == "MIXER" else [])
            + ([float(e["time"]) for e in right_events] if r_reg_str == "MIXER" else [])
        )
        front_events, ch_stats = enhance_chain_mechanics_and_climax_relief(
            front_events, bpm=equiv_bpm, stem_feats_raw=stem_feats_raw, grid_div=_GRID_DIV,
            difficulty=float(difficulty), side_busy_bars=side_mix_bars,
        )
        if ch_stats["climax_runs_converted"] > 0:
            ch_stats_txt = f"｜尾杀蓝起红滑`{ch_stats['climax_runs_converted']}`段（转红`{ch_stats['climax_taps_to_chains']}`颗）"

    front_events, _ = cleanup_chain_sandwiches(front_events, equiv_bpm, min_chain_run=3)
    front_events, hs_stats = apply_front_side_handshake(
        front_events, left_events, right_events, front_type_probs=preds["front_type"], grid_div=_GRID_DIV
    )
    front_events, _ = guard_hold_tail_clearance(front_events)

    # 9. 导出 XML 与可试玩 ZIP
    tag = f"bar{int(start_bar)}_{int(end_bar)}" if range_only else "full"
    ts_str = time.strftime("%H%M%S")
    out_xml = OUT_DIR / f"{_safe_stem(song_name)}_Dynaria_Lv{float(difficulty):g}_{tag}_{ts_str}.xml"
    total_assets = write_cmap_xml(
        out_path=out_xml,
        title=song_name,
        bpm=equiv_bpm,
        time_offset=xml_off_sec,
        left_region=l_reg_str,
        right_region=r_reg_str,
        face_events={"front": front_events, "left": left_events, "right": right_events},
    )

    out_zip = out_xml.with_suffix(".zip")
    diff_name = "GIGA" if difficulty >= 14 else ("MEGA" if difficulty >= 11 else ("HARD" if difficulty >= 7 else "NORMAL"))
    info_json = {
        "musicName": f"{song_name} (Dynaria草稿)",
        "musicComposer": "Unknown",
        "noterName": "Dynaria V1.1.6",
        "musicFile": f"music{audio_path.suffix.lower()}",
        "difficulties": {diff_name: str(int(round(difficulty)))},
    }
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("info.json", json.dumps(info_json, ensure_ascii=False, indent=2))
        zf.write(out_xml, arcname=f"{diff_name}.xml")
        zf.write(audio_path, arcname=f"music{audio_path.suffix.lower()}")

    # 10. Reb 定数体检与 DynaChartView 预览图渲染
    reb_line = ""
    if REB_EST_CKPT.exists() and not range_only:
        try:
            from src.difficulty_estimator import predict_xml_constant
            est = predict_xml_constant(out_xml, model_path=REB_EST_CKPT)
            top_b = " / ".join(f"{h['bar_range']}({h['nps']}NPS)" for h in est["hardest_bars"][:2])
            reb_line = (
                f"\n- **Reb定数体检**：预测定数**`{est['predicted_constant']:.2f}`**（相对目标`{est['predicted_constant']-float(difficulty):+.2f}`）"
                f"｜均密`{est['mean_nps']} NPS`｜高潮P90`{est['peak_nps_p90']} NPS`｜最难段`{top_b}`"
            )
        except Exception:
            pass

    _prog(0.96, desc="正在调用 DynaChartView 渲染高清谱面预览图…")
    p_start = float(start_bar)
    p_end = float(end_bar) if end_bar > start_bar else (p_start + 8.0)
    if not range_only and front_events:
        max_ev_bar = max(e["time"] for e in front_events)
        if p_start >= max_ev_bar:
            p_start = max(0.0, float(int(max_ev_bar // 3)))
            p_end = p_start + 8.0
    preview_png = render_preview_png(out_xml, p_start, p_end)

    n_tap = sum(1 for e in front_events if e["type"] == "NORMAL")
    n_chain = sum(1 for e in front_events if e["type"] == "CHAIN")
    n_hold = sum(1 for e in front_events if e["type"] == "HOLD")
    elapsed = time.perf_counter() - t0
    mode_txt = f"选区生成（第{start_bar:g}~{end_bar:g}小节）" if range_only else "整曲三面生成"
    device_txt = f"GPU（{torch.cuda.get_device_name(0)}）" if _DEVICE.type == "cuda" else "CPU通用模式"
    cache_txt = "命中本地缓存" if cache_hit else "首次提取已缓存"
    trip_txt = f"｜三连音通道接管`{patched_trip_beats}`拍" if patched_trip_beats > 0 else ""

    summary = (
        f"### 生成完成（耗时`{elapsed:.1f}`秒｜{device_txt}｜{cache_txt}）\n"
        f"- **引擎路由**：`{routed_name}`｜感知侧板排键：`{'V1.1' if _SIDE_AWARE_LAYOUT else '基础'}`\n"
        f"- **模式与参数**：{mode_txt}｜目标定数`Lv.{difficulty:g}`｜原型`{eff_style}`｜正面阈值`{th_f:.3f}`\n"
        f"- **节拍与相位**：`{bpm:g} BPM`（{time_sig_label.split('（')[0]}）｜XML Offset`{xml_off_sec*1000:+.1f}ms`｜特征锁峰`{feat_off_sec*1000:+.1f}ms`\n"
        f"- **三面音符统计**：正面**`{len(front_events)}`**（蓝`{n_tap}`/红`{n_chain}`/黄`{n_hold}`）｜"
        f"左（{l_reg_str}）**`{len(left_events)}`**｜右（{r_reg_str}）**`{len(right_events)}`**｜总XML节点`{total_assets}`{mix_stats_txt}{ch_stats_txt}\n"
        f"- **MIDI与避让**：{midi_note}{trip_txt}{critic_txt}｜后处理正侧微调仅`{hs_stats['front_nudged_away']}`处{reb_line}\n"
        f"- **预览区间**：第`{p_start:g}~{min(p_end, p_start+16):g}`小节"
    )
    return preview_png, str(out_xml), str(out_zip), summary


def generate_full_action(*args, progress=gr.Progress()):
    return generate_chart_action(*args, range_only=False, progress=progress)


def generate_range_action(*args, progress=gr.Progress()):
    return generate_chart_action(*args, range_only=True, progress=progress)


def build_ui() -> gr.Blocks:
    init_core_models()
    style_choices = ["AUTO（按板型自动匹配）", "DEFAULT（通用Ranked风）"] + [
        k for k in _STYLE_MAP.keys() if k != "DEFAULT"
    ]
    device_badge = (
        f"当前推理设备：**GPU加速（{torch.cuda.get_device_name(0)}）**"
        if _DEVICE.type == "cuda"
        else "当前推理设备：**CPU通用模式**（首次导入新歌需1–2分钟分轨，之后同曲调参秒出；装有N卡可双击「可选_开启N卡GPU加速.bat」）"
    )

    with gr.Blocks(title="Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手") as demo:
        gr.Markdown(
            f"# Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手\n"
            f"基于`HTDemucs`四轨81维特征 + `MERT-v1-95M` + `UnifiedOnsetV11`（V1.2全能/GIGA专精）+ 虚拟打击音效听审`HitsoundCritic` + 感知侧板`FrontLayoutV11`（DPO对齐）。{device_badge}"
        )

        with gr.Row():
            with gr.Column(scale=5):
                file_in = gr.File(
                    label="1. 上传音频或Dynamix谱面压缩包（支持.mp3/.ogg/.wav/.flac/.zip）",
                    file_types=[".mp3", ".ogg", ".wav", ".flac", ".zip"],
                    type="filepath",
                )
                song_status = gr.Markdown("请先拖入一首音频文件。")

                with gr.Group():
                    gr.Markdown("#### 2. 节拍与小节试听对拍")
                    with gr.Row():
                        bpm_in = gr.Number(label="BPM", value=190.0, precision=2)
                        time_sig_in = gr.Dropdown(
                            label="拍号",
                            choices=list(TIME_SIG_BEATS.keys()),
                            value="4/4（常规四拍）",
                        )
                        offset_in = gr.Number(label="首拍偏移Offset（毫秒）", value=0.0, precision=1)
                    with gr.Row():
                        btn_half = gr.Button("BPM ×0.5（半速）", size="sm")
                        btn_double = gr.Button("BPM ×2（倍速）", size="sm")
                        btn_auto_off = gr.Button("一键自动对齐鼓点Offset", variant="secondary", size="sm")

                    with gr.Row():
                        start_bar_in = gr.Number(label="起始小节", value=16, precision=0)
                        end_bar_in = gr.Number(label="结束小节", value=24, precision=0)
                        metro_chk = gr.Checkbox(label="叠加节拍器提示音", value=True)
                    btn_preview_audio = gr.Button("试听选中区间音频（核对BPM与Offset）")
                    preview_audio_out = gr.Audio(label="选中区间试听播放器", type="filepath")

                with gr.Group():
                    gr.Markdown("#### 3. 定数、板型与核心玩法控制")
                    with gr.Row():
                        diff_in = gr.Slider(
                            label="目标定数（>=13.5自动启用GIGA 14–15专精模型）",
                            minimum=8.0, maximum=16.0, step=0.1, value=14.5,
                        )
                        style_in = gr.Dropdown(label="采音原型", choices=style_choices, value=style_choices[0])

                    with gr.Row():
                        side_mode_in = gr.Dropdown(
                            label="三面联动模式",
                            choices=["三面统一模型（V1.1.6 推荐）", "仅采Crash重音（纯键盘谱）", "关闭侧面（仅正面）"],
                            value="三面统一模型（V1.1.6 推荐）",
                        )
                        left_reg_in = gr.Dropdown(label="左侧板型", choices=["MIXER", "PAD", "MULTI", "NONE"], value="MIXER")
                        right_reg_in = gr.Dropdown(label="右侧板型", choices=["PAD", "MIXER", "MULTI", "NONE"], value="PAD")

                    with gr.Row():
                        max_fingers_in = gr.Dropdown(label="最大并发手指数", choices=[2, 3, 4], value=4)
                        max_chord_in = gr.Dropdown(label="正面最大多押", choices=[2, 3], value=3)
                        side_dens_in = gr.Slider(label="侧面密度倍率", minimum=0.5, maximum=1.5, step=0.1, value=1.0)

                    with gr.Row():
                        midi_chk = gr.Checkbox(label="启用MIDI旋律引导与1.5x三连音通道（推荐）", value=True)
                        chain_relief_chk = gr.Checkbox(label="启用高密尾杀「蓝起红滑」减负", value=True)
                        critic_chk = gr.Checkbox(label="启用虚拟打击音效听审（去鬼键/消错格重影）", value=True)

                    with gr.Accordion("进阶微调（阈值 / 双押 / 走位 / 四轨推子）", open=False):
                        with gr.Row():
                            th_in = gr.Slider(
                                label="手动正面阈值（0=按定数自动校准，推荐保持0）",
                                minimum=0.0, maximum=0.65, step=0.01, value=0.0,
                            )
                            chord_in = gr.Slider(label="双押倾向（负=偏交互，正=偏重拍双押）", minimum=-0.30, maximum=0.25, step=0.02, value=-0.05)
                            temp_in = gr.Slider(label="无轨走位灵动度", minimum=0.55, maximum=1.15, step=0.02, value=0.82)
                        with gr.Row():
                            g_drums = gr.Slider(label="鼓组 Drums", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                            g_bass = gr.Slider(label="贝斯 Bass", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                        with gr.Row():
                            g_vocals = gr.Slider(label="人声 Vocals", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                            g_other = gr.Slider(label="主旋律/Lead Other", minimum=0.0, maximum=2.0, step=0.1, value=1.0)

                with gr.Row():
                    btn_gen_full = gr.Button("生成整曲三面谱面", variant="primary")
                    btn_gen_range = gr.Button("仅生成选中区间草稿", variant="secondary")

            with gr.Column(scale=5):
                result_md = gr.Markdown("生成后的三面统计、Reb定数体检、渲染预览图与下载链接将显示在这里。")
                preview_img = gr.Image(label="DynaChartView 谱面渲染预览（选中区间，下→上阅读）", type="filepath", height=640)
                with gr.Row():
                    xml_out = gr.File(label="下载谱面文件（.xml，可导入DyNode精修）")
                    zip_out = gr.File(label="下载试玩压缩包（.zip，含原曲与配置）")

        gr.Markdown(
            "---\n"
            "**定位与致谢**：Dynaria定位为Dynamix/Dynamite三面AI辅助打底与研究工具（高难Lv.14–15表现最佳，建议导入DyNode二次精修）。"
            "特别鸣谢核心协助者**Xenokega**、**Jerry1031**与**Dynamite社区玩家与谱师**，以及开源组件`Demucs`、`MERT-v1-95M`、`Basic Pitch`、`DynaChartView`。\n\n"
            "**人工反馈与精修投稿（Human Feedback）**：遇到漏采/手感问题或愿分享「AI初稿.xml + 人工精修.xml」对照，欢迎发送至邮箱`2760833917@qq.com`或提交[GitHub Issue](https://github.com/PurpleDuck810/Dynaria/issues)。"
        )

        file_in.change(on_file_uploaded, inputs=[file_in, time_sig_in], outputs=[bpm_in, start_bar_in, song_status])
        btn_half.click(lambda b: round(float(b) * 0.5, 2) if b else 90.0, inputs=[bpm_in], outputs=[bpm_in])
        btn_double.click(lambda b: round(float(b) * 2.0, 2) if b else 180.0, inputs=[bpm_in], outputs=[bpm_in])
        btn_auto_off.click(auto_detect_offset_action, inputs=[file_in, bpm_in], outputs=[offset_in, song_status])
        btn_preview_audio.click(
            preview_bar_audio,
            inputs=[file_in, bpm_in, time_sig_in, offset_in, start_bar_in, end_bar_in, metro_chk],
            outputs=[preview_audio_out, song_status],
        )

        gen_inputs = [
            file_in, bpm_in, time_sig_in, offset_in, diff_in, style_in,
            th_in, chord_in, temp_in, max_fingers_in, max_chord_in,
            g_drums, g_bass, g_vocals, g_other,
            start_bar_in, end_bar_in, midi_chk, chain_relief_chk, critic_chk,
            side_mode_in, left_reg_in, right_reg_in, side_dens_in,
        ]
        btn_gen_full.click(
            generate_full_action,
            inputs=gen_inputs,
            outputs=[preview_img, xml_out, zip_out, result_md],
        )
        btn_gen_range.click(
            generate_range_action,
            inputs=gen_inputs,
            outputs=[preview_img, xml_out, zip_out, result_md],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)

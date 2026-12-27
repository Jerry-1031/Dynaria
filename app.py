"""Dynamix AI 正面打底草稿助手（V0.5 中文 WebUI）。

核心功能：
- 支持上传本地音频 (.mp3/.ogg/.wav/.flac) 或 Dynamix 谱面 .zip
- 支持自定义 BPM（含 ×0.5 / ×2 快捷倍率）、拍号（4/4、3/4、6/8）与一键自动鼓点 Offset 对齐
- 支持按小节切分试听（可叠加节拍器滴答声核对对拍）
- 支持整曲生成或仅生成选中小节（底层保留整曲上下文缓冲，零边界断层）
- 支持难度梯度舍音、谱师风格切换（含 DEFAULT / Xenokega 等）、四轨声部推子
- 自动调用内置 DynaChartView 实时渲染预览图，支持一键下载 .xml 草稿或带原曲试玩 .zip
"""

from __future__ import annotations

import gc
import hashlib
import json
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

# 2. 若自带离线 hf_cache，自动启用纯离线模式（免翻墙、零联网依赖）
LOCAL_HF_CACHE = ROOT_DIR / "hf_cache"
if LOCAL_HF_CACHE.exists():
    os.environ["HF_HOME"] = str(LOCAL_HF_CACHE)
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
from scripts.generate_v05 import decode_v05_skeleton, run_stage1_v05
from scripts.preprocess import STEMS, extract_stem_grid_features, separate_stems
from scripts.render_compare import clip_xml_bytes
from src.front_features import align_mert_to_grid, compute_macro_features
from src.model_v04_layout import FrontLayoutTransformer
from src.model_v05_onset import FrontOnsetV05
from src.model_v07_side import SideArrangerV07, parse_region_id
from src.side_decode import build_front_cond_from_events, decode_crash_side_events, decode_v07_sides, run_stage3_side
from src.onset_refine import (
    apply_physical_stem_gains,
    cleanup_chain_sandwiches,
    compute_audio_onset_curve,
    compute_waveform_onset_curve,
    diversify_phrase_chords,
    enforce_two_finger_solvability,
    estimate_calibrated_nps,
    guard_hold_tail_clearance,
    refine_v05_skeleton,
)

CACHE_DIR = ROOT_DIR / "workspace_cache"
OUT_DIR = ROOT_DIR / "outputs" / "webui"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ONSET_CKPT_PATH = ROOT_DIR / "models" / "v05_onset_best.pt"
ONSET_MID_CKPT_PATH = ROOT_DIR / "models" / "v05_onset_lv11_13.pt"
SIDE_CKPT_PATH = ROOT_DIR / "models" / "v07_side_best.pt"
LAYOUT_CKPT_PATH = (
    ROOT_DIR / "models" / "v06_layout_patterns.pt"
    if (ROOT_DIR / "models" / "v06_layout_patterns.pt").exists()
    else ROOT_DIR / "models" / "v04_layout_best.pt"
)
RENDERER_EXE = TOOLS_DIR / "DynaChartView.exe"

TIME_SIG_BEATS = {
    "4/4（常规四拍）": 4.0,
    "3/4（三拍/华尔兹）": 3.0,
    "6/8（复二拍/三拍感）": 3.0,
    "5/4（五拍）": 5.0,
}

# 全局常驻轻量核心模型（合计仅 ~52MB，CPU/4GB显存均可常驻）
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_ONSET_MODEL: Optional[FrontOnsetV05] = None
_ONSET_MID_MODEL: Optional[FrontOnsetV05] = None
_LAYOUT_MODEL: Optional[FrontLayoutTransformer] = None
_SIDE_MODEL: Optional[SideArrangerV07] = None
_SIDE_TH_PAD: float = 0.40
_SIDE_TH_MIXER: float = 0.40
_STYLE_MAP: Dict[str, int] = {"DEFAULT": 0}
_DEFAULT_TH: float = 0.46
_MID_TH: float = 0.46
_GRID_DIV: int = 48
_CREDITS: List[str] = ["Xenokega"]


def init_core_models() -> None:
    global _ONSET_MODEL, _ONSET_MID_MODEL, _LAYOUT_MODEL, _SIDE_MODEL, _SIDE_TH_PAD, _SIDE_TH_MIXER, _STYLE_MAP, _DEFAULT_TH, _MID_TH, _GRID_DIV, _CREDITS
    if _ONSET_MODEL is not None:
        return

    onset_ckpt = torch.load(ONSET_CKPT_PATH, map_location="cpu", weights_only=False)
    layout_ckpt = torch.load(LAYOUT_CKPT_PATH, map_location="cpu", weights_only=False)

    _STYLE_MAP = onset_ckpt.get("style_map", {"DEFAULT": 0})
    _DEFAULT_TH = max(0.44, float(onset_ckpt.get("best_th", 0.46)))
    _GRID_DIV = int(onset_ckpt["model_cfg"]["grid_div"])
    _CREDITS = onset_ckpt.get("credits", ["Xenokega"])

    _ONSET_MODEL = FrontOnsetV05(**onset_ckpt["model_cfg"]).to(_DEVICE).eval()
    _ONSET_MODEL.load_state_dict(onset_ckpt["model_state"])

    if ONSET_MID_CKPT_PATH.exists():
        mid_ckpt = torch.load(ONSET_MID_CKPT_PATH, map_location="cpu", weights_only=False)
        _MID_TH = float(mid_ckpt.get("best_th", 0.46))
        _ONSET_MID_MODEL = FrontOnsetV05(**mid_ckpt["model_cfg"]).to(_DEVICE).eval()
        _ONSET_MID_MODEL.load_state_dict(mid_ckpt["model_state"])

    _LAYOUT_MODEL = FrontLayoutTransformer(**layout_ckpt["model_cfg"]).to(_DEVICE).eval()
    _LAYOUT_MODEL.load_state_dict(layout_ckpt["model_state"])

    if SIDE_CKPT_PATH.exists():
        side_ckpt = torch.load(SIDE_CKPT_PATH, map_location="cpu", weights_only=False)
        _SIDE_TH_PAD = float(side_ckpt.get("best_th_pad", 0.40))
        _SIDE_TH_MIXER = float(side_ckpt.get("best_th_mixer", 0.40))
        _SIDE_MODEL = SideArrangerV07(**side_ckpt["model_cfg"]).to(_DEVICE).eval()
        _SIDE_MODEL.load_state_dict(side_ckpt["model_state"])


def _safe_stem(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", name).strip() or "song"


def _file_md5_short(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def prepare_audio_from_upload(file_path: str) -> Tuple[Path, str, float, Optional[float]]:
    """处理上传的音频或 .zip，返回 (本地音频路径, 曲目名, 时长秒, 若zip内含xml则返回原BPM)。"""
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
                raise gr.Error("该压缩包中未找到有效音频文件（支持 .mp3/.ogg/.wav/.flac）。")
            aud_name = Path(auds[0]).name
            out_audio = dst_dir / aud_name
            if not out_audio.exists():
                out_audio.write_bytes(zf.read(auds[0]))
        dur = float(librosa.get_duration(path=str(out_audio)))
        return out_audio, orig_name, dur, zip_bpm

    dur = float(librosa.get_duration(path=str(p)))
    return p, orig_name, dur, None


def ensure_song_cache(audio_path: Path, progress=None) -> Tuple[Dict[str, Path], Path, bool]:
    """确保该歌曲已完成 Demucs 四轨分离与 MERT-v1-95M 提取并缓存（串行释放显存兼容4GB N卡与纯CPU）。"""
    key = _file_md5_short(audio_path)
    song_cache = CACHE_DIR / f"song_{key}"
    stem_dir = song_cache / "stems"
    mert_path = song_cache / "mert.npz"

    stems_ready = all((stem_dir / f"{s}.wav").exists() for s in STEMS)
    mert_ready = mert_path.exists()
    if stems_ready and mert_ready:
        return {s: stem_dir / f"{s}.wav" for s in STEMS}, mert_path, True

    song_cache.mkdir(parents=True, exist_ok=True)
    if not stems_ready:
        if progress is not None:
            progress(0.15, desc="首次导入该曲：正在执行 HTDemucs 四轨分离（之后将自动缓存）…")
        from demucs.api import Separator
        sep = Separator(model="htdemucs", device=str(_DEVICE), progress=False)
        separate_stems(audio_path, stem_dir, sep)
        del sep
        gc.collect()
        if _DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    if not mert_ready:
        if progress is not None:
            progress(0.55, desc="首次导入该曲：正在提取 MERT 音色与曲风语义…")
        mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(_DEVICE)
        wav_24k = load_mix_from_stems(stem_dir)
        dur = len(wav_24k) / 24000.0
        mert_seq = extract_mert_sequence(mert_model, wav_24k, _DEVICE)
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

    return {s: stem_dir / f"{s}.wav" for s in STEMS}, mert_path, False


def on_file_uploaded(file_path: Optional[str], time_sig_label: str):
    if not file_path:
        return gr.update(), gr.update(), "请先上传一首音频（.mp3/.ogg/.wav）或 Dynamix 谱面 .zip。"
    try:
        audio_path, song_name, dur, zip_bpm = prepare_audio_from_upload(file_path)
    except Exception as exc:
        return gr.update(), gr.update(), f"读取文件失败：{exc}"

    bpm_val = zip_bpm
    src_hint = "已从压缩包谱面读取原始BPM"
    if not bpm_val or bpm_val <= 0:
        y_tmp, sr_tmp = librosa.load(str(audio_path), sr=22050, mono=True, duration=min(dur, 90.0))
        tempo, _ = librosa.beat.beat_track(y=y_tmp, sr=sr_tmp)
        bpm_val = round(float(np.atleast_1d(tempo)[0]), 1)
        src_hint = "自动估算BPM（如为半速/倍速可点下方×2或×0.5调整）"

    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    total_bars = int(np.ceil(dur / (60.0 / (bpm_val / beats_per_bar))))
    info = (
        f"已载入曲目：**{song_name}**｜时长 `{dur:.1f}` 秒｜约 `{total_bars}` 小节\n\n"
        f"{src_hint}：`{bpm_val}` BPM。建议先在下方选4~8小节勾选「叠加节拍器」试听核对节拍。"
    )
    return bpm_val, min(max(8, total_bars // 3), max(8, total_bars - 8)), info


def auto_detect_offset_action(file_path: Optional[str], bpm: float, progress=gr.Progress()):
    if not file_path:
        raise gr.Error("请先上传音频或 .zip 文件。")
    if bpm <= 10:
        raise gr.Error("请先填写有效的 BPM（大于 10）。")
    audio_path, _, _, _ = prepare_audio_from_upload(file_path)
    stem_paths, _, hit = ensure_song_cache(audio_path, progress=progress)
    progress(0.85, desc="正在分析鼓点起音包络以对齐首拍 Offset…")
    off_sec = estimate_inference_offset_sec(stem_paths, float(bpm))
    off_ms = round(off_sec * 1000.0, 1)
    cache_msg = "（命中缓存）" if hit else "（已完成分轨与特征缓存，后续生成将秒出）"
    return off_ms, f"自动鼓点对齐完成：建议 Offset = **`{off_ms:+.1f} ms`** {cache_msg}"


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
        raise gr.Error("请填写有效的 BPM。")
    if end_bar <= start_bar:
        raise gr.Error("结束小节必须大于起始小节。")
    if (end_bar - start_bar) > 32:
        raise gr.Error("单次试听区间建议不超过 32 小节。")

    audio_path, song_name, dur, _ = prepare_audio_from_upload(file_path)
    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    bar_per_min = float(bpm) / beats_per_bar
    sec_per_bar = 60.0 / bar_per_min
    off_sec = float(offset_ms) / 1000.0

    t_start = max(0.0, start_bar * sec_per_bar + off_sec)
    t_end = min(dur, end_bar * sec_per_bar + off_sec)
    if t_end <= t_start + 0.1:
        raise gr.Error(f"选定区间 [{start_bar}, {end_bar}] 超出了歌曲总时长（{dur:.1f}秒）。")

    sr = 22050
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True, offset=t_start, duration=(t_end - t_start))

    if with_metronome:
        # 合成清脆节拍器提示音：小节第一拍 1200Hz 高音，其余拍 800Hz 轻提示音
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
    status = f"正在试听：**第 {start_bar:g} ~ {end_bar:g} 小节**（{t_start:.2f}s ~ {t_end:.2f}s，节拍器：{'开' if with_metronome else '关'}）"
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


def generate_chart_action(
    file_path: Optional[str],
    bpm: float,
    time_sig_label: str,
    offset_ms: float,
    difficulty: float,
    style_choice: str,
    threshold: float,
    chord_bias: float,
    temperature: float,
    drums_gain: float,
    bass_gain: float,
    vocals_gain: float,
    other_gain: float,
    start_bar: float,
    end_bar: float,
    acoustic_refine: bool = True,
    enable_side: bool = False,
    side_mode: str = "智能联动（V0.7模型）",
    left_region: str = "PAD",
    right_region: str = "PAD",
    side_density: float = 1.0,
    range_only: bool = False,
    progress=gr.Progress(),
):
    if not file_path:
        raise gr.Error("请先上传音频文件或谱面 .zip。")
    if bpm <= 10:
        raise gr.Error("请填写有效的 BPM。")
    if range_only and end_bar <= start_bar:
        raise gr.Error("选区生成模式下，结束小节必须大于起始小节。")

    t0 = time.perf_counter()
    def _prog(val: float, desc: str = "") -> None:
        if progress is not None:
            progress(val, desc=desc)

    init_core_models()
    audio_path, song_name, dur, _ = prepare_audio_from_upload(file_path)

    # 1. 确保分轨与 MERT 缓存
    stem_paths, mert_path, cache_hit = ensure_song_cache(audio_path, progress=progress)

    # 2. 自动或手动 Offset
    if offset_ms is None:
        _prog(0.68, desc="正在自动对齐首拍 Offset…")
        off_sec = estimate_inference_offset_sec(stem_paths, float(bpm))
    else:
        off_sec = float(offset_ms) / 1000.0

    # 3. 按拍号换算 bar_per_min 并提取网格特征
    _prog(0.75, desc="正在提取四轨网格特征与宏观段落曲线…")
    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    bar_per_min = float(bpm) / beats_per_bar
    sec_per_bar = 60.0 / bar_per_min
    max_bar = min(int(np.ceil((dur - off_sec) / sec_per_bar)), 1000)
    num_steps = max(48, max_bar * _GRID_DIV)
    grid_times = (np.arange(num_steps, dtype=np.float32) / float(_GRID_DIV)) * sec_per_bar + off_sec

    stem_gains = [float(drums_gain), float(bass_gain), float(vocals_gain), float(other_gain)]
    custom_mix = any(abs(g - 1.0) > 0.05 for g in stem_gains)

    stem_feats = np.stack([extract_stem_grid_features(stem_paths[s], grid_times) for s in STEMS], axis=1)
    remixed_wav_24k = None
    if custom_mix:
        _prog(0.79, desc="正在按四轨推子真静音/重混并重提 MERT 特征…")
        stem_feats = apply_physical_stem_gains(stem_feats, stem_gains)
        remixed_wav_24k = load_mix_from_stems(Path(stem_paths["drums"]).parent, stem_gains=stem_gains)
        mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(_DEVICE)
        mert_seq = extract_mert_sequence(mert_model, remixed_wav_24k, _DEVICE)
        del mert_model
        if _DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory() as td_m:
            tmp_m = Path(td_m) / "mert_custom.npz"
            np.savez_compressed(tmp_m, mert=mert_seq, duration_sec=np.float32(dur), fps=np.float32(len(mert_seq) / max(dur, 1e-4)))
            mert_feats = align_mert_to_grid(tmp_m, grid_times)
    else:
        mert_feats = align_mert_to_grid(mert_path, grid_times)
    macro_feats = compute_macro_features(stem_feats, grid_div=_GRID_DIV)

    # 4. 阶段一：V0.5 抗泄洪采音与多难度舍音
    _prog(0.84, desc="阶段一：运行 V0.5 采音与舍音底座…")
    style_key = style_choice.split("（")[0].strip()
    style_id = _STYLE_MAP.get(style_key, 0)
    diff_norm = min(max(float(difficulty) / 15.0, 0.1), 1.3)
    density_norm = min(estimate_calibrated_nps(float(difficulty)) / 12.0, 1.5)

    use_mid_model = (_ONSET_MID_MODEL is not None) and (float(difficulty) < 13.5)
    active_onset_model = _ONSET_MID_MODEL if use_mid_model else _ONSET_MODEL

    type_probs, hold_body, chord_probs = run_stage1_v05(
        active_onset_model, stem_feats, mert_feats, macro_feats, _GRID_DIV,
        diff_norm, density_norm, style_id,
        [1.0, 1.0, 1.0, 1.0],
        _DEVICE,
    )

    s_filter = float(start_bar) if range_only else None
    e_filter = float(end_bar) if range_only else None

    # 等效 4/4 BPM 用于事件时间换算
    equiv_bpm = bar_per_min * 4.0
    skeleton = decode_v05_skeleton(
        type_probs, hold_body, chord_probs, equiv_bpm, off_sec, _GRID_DIV,
        threshold=float(threshold), chord_bias=float(chord_bias), max_chord=2,
        start_bar_filter=s_filter, end_bar_filter=e_filter,
    )
    refine_line = ""
    if acoustic_refine:
        _prog(0.88, desc="正在执行采音声学精修（过滤空拍虚踩与32分吸附）…")
        onset_curve = (
            compute_waveform_onset_curve(remixed_wav_24k, sr=24000)
            if remixed_wav_24k is not None
            else compute_audio_onset_curve(audio_path)
        )
        skeleton, rstats = refine_v05_skeleton(
            skeleton, type_probs, stem_feats, equiv_bpm, off_sec, _GRID_DIV,
            onset_curve=onset_curve,
            start_bar_filter=s_filter,
            end_bar_filter=e_filter,
        )
        refine_line = (
            f"\n- **采音声学精修**：过滤弱拍虚踩 `{rstats['pruned_weak_fp']}` 拍｜"
            f"净化伪三连音 `{rstats['snapped_pseudo_triplet']}` 拍｜"
            f"补全Chain `{rstats['added_chain_16'] + rstats['added_chain_32']}` 颗"
        )

    # 乐句配置防复读（防 21212 机械循环）+ 双指绝对有解硬保护
    skeleton, _ = diversify_phrase_chords(skeleton, equiv_bpm, off_sec)
    skeleton, _ = enforce_two_finger_solvability(skeleton, equiv_bpm, off_sec)

    # 5. 阶段二：事件级无轨手序自回归 + 实时双手状态机
    _prog(0.92, desc="阶段二：运行无轨手序排键与双手防打结校验…")
    front_events = run_stage2_layout(
        _LAYOUT_MODEL, skeleton, stem_feats, _GRID_DIV, diff_norm, _DEVICE,
        temperature=float(temperature), two_finger_mode=True,
    )
    # 阶段二后纯原地红键文法惩罚（零增键、零增双押）+ 长条尾判清场守护（禁长条结尾塞一颗）
    front_events, _ = cleanup_chain_sandwiches(front_events, equiv_bpm, min_chain_run=3)
    front_events, _ = guard_hold_tail_clearance(front_events)

    # 6. 阶段三（可选）：V0.7 正面条件化双侧编排器 / 仅采Crash重音模式
    left_events: List[Dict] = []
    right_events: List[Dict] = []
    if enable_side:
        two_f_side = float(difficulty) < 14.0
        if "Crash" in str(side_mode):
            _prog(0.95, desc=f"阶段三：正在提取鼓轨 Crash 镲片点缀侧面（{left_region}/{right_region}）…")
            left_events, right_events, _ = decode_crash_side_events(
                str(stem_paths["drums"]), front_events, equiv_bpm, off_sec,
                left_region, right_region,
                side_density_scale=float(side_density), two_finger_mode=two_f_side,
                start_bar_filter=s_filter, end_bar_filter=e_filter,
            )
        elif _SIDE_MODEL is not None:
            _prog(0.95, desc=f"阶段三：运行 V0.7 三面联动侧面编排（{left_region}/{right_region}）…")
            front_cond = build_front_cond_from_events(front_events, stem_feats.shape[0], grid_div=_GRID_DIV)
            front_dens_norm = min((len(front_events) / max(dur, 1.0)) / 12.0, 1.5)
            base_side_nps = np.clip((float(difficulty) - 5.0) * 0.30, 0.4, 3.6) * float(side_density)
            side_dens_norm = min(float(base_side_nps) / 6.0, 1.5)
            side_preds = run_stage3_side(
                _SIDE_MODEL, stem_feats, mert_feats, macro_feats, front_cond, _GRID_DIV,
                diff_norm, front_dens_norm, side_dens_norm,
                parse_region_id(left_region), parse_region_id(right_region),
                style_id, _DEVICE,
            )
            left_events, right_events, _ = decode_v07_sides(
                side_preds, front_events, left_region, right_region,
                grid_div=_GRID_DIV, th_pad=_SIDE_TH_PAD, th_mixer=_SIDE_TH_MIXER,
                side_density_scale=float(side_density), two_finger_mode=two_f_side,
                start_bar_filter=s_filter, end_bar_filter=e_filter,
            )

    tag = f"bar{int(start_bar)}_{int(end_bar)}" if range_only else "full"
    ts_str = time.strftime("%H%M%S")
    out_xml = OUT_DIR / f"{_safe_stem(song_name)}_Lv{int(round(difficulty))}_{tag}_{ts_str}_ai_draft.xml"
    total_assets = write_cmap_xml(
        out_path=out_xml,
        title=f"{song_name}_AI_Draft",
        bpm=equiv_bpm,
        time_offset=off_sec,
        left_region=left_region,
        right_region=right_region,
        face_events={"front": front_events, "left": left_events, "right": right_events},
    )

    # 同步打一个带音频与 info.json 的可直接导入模拟器试玩的 .zip 包
    out_zip = out_xml.with_suffix(".zip")
    diff_name = "GIGA" if difficulty >= 14 else ("MEGA" if difficulty >= 11 else ("HARD" if difficulty >= 7 else "NORMAL"))
    info_json = {
        "musicName": f"{song_name} (AI草稿)",
        "musicComposer": "Unknown",
        "noterName": f"DynamixAI V0.5 ({style_key})",
        "musicFile": f"music{audio_path.suffix.lower()}",
        "difficulties": {diff_name: str(int(round(difficulty)))},
    }
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("info.json", json.dumps(info_json, ensure_ascii=False, indent=2))
        zf.write(out_xml, arcname=f"{diff_name}.xml")
        zf.write(audio_path, arcname=f"music{audio_path.suffix.lower()}")

    # 6. 渲染预览图（自动预览选定小节区间）
    _prog(0.97, desc="正在调用 DynaChartView 渲染高清谱面预览图…")
    p_start = float(start_bar)
    p_end = float(end_bar) if end_bar > start_bar else (p_start + 8.0)
    if not range_only and front_events:
        # 若选区超出曲长，回退到有音符的中段 8 小节
        max_ev_bar = max(e["time"] for e in front_events)
        if p_start >= max_ev_bar:
            p_start = max(0.0, float(int(max_ev_bar // 3)))
            p_end = p_start + 8.0
    preview_png = render_preview_png(out_xml, p_start, p_end)

    n_tap = sum(1 for e in front_events if e["type"] == "NORMAL")
    n_chain = sum(1 for e in front_events if e["type"] == "CHAIN")
    n_hold = sum(1 for e in front_events if e["type"] == "HOLD")
    elapsed = time.perf_counter() - t0
    mode_txt = f"选区生成（第 {start_bar:g}~{end_bar:g} 小节）" if range_only else "整曲正面生成"
    device_txt = f"GPU ({torch.cuda.get_device_name(0)})" if _DEVICE.type == "cuda" else "CPU 通用模式"
    cache_txt = "命中本地特征缓存" if cache_hit else "首次提取已缓存"

    side_line = (
        f"\n- **侧面音符统计（{left_region}/{right_region}）**：左侧 **`{len(left_events)}`** 颗｜右侧 **`{len(right_events)}`** 颗"
        if enable_side
        else ""
    )
    summary = (
        f"### 生成完成（耗时 `{elapsed:.1f}` 秒｜{device_txt}｜{cache_txt}）\n"
        f"- **模式**：{mode_txt}｜**目标难度**：`Lv.{difficulty:g}`｜**风格**：`{style_key}`\n"
        f"- **节拍设置**：`{bpm:g} BPM`（{time_sig_label.split('（')[0]}）｜Offset `{off_sec*1000:+.1f} ms`\n"
        f"- **正面音符统计**：共 **`{len(front_events)}`** 颗（普通 `{n_tap}`｜滑键 `{n_chain}`｜长条 `{n_hold}`｜XML节点 `{total_assets}`）{side_line}{refine_line}\n"
        f"- **预览图区间**：第 `{p_start:g} ~ {min(p_end, p_start+16):g}` 小节（便于导入 DyNode 精修）"
    )
    return preview_png, str(out_xml), str(out_zip), summary


def generate_full_action(
    file_path, bpm, time_sig_label, offset_ms, difficulty, style_choice,
    threshold, chord_bias, temperature, drums_gain, bass_gain, vocals_gain, other_gain,
    start_bar, end_bar, acoustic_refine=True, enable_side=False, side_mode="智能联动（V0.7模型）", left_region="PAD", right_region="PAD", side_density=1.0,
    progress=gr.Progress(),
):
    return generate_chart_action(
        file_path, bpm, time_sig_label, offset_ms, difficulty, style_choice,
        threshold, chord_bias, temperature, drums_gain, bass_gain, vocals_gain, other_gain,
        start_bar, end_bar, acoustic_refine=acoustic_refine,
        enable_side=enable_side, side_mode=side_mode, left_region=left_region, right_region=right_region, side_density=side_density,
        range_only=False, progress=progress,
    )


def generate_range_action(
    file_path, bpm, time_sig_label, offset_ms, difficulty, style_choice,
    threshold, chord_bias, temperature, drums_gain, bass_gain, vocals_gain, other_gain,
    start_bar, end_bar, acoustic_refine=True, enable_side=False, side_mode="智能联动（V0.7模型）", left_region="PAD", right_region="PAD", side_density=1.0,
    progress=gr.Progress(),
):
    return generate_chart_action(
        file_path, bpm, time_sig_label, offset_ms, difficulty, style_choice,
        threshold, chord_bias, temperature, drums_gain, bass_gain, vocals_gain, other_gain,
        start_bar, end_bar, acoustic_refine=acoustic_refine,
        enable_side=enable_side, side_mode=side_mode, left_region=left_region, right_region=right_region, side_density=side_density,
        range_only=True, progress=progress,
    )


def build_ui() -> gr.Blocks:
    init_core_models()
    style_choices = ["DEFAULT（通用Ranked风）"] + [
        f"{k}（授权谱师风）" if k == "Xenokega" else k
        for k in _STYLE_MAP.keys()
        if k != "DEFAULT"
    ]
    device_badge = (
        f"当前推理设备：**GPU 加速（{torch.cuda.get_device_name(0)}）**"
        if _DEVICE.type == "cuda"
        else "当前推理设备：**CPU 通用模式**（首次导入新歌需 1~2 分钟分轨，之后同曲调参几秒秒出）"
    )

    with gr.Blocks(title="Dynamix AI 正面打底草稿助手 V0.5") as demo:
        gr.Markdown(
            f"# Dynamix AI 正面打底草稿助手（V0.5）\n"
            f"基于 `HTDemucs` 四轨分离 + `MERT-v1-95M` 音色语义 + 抗泄洪采音底座 + 事件级无轨手序排键。{device_badge}"
        )

        with gr.Row():
            # 左侧控制面板
            with gr.Column(scale=5):
                file_in = gr.File(
                    label="1. 上传音频或 Dynamix 谱面压缩包（支持 .mp3 / .ogg / .wav / .zip）",
                    file_types=[".mp3", ".ogg", ".wav", ".flac", ".zip"],
                    type="filepath",
                )
                song_status = gr.Markdown("请先拖入一首音频文件。")

                with gr.Group():
                    gr.Markdown("#### 2. 节拍与小节切分")
                    with gr.Row():
                        bpm_in = gr.Number(label="BPM", value=180.0, precision=2)
                        time_sig_in = gr.Dropdown(
                            label="拍号",
                            choices=list(TIME_SIG_BEATS.keys()),
                            value="4/4（常规四拍）",
                        )
                        offset_in = gr.Number(label="首拍偏移 Offset（毫秒）", value=0.0, precision=1)
                    with gr.Row():
                        btn_half = gr.Button("BPM ×0.5（半速）", size="sm")
                        btn_double = gr.Button("BPM ×2（倍速）", size="sm")
                        btn_auto_off = gr.Button("一键自动对齐鼓点 Offset", variant="secondary", size="sm")

                    with gr.Row():
                        start_bar_in = gr.Number(label="起始小节", value=16, precision=0)
                        end_bar_in = gr.Number(label="结束小节", value=24, precision=0)
                        metro_chk = gr.Checkbox(label="叠加节拍器提示音", value=True)
                    btn_preview_audio = gr.Button("试听选中区间音频（核对 BPM 与 Offset）")
                    preview_audio_out = gr.Audio(label="选中区间试听播放器", type="filepath")

                with gr.Group():
                    gr.Markdown("#### 3. 写谱风格与手感参数")
                    with gr.Row():
                        diff_in = gr.Slider(label="目标难度定数（控制自动舍音）", minimum=3.0, maximum=16.0, step=0.5, value=13.0)
                        style_in = gr.Dropdown(label="采音风格", choices=style_choices, value=style_choices[0])
                    with gr.Row():
                        th_in = gr.Slider(label="出键阈值（越高越克制）", minimum=0.35, maximum=0.65, step=0.01, value=0.46)
                        chord_in = gr.Slider(label="双押倾向（负=偏交互，正=偏拍砖）", minimum=-0.35, maximum=0.25, step=0.02, value=-0.15)
                        temp_in = gr.Slider(label="无轨走位灵动度", minimum=0.50, maximum=1.20, step=0.02, value=0.92)
                    refine_chk = gr.Checkbox(
                        label="开启采音声学精修（自动过滤空拍虚踩、净化伪三连音与32分吸附）",
                        value=True,
                    )

                    with gr.Accordion("V0.7 三面联动：启用阶段三侧面生成（PAD / MIXER）", open=True):
                        with gr.Row():
                            enable_side_chk = gr.Checkbox(
                                label="启用侧面自动编排",
                                value=(_SIDE_MODEL is not None),
                            )
                            side_mode_in = gr.Dropdown(
                                label="侧面采音模式",
                                choices=["智能联动（V0.7模型）", "仅采Crash重音（键盘谱推荐）"],
                                value="智能联动（V0.7模型）",
                            )
                        with gr.Row():
                            left_reg_in = gr.Dropdown(label="左侧板型", choices=["PAD", "MIXER", "NONE"], value="MIXER")
                            right_reg_in = gr.Dropdown(label="右侧板型", choices=["PAD", "MIXER", "NONE"], value="PAD")
                            side_dens_in = gr.Slider(label="侧面密度倍率", minimum=0.5, maximum=1.6, step=0.1, value=1.0)

                    with gr.Accordion("进阶：四轨声部舍音推子（拉低可主动舍弃对应声部）", open=False):
                        with gr.Row():
                            g_drums = gr.Slider(label="鼓组 Drums", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                            g_bass = gr.Slider(label="贝斯 Bass", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                        with gr.Row():
                            g_vocals = gr.Slider(label="人声 Vocals", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                            g_other = gr.Slider(label="主旋律/Lead Other", minimum=0.0, maximum=2.0, step=0.1, value=1.0)

                with gr.Row():
                    btn_gen_full = gr.Button("生成整曲正面草稿", variant="primary")
                    btn_gen_range = gr.Button("仅生成选中区间草稿", variant="secondary")

            # 右侧结果展示面板
            with gr.Column(scale=5):
                result_md = gr.Markdown("生成后的谱面统计、高清渲染图和下载链接将显示在这里。")
                preview_img = gr.Image(label="DynaChartView 谱面渲染预览（选中区间，下→上阅读）", type="filepath", height=640)
                with gr.Row():
                    xml_out = gr.File(label="下载正面草稿（.xml，可导入 DyNode）")
                    zip_out = gr.File(label="下载试玩压缩包（.zip，含原曲与配置）")

        gr.Markdown(
            "---\n"
            "**定位与致谢**：本工具仅用于 Dynamix 谱面正面采音打底与学习交流，统一输出标准 `1.0` 键宽，供谱师导入 DyNode 精修大小键与编排侧面。"
            "特别鸣谢初始数据集授权谱师 **Xenokega**，以及开源项目 `Demucs`、`MERT`、`DynaChartView`。"
        )

        # 事件绑定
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
            th_in, chord_in, temp_in, g_drums, g_bass, g_vocals, g_other,
            start_bar_in, end_bar_in, refine_chk,
            enable_side_chk, side_mode_in, left_reg_in, right_reg_in, side_dens_in,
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

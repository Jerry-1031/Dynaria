"""一体化流式断点续跑预处理脚本（专为 480+ 首大数据集设计）。

核心特性：
1. 内存流式执行：HTDemucs 四轨分离后直接在内存中提取 4 轨网格特征与 24kHz MERT-v1-95M 语义，
   不再向硬盘写入 50GB+ 的中间无损 WAV 文件（总磁盘占用仅约 9GB）。
2. 自动断点续跑：若某首歌的所有难度 .npz 与 MERT .npz 均已存在则直接跳过。
3. 增强多难度定数解析：优先读取 info.json，缺失时自动从 XML 文件名（如 G15/M14/H10）提取定数，
   并新增正面同帧多押计数标签 (front_count)，服务 V0.4 两阶段纯正面与无轨排键训练。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chart_parser import ChartData, load_chart_from_zip
from src.credits import load_alias_config, resolve_charter_name

STEMS = ["drums", "bass", "vocals", "other"]
FACES = ["front", "left", "right"]
REGION_TO_ID = {"PAD": 0, "MIXER": 1, "MULTI": 2}
NUM_FRONT_SLOTS = 10
NUM_SIDE_SLOTS = 5
FEAT_SR = 22050
MERT_SR = 24000


def infer_difficulty_level(chart: ChartData) -> str:
    """尽量准确地推断数字难度定数（对多难度舍音学习至关重要）。"""
    if chart.difficulty_level and re.search(r"\d", str(chart.difficulty_level)):
        m = re.search(r"\d+(\.\d+)?", str(chart.difficulty_level))
        if m:
            return m.group(0)
    # 从 difficulty_name（即 XML 文件名，如 MEGA14 / G15 / HARD9）里提取
    m = re.search(r"(\d+)", chart.difficulty_name)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 20:
            return str(val)
    # 按难度名给默认基准定数
    dn = chart.difficulty_name.upper()
    if "CASUAL" in dn:
        return "3"
    if "NORMAL" in dn:
        return "6"
    if "HARD" in dn:
        return "9"
    if "MEGA" in dn:
        return "13"
    if "GIGA" in dn:
        return "15"
    if "TERA" in dn:
        return "16"
    return "12"


def estimate_fine_offset_from_arrays(
    y_drums: np.ndarray,
    y_other: np.ndarray,
    chart: ChartData,
    sr: int = FEAT_SR,
    hop_length: int = 256,
    max_shift_ms: float = 120.0,
    step_ms: float = 2.0,
) -> float:
    if not chart.notes:
        return 0.0
    onset_d = librosa.onset.onset_strength(y=y_drums, sr=sr, hop_length=hop_length)
    onset_o = librosa.onset.onset_strength(y=y_other, sr=sr, hop_length=hop_length)
    t_min = min(len(onset_d), len(onset_o))
    if t_min < 8:
        return 0.0
    env = (
        0.7 * (onset_d[:t_min] / (np.percentile(onset_d[:t_min], 99) + 1e-6))
        + 0.3 * (onset_o[:t_min] / (np.percentile(onset_o[:t_min], 99) + 1e-6))
    )
    frame_times = librosa.frames_to_time(np.arange(t_min), sr=sr, hop_length=hop_length)
    note_times = np.array(sorted({round(n.start_sec, 4) for n in chart.notes}), dtype=np.float32)

    shifts_ms = np.arange(-max_shift_ms, max_shift_ms + 1e-6, step_ms, dtype=np.float32)
    best_shift_ms = 0.0
    best_score = -1.0
    for sh in shifts_ms:
        score = float(np.interp(note_times + sh / 1000.0, frame_times, env, left=0.0, right=0.0).mean())
        if score > best_score:
            best_score = score
            best_shift_ms = float(sh)
    return best_shift_ms / 1000.0


def extract_stem_features_from_mono(
    y: np.ndarray,
    grid_times: np.ndarray,
    sr: int = FEAT_SR,
    hop_length: int = 256,
    n_mels: int = 64,
) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=1024, hop_length=hop_length, n_mels=n_mels, fmin=30, fmax=sr // 2
    )
    log_mel = (librosa.power_to_db(mel, ref=np.max) + 40.0) / 40.0

    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)[None, :]
    onset = onset / (np.percentile(onset, 99) + 1e-6)

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)
    rms = rms / (np.percentile(rms, 99) + 1e-6)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=2048, hop_length=hop_length)

    t_min = min(log_mel.shape[1], onset.shape[1], rms.shape[1], chroma.shape[1])
    feats = np.concatenate(
        [log_mel[:, :t_min], onset[:, :t_min], rms[:, :t_min], chroma[:, :t_min]],
        axis=0,
    )
    frame_times = librosa.frames_to_time(np.arange(t_min), sr=sr, hop_length=hop_length)

    grid_feats = np.empty((len(grid_times), feats.shape[0]), dtype=np.float32)
    for ch in range(feats.shape[0]):
        grid_feats[:, ch] = np.interp(grid_times, frame_times, feats[ch], left=0.0, right=0.0)
    return grid_feats


def build_grid_labels(chart: ChartData, num_steps: int, grid_div: int) -> Dict[str, np.ndarray]:
    labels = np.zeros((num_steps, 3, 4), dtype=np.float32)
    front_slots = np.zeros((num_steps, NUM_FRONT_SLOTS), dtype=np.float32)
    side_slots = np.zeros((num_steps, 2, NUM_SIDE_SLOTS), dtype=np.float32)
    front_count = np.zeros(num_steps, dtype=np.int8)
    pos_sum = np.zeros((num_steps, 3), dtype=np.float32)
    wid_sum = np.zeros((num_steps, 3), dtype=np.float32)
    cnt = np.zeros((num_steps, 3), dtype=np.float32)

    face_to_idx = {f: i for i, f in enumerate(FACES)}

    for note in chart.notes:
        f_idx = face_to_idx[note.face]
        s_idx = int(round(note.start_bar * grid_div))
        if s_idx < 0 or s_idx >= num_steps:
            continue

        if note.note_type == "NORMAL":
            labels[s_idx, f_idx, 0] = 1.0
        elif note.note_type == "CHAIN":
            labels[s_idx, f_idx, 1] = 1.0
        elif note.note_type == "HOLD":
            labels[s_idx, f_idx, 2] = 1.0
            e_idx = min(num_steps - 1, max(s_idx, int(round(note.end_bar * grid_div))))
            if e_idx > s_idx:
                labels[s_idx + 1 : e_idx + 1, f_idx, 3] = 1.0

        pos_clamped = float(np.clip(note.center_pos, 0.0, 4.999))
        if f_idx == 0:
            slot = min(NUM_FRONT_SLOTS - 1, int(pos_clamped / 5.0 * NUM_FRONT_SLOTS))
            front_slots[s_idx, slot] = 1.0
            front_count[s_idx] = min(3, int(front_count[s_idx]) + 1)
        else:
            slot = min(NUM_SIDE_SLOTS - 1, int(pos_clamped / 5.0 * NUM_SIDE_SLOTS))
            side_slots[s_idx, f_idx - 1, slot] = 1.0

        pos_sum[s_idx, f_idx] += note.center_pos
        wid_sum[s_idx, f_idx] += note.visual_width
        cnt[s_idx, f_idx] += 1.0

    positions = np.where(cnt > 0, pos_sum / np.maximum(cnt, 1.0), 2.5).astype(np.float32)
    widths = np.where(cnt > 0, wid_sum / np.maximum(cnt, 1.0), 1.0).astype(np.float32)

    return {
        "labels": labels,
        "front_slots": front_slots,
        "side_slots": side_slots,
        "front_count": front_count,
        "positions": positions,
        "widths": widths,
    }


@torch.no_grad()
def extract_mert_from_audio_file(
    audio_path: Path,
    mert_model: AutoModel,
    device: torch.device,
    chunk_sec: float = 30.0,
) -> Tuple[np.ndarray, float]:
    wav_24k, _ = librosa.load(str(audio_path), sr=MERT_SR, mono=True)
    peak = float(np.max(np.abs(wav_24k))) + 1e-6
    wav_24k = (wav_24k / peak).astype(np.float32)
    dur = len(wav_24k) / float(MERT_SR)

    chunk_samples = int(chunk_sec * MERT_SR)
    chunks_out = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for start in range(0, len(wav_24k), chunk_samples):
        seg = wav_24k[start : start + chunk_samples]
        if len(seg) < MERT_SR // 4:
            seg = np.pad(seg, (0, MERT_SR // 4 - len(seg)))
        x = torch.from_numpy(seg).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h = mert_model(x).last_hidden_state[0].float().cpu().numpy()
        chunks_out.append(h)

    return np.concatenate(chunks_out, axis=0).astype(np.float16), dur


def safe_filename(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip()


def process_one_zip(
    zip_path: Path,
    feat_dir: Path,
    mert_dir: Path,
    sep_cache_dir: Path,
    separator,
    mert_model: AutoModel,
    device: torch.device,
    alias_cfg: Dict,
    grid_div: int,
) -> Tuple[int, int, str]:
    """处理单个 zip，返回 (新增/更新谱面数, 跳过谱面数, 状态摘要)。"""
    charts, audio_member = load_chart_from_zip(zip_path)
    if not charts or not audio_member:
        return 0, 0, "无有效谱面或音频"

    song_id = zip_path.stem
    mert_path = mert_dir / f"{song_id}.npz"

    # 检查断点续跑：哪些难度的 feature 还没生成
    pending_charts: List[Tuple[ChartData, Path]] = []
    skipped = 0
    for c in charts:
        out_name = f"{safe_filename(song_id)}__{safe_filename(c.difficulty_name)}.npz"
        out_path = feat_dir / out_name
        if out_path.exists():
            skipped += 1
        else:
            pending_charts.append((c, out_path))

    if not pending_charts and mert_path.exists():
        return 0, skipped, "已缓存跳过"

    with zipfile.ZipFile(zip_path, "r") as zf, tempfile.TemporaryDirectory() as td:
        tmp_audio = Path(td) / Path(audio_member).name
        tmp_audio.write_bytes(zf.read(audio_member))
        duration = float(librosa.get_duration(path=str(tmp_audio)))

        # 1. 提取 MERT（若尚未缓存）
        if not mert_path.exists():
            mert_seq, mert_dur = extract_mert_from_audio_file(tmp_audio, mert_model, device)
            np.savez_compressed(
                mert_path,
                mert=mert_seq,
                duration_sec=np.float32(mert_dur),
                fps=np.float32(len(mert_seq) / max(mert_dur, 1e-4)),
            )

        if not pending_charts:
            return 0, skipped, "仅补齐MERT"

        # 2. 获取 4 轨 22050Hz 单声道内存数组（优先复用历史 sep_cache，否则内存流式跑 Demucs 不写 WAV）
        stem_mono: Dict[str, np.ndarray] = {}
        cached_dir = sep_cache_dir / song_id
        if all((cached_dir / f"{s}.wav").exists() for s in STEMS):
            for s in STEMS:
                y, _ = librosa.load(str(cached_dir / f"{s}.wav"), sr=FEAT_SR, mono=True)
                stem_mono[s] = y
        else:
            _, separated = separator.separate_audio_file(tmp_audio)
            sep_sr = separator.samplerate
            for s in STEMS:
                mono = separated[s].mean(dim=0).detach().cpu().numpy().astype(np.float32)
                if sep_sr != FEAT_SR:
                    mono = librosa.resample(mono, orig_sr=sep_sr, target_sr=FEAT_SR)
                stem_mono[s] = mono
            del separated
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 3. 对该曲目下所有待处理难度提取对齐特征与标签
        done_cnt = 0
        for chart, out_path in pending_charts:
            if chart.bar_per_min <= 0 or not chart.notes:
                continue
            sec_per_bar = 60.0 / chart.bar_per_min
            est_bars = int(np.ceil((duration - chart.time_offset) / sec_per_bar))
            note_bars = int(np.ceil(max((n.end_bar for n in chart.notes), default=1.0))) + 1
            # 防止异常超高 BPM 导致单曲帧数爆炸（上限 1200 小节 ≈ 57600 帧）
            max_bar = min(max(est_bars, note_bars, 4), 1200)
            num_steps = max_bar * grid_div
            grid_bars = np.arange(num_steps, dtype=np.float32) / float(grid_div)

            fine_offset_sec = estimate_fine_offset_from_arrays(stem_mono["drums"], stem_mono["other"], chart)
            grid_times = grid_bars * sec_per_bar + chart.time_offset + fine_offset_sec

            stem_feats = [extract_stem_features_from_mono(stem_mono[s], grid_times) for s in STEMS]
            features = np.stack(stem_feats, axis=1).astype(np.float16)
            target = build_grid_labels(chart, num_steps, grid_div)

            canonical_charter = resolve_charter_name(chart.charter, song_id, alias_cfg)
            diff_level = infer_difficulty_level(chart)

            meta = {
                "song_id": song_id,
                "title": chart.title,
                "composer": chart.composer,
                "charter": canonical_charter,
                "charter_raw": chart.charter,
                "difficulty_name": chart.difficulty_name,
                "difficulty_level": diff_level,
                "is_ranked": chart.is_ranked,
                "bpm": chart.bpm,
                "bar_per_min": chart.bar_per_min,
                "time_offset": chart.time_offset,
                "fine_offset_ms": round(fine_offset_sec * 1000.0, 2),
                "left_region": chart.left_region,
                "right_region": chart.right_region,
                "left_region_id": REGION_TO_ID.get(chart.left_region, 0),
                "right_region_id": REGION_TO_ID.get(chart.right_region, 0),
                "grid_div": grid_div,
                "num_steps": num_steps,
                "duration_sec": round(duration, 3),
                "note_count": len(chart.notes),
                "front_note_count": sum(1 for n in chart.notes if n.face == "front"),
            }

            np.savez_compressed(
                out_path,
                features=features,
                labels=target["labels"],
                front_slots=target["front_slots"],
                side_slots=target["side_slots"],
                front_count=target["front_count"],
                positions=target["positions"],
                widths=target["widths"],
                meta_json=json.dumps(meta, ensure_ascii=False),
            )
            done_cnt += 1

    return done_cnt, skipped, "完成"


def main() -> None:
    parser = argparse.ArgumentParser(description="全量流式断点续跑预处理（Demucs + MERT + 特征对齐）")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--sep-dir", type=Path, default=ROOT_DIR / "data" / "separated")
    parser.add_argument("--grid-div", type=int, default=48)
    args = parser.parse_args()

    args.feat_dir.mkdir(parents=True, exist_ok=True)
    args.mert_dir.mkdir(parents=True, exist_ok=True)

    zips = sorted(args.raw_dir.rglob("*.zip"))
    print(f"扫描到 {len(zips)} 个 .zip 谱面压缩包，正在加载 HTDemucs 与 MERT-v1-95M 到 GPU...", flush=True)

    from demucs.api import Separator

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    separator = Separator(model="htdemucs", device=str(device), progress=False)
    mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(device)
    alias_cfg = load_alias_config()

    t_start = time.perf_counter()
    total_new = 0
    total_skip = 0
    processed_new_zips = 0
    failed: List[Tuple[str, str]] = []

    for idx, zp in enumerate(zips, 1):
        t0 = time.perf_counter()
        try:
            n_new, n_skip, status = process_one_zip(
                zp, args.feat_dir, args.mert_dir, args.sep_dir,
                separator, mert_model, device, alias_cfg, args.grid_div,
            )
            total_new += n_new
            total_skip += n_skip
            if n_new > 0:
                processed_new_zips += 1
                dt = time.perf_counter() - t0
                avg = (time.perf_counter() - t_start) / max(processed_new_zips, 1)
                rem_zips = len(zips) - idx
                eta_min = rem_zips * avg / 60.0
                if processed_new_zips <= 5 or processed_new_zips % 10 == 0 or idx == len(zips):
                    print(
                        f"[{idx:03d}/{len(zips)}] +{n_new}谱面 ({dt:.1f}s) | {zp.stem[:36]} | "
                        f"累计新增={total_new} 跳过={total_skip} | 预计剩余={eta_min:.1f}分钟",
                        flush=True,
                    )
        except Exception as exc:
            failed.append((zp.name, str(exc)))
            print(f"[{idx:03d}/{len(zips)}] [跳过异常] {zp.name}: {exc}", flush=True)

    total_min = (time.perf_counter() - t_start) / 60.0
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(
        f"\n全量预处理完成！耗时 {total_min:.1f} 分钟 | "
        f"新增谱面={total_new} | 跳过已缓存={total_skip} | 异常={len(failed)} | GPU峰值显存={peak_gb:.2f}GB",
        flush=True,
    )
    if failed:
        print("异常清单:", failed[:20], flush=True)


if __name__ == "__main__":
    main()

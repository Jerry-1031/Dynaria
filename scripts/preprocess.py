"""批量预处理脚本：
1. 从 data/raw 下的 .zip 压缩包提取音频与谱面
2. 使用 Demucs (htdemucs) 在 GPU 上分离 4 条音轨 (drums/bass/vocals/other)
3. 提取 4 轨声学特征并重采样对齐到 1/48 小节音乐网格
4. 构建三面多标签训练目标张量，保存为 data/features/<song_id>.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import librosa
import numpy as np
import soundfile as sf
import torch

# 确保能导入项目根目录下的 src
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chart_parser import ChartData, load_chart_from_zip

STEMS = ["drums", "bass", "vocals", "other"]
FACES = ["front", "left", "right"]
REGION_TO_ID = {"PAD": 0, "MIXER": 1, "MULTI": 2}


def separate_stems(
    audio_path: Path,
    out_dir: Path,
    separator,
) -> Dict[str, Path]:
    """调用 Demucs 分离四轨并缓存为 WAV（已存在则跳过）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_paths = {s: out_dir / f"{s}.wav" for s in STEMS}
    if all(p.exists() for p in stem_paths.values()):
        return stem_paths

    _, separated = separator.separate_audio_file(audio_path)
    sr = separator.samplerate
    for stem in STEMS:
        wav_tensor = separated[stem].detach().cpu().numpy().T  # [samples, channels]
        sf.write(stem_paths[stem], wav_tensor, sr, subtype="PCM_16")
    return stem_paths


def estimate_fine_offset_sec(
    stem_paths: Dict[str, Path],
    chart: ChartData,
    sr: int = 22050,
    hop_length: int = 256,
    max_shift_ms: float = 120.0,
    step_ms: float = 2.0,
) -> float:
    """通过谱面音符脉冲与鼓组/全轨起音包络的互相关，估算精细相位偏移（秒）。

    返回 fine_offset_sec：音频特征采样点应加上该偏移量，使音符与鼓点起音峰值精准对齐。
    """
    if not chart.notes:
        return 0.0

    # 优先使用 drums(权重0.7) + other(权重0.3) 的起音强度包络
    y_drums, _ = librosa.load(str(stem_paths["drums"]), sr=sr, mono=True)
    y_other, _ = librosa.load(str(stem_paths["other"]), sr=sr, mono=True)
    onset_d = librosa.onset.onset_strength(y=y_drums, sr=sr, hop_length=hop_length)
    onset_o = librosa.onset.onset_strength(y=y_other, sr=sr, hop_length=hop_length)
    t_min = min(len(onset_d), len(onset_o))
    env = 0.7 * (onset_d[:t_min] / (np.percentile(onset_d[:t_min], 99) + 1e-6)) + \
          0.3 * (onset_o[:t_min] / (np.percentile(onset_o[:t_min], 99) + 1e-6))
    frame_times = librosa.frames_to_time(np.arange(t_min), sr=sr, hop_length=hop_length)

    note_times = np.array(sorted({round(n.start_sec, 4) for n in chart.notes}), dtype=np.float32)
    shifts_ms = np.arange(-max_shift_ms, max_shift_ms + 1e-6, step_ms, dtype=np.float32)
    best_shift_ms = 0.0
    best_score = -1.0

    for sh in shifts_ms:
        sampled = np.interp(note_times + sh / 1000.0, frame_times, env, left=0.0, right=0.0)
        score = float(sampled.mean())
        if score > best_score:
            best_score = score
            best_shift_ms = float(sh)

    return best_shift_ms / 1000.0


def extract_stem_grid_features(
    wav_path: Path,
    grid_times: np.ndarray,
    sr: int = 22050,
    hop_length: int = 256,
    n_mels: int = 64,
) -> np.ndarray:
    """提取单条音轨的声学特征，并线性插值对齐到 grid_times（秒）。

    返回形状: [T_grid, n_mels + 1 + 1 + 12] = [T_grid, 78]
    """
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)

    # 1. Log-Mel 频谱 [n_mels, T_frames]
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=1024, hop_length=hop_length, n_mels=n_mels, fmin=30, fmax=sr // 2
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # 标准化到大致 [-1, 1]
    log_mel = (log_mel + 40.0) / 40.0

    # 2. 起音瞬态强度 [1, T_frames]
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)[None, :]
    onset = onset / (np.percentile(onset, 99) + 1e-6)

    # 3. RMS 能量 [1, T_frames]
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)
    rms = rms / (np.percentile(rms, 99) + 1e-6)

    # 4. Chroma 音高轮廓 [12, T_frames]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=2048, hop_length=hop_length)

    t_min = min(log_mel.shape[1], onset.shape[1], rms.shape[1], chroma.shape[1])
    feats = np.concatenate(
        [log_mel[:, :t_min], onset[:, :t_min], rms[:, :t_min], chroma[:, :t_min]],
        axis=0,
    )  # [78, T_frames]

    frame_times = librosa.frames_to_time(np.arange(t_min), sr=sr, hop_length=hop_length)

    # 向量化插值到音乐网格时间点
    grid_feats = np.empty((len(grid_times), feats.shape[0]), dtype=np.float32)
    for ch in range(feats.shape[0]):
        grid_feats[:, ch] = np.interp(grid_times, frame_times, feats[ch], left=0.0, right=0.0)
    return grid_feats


def extract_4stems_v11_from_arrays(
    stem_mono: Dict[str, np.ndarray],
    grid_times: np.ndarray,
    sr: int = 22050,
    hop_length: int = 256,
    n_mels: int = 64,
) -> np.ndarray:
    """V1.1 四轨联合声学特征提取（训练与推理严格共用同一函数，零训推漂移）。

    返回形状: [T_grid, 4, 81] float32
    - ch 0..63:  log_mel (单轨峰参考，范围约 [-1, 1]，与 V1.0 通道语义完全兼容)
    - ch 64:     邻域最大值池化起音强度（半格窗口 [t-0.45*dt, t+0.45*dt]，杜绝单点插值漏瞬态尖峰）
    - ch 65:     单轨 P99 归一化 RMS
    - ch 66..77: 双分辨率 Chroma（drums/vocals/other 用 n_fft=1024 提升高速16分换音锐度；bass 用 n_fft=2048 保低频音准）
    - ch 78:     stem_dom — 真实混音响度占比 rms_raw[s] / (sum_k rms_raw[k] + 1e-6) ∈ [0, 1]（根治空轨底噪被放大）
    - ch 79:     rel_mix_db — 单轨相对总混音 P95 峰值的 dB 电平（保留前奏/高潮真实动态反差）
    - ch 80:     onset_peak_dt — 瞬态峰值在半格窗口内的有符号微偏移 ∈ [-1, 1]（区分正落本格 vs 偏早/偏晚）
    """
    t_grid = len(grid_times)
    if t_grid == 0:
        return np.zeros((0, 4, 81), dtype=np.float32)

    dt_grid = float(np.median(np.diff(grid_times))) if t_grid > 1 else 0.025
    half_win = max(0.008, 0.45 * dt_grid)

    raw_rms_list: List[np.ndarray] = []
    per_stem_pack = []
    min_frames = None

    for s in STEMS:
        y = np.asarray(stem_mono[s], dtype=np.float32)
        if len(y) < 1024:
            y = np.pad(y, (0, 1024 - len(y)))
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=1024, hop_length=hop_length, n_mels=n_mels, fmin=30, fmax=sr // 2
        )
        log_mel = (librosa.power_to_db(mel, ref=np.max) + 40.0) / 40.0

        onset_raw = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length).astype(np.float32)
        onset_norm = onset_raw / (float(np.percentile(onset_raw, 99)) + 1e-6)

        rms_raw = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)[0].astype(np.float32)
        rms_norm = rms_raw / (float(np.percentile(rms_raw, 99)) + 1e-6)

        chroma_nfft = 2048 if s == "bass" else 1024
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=chroma_nfft, hop_length=hop_length).astype(np.float32)

        n_f = min(log_mel.shape[1], len(onset_norm), len(rms_raw), chroma.shape[1])
        min_frames = n_f if min_frames is None else min(min_frames, n_f)
        raw_rms_list.append(rms_raw)
        per_stem_pack.append((log_mel, onset_norm, rms_norm, chroma))

    assert min_frames is not None and min_frames > 0
    frame_times = librosa.frames_to_time(np.arange(min_frames), sr=sr, hop_length=hop_length).astype(np.float32)

    # 预计算每格的邻域帧起止索引 [lo_idx, hi_idx) 用于向量化峰值池化
    lo_idx = np.clip(np.searchsorted(frame_times, grid_times - half_win, side="left"), 0, min_frames - 1)
    hi_idx = np.clip(np.searchsorted(frame_times, grid_times + half_win, side="right"), lo_idx + 1, min_frames)

    rms_stack = np.stack([r[:min_frames] for r in raw_rms_list], axis=0)  # [4, F]
    rms_sum = rms_stack.sum(axis=0) + 1e-6  # [F]
    mix_p95 = float(np.percentile(rms_sum, 95)) + 1e-6
    stem_dom_all = rms_stack / rms_sum[None, :]  # [4, F]
    rel_db_all = np.clip((20.0 * np.log10((rms_stack + 1e-6) / mix_p95) + 40.0) / 40.0, 0.0, 1.5).astype(np.float32)

    out = np.empty((t_grid, 4, 81), dtype=np.float32)
    for si, (log_mel, onset_norm, rms_norm, chroma) in enumerate(per_stem_pack):
        on_s = onset_norm[:min_frames]
        # ch 0..63: log_mel
        for c in range(n_mels):
            out[:, si, c] = np.interp(grid_times, frame_times, log_mel[c, :min_frames], left=-1.0, right=-1.0)
        # ch 64 & ch 80: 半格邻域最大值池化起音 + 峰值微偏移
        peak_on = np.empty(t_grid, dtype=np.float32)
        peak_dt = np.zeros(t_grid, dtype=np.float32)
        for ti in range(t_grid):
            a, b = int(lo_idx[ti]), int(hi_idx[ti])
            seg = on_s[a:b]
            k = int(np.argmax(seg))
            v = float(seg[k])
            peak_on[ti] = v
            if v >= 0.05:
                peak_dt[ti] = float(np.clip((frame_times[a + k] - grid_times[ti]) / half_win, -1.0, 1.0))
        out[:, si, 64] = peak_on
        # ch 65: 单轨 RMS
        out[:, si, 65] = np.interp(grid_times, frame_times, rms_norm[:min_frames], left=0.0, right=0.0)
        # ch 66..77: 双分辨率 Chroma
        for c in range(12):
            out[:, si, 66 + c] = np.interp(grid_times, frame_times, chroma[c, :min_frames], left=0.0, right=0.0)
        # ch 78: 真实混音响度占比
        out[:, si, 78] = np.interp(grid_times, frame_times, stem_dom_all[si], left=0.25, right=0.25)
        # ch 79: 相对总混音峰值 dB 电平
        out[:, si, 79] = np.interp(grid_times, frame_times, rel_db_all[si], left=0.0, right=0.0)
        # ch 80: 瞬态峰值有符号微偏移
        out[:, si, 80] = peak_dt

    return out


def extract_4stems_v11_from_paths(
    stem_paths: Dict[str, Path],
    grid_times: np.ndarray,
    sr: int = 22050,
    hop_length: int = 256,
    n_mels: int = 64,
) -> np.ndarray:
    """从四轨 WAV 路径提取 V1.1 联合特征 [T_grid, 4, 81]。"""
    stem_mono: Dict[str, np.ndarray] = {}
    for s in STEMS:
        y, _ = librosa.load(str(stem_paths[s]), sr=sr, mono=True)
        stem_mono[s] = y
    return extract_4stems_v11_from_arrays(stem_mono, grid_times, sr=sr, hop_length=hop_length, n_mels=n_mels)


NUM_FRONT_SLOTS = 10
NUM_SIDE_SLOTS = 5


def build_grid_labels(
    chart: ChartData,
    num_steps: int,
    grid_div: int,
) -> Dict[str, np.ndarray]:
    """将谱面音符编码到音乐网格上。

    labels:      [T, 3, 4]  float32 -> 3面 x (NORMAL, CHAIN, HOLD_START, HOLD_BODY)
    front_slots: [T, 10]    float32 -> 底面 10 个横坐标槽位 [0, 5] 分布（支持同帧双押）
    side_slots:  [T, 2, 5]  float32 -> 左/右面各 5 个槽位分布
    positions:   [T, 3]     float32 -> 该格出键的平均中心坐标（兼容字段）
    widths:      [T, 3]     float32 -> 该格出键的平均正面等效视觉宽度（无键为 1.0）
    """
    labels = np.zeros((num_steps, 3, 4), dtype=np.float32)
    front_slots = np.zeros((num_steps, NUM_FRONT_SLOTS), dtype=np.float32)
    side_slots = np.zeros((num_steps, 2, NUM_SIDE_SLOTS), dtype=np.float32)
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
            e_idx = min(num_steps - 1, max(s_idx, int(round(note.end_bar * grid_div))))
            # 剥离 0 长黄条（伪点，dur=0）与极短 1 格微条：它们实际是不占手的重音单点，归回 NORMAL 防止污染 Hold 标签
            if e_idx - s_idx < 2:
                labels[s_idx, f_idx, 0] = 1.0
            else:
                labels[s_idx, f_idx, 2] = 1.0
                labels[s_idx + 1 : e_idx + 1, f_idx, 3] = 1.0

        # 映射到空间槽位（允许同一帧多个槽位同时为 1，天然表达双押/多押）
        pos_clamped = float(np.clip(note.center_pos, 0.0, 4.999))
        if f_idx == 0:
            slot = min(NUM_FRONT_SLOTS - 1, int(pos_clamped / 5.0 * NUM_FRONT_SLOTS))
            front_slots[s_idx, slot] = 1.0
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
        "positions": positions,
        "widths": widths,
    }


def process_zip(
    zip_path: Path,
    sep_root: Path,
    feat_root: Path,
    separator,
    grid_div: int,
) -> List[Dict]:
    charts, audio_member = load_chart_from_zip(zip_path)
    if not charts or not audio_member:
        print(f"[跳过] {zip_path.name}: 未找到有效谱面或音频")
        return []

    song_id = zip_path.stem
    t0 = time.perf_counter()

    with zipfile.ZipFile(zip_path, "r") as zf, tempfile.TemporaryDirectory() as td:
        tmp_audio = Path(td) / Path(audio_member).name
        tmp_audio.write_bytes(zf.read(audio_member))
        duration = librosa.get_duration(path=str(tmp_audio))

        t_sep0 = time.perf_counter()
        stem_paths = separate_stems(tmp_audio, sep_root / song_id, separator)
        t_sep = time.perf_counter() - t_sep0

    results = []
    for chart in charts:
        t_feat0 = time.perf_counter()
        sec_per_bar = 60.0 / chart.bar_per_min
        max_bar = max(
            int(np.ceil(duration / sec_per_bar + chart.time_offset)),
            int(np.ceil(max((n.end_bar for n in chart.notes), default=1.0))) + 1,
        )
        num_steps = max_bar * grid_div
        grid_bars = np.arange(num_steps, dtype=np.float32) / float(grid_div)
        fine_offset_sec = estimate_fine_offset_sec(stem_paths, chart)
        # Dynamix 官方公式: audio_sec = (m_time - m_timeOffset) * sec_per_bar
        grid_times = (grid_bars - chart.time_offset) * sec_per_bar + fine_offset_sec

        stem_feats = [extract_stem_grid_features(stem_paths[s], grid_times) for s in STEMS]
        # 形状: [T_grid, 4, 78]
        features = np.stack(stem_feats, axis=1).astype(np.float16)

        target = build_grid_labels(chart, num_steps, grid_div)
        t_feat = time.perf_counter() - t_feat0

        out_name = f"{song_id}__{chart.difficulty_name}.npz"
        out_path = feat_root / out_name
        meta = {
            "song_id": song_id,
            "title": chart.title,
            "composer": chart.composer,
            "charter": chart.charter,
            "difficulty_name": chart.difficulty_name,
            "difficulty_level": chart.difficulty_level,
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
        }

        np.savez_compressed(
            out_path,
            features=features,
            labels=target["labels"],
            front_slots=target["front_slots"],
            side_slots=target["side_slots"],
            positions=target["positions"],
            widths=target["widths"],
            meta_json=json.dumps(meta, ensure_ascii=False),
        )

        total_sec = time.perf_counter() - t0
        info = {
            "file": out_name,
            "shape_features": list(features.shape),
            "shape_labels": list(target["labels"].shape),
            "positive_events": int(target["labels"][:, :, :3].sum()),
            "sep_sec": round(t_sep, 2),
            "feat_sec": round(t_feat, 2),
            "total_sec": round(total_sec, 2),
            "npz_mb": round(out_path.stat().st_size / 1024 / 1024, 2),
        }
        results.append(info)
        print(
            f"[完成] {chart.title} [{chart.difficulty_name}] | "
            f"特征={tuple(features.shape)} | 相位校准={fine_offset_sec*1000:+.1f}ms | "
            f"分轨={t_sep:.1f}s | 提特征={t_feat:.1f}s | 产出={info['npz_mb']}MB"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix 谱面与四轨音频预处理管线")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--sep-dir", type=Path, default=ROOT_DIR / "data" / "separated")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--grid-div", type=int, default=48, help="每小节切分格数（默认48，兼顾1/16与1/24三连音）")
    parser.add_argument("--model", type=str, default="htdemucs", help="Demucs 分轨模型名称")
    args = parser.parse_args()

    args.sep_dir.mkdir(parents=True, exist_ok=True)
    args.feat_dir.mkdir(parents=True, exist_ok=True)

    zips = sorted(args.raw_dir.rglob("*.zip"))
    if not zips:
        print(f"未在 {args.raw_dir} 下找到任何 .zip 谱面文件。")
        return

    print(f"共发现 {len(zips)} 个谱面压缩包，正在加载 Demucs ({args.model}) 到 GPU...")
    from demucs.api import Separator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    separator = Separator(model=args.model, device=device, progress=False)

    all_results = []
    failed = []
    for zp in zips:
        try:
            all_results.extend(process_zip(zp, args.sep_dir, args.feat_dir, separator, args.grid_div))
        except Exception as exc:
            failed.append((zp.name, str(exc)))
            print(f"[跳过异常] {zp.name}: {exc}")

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        print(f"\n预处理全部完成！成功={len(all_results)} 张谱面 | 跳过={len(failed)} | GPU 峰值显存占用: {peak_gb:.2f} GB")
        if failed:
            print("跳过清单:", failed)


if __name__ == "__main__":
    main()

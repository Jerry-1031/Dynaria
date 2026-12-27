"""V1.1 流式全库特征重提脚本（彻底修复 m_timeOffset 单位符号反转 Bug + 注入真实混音响度比与邻域峰值起音）。

输出至独立目录 data/features_v11/（不覆盖旧版 data/features/），支持断点续跑：
1. 修复致命时间轴公式：grid_times = (grid_bars - chart.time_offset) * sec_per_bar + fine_offset_sec
2. 复用已有 data/mert/*.npz 缓存（无需重跑 MERT，仅缺失时按重叠切块补提）
3. 流式 HTDemucs 四轨分离（不落盘 50GB 中间 WAV），调用共享函数 extract_4stems_v11_from_arrays 提取 [T, 4, 81] 特征：
   - ch 0..63:  log_mel
   - ch 64:     半格邻域最大值池化起音（防单点插值漏瞬态）
   - ch 65:     单轨 P99 归一化 RMS
   - ch 66..77: 双分辨率 Chroma（drums/vocals/other 用 n_fft=1024 提高速 Lead 换音锐度；bass 用 n_fft=2048）
   - ch 78:     stem_dom（四轨真实混音响度占比，杜绝空轨底噪被放大）
   - ch 79:     rel_mix_db（相对总混音 P95 峰值的真实 dB 电平）
   - ch 80:     onset_peak_dt（瞬态峰值相对格点的有符号微偏移）
4. 净化零长/1格伪 Hold（归回 NORMAL），保留同帧 Tap+Hold 多标签，并额外保存 side_counts、grid_offset_sec 与归一化曲名组键 audio_group_id。
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import librosa
import numpy as np
import torch
from transformers import AutoModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.preprocess import STEMS, extract_4stems_v11_from_arrays
from scripts.preprocess_all import (
    FEAT_SR,
    MERT_SR,
    NUM_FRONT_SLOTS,
    NUM_SIDE_SLOTS,
    estimate_fine_offset_from_arrays,
    infer_difficulty_level,
    safe_filename,
)
from src.chart_parser import ChartData, load_chart_from_zip
from src.credits import load_alias_config, resolve_charter_name

FACES = ["front", "left", "right"]


def normalize_audio_group_id(title: str, duration_sec: float) -> str:
    """按规范化曲名＋时长桶（4秒粒度）构造同曲聚合 ID，防止同曲多谱师/多前缀跨集泄漏。"""
    s = (title or "").lower()
    # 剥离常见难度/谱师括号前缀，如 [G15]、[M13,G15]、(charter)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"\([^\)]*\)", " ", s)
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff\u3040-\u30ff]+", "", s)
    dur_bucket = int(round(duration_sec / 4.0)) * 4
    return f"{s or 'unknown'}__{dur_bucket}s"


def build_grid_labels_v11(chart: ChartData, num_steps: int, grid_div: int) -> Dict[str, np.ndarray]:
    """构建 V1.1 三面网格标签（净化零长伪 Hold + 保留同帧多键型与三面计数）。"""
    labels = np.zeros((num_steps, 3, 4), dtype=np.float32)
    front_slots = np.zeros((num_steps, NUM_FRONT_SLOTS), dtype=np.float32)
    side_slots = np.zeros((num_steps, 2, NUM_SIDE_SLOTS), dtype=np.float32)
    front_count = np.zeros(num_steps, dtype=np.int8)
    side_counts = np.zeros((num_steps, 2), dtype=np.int8)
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
            # 净化零长/1格伪黄条（不占手装饰点），归回 NORMAL
            if e_idx - s_idx < 2:
                labels[s_idx, f_idx, 0] = 1.0
            else:
                labels[s_idx, f_idx, 2] = 1.0
                labels[s_idx + 1 : e_idx + 1, f_idx, 3] = 1.0

        pos_clamped = float(np.clip(note.center_pos, 0.0, 4.999))
        if f_idx == 0:
            slot = min(NUM_FRONT_SLOTS - 1, int(pos_clamped / 5.0 * NUM_FRONT_SLOTS))
            front_slots[s_idx, slot] = 1.0
            front_count[s_idx] = min(3, int(front_count[s_idx]) + 1)
        else:
            slot = min(NUM_SIDE_SLOTS - 1, int(pos_clamped / 5.0 * NUM_SIDE_SLOTS))
            side_slots[s_idx, f_idx - 1, slot] = 1.0
            side_counts[s_idx, f_idx - 1] = min(2, int(side_counts[s_idx, f_idx - 1]) + 1)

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
        "side_counts": side_counts,
        "positions": positions,
        "widths": widths,
    }


@torch.no_grad()
def extract_mert_overlap(
    audio_path: Path,
    mert_model: AutoModel,
    device: torch.device,
    chunk_sec: float = 30.0,
    pad_sec: float = 2.0,
) -> Tuple[np.ndarray, float]:
    """30秒窗 + 双侧2秒重叠切块提取 MERT，消除 30 秒边界跳变。"""
    wav_24k, _ = librosa.load(str(audio_path), sr=MERT_SR, mono=True)
    peak = float(np.max(np.abs(wav_24k))) + 1e-6
    wav_24k = (wav_24k / peak).astype(np.float32)
    dur = len(wav_24k) / float(MERT_SR)
    n_tot = len(wav_24k)

    step_sec = chunk_sec - 2.0 * pad_sec
    step_samp = int(step_sec * MERT_SR)
    pad_samp = int(pad_sec * MERT_SR)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    out_chunks = []
    for core_st in range(0, n_tot, step_samp):
        core_ed = min(n_tot, core_st + step_samp)
        win_st = max(0, core_st - pad_samp)
        win_ed = min(n_tot, core_ed + pad_samp)
        seg = wav_24k[win_st:win_ed]
        if len(seg) < MERT_SR // 4:
            seg = np.pad(seg, (0, MERT_SR // 4 - len(seg)))
        x = torch.from_numpy(seg).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h = mert_model(x).last_hidden_state[0].float().cpu().numpy()
        # 按样本占比裁出有效核心段，丢弃两侧重叠边缘
        fps_local = len(h) / max(len(seg) / float(MERT_SR), 1e-4)
        l_cut = int(round((core_st - win_st) / float(MERT_SR) * fps_local))
        r_cut = int(round((core_ed - win_st) / float(MERT_SR) * fps_local))
        r_cut = max(l_cut + 1, min(len(h), r_cut))
        out_chunks.append(h[l_cut:r_cut])

    return np.concatenate(out_chunks, axis=0).astype(np.float16), dur


def load_skip_zips() -> Set[str]:
    excl_path = ROOT_DIR / "configs" / "exclude_charts.json"
    bad: Set[str] = set()
    if excl_path.exists():
        d = json.loads(excl_path.read_text(encoding="utf-8"))
        for z in d.get("corrupt_zips", []):
            bad.add(str(z))
    return bad


def _offgrid_ratio(bars: np.ndarray, shift: float = 0.0, tol: float = 0.0045) -> float:
    b = bars - shift
    d48 = np.abs(b * 48.0 - np.round(b * 48.0)) / 48.0
    d32 = np.abs(b * 32.0 - np.round(b * 32.0)) / 32.0
    return float((np.minimum(d48, d32) > tol).mean())


def auto_normalize_chart_timing(chart: ChartData) -> Tuple[int, float, float]:
    """V1.1 谱面时间规范化（保持所有音符的物理音频秒数 start_sec/end_sec 100% 不变）：
    1. 自动倍速折算：对 BPM > 270 且音符物理间距集中在 1/4 或 1/8 小节的 2x/4x 流速演出谱，
       折算回 [120, 225] BPM 区间，把被拉成孤立散红的滑键还原为标准 1/16 连滑。
    2. 常数首拍相位归零：对未填 m_timeOffset、直接把固定偏置加在所有 m_time 上的固定 BPM 名谱
       （如 Armageddon / 神話 / Live Fast Die Young），扣除常数 Δb 使脱格率归零。
    返回: (fold_factor, phase_shift_bar, ratio_odd32)
    """
    if not chart.notes:
        return 1, 0.0, 0.0

    fold = 1
    if chart.bpm > 270.0:
        uniq_b = np.array(sorted({round(n.start_bar, 5) for n in chart.notes}), dtype=np.float64)
        if len(uniq_b) >= 20:
            diffs = np.diff(uniq_b)
            diffs = diffs[diffs > 1e-4]
            if len(diffs) >= 15:
                p20 = float(np.percentile(diffs, 20))
                # 4x 演出倍速（如 500~888 BPM，真实 1/16 变成了 1/4 = 0.25 小节）
                if chart.bpm >= 460.0 and p20 >= 0.120:
                    fold = 4
                # 2x 演出倍速（如 280~520 BPM，真实 1/16 变成了 1/8 = 0.125 小节）
                elif chart.bpm >= 270.0 and p20 >= 0.085 and (chart.bpm / 2.0) >= 115.0:
                    fold = 2
        if fold > 1:
            chart.bpm /= float(fold)
            chart.bar_per_min /= float(fold)
            chart.time_offset /= float(fold)
            for n in chart.notes:
                n.start_bar /= float(fold)
                n.end_bar /= float(fold)

    bars = np.array([n.start_bar for n in chart.notes], dtype=np.float64)
    raw_off = _offgrid_ratio(bars, 0.0)
    phase_shift = 0.0
    if raw_off >= 0.30:
        # 精细网格搜索常数首拍偏置 Δb ∈ (-1/16, +1/16)
        cands = np.linspace(-0.0625, 0.0625, 251)
        best_sh, best_off = 0.0, raw_off
        for sh in cands:
            r = _offgrid_ratio(bars, float(sh))
            if r < best_off - 1e-4:
                best_off = r
                best_sh = float(sh)
        if best_off <= 0.10 and (raw_off - best_off) >= 0.25 and abs(best_sh) >= 0.002:
            phase_shift = best_sh
            chart.time_offset -= phase_shift
            for n in chart.notes:
                n.start_bar -= phase_shift
                n.end_bar -= phase_shift
            bars = bars - phase_shift

    # 统计真奇 1/32 占比（用于 48 网格下屏蔽伪三连音相位学习）
    d48 = np.abs(bars * 48.0 - np.round(bars * 48.0)) / 48.0
    d32 = np.abs(bars * 32.0 - np.round(bars * 32.0)) / 32.0
    is_odd32 = (d32 <= 0.0045) & (d48 > 0.0055)
    ratio_odd32 = float(is_odd32.mean())
    return fold, phase_shift, ratio_odd32


def estimate_chart_max_fingers(chart: ChartData) -> int:
    """估算单谱 99 分位有效并发指力（同面间距 <= 0.85 合并为单指掐缝），返回 2/3/4。"""
    if not chart.notes:
        return 2
    by_t: Dict[int, List] = {}
    holds = []
    for n in chart.notes:
        t_ms = int(round(n.start_sec * 1000.0 / 15.0))
        by_t.setdefault(t_ms, []).append(n)
        if n.note_type == "HOLD" and n.end_sec > n.start_sec + 0.03:
            holds.append((n.start_sec, n.end_sec, n.face))

    counts = []
    for t_ms, evs in by_t.items():
        t_sec = t_ms * 0.015
        f_used = 0
        # 按面聚类合并单指掐缝（<=0.85）
        for face in ("front", "left", "right"):
            ps = sorted(e.center_pos for e in evs if e.face == face)
            last_p = None
            for p in ps:
                if last_p is None or (p - last_p) > 0.85:
                    f_used += 1
                    last_p = p
        # 叠加进行中的长条占手
        for hs, he, _ in holds:
            if hs < t_sec - 0.020 and he > t_sec + 0.020:
                f_used += 1
        counts.append(f_used)
    if not counts:
        return 2
    p99 = float(np.percentile(counts, 99))
    if p99 >= 3.5:
        return 4
    if p99 >= 2.5:
        return 3
    return 2


def process_one_zip_v11(
    zip_path: Path,
    feat_dir: Path,
    mert_dir: Path,
    sep_cache_dir: Path,
    separator,
    mert_model,
    device: torch.device,
    alias_cfg: Dict,
    grid_div: int,
    max_bpm: float = 950.0,
    overwrite: bool = False,
) -> Tuple[int, int, str]:
    try:
        charts, audio_member = load_chart_from_zip(zip_path)
    except Exception as e:
        return 0, 0, f"zip解析失败: {e}"
    if not charts or not audio_member:
        return 0, 0, "无有效谱面或音频"

    song_id = zip_path.stem
    mert_path = mert_dir / f"{song_id}.npz"

    pending_charts: List[Tuple[ChartData, Path]] = []
    skipped = 0
    for c in charts:
        if c.bar_per_min <= 0 or not c.notes:
            continue
        if float(c.bpm) >= max_bpm:
            skipped += 1
            continue
        out_name = f"{safe_filename(song_id)}__{safe_filename(c.difficulty_name)}.npz"
        out_path = feat_dir / out_name
        if out_path.exists() and not overwrite:
            skipped += 1
        else:
            pending_charts.append((c, out_path))

    if not pending_charts and mert_path.exists():
        return 0, skipped, "已缓存跳过"

    with zipfile.ZipFile(zip_path, "r") as zf, tempfile.TemporaryDirectory() as td:
        tmp_audio = Path(td) / Path(audio_member).name
        tmp_audio.write_bytes(zf.read(audio_member))
        duration = float(librosa.get_duration(path=str(tmp_audio)))

        if not mert_path.exists() and mert_model is not None:
            mert_seq, mert_dur = extract_mert_overlap(tmp_audio, mert_model, device)
            np.savez_compressed(
                mert_path,
                mert=mert_seq,
                duration_sec=np.float32(mert_dur),
                fps=np.float32(len(mert_seq) / max(mert_dur, 1e-4)),
            )

        if not pending_charts:
            return 0, skipped, "仅补齐MERT"

        # 获取 4 轨 22050Hz 单声道数组（优先复用已有 separated WAV，否则内存流式分离）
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

        done_cnt = 0
        for chart, out_path in pending_charts:
            raw_bpm = float(chart.bpm)
            fold_factor, phase_shift_bar, ratio_odd32 = auto_normalize_chart_timing(chart)
            chart_max_fingers = estimate_chart_max_fingers(chart)

            sec_per_bar = 60.0 / chart.bar_per_min
            # 正确的 Dynamix 公式：audio_sec = (bar - time_offset) * sec_per_bar
            est_bars = int(np.ceil(duration / sec_per_bar + chart.time_offset))
            note_bars = int(np.ceil(max((n.end_bar for n in chart.notes), default=1.0))) + 1
            max_bar = min(max(est_bars, note_bars, 4), 1200)
            num_steps = max_bar * grid_div
            grid_bars = np.arange(num_steps, dtype=np.float32) / float(grid_div)

            fine_offset_sec = estimate_fine_offset_from_arrays(stem_mono["drums"], stem_mono["other"], chart)
            grid_offset_sec = float(-chart.time_offset * sec_per_bar + fine_offset_sec)
            grid_times = grid_bars * sec_per_bar + grid_offset_sec

            features = extract_4stems_v11_from_arrays(stem_mono, grid_times, sr=FEAT_SR).astype(np.float16)
            target = build_grid_labels_v11(chart, num_steps, grid_div)

            canonical_charter = resolve_charter_name(chart.charter, song_id, alias_cfg)
            diff_level = infer_difficulty_level(chart)
            audio_group_id = normalize_audio_group_id(chart.title or song_id, duration)

            meta = {
                "feature_version": "v1.1",
                "song_id": song_id,
                "audio_group_id": audio_group_id,
                "title": chart.title,
                "composer": chart.composer,
                "charter": canonical_charter,
                "charter_raw": chart.charter,
                "difficulty_name": chart.difficulty_name,
                "difficulty_level": diff_level,
                "is_ranked": chart.is_ranked,
                "bpm": chart.bpm,
                "raw_bpm": raw_bpm,
                "bpm_fold": fold_factor,
                "phase_shift_bar": round(phase_shift_bar, 6),
                "ratio_odd32": round(ratio_odd32, 4),
                "chart_max_fingers": chart_max_fingers,
                "bar_per_min": chart.bar_per_min,
                "time_offset": chart.time_offset,
                "fine_offset_ms": round(fine_offset_sec * 1000.0, 2),
                "grid_offset_sec": round(grid_offset_sec, 6),
                "left_region": chart.left_region,
                "right_region": chart.right_region,
                "grid_div": grid_div,
                "num_steps": num_steps,
                "duration_sec": round(duration, 3),
                "total_notes": len(chart.notes),
                "front_notes": sum(1 for n in chart.notes if n.face == "front"),
                "left_notes": sum(1 for n in chart.notes if n.face == "left"),
                "right_notes": sum(1 for n in chart.notes if n.face == "right"),
            }
            np.savez_compressed(
                out_path,
                features=features,
                labels=target["labels"],
                front_slots=target["front_slots"],
                side_slots=target["side_slots"],
                front_count=target["front_count"],
                side_counts=target["side_counts"],
                positions=target["positions"],
                widths=target["widths"],
                meta_json=json.dumps(meta, ensure_ascii=False),
            )
            done_cnt += 1

    return done_cnt, skipped, "OK"


def main() -> None:
    parser = argparse.ArgumentParser(description="V1.1 修正时间轴与真实混音响度比的全库流式重提脚本")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features_v11")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--sep-cache-dir", type=Path, default=ROOT_DIR / "data" / "separated")
    parser.add_argument("--grid-div", type=int, default=48)
    parser.add_argument("--max-bpm", type=float, default=950.0)
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 个 zip（0=全库）")
    parser.add_argument("--only-names", type=str, default="", help="逗号分隔子串，仅重提匹配的 zip")
    parser.add_argument("--overwrite", action="store_true", help="强制覆盖已存在的特征文件")
    args = parser.parse_args()

    args.feat_dir.mkdir(parents=True, exist_ok=True)
    args.mert_dir.mkdir(parents=True, exist_ok=True)

    skip_zips = load_skip_zips()
    alias_cfg = load_alias_config()

    all_zips = [z for z in sorted(args.raw_dir.rglob("*.zip")) if z.name not in skip_zips]
    if args.only_names.strip():
        kws = [k.strip().lower() for k in args.only_names.split(",") if k.strip()]
        all_zips = [z for z in all_zips if any(k in z.name.lower() for k in kws)]
    if args.limit > 0:
        all_zips = all_zips[: args.limit]
    print(f"[V1.1 预处理] 发现 {len(all_zips)} 个有效谱面包 -> 输出目录 {args.feat_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from demucs.api import Separator
    separator = Separator(model="htdemucs", device=str(device), progress=False)

    # 检查是否有缺失 MERT 的曲目，仅在需要时加载 MERT 省显存
    need_mert = any(not (args.mert_dir / f"{z.stem}.npz").exists() for z in all_zips)
    mert_model = None
    if need_mert:
        print("[V1.1 预处理] 检测到少量曲目缺少 MERT 缓存，正在加载 MERT-v1-95M...")
        mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(device)
    else:
        print("[V1.1 预处理] MERT 缓存 100% 齐全，免加载 MERT（全速仅跑 Demucs + V1.1 特征）")

    t0 = time.perf_counter()
    tot_done, tot_skip, tot_err = 0, 0, 0
    for idx, zp in enumerate(all_zips, 1):
        try:
            d_cnt, s_cnt, msg = process_one_zip_v11(
                zp, args.feat_dir, args.mert_dir, args.sep_cache_dir,
                separator, mert_model, device, alias_cfg, args.grid_div,
                max_bpm=args.max_bpm, overwrite=args.overwrite,
            )
            tot_done += d_cnt
            tot_skip += s_cnt
            if d_cnt > 0 or msg not in ("已缓存跳过", "OK"):
                elapsed = time.perf_counter() - t0
                rate = idx / max(elapsed, 1e-3)
                eta_min = (len(all_zips) - idx) / max(rate, 1e-4) / 60.0
                if idx <= 5 or idx % 10 == 0 or msg not in ("已缓存跳过", "OK"):
                    print(
                        f"[{idx:3d}/{len(all_zips)}] +{d_cnt} 谱 (跳过{s_cnt}) | "
                        f"累计={tot_done} | 耗时={elapsed/60:.1f}m | 预计剩余={eta_min:.1f}m | {zp.name[:36]} ({msg})",
                        flush=True,
                    )
        except Exception as e:
            tot_err += 1
            print(f"[{idx:3d}/{len(all_zips)}] [ERROR] {zp.name}: {e}", flush=True)
        if idx % 25 == 0:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    elapsed_all = (time.perf_counter() - t0) / 60.0
    print(
        f"\n[V1.1 预处理全部完成] 新增={tot_done} 谱面 | 跳过={tot_skip} | 报错={tot_err} | 总耗时={elapsed_all:.1f} 分钟",
        flush=True,
    )


if __name__ == "__main__":
    main()

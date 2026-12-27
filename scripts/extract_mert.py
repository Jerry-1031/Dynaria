"""批量提取冻结的 MERT-v1-95M 逐帧音色/曲风语义特征，缓存至 data/mert/<song_id>.npz。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

STEMS = ["drums", "bass", "vocals", "other"]
MERT_SR = 24000
MERT_FPS = 75.0


def load_mix_from_stems(
    stem_dir: Path,
    target_sr: int = MERT_SR,
    stem_gains: list[float] | None = None,
    gain_curve: np.ndarray | None = None,
    grid_times: np.ndarray | None = None,
) -> np.ndarray:
    """将已缓存的 4 条 Demucs 音轨按静态或逐帧动态增益包络合成为单声道 24kHz 波形。"""
    gains = stem_gains if (stem_gains is not None and len(stem_gains) == len(STEMS)) else [1.0] * len(STEMS)
    use_dyn = (
        gain_curve is not None
        and grid_times is not None
        and len(grid_times) >= 2
        and gain_curve.shape[0] == len(grid_times)
        and gain_curve.shape[1] >= len(STEMS)
    )
    mix = None
    orig_sr = None
    sample_times = None
    for idx, (s, g) in enumerate(zip(STEMS, gains)):
        wav, sr = sf.read(str(stem_dir / f"{s}.wav"), dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if use_dyn:
            if sample_times is None or len(sample_times) != len(wav):
                sample_times = np.arange(len(wav), dtype=np.float32) / float(sr)
            env = np.interp(
                sample_times,
                grid_times.astype(np.float32),
                gain_curve[:, idx].astype(np.float32),
                left=float(gain_curve[0, idx]),
                right=float(gain_curve[-1, idx]),
            ).astype(np.float32)
            wav = wav * env
        else:
            wav = wav * float(g)
        if mix is None:
            mix = wav
            orig_sr = sr
        else:
            n = min(len(mix), len(wav))
            mix = mix[:n] + wav[:n]
    if orig_sr != target_sr:
        mix = librosa.resample(mix, orig_sr=orig_sr, target_sr=target_sr)
    peak = float(np.max(np.abs(mix))) + 1e-6
    return (mix / peak).astype(np.float32)


@torch.no_grad()
def extract_mert_sequence(
    model: AutoModel,
    wav_24k: np.ndarray,
    device: torch.device,
    chunk_sec: float = 30.0,
) -> np.ndarray:
    """按 30 秒分块提取 MERT-v1-95M 768维语义序列（75Hz）。"""
    chunk_samples = int(chunk_sec * MERT_SR)
    total_samples = len(wav_24k)
    chunks_out = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for start in range(0, total_samples, chunk_samples):
        seg = wav_24k[start : start + chunk_samples]
        if len(seg) < MERT_SR // 4:
            seg = np.pad(seg, (0, MERT_SR // 4 - len(seg)))
        x = torch.from_numpy(seg).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(x)
            h = out.last_hidden_state[0].float().cpu().numpy()  # [T_chunk, 768]
        chunks_out.append(h)

    return np.concatenate(chunks_out, axis=0).astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser(description="提取 MERT-v1-95M 逐帧音色语义缓存")
    parser.add_argument("--sep-dir", type=Path, default=ROOT_DIR / "data" / "separated")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    parser.add_argument("--model-name", type=str, default="m-a-p/MERT-v1-95M")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    song_dirs = sorted(
        d for d in args.sep_dir.iterdir()
        if d.is_dir() and all((d / f"{s}.wav").exists() for s in STEMS)
    )
    if not song_dirs:
        print(f"未在 {args.sep_dir} 找到已分轨目录。")
        return

    todo = [d for d in song_dirs if not (args.out_dir / f"{d.name}.npz").exists()]
    print(f"共发现 {len(song_dirs)} 首已分轨曲目，待提取 MERT 特征: {len(todo)} 首")
    if not todo:
        print("全部 MERT 特征均已缓存。")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(args.model_name, trust_remote_code=True).eval().to(device)

    t0 = time.perf_counter()
    for idx, sd in enumerate(todo, 1):
        ts = time.perf_counter()
        wav_24k = load_mix_from_stems(sd)
        dur = len(wav_24k) / float(MERT_SR)
        mert = extract_mert_sequence(model, wav_24k, device)
        out_path = args.out_dir / f"{sd.name}.npz"
        np.savez_compressed(
            out_path,
            mert=mert,
            duration_sec=np.float32(dur),
            fps=np.float32(len(mert) / max(dur, 1e-4)),
        )
        mb = out_path.stat().st_size / 1024 / 1024
        print(f"[{idx:02d}/{len(todo)}] {sd.name} | shape={mert.shape} | {time.perf_counter()-ts:.1f}s | {mb:.2f}MB")

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"\nMERT 提取完成！总耗时 {time.perf_counter()-t0:.1f}s | GPU峰值显存 {peak_gb:.2f}GB")


if __name__ == "__main__":
    main()

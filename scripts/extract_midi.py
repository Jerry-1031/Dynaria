"""批量提取全库曲目的双轨 MIDI 扒谱缓存（other + bass），保存至 data/midi/<song_id>.npz。

用途：
- 推理阶段自动复用缓存（秒级加载，免重复扒谱）
- 为下一代 V0.8「频谱 + MERT + MIDI」双路训练提供 [T, 16] 音高/起止/三连音监督特征
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.midi_side import extract_song_midi_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="批量提取 Demucs 分轨的 ONNX Basic Pitch MIDI 缓存")
    parser.add_argument("--sep-dir", type=Path, default=ROOT_DIR / "data" / "separated")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "midi")
    parser.add_argument("--song-id", type=str, default="", help="可选：只提取指定曲目目录名")
    parser.add_argument("--limit", type=int, default=0, help="可选：限制最多处理曲目数（0=全部）")
    parser.add_argument("--export-mid", action="store_true", help="同时导出可听的 .mid 文件")
    parser.add_argument("--force", action="store_true", help="强制覆盖已有缓存")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.song_id:
        song_dirs = [args.sep_dir / args.song_id]
    else:
        song_dirs = sorted(
            d for d in args.sep_dir.iterdir()
            if d.is_dir() and (d / "other.wav").exists() and (d / "bass.wav").exists()
        )

    todo = [d for d in song_dirs if args.force or not (args.out_dir / f"{d.name}.npz").exists()]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"共发现 {len(song_dirs)} 首已分轨曲目，本次待提取 MIDI 缓存: {len(todo)} 首")
    if not todo:
        return

    t0 = time.time()
    for idx, d in enumerate(todo, 1):
        t_one = time.time()
        stem_paths = {s: d / f"{s}.wav" for s in ("drums", "bass", "vocals", "other")}
        cache_path = args.out_dir / f"{d.name}.npz"
        mid_path = (args.out_dir / f"{d.name}.mid") if args.export_mid else None
        bundle = extract_song_midi_bundle(
            stem_paths,
            cache_npz_path=cache_path,
            out_midi_path=mid_path,
            force_recompute=args.force,
        )
        elapsed = time.time() - t0
        eta = (elapsed / idx) * (len(todo) - idx)
        print(
            f"[{idx:4d}/{len(todo)}] {d.name} | other={len(bundle['other']):4d} bass={len(bundle['bass']):4d} | "
            f"{time.time() - t_one:.2f}s | ETA {eta / 60.0:.1f} min"
        )


if __name__ == "__main__":
    main()

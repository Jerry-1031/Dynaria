"""Dynamix V0.3 纯正面专精模型推理与 XML 导出脚本。

支持：
- Demucs 4轨 + 冻结 MERT-v1-95M 逐帧音色语义 + 6维宏观动态特征
- 推理期自动鼓点 Offset 对齐
- 五档离散键宽解码（米粒0.5 / 小键0.8 / 正常1.0 / 宽键1.6 / 超宽2.8）+ 与双押/交互物理防叠联动
- 可选手动四轨推子（--drums-gain / --bass-gain / --vocals-gain / --other-gain）实现自定义舍音
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List

import librosa
import numpy as np
import torch
from transformers import AutoModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.extract_mert import extract_mert_sequence, load_mix_from_stems
from scripts.generate import _slot_to_center, estimate_inference_offset_sec, write_cmap_xml
from scripts.preprocess import STEMS, extract_stem_grid_features, separate_stems
from src.front_features import align_mert_to_grid, compute_macro_features
from src.model_front import FrontMasterNet, WIDTH_CLASS_NAMES, WIDTH_CLASS_VALUES


@torch.no_grad()
def infer_full_front(
    model: FrontMasterNet,
    stem_feats: np.ndarray,
    mert_feats: np.ndarray,
    macro_feats: np.ndarray,
    grid_div: int,
    diff_norm: float,
    density_norm: float,
    device: torch.device,
    stem_gains: List[float],
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Dict[str, np.ndarray]:
    total_t = stem_feats.shape[0]
    prob_sum = np.zeros((total_t, 4), dtype=np.float32)
    slot_sum = np.zeros((total_t, model.num_slots), dtype=np.float32)
    wprob_sum = np.zeros((total_t, model.num_width_classes), dtype=np.float32)
    w_cnt = np.zeros((total_t, 1), dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([[diff_norm, density_norm]], dtype=torch.float32, device=device)
    scale_t = torch.tensor(stem_gains, dtype=torch.float32, device=device).view(1, 1, 4, 1)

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
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                torch.from_numpy(xs).unsqueeze(0).to(device),
                torch.from_numpy(xm).unsqueeze(0).to(device),
                torch.from_numpy(xg).unsqueeze(0).to(device),
                beat_t,
                scal_t,
                stem_scale=scale_t,
            )
            p = torch.sigmoid(out["note_logits"])[0, :seg_len].float().cpu().numpy()
            sl = torch.sigmoid(out["slot_logits"])[0, :seg_len].float().cpu().numpy()
            wp = torch.softmax(out["width_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()

        prob_sum[st:ed] += p
        slot_sum[st:ed] += sl
        wprob_sum[st:ed] += wp
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    return {"probs": prob_sum / w, "slots": slot_sum / w, "width_probs": wprob_sum / w}


def decode_front_v03(
    probs: np.ndarray,        # [T, 4]
    slot_probs: np.ndarray,   # [T, 10]
    width_probs: np.ndarray,  # [T, 5]
    melody_pitch: np.ndarray, # [T]
    grid_div: int,
    threshold: float = 0.45,
    chord_threshold: float = 0.36,
    nms_radius: int = 1,
) -> Tuple[List[Dict], Dict[str, int]]:
    t_len, n_slots = slot_probs.shape
    events: List[Dict] = []
    width_hist = {name: 0 for name in WIDTH_CLASS_NAMES}

    slot_busy_until = np.full(n_slots, -1, dtype=np.int32)
    last_t = -999
    last_slot = n_slots // 2
    last_hand = 0

    for t in range(t_len):
        c_scores = probs[t, :3]
        best_c = int(np.argmax(c_scores))
        score = float(c_scores[best_c])
        if score < threshold:
            continue

        lo = max(0, t - nms_radius)
        hi = min(t_len, t + nms_radius + 1)
        if score < float(probs[lo:hi, best_c].max()) - 1e-6:
            continue

        sp = slot_probs[t].copy()
        for s in range(n_slots):
            if t <= slot_busy_until[s]:
                sp[s] = -1.0

        pitch_slot = float(melody_pitch[t]) * (n_slots - 1)
        slot_coords = np.arange(n_slots, dtype=np.float32)
        pitch_prior = 0.08 * np.exp(-0.5 * ((slot_coords - pitch_slot) / 2.2) ** 2)
        sp_adj = sp + pitch_prior

        dt = t - last_t
        is_dense = 0 < dt <= max(6, grid_div // 6)
        if is_dense:
            sp_adj[last_slot] -= 0.18
            if last_hand == 0:
                sp_adj[max(0, last_slot + 1) : min(n_slots, last_slot + 5)] += 0.09
            else:
                sp_adj[max(0, last_slot - 4) : last_slot] += 0.09
            sp_adj[np.abs(slot_coords - last_slot) > 6] -= 0.06

        primary_slot = int(np.argmax(sp_adj))
        if sp[primary_slot] < 0:
            continue

        chosen_slots = [primary_slot]
        if best_c in (0, 2):
            sp_sec = sp.copy()
            sp_sec[max(0, primary_slot - 2) : min(n_slots, primary_slot + 3)] = -1.0
            sec_slot = int(np.argmax(sp_sec))
            if sp_sec[sec_slot] >= chord_threshold:
                chosen_slots.append(sec_slot)

        # 五档键宽解码（与双押/高密交互物理防叠联动）
        wp = width_probs[t].copy()
        if len(chosen_slots) > 1:
            # 双押时禁止超宽键，避免两键糊在一起
            wp[4] = 0.0
            if abs(chosen_slots[0] - chosen_slots[1]) <= 3:
                wp[3] *= 0.4
        elif is_dense and best_c == 0:
            # 高密 16 分连打适度收敛超宽键
            wp[4] *= 0.35

        w_cls = int(np.argmax(wp))
        wid_val = WIDTH_CLASS_VALUES[w_cls]
        start_bar = round(t / float(grid_div), 6)

        for sl in sorted(chosen_slots):
            center_pos = _slot_to_center(sl, n_slots)
            # 超宽键居中微调避免严重超出轨道边界
            if wid_val >= 2.2:
                center_pos = round(float(np.clip(center_pos, 1.4, 3.6)) * 10.0) / 10.0
            left_edge = round(center_pos - wid_val / 2.0, 4)
            width_hist[WIDTH_CLASS_NAMES[w_cls]] += 1

            if best_c == 0:
                events.append({"type": "NORMAL", "time": start_bar, "pos": left_edge, "wid": wid_val})
            elif best_c == 1:
                events.append({"type": "CHAIN", "time": start_bar, "pos": left_edge, "wid": wid_val})
            else:
                end_t = t + max(6, grid_div // 8)
                while end_t < t_len - 1 and probs[end_t, 3] >= 0.40 and (end_t - t) < grid_div * 3:
                    end_t += 1
                end_bar = round(end_t / float(grid_div), 6)
                events.append(
                    {
                        "type": "HOLD",
                        "time": start_bar,
                        "end_time": end_bar,
                        "pos": left_edge,
                        "wid": wid_val,
                    }
                )
                slot_busy_until[max(0, sl - 1) : min(n_slots, sl + 2)] = end_t

        last_t = t
        last_slot = primary_slot
        last_hand = 1 - last_hand if len(chosen_slots) == 1 else (0 if primary_slot < n_slots // 2 else 1)

    return events, width_hist


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V0.3 纯正面专精模型推理导出")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT_DIR / "models" / "front_best.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bpm", type=float, default=0.0)
    parser.add_argument("--offset", type=float, default=None)
    parser.add_argument("--difficulty", type=float, default=14.5)
    parser.add_argument("--density", type=float, default=8.0)
    parser.add_argument("--threshold", type=float, default=0.42)
    parser.add_argument("--chord-th", type=float, default=0.52)
    parser.add_argument("--drums-gain", type=float, default=1.0, help="鼓组采音推子（默认1.0，调低可主动舍鼓）")
    parser.add_argument("--bass-gain", type=float, default=1.0)
    parser.add_argument("--vocals-gain", type=float, default=1.0)
    parser.add_argument("--other-gain", type=float, default=1.0, help="主旋律/Lead推子（默认1.0）")
    parser.add_argument("--sep-dir", type=Path, default=ROOT_DIR / "data" / "separated")
    parser.add_argument("--mert-dir", type=Path, default=ROOT_DIR / "data" / "mert")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = ckpt["model_cfg"]
    grid_div = int(model_cfg["grid_div"])
    th = args.threshold or float(ckpt.get("best_th", 0.45))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FrontMasterNet(**model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    song_id = args.input.stem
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

        duration = librosa.get_duration(path=str(audio_path))
        bpm = args.bpm
        if bpm <= 0:
            y_tmp, sr_tmp = librosa.load(str(audio_path), sr=22050, mono=True)
            tempo, _ = librosa.beat.beat_track(y=y_tmp, sr=sr_tmp)
            bpm = float(np.atleast_1d(tempo)[0])
            print(f"[自动检测] 估算 BPM = {bpm:.2f}")

        stem_dir = args.sep_dir / song_id
        if all((stem_dir / f"{s}.wav").exists() for s in STEMS):
            stem_paths = {s: stem_dir / f"{s}.wav" for s in STEMS}
        else:
            from demucs.api import Separator
            sep = Separator(model="htdemucs", device="cuda" if torch.cuda.is_available() else "cpu", progress=False)
            stem_paths = separate_stems(audio_path, stem_dir, sep)

        mert_path = args.mert_dir / f"{song_id}.npz"
        if not mert_path.exists():
            args.mert_dir.mkdir(parents=True, exist_ok=True)
            mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(device)
            wav_24k = load_mix_from_stems(stem_dir)
            mert_seq = extract_mert_sequence(mert_model, wav_24k, device)
            np.savez_compressed(mert_path, mert=mert_seq, duration_sec=np.float32(duration), fps=np.float32(len(mert_seq) / max(duration, 1e-4)))

        offset_sec = estimate_inference_offset_sec(stem_paths, bpm) if args.offset is None else float(args.offset)
        print(f"[相位对齐] Offset = {offset_sec*1000:+.1f} ms")

        sec_per_bar = 60.0 / (bpm / 4.0)
        max_bar = int(np.ceil((duration - offset_sec) / sec_per_bar))
        num_steps = max_bar * grid_div
        grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + offset_sec

        stem_feats = np.stack([extract_stem_grid_features(stem_paths[s], grid_times) for s in STEMS], axis=1)
        mert_feats = align_mert_to_grid(mert_path, grid_times)
        macro_feats = compute_macro_features(stem_feats, grid_div=grid_div)

    res = infer_full_front(
        model=model,
        stem_feats=stem_feats,
        mert_feats=mert_feats,
        macro_feats=macro_feats,
        grid_div=grid_div,
        diff_norm=args.difficulty / 15.0,
        density_norm=min(args.density / 12.0, 1.5),
        device=device,
        stem_gains=[args.drums_gain, args.bass_gain, args.vocals_gain, args.other_gain],
    )

    chroma = 0.4 * stem_feats[:, 2, 66:78] + 0.6 * stem_feats[:, 3, 66:78]
    bins = np.arange(12, dtype=np.float32)[None, :]
    melody_pitch = (chroma * bins).sum(axis=1) / (chroma.sum(axis=1) + 1e-6) / 11.0

    front_events, width_hist = decode_front_v03(
        probs=res["probs"],
        slot_probs=res["slots"],
        width_probs=res["width_probs"],
        melody_pitch=melody_pitch,
        grid_div=grid_div,
        threshold=th,
        chord_threshold=args.chord_th,
    )

    total_assets = write_cmap_xml(
        out_path=args.output,
        title=song_id,
        bpm=bpm,
        time_offset=offset_sec,
        left_region="PAD",
        right_region="PAD",
        face_events={"front": front_events, "left": [], "right": []},
    )

    print(
        f"[V0.3 纯正面生成完成] {args.output}\n"
        f"  阈值={th} | 正面总音符={len(front_events)} (XML节点={total_assets})\n"
        f"  五档键宽分布: {width_hist}"
    )


if __name__ == "__main__":
    main()

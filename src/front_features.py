"""V0.3 纯正面专精版辅助特征模块：
1. 将缓存的 MERT-v1-95M 75Hz 语义特征按谱面精准时间轴重采样到 1/48 小节网格
2. 计算 6 维全曲宏观与局部动态冲击特征（解决前奏留白舍音、Drop爆发、重击宽键感知）
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np


def align_mert_to_grid(
    mert_npz_path: Path,
    grid_times: np.ndarray,
) -> np.ndarray:
    """将 75Hz 的 MERT 语义序列按时间线性插值对齐到 grid_times（秒），返回 [T_grid, 768] float16。"""
    d = np.load(mert_npz_path, allow_pickle=False)
    mert = d["mert"]  # [T_mert, 768] float16
    fps = float(d["fps"])
    n_m = len(mert)
    if n_m <= 1:
        return np.repeat(mert[:1], len(grid_times), axis=0).astype(np.float16)
    pos = np.clip(grid_times.astype(np.float32) * fps, 0.0, float(n_m - 1))
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_m - 1)
    w = (pos - i0)[:, None].astype(np.float32)
    out = mert[i0].astype(np.float32) * (1.0 - w) + mert[i1].astype(np.float32) * w
    return out.astype(np.float16)


def compute_auto_stem_focus(
    stem_feats: np.ndarray,       # [T, 4, 78]
    front_note_mask: np.ndarray,  # [T] float32 (0/1)
    grid_div: int = 48,
    block_bars: int = 2,
) -> np.ndarray:
    """零人工标注：按每 2 小节窗口自动计算人类真谱正面踩音对 4 轨（drums/bass/vocals/other）的归一化关注度 [T, 4]。"""
    x = stem_feats.astype(np.float32)
    t_len = x.shape[0]
    mask = (front_note_mask > 0.5).astype(np.float32)

    # 提取 4 轨归一化起音包络（ch64）与平滑邻域（±1帧容忍微小偏移）
    onsets = np.zeros((t_len, 4), dtype=np.float32)
    for s in range(4):
        raw = np.maximum(0.0, x[:, s, 64])
        sc = max(float(np.percentile(raw, 92)) if t_len > 0 else 1.0, 0.08)
        nrm = np.clip(raw / sc, 0.0, 2.5)
        # ±1 帧局部最大，捕捉精确拍点对齐
        p_l = np.roll(nrm, 1); p_l[0] = 0.0
        p_r = np.roll(nrm, -1); p_r[-1] = 0.0
        onsets[:, s] = np.maximum(nrm, 0.7 * np.maximum(p_l, p_r))

    block_len = max(grid_div, grid_div * block_bars)
    focus = np.full((t_len, 4), 0.25, dtype=np.float32)
    for st in range(0, t_len, block_len):
        ed = min(t_len, st + block_len)
        m_seg = mask[st:ed]
        n_hits = float(m_seg.sum())
        if n_hits < 2.0:
            continue
        # 计算命中帧相对本段均值的起音抬升（Lift），准确找出谱师该段主采哪一轨
        o_seg = onsets[st:ed]  # [L, 4]
        hit_mean = (o_seg * m_seg[:, None]).sum(axis=0) / n_hits
        bg_mean = o_seg.mean(axis=0)
        lift = np.maximum(0.0, hit_mean - 0.55 * bg_mean)
        if float(lift.sum()) < 0.12:
            continue
        # 温和锐化为概率分布（temperature=0.35）
        logits = lift / 0.35
        logits = logits - logits.max()
        w = np.exp(logits)
        w = w / (w.sum() + 1e-8)
        focus[st:ed] = w.astype(np.float32)

    return focus


def compute_macro_features(
    stem_feats: np.ndarray,  # [T, 4, 78] (ch0..63=log_mel, ch64=onset, ch65=rms, ch66..77=chroma)
    grid_div: int = 48,
    macro_dim: int = 6,
    stem_focus: np.ndarray | None = None,  # 可选 [T, 4] V0.9 分轨关注度条件
) -> np.ndarray:
    """从四轨网格特征计算 6 维（V0.5~V0.7）、10 维（V0.8）或 14 维（V0.9 含分轨关注度）宏观特征 [T, macro_dim] float32：

    0. song_progress:            曲目绝对进度 0.0 -> 1.0
    1. bar_energy_rank:          当前小节总 RMS 在全曲小节中的百分位排名 0.0 -> 1.0（宏观留白/高潮识别）
    2. drums_local_contrast:     鼓组当前帧 RMS 减去过去 1 小节均值（突发重击 -> 宽键/拍砖）
    3. other_local_contrast:     other 轨当前帧 RMS 减去过去 1 小节均值（Drop Lead 切入冲击）
    4. high_lead_salience:       other + vocals 高频梅尔段(ch32..63) 相对低频段能量差（捕捉尖锐 Synth Lead）
    5. global_onset_peak:        四轨加权起音包络峰值
    --- V0.8 新增 (macro_dim=10) ---
    6. bass_local_contrast:      bass 轨当前帧 RMS 减去过去 1 小节均值（捕捉失真/FM/Growl Bass 切入与律动）
    7. bass_onset_norm:          bass 轨相对局部起音包络（解决 MIDI 抓不到电子失真 Bass 的痛点）
    8. other_onset_norm:         other 轨相对局部起音包络（捕捉 Sidechain 避让与 12 分钢琴/Lead 跑动）
    9. no_drum_bass_lead_flag:   鼓组静默/稀疏时的 Bass/Lead 接管显著度（根治无鼓段失聪）
    --- V0.9 新增 (macro_dim=14) ---
    10..13. stem_focus[4]:       每 2 小节分轨关注权重 [drums, bass, vocals, other]（默认 0.25 均分）
    """
    x = stem_feats.astype(np.float32)
    t_len = x.shape[0]

    # 0. 曲目进度
    progress = np.linspace(0.0, 1.0, t_len, dtype=np.float32)

    # 1. 全曲小节相对响度排名（抗单曲响度差异，精准分辨前奏/间奏 vs Drop）
    rms_all = x[:, :, 65].mean(axis=1)  # [T]
    n_bars = max(1, (t_len + grid_div - 1) // grid_div)
    bar_rms = np.zeros(n_bars, dtype=np.float32)
    for b in range(n_bars):
        seg = rms_all[b * grid_div : min(t_len, (b + 1) * grid_div)]
        bar_rms[b] = float(seg.mean()) if len(seg) > 0 else 0.0
    # 计算百分位排名 [0, 1]
    order = np.argsort(np.argsort(bar_rms)).astype(np.float32)
    bar_rank = order / max(n_bars - 1, 1)
    # 平滑映射回帧级
    frame_bar_idx = np.clip(np.arange(t_len) // grid_div, 0, n_bars - 1)
    bar_energy_rank = bar_rank[frame_bar_idx]

    # 2 & 3. 局部动态冲击（当前帧 RMS - 过去 1 小节滚动均值）
    def _rolling_past_mean(arr: np.ndarray, win: int) -> np.ndarray:
        csum = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
        idx = np.arange(len(arr))
        lo = np.maximum(0, idx - win)
        denom = np.maximum(1, idx - lo)
        return ((csum[idx] - csum[lo]) / denom).astype(np.float32)

    rms_drums = x[:, 0, 65]
    rms_bass = x[:, 1, 65]
    rms_other = x[:, 3, 65]
    drums_contrast = np.clip(rms_drums - _rolling_past_mean(rms_drums, grid_div), -1.0, 1.5)
    other_contrast = np.clip(rms_other - _rolling_past_mean(rms_other, grid_div), -1.0, 1.5)

    # 4. 高频 Synth Lead / 主旋律显著度
    mel_lead = 0.35 * x[:, 2, :64] + 0.65 * x[:, 3, :64]
    high_band = mel_lead[:, 32:64].mean(axis=1)
    low_band = mel_lead[:, 0:24].mean(axis=1)
    lead_salience = np.clip(high_band - low_band, -1.5, 1.5)

    # 5. 四轨综合起音包络峰值
    onset_peak = (
        0.40 * x[:, 0, 64]
        + 0.15 * x[:, 1, 64]
        + 0.15 * x[:, 2, 64]
        + 0.30 * x[:, 3, 64]
    )

    cols = [progress, bar_energy_rank, drums_contrast, other_contrast, lead_salience, onset_peak]

    if macro_dim >= 10:
        bass_contrast = np.clip(rms_bass - _rolling_past_mean(rms_bass, grid_div), -1.0, 1.5)

        def _norm_onset(raw_o: np.ndarray) -> np.ndarray:
            scale = float(np.percentile(raw_o, 92)) if len(raw_o) > 0 else 1.0
            scale = max(scale, 0.08)
            return np.clip(raw_o / scale, 0.0, 2.5).astype(np.float32)

        drums_on_n = _norm_onset(x[:, 0, 64])
        bass_on_n = _norm_onset(x[:, 1, 64])
        other_on_n = _norm_onset(x[:, 3, 64])
        # 鼓组安静/空拍时，Bass 或 Lead 的独立主导冲击
        drum_quiet = np.clip(1.0 - 0.85 * drums_on_n, 0.0, 1.0)
        no_drum_active = np.maximum(bass_on_n, other_on_n) * drum_quiet

        cols.extend([bass_contrast, bass_on_n, other_on_n, no_drum_active])

    if macro_dim >= 14:
        if stem_focus is not None and stem_focus.shape == (t_len, 4):
            sf = stem_focus.astype(np.float32)
        else:
            sf = np.full((t_len, 4), 0.25, dtype=np.float32)
        for k in range(4):
            cols.append(sf[:, k])

    if macro_dim >= 18:
        # 14. 乐句边界标志：4 小节首拍=1.0，2 小节首拍=0.6，单小节首拍=0.3（解决右PAD/大宽板找不准乐句重音）
        step_idx = np.arange(t_len, dtype=np.int32)
        in_bar = step_idx % grid_div
        bar_i = step_idx // grid_div
        phrase_flag = np.zeros(t_len, dtype=np.float32)
        is_down = in_bar == 0
        phrase_flag[is_down] = 0.30
        phrase_flag[is_down & ((bar_i % 2) == 0)] = 0.60
        phrase_flag[is_down & ((bar_i % 4) == 0)] = 1.00

        # 15. 高频 Crash / 镲片瞬态通量（drums 梅尔 ch42..63 的正一阶差分，精准识别 PAD 拍镲重音）
        hf_drums = x[:, 0, 42:64].mean(axis=1)
        hf_flux = np.maximum(0.0, np.diff(hf_drums, prepend=hf_drums[0]))
        hf_scale = max(float(np.percentile(hf_flux, 95)) if t_len > 0 else 1.0, 0.05)
        crash_hf_flux = np.clip(hf_flux / hf_scale, 0.0, 2.0).astype(np.float32)

        # 16. Bass 持续度/Wobble 能量（1/4 小节平滑 Bass RMS，帮助 MIXER 识别持续墙/失真贝斯段）
        bass_win = max(6, grid_div // 4)
        bass_smooth = _rolling_past_mean(rms_bass, bass_win)
        bass_scale = max(float(np.percentile(bass_smooth, 92)) if t_len > 0 else 1.0, 0.05)
        bass_sustain = np.clip(bass_smooth / bass_scale, 0.0, 2.0).astype(np.float32)

        # 17. 段落切换跃变度（相邻小节响度排名的突变，精准标出 Drop 切入与 Break 落差）
        bar_delta = np.abs(np.diff(bar_rank, prepend=bar_rank[0])).astype(np.float32)
        section_jump = np.clip(bar_delta[frame_bar_idx] * 2.5, 0.0, 1.5).astype(np.float32)

        cols.extend([phrase_flag, crash_hf_flux, bass_sustain, section_jump])

    if macro_dim >= 24:
        # --- V1.0 新增 (macro_dim=24): Chroma 音高跳变通量 & 最高声部纯度（实测对 Drop2 碎 Supersaw Lead 区分度 2.08x！）---
        def _chroma_pos_flux(ch_arr: np.ndarray) -> np.ndarray:
            d = np.maximum(0.0, np.diff(ch_arr, axis=0, prepend=ch_arr[:1])).sum(axis=-1)
            sc = max(float(np.percentile(d, 95)) if t_len > 0 else 1.0, 0.10)
            return np.clip(d / sc, 0.0, 2.5).astype(np.float32)

        c_other = x[:, 3, 66:78]
        c_bass = x[:, 1, 66:78]
        c_voc = x[:, 2, 66:78]

        # 18. Other(Lead/钢琴) Chroma 正向音高跳变通量（振幅平但换音的锯齿波 Lead 极度敏感）
        other_pflux = _chroma_pos_flux(c_other)

        # 19. Other 2步余弦音高新奇度（捕捉连奏/16分/12分快速换音）
        c_prev2 = np.concatenate([c_other[:2], c_other[:-2]], axis=0) if t_len > 2 else c_other
        num = (c_other * c_prev2).sum(axis=-1)
        den = np.linalg.norm(c_other, axis=-1) * np.linalg.norm(c_prev2, axis=-1) + 1e-5
        other_nov2 = np.clip(1.0 - num / den, 0.0, 1.5).astype(np.float32)

        # 20. Bass Chroma 音高跳变通量（FM/Acid Bassline 换音）
        bass_pflux = _chroma_pos_flux(c_bass)

        # 21. Vocals Chroma 音高跳变通量（人声连音换音）
        voc_pflux = _chroma_pos_flux(c_voc)

        # 22. 鼓间隙碎 Lead 显著度（other 音高跳变 × 鼓组静默门控，专攻 4-on-the-floor 间隙奇 16 分 Lead）
        drums_on_ref = x[:, 0, 64]
        d_sc = max(float(np.percentile(drums_on_ref, 92)) if t_len > 0 else 1.0, 0.08)
        drum_gap = np.clip(1.0 - 0.85 * np.clip(drums_on_ref / d_sc, 0.0, 1.5), 0.0, 1.0)
        odd16_lead_sal = np.clip(other_pflux * drum_gap, 0.0, 2.5).astype(np.float32)

        # 23. Other 主旋律单音纯度（峰值 Chroma / 总 Chroma，区分单声部主旋律 vs 浑浊伴奏和弦）
        c_max = c_other.max(axis=-1)
        c_sum = c_other.sum(axis=-1) + 1e-4
        melody_purity = np.clip((c_max / c_sum) * 3.0, 0.0, 1.5).astype(np.float32)

        cols.extend([other_pflux, other_nov2, bass_pflux, voc_pflux, odd16_lead_sal, melody_purity])

    if macro_dim >= 28:
        # --- V1.1 新增 (macro_dim=28): 跨 1/2/4 小节乐句自相似（支撑 A-B-A-B 对比与短Hold吸音）+ 真实混音旋律占比 ---
        # 用 other+vocals 的 Chroma(12) + 8 段压缩 Mel 拼成 20 维乐句指纹
        mel_ov = 0.70 * x[:, 3, :64] + 0.30 * x[:, 2, :64]
        mel8 = mel_ov.reshape(t_len, 8, 8).mean(axis=-1)
        ch_ov = 0.70 * x[:, 3, 66:78] + 0.30 * x[:, 2, 66:78]
        fp = np.concatenate([ch_ov, np.clip((mel8 + 1.0) * 0.5, 0.0, 1.0)], axis=-1).astype(np.float32)
        fp_n = fp / (np.linalg.norm(fp, axis=-1, keepdims=True) + 1e-5)

        def _lag_cos_sim(lag_steps: int) -> np.ndarray:
            if t_len <= lag_steps:
                return np.zeros(t_len, dtype=np.float32)
            sim = np.zeros(t_len, dtype=np.float32)
            raw_s = (fp_n[lag_steps:] * fp_n[:-lag_steps]).sum(axis=-1)
            sim[lag_steps:] = np.clip(raw_s, 0.0, 1.0)
            # 1/4 小节轻平滑，反映乐句级重复而非单帧抖动
            k_w = max(3, grid_div // 4)
            csum = np.concatenate([[0.0], np.cumsum(sim, dtype=np.float64)])
            idx = np.arange(t_len)
            lo = np.maximum(0, idx - k_w + 1)
            return ((csum[idx + 1] - csum[lo]) / np.maximum(1, idx - lo + 1)).astype(np.float32)

        sim_1bar = _lag_cos_sim(grid_div)
        sim_2bar = _lag_cos_sim(grid_div * 2)
        sim_4bar = _lag_cos_sim(grid_div * 4)

        if x.shape[-1] >= 81:
            # 真实混音中旋律轨（other+vocals）占比
            melodic_dom = np.clip(x[:, 2, 78] + x[:, 3, 78], 0.0, 1.0).astype(np.float32)
        else:
            r_sum = x[:, :, 65].sum(axis=1) + 1e-5
            melodic_dom = np.clip((x[:, 2, 65] + x[:, 3, 65]) / r_sum, 0.0, 1.0).astype(np.float32)

        cols.extend([sim_1bar, sim_2bar, sim_4bar, melodic_dom])

    macro = np.stack(cols[:macro_dim], axis=-1).astype(np.float32)
    return macro

"""Dynamix 谱面配置指纹提取与全库相似配置检索工具。

功能：
1. 读取用户指定的种子谱面片段（精确到 MM:SS 时间区间），计算 14 维「配置手感指纹」
2. 建立/更新 configs/pattern_library.json 配置分类库
3. 以滑动小节窗口扫描全库 746 张明文 XML，按标准化欧氏/余弦相似度自动检索并合并高相似候选段落
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chart_parser import ChartData, NoteEvent, load_chart_from_zip
from src.credits import load_alias_config, resolve_charter_name
from src.hand_dp import FrontNoteBrief, assign_hands_front

FEAT_KEYS = [
    "front_nps",          # 正面每秒音符数
    "normal_ratio",       # 正面 NORMAL 占比
    "chain_ratio",        # 正面 CHAIN 占比
    "hold_ratio",         # 正面 HOLD 占比
    "chord_ratio",        # 正面同帧双押/多押拍点占比
    "dense_16th_ratio",   # 相邻拍间隔 <= 1/12 小节 (含16分/12分高速流) 的占比
    "cv_dt",              # 相邻拍时间差变异系数（越低越均匀连绵）
    "alt_hand_ratio",     # DP 拆手后的左右手交替率
    "same_hand_jack",     # 高速同手纵连占比
    "pos_std",            # 正面横坐标标准差
    "mean_step_dx",       # 相邻音符平均横向步长 |dx|
    "big_jump_ratio",     # 大跨度跳跃 (|dx| >= 2.0) 占比
    "stair_ratio",        # 连续 3 键以上单向楼梯占比
    "side_ratio",         # 侧面音符占该段总音符比例
]

# 检索时强调「配置本质」的维度权重（键型、密度、均匀度、交互率、双押、步长最能刻画键盘手感）
FEAT_WEIGHTS = np.array([
    1.5,  # front_nps
    1.6,  # normal_ratio
    1.2,  # chain_ratio
    1.0,  # hold_ratio
    1.5,  # chord_ratio
    1.6,  # dense_16th_ratio
    1.2,  # cv_dt
    1.5,  # alt_hand_ratio
    1.0,  # same_hand_jack
    1.0,  # pos_std
    1.3,  # mean_step_dx
    1.1,  # big_jump_ratio
    1.1,  # stair_ratio
    0.8,  # side_ratio
], dtype=np.float64)


def fmt_mmss(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = int(round(sec - m * 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m}:{s:02d}"


def extract_segment_fingerprint(
    notes_all: List[NoteEvent],
    bar_per_min: float,
    start_sec: float,
    end_sec: float,
) -> Optional[Dict[str, float]]:
    """计算指定时间区间 [start_sec, end_sec] 内的 14 维配置指纹。"""
    seg_all = [n for n in notes_all if start_sec <= n.start_sec <= end_sec]
    front = [n for n in seg_all if n.face == "front"]
    if len(front) < 20:
        return None

    dur = max(end_sec - start_sec, 1.0)
    front.sort(key=lambda n: (round(n.start_sec, 4), n.center_pos))

    n_f = len(front)
    n_tot = len(seg_all)
    normal_ratio = sum(1 for n in front if n.note_type == "NORMAL") / n_f
    chain_ratio = sum(1 for n in front if n.note_type == "CHAIN") / n_f
    hold_ratio = sum(1 for n in front if n.note_type == "HOLD") / n_f
    side_ratio = (n_tot - n_f) / max(n_tot, 1)

    # 按同拍分组（<=15ms视为同拍）
    groups: List[List[NoteEvent]] = []
    cur = [front[0]]
    for n in front[1:]:
        if abs(n.start_sec - cur[0].start_sec) <= 0.015:
            cur.append(n)
        else:
            groups.append(cur)
            cur = [n]
    groups.append(cur)

    n_g = len(groups)
    chord_ratio = sum(1 for g in groups if len(g) >= 2) / max(n_g, 1)

    # 拍点间隔分布
    g_bars = np.array([g[0].start_bar for g in groups], dtype=np.float64)
    g_secs = np.array([g[0].start_sec for g in groups], dtype=np.float64)
    if len(g_bars) >= 2:
        dbars = np.diff(g_bars)
        dsecs = np.diff(g_secs)
        # 1/12 小节 ≈ 0.0833 (覆盖16分0.0625、12分0.0833、24分/32分密集流)
        dense_16th_ratio = float(np.mean(dbars <= 0.095))
        # 剔除 > 0.5 小节的段落大休止再算连段均匀度
        valid_dt = dsecs[dbars <= 0.30]
        if len(valid_dt) >= 3:
            cv_dt = float(np.std(valid_dt) / (np.mean(valid_dt) + 1e-6))
        else:
            cv_dt = 1.0
    else:
        dense_16th_ratio = 0.0
        cv_dt = 1.0

    # DP 拆手计算左右手交替率与同手高速纵连
    briefs = [FrontNoteBrief(n.start_sec, n.end_sec, n.start_bar, n.center_pos, n.note_type) for n in front]
    hands = assign_hands_front(briefs)
    alt_cnt = jack_cnt = trans_cnt = 0
    for i in range(1, n_f):
        dt = front[i].start_sec - front[i - 1].start_sec
        if dt <= 0.015:
            continue
        trans_cnt += 1
        if hands[i] != hands[i - 1]:
            alt_cnt += 1
        elif dt < 0.16 and abs(front[i].center_pos - front[i - 1].center_pos) < 0.8:
            jack_cnt += 1
    alt_hand_ratio = alt_cnt / max(trans_cnt, 1)
    same_hand_jack = jack_cnt / max(trans_cnt, 1)

    # 空间几何特征
    positions = np.array([n.center_pos for n in front], dtype=np.float64)
    pos_std = float(np.std(positions))
    dxs = []
    signed_dx = []
    for i in range(1, n_f):
        if front[i].start_sec - front[i - 1].start_sec > 0.015:
            dx = front[i].center_pos - front[i - 1].center_pos
            dxs.append(abs(dx))
            signed_dx.append(dx)
    if dxs:
        dxs_arr = np.array(dxs, dtype=np.float64)
        mean_step_dx = float(np.mean(dxs_arr))
        big_jump_ratio = float(np.mean(dxs_arr >= 2.0))
    else:
        mean_step_dx = 0.0
        big_jump_ratio = 0.0

    # 连续单向楼梯占比（连续 >= 2 次同方向且步长 0.25~1.8）
    stair_hits = 0
    for i in range(1, len(signed_dx)):
        a, b = signed_dx[i - 1], signed_dx[i]
        if a * b > 0 and 0.2 <= abs(a) <= 1.8 and 0.2 <= abs(b) <= 1.8:
            stair_hits += 1
    stair_ratio = stair_hits / max(len(signed_dx), 1)

    widths = [n.visual_width for n in front]
    start_bar = front[0].start_bar
    end_bar = front[-1].start_bar

    return {
        "front_nps": round(n_f / dur, 2),
        "normal_ratio": round(normal_ratio, 3),
        "chain_ratio": round(chain_ratio, 3),
        "hold_ratio": round(hold_ratio, 3),
        "chord_ratio": round(chord_ratio, 3),
        "dense_16th_ratio": round(dense_16th_ratio, 3),
        "cv_dt": round(min(cv_dt, 2.0), 3),
        "alt_hand_ratio": round(alt_hand_ratio, 3),
        "same_hand_jack": round(same_hand_jack, 3),
        "pos_std": round(pos_std, 3),
        "mean_step_dx": round(mean_step_dx, 3),
        "big_jump_ratio": round(big_jump_ratio, 3),
        "stair_ratio": round(stair_ratio, 3),
        "side_ratio": round(side_ratio, 3),
        "_front_notes": n_f,
        "_total_notes": n_tot,
        "_width_median": round(float(np.median(widths)), 2),
        "_start_bar": round(start_bar, 1),
        "_end_bar": round(end_bar, 1),
    }


def vec_from_fp(fp: Dict[str, float]) -> np.ndarray:
    return np.array([fp[k] for k in FEAT_KEYS], dtype=np.float64)


def main() -> None:
    raw_dir = ROOT_DIR / "data" / "raw" / "chart"
    alias_cfg = load_alias_config()

    # 用户指定的首批种子片段（注：daybreak 仅有 giga.xml，mega.xml 待补）
    seed_specs = [
        {
            "label": "躯樹の墓守 GIGA (1:10-1:53)",
            "zip": "[G15]躯樹の墓守 - 隣の庭は青い(庭師+Aoi).zip",
            "diff_match": "GIGA",
            "start_sec": 70.0,
            "end_sec": 113.0,
        },
        {
            "label": "Theatore Creatore GIGA (1:27-1:58)",
            "zip": "[G15]Theatore Creatore - Toby Fox & かめりあ.zip",
            "diff_match": "GIGA",
            "start_sec": 87.0,
            "end_sec": 118.0,
        },
        {
            "label": "The Daybreak Will Never Come Again GIGA (1:48-2:17)",
            "zip": "[c]The Daybreak Will Never Come Again.zip",
            "diff_match": "GIGA",
            "start_sec": 108.0,
            "end_sec": 137.0,
        },
        {
            "label": "新彩 MEGA (2:06-结尾)",
            "zip": "[M15]彩 - MisoilePunch♪.zip",
            "diff_match": "MEGA",
            "start_sec": 126.0,
            "end_sec": None,
        },
    ]

    print("=== 1. 解析「average键盘」种子片段配置指纹 ===")
    seed_records = []
    seed_vecs = []
    seed_exclude = []  # (song_id, diff_name, start_sec, end_sec)

    for sp in seed_specs:
        zp = raw_dir / sp["zip"]
        charts, _ = load_chart_from_zip(zp)
        chart = next(
            (c for c in charts if sp["diff_match"].upper() in c.difficulty_name.upper()),
            charts[0],
        )
        e_sec = sp["end_sec"] if sp["end_sec"] is not None else max(n.end_sec for n in chart.notes)
        fp = extract_segment_fingerprint(chart.notes, chart.bar_per_min, sp["start_sec"], e_sec)
        if fp is None:
            print(f"  [警告] {sp['label']} 音符过少，跳过")
            continue
        seed_vecs.append(vec_from_fp(fp))
        seed_exclude.append((chart.song_id, chart.difficulty_name, sp["start_sec"], e_sec))
        rec = {
            "label": sp["label"],
            "song_id": chart.song_id,
            "title": chart.title,
            "difficulty": chart.difficulty_name,
            "charter": resolve_charter_name(chart.charter, chart.song_id, alias_cfg),
            "bpm": chart.bpm,
            "start_sec": round(sp["start_sec"], 1),
            "end_sec": round(e_sec, 1),
            "time_range": f"{fmt_mmss(sp['start_sec'])}-{fmt_mmss(e_sec)}",
            "bar_range": [fp["_start_bar"], fp["_end_bar"]],
            "fingerprint": fp,
        }
        seed_records.append(rec)
        print(
            f"  • {sp['label']} [小节 {fp['_start_bar']:.0f}-{fp['_end_bar']:.0f}, {fp['_front_notes']}正面键]\n"
            f"    NPS={fp['front_nps']:.1f} | NORMAL={fp['normal_ratio']*100:.0f}% CHAIN={fp['chain_ratio']*100:.0f}% HOLD={fp['hold_ratio']*100:.0f}% | "
            f"16分密集={fp['dense_16th_ratio']*100:.0f}% | 双押={fp['chord_ratio']*100:.0f}% | "
            f"交互率={fp['alt_hand_ratio']*100:.0f}% | 步长dx={fp['mean_step_dx']:.2f} | 大跳={fp['big_jump_ratio']*100:.0f}% | 侧面={fp['side_ratio']*100:.0f}%"
        )

    seed_mat = np.stack(seed_vecs, axis=0)
    proto_mean = seed_mat.mean(axis=0)
    proto_dict = {k: round(float(v), 3) for k, v in zip(FEAT_KEYS, proto_mean)}
    print("\n【average键盘 种子均值指纹】")
    print(
        f"  正面NPS={proto_dict['front_nps']:.2f} | NORMAL={proto_dict['normal_ratio']*100:.1f}% | "
        f"16分密集度={proto_dict['dense_16th_ratio']*100:.1f}% | 双押率={proto_dict['chord_ratio']*100:.1f}% | "
        f"左右手交替={proto_dict['alt_hand_ratio']*100:.1f}% | 平均步长={proto_dict['mean_step_dx']:.2f} | "
        f"位置标准差={proto_dict['pos_std']:.2f} | 侧面占比={proto_dict['side_ratio']*100:.1f}%"
    )

    print("\n=== 2. 扫描全库 746 张 XML 提取滑窗样本并检索最相似段落 ===")
    t0 = time.perf_counter()
    all_windows: List[Dict] = []
    all_vecs: List[np.ndarray] = []

    zips = sorted(raw_dir.glob("*.zip"))
    for zp in zips:
        try:
            charts, _ = load_chart_from_zip(zp)
        except Exception:
            continue
        for chart in charts:
            if chart.bar_per_min <= 0 or len(chart.notes) < 40:
                continue
            front = [n for n in chart.notes if n.face == "front"]
            if len(front) < 30:
                continue
            sec_per_bar = 60.0 / chart.bar_per_min
            # 按约 12 秒窗口、步长 6 秒滑动扫描（兼容不同 BPM 的等价听感时长）
            t_min = min(n.start_sec for n in front)
            t_max = max(n.start_sec for n in front)
            win_sec = 12.0
            step_sec = 6.0
            cur_t = t_min
            charter_name = resolve_charter_name(chart.charter, chart.song_id, alias_cfg) or chart.charter or "Unknown"

            while cur_t + 8.0 <= t_max:
                w_end = min(t_max, cur_t + win_sec)
                fp = extract_segment_fingerprint(chart.notes, chart.bar_per_min, cur_t, w_end)
                if fp is not None and fp["front_nps"] >= 5.0 and fp["normal_ratio"] >= 0.72:
                    all_vecs.append(vec_from_fp(fp))
                    all_windows.append(
                        {
                            "song_id": chart.song_id,
                            "title": chart.title,
                            "difficulty": chart.difficulty_name,
                            "level": chart.difficulty_level,
                            "charter": charter_name,
                            "bpm": chart.bpm,
                            "start_sec": round(cur_t, 1),
                            "end_sec": round(w_end, 1),
                            "fp": fp,
                        }
                    )
                cur_t += step_sec

    vec_mat = np.stack(all_vecs, axis=0)
    # 全库标准化 (Z-score) 后计算加权欧氏距离与相似度
    mu = vec_mat.mean(axis=0)
    sd = vec_mat.std(axis=0) + 1e-6

    z_all = (vec_mat - mu) / sd
    z_proto = (proto_mean - mu) / sd
    # 同时计算到每个种子片段的最近距离 + 到种子均值的距离，兼顾共性与内部多样性
    z_seeds = (seed_mat - mu) / sd

    diff_mean = (z_all - z_proto[None, :]) * np.sqrt(FEAT_WEIGHTS)[None, :]
    dist_mean = np.sqrt((diff_mean ** 2).sum(axis=1))

    # 到最近种子的距离
    dist_min_seed = np.full(len(z_all), 1e9, dtype=np.float64)
    for zs in z_seeds:
        d = np.sqrt((((z_all - zs[None, :]) ** 2) * FEAT_WEIGHTS[None, :]).sum(axis=1))
        dist_min_seed = np.minimum(dist_min_seed, d)

    # 综合距离：0.65 * 到均值距离 + 0.35 * 到最近种子距离
    comb_dist = 0.65 * dist_mean + 0.35 * dist_min_seed
    sim_scores = np.exp(-0.22 * comb_dist) * 100.0  # 映射到 0~100 直观相似度分

    for i, w in enumerate(all_windows):
        w["score"] = round(float(sim_scores[i]), 1)
        w["dist"] = round(float(comb_dist[i]), 3)

    # 过滤与种子片段重叠的窗口
    def _is_seed_overlap(w: Dict) -> bool:
        for sid, dname, s0, e0 in seed_exclude:
            if w["song_id"] == sid and w["difficulty"] == dname:
                if not (w["end_sec"] < s0 - 2.0 or w["start_sec"] > e0 + 2.0):
                    return True
        return False

    # 按同曲同难度合并连续高分窗口（>= 阈值）
    candidates = [w for w in all_windows if not _is_seed_overlap(w)]
    candidates.sort(key=lambda x: (x["song_id"], x["difficulty"], x["start_sec"]))

    # 取前 15% 高分窗口再合并连续段落
    score_cut = float(np.percentile([c["score"] for c in candidates], 88))
    high_wins = [c for c in candidates if c["score"] >= score_cut]

    merged: List[Dict] = []
    for w in high_wins:
        if (
            merged
            and merged[-1]["song_id"] == w["song_id"]
            and merged[-1]["difficulty"] == w["difficulty"]
            and w["start_sec"] <= merged[-1]["end_sec"] + 4.0
        ):
            m = merged[-1]
            m["end_sec"] = max(m["end_sec"], w["end_sec"])
            m["score"] = max(m["score"], w["score"])
            m["_scores"].append(w["score"])
            if w["score"] >= m["score"]:
                m["fp"] = w["fp"]
        else:
            item = dict(w)
            item["_scores"] = [w["score"]]
            merged.append(item)

    # 计算合并段综合得分（峰值 0.6 + 均值 0.4 + 略奖励较长连续段）
    for m in merged:
        dur_m = m["end_sec"] - m["start_sec"]
        m["avg_score"] = round(float(np.mean(m["_scores"])), 1)
        m["rank_score"] = round(0.55 * m["score"] + 0.45 * m["avg_score"] + min(dur_m / 30.0, 1.0) * 2.5, 2)
        m["time_range"] = f"{fmt_mmss(m['start_sec'])}-{fmt_mmss(m['end_sec'])}"
        del m["_scores"]

    # 每首歌只保留得分最高的 1 个代表段落，保证推荐列表多样性
    best_per_song: Dict[str, Dict] = {}
    for m in sorted(merged, key=lambda x: -x["rank_score"]):
        if m["song_id"] not in best_per_song:
            best_per_song[m["song_id"]] = m
    top_hits = list(best_per_song.values())[:25]

    print(f"扫描完成 ({time.perf_counter()-t0:.1f}s)，共评估 {len(all_windows):,} 个高密滑窗，筛选出 Top {len(top_hits)} 相似候选曲段:\n")
    for rank, h in enumerate(top_hits, 1):
        fp = h["fp"]
        print(
            f"{rank:02d}. [{h['score']:4.1f}分] {h['title']} [{h['difficulty']}] ({h['charter']}) | "
            f"{h['time_range']} (BPM={h['bpm']:.0f}) | "
            f"NPS={fp['front_nps']:.1f} Tap={fp['normal_ratio']*100:.0f}% 16分={fp['dense_16th_ratio']*100:.0f}% "
            f"双押={fp['chord_ratio']*100:.0f}% 交互={fp['alt_hand_ratio']*100:.0f}% dx={fp['mean_step_dx']:.2f}"
        )

    # 写入正式配置分类库 configs/pattern_library.json
    lib_path = ROOT_DIR / "configs" / "pattern_library.json"
    lib_path.parent.mkdir(parents=True, exist_ok=True)
    lib = json.loads(lib_path.read_text(encoding="utf-8")) if lib_path.exists() else {"patterns": {}}
    lib["patterns"]["average键盘"] = {
        "name": "average键盘",
        "description": "均质高密底力交互键盘流（高Normal Tap占比、连绵16分均质流、高左右手交替、适度双押点缀、无大幅杂乱演出）",
        "pending_seeds": [
            {
                "note": "daybreak mega 0:30-0:42（当前库内仅有 giga.xml，待补充 mega.xml 后加入）"
            }
        ],
        "prototype_fingerprint": proto_dict,
        "seeds": seed_records,
    }
    lib_path.write_text(json.dumps(lib, ensure_ascii=False, indent=2), encoding="utf-8")

    # 保存候选检索明细
    out_cand = ROOT_DIR / "outputs" / "pattern_candidates_average_keyboard.json"
    out_cand.parent.mkdir(parents=True, exist_ok=True)
    out_cand.write_text(json.dumps(top_hits, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n配置分类库已建档: {lib_path}")
    print(f"Top 25 相似候选已保存: {out_cand}")


if __name__ == "__main__":
    main()

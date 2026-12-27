"""解析 Reb / Explode 官方社区定数表并与本地 data/features 曲库全量对齐。

功能：
1. 兼容 WPS/Excel 导出的 .xlsx（直接解析 OOXML sharedStrings + sheet XML，规避 openpyxl font family>14 报错）
2. 以 Reb 服定数（15.0+）为最高优先级，Explode 全量表（1.00~17.00，含谱师同名消歧）与 2025-06-28 私服终版 13+ 定数表补齐其余难度及后期新增曲目
3. 自动匹配 data/features/*.npz 中的每一张谱面，计算每张真谱的：
   - exact_constant: 精确小数定数（如 14.72 / 15.82）
   - constant_source: reb | explode | explode_2025 | fallback_int
   - mean_nps / front_nps / side_nps / peak_nps_p90 / chord_ratio / multi_ratio / side_ratio
4. 输出 configs/chart_constants.json（供全套训练脚本、定数评估器与推理校准曲线统一读取）
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx_sheets_raw(xlsx_path: Path) -> Dict[str, List[Dict[str, str]]]:
    """用纯标准库安全读取任意 Excel/WPS .xlsx，返回 {sheet_name: [{col_letter: text}, ...]}。"""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        # 1. Shared strings
        sst: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                parts = [t.text or "" for t in si.findall(".//m:t", NS)]
                sst.append("".join(parts))

        # 2. Workbook sheet name -> target path
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {r.attrib["Id"]: r.attrib["Target"].lstrip("/") for r in rels}

        out: Dict[str, List[Dict[str, str]]] = {}
        for sh in wb.findall(".//m:sheet", NS):
            name = sh.attrib["name"]
            rid = sh.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            target = rid_to_target.get(rid, "")
            if not target.startswith("xl/"):
                target = "xl/" + target
            if target not in zf.namelist():
                continue
            sroot = ET.fromstring(zf.read(target))
            rows: List[Dict[str, str]] = []
            for row in sroot.findall(".//m:sheetData/m:row", NS):
                rd: Dict[str, str] = {}
                for c in row.findall("m:c", NS):
                    ref = c.attrib.get("r", "")
                    col = "".join(ch for ch in ref if ch.isalpha())
                    ctype = c.attrib.get("t", "")
                    v_el = c.find("m:v", NS)
                    is_el = c.find("m:is", NS)
                    val = ""
                    if ctype == "s" and v_el is not None and v_el.text is not None:
                        idx = int(v_el.text)
                        val = sst[idx] if 0 <= idx < len(sst) else ""
                    elif ctype == "inlineStr" and is_el is not None:
                        val = "".join(t.text or "" for t in is_el.findall(".//m:t", NS))
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    if val != "":
                        rd[col] = val.strip()
                if rd:
                    rows.append(rd)
            out[name] = rows
    return out


def norm_text(s: str) -> str:
    s = s.replace("\u00a0", " ").replace("～", "~").replace("〜", "~").replace("：", ":").replace("！", "!")
    s = s.replace("（", "(").replace("）", ")").replace("Ø", "o").replace("ø", "o").replace("Χ", "x").replace("χ", "x")
    return "".join(ch.lower() for ch in s if ch.isalnum() or ord(ch) > 127)


def canonical_diff(raw_diff: str) -> str:
    u = raw_diff.upper()
    for d in ("TERA", "GIGA", "MEGA", "HARD", "NORMAL", "CASUAL"):
        if d in u:
            return d
    if re.search(r"(^|[^A-Z])G\d", u):
        return "GIGA"
    if re.search(r"(^|[^A-Z])M\d", u):
        return "MEGA"
    if re.search(r"(^|[^A-Z])H\d", u):
        return "HARD"
    if re.search(r"(^|[^A-Z])N\d", u):
        return "NORMAL"
    if re.search(r"(^|[^A-Z])C\d", u):
        return "CASUAL"
    return u.strip()


def parse_explode_table(xlsx_path: Path) -> List[Dict]:
    """解析 Explode 定数表 (sheet '定数表')，每条记录: {title, charter, diff_type, constant, declared_lv, note}。"""
    sheets = read_xlsx_sheets_raw(xlsx_path)
    rows = sheets.get("定数表", [])
    records: List[Dict] = []
    # 列对应：C/H=GIGA(or TERA), D/I=MEGA, E/J=HARD, F/K=NORMAL, G/L=CASUAL
    col_pairs = [("C", "H", "GIGA"), ("D", "I", "MEGA"), ("E", "J", "HARD"), ("F", "K", "NORMAL"), ("G", "L", "CASUAL")]
    for r in rows[1:]:
        title = r.get("A", "").strip()
        if not title:
            continue
        charter = r.get("B", "").strip()
        note = r.get("M", "").strip()
        for c_col, lv_col, default_diff in col_pairs:
            c_raw = r.get(c_col, "")
            if not c_raw:
                continue
            try:
                const = round(float(c_raw), 2)
            except ValueError:
                continue
            lv_txt = r.get(lv_col, "")
            d_type = canonical_diff(lv_txt) if lv_txt else default_diff
            records.append(
                {
                    "title": title,
                    "title_norm": norm_text(title),
                    "charter": charter,
                    "charter_norm": norm_text(charter),
                    "diff_type": d_type,
                    "constant": const,
                    "declared_lv": lv_txt,
                    "note": note,
                    "source": "explode",
                }
            )
    return records


def parse_reb_table(xlsx_path: Path) -> List[Dict]:
    """解析 Reb 服 15.0+ 定数表 (Sheet1)，返回 {title, title_norm, constant} 列表（保留同名多条以按高定数排序匹配）。"""
    sheets = read_xlsx_sheets_raw(xlsx_path)
    rows = next(iter(sheets.values()), [])
    records: List[Dict] = []
    for r in rows[1:]:
        title = r.get("A", "").strip()
        c_raw = r.get("B", "").strip()
        if not title or not c_raw:
            continue
        try:
            const = round(float(c_raw), 2)
        except ValueError:
            continue
        records.append(
            {
                "title": title,
                "title_norm": norm_text(title),
                "constant": const,
                "source": "reb",
            }
        )
    return records


def parse_final2025_table(xlsx_path: Path) -> List[Dict]:
    """解析 2025-06-28 私服终版 13+/14+/15+ 定数表（含后期新增曲目与物量）。"""
    sheets = read_xlsx_sheets_raw(xlsx_path)
    records: List[Dict] = []
    for sh_name in ("15+", "14", "13"):
        rows = sheets.get(sh_name, [])
        for r in rows[1:]:
            title = r.get("B", "").strip()
            d_raw = r.get("C", "").strip()
            c_raw = r.get("D", "").strip()
            n_raw = r.get("G", "").strip()
            if not title or not c_raw:
                continue
            try:
                const = round(float(c_raw), 2)
            except ValueError:
                continue
            notes_val: Optional[int] = None
            if n_raw:
                try:
                    notes_val = int(round(float(n_raw)))
                except ValueError:
                    notes_val = None
            records.append(
                {
                    "title": title,
                    "title_norm": norm_text(title),
                    "diff_type": canonical_diff(d_raw),
                    "declared_lv": d_raw,
                    "constant": const,
                    "note_count": notes_val,
                    "sheet": sh_name,
                    "source": "explode_2025",
                }
            )
    return records


def compute_chart_profile(npz_path: Path, meta: Dict) -> Dict[str, float]:
    """从预处理好的 data/features/*.npz 计算单张真谱的三维难度画像。"""
    d = np.load(npz_path, allow_pickle=False)
    labels = d["labels"]            # [T, 3, 4]
    front_slots = d["front_slots"]  # [T, 10]
    side_slots = d["side_slots"]    # [T, 2, 5]
    if "front_count" in d.files:
        f_cnt = d["front_count"].astype(np.float32)
    else:
        f_cnt = front_slots.sum(axis=-1).astype(np.float32)

    grid_div = int(meta.get("grid_div", 48))
    bpm = max(float(meta.get("bpm", 150.0)), 40.0)
    dur = max(float(meta.get("duration_sec", 60.0)), 10.0)
    sec_per_bar = 60.0 / (bpm / 4.0)

    # 仅统计真实出键（不含 HOLD_BODY 通道 3）
    l_hit = (labels[:, 1, :3].sum(axis=-1) > 0.5).astype(np.float32)
    r_hit = (labels[:, 2, :3].sum(axis=-1) > 0.5).astype(np.float32)
    tot_hit = f_cnt + l_hit + r_hit

    f_notes = float(f_cnt.sum())
    s_notes = float(l_hit.sum() + r_hit.sum())
    t_notes = f_notes + s_notes

    # 按 2 小节滑窗统计 NPS，取 P90 峰值爆发密度（真正决定高潮难度！）
    win = max(1, grid_div * 2)
    n_wins = max(1, len(tot_hit) // win)
    win_nps = []
    for wi in range(n_wins):
        seg = tot_hit[wi * win : (wi + 1) * win]
        win_nps.append(float(seg.sum()) / (2.0 * sec_per_bar))
    peak_p90 = float(np.percentile(win_nps, 90)) if win_nps else (t_notes / dur)
    peak_max = float(max(win_nps)) if win_nps else (t_notes / dur)

    onset_mask = tot_hit > 0.5
    n_onsets = max(1, int(onset_mask.sum()))
    chord2_ratio = float(((tot_hit >= 2.0) & onset_mask).sum()) / n_onsets
    chord3_ratio = float(((tot_hit >= 3.0) & onset_mask).sum()) / n_onsets
    side_ratio = s_notes / max(1.0, t_notes)

    return {
        "total_notes": int(round(t_notes)),
        "mean_nps": round(t_notes / dur, 3),
        "front_nps": round(f_notes / dur, 3),
        "side_nps": round(s_notes / dur, 3),
        "peak_nps_p90": round(peak_p90, 3),
        "peak_nps_max": round(peak_max, 3),
        "chord2_ratio": round(chord2_ratio, 4),
        "chord3_ratio": round(chord3_ratio, 4),
        "side_ratio": round(side_ratio, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 Reb 优先精确小数定数映射 configs/chart_constants.json")
    parser.add_argument("--reb-xlsx", type=Path, required=True)
    parser.add_argument("--explode-xlsx", type=Path, required=True)
    parser.add_argument("--final2025-xlsx", type=Path, default=None, help="可选：2025终版13+定数表，用于补齐后期新增曲目")
    parser.add_argument("--feat-dir", type=Path, default=ROOT_DIR / "data" / "features")
    parser.add_argument("--out-json", type=Path, default=ROOT_DIR / "configs" / "chart_constants.json")
    args = parser.parse_args()

    exp_recs = parse_explode_table(args.explode_xlsx)
    reb_recs = parse_reb_table(args.reb_xlsx)
    f25_recs = parse_final2025_table(args.final2025_xlsx) if (args.final2025_xlsx and args.final2025_xlsx.exists()) else []
    print(
        f"已解析 Explode 全量定数条目: {len(exp_recs)} | Reb 15.0+ 覆盖条目: {len(reb_recs)} "
        f"| 2025私服终版 13+ 条目: {len(f25_recs)}"
    )

    # 按 title_norm 建索引
    exp_by_title: Dict[str, List[Dict]] = defaultdict(list)
    for r in exp_recs:
        exp_by_title[r["title_norm"]].append(r)

    f25_by_title: Dict[str, List[Dict]] = defaultdict(list)
    for r in f25_recs:
        f25_by_title[r["title_norm"]].append(r)

    reb_by_title: Dict[str, List[float]] = defaultdict(list)
    for r in reb_recs:
        reb_by_title[r["title_norm"]].append(r["constant"])
    for k in reb_by_title:
        reb_by_title[k].sort(reverse=True)

    all_exp_titles = list(exp_by_title.keys())
    all_f25_titles = list(f25_by_title.keys())
    all_reb_titles = list(reb_by_title.keys())

    matched_charts: Dict[str, Dict] = {}
    src_counts = defaultdict(int)
    april_fools: List[str] = []
    recovered_2025: List[Tuple[str, str, float]] = []

    for p in sorted(args.feat_dir.glob("*.npz")):
        try:
            d = np.load(p, allow_pickle=False)
            meta = json.loads(str(d["meta_json"]))
        except Exception:
            continue

        sid = str(meta.get("song_id", ""))
        dname = str(meta.get("difficulty_name", ""))
        cid = f"{sid}__{dname}"
        title = str(meta.get("title", "")).strip()
        charter = str(meta.get("charter", "")).strip()
        dlv = str(meta.get("difficulty_level", "")).strip()
        d_type = canonical_diff(dname)
        t_norm = norm_text(title)
        c_norm = norm_text(charter)
        prof = compute_chart_profile(p, meta)

        # 1. 先在 Explode 全量表里做精确/消歧匹配（带难度与谱师信息）
        exp_cands = exp_by_title.get(t_norm, [])
        if not exp_cands and len(t_norm) >= 4:
            close = difflib.get_close_matches(t_norm, all_exp_titles, n=1, cutoff=0.88)
            if close:
                exp_cands = exp_by_title[close[0]]

        chosen_exp = None
        if exp_cands:
            same_diff = [r for r in exp_cands if r["diff_type"] == d_type]
            pool = same_diff if same_diff else []
            if len(pool) == 1:
                chosen_exp = pool[0]
            elif len(pool) > 1:
                # 同名同难度按谱师名相似度消歧（如 ΣmbryØ / VEZZELiX / Bloody Marquis）
                chosen_exp = max(
                    pool,
                    key=lambda r: difflib.SequenceMatcher(None, c_norm, r["charter_norm"]).ratio(),
                )

        # 2. 检查 Reb 15.0+ 优先覆盖，以及 2025 私服终版表补齐后期新增曲目
        const_val: Optional[float] = None
        source = "fallback_int"

        reb_vals = reb_by_title.get(t_norm, [])
        if not reb_vals and len(t_norm) >= 4:
            close_r = difflib.get_close_matches(t_norm, all_reb_titles, n=1, cutoff=0.90)
            if close_r:
                reb_vals = reb_by_title[close_r[0]]

        if chosen_exp is not None:
            const_val = chosen_exp["constant"]
            source = "explode"
            if const_val == 0.0:
                april_fools.append(cid)
            # 若该谱在 Explode 里属于 >=14.85 高难档，且在 Reb 15.0+ 表中有值，按 Reb 覆盖！
            if reb_vals and const_val >= 14.85:
                # 选与 explode 定数最接近的 Reb 条目（解决 Traveler 双15、ΣmbryØ 双15、Bloody Marquis 双15）
                best_reb = min(reb_vals, key=lambda v: abs(v - const_val))
                if abs(best_reb - const_val) <= 0.45:
                    const_val = best_reb
                    source = "reb"
        else:
            # 2a. 先查 2025 私服终版 13+ 定数表（补齐 2024~2025 后期上架的 Ranked 谱）
            f25_cands = f25_by_title.get(t_norm, [])
            if not f25_cands and len(t_norm) >= 4:
                close_25 = difflib.get_close_matches(t_norm, all_f25_titles, n=1, cutoff=0.90)
                if close_25:
                    f25_cands = f25_by_title[close_25[0]]
            same_25 = [r for r in f25_cands if r["diff_type"] == d_type]
            if same_25:
                if len(same_25) == 1:
                    chosen_25 = same_25[0]
                else:
                    # 多条同曲同难度时按物量接近度消歧（XML 物量通常约等于 grid_notes * 1.08）
                    est_xml_notes = prof["total_notes"] * 1.08
                    chosen_25 = min(
                        same_25,
                        key=lambda r: abs((r["note_count"] or est_xml_notes) - est_xml_notes),
                    )
                const_val = chosen_25["constant"]
                source = "explode_2025"
                if reb_vals and const_val >= 14.85:
                    best_reb = min(reb_vals, key=lambda v: abs(v - const_val))
                    if abs(best_reb - const_val) <= 0.45:
                        const_val = best_reb
                        source = "reb"
                if source == "explode_2025":
                    recovered_2025.append((cid, chosen_25["declared_lv"], const_val))
            elif reb_vals and d_type in ("GIGA", "MEGA", "TERA"):
                # 2b. Explode/2025 均未命中但 Reb 命中（如 βlαnoir / Armageddon / Haunted Dance 等 Reb 新增 15+）
                m_num = re.search(r"(\d+)", dlv or dname)
                lv_i = int(m_num.group(1)) if m_num else 15
                if lv_i >= 14:
                    const_val = reb_vals[0]
                    source = "reb"

        # 3. 仍未匹配（如 Xenokega 原创/私服谱）：从 difficulty_level 或 difficulty_name 提取整数定级 + 合理小数估计
        if const_val is None:
            m_num = re.search(r"(\d+(?:\.\d+)?)", dlv)
            if not m_num:
                m_num = re.search(r"(?:GIGA|MEGA|HARD|NORMAL|CASUAL|TERA|G|M|H|N|C)(\d+)", dname.upper())
            if m_num:
                raw_n = float(m_num.group(1))
                if raw_n <= 17.5:
                    const_val = round(raw_n + (0.3 if raw_n == int(raw_n) and raw_n >= 10 else 0.0), 2)
                else:
                    const_val = 0.0
                    april_fools.append(cid)
            else:
                const_val = {"TERA": 17.0, "GIGA": 14.8, "MEGA": 13.3, "HARD": 9.8, "NORMAL": 6.2, "CASUAL": 3.0}.get(d_type, 12.0)

        matched_charts[cid] = {
            "constant": float(const_val),
            "source": source,
            "title": title,
            "charter": charter,
            "diff_type": d_type,
            "declared_lv": dlv,
            "bpm": round(float(meta.get("bpm", 0.0)), 2),
            "left_region": str(meta.get("left_region", "")),
            "right_region": str(meta.get("right_region", "")),
            **prof,
        }
        src_counts[source] += 1

    if recovered_2025:
        print(f"\n=== 2025私服终版表新补齐精确小数定数 ({len(recovered_2025)} 张) ===")
        for cid, lv_s, cv in sorted(recovered_2025, key=lambda x: -x[2]):
            print(f"  {cid:48s} | {lv_s:8s} -> {cv:5.2f}")

    # 按 1.0 档位与高难 0.5 档位汇总真实 Reb/Explode 难度基准曲线
    buckets = [
        (1.0, 5.0), (5.0, 8.0), (8.0, 10.0), (10.0, 11.0),
        (11.0, 12.0), (12.0, 13.0), (13.0, 13.5), (13.5, 14.0),
        (14.0, 14.5), (14.5, 15.0), (15.0, 15.4), (15.4, 15.7), (15.7, 16.2),
    ]
    curve_summary = []
    print("\n=== Reb 优先全库真实三维难度基准曲线 ===")
    for lo, hi in buckets:
        rows_b = [v for v in matched_charts.values() if lo <= v["constant"] < hi and v["source"] in ("reb", "explode", "explode_2025")]
        if not rows_b:
            continue
        rec = {
            "range": f"{lo:.1f}-{hi:.1f}",
            "count": len(rows_b),
            "med_constant": round(float(np.median([x["constant"] for x in rows_b])), 2),
            "med_mean_nps": round(float(np.median([x["mean_nps"] for x in rows_b])), 2),
            "med_front_nps": round(float(np.median([x["front_nps"] for x in rows_b])), 2),
            "med_side_nps": round(float(np.median([x["side_nps"] for x in rows_b])), 2),
            "med_peak_p90": round(float(np.median([x["peak_nps_p90"] for x in rows_b])), 2),
            "med_chord2_pct": round(100.0 * float(np.median([x["chord2_ratio"] for x in rows_b])), 1),
            "med_chord3_pct": round(100.0 * float(np.median([x["chord3_ratio"] for x in rows_b])), 1),
        }
        curve_summary.append(rec)
        print(
            f"  [{rec['range']:9s}] n={rec['count']:3d} | 总均密={rec['med_mean_nps']:5.2f} "
            f"(正={rec['med_front_nps']:4.2f} 侧={rec['med_side_nps']:4.2f}) | "
            f"高潮P90={rec['med_peak_p90']:5.2f} | 2押+={rec['med_chord2_pct']:4.1f}% 3押+={rec['med_chord3_pct']:4.1f}%"
        )

    out_obj = {
        "version": "1.1",
        "priority": "Reb (15.0+) > Explode 2023 Full (with charter disambiguation) > Explode 2025-06-28 Final (13.0+) > fallback_int",
        "summary_counts": dict(src_counts),
        "april_fools_zero_constant": sorted(set(april_fools)),
        "difficulty_curve": curve_summary,
        "charts": matched_charts,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n匹配汇总: {dict(src_counts)} (总计 {len(matched_charts)} 张) | 愚人节0定数={len(set(april_fools))} -> {april_fools}")
    print(f"已写入: {args.out_json}")


if __name__ == "__main__":
    main()

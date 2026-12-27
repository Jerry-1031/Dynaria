"""Dynamix 谱面库健康审计、变速/偏网格筛查与黄金评测集匹配工具。

吸收 Jerry-1031/Dyffusion 的圆谐波偏网格审计与 XML 结构校验思路，
可随时在新一批私服/社区谱面入库后一键运行，自动输出：
1. configs/dataset_health_report.json — 完整体检报告
2. configs/exclude_charts.json        — 建议训练时排除或降权的异常/变速谱清单
3. configs/golden_eval_songs.json     — 与社区精选 52 首标杆谱命中的本地黄金评测曲单
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

FACE_TAGS = ("m_notes", "m_notesLeft", "m_notesRight")

# 社区精选 52 首标杆评测曲（源自 Dyffusion work/selected_maps.txt）
SELECTED_BENCHMARK_TITLES: List[Tuple[str, str]] = [
    ("Ranked", "Emptiness"),
    ("Ranked", "BabeL ~Grand Story~"),
    ("Ranked", "the EmpErroR"),
    ("Ranked", "1116"),
    ("Ranked", "ΣX:Maquina"),
    ("Ranked", "World Vanquisher"),
    ("Ranked", "WE ARE HARDCORE"),
    ("Ranked", "Khionos TiARA"),
    ("Ranked", "scualee"),
    ("Ranked", "Alb"),
    ("Ranked", "Ultimate Weapon pt.2"),
    ("Ranked", "Asterisk"),
    ("Ranked", "L.F.O"),
    ("Ranked", "Climax"),
    ("Ranked", "Traveler ~stand aloof~"),
    ("Ranked", "[PRAW]"),
    ("Ranked", "#1f1e33"),
    ("Ranked", "Angel's Salad"),
    ("Ranked", "Xperanza"),
    ("Ranked", "ニニ"),
    ("Ranked", "Melusia"),
    ("Ranked", "Rampage"),
    ("Ranked", "Quaint Echo"),
    ("Ranked", "Polacro"),
    ("Ranked", "Dreadnought"),
    ("Ranked", "ouroboros -twin stroke of the end-"),
    ("Unranked", "Testify"),
    ("Unranked", "blue army"),
    ("Unranked", "妄想製造傘下"),
    ("Unranked", "Primeval Texture"),
    ("Unranked", "Urania"),
    ("Unranked", "Nacreous Snowmelt (Ver.5)"),
    ("Unranked", "stεganography"),
    ("Unranked", "ouroboros -re;birth-"),
    ("Unranked", "Quietus Ray"),
    ("Unranked", "9TH5IN"),
    ("Unranked", "风屿"),
    ("Unranked", "Annihilator"),
    ("Unranked", "Passage D"),
    ("Unranked", "封焔の135秒"),
    ("Unranked", "To：Be Continued"),
    ("Unranked", "Calamity Tempest"),
    ("Unranked", "girls.exe"),
    ("Unranked", "Absolute Domination"),
    ("Unranked", "Parousia"),
    ("Unranked", "iL"),
    ("Unranked", "Per Aspera Ad Astra"),
    ("Unranked", "What's up? Pop!"),
    ("Unranked", "Towards the 300"),
    ("Unranked", "Dawn Saga"),
    ("Unranked", "ULTiMATE INFLATiON"),
]


def _norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff\u3040-\u30ff]+", "", s.lower())


def audit_xml_bytes(xml_bytes: bytes) -> Dict:
    """对单份 Dynamix CMap XML 做结构合法性与 1/48 圆谐波偏网格审计。"""
    errors: List[str] = []
    warnings: List[str] = []

    raw_bytes = xml_bytes
    # 兼容 Dyffusion anomalies.md 记录的错误 UTF-16 头部声明（实为 UTF-8）
    if b"encoding=\"utf-16\"" in raw_bytes[:120].lower() and not raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        raw_bytes = re.sub(rb'encoding=["\']utf-16["\']', b'encoding="utf-8"', raw_bytes, count=1, flags=re.IGNORECASE)
        warnings.append("repaired_incorrect_utf16_declaration")

    try:
        root = ET.fromstring(raw_bytes)
    except Exception as exc:
        return {"errors": [f"xml_parse_error:{exc}"], "warnings": warnings, "unique_times": 0}

    bar_per_min_txt = root.findtext("m_barPerMin", "")
    try:
        bar_per_min = float(bar_per_min_txt)
        if not (5.0 <= bar_per_min <= 200.0):
            warnings.append(f"unusual_bar_per_min:{bar_per_min}")
    except Exception:
        bar_per_min = 0.0
        errors.append(f"invalid_bar_per_min:{bar_per_min_txt}")

    unique_times_set = set()
    total_notes = 0
    total_holds = 0
    total_subs = 0

    for face_tag in FACE_TAGS:
        parent = root.find(face_tag)
        if parent is None:
            continue
        inner = parent.find("m_notes")
        container = inner if inner is not None else parent

        assets = list(container.findall("CMapNoteAsset"))
        id_counts: Counter = Counter()
        sub_ids_present = set()
        referenced_subs = set()
        holds_here = []

        for a in assets:
            try:
                nid = int(a.findtext("m_id", "-1"))
                ntype = (a.findtext("m_type", "") or "").strip().upper()
                mtime = float(a.findtext("m_time", "nan"))
                mpos = float(a.findtext("m_position", "nan"))
                mwid = float(a.findtext("m_width", "nan"))
                sub_id = int(a.findtext("m_subId", "-1"))
            except Exception as exc:
                errors.append(f"{face_tag}:bad_asset_field:{exc}")
                continue

            if math.isnan(mtime) or math.isnan(mpos) or math.isnan(mwid):
                errors.append(f"{face_tag}:nan_field:id={nid}")
                continue
            if mwid <= 0:
                warnings.append(f"{face_tag}:non_positive_width:id={nid}")

            id_counts[nid] += 1
            if ntype == "SUB":
                sub_ids_present.add(nid)
                total_subs += 1
            else:
                total_notes += 1
                unique_times_set.add(round(mtime, 6))
                if ntype == "HOLD":
                    total_holds += 1
                    holds_here.append((nid, mtime, sub_id))
                    referenced_subs.add(sub_id)

        dup_ids = [nid for nid, cnt in id_counts.items() if cnt > 1]
        if dup_ids:
            warnings.append(f"{face_tag}:duplicate_note_id:{len(dup_ids)}")
        broken_holds = [nid for nid, _, sid in holds_here if sid not in sub_ids_present]
        if broken_holds:
            warnings.append(f"{face_tag}:broken_hold_sub_link:{len(broken_holds)}")
        orphan_subs = sub_ids_present - referenced_subs
        if orphan_subs:
            warnings.append(f"{face_tag}:orphan_sub:{len(orphan_subs)}")

    if total_holds != total_subs:
        warnings.append(f"global_hold_sub_mismatch:{total_holds}!={total_subs}")

    # 圆谐波 1/48 网格偏离审计（复刻 Dyffusion audit_offgrid_prevalence.py 核心算法）
    utimes = np.array(sorted(unique_times_set), dtype=np.float64)
    n_u = len(utimes)
    offgrid_ratio = 0.0
    max_harmonic_r = 1.0
    likely_variable = False

    if n_u >= 10:
        ticks = utimes * 48.0
        # 1. 去主相位偏移（圆均值）
        angles = 2.0 * np.pi * (ticks - np.floor(ticks))
        mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
        phase_shift = (mean_angle / (2.0 * np.pi)) % 1.0
        shifted = ticks - phase_shift
        residuals = np.abs(shifted - np.round(shifted))  # 范围 [0, 0.5]
        offgrid_ratio = float(np.mean(residuals > 0.10))

        # 2. 检验 1~12 次圆谐波（区分稳定细网格如 1/96、1/192 与真变速）
        best_r = 0.0
        for h in range(1, 13):
            ha = 2.0 * np.pi * h * (shifted - np.floor(shifted))
            r = math.hypot(float(np.mean(np.cos(ha))), float(np.mean(np.sin(ha))))
            if r > best_r:
                best_r = r
        max_harmonic_r = best_r
        likely_variable = (n_u >= 50) and (offgrid_ratio >= 0.20) and (max_harmonic_r < 0.80)

    return {
        "errors": errors,
        "warnings": warnings,
        "bar_per_min": round(bar_per_min, 4),
        "bpm": round(bar_per_min * 4.0, 2),
        "total_notes": total_notes,
        "unique_times": n_u,
        "offgrid_ratio": round(offgrid_ratio, 4),
        "max_harmonic_r": round(max_harmonic_r, 4),
        "likely_variable_bpm": likely_variable,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix 谱面库健康审计与变速/异常排雷")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw" / "chart")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "configs")
    args = parser.parse_args()

    zips = sorted(args.raw_dir.glob("*.zip"))
    print(f"开始扫描 {len(zips)} 个谱面压缩包: {args.raw_dir}")

    corrupt_zips: List[Dict] = []
    xml_errors: List[Dict] = []
    xml_warnings: List[Dict] = []
    abnormal_diffs: List[Dict] = []
    variable_bpm_charts: List[Dict] = []
    all_charts: List[Dict] = []
    song_stems_norm: List[Tuple[str, str, str]] = []

    for zp in zips:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                info: Dict = {}
                for n in names:
                    if n.lower().endswith("info.json"):
                        try:
                            info = json.loads(zf.read(n).decode("utf-8", errors="ignore"))
                        except Exception:
                            pass
                        break
                xmls = [n for n in names if n.lower().endswith(".xml")]
                if not xmls:
                    corrupt_zips.append({"zip": zp.name, "reason": "no_xml_in_zip"})
                    continue

                title = info.get("musicName") or zp.stem
                song_stems_norm.append((_norm_title(title), _norm_title(zp.stem), zp.name))
                diff_map = info.get("difficulties", {}) or {}

                for xn in xmls:
                    diff_name = Path(xn).stem.upper()
                    raw_dl = str(diff_map.get(diff_name, diff_map.get(diff_name.lower(), "")))
                    m = re.search(r"\d+(\.\d+)?", raw_dl)
                    diff_val = float(m.group(0)) if m else -1.0

                    res = audit_xml_bytes(zf.read(xn))
                    rec = {
                        "zip": zp.name,
                        "song_id": zp.stem,
                        "title": title,
                        "xml": xn,
                        "difficulty_name": diff_name,
                        "difficulty_level": raw_dl,
                        "difficulty_val": diff_val,
                        **res,
                    }
                    all_charts.append(rec)

                    if res["errors"]:
                        xml_errors.append(rec)
                    if res["warnings"]:
                        xml_warnings.append(rec)
                    if diff_val > 18.0 or (diff_val != -1.0 and diff_val < 1.0):
                        abnormal_diffs.append(rec)
                    if res.get("likely_variable_bpm"):
                        variable_bpm_charts.append(rec)
        except Exception as exc:
            corrupt_zips.append({"zip": zp.name, "reason": str(exc)})

    # 匹配社区 52 首黄金评测集（避免短名误匹配，如 Alb/iL 需精确或高覆盖匹配）
    golden_hits: List[Dict] = []
    for group, title in SELECTED_BENCHMARK_TITLES:
        nt = _norm_title(title)
        if not nt:
            continue
        matched_zip = None
        for n_title, n_stem, zname in song_stems_norm:
            if len(nt) <= 3:
                if nt == n_title or n_stem.startswith(nt):
                    matched_zip = zname
                    break
            else:
                if nt == n_title or nt in n_title or nt in n_stem:
                    matched_zip = zname
                    break
        if matched_zip:
            golden_hits.append({"group": group, "benchmark_title": title, "local_zip": matched_zip})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "summary": {
            "total_zips": len(zips),
            "corrupt_zips": len(corrupt_zips),
            "total_xml_charts": len(all_charts),
            "xml_error_charts": len(xml_errors),
            "xml_warning_charts": len(xml_warnings),
            "abnormal_difficulty_charts": len(abnormal_diffs),
            "likely_variable_bpm_charts": len(variable_bpm_charts),
            "golden_benchmark_hits": len(golden_hits),
        },
        "corrupt_zips": corrupt_zips,
        "xml_errors": xml_errors,
        "abnormal_diffs": abnormal_diffs,
        "variable_bpm_charts": sorted(variable_bpm_charts, key=lambda x: -x["offgrid_ratio"]),
        "xml_warnings_sample": xml_warnings[:30],
    }
    (args.out_dir / "dataset_health_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    exclude = {
        "description": "建议网格采音训练时自动排除或降权的异常谱清单（由 audit_dataset_health.py 自动生成）",
        "corrupt_zips": [c["zip"] for c in corrupt_zips],
        "xml_error_charts": [f"{c['song_id']}__{c['difficulty_name']}" for c in xml_errors],
        "abnormal_difficulty_charts": [
            {"id": f"{c['song_id']}__{c['difficulty_name']}", "level": c["difficulty_level"], "title": c["title"]}
            for c in abnormal_diffs
        ],
        "likely_variable_bpm_charts": [
            {
                "id": f"{c['song_id']}__{c['difficulty_name']}",
                "title": c["title"],
                "bpm": c["bpm"],
                "offgrid_ratio": c["offgrid_ratio"],
                "max_harmonic_r": c["max_harmonic_r"],
            }
            for c in sorted(variable_bpm_charts, key=lambda x: -x["offgrid_ratio"])
        ],
    }
    (args.out_dir / "exclude_charts.json").write_text(
        json.dumps(exclude, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    (args.out_dir / "golden_eval_songs.json").write_text(
        json.dumps({"count": len(golden_hits), "songs": golden_hits}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    s = report["summary"]
    print("\n=== 全库健康体检汇总 ===")
    print(f"  压缩包总数: {s['total_zips']} (损坏: {s['corrupt_zips']})")
    print(f"  明文 XML 总数: {s['total_xml_charts']}")
    print(f"  XML 严重报错: {s['xml_error_charts']} | 结构警告(如断链/孤儿SUB): {s['xml_warning_charts']}")
    print(f"  异常定数(>18或<1): {s['abnormal_difficulty_charts']}")
    print(f"  疑似真变速/大幅偏网格: {s['likely_variable_bpm_charts']} ({s['likely_variable_bpm_charts']/max(s['total_xml_charts'],1)*100:.2f}%)")
    print(f"  命中社区黄金评测集: {s['golden_benchmark_hits']} / {len(SELECTED_BENCHMARK_TITLES)} 首")
    if abnormal_diffs:
        print("\n[异常定数明细]")
        for c in abnormal_diffs:
            print(f"  - {c['title']} [{c['difficulty_name']} Lv.{c['difficulty_level']}] ({c['zip']})")
    if variable_bpm_charts:
        print("\n[Top 15 疑似变速/偏网格谱面]")
        for c in sorted(variable_bpm_charts, key=lambda x: -x["offgrid_ratio"])[:15]:
            print(f"  - {c['title']} [{c['difficulty_name']}] | 偏网格={c['offgrid_ratio']*100:5.1f}% | 谐波集中度={c['max_harmonic_r']:.2f} | BPM={c['bpm']}")


if __name__ == "__main__":
    main()

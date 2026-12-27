"""导出全量 Dynamix 谱面库「反例标注审核表」(.xlsx)，便于发给谱师/群友协作筛选反例。

输出内容：
- Sheet 1「填写说明与汇总」：字段说明、标注方式、各难度与来源统计
- Sheet 2「Lv14-15重点审核」：所有 Lv14+ 高难谱面（按手感痛点分降序，优先给群友审）
- Sheet 3「全量谱面清单」：全部已入库谱面（按定数降序 + 痛点分降序）

特点：
- 自动标注 Homeee 先生的 Lv14~15（及高痛点 H11 ouroboros）为「已剔除（已入反例池）」并红底高亮
- 自动标注变速/异常定数谱为「已剔除（变速/异常定数）」
- 为「是否建议当反例」列内置 Excel/WPS 下拉菜单，方便群友零门槛填写，后续可一键回读进 DPO 反例池
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train_v04_onset import _load_excluded_chart_ids
from src.chart_parser import ChartData, load_chart_from_zip
from src.credits import load_alias_config, resolve_charter_name


def detect_source(zip_path: Path, resolved_charter: str) -> str:
    s = str(zip_path)
    if "私服" in s:
        return "私服Ranked"
    if resolved_charter == "Xenokega":
        return "授权谱师(Xenokega)"
    if "official" in s.lower() or "chart" in s.lower():
        return "官服备份Ranked"
    return "本地Ranked"


def compute_ergonomics(c: ChartData) -> Dict[str, float | int]:
    front = sorted([n for n in c.notes if n.face == "front"], key=lambda n: (n.start_sec, n.center_pos))
    left = sorted([n for n in c.notes if n.face == "left"], key=lambda n: n.start_sec)
    right = sorted([n for n in c.notes if n.face == "right"], key=lambda n: n.start_sec)
    if not c.notes:
        return {"front": 0, "left": 0, "right": 0, "sc": 0, "btr": 0, "fj": 0, "fwj": 0, "sfj": 0, "tw": 0, "rcf": 0, "pain": 0.0}

    dur = max(max(n.end_sec for n in c.notes) - min(n.start_sec for n in c.notes), 10.0)
    gs: List[List] = []
    for n in front:
        if not gs or abs(n.start_sec - gs[-1][0].start_sec) > 0.012:
            gs.append([n])
        else:
            gs[-1].append(n)

    # 1. 1~2 颗孤立散红
    sc = cur = 0
    for n in front:
        if n.note_type == "CHAIN":
            cur += 1
        else:
            if 0 < cur <= 2:
                sc += 1
            cur = 0
    if 0 < cur <= 2:
        sc += 1

    # 2. 蓝顶红 / 急纵连 / 跨屏狂甩手
    btr = fj = fwj = 0
    for a, b in zip(gs, gs[1:]):
        dt = b[0].start_sec - a[0].start_sec
        if dt <= 0.16:
            if any(x.note_type == "NORMAL" and y.note_type == "NORMAL" and abs(x.center_pos - y.center_pos) <= 0.45 for x in a for y in b):
                fj += 1
            if any(x.note_type == "NORMAL" and y.note_type == "CHAIN" and abs(x.center_pos - y.center_pos) <= 0.70 for x in a for y in b):
                btr += 1
        if dt <= 0.13 and len(a) == 1 and len(b) == 1 and abs(b[0].center_pos - a[0].center_pos) >= 2.8:
            fwj += 1

    # 3. 侧面 PAD 剧烈跳位 (<=180ms & |dy|>=2.0)
    sfj = 0
    for s_ns, reg in ((left, c.left_region), (right, c.right_region)):
        if str(reg).upper() == "PAD":
            sfj += sum(1 for x, y in zip(s_ns, s_ns[1:]) if (y.start_sec - x.start_sec) <= 0.18 and abs(y.center_pos - x.center_pos) >= 2.0)

    # 4. 极窄小键 (<0.6) 与 正侧急切 (<=95ms)
    tw = sum(1 for n in front if n.width < 0.6)
    all_e = sorted((n.start_sec, n.face) for n in c.notes)
    rcf = sum(1 for x, y in zip(all_e, all_e[1:]) if x[1] != y[1] and 0.015 <= (y[0] - x[0]) <= 0.095)

    mins = dur / 60.0
    pain = (
        (sc / mins) * 1.2
        + (btr / mins) * 2.5
        + (fj / mins) * 1.5
        + (fwj / mins) * 1.2
        + (sfj / mins) * 1.6
        + (tw / mins) * 0.8
        + (rcf / mins) * 0.6
    )
    return {
        "front": len(front),
        "left": len(left),
        "right": len(right),
        "sc": sc,
        "btr": btr,
        "fj": fj,
        "fwj": fwj,
        "sfj": sfj,
        "tw": tw,
        "rcf": rcf,
        "pain": round(float(pain), 1),
    }


def parse_level_num(lv_str: str) -> float:
    try:
        return float(str(lv_str).replace("+", "").strip())
    except Exception:
        return 0.0


def build_workbook(rows: List[Dict], out_path: Path) -> None:
    wb = Workbook()

    # 样式定义
    font_title = Font(name="Microsoft YaHei", size=14, bold=True, color="FFFFFF")
    font_sec = Font(name="Microsoft YaHei", size=11, bold=True, color="1F3864")
    font_hdr = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
    font_hdr_edit = Font(name="Microsoft YaHei", size=10, bold=True, color="5C3D00")
    font_body = Font(name="Microsoft YaHei", size=10, color="1F2937")
    font_bold = Font(name="Microsoft YaHei", size=10, bold=True, color="1F2937")
    font_red = Font(name="Microsoft YaHei", size=10, bold=True, color="991B1B")
    font_gray = Font(name="Microsoft YaHei", size=10, color="6B7280")

    fill_title = PatternFill("solid", fgColor="1E3A5F")
    fill_hdr = PatternFill("solid", fgColor="2B4C7E")
    fill_hdr_edit = PatternFill("solid", fgColor="FDE68A")
    fill_zebra = PatternFill("solid", fgColor="F8FAFC")
    fill_red = PatternFill("solid", fgColor="FEE2E2")
    fill_orange = PatternFill("solid", fgColor="FFEDD5")
    fill_gray = PatternFill("solid", fgColor="F3F4F6")
    fill_edit = PatternFill("solid", fgColor="FFFBEB")

    thin = Side(border_style="thin", color="D1D5DB")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)

    align_c = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_l = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # ------------------------------------------------------------------
    # Sheet 1: 填写说明与汇总
    # ------------------------------------------------------------------
    ws_info = wb.active
    ws_info.title = "填写说明与汇总"
    ws_info.views.sheetView[0].showGridLines = True

    ws_info.merge_cells("A1:F1")
    ws_info["A1"] = "Dynamix AI 写谱项目｜现存谱面库反例标注审核表"
    ws_info["A1"].font = font_title
    ws_info["A1"].fill = fill_title
    ws_info["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_info.row_dimensions[1].height = 32

    guide_lines = [
        ("一、为什么做这份表（给群友的说明）", ""),
        ("目的", "目前 AI 仅靠正例训练还不太懂「什么配置会导致游玩体验变差」。请熟悉谱面的群友帮忙挑出公认烂手感/不适合 AI 学习的谱面，纳入反例池（DPO 负样本）或剔除。"),
        ("优先看哪页", "请优先看第 2 页「Lv14-15重点审核」（按自动手感痛点分从高到低排好）；第 3 页「全量谱面清单」包含库里全部谱面（含中低难度）。"),
        ("怎么填最省事", "只需填最右侧浅黄色表头的 4 列：①「是否建议当反例」（可直接点单元格下拉选择）；②「烂手感类型」（如：蓝顶红/硬纵连/甩手/侧面乱跳/反手打结/采音怪）；③「具体段落或备注」；④「标注人昵称」。"),
        ("Homeee 谱面说明", "Homeee 先生的 Lv14~15 作品（Helios、新世界、ouroboros 等）已按讨论默认标注为「已剔除（已入反例池）」并红底标出，无需重复挑选；若其中有觉得能留的也可备注。"),
        ("自动指标仅供参考", "表中「综合痛点分」与散红/蓝顶红/急纵连/狂甩手/侧PAD狂跳为程序自动统计，仅辅助定位（部分合法高难配置也会分高），最终以群友真实打谱体感为准！"),
    ]
    r_idx = 3
    for k, v in guide_lines:
        if not v:
            ws_info.merge_cells(start_row=r_idx, start_column=1, end_row=r_idx, end_column=6)
            ws_info.cell(r_idx, 1, k).font = font_sec
            ws_info.row_dimensions[r_idx].height = 24
        else:
            ws_info.cell(r_idx, 1, k).font = font_bold
            ws_info.cell(r_idx, 1).fill = fill_zebra
            ws_info.cell(r_idx, 1).alignment = align_c
            ws_info.merge_cells(start_row=r_idx, start_column=2, end_row=r_idx, end_column=6)
            ws_info.cell(r_idx, 2, v).font = font_body
            ws_info.cell(r_idx, 2).alignment = align_l
            for c_i in range(1, 7):
                ws_info.cell(r_idx, c_i).border = border_cell
            ws_info.row_dimensions[r_idx].height = 34 if len(v) > 55 else 24
        r_idx += 1

    r_idx += 1
    ws_info.merge_cells(start_row=r_idx, start_column=1, end_row=r_idx, end_column=6)
    ws_info.cell(r_idx, 1, "二、当前谱面库统计概览").font = font_sec
    ws_info.row_dimensions[r_idx].height = 24
    r_idx += 1

    status_cnt = Counter(x["status"] for x in rows)
    src_cnt = Counter(x["source"] for x in rows)
    lv14_cnt = sum(1 for x in rows if x["lv"] >= 14)
    summary_rows = [
        ("谱面总数（去重后）", f"{len(rows)} 张"),
        ("其中 Lv14 及以上高难谱", f"{lv14_cnt} 张（详见第 2 页优先审核）"),
        ("当前训练正例", f"{status_cnt['当前训练正例']} 张"),
        ("已剔除（已入反例池）", f"{status_cnt['已剔除（已入反例池）']} 张（社区共识+Homeee真反例）"),
        ("已剔除（特殊机制不适合AI）", f"{status_cnt['已剔除（特殊机制不适合AI）']} 张（仅剔除正例，不作烂手感反例）"),
        ("已剔除（变速/异常定数）", f"{status_cnt['已剔除（变速/异常定数）']} 张"),
        ("来源分布", " ｜ ".join(f"{k}: {v}张" for k, v in src_cnt.most_common())),
    ]
    for k, v in summary_rows:
        ws_info.cell(r_idx, 1, k).font = font_bold
        ws_info.cell(r_idx, 1).fill = fill_zebra
        ws_info.cell(r_idx, 1).alignment = align_c
        ws_info.merge_cells(start_row=r_idx, start_column=2, end_row=r_idx, end_column=6)
        ws_info.cell(r_idx, 2, v).font = font_body
        ws_info.cell(r_idx, 2).alignment = align_l
        for c_i in range(1, 7):
            ws_info.cell(r_idx, c_i).border = border_cell
        ws_info.row_dimensions[r_idx].height = 22
        r_idx += 1

    for col_i, w in enumerate([24, 24, 20, 20, 20, 20], 1):
        ws_info.column_dimensions[get_column_letter(col_i)].width = w

    # ------------------------------------------------------------------
    # Sheet 2 & Sheet 3 共用表格渲染器
    # ------------------------------------------------------------------
    columns = [
        ("序号", 7, False),
        ("当前状态", 21, False),
        ("曲名", 28, False),
        ("谱师", 22, False),
        ("难度", 9, False),
        ("定数", 7, False),
        ("BPM", 8, False),
        ("左右侧板", 13, False),
        ("总键数(正/左/右)", 17, False),
        ("来源", 16, False),
        ("综合痛点分", 11, False),
        ("散红(1-2颗)", 11, False),
        ("蓝顶红", 9, False),
        ("急纵连", 9, False),
        ("狂甩手", 9, False),
        ("侧PAD狂跳", 11, False),
        ("极窄键", 9, False),
        ("是否建议当反例（下拉）", 22, True),
        ("烂手感类型（可简写）", 24, True),
        ("具体段落或备注（选填）", 28, True),
        ("标注人（选填）", 14, True),
        ("内部ID（勿改）", 26, False),
    ]

    def write_table_sheet(sheet_title: str, data_rows: List[Dict]) -> None:
        ws = wb.create_sheet(title=sheet_title)
        ws.freeze_panes = "E2"
        ws.row_dimensions[1].height = 28

        for ci, (cname, cwid, is_edit) in enumerate(columns, 1):
            cell = ws.cell(1, ci, cname)
            cell.font = font_hdr_edit if is_edit else font_hdr
            cell.fill = fill_hdr_edit if is_edit else fill_hdr
            cell.alignment = align_c
            cell.border = border_cell
            ws.column_dimensions[get_column_letter(ci)].width = cwid

        for ri, row in enumerate(data_rows, 2):
            ws.row_dimensions[ri].height = 21
            vals = [
                ri - 1,
                row["status"],
                row["title"],
                row["charter"],
                row["diff"],
                row["lv_display"],
                round(row["bpm"], 1),
                row["regs"],
                f"{row['notes']} ({row['front']}/{row['left']}/{row['right']})",
                row["source"],
                row["pain"],
                row["sc"],
                row["btr"],
                row["fj"],
                row["fwj"],
                row["sfj"],
                row["tw"],
                row["default_vote"],
                row["default_reason"],
                row["default_note"],
                "",
                row["chart_key"],
            ]
            is_homeee_excl = (row["status"] == "已剔除（已入反例池）")
            is_partial_excl = (row["status"] == "已剔除（特殊机制不适合AI）")
            is_dirty_excl = (row["status"] == "已剔除（变速/异常定数）")
            is_high_pain = (not is_homeee_excl and not is_partial_excl and not is_dirty_excl and row["lv"] >= 14 and row["pain"] >= 175.0)

            for ci, val in enumerate(vals, 1):
                cell = ws.cell(ri, ci, val)
                cell.border = border_cell
                is_edit_col = columns[ci - 1][2]

                if ci in (3, 4, 19, 20, 22):
                    cell.alignment = align_l
                else:
                    cell.alignment = align_c

                if is_homeee_excl:
                    cell.fill = fill_red
                    cell.font = font_red if ci in (2, 3, 4, 18) else font_body
                elif is_partial_excl:
                    cell.fill = fill_orange
                    cell.font = font_bold if ci in (2, 3, 4, 18) else font_body
                elif is_dirty_excl:
                    cell.fill = fill_gray
                    cell.font = font_gray
                elif is_edit_col:
                    cell.fill = fill_edit
                    cell.font = font_body
                elif is_high_pain and ci == 11:
                    cell.fill = fill_orange
                    cell.font = font_red
                elif ri % 2 == 1:
                    cell.fill = fill_zebra
                    cell.font = font_body
                else:
                    cell.font = font_body

        # 开启自动筛选
        last_col = get_column_letter(len(columns))
        ws.auto_filter.ref = f"A1:{last_col}{len(data_rows) + 1}"

        # 为第 18 列（是否建议当反例）添加 Excel/WPS 下拉菜单
        dv = DataValidation(
            type="list",
            formula1='"保留正例,整张当反例,仅部分段落当反例,整活/变速建议剔除"',
            allow_blank=True,
        )
        dv.promptTitle = "反例审核选项"
        dv.prompt = "请从下拉菜单选择该谱面的处理建议"
        ws.add_data_validation(dv)
        if data_rows:
            dv.add(f"R2:R{len(data_rows) + 1}")

    lv14_rows = sorted([r for r in rows if r["lv"] >= 14], key=lambda x: (-x["pain"], -x["lv"], x["title"]))
    all_sorted = sorted(rows, key=lambda x: (-x["lv"], -x["pain"], x["title"]))

    write_table_sheet("Lv14-15重点审核", lv14_rows)
    write_table_sheet("全量谱面清单", all_sorted)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def main() -> None:
    alias_cfg = load_alias_config()
    excluded_dirty = _load_excluded_chart_ids(include_dpo_negatives=False)

    dpo_neg_map: Dict[str, Dict] = {}
    dpo_unsuit_map: Dict[str, Dict] = {}
    dpo_p = ROOT_DIR / "configs" / "dpo_negative_charts.json"
    if dpo_p.exists():
        dpo_data = json.loads(dpo_p.read_text(encoding="utf-8"))
        for item in dpo_data.get("dpo_negative_charts", []):
            dpo_neg_map[str(item["id"])] = item
        for item in dpo_data.get("exclude_unsuitable_charts", []):
            dpo_unsuit_map[str(item["id"])] = item

    rows: List[Dict] = []
    seen_keys = set()

    # 扫描 data/raw 下全部谱面包（优先私服与官服目录，按 chart_key 去重）
    all_zips = sorted((ROOT_DIR / "data" / "raw").rglob("*.zip"))
    for zp in all_zips:
        try:
            charts, _ = load_chart_from_zip(zp)
        except Exception:
            continue
        for c in charts:
            chart_key = f"{c.song_id}__{c.difficulty_name}"
            if chart_key in seen_keys:
                continue
            seen_keys.add(chart_key)

            ch_name = resolve_charter_name(c.charter, c.song_id, alias_cfg) or c.charter or "Unknown"
            lv = parse_level_num(c.difficulty_level)
            erg = compute_ergonomics(c)

            if chart_key in excluded_dirty:
                status = "已剔除（变速/异常定数）"
                def_vote = "整活/变速建议剔除"
                def_reason = "变速/定数异常"
                def_note = "程序健康排雷已自动剔除"
            elif chart_key in dpo_neg_map:
                info = dpo_neg_map[chart_key]
                status = "已剔除（已入反例池）"
                def_vote = "整张当反例"
                def_reason = str(info.get("reason", "社区公认烂手感"))
                def_note = f"社区审核入反例池（提名：{info.get('by', '社区共识')}）"
            elif chart_key in dpo_unsuit_map:
                info = dpo_unsuit_map[chart_key]
                status = "已剔除（特殊机制不适合AI）"
                def_vote = "整活/变速建议剔除"
                def_reason = str(info.get("reason", "特殊机制/不适合AI学"))
                def_note = f"仅踢出正例、不作烂手感反例（提名：{info.get('by', '社区共识')}）"
            else:
                status = "当前训练正例"
                def_vote = ""
                def_reason = ""
                def_note = ""

            rows.append(
                {
                    "chart_key": chart_key,
                    "title": c.title,
                    "charter": ch_name,
                    "diff": c.difficulty_name,
                    "lv": lv,
                    "lv_display": str(c.difficulty_level),
                    "bpm": c.bpm,
                    "regs": f"{c.left_region}/{c.right_region}",
                    "notes": len(c.notes),
                    "source": detect_source(zp, ch_name),
                    "status": status,
                    "default_vote": def_vote,
                    "default_reason": def_reason,
                    "default_note": def_note,
                    **erg,
                }
            )

    out_xlsx = ROOT_DIR / "outputs" / "Dynamix谱面库_反例标注审核表.xlsx"
    build_workbook(rows, out_xlsx)

    cnt_st = Counter(r["status"] for r in rows)
    print(f"Exported Excel: {out_xlsx} ({out_xlsx.stat().st_size / 1024:.1f} KB)")
    print(f"Total charts: {len(rows)} | Lv14+: {sum(1 for r in rows if r['lv'] >= 14)}")
    print("Status breakdown:", dict(cnt_st))
    print("Homeee pre-excluded charts:")
    for r in rows:
        if r["status"] == "已剔除（已入反例池）":
            print(f"  - {r['title']} ({r['charter']}, {r['diff']} Lv{r['lv_display']}, Pain={r['pain']}, {r['default_reason']})")


if __name__ == "__main__":
    main()

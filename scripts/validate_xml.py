"""Dynamix 生成谱面 XML 语义与几何手感质检器（零额外依赖）。

融合 Dyffusion 的结构校验与 v14/v20 几何交互质检规则：
1. XML 语义检查：HOLD/SUB 完整配对、同面 m_id 唯一、坐标宽度合法、时间单调有效；
2. 几何手感体检：
   - 同刻同面音符区间重叠率：max(p1, p2) < min(p1+w1, p2+w2)
   - 500ms 内同面同类 Tap→Tap / Hold→Hold 空间重叠率（排除合法的 Chain→Chain 连滑）
   - 蓝包红三明治（Chain → Tap → Chain 夹心）次数
   - 同位重复率（对照精选好谱中位数 ~8%）
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, List


FACE_MAP = {
    "front": "m_notes",
    "left": "m_notesLeft",
    "right": "m_notesRight",
}


def _interval_overlap(p1: float, w1: float, p2: float, w2: float) -> bool:
    return max(p1, p2) < min(p1 + w1, p2 + w2) - 1e-5


def validate_xml_file(xml_path: Path) -> Dict:
    errors: List[str] = []
    warnings: List[str] = []
    try:
        root = ET.fromstring(xml_path.read_bytes())
    except Exception as exc:
        return {"path": str(xml_path), "ok": False, "errors": [f"xml_parse_error:{exc}"], "warnings": [], "metrics": {}}

    bpm_bar = float(root.findtext("m_barPerMin", "30.0"))
    sec_per_bar = 60.0 / max(bpm_bar, 1e-4)

    face_events: Dict[str, List[Dict]] = {"front": [], "left": [], "right": []}
    total_holds = total_subs = 0

    for face, tag in FACE_MAP.items():
        parent = root.find(tag)
        if parent is None:
            continue
        inner = parent.find("m_notes")
        container = inner if inner is not None else parent
        assets = list(container.findall("CMapNoteAsset"))

        id_cnt = Counter()
        subs: Dict[int, float] = {}
        ref_subs = set()

        for a in assets:
            nid = int(a.findtext("m_id", "-1"))
            ntype = (a.findtext("m_type", "") or "").strip().upper()
            mtime = float(a.findtext("m_time", "nan"))
            mpos = float(a.findtext("m_position", "nan"))
            mwid = float(a.findtext("m_width", "nan"))
            sub_id = int(a.findtext("m_subId", "-1"))
            id_cnt[nid] += 1
            if math.isnan(mtime) or math.isnan(mpos) or math.isnan(mwid):
                errors.append(f"{face}:nan_field:id={nid}")
                continue
            if mwid <= 0:
                errors.append(f"{face}:non_positive_width:id={nid}")
            if ntype == "SUB":
                subs[nid] = mtime
                total_subs += 1
            else:
                if ntype == "HOLD":
                    total_holds += 1
                    ref_subs.add(sub_id)
                face_events[face].append(
                    {"id": nid, "type": ntype, "bar": mtime, "sec": mtime * sec_per_bar, "pos": mpos, "wid": mwid, "sub_id": sub_id}
                )

        if any(c > 1 for c in id_cnt.values()):
            errors.append(f"{face}:duplicate_note_id")
        for ev in face_events[face]:
            if ev["type"] == "HOLD":
                if ev["sub_id"] not in subs:
                    errors.append(f"{face}:broken_hold_sub:id={ev['id']}")
                else:
                    ev["end_sec"] = subs[ev["sub_id"]] * sec_per_bar
                    if subs[ev["sub_id"]] <= ev["bar"] + 1e-5:
                        warnings.append(f"{face}:zero_or_neg_hold:id={ev['id']}")
            else:
                ev["end_sec"] = ev["sec"]
        orphan = set(subs.keys()) - ref_subs
        if orphan:
            errors.append(f"{face}:orphan_sub:{len(orphan)}")

    if total_holds != total_subs:
        errors.append(f"global_hold_sub_mismatch:{total_holds}!={total_subs}")

    # 几何手感质检（以正面为主，同时统计三面总重叠、黄条体碰撞与超高速同位微纵连）
    same_time_pairs = same_time_overlaps = 0
    bullet_pairs = bullet_overlaps = 0
    sandwiches = 0
    hold_body_overlaps = 0
    ultra_fast_jacks = 0
    sub50ms_blue_taps = 0
    exact_repeats = total_trans = 0

    for face, evs in face_events.items():
        evs.sort(key=lambda e: (e["sec"], e["pos"]))
        n = len(evs)
        holds_f = [e for e in evs if e["type"] == "HOLD" and e.get("end_sec", e["sec"]) > e["sec"] + 0.01]
        for h in holds_f:
            for o in evs:
                if o["id"] == h["id"]:
                    continue
                if h["sec"] - 0.015 <= o["sec"] <= h["end_sec"] + 0.040:
                    if _interval_overlap(h["pos"], h["wid"], o["pos"], o["wid"]):
                        hold_body_overlaps += 1
        for i in range(n):
            a = evs[i]
            # 1. 同刻重叠检查（<=10ms）
            j = i + 1
            while j < n and (evs[j]["sec"] - a["sec"]) <= 0.010:
                b = evs[j]
                same_time_pairs += 1
                if _interval_overlap(a["pos"], a["wid"], b["pos"], b["wid"]):
                    same_time_overlaps += 1
                j += 1
            # 2. 500ms 内同类 Tap→Tap / Hold→Hold 子弹重叠检查（Chain→Chain 合法不罚）
            if a["type"] in ("NORMAL", "HOLD"):
                k = i + 1
                counted_bullet = False
                while k < n and (evs[k]["sec"] - a["sec"]) <= 0.500:
                    b = evs[k]
                    dt_ab = b["sec"] - a["sec"]
                    if dt_ab > 0.015 and b["type"] == a["type"]:
                        if not counted_bullet:
                            bullet_pairs += 1
                            if _interval_overlap(a["pos"], a["wid"], b["pos"], b["wid"]):
                                bullet_overlaps += 1
                            counted_bullet = True
                        if a["type"] == "NORMAL" and dt_ab < 0.052:
                            sub50ms_blue_taps += 1
                        if a["type"] == "NORMAL" and dt_ab < 0.100 and abs(a["pos"] - b["pos"]) < 0.35:
                            ultra_fast_jacks += 1
                            break
                        if counted_bullet and dt_ab >= 0.100:
                            break
                    k += 1
            # 3. 相邻同位重复与「蓝包红三明治 (CHAIN -> NORMAL -> CHAIN)」
            if i + 1 < n and (evs[i + 1]["sec"] - a["sec"]) > 0.015:
                total_trans += 1
                if abs(evs[i + 1]["pos"] - a["pos"]) < 0.05:
                    exact_repeats += 1
            if i + 2 < n:
                b, c = evs[i + 1], evs[i + 2]
                if a["type"] == "CHAIN" and b["type"] == "NORMAL" and c["type"] == "CHAIN":
                    if (c["sec"] - a["sec"]) <= 0.35 and _interval_overlap(a["pos"], a["wid"], b["pos"], b["wid"]):
                        sandwiches += 1

    # 三面全局并发手指数审计（检验是否满足双指绝对有解 <= 2）
    all_ev = [e for evs in face_events.values() for e in evs]
    all_ev.sort(key=lambda e: e["sec"])
    max_fingers = 0
    over_two_moments = 0
    i_ev = 0
    while i_ev < len(all_ev):
        t0 = all_ev[i_ev]["sec"]
        j_ev = i_ev
        while j_ev < len(all_ev) and (all_ev[j_ev]["sec"] - t0) <= 0.015:
            j_ev += 1
        sim_notes = j_ev - i_ev
        # 统计此前已开始且此刻仍在按住的三面 HOLD 数
        active_h = sum(
            1 for prev in all_ev[:i_ev]
            if prev["type"] == "HOLD" and prev.get("end_sec", prev["sec"]) > t0 + 0.020
        )
        req = sim_notes + active_h
        if req > max_fingers:
            max_fingers = req
        if req > 2:
            over_two_moments += 1
        i_ev = j_ev

    metrics = {
        "total_notes": sum(len(v) for v in face_events.values()),
        "front_notes": len(face_events["front"]),
        "side_notes": len(face_events["left"]) + len(face_events["right"]),
        "max_concurrent_fingers": max_fingers,
        "over_two_finger_moments": over_two_moments,
        "same_time_overlap_pct": round(same_time_overlaps / max(same_time_pairs, 1) * 100.0, 2),
        "hold_body_overlaps": hold_body_overlaps,
        "ultra_fast_jacks": ultra_fast_jacks,
        "sub50ms_blue_taps": sub50ms_blue_taps,
        "bullet_500ms_overlap_pct": round(bullet_overlaps / max(bullet_pairs, 1) * 100.0, 2),
        "exact_pos_repeat_pct": round(exact_repeats / max(total_trans, 1) * 100.0, 2),
        "chain_tap_chain_sandwiches": sandwiches,
    }
    return {
        "path": str(xml_path),
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="校验 Dynamix 生成 XML 的语义完整性与几何手感指标")
    parser.add_argument("xmls", nargs="+", type=Path)
    args = parser.parse_args()

    all_ok = True
    for p in args.xmls:
        res = validate_xml_file(p)
        all_ok = all_ok and res["ok"]
        m = res["metrics"]
        status = "PASS" if res["ok"] else "FAIL"
        print(
            f"[{status}] {p.name} | 音符={m.get('total_notes',0)} | 最大并发指={m.get('max_concurrent_fingers',0)}(超双指{m.get('over_two_finger_moments',0)}次) | "
            f"同刻重叠={m.get('same_time_overlap_pct',0):.1f}% | 黄条体碰撞={m.get('hold_body_overlaps',0)} | 超高速蓝(<52ms)={m.get('sub50ms_blue_taps',0)} | 微纵连(<100ms)={m.get('ultra_fast_jacks',0)} | "
            f"同位重复={m.get('exact_pos_repeat_pct',0):.1f}% | 蓝包红三明治={m.get('chain_tap_chain_sandwiches',0)}"
        )
        if res["errors"]:
            print("  错误:", res["errors"])
        if res["warnings"]:
            print("  警告:", res["warnings"][:5])
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

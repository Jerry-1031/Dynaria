"""Dynamix 谱面统一解析器。

支持从 .zip 谱面压缩包或单独的 .xml (CMap) 文件解析为标准内部数据结构：
- 坐标统一转换为中心坐标 (center_pos = m_position + m_width / 2)
- 宽度统一保留原生宽度 (width) 并计算正面等效视觉宽度 (visual_width)
- HOLD 与 SUB 自动配对，输出 start_bar / end_bar 与 start_sec / end_sec
"""

from __future__ import annotations

import json
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


FACE_TAGS = {
    "front": "m_notes",
    "left": "m_notesLeft",
    "right": "m_notesRight",
}


@dataclass
class NoteEvent:
    note_id: int
    face: str               # front | left | right
    note_type: str          # NORMAL | CHAIN | HOLD
    start_bar: float        # 小节坐标（如 4.25）
    end_bar: float          # 非 HOLD 时等于 start_bar
    start_sec: float        # 绝对音频时间（秒）
    end_sec: float          # 非 HOLD 时等于 start_sec
    center_pos: float       # 中心位置（与 DyNode 一致）
    width: float            # 该面原生宽度
    visual_width: float     # 正面等效视觉宽度（侧面 width / 2）


@dataclass
class ChartData:
    song_id: str
    title: str
    composer: str
    charter: str
    difficulty_name: str
    difficulty_level: str
    is_ranked: bool
    bar_per_min: float
    bpm: float
    time_offset: float
    left_region: str
    right_region: str
    notes: List[NoteEvent] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def bar_to_sec(bar: float, bar_per_min: float, time_offset: float) -> float:
    """将 Dynamix CMap 的小节坐标转换为音频绝对时间（秒）。

    Dynamix 官方与 DyNode 规范：m_timeOffset 单位为小节，audio_sec = (m_time - m_timeOffset) * (60 / m_barPerMin)。
    """
    return (bar - time_offset) * (60.0 / bar_per_min)


def parse_cmap_xml(
    xml_bytes: bytes,
    song_id: str,
    info: Optional[Dict] = None,
    difficulty_name: str = "UNKNOWN",
) -> ChartData:
    """解析 Dynamix CMap XML 字节流。"""
    root = ET.fromstring(xml_bytes)

    def _text(tag: str, default: str = "") -> str:
        el = root.find(tag)
        return el.text.strip() if (el is not None and el.text is not None) else default

    bar_per_min = float(_text("m_barPerMin", "30.0"))
    time_offset = float(_text("m_timeOffset", "0.0"))
    left_region = _text("m_leftRegion", "PAD").upper()
    right_region = _text("m_rightRegion", "PAD").upper()
    title = (info or {}).get("musicName") or _text("m_path", song_id)
    composer = (info or {}).get("musicComposer", "")
    charter = (info or {}).get("noterName", "")
    is_ranked = bool((info or {}).get("isRanked", False))

    diff_map = (info or {}).get("difficulties", {})
    diff_level = str(diff_map.get(difficulty_name, ""))

    all_notes: List[NoteEvent] = []

    for face, parent_tag in FACE_TAGS.items():
        parent = root.find(parent_tag)
        if parent is None:
            continue
        inner = parent.find("m_notes")
        container = inner if inner is not None else parent

        raw_assets: Dict[int, Dict] = {}
        for asset in container.findall("CMapNoteAsset"):
            nid = int(asset.findtext("m_id", "-1"))
            ntype = (asset.findtext("m_type", "NORMAL") or "NORMAL").strip().upper()
            mtime = float(asset.findtext("m_time", "0"))
            mpos = float(asset.findtext("m_position", "0"))
            mwidth = float(asset.findtext("m_width", "1"))
            sub_id = int(asset.findtext("m_subId", "-1"))
            raw_assets[nid] = {
                "id": nid,
                "type": ntype,
                "time": mtime,
                "pos": mpos,
                "width": mwidth,
                "sub_id": sub_id,
            }

        for nid, item in raw_assets.items():
            ntype = item["type"]
            if ntype == "SUB":
                # SUB 作为 HOLD 尾键，已在处理 HOLD 时合并
                continue

            start_bar = item["time"]
            end_bar = start_bar
            if ntype == "HOLD":
                sub = raw_assets.get(item["sub_id"])
                if sub is not None:
                    end_bar = max(start_bar, sub["time"])

            width = item["width"]
            # XML 中 m_position 为左边缘，转为中心坐标
            center_pos = item["pos"] + width / 2.0
            visual_width = width if face == "front" else width / 2.0

            all_notes.append(
                NoteEvent(
                    note_id=nid,
                    face=face,
                    note_type=ntype,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    start_sec=bar_to_sec(start_bar, bar_per_min, time_offset),
                    end_sec=bar_to_sec(end_bar, bar_per_min, time_offset),
                    center_pos=round(center_pos, 4),
                    width=round(width, 4),
                    visual_width=round(visual_width, 4),
                )
            )

    all_notes.sort(key=lambda n: (n.start_bar, n.face, n.center_pos))

    return ChartData(
        song_id=song_id,
        title=title,
        composer=composer,
        charter=charter,
        difficulty_name=difficulty_name,
        difficulty_level=diff_level,
        is_ranked=is_ranked,
        bar_per_min=bar_per_min,
        bpm=round(bar_per_min * 4.0, 4),
        time_offset=time_offset,
        left_region=left_region,
        right_region=right_region,
        notes=all_notes,
    )


def load_chart_from_zip(zip_path: Path) -> Tuple[List[ChartData], Optional[str]]:
    """从谱面 zip 压缩包加载全部 XML 谱面，并返回音频文件名。"""
    charts: List[ChartData] = []
    audio_member: Optional[str] = None

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        info: Dict = {}
        if "info.json" in names:
            info = json.loads(zf.read("info.json").decode("utf-8", errors="replace"))

        audio_member = info.get("musicFile")
        if not audio_member or audio_member not in names:
            for n in names:
                if n.lower().endswith((".mp3", ".ogg", ".wav", ".flac")) and "preview" not in n.lower():
                    audio_member = n
                    break

        xml_members = [n for n in names if n.lower().endswith(".xml")]
        for xm in xml_members:
            diff_name = Path(xm).stem.upper()
            chart = parse_cmap_xml(
                xml_bytes=zf.read(xm),
                song_id=zip_path.stem,
                info=info,
                difficulty_name=diff_name,
            )
            charts.append(chart)

    return charts, audio_member

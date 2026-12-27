"""使用 DynaChartView.exe 渲染并拼接「原作者真实谱面 vs AI生成谱面」对比图。"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
RENDERER = ROOT_DIR / "tools" / "DynaChartView.exe"


def clip_xml_bytes(xml_bytes: bytes, start_bar: float, end_bar: float) -> bytes:
    """裁切 CMap XML 到 [start_bar, end_bar] 并平移到 0 起点，方便 DynaChartView 渲染局部特写。"""
    root = ET.fromstring(xml_bytes)
    span = end_bar - start_bar

    for parent_tag in ("m_notes", "m_notesLeft", "m_notesRight"):
        parent = root.find(parent_tag)
        if parent is None:
            continue
        inner = parent.find("m_notes")
        if inner is None:
            continue

        assets = list(inner.findall("CMapNoteAsset"))
        subs = {}
        for a in assets:
            if (a.findtext("m_type") or "").strip().upper() == "SUB":
                subs[a.findtext("m_id")] = a

        kept = []
        for a in assets:
            ntype = (a.findtext("m_type") or "").strip().upper()
            if ntype == "SUB":
                continue
            head = float(a.findtext("m_time", "0")) - start_bar
            sub = subs.get(a.findtext("m_subId")) if ntype == "HOLD" else None
            tail = (float(sub.findtext("m_time", "0")) - start_bar) if sub is not None else head
            if head >= span or tail < 0:
                continue
            a.find("m_time").text = f"{max(0.0, head):.6f}"
            kept.append(a)
            if sub is not None:
                sub.find("m_time").text = f"{min(span, tail):.6f}"
                kept.append(sub)

        for a in assets:
            inner.remove(a)
        for a in kept:
            inner.append(a)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def render_single(
    xml_bytes: bytes,
    out_png: Path,
    start_bar: Optional[float] = None,
    end_bar: Optional[float] = None,
    scale: float = 0.25,
    speed: float = 0.45,
    page_limit: int = 16,
) -> Path:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        xml_path = td_path / "chart.xml"
        if start_bar is not None and end_bar is not None:
            xml_bytes = clip_xml_bytes(xml_bytes, start_bar, end_bar)
            page_limit = int(end_bar - start_bar) + 1
        xml_path.write_bytes(xml_bytes)

        cmd = [
            str(RENDERER),
            str(xml_path),
            str(out_png),
            "--scale", str(scale),
            "--speed", str(speed),
            "--page-limit", str(page_limit),
            "--bar-span", "1",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", check=False)
        if res.returncode != 0 or not out_png.exists():
            raise RuntimeError(f"DynaChartView 渲染失败: {res.stderr or res.stdout}")
    return out_png


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def compose_side_by_side(
    left_png: Path,
    right_png: Path,
    out_png: Path,
    left_title: str,
    right_title: str,
) -> None:
    im_l = Image.open(left_png).convert("RGB")
    im_r = Image.open(right_png).convert("RGB")

    # 统一高度便于并排对比
    target_h = max(im_l.height, im_r.height)
    header_h = 56
    gap = 24
    pad = 20

    total_w = pad * 2 + im_l.width + gap + im_r.width
    total_h = pad * 2 + header_h + target_h

    canvas = Image.new("RGB", (total_w, total_h), color=(18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = load_font(26)

    # 贴图（底部对齐，因为下落式谱面从下往上读）
    x_l = pad
    x_r = pad + im_l.width + gap
    y_l = pad + header_h + (target_h - im_l.height)
    y_r = pad + header_h + (target_h - im_r.height)

    canvas.paste(im_l, (x_l, y_l))
    canvas.paste(im_r, (x_r, y_r))

    draw.text((x_l + 8, pad + 12), left_title, fill=(130, 230, 170), font=font)
    draw.text((x_r + 8, pad + 12), right_title, fill=(120, 195, 255), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def read_xml_source(path: Path) -> bytes:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            xmls = [n for n in zf.namelist() if n.lower().endswith(".xml")]
            return zf.read(xmls[0])
    return path.read_bytes()


def main() -> None:
    parser = argparse.ArgumentParser(description="渲染原作者谱面与AI生成谱面并排对比图")
    parser.add_argument("--real", type=Path, required=True, help="原作者谱面 (.xml 或 .zip)")
    parser.add_argument("--gen", type=Path, required=True, help="AI生成谱面 (.xml)")
    parser.add_argument("--out", type=Path, required=True, help="输出对比图 (.png)")
    parser.add_argument("--start-bar", type=float, default=None, help="局部特写起始小节")
    parser.add_argument("--end-bar", type=float, default=None, help="局部特写结束小节")
    parser.add_argument("--title-real", type=str, default="原作者真实谱面")
    parser.add_argument("--title-gen", type=str, default="AI V0.1 盲测生成")
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--speed", type=float, default=0.45)
    args = parser.parse_args()

    real_bytes = read_xml_source(args.real)
    gen_bytes = read_xml_source(args.gen)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        p_l = render_single(real_bytes, td_path / "real.png", args.start_bar, args.end_bar, args.scale, args.speed)
        p_r = render_single(gen_bytes, td_path / "gen.png", args.start_bar, args.end_bar, args.scale, args.speed)
        compose_side_by_side(p_l, p_r, args.out, args.title_real, args.title_gen)

    print(f"[渲染完成] {args.out}")


if __name__ == "__main__":
    main()

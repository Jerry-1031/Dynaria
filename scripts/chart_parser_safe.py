"""辅助安全解析 zip 中的首张 XML BPM，供 WebUI 上传时自动填充。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Optional


def try_read_zip_bpm(zip_path: Path) -> Optional[float]:
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            xmls = [n for n in zf.namelist() if n.lower().endswith(".xml")]
            if not xmls:
                return None
            root = ET.fromstring(zf.read(xmls[0]))
            bpm_el = root.find("m_barPerMin")
            if bpm_el is not None and bpm_el.text:
                val = float(bpm_el.text.strip()) * 4.0
                if 20.0 <= val <= 999.0:
                    return round(val, 2)
    except Exception:
        return None
    return None

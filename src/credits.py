"""谱师圈名规范化与署名元数据管理。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT_DIR / "configs" / "charter_aliases.json"


def load_alias_config(config_path: Path = DEFAULT_CONFIG) -> Dict:
    if not config_path.exists():
        return {"aliases": {}, "song_id_overrides": {}}
    return json.loads(config_path.read_text(encoding="utf-8"))


def resolve_charter_name(raw_charter: str, song_id: str, config: Dict) -> str:
    """将谱师马甲名或首批授权 song_id 规范化为正式圈名。"""
    overrides: Dict[str, str] = config.get("song_id_overrides", {})
    if song_id in overrides:
        return overrides[song_id]

    cleaned = (raw_charter or "").strip()
    if not cleaned:
        return ""

    aliases: Dict[str, str] = config.get("aliases", {})
    return aliases.get(cleaned, cleaned)


def collect_credits(charter_names: List[str]) -> List[str]:
    seen: Set[str] = set()
    ordered: List[str] = []
    for name in charter_names:
        n = (name or "").strip()
        if n and n != "DEFAULT" and n not in seen:
            seen.add(n)
            ordered.append(n)
    return ordered

"""Load authoritative local game data (enums.lua and packed XML resources)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .paths import DEFAULT_CACHE_DIR, DEFAULT_GAME_DIR, EXPECTED_SOURCE_COUNTS

ENUMS_REL_PATH = Path("resources/scripts/enums.lua")
REQUIRED_XML_REL_PATHS = (
    Path("resources-dlc3/items.xml"),
    Path("resources-dlc3/players.xml"),
    Path("resources-dlc3/pocketitems.xml"),
    Path("resources-dlc3/challenges.xml"),
    Path("resources-dlc3/entities2.xml"),
)
EXTRACTOR_REL_PATH = Path("tools/ResourceExtractor/Linux/resource_extractor")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_enums_lua(path: Path) -> Dict[str, Dict[str, int]]:
    """Parse simple numeric enum blocks from enums.lua."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    enums: Dict[str, Dict[str, int]] = {}
    current: Optional[str] = None
    for line in text.splitlines():
        if current is None:
            m = re.match(r"^([A-Za-z_]\w*)\s*=\s*\{\s*(?:--.*)?$", line)
            if m:
                current = m.group(1)
                enums.setdefault(current, {})
            continue
        if re.match(r"^\}", line):
            current = None
            continue
        m = re.match(r"^\s*([A-Z][A-Za-z0-9_]*)\s*=\s*([^,]+?)\s*,?\s*(?:--.*)?$", line)
        if not m:
            continue
        name, raw = m.group(1), m.group(2).strip()
        try:
            value = int(raw, 0)
        except ValueError:
            # Bit-expression values in unrelated enums are not needed here.
            continue
        enums[current][name] = value
    return enums


def ensure_xml_sources(game_dir: Path, cache_dir: Path) -> None:
    """Extract required XML files once via the bundled ResourceExtractor."""
    game_dir = Path(game_dir)
    cache_dir = Path(cache_dir)
    missing = [rel for rel in REQUIRED_XML_REL_PATHS if not (cache_dir / rel).exists()]
    if not missing:
        return
    extractor = game_dir / EXTRACTOR_REL_PATH
    if not extractor.exists():
        raise FileNotFoundError(
            f"缺少 ResourceExtractor: {extractor}；无法从本地游戏资源包提取 {missing}"
        )
    if not os.access(extractor, os.X_OK):
        os.chmod(extractor, 0o755)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="iv_catalog_extract_", dir=str(cache_dir.parent)))
    try:
        subprocess.run(
            [str(extractor), str(game_dir), str(tmp_dir)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            cwd=str(tmp_dir),
            timeout=180,
        )
        for rel in missing:
            src = tmp_dir / rel
            if not src.exists():
                raise FileNotFoundError(f"ResourceExtractor 未产出: {rel}")
            dst = cache_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _enum_name_by_value(enum_entries: Dict[str, int]) -> Dict[int, str]:
    result: Dict[int, str] = {}
    for name, value in enum_entries.items():
        result.setdefault(value, name)
    return result


def _parse_items_xml(path: Path, enums: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    root = ET.parse(path).getroot()
    collectible_names = _enum_name_by_value(enums.get("CollectibleType", {}))
    trinket_names = _enum_name_by_value(enums.get("TrinketType", {}))

    collectibles_valid: List[Dict[str, Any]] = []
    collectibles_hidden: List[Dict[str, Any]] = []
    trinkets: List[Dict[str, Any]] = []

    for node in root:
        attrs = dict(node.attrib)
        if node.tag in ("passive", "active", "familiar"):
            item_id = int(attrs["id"])
            entry: Dict[str, Any] = {
                "id": item_id,
                "item_kind": node.tag,
                "enum": collectible_names.get(item_id),
                "name_key": attrs.get("name"),
                "gfx": attrs.get("gfx"),
                "achievement": attrs.get("achievement"),
                "hidden": attrs.get("hidden") == "true",
            }
            if node.tag == "active":
                entry["max_charges"] = (
                    int(attrs["maxcharges"]) if attrs.get("maxcharges") is not None else None
                )
                entry["charge_type"] = attrs.get("chargetype", "normal")
                entry["cooldown"] = (
                    int(attrs["cooldown"]) if attrs.get("cooldown") is not None else None
                )
            if entry["hidden"]:
                collectibles_hidden.append(entry)
            else:
                collectibles_valid.append(entry)
        elif node.tag == "trinket":
            trinket_id = int(attrs["id"])
            trinkets.append({
                "id": trinket_id,
                "enum": trinket_names.get(trinket_id),
                "name_key": attrs.get("name"),
                "gfx": attrs.get("gfx"),
                "achievement": attrs.get("achievement"),
            })
    collectibles_valid.sort(key=lambda x: x["id"])
    collectibles_hidden.sort(key=lambda x: x["id"])
    trinkets.sort(key=lambda x: x["id"])
    return {
        "collectibles_valid": collectibles_valid,
        "collectibles_hidden": collectibles_hidden,
        "trinkets": trinkets,
    }


def _parse_pocketitems_xml(
    path: Path, enums: Dict[str, Dict[str, int]]
) -> Dict[str, Any]:
    root = ET.parse(path).getroot()
    card_names = _enum_name_by_value(enums.get("Card", {}))
    cards: List[Dict[str, Any]] = []
    runes: List[Dict[str, Any]] = []
    pill_effects: List[Dict[str, Any]] = []
    for node in root:
        attrs = dict(node.attrib)
        if node.tag in ("card", "rune") and "id" in attrs:
            item_id = int(attrs["id"])
            if item_id == 0:
                continue
            kind = attrs.get("type")
            category = "rune" if kind == "rune" else "card"
            entry = {
                "id": item_id,
                "category": category,
                "pocket_kind": kind,
                "enum": card_names.get(item_id),
                "name_key": attrs.get("name"),
                "achievement": attrs.get("achievement"),
            }
            (runes if category == "rune" else cards).append(entry)
        elif node.tag == "pilleffect" and "id" in attrs:
            pill_effects.append({
                "id": int(attrs["id"]),
                "enum": next(
                    (
                        name
                        for name, value in enums.get("PillEffect", {}).items()
                        if value == int(attrs["id"]) and not name.startswith("NUM_")
                    ),
                    None,
                ),
                "name_key": attrs.get("name"),
            })
    cards.sort(key=lambda x: x["id"])
    runes.sort(key=lambda x: x["id"])
    pill_effects.sort(key=lambda x: x["id"])
    return {"cards": cards, "runes": runes, "pill_effects": pill_effects}


def _parse_players_xml(path: Path) -> List[Dict[str, Any]]:
    root = ET.parse(path).getroot()
    players = []
    for node in root:
        if node.tag != "player":
            continue
        attrs = dict(node.attrib)
        players.append({
            "id": int(attrs["id"]),
            "name_key": attrs.get("name"),
            "pocket_active": (
                int(attrs["pocketActive"]) if attrs.get("pocketActive") is not None else None
            ),
            "attributes": attrs,
        })
    players.sort(key=lambda x: x["id"])
    return players


def _parse_challenges_xml(path: Path) -> List[Dict[str, Any]]:
    root = ET.parse(path).getroot()
    out = []
    for node in root:
        if node.tag == "challenge" and "id" in node.attrib:
            attrs = dict(node.attrib)
            out.append({"id": int(attrs["id"]), "name": attrs.get("name")})
    out.sort(key=lambda x: x["id"])
    return out


def _parse_entities_xml(
    path: Path, enums: Dict[str, Dict[str, int]]
) -> Tuple[Dict[Tuple[int, int], Dict[str, Any]], List[Dict[str, Any]]]:
    root = ET.parse(path).getroot()
    out: Dict[Tuple[int, int], Dict[str, Any]] = {}
    familiar_names = _enum_name_by_value(enums.get("FamiliarVariant", {}))
    familiars: List[Dict[str, Any]] = []
    for node in root:
        if node.tag != "entity":
            continue
        attrs = dict(node.attrib)
        try:
            entity_id = int(attrs["id"])
            variant = int(attrs.get("variant", "0"))
        except (KeyError, ValueError):
            continue
        out[(entity_id, variant)] = attrs
        if entity_id == 3:
            subtype = int(attrs.get("subtype", "0"))
            familiars.append({
                "variant": variant,
                "subtype": subtype,
                "enum": familiar_names.get(variant),
                "name": attrs.get("name"),
                "anm2path": attrs.get("anm2path"),
                "collision_radius": int(attrs.get("collisionRadius", "0")),
                "base_hp": int(attrs.get("baseHP", "0")),
                "tags": attrs.get("tags"),
            })
    familiars.sort(key=lambda row: (row["variant"], row["subtype"]))
    return out, familiars


def _pill_colors(enums: Dict[str, Dict[str, int]]) -> List[Dict[str, Any]]:
    by_value: Dict[int, str] = {}
    for name, value in enums.get("PillColor", {}).items():
        if name.startswith("NUM_") or name in ("PILL_NULL", "PILL_GIANT_FLAG", "PILL_COLOR_MASK"):
            continue
        if 1 <= value <= 14 and value not in by_value:
            by_value[value] = name
    return [{"color_id": v, "enum": by_value[v]} for v in sorted(by_value)]


@dataclass
class GameSources:
    enums: Dict[str, Dict[str, int]]
    collectibles_valid: List[Dict[str, Any]]
    collectibles_hidden: List[Dict[str, Any]]
    trinkets: List[Dict[str, Any]]
    cards: List[Dict[str, Any]]
    runes: List[Dict[str, Any]]
    pill_effects: List[Dict[str, Any]]
    pill_colors: List[Dict[str, Any]]
    players: List[Dict[str, Any]]
    challenges: List[Dict[str, Any]]
    entities: Dict[Tuple[int, int], Dict[str, Any]]
    familiar_entities: List[Dict[str, Any]]
    sources: Dict[str, Dict[str, str]]

    @property
    def active_items_valid(self) -> List[Dict[str, Any]]:
        return [c for c in self.collectibles_valid if c["item_kind"] == "active"]

    def counts(self) -> Dict[str, int]:
        return {
            "valid_collectibles": len(self.collectibles_valid),
            "hidden_collectibles": len(self.collectibles_hidden),
            "valid_active_items": len(self.active_items_valid),
            "valid_trinkets": len(self.trinkets),
            "cards": len(self.cards),
            "runes": len(self.runes),
            "pill_colors": len(self.pill_colors),
            "pill_effects": len(self.pill_effects),
            "players": len(self.players),
            "challenges": len(self.challenges),
            "familiar_types": len(self.familiar_entities),
            "familiar_unique_variants": len({e["variant"] for e in self.familiar_entities}),
        }

    def assert_expected_counts(self) -> None:
        counts = self.counts()
        mismatches = {
            k: {"expected": EXPECTED_SOURCE_COUNTS[k], "actual": v}
            for k, v in counts.items()
            if EXPECTED_SOURCE_COUNTS.get(k) != v
        }
        if mismatches:
            raise ValueError(f"本地游戏数据计数与 v1.7.9b 期望不符: {mismatches}")


def load_game_sources(
    game_dir: Path = DEFAULT_GAME_DIR, cache_dir: Path = DEFAULT_CACHE_DIR
) -> GameSources:
    game_dir = Path(game_dir)
    cache_dir = Path(cache_dir)
    enums_path = game_dir / ENUMS_REL_PATH
    if not enums_path.exists():
        raise FileNotFoundError(enums_path)
    ensure_xml_sources(game_dir, cache_dir)
    enums = parse_enums_lua(enums_path)

    source_files: Dict[str, Dict[str, str]] = {
        "resources/scripts/enums.lua": {
            "path": str(enums_path.relative_to(Path.cwd())) if enums_path.is_relative_to(Path.cwd()) else str(enums_path),
            "sha256": _sha256(enums_path),
        }
    }
    for rel in REQUIRED_XML_REL_PATHS:
        p = cache_dir / rel
        source_files[rel.as_posix()] = {
            "path": str(p.relative_to(Path.cwd())) if p.is_relative_to(Path.cwd()) else str(p),
            "sha256": _sha256(p),
        }

    items_path = cache_dir / "resources-dlc3/items.xml"
    items = _parse_items_xml(items_path, enums)
    pocket = _parse_pocketitems_xml(cache_dir / "resources-dlc3/pocketitems.xml", enums)
    players = _parse_players_xml(cache_dir / "resources-dlc3/players.xml")
    challenges = _parse_challenges_xml(cache_dir / "resources-dlc3/challenges.xml")
    entities, familiar_entities = _parse_entities_xml(
        cache_dir / "resources-dlc3/entities2.xml", enums
    )

    return GameSources(
        enums=enums,
        collectibles_valid=items["collectibles_valid"],
        collectibles_hidden=items["collectibles_hidden"],
        trinkets=items["trinkets"],
        cards=pocket["cards"],
        runes=pocket["runes"],
        pill_effects=pocket["pill_effects"],
        pill_colors=_pill_colors(enums),
        players=players,
        challenges=challenges,
        entities=entities,
        familiar_entities=familiar_entities,
        sources=source_files,
    )

"""Paths and constants for the catalog builder."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATASET_DIR = PACKAGE_DIR.parent
ROOT = DATASET_DIR.parent
CATALOG_CONFIG_PATH = PACKAGE_DIR / "catalog_config.json"
CATALOG_CONSTRAINTS_PATH = PACKAGE_DIR / "constraints.json"
SCHEMA_VERSION = "0.9"
GAME_VERSION = "1.7.9b"
DEFAULT_GAME_DIR = ROOT / "runs" / "game"
DEFAULT_CACHE_DIR = ROOT / "runs" / "dataset" / "_cache" / "game_data"
DEFAULT_CASES_PATH = ROOT / "runs" / "dataset" / "cases.json"
DEFAULT_REPORT_PATH = ROOT / "runs" / "dataset" / "catalog_report.json"
SCHEMA_PATH = ROOT / "schema" / "model_output.schema.json"
DOC_MODEL_OUTPUT_PATH = ROOT / "docs" / "model_output.md"

TIER_DESCRIPTIONS = {
    60: "难身份类（收藏品底座/主动道具 HUD/持有与地面饰品卡牌药丸）",
    40: "默认类（schema 枚举/状态、拾取物、宝箱、障碍物、入口、门、血量、HUD/子弹/敌人状态）",
    24: "简单低方差类（房间形状、界面状态、门方向、子弹穿透等）",
}

EXPECTED_SOURCE_COUNTS = {
    "valid_collectibles": 717,
    "hidden_collectibles": 4,
    "valid_active_items": 168,
    "valid_trinkets": 188,
    "cards": 69,
    "runes": 28,
    "pill_colors": 14,
    "pill_effects": 50,
    "players": 41,
    "challenges": 45,
    "familiar_types": 179,
    "familiar_unique_variants": 168,
}

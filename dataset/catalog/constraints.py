"""Load legal-pairing tables and illegal-combination rules from constraints.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .paths import CATALOG_CONSTRAINTS_PATH


def load_constraints_config(path: Path = CATALOG_CONSTRAINTS_PATH) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


CONFIG = load_constraints_config()
HEART_ALLOWED_FILLS: Dict[str, List[str]] = CONFIG["heart_allowed_fills"]
HEART_COMBOS: List[Tuple[str, str]] = [
    (heart_type, fill)
    for heart_type, fills in HEART_ALLOWED_FILLS.items()
    for fill in fills
]
CONSTRAINTS: Dict[str, Dict[str, Any]] = CONFIG["constraints"]

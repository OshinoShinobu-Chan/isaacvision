"""Screenshot alignment helpers."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def png_dimensions(path: Path) -> Optional[Tuple[int, int]]:
    try:
        with Path(path).open("rb") as f:
            head = f.read(24)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        width, height = struct.unpack(">II", head[16:24])
        return width, height
    except OSError:
        return None


def align_snapshot(
    records: List[Dict[str, Any]],
    frame: Optional[int] = None,
    time_ms: Optional[float] = None,
    session: Optional[int] = None,
    screenshot: Optional[Path] = None,
) -> Dict[str, Any]:
    """Pick the nearest snapshot by frame/time and optionally record screenshot metadata."""
    candidates = [
        r for r in records
        if session is None or int(r.get("session") or 0) == session
    ]
    if not candidates:
        raise SystemExit("没有匹配的 observer snapshot")
    if frame is not None:
        best = min(
            candidates,
            key=lambda r: (abs(int(r.get("frame", 0)) - frame), int(r.get("export_seq", 0))),
        )
        delta: Any = int(best.get("frame", 0)) - frame
        rule = "nearest_frame"
    elif time_ms is not None:
        best = min(candidates, key=lambda r: abs(float(r.get("time_ms", 0)) - time_ms))
        delta = float(best.get("time_ms", 0)) - time_ms
        rule = "nearest_isaac_time_ms"
    else:
        best = candidates[-1]
        delta = None
        rule = "latest"
    result: Dict[str, Any] = {
        "match_rule": rule,
        "session": best.get("session"),
        "export_seq": best.get("export_seq"),
        "frame": best.get("frame"),
        "time_ms": best.get("time_ms"),
        "delta": delta,
        "snapshot_file": best.get("_path"),
    }
    if screenshot is not None:
        screenshot = Path(screenshot)
        digest = hashlib.sha256(screenshot.read_bytes()).hexdigest()
        dims = png_dimensions(screenshot)
        result["screenshot"] = {
            "path": str(screenshot),
            "sha256": digest,
            "width": dims[0] if dims else None,
            "height": dims[1] if dims else None,
        }
    return result

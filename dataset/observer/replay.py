"""Replay and timeline consistency checks for observer snapshots."""

from __future__ import annotations

from typing import Any, Dict, List

from .validation import validate_snapshot


def replay_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate and summarize a session-ordered list of snapshots."""
    errors: List[str] = []
    last_frame: Dict[int, int] = {}
    last_seq: Dict[int, int] = {}
    summaries: List[Dict[str, Any]] = []
    for r in records:
        session = int(r.get("session") or 0)
        frame = int(r.get("frame") or 0)
        seq = int(r.get("export_seq") or 0)
        if session in last_frame and frame < last_frame[session]:
            errors.append(f"session {session}: frame moved backwards {last_frame[session]} -> {frame}")
        if session in last_seq and seq <= last_seq[session]:
            errors.append(f"session {session}: seq not increasing {last_seq[session]} -> {seq}")
        last_frame[session] = frame
        last_seq[session] = seq
        v_errors = validate_snapshot(r)
        if v_errors:
            errors.extend(f"session {session} seq {seq}: {e}" for e in v_errors)
        ents = r.get("entities") or []
        counts: Dict[str, int] = {}
        for e in ents:
            kind = e.get("kind", "other")
            counts[kind] = counts.get(kind, 0) + 1
        players = r.get("players") or []
        p0 = players[0] if players else {}
        p0d = p0.get("player") or {}
        room = r.get("room") or {}
        game = r.get("game") or {}
        summaries.append({
            "session": session,
            "seq": seq,
            "frame": frame,
            "time_ms": r.get("time_ms"),
            "reason": r.get("export_reason"),
            "stage": game.get("stage"),
            "room_index": game.get("room_index"),
            "room_shape": room.get("shape"),
            "doors": len(room.get("doors") or []),
            "grid_entities": len(room.get("grid_entities") or []),
            "players": len(players),
            "entity_counts": counts,
            "player0_health": p0d.get("health"),
            "player0_resources": p0d.get("resources"),
            "file": r.get("_path"),
        })
    return {"snapshot_count": len(records), "errors": errors, "snapshots": summaries}

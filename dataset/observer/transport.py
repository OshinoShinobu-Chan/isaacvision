"""Log chunk transport: collect and reassemble IVOBS snapshots."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .paths import ERR_MARKER, LOG_MARKER, ROOT


def checksum32(text: str) -> int:
    c = 0
    for b in text.encode("utf-8"):
        c = (c * 33 + b) % 4294967296
    return c


@dataclass
class ChunkGroup:
    session: int
    seq: int
    frame: int
    count: int
    total: int
    checksum: int
    chunks: Dict[int, str] = field(default_factory=dict)


class ChunkAssembler:
    """Incrementally reassemble IVOBS chunks from log lines."""

    def __init__(self) -> None:
        self.groups: Dict[Tuple[int, int], ChunkGroup] = {}
        self.errors: List[str] = []

    def feed_line(self, line: str) -> Optional[Dict[str, Any]]:
        if ERR_MARKER in line:
            self.errors.append(line.split(ERR_MARKER, 1)[1].strip())
            return None
        idx = line.find(LOG_MARKER)
        if idx == -1:
            return None
        payload = line[idx:]
        parts = payload.split("|", 9)
        if len(parts) != 10:
            self.errors.append(f"malformed IVOBS line: {payload[:120]!r}")
            return None
        _, version, session_s, seq_s, frame_s, chunk_idx_s, count_s, total_s, sum_s, chunk = parts
        try:
            if version != "1":
                raise ValueError(f"unsupported IVOBS transport version {version}")
            session = int(float(session_s))
            seq = int(float(seq_s))
            frame = int(float(frame_s))
            chunk_idx = int(float(chunk_idx_s))
            count = int(float(count_s))
            total = int(float(total_s))
            checksum = int(float(sum_s))
        except ValueError as exc:
            self.errors.append(f"malformed IVOBS header: {exc}")
            return None
        if count <= 0 or not (1 <= chunk_idx <= count):
            self.errors.append(f"invalid chunk index/count in seq {seq}")
            return None
        key = (session, seq)
        grp = self.groups.get(key)
        if grp is None:
            grp = ChunkGroup(session, seq, frame, count, total, checksum)
            self.groups[key] = grp
        elif (grp.frame, grp.count, grp.total, grp.checksum) != (frame, count, total, checksum):
            self.errors.append(f"conflicting metadata for session {session} seq {seq}")
            return None
        grp.chunks[chunk_idx] = chunk
        if len(grp.chunks) != grp.count:
            return None
        if any(i not in grp.chunks for i in range(1, grp.count + 1)):
            return None
        full = "".join(grp.chunks[i] for i in range(1, grp.count + 1))
        if len(full) != grp.total:
            self.errors.append(
                f"length mismatch for session {session} seq {seq}: {len(full)} != {grp.total}"
            )
            del self.groups[key]
            return None
        if checksum32(full) != grp.checksum:
            self.errors.append(f"checksum mismatch for session {session} seq {seq}")
            del self.groups[key]
            return None
        try:
            data = json.loads(full)
        except json.JSONDecodeError as exc:
            self.errors.append(f"JSON parse error for session {session} seq {seq}: {exc}")
            del self.groups[key]
            return None
        del self.groups[key]
        return data


def resolve_log_path(instance: Optional[str], log: Optional[str]) -> Path:
    if log:
        return Path(log)
    if not instance:
        raise ValueError("需要 --log 或 --instance")
    base = ROOT / "runs" / "instances" / instance / "prefix" / "drive_c" / "users"
    candidates = sorted(base.glob("*/Documents/My Games/Binding of Isaac Repentance/log.txt"))
    if not candidates:
        raise FileNotFoundError(f"未找到实例 {instance} 的游戏 log.txt: {base}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def snapshot_filename(data: Dict[str, Any]) -> str:
    session = int(data.get("session") or 0)
    seq = int(data.get("export_seq") or 0)
    frame = int(data.get("frame") or 0)
    return f"observer_session{session}_seq{seq:04d}_frame{frame:06d}.json"


def collect_log(
    log_path: Path,
    out_dir: Path,
    timeout: float = 10.0,
    min_snapshots: int = 1,
    from_end: bool = False,
    write_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Tail a game log.txt, reassemble snapshots, and write them as JSON files."""
    log_path = Path(log_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assembler = ChunkAssembler()
    records: List[Dict[str, Any]] = []
    deadline = time.monotonic() + max(0.0, timeout)
    offset = log_path.stat().st_size if from_end and log_path.exists() else 0
    remainder = b""
    seen_sessions: set[int] = set()

    while True:
        if log_path.exists():
            size = log_path.stat().st_size
            if size < offset:
                offset = 0
                remainder = b""
            if size > offset:
                with log_path.open("rb") as f:
                    f.seek(offset)
                    data = f.read()
                    offset = f.tell()
                buf = remainder + data
                lines = buf.split(b"\n")
                remainder = lines.pop()
                for raw_line in lines:
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
                    snap = assembler.feed_line(line)
                    if snap is not None:
                        session = int(snap.get("session") or 0)
                        seen_sessions.add(session)
                        path = out_dir / snapshot_filename(snap)
                        path.write_text(
                            json.dumps(snap, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        records.append(snap)
                        if write_progress:
                            print(
                                f"collected session={session} seq={snap.get('export_seq')} "
                                f"frame={snap.get('frame')} -> {path}",
                                file=sys.stderr,
                            )
        if len(records) >= min_snapshots:
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.2)

    # Handle a final line without trailing newline at collection end.
    if remainder:
        line = remainder.decode("utf-8", errors="replace").rstrip("\r")
        snap = assembler.feed_line(line)
        if snap is not None:
            path = out_dir / snapshot_filename(snap)
            path.write_text(
                json.dumps(snap, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            records.append(snap)

    index = {
        "log": str(log_path),
        "sessions": sorted(seen_sessions),
        "snapshot_count": len(records),
        "snapshots": [
            {
                "file": snapshot_filename(r),
                "session": r.get("session"),
                "export_seq": r.get("export_seq"),
                "frame": r.get("frame"),
                "time_ms": r.get("time_ms"),
                "export_reason": r.get("export_reason"),
            }
            for r in records
        ],
        "errors": assembler.errors,
    }
    (out_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return records

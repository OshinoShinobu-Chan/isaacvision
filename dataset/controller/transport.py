"""Log chunk transport and bridge file writer for the controller mod."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from ..observer.transport import ChunkAssembler as ObserverChunkAssembler
from .errors import ControllerError

CONTROLLER_PROTO = "isaacvision.controller/1"
CONTROLLER_MARKER = "IVCMD|"
MAX_PENDING_MESSAGES = 256
MAX_STORED_SNAPSHOTS = 64


def checksum32(text: str) -> int:
    c = 0
    for byte in text.encode("utf-8"):
        c = (c * 33 + byte) % 4294967296
    return c


@dataclass
class _ChunkGroup:
    session: int
    seq: int
    frame: int
    count: int
    total: int
    checksum: int
    chunks: Dict[int, str] = field(default_factory=dict)


class ControllerMessageAssembler:
    """Reassemble chunked IVCMD messages from game log lines."""

    def __init__(self) -> None:
        self.groups: Dict[Tuple[int, int], _ChunkGroup] = {}
        self.errors: List[str] = []

    def feed_line(self, line: str) -> Optional[Dict[str, Any]]:
        idx = line.find(CONTROLLER_MARKER)
        if idx == -1:
            return None
        payload = line[idx:]
        parts = payload.split("|", 9)
        if len(parts) != 10:
            self.errors.append(f"malformed IVCMD line: {payload[:120]!r}")
            return None
        _, version, session_s, seq_s, frame_s, chunk_idx_s, count_s, total_s, sum_s, chunk = parts
        try:
            if version != "1":
                raise ValueError(f"unsupported IVCMD transport version {version}")
            session = int(float(session_s))
            seq = int(float(seq_s))
            frame = int(float(frame_s))
            chunk_idx = int(float(chunk_idx_s))
            count = int(float(count_s))
            total = int(float(total_s))
            checksum = int(float(sum_s))
        except ValueError as exc:
            self.errors.append(f"malformed IVCMD header: {exc}")
            return None
        if count <= 0 or not (1 <= chunk_idx <= count):
            self.errors.append(f"invalid chunk index/count in session {session} seq {seq}")
            return None
        key = (session, seq)
        group = self.groups.get(key)
        if group is None:
            group = _ChunkGroup(session, seq, frame, count, total, checksum)
            self.groups[key] = group
        elif (group.frame, group.count, group.total, group.checksum) != (
            frame, count, total, checksum
        ):
            self.errors.append(f"conflicting IVCMD metadata for session {session} seq {seq}")
            del self.groups[key]
            return None
        group.chunks[chunk_idx] = chunk
        if len(group.chunks) != group.count:
            return None
        if any(i not in group.chunks for i in range(1, group.count + 1)):
            return None
        full = "".join(group.chunks[i] for i in range(1, group.count + 1))
        del self.groups[key]
        if len(full) != group.total:
            self.errors.append(
                f"IVCMD length mismatch for session {session} seq {seq}: "
                f"{len(full)} != {group.total}"
            )
            return None
        if checksum32(full) != group.checksum:
            self.errors.append(f"IVCMD checksum mismatch for session {session} seq {seq}")
            return None
        try:
            data = json.loads(full)
        except json.JSONDecodeError as exc:
            self.errors.append(f"IVCMD JSON parse error for session {session} seq {seq}: {exc}")
            return None
        if not isinstance(data, dict):
            self.errors.append(f"IVCMD message is not an object for session {session} seq {seq}")
            return None
        return data


def _lua_quote(text: str) -> str:
    out = ['"']
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 32 or ord(ch) > 126:
            out.append(f"\\{ord(ch):03d}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


@dataclass
class ReceivedResponse:
    data: Dict[str, Any]
    observer_arrival: int


class BridgeTransport:
    """Tail the game log and exchange requests with the controller mod."""

    def __init__(self, log_path: Path, bridge_dir: Path) -> None:
        self.log_path = Path(log_path)
        self.bridge_dir = Path(bridge_dir)
        self.offset = self.log_path.stat().st_size if self.log_path.exists() else 0
        self.remainder = b""
        self.assembler = ControllerMessageAssembler()
        self.observer_assembler = ObserverChunkAssembler()
        self.messages: List[Dict[str, Any]] = []
        self.snapshots: Deque[Tuple[int, Dict[str, Any]]] = deque(maxlen=MAX_STORED_SNAPSHOTS)
        self.snapshot_total = 0
        self.session: Optional[int] = None
        self.next_seq: Optional[int] = None
        self.ready_info: Optional[Dict[str, Any]] = None

    def _feed_line(self, line: str) -> None:
        message = self.assembler.feed_line(line)
        if message is not None:
            message["_observer_arrival"] = self.snapshot_total
            if message.get("kind") == "ready":
                # Only the latest pending ready message is useful.
                self.messages = [m for m in self.messages if m.get("kind") != "ready"]
            self.messages.append(message)
            if len(self.messages) > MAX_PENDING_MESSAGES:
                del self.messages[: len(self.messages) - MAX_PENDING_MESSAGES]
        snapshot = self.observer_assembler.feed_line(line)
        if snapshot is not None:
            self.snapshot_total += 1
            self.snapshots.append((self.snapshot_total, snapshot))

    def _read_new_lines(self) -> None:
        if not self.log_path.exists():
            return
        size = self.log_path.stat().st_size
        if size < self.offset:
            self.offset = 0
            self.remainder = b""
        if size == self.offset:
            return
        with self.log_path.open("rb") as f:
            f.seek(self.offset)
            data = f.read()
            self.offset = f.tell()
        buf = self.remainder + data
        lines = buf.split(b"\n")
        self.remainder = lines.pop()
        for raw_line in lines:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
            self._feed_line(line)

    def pump(self) -> None:
        self._read_new_lines()

    def wait_ready(self, timeout: float = 10.0) -> Dict[str, Any]:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            self._read_new_lines()
            for i, message in enumerate(self.messages):
                if message.get("kind") != "ready":
                    continue
                if message.get("proto") != CONTROLLER_PROTO:
                    continue
                if not isinstance(message.get("session"), (int, float)):
                    continue
                if not isinstance(message.get("next_seq"), (int, float)):
                    continue
                self.messages.pop(i)
                self.session = int(message["session"])
                self.next_seq = int(message["next_seq"])
                self.ready_info = message
                return message
            if time.monotonic() >= deadline:
                raise ControllerError(
                    "E_NO_READY",
                    f"no controller ready heartbeat in {self.log_path} within {timeout}s",
                    retryable=True,
                )
            time.sleep(0.05)

    def send_request(self, op: str, args: Dict[str, Any], request_id: str) -> int:
        if self.session is None or self.next_seq is None:
            raise ControllerError("E_NO_READY", "bridge is not attached")
        seq = self.next_seq
        self.next_seq += 1
        envelope = {
            "proto": CONTROLLER_PROTO,
            "request_id": request_id,
            "op": op,
            "args": args,
        }
        payload = json.dumps(
            envelope, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        )
        content = "return " + _lua_quote(payload) + "\n"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        target = self.bridge_dir / f"ivcmd_{self.session}_{seq:06d}.lua"
        tmp = self.bridge_dir / f".tmp_{os.getpid()}_{seq:06d}.lua"
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)
        return seq

    def wait_response(self, request_id: str, timeout: float = 8.0) -> ReceivedResponse:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            self._read_new_lines()
            for i, message in enumerate(self.messages):
                if message.get("kind") != "response":
                    continue
                if message.get("request_id") != request_id:
                    continue
                self.messages.pop(i)
                arrival = int(message.get("_observer_arrival", self.snapshot_total))
                clean = {k: v for k, v in message.items() if not k.startswith("_")}
                return ReceivedResponse(clean, arrival)
            if time.monotonic() >= deadline:
                raise ControllerError(
                    "E_TIMEOUT",
                    f"no controller response for request {request_id} within {timeout}s",
                    retryable=True,
                )
            time.sleep(0.02)

    def latest_snapshot(self) -> Optional[Dict[str, Any]]:
        self._read_new_lines()
        if not self.snapshots:
            return None
        return self.snapshots[-1][1]

    def wait_latest_snapshot(self, timeout: float = 5.0) -> Dict[str, Any]:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            snapshot = self.latest_snapshot()
            if snapshot is not None:
                return snapshot
            if time.monotonic() >= deadline:
                raise ControllerError(
                    "E_OBSERVER_TIMEOUT",
                    f"no observer snapshot available within {timeout}s",
                    retryable=True,
                )
            time.sleep(0.03)

    def wait_snapshot_after(self, arrival_mark: int, timeout: float = 5.0) -> Dict[str, Any]:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            self._read_new_lines()
            if self.snapshot_total > arrival_mark and self.snapshots:
                for arrival, snapshot in reversed(self.snapshots):
                    if arrival > arrival_mark:
                        return snapshot
            if time.monotonic() >= deadline:
                raise ControllerError(
                    "E_OBSERVER_TIMEOUT",
                    f"no observer snapshot after mark {arrival_mark} within {timeout}s",
                    retryable=True,
                )
            time.sleep(0.03)

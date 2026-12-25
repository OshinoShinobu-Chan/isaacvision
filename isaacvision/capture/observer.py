"""Incrementally parse the observer's narrowly-scoped debug protocol."""

from __future__ import annotations

import os
import pathlib
import re


_PROTOCOL = re.compile(rb"(?<!\w)IVOBS1\|(start|frame|end)\|([0-9]{1,18})(?:\|([^\r\n]*))?$")
_MAX_READ = 4 * 1024 * 1024
_MAX_PROTOCOL_LINE = 512
_INT_FIELDS = {
    "game_frame",
    "player_character_id",
    "coins",
    "bombs",
    "keys",
}
_BOOL_FIELDS = {
    "continued",
    "single_player",
    "paused",
    "controls_enabled",
    "boss_hp_on_bottom",
}


def _value(raw: str, field: str):
    if raw == "-":
        return None
    if field in _BOOL_FIELDS:
        if raw in ("1", "true"):
            return True
        if raw in ("0", "false"):
            return False
        return None
    if field in _INT_FIELDS:
        try:
            return int(raw)
        except ValueError:
            return None
    return None


class Observer:
    """Read and validate IVOBS1 records from a growing debug log.

    Notes:
        Reads only complete, bounded protocol records; all unrelated log text is
        discarded. Offsets are absolute byte lengths supplied by the caller.
        Truncation resets parsing and discards any partial line. Close the
        reader at the end of the game process to release the shared handle.

    Attributes:
        log_path (pathlib.Path): Debug log path to read from byte zero. A missing
            path is treated as an empty, not-yet-created log.
        in_level (bool): A game/room log marker was seen since the last menu
            or end. Diagnostic hint only; never establishes single-player status.
        generation (int): Number of observed truncations; changes invalidate old intervals.
    """

    def __init__(self, log_path: pathlib.Path):
        self.log_path = pathlib.Path(log_path)
        self.in_level = False
        self._stream = None
        self.generation = 0
        self._cursor = 0
        self._partial = b""
        self._discarding_long_line = False

    @property
    def cursor(self) -> int:
        """Absolute byte offset consumed, including unrelated and partial lines."""
        return self._cursor

    @property
    def at_line_boundary(self) -> bool:
        """Whether the next byte starts a new, independent record."""
        return not self._partial and not self._discarding_long_line

    def _record(self, line: bytes) -> dict | None:
        if len(line) > _MAX_PROTOCOL_LINE:
            return None
        # DebugString may prepend timestamp/source text. Only an exact IVOBS1
        # protocol token is accepted; other text is never returned to callers.
        match = _PROTOCOL.search(line)
        if match is None:
            return None
        kind = match.group(1).decode("ascii")
        record = {"kind": kind, "seq": int(match.group(2))}
        payload = match.group(3) or b""
        fields: dict[str, str] = {}
        for token in payload.split(b"|") if payload else ():
            if not token or b"=" not in token:
                return None
            key, raw = token.split(b"=", 1)
            try:
                name = key.decode("ascii")
                value = raw.decode("ascii")
            except UnicodeDecodeError:
                return None
            if not name.isidentifier() or name in fields:
                return None
            fields[name] = value
        if kind == "start":
            if set(fields) != {"continued"}:
                return None
            record["continued"] = _value(fields["continued"], "continued")
            if record["continued"] is None:
                return None
        elif kind == "frame":
            if fields.get("single_player") != "1":
                return None
            for name, value in fields.items():
                if name in _INT_FIELDS or name in _BOOL_FIELDS:
                    record[name] = _value(value, name)
                else:
                    return None
            record.setdefault("single_player", True)
            for name in (
                "player_character_id", "boss_hp_on_bottom", "coins", "bombs",
                "keys", "paused", "controls_enabled", "game_frame",
            ):
                record.setdefault(name, None)
        elif fields:
            return None
        return record

    def read_until(self, offset: int) -> list[dict]:
        """Return valid complete records ending no later than absolute byte offset."""
        if offset < 0:
            return []
        if self._stream is None:
            try:
                self._stream = self.log_path.open("rb", buffering=0)
            except FileNotFoundError:
                return []
        # Keep a live handle, just as the native producer does. Reopening the
        # log for every sample can cost several milliseconds on Windows.
        stream = self._stream
        size = os.fstat(stream.fileno()).st_size
        if size < self._cursor:
            self.generation += 1
            self.in_level = False
            self._cursor = 0
            self._partial = b""
            self._discarding_long_line = False
            stream.seek(0)
        end = min(offset, size, self._cursor + _MAX_READ)
        if end <= self._cursor:
            return []
        chunk = stream.read(end - self._cursor)
        self._cursor += len(chunk)
        result: list[dict] = []
        pieces = (self._partial + chunk).split(b"\n")
        self._partial = pieces.pop()
        for line in pieces:
            line = line.rstrip(b"\r")
            if self._discarding_long_line:
                self._discarding_long_line = False
                continue
            # v1.7.9b log strings 00b49dd0/00b49e18, 00b4c100 and 00b597c4.
            # "LOADED MOD .../content/" lists even disabled mods. These game
            # hints must neither create observation events nor store seed data.
            if line.startswith((b"[INFO] - RNG Start Seed: ", b"[INFO] - CURRENT ROOM INDEX ")):
                self.in_level = True
            elif line == b"[INFO] - Menu Manager Init":
                self.in_level = False
            record = self._record(line)
            if record is not None:
                if record["kind"] == "end":
                    self.in_level = False
                result.append(record)
        if len(self._partial) > _MAX_PROTOCOL_LINE:
            self._partial = b""
            self._discarding_long_line = True
        return result

    def close(self) -> None:
        """Release the log handle and parser state."""
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self._partial = b""
        self._cursor = 0
        self.in_level = False
        self._discarding_long_line = False

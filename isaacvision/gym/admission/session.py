"""Verify native J835 startup, scope and reset evidence in a disposable instance."""

import hashlib
import re
from pathlib import Path

from .evidence import check_load
from .save import menu_difficulty, read_log, read_replica

_FIELDS = (
    "players",
    "character",
    "difficulty",
    "challenge",
    "greed",
    "controller",
    "controls",
    "paused",
    "tick",
    "seed",
)
_REQUIRED = {"players": 1, "character": 0, "difficulty": 1, "challenge": 0, "greed": 0}


def split_scope(packet: list[str]) -> tuple[dict, list[str]]:
    """Reject missing or foreign scope before delivering the associated frame."""
    stop = len(_FIELDS) + 1
    if len(packet) <= stop or packet[0] != "SCOPE":
        raise ValueError("missing J835 admission fields")
    scope = {}
    for key, value in zip(_FIELDS, packet[1:stop], strict=True):
        if key == "seed":
            if not re.fullmatch(r"[A-Z0-9]{4} [A-Z0-9]{4}", value):
                raise ValueError("invalid admission seed")
            scope[key] = value
            continue
        if not re.fullmatch(r"0|[1-9][0-9]{0,9}", value) or int(value) >= 2**31:
            raise ValueError(f"invalid admission {key}")
        scope[key] = int(value)
        if key in _REQUIRED and scope[key] != _REQUIRED[key]:
            raise ValueError(f"unexpected {key}={value} for a single-player hard run")
    if scope["controls"] > 1 or scope["paused"] > 1 or not scope["tick"]:
        raise ValueError("invalid control or timing evidence")
    return scope, packet[stop:]


class RunVerifier:
    """Verify the same disposable instance while the game waits for input.

    Notes:
        Check the log and replica on cold start, every reset and final review.
        Each run must append its own native start record in order. Reject
        skipped runs, reused records and markers from another instance.

    Attributes:
        replica (Path): Exclusive slot 1 copy in the private Wine Documents directory.
        user (str): Wine user for matching the native path, omitted from published evidence.
        baseline_sha256 (str): Verified read-only baseline digest, 64 lowercase hex digits.
        instance (str): Handshake instance identifier, 32 lowercase hex digits.
        save_id (str): SHA-256 of the replica's device and inode at initial publication.
    """

    def __init__(self, replica: Path, user: str, baseline_sha256: str, instance: str, save_id: str):
        if not re.fullmatch("[0-9a-f]{32}", instance) or not re.fullmatch("[0-9a-f]{64}", save_id):
            raise ValueError("invalid instance or save identifier")
        self.replica, self.user, self.baseline_sha256 = replica, user, baseline_sha256
        self.instance, self.save_id = instance, save_id
        self._last_run = self._size = 0
        self._previous = hashlib.sha256(b"").digest()
        self._seed = ""

    def _check_log(self, run: int, seed: str):
        log = read_log(self.replica.with_name("log.txt"))
        if len(log) < self._size or hashlib.sha256(log[: self._size]).digest() != self._previous:
            raise ValueError("the original J835 log was replaced or truncated")
        native = check_load(log, self.user, run, seed)
        # The native logger also writes Isaac.DebugString. Bind the exact control
        # connection to its own load, even if two games happen to start on one seed.
        tag = b"Lua Debug: [IV2] run "
        expected = tag + f"{run} {self.instance} {self.save_id}".encode()
        last = count = 0
        for number, line in enumerate(log.split(b"\n"), 1):
            if tag in line:
                count += 1
                last = number
                if count == run and line.removeprefix(b"[INFO] - ").removesuffix(b"\r") != expected:
                    raise ValueError("J835 log belongs to another instance or save")
        if count != run or last <= native["new_run_line"]:
            raise ValueError("missing or ambiguous J835 instance marker")
        return log, native

    def recheck(self) -> None:
        """Refuse to publish a clean session after a late load, fallback or log replacement."""
        if self._last_run:
            self._check_log(self._last_run, self._seed)
            read_replica(self.replica)

    def confirm(self, run: int, scope: dict) -> dict:
        """Check all unlocks against the current copy and bind them to the actual game."""
        if (
            run != self._last_run + 1
            or not scope["controls"]
            or scope["paused"]
            or scope["tick"] < 10
        ):
            raise ValueError("expected a fresh controllable run")
        log, native = self._check_log(run, scope["seed"])
        data = read_replica(self.replica)
        # The menu may have changed the game settings and native checksum. Verify
        # the actual published copy again, without pinning the whole file to its old hash.
        difficulty = menu_difficulty(data)
        digest = hashlib.sha256(log)
        self._previous, self._size, self._last_run = digest.digest(), len(log), run
        self._seed = scope["seed"]
        return {
            **scope,
            **native,
            "instance": self.instance,
            "save_id": self.save_id,
            "run": run,
            "unlocked": 637,
            "baseline_sha256": self.baseline_sha256,
            "replica_sha256": hashlib.sha256(data).hexdigest(),
            "saved_difficulty": difficulty,
            "log_sha256": digest.hexdigest(),
            "log_bytes": len(log),
        }

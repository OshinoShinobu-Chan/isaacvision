"""Private run outputs with bounded, no-replacement publication."""

import json
import os
import secrets
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from hashlib import sha256
from io import BufferedReader
from pathlib import Path

from isaacvision.config.paths import checked_path, open_regular

MAX_JSON_BYTES = 16 << 20


class _Unbound:
    """Only the local default may omit a digest, including after IPC deserialization."""


NO_DIGEST = _Unbound()


def canonical(data: object) -> bytes:
    return (
        json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    ).encode()


def digest(data: object) -> str:
    return sha256(canonical(data)).hexdigest()


@contextmanager
def open_evidence(path: Path, *, private: bool = False) -> Generator[BufferedReader, None, None]:
    """Open a regular local file, checking private run ownership on the open descriptor."""
    with open_regular(checked_path(path)) as (stream, info):
        if private and (info.st_uid != os.geteuid() or info.st_mode & 0o077 or info.st_nlink != 1):
            raise ValueError("expected a private, owned evidence file")
        yield stream


def _payload(stream: BufferedReader, expected: str | _Unbound, limit: int) -> bytes:
    payload = stream.read(limit + 1)
    if (
        len(payload) > limit
        or expected is not NO_DIGEST
        and sha256(payload).hexdigest() != expected
    ):
        raise ValueError("wrong evidence hash or size")
    return payload


def verify_file(path: Path, *, expected: str) -> None:
    """Confirm that a previously published or decoded artifact is still byte-identical."""
    with open_evidence(path) as stream:
        _payload(stream, expected, MAX_JSON_BYTES)


def read_json_stream(
    stream: BufferedReader, *, expected: str | _Unbound = NO_DIGEST, limit: int = MAX_JSON_BYTES
) -> dict:
    """Decode a bounded canonical object from the same file that was opened or locked."""
    payload = _payload(stream, expected, limit)
    data = json.loads(payload)
    if type(data) is not dict or canonical(data) != payload:
        raise ValueError("expected a canonical JSON object")
    return data


def read_json(
    path: Path,
    *,
    expected: str | _Unbound = NO_DIGEST,
    limit: int = MAX_JSON_BYTES,
    private: bool = False,
) -> dict:
    """Load a bounded, canonical JSON object, optionally bound to a separate digest."""
    with open_evidence(path, private=private) as stream:
        return read_json_stream(stream, expected=expected, limit=limit)


def new_directory(parent: Path, name: str | None = None) -> Path:
    """Create a private directory for a generated ID or registered stage."""
    path = checked_path(parent / (secrets.token_hex(10) if name is None else name))
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    return path


def publish(path: Path, data: object) -> str:
    """Recheck a new local JSON file before linking it into the run directory."""
    path = checked_path(path)
    payload = canonical(data)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".publish-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            if tmp.read_bytes() != payload:
                raise OSError("artifact did not read back")
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return sha256(payload).hexdigest()

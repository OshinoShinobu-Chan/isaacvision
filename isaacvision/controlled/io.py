"""Bounded local I/O shared by recipe, collector and verifier."""

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path

import zstandard as zstd


def canonical(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode(data: bytes):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    value = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    canonical(value)  # also reject NaN, overflow and unpaired surrogates
    return value


def private(path: Path) -> Path:
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise ValueError(f"require owned directory without shared write access: {path}")
    return path


def read(path: Path, limit: int = 4 << 20) -> bytes:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with open(path, "rb", opener=lambda name, _: os.open(name, flags)) as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise ValueError(f"invalid file or size: {path.name}")
        data = f.read(st.st_size + 1)
        if len(data) != st.st_size:
            raise ValueError(f"file changed while reading: {path.name}")
        return data


def unpack(data: bytes, limit: int) -> bytes:
    header = zstd.get_frame_parameters(data)
    if header.content_size > limit or header.window_size > limit:
        raise ValueError("excessive or unknown compressed size")
    return zstd.ZstdDecompressor().decompress(data, max_output_size=limit, allow_extra_data=False)


def sync_dir(folder: Path) -> None:
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path: Path, data: bytes, *, replace: bool = False) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "wb") as f:
            if f.write(data) != len(data):
                raise OSError("short write")
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(temp, path)
        else:
            os.link(temp, path)
        sync_dir(path.parent)
    finally:
        Path(temp).unlink(missing_ok=True)

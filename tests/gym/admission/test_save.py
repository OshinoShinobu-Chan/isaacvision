"""Use synthetic J835 layouts only. The trailing placeholders do not prove native validity."""

import hashlib
import os
import stat
import subprocess
import sys
from struct import pack

import pytest

from isaacvision.gym.admission.save import (
    menu_difficulty,
    read_baseline,
    read_log,
    read_replica,
    stage_baseline,
    validate_unlocks,
)


@pytest.fixture
def unlocked_save():
    data = b"ISAACNGSAVE09R  " + pack("<I", 42)
    data += pack("<III", 1, 638, 638) + b"\0" + b"\1" * 637
    for tag, count in enumerate((496, 14, 733, 7, 104, 46, 27, 2, 80), 2):
        width = 4 if tag in (2, 3, 8, 9) else 1
        data += pack("<III", tag, count * 4, count) + bytes(count * width)
    data += pack("<III", 11, 12, 4)
    for tag in (4, 2, 3, 1):
        data += pack("<II", tag, 0 if tag == 2 else 4)
        if tag != 2:
            data += pack("<II", 123, 5)
    return data + bytes(8)


def test_independent_process_copies_and_failed_staging(tmp_path, monkeypatch, unlocked_save):
    source = tmp_path / "baseline"
    source.write_bytes(unlocked_save)
    source.chmod(0o400)
    digest = hashlib.sha256(unlocked_save).hexdigest()
    verified = read_baseline(source, digest)
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    target = stage_baseline(verified, first)
    assert target == first / "persistentgamedata1.dat"

    # A separate Python process stages and writes its own real on-disk copy.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from isaacvision.gym.admission.save import read_baseline, stage_baseline

data = read_baseline(Path(sys.argv[1]), sys.argv[2])
replica = stage_baseline(data, Path(sys.argv[3]))
replica.write_bytes(data[:16] + bytes(4) + data[20:])
""",
            str(source),
            digest,
            str(second),
        ],
        check=True,
        timeout=10,
    )
    sibling = second / target.name
    sibling_bytes = read_replica(sibling)
    assert sibling_bytes != verified
    assert read_replica(target) == verified
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in (target, sibling))
    assert not source.samefile(target)
    assert not source.samefile(sibling)
    assert not target.samefile(sibling)

    with pytest.raises(FileExistsError):
        stage_baseline(sibling_bytes, first)

    def fail_sync(fd):
        raise OSError("sync failed")

    third = tmp_path / "third"
    third.mkdir()
    old = third / "old.dat"
    old.write_bytes(b"old")
    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="sync failed"):
        stage_baseline(verified, third)
    assert old.read_bytes() == b"old"
    assert list(third.iterdir()) == [old]
    assert list(first.iterdir()) == [target]
    assert read_baseline(source, digest) == verified
    assert read_replica(target) == verified
    assert read_replica(sibling) == sibling_bytes


def test_all_unlock_ids(unlocked_save):
    validate_unlocks(unlocked_save[:32] + b"\1" + unlocked_save[33:])
    for index in range(1, 638):
        pos = 32 + index
        with pytest.raises(ValueError):
            validate_unlocks(unlocked_save[:pos] + b"\0" + unlocked_save[pos + 1 :])


@pytest.mark.parametrize(
    ("pos", "replacement"),
    [
        (12, b"8"),
        (20, pack("<I", 11)),
        (24, pack("<I", 637)),
        (28, pack("<I", 639)),
        (33, b"\2"),
        (669, b"\xff"),
        (670, pack("<I", 1)),
        (674, bytes(4)),
        (3904, bytes(4)),
        (3908, pack("<I", 8)),
        (3912, pack("<I", 3)),
        (3920, pack("<I", 5)),
        (3932, pack("<I", 4)),
    ],
)
def test_malformed(pos, replacement, unlocked_save):
    with pytest.raises(ValueError):
        validate_unlocks(
            unlocked_save[:pos] + replacement + unlocked_save[pos + len(replacement) :]
        )


def test_exact_extent(unlocked_save):
    data = unlocked_save
    for invalid in (b"", data[:32], data[:669], data[:3904], data[:-1], data + data[20:670]):
        with pytest.raises(ValueError):
            validate_unlocks(invalid)


def test_read_rejects_mismatch_and_unsafe_inputs(tmp_path, unlocked_save):
    source = tmp_path / "source"
    digest = hashlib.sha256(unlocked_save).hexdigest()
    source.write_bytes(unlocked_save)
    source.chmod(0o444)
    for wrong in ("0" * 64, digest + "\n", "", digest.upper()):
        with pytest.raises(ValueError):
            read_baseline(source, wrong)
    link = tmp_path / "link"
    link.symlink_to(source)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    for unsafe in (link, fifo, tmp_path):
        with pytest.raises((OSError, ValueError)):
            read_baseline(unsafe, digest)
    source.chmod(0o600)
    source.write_bytes(unlocked_save[:-1])
    source.chmod(0o400)
    with pytest.raises(ValueError):
        read_baseline(source, hashlib.sha256(unlocked_save[:-1]).hexdigest())
    source.chmod(0o600)
    with source.open("wb") as stream:
        stream.truncate(1 << 30)
    source.chmod(0o400)
    with pytest.raises(ValueError):
        read_baseline(source, digest)


def test_rejected_directory_releases_fd(tmp_path, monkeypatch):
    opened = []
    original = os.open

    def track(*args, **kwargs):
        fd = original(*args, **kwargs)
        opened.append(fd)
        return fd

    monkeypatch.setattr(os, "open", track)
    with pytest.raises((OSError, ValueError)):
        read_baseline(tmp_path, "0" * 64)
    for fd in set(opened):
        with pytest.raises(OSError):
            os.fstat(fd)


def test_stage_rejects_links(tmp_path, unlocked_save):
    target = tmp_path / "persistentgamedata1.dat"
    target.symlink_to(tmp_path / "missing")
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    with pytest.raises(OSError):
        stage_baseline(unlocked_save, tmp_path)
    assert target.is_symlink() and not target.exists()
    target.unlink()
    with pytest.raises((ValueError, OSError)):
        stage_baseline(unlocked_save, alias)
    assert not target.exists()


def test_invalid_save_never_creates_a_replica(tmp_path, unlocked_save):
    with pytest.raises(ValueError):
        stage_baseline(unlocked_save[:-1], tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", [0o600, 0o420, 0o402])
def test_baseline_rejects_any_write_bit(tmp_path, unlocked_save, mode):
    source = tmp_path / "source"
    source.write_bytes(unlocked_save)
    source.chmod(mode)
    with pytest.raises(ValueError):
        read_baseline(source, hashlib.sha256(unlocked_save).hexdigest())


def test_replica_permissions_and_unlocks(tmp_path, unlocked_save):
    path = stage_baseline(unlocked_save, tmp_path)
    assert read_replica(path) == unlocked_save
    for mode in (0o620, 0o602):
        path.chmod(mode)
        with pytest.raises(ValueError):
            read_replica(path)
    path.chmod(0o600)
    path.write_bytes(unlocked_save[:33] + b"\0" + unlocked_save[34:])
    with pytest.raises(ValueError):
        read_replica(path)


@pytest.mark.parametrize("reader", [read_replica, read_log])
def test_reject_links_and_different_owner(tmp_path, monkeypatch, unlocked_save, reader):
    path = stage_baseline(unlocked_save, tmp_path)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises((ValueError, OSError)):
        reader(link)
    link.unlink()
    link.hardlink_to(path)
    with pytest.raises(ValueError):
        reader(path)
    link.unlink()
    other = os.geteuid() + 1
    monkeypatch.setattr(os, "geteuid", lambda: other)
    with pytest.raises(ValueError):
        reader(path)


@pytest.mark.parametrize("difficulty,page", [(0, 0), (1, 0), (2, 0), (256, 0), (1, 1), (0, 256)])
def test_menu_settings(unlocked_save, difficulty, page):
    data = unlocked_save[:3804] + pack("<II", difficulty, page) + unlocked_save[3812:]
    assert validate_unlocks(data) is None
    if page == 0 and difficulty in (0, 1):
        assert menu_difficulty(data) == difficulty
    else:
        with pytest.raises(ValueError):
            menu_difficulty(data)
    for invalid in (data[:-1], data[:33] + b"\0" + data[34:]):
        with pytest.raises(ValueError):
            menu_difficulty(invalid)


def test_log_permissions_and_bounds(tmp_path):
    path = tmp_path / "log"
    path.touch()
    path.chmod(0o664)
    assert read_log(path, stable=False) == b""
    with pytest.raises(ValueError):
        read_log(path)
    limit = 16 * 1024 * 1024
    with path.open("wb") as stream:
        stream.truncate(limit)
    assert len(read_log(path)) == limit
    with path.open("ab") as stream:
        stream.write(b"x")
    for stable in (True, False):
        with pytest.raises(ValueError):
            read_log(path, stable=stable)
    path.write_bytes(b"log")
    path.chmod(0o666)
    with pytest.raises(ValueError):
        read_log(path, stable=False)


@pytest.mark.parametrize("stable", [True, False])
def test_log_append_during_read(tmp_path, monkeypatch, stable):
    path = tmp_path / "log"
    path.write_bytes(b"start")
    path.chmod(0o664)
    original = os.fstat
    appended = False

    def append_after_stat(fd):
        nonlocal appended
        info = original(fd)
        if not appended and stat.S_ISREG(info.st_mode):
            appended = True
            with path.open("ab") as stream:
                stream.write(b"more")
        return info

    monkeypatch.setattr(os, "fstat", append_after_stat)
    if stable:
        with pytest.raises(ValueError):
            read_log(path)
    else:
        assert read_log(path, stable=False) == b"start"
    assert appended

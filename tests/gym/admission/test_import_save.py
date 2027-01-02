"""Exercise the import command without using a real save or installation."""

import hashlib
import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import pack_into
from threading import Barrier
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from zlib import crc32

import pytest

from isaacvision.gym.admission.import_save import import_save
from isaacvision.gym.admission.save import read_baseline
from isaacvision.gym.config import load_config
from tests.gym.admission.test_save import unlocked_save as unlocked_save

_SLOT = "persistentgamedata1.dat"


def _config(root, data, destination="baselines/j835/persistentgamedata1.dat"):
    digest = hashlib.sha256(data).hexdigest()
    config = root / "import.toml"
    config.write_text(
        f'[admission]\nbaseline_file = "{destination}"\nbaseline_sha256 = "{digest}"\n'
    )
    return config, root / destination, digest


def _zip(path, members, *, compression=ZIP_DEFLATED):
    with ZipFile(path, "w", compression) as archive:
        for entry, data in members:
            archive.writestr(entry, data)


def test_cli_dat_creates_an_independent_copy_and_can_run_twice(
    tmp_path, monkeypatch, unlocked_save
):
    root = tmp_path / "settings"
    root.mkdir(mode=0o700)
    config, target, digest = _config(root, unlocked_save)
    input_file = tmp_path / "detached.dat"
    input_file.write_bytes(unlocked_save)
    input_file.chmod(0o640)
    original = input_file.stat()
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[3]))
    command = [
        sys.executable,
        "-m",
        "isaacvision.gym.admission.import_save",
        input_file.name,
        "--config",
        str(config.relative_to(tmp_path)),
    ]
    run = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, timeout=10)
    assert run.returncode == 0, run.stderr
    assert target.name in run.stdout
    assert stat.S_IMODE(target.stat().st_mode) == 0o400
    assert target.stat().st_nlink == 1
    assert not target.samefile(input_file)
    inode = target.stat().st_ino
    os.utime(target, ns=(1, target.stat().st_mtime_ns))
    run = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, timeout=10)
    assert run.returncode == 0, run.stderr
    assert target.stat().st_ino == inode
    assert input_file.stat() == original
    assert read_baseline(target, digest) == unlocked_save


@pytest.mark.parametrize("extension", [".dat", ".zip"])
def test_first_import_prints_a_private_pin_and_leaves_the_config_untouched(
    tmp_path, monkeypatch, unlocked_save, extension
):
    profile = tmp_path / "user.toml"
    text = '[admission]\nbaseline_file="test/replica.dat"\n'
    profile.write_text(text)
    source = tmp_path / f"input{extension}"
    if extension == ".zip":
        _zip(source, [(_SLOT, unlocked_save)])
    else:
        source.write_bytes(unlocked_save)
    digest = hashlib.sha256(unlocked_save).hexdigest()
    target = tmp_path / "test/replica.dat"
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[3]))
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "isaacvision.gym.admission.import_save",
            str(source),
            "--config",
            str(profile),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=10,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == [
        f"Baseline ready: {target}",
        "[admission]",
        f'baseline_sha256 = "{digest}"',
    ]
    assert profile.read_text() == text
    assert read_baseline(target, digest) == unlocked_save
    profile.write_text(text + run.stdout.splitlines()[-1] + "\n")
    assert import_save(source, profile) == target


def test_reusing_a_baseline_parses_the_identical_bytes_only_once(
    tmp_path, monkeypatch, unlocked_save
):
    from isaacvision.gym.admission import save

    config, target, _ = _config(tmp_path, unlocked_save)
    source = tmp_path / "source.dat"
    source.write_bytes(unlocked_save)
    assert import_save(source, config) == target
    parsed = []
    parse = save._parse_save

    def track(data):
        parsed.append(data)
        return parse(data)

    monkeypatch.setattr(save, "_parse_save", track)
    assert import_save(source, config) == target
    assert parsed == [unlocked_save]


def test_zip_reads_only_the_unique_first_slot(tmp_path, unlocked_save):
    config, target, digest = _config(tmp_path, unlocked_save)
    archive = tmp_path / "detached.ZIP"
    _zip(
        archive,
        [
            ("bundle/", b""),
            ("bundle/ignored.txt", b"irrelevant"),
            (f"bundle/{_SLOT.upper()}", unlocked_save),
            ("bundle/persistentgamedata2.dat", b"not a save"),
        ],
    )
    with ZipFile(archive) as stream:
        ignored = stream.getinfo("bundle/ignored.txt").header_offset
    raw = bytearray(archive.read_bytes())
    raw[ignored] = 0  # An unread extra member has a broken local header.
    archive.write_bytes(raw)
    original = archive.stat()
    assert import_save(archive, config) == target
    assert archive.stat() == original
    assert read_baseline(target, digest) == unlocked_save
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize(
    "member",
    [
        "../ignore",
        "outer/../ignore",
        "/ignore",
        r"C:\ignore",
        "C:/ignore",
        "a//ignore",
        "a/./ignore",
        "a/. /ignore",
        "a/trailing./ignore",
        "a/\x01",
    ],
)
def test_zip_refuses_unsafe_names_even_outside_the_selected_slot(tmp_path, unlocked_save, member):
    config, target, _ = _config(tmp_path, unlocked_save)
    archive = tmp_path / "detached.zip"
    _zip(archive, [(_SLOT, unlocked_save), (member, b"ignored")])
    with pytest.raises(ValueError, match="unsafe ZIP member name"):
        import_save(archive, config)
    assert not target.parent.exists()


@pytest.mark.parametrize(
    ("members", "error"),
    [
        (("a/file", "a/FILE"), "duplicate"),
        (("a/file", "a/file/more"), "descends through a file"),
        ((f"a/{_SLOT}",), "exactly one"),
        ((f"a/rep_{_SLOT}",), "exactly one"),
    ],
)
def test_zip_refuses_duplicate_paths_and_ambiguous_slots(tmp_path, unlocked_save, members, error):
    config, target, _ = _config(tmp_path, unlocked_save)
    archive = tmp_path / "detached.zip"
    _zip(archive, [(_SLOT, unlocked_save), *((member, b"ignored") for member in members)])
    with pytest.raises(ValueError, match=error):
        import_save(archive, config)
    assert not target.parent.exists()


def test_zip_refuses_numbered_slots_other_than_one(tmp_path, unlocked_save):
    config, target, _ = _config(tmp_path, unlocked_save)
    archive = tmp_path / "detached.zip"
    _zip(archive, [("persistentgamedata2.dat", unlocked_save)])
    with pytest.raises(ValueError, match="exactly one"):
        import_save(archive, config)
    assert not target.parent.exists()


@pytest.mark.parametrize("mode", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFCHR, stat.S_IFSOCK])
def test_zip_refuses_links_and_special_files(tmp_path, unlocked_save, mode):
    config, target, _ = _config(tmp_path, unlocked_save)
    archive = tmp_path / "detached.zip"
    member = ZipInfo("not-the-save")
    member.create_system = 3
    member.external_attr = (mode | 0o700) << 16
    _zip(archive, [(_SLOT, unlocked_save), (member, b"ignored")])
    with pytest.raises(ValueError, match="link or special file"):
        import_save(archive, config)
    assert not target.parent.exists()


def test_zip_refuses_high_expansion_and_a_forged_uncompressed_length(tmp_path, unlocked_save):
    config, target, _ = _config(tmp_path, unlocked_save)
    archive = tmp_path / "detached.zip"
    _zip(archive, [(_SLOT, unlocked_save), ("high-expansion", bytes(512 * 1024))])
    with pytest.raises(ValueError, match="expansion limits"):
        import_save(archive, config)
    assert not target.parent.exists()

    _zip(archive, [(_SLOT, unlocked_save + b"extra")])
    raw = bytearray(archive.read_bytes())
    central = raw.index(b"PK\x01\x02")
    # Make the CRC and size agree with the configured save prefix only.
    for pos in (14, central + 16):
        pack_into("<I", raw, pos, crc32(unlocked_save))
        pack_into("<I", raw, pos + 8, len(unlocked_save))
    archive.write_bytes(raw)
    with pytest.raises(ValueError, match="exceeds its declared expansion"):
        import_save(archive, config)
    assert not target.parent.exists()


@pytest.mark.parametrize(("extension", "limit"), [(".dat", 4 << 20), (".zip", 8 << 20)])
def test_import_refuses_oversized_input(tmp_path, unlocked_save, extension, limit):
    config, target, _ = _config(tmp_path, unlocked_save)
    input_file = tmp_path / f"large{extension}"
    with input_file.open("wb") as stream:
        stream.truncate(limit + 1)
    with pytest.raises(ValueError, match="size limit"):
        import_save(input_file, config)
    assert not target.parent.exists()


@pytest.mark.parametrize(
    "directory",
    [
        "client/userdata/1234/250900/remote",
        "client/steamapps/compatdata/250900",
        "sync",
        "Documents/My Games/Binding of Isaac Repentance",
    ],
)
def test_import_refuses_protected_output_paths(tmp_path, unlocked_save, directory, monkeypatch):
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(tmp_path / "client"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OneDrive", str(tmp_path / "sync"))
    config, target, _ = _config(tmp_path, unlocked_save, f"{directory}/{_SLOT}")
    input_file = tmp_path / "detached.dat"
    input_file.write_bytes(unlocked_save)
    with pytest.raises(ValueError, match="outside personal cloud data"):
        import_save(input_file, config)
    assert not target.parent.exists()


@pytest.mark.parametrize(
    "directory",
    ["client/userdata", "client/cloud", "sync", "Documents/My Games/Binding of Isaac Repentance"],
)
def test_import_refuses_protected_input_paths(tmp_path, unlocked_save, directory, monkeypatch):
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(tmp_path / "client"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OneDrive", str(tmp_path / "sync"))
    config, target, _ = _config(tmp_path, unlocked_save)
    input_file = tmp_path / directory / "detached.dat"
    with pytest.raises(ValueError, match="outside personal cloud data"):
        import_save(input_file, config)
    assert not target.parent.exists()


def test_import_refuses_alias_of_private_input_before_opening(tmp_path, unlocked_save, monkeypatch):
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(tmp_path / "Steam"))
    config, target, _ = _config(tmp_path, unlocked_save)
    (tmp_path / "alias").symlink_to(tmp_path / "Steam/userdata/1234", target_is_directory=True)
    with pytest.raises(ValueError, match="outside personal cloud data"):
        import_save(tmp_path / "alias/detached.dat", config)
    assert not target.parent.exists()


def test_detached_files_can_use_unrelated_directory_names(tmp_path, unlocked_save):
    config, target, digest = _config(tmp_path, unlocked_save, f"remote/userdata/{_SLOT}")
    input_file = tmp_path / "work/OneDrive/Steam/steamapps/compatdata/detached.dat"
    input_file.parent.mkdir(parents=True)
    input_file.write_bytes(unlocked_save)
    assert import_save(input_file, config) == target
    assert read_baseline(target, digest) == unlocked_save


def test_import_rejects_sources_from_configured_game_dir(tmp_path, unlocked_save):
    config, target, _ = _config(tmp_path, unlocked_save)
    with config.open("a") as stream:
        stream.write('[paths]\ngame_dir="game"\n')
    with pytest.raises(ValueError, match="outside the game installation"):
        import_save(tmp_path / "game/detached.dat", config)
    assert not target.parent.exists()


def test_import_rechecks_baseline_target_for_reused_config(tmp_path, unlocked_save, monkeypatch):
    config, target, _ = _config(tmp_path, unlocked_save)
    settings = load_config(config)
    private = tmp_path / "sync"
    monkeypatch.setenv("OneDrive", str(private))
    private.mkdir()
    target.parents[1].symlink_to(private, target_is_directory=True)
    input_file = tmp_path / "detached.dat"
    input_file.write_bytes(unlocked_save)
    with pytest.raises(ValueError, match="outside personal cloud data"):
        import_save(input_file, settings)
    assert not list(private.iterdir())


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo", "parent-symlink"])
def test_import_refuses_unsafe_sources(tmp_path, unlocked_save, kind):
    config, target, _ = _config(tmp_path, unlocked_save)
    original = tmp_path / "original.dat"
    original.write_bytes(unlocked_save)
    input_file = tmp_path / "detached.dat"
    if kind == "symlink":
        input_file.symlink_to(original)
    elif kind == "hardlink":
        input_file.hardlink_to(original)
    elif kind == "fifo":
        os.mkfifo(input_file)
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path, target_is_directory=True)
        input_file = alias / original.name
    with pytest.raises((OSError, ValueError)):
        import_save(input_file, config)
    assert not target.parent.exists()
    assert original.read_bytes() == unlocked_save


@pytest.mark.parametrize("kind", ["different", "wrong-mode", "symlink", "hardlink"])
def test_import_never_overwrites_an_existing_destination(tmp_path, unlocked_save, kind):
    config, target, _ = _config(tmp_path, unlocked_save)
    original = tmp_path / "original.dat"
    original.write_bytes(unlocked_save)
    target.parent.mkdir(mode=0o700, parents=True)
    if kind == "symlink":
        target.symlink_to(original)
    elif kind == "hardlink":
        other = tmp_path / "other.dat"
        other.write_bytes(unlocked_save)
        other.chmod(0o400)
        target.hardlink_to(other)
    else:
        target.write_bytes(b"existing" if kind == "different" else unlocked_save)
        target.chmod(0o400 if kind == "different" else 0o444)
    entry = target.lstat()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        import_save(original, config)
    assert target.lstat().st_ino == entry.st_ino
    assert target.lstat().st_mode == entry.st_mode
    assert list(target.parent.iterdir()) == [target]


def test_import_does_not_follow_a_destination_parent_symlink(tmp_path, unlocked_save):
    config, target, _ = _config(tmp_path, unlocked_save)
    original = tmp_path / "original.dat"
    original.write_bytes(unlocked_save)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    target.parents[1].symlink_to(unrelated, target_is_directory=True)
    with pytest.raises(OSError):
        import_save(original, config)
    assert not list(unrelated.iterdir())


def test_valid_other_template_reports_its_digest_without_updating_config(tmp_path, unlocked_save):
    config, target, _ = _config(tmp_path, unlocked_save)
    original = tmp_path / "original.dat"
    data = unlocked_save[:16] + bytes(4) + unlocked_save[20:]
    original.write_bytes(data)
    initial = config.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError, match=rf'admission\.baseline_sha256 = "{digest}"'):
        import_save(original, config)
    assert config.read_bytes() == initial
    assert not target.parent.exists()


@pytest.mark.parametrize("position", [33, 3804])
def test_import_rejects_locked_achievement_and_incompatible_menu(tmp_path, unlocked_save, position):
    data = unlocked_save[:position] + b"\0\2" + unlocked_save[position + 2 :]
    config, target, _ = _config(tmp_path, data)
    original = tmp_path / "original.dat"
    original.write_bytes(data)
    with pytest.raises(ValueError, match="achievement|menu|boolean"):
        import_save(original, config)
    assert not target.parent.exists()


def test_two_concurrent_imports_converge_on_one_read_only_copy(
    tmp_path, monkeypatch, unlocked_save
):
    config, target, digest = _config(tmp_path, unlocked_save)
    original = tmp_path / "original.dat"
    original.write_bytes(unlocked_save)
    ready = Barrier(2)
    native_link = os.link

    def publish(*args, **kwargs):
        ready.wait(timeout=5)
        return native_link(*args, **kwargs)

    monkeypatch.setattr(os, "link", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: import_save(original, config), range(2)))
    assert results == [target, target]
    assert list(target.parent.iterdir()) == [target]
    assert target.stat().st_nlink == 1
    assert read_baseline(target, digest) == unlocked_save


def test_failed_write_leaves_no_partial_copy_and_can_be_retried(
    tmp_path, monkeypatch, unlocked_save
):
    config, target, digest = _config(tmp_path, unlocked_save)
    original = tmp_path / "original.dat"
    original.write_bytes(unlocked_save)

    def fail_sync(fd):
        raise OSError("simulated fsync failure")

    with monkeypatch.context() as failing:
        failing.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError, match="simulated fsync failure"):
            import_save(original, config)
    assert not list(target.parent.iterdir())
    assert import_save(original, config) == target
    assert read_baseline(target, digest) == unlocked_save

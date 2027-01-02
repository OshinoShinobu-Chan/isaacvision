from __future__ import annotations

import errno
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

from isaacvision.gym.minimap.build import build_mod

EXPECTED = {
    "minimap1.png": (128, 256),
    "minimap2.png": (256, 256),
    "minimap_icons.png": (128, 160),
    "minimap_questionmark.png": (32, 32),
}


def test_build_mod_creates_only_metadata_and_transparent_resources(tmp_path: Path) -> None:
    destination = tmp_path / "new-mod"

    result = build_mod(destination)

    assert result == destination
    assert (destination / "metadata.xml").is_file()
    ui = destination / "resources" / "gfx" / "ui"
    assert {path.name for path in ui.iterdir()} == set(EXPECTED)
    assert {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file()
    } == {"metadata.xml", *(f"resources/gfx/ui/{name}" for name in EXPECTED)}
    for name, size in EXPECTED.items():
        with Image.open(ui / name) as image:
            assert image.size == size
            assert image.mode == "RGBA"
            assert image.getchannel("A").getbbox() is None


def test_metadata_is_valid_and_identifies_the_expected_independent_mod() -> None:
    metadata = ET.parse(
        Path(__file__).parents[3] / "isaacvision/gym/minimap/metadata.xml"
    ).getroot()

    assert metadata.tag == "metadata"
    assert metadata.findtext("name") == "IsaacVision Hidden Minimap"
    assert metadata.findtext("directory") == "isaacvision_hidden_minimap"
    assert metadata.findtext("description") == (
        "Hides the compact minimap without changing other HUD elements"
    )
    assert metadata.findtext("version") == "1.0"
    assert metadata.find("visibility") is not None


def test_build_mod_refuses_existing_file_or_directory_without_modification(tmp_path: Path) -> None:
    for destination in (tmp_path / "existing-dir", tmp_path / "existing-file"):
        if destination.name.endswith("dir"):
            destination.mkdir()
            (destination / "sentinel").write_text("keep")
            before = (destination / "sentinel").read_text()
        else:
            destination.write_text("keep")
            before = destination.read_text()
        with pytest.raises(FileExistsError):
            build_mod(destination)
        if destination.is_dir():
            assert (destination / "sentinel").read_text() == before
        else:
            assert destination.read_text() == before


def test_build_mod_rejects_symlink_destination(tmp_path: Path) -> None:
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        build_mod(link)
    assert list(target.iterdir()) == []


def test_build_mod_rejects_a_cyclic_symlink(tmp_path: Path) -> None:
    link = tmp_path / "self"
    link.symlink_to(link)
    with pytest.raises(ValueError, match="symlink"):
        build_mod(link / "mod")


def test_builder_pins_the_parent_without_traversing_a_redirect(tmp_path, monkeypatch):
    target = tmp_path / "other"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(Path, "resolve", lambda *a, **kw: pytest.fail("followed a parent link"))
    with pytest.raises(ValueError, match="symlink"):
        build_mod(alias / "mod")
    assert not list(target.iterdir())
    assert build_mod(tmp_path / "local") == tmp_path / "local"


def test_build_mod_rejects_parent_segments_before_normalizing(tmp_path: Path) -> None:
    destination = tmp_path / "parent" / ".." / "unsafe"
    with pytest.raises(ValueError, match="'\\.\\.'"):
        build_mod(destination)
    assert not (tmp_path / "unsafe").exists()


@pytest.mark.parametrize(
    "private",
    [
        "steam-client/userdata",
        "synced",
        "home/Documents/My Games/Binding of Isaac Repentance",
    ],
)
def test_build_mod_rejects_cloud_and_save_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, private: str
) -> None:
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(tmp_path / "steam-client"))
    monkeypatch.setenv("OneDrive", str(tmp_path / "synced"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    parent = tmp_path / private
    parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="outside personal cloud data"):
        build_mod(parent / "isaacvision_hidden_minimap")
    assert not list(parent.iterdir())


def test_build_mod_does_not_replace_directory_created_at_publish_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import isaacvision.gym.minimap.build as module

    destination = tmp_path / "raced-mod"
    original_publish = module._publish_noreplace
    created: dict[str, int] = {}

    def create_target_then_publish(staging: Path, requested: Path, parent_fd: int) -> None:
        requested.mkdir()
        created["inode"] = requested.stat().st_ino
        original_publish(staging, requested, parent_fd)

    monkeypatch.setattr(module, "_publish_noreplace", create_target_then_publish)
    with pytest.raises(FileExistsError):
        build_mod(destination)
    assert destination.is_dir()
    assert not list(destination.iterdir())
    assert destination.stat().st_ino == created["inode"]


def test_build_mod_does_not_remove_replaced_staging_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import isaacvision.gym.minimap.build as module

    original_save = module.Image.Image.save
    replacement: dict[str, Path] = {}

    def replace_staging(
        image: Image.Image, output: object, *args: object, **kwargs: object
    ) -> object:
        output_path = Path(f"/proc/self/fd/{output.fileno()}")  # type: ignore[attr-defined]
        staging = Path(os.readlink(output_path)).parents[3]
        moved = staging.with_name(f"{staging.name}.moved")
        staging.rename(moved)
        staging.mkdir()
        (staging / "sentinel").write_text("other owner")
        replacement["path"] = staging
        return original_save(image, output, *args, **kwargs)

    monkeypatch.setattr(module.Image.Image, "save", replace_staging)
    with pytest.raises(OSError):
        build_mod(tmp_path / "replaced-stage")
    assert (replacement["path"] / "sentinel").read_text() == "other owner"


def test_build_mod_does_not_follow_replaced_ui_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import isaacvision.gym.minimap.build as module

    external = tmp_path / "external"
    external.mkdir()
    sentinel = external / "sentinel"
    sentinel.write_text("other owner")
    original_save = module.Image.Image.save
    swapped = False

    def swap_ui(image: Image.Image, output: object, *args: object, **kwargs: object) -> object:
        nonlocal swapped
        if not swapped:
            resource = Path(f"/proc/self/fd/{output.fileno()}")  # type: ignore[attr-defined]
            ui = Path(os.readlink(resource)).parent
            ui.rename(ui.with_name("ui.displaced"))
            ui.symlink_to(external, target_is_directory=True)
            swapped = True
        return original_save(image, output, *args, **kwargs)

    monkeypatch.setattr(module.Image.Image, "save", swap_ui)
    with pytest.raises(OSError):
        build_mod(tmp_path / "swapped-ui")
    stage = next(tmp_path.glob(".swapped-ui.build-*"))
    assert (stage / "resources" / "gfx" / "ui").is_symlink()
    assert sentinel.read_text() == "other owner"
    assert list((stage / "resources" / "gfx" / "ui.displaced").iterdir()) == []


def test_build_mod_cleanup_preserves_replaced_resource_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import isaacvision.gym.minimap.build as module

    def replace_then_fail(
        image: Image.Image, output: object, *args: object, **kwargs: object
    ) -> None:
        resource = Path(f"/proc/self/fd/{output.fileno()}")  # type: ignore[attr-defined]
        path = Path(os.readlink(resource))
        path.unlink()
        path.write_text("foreign")
        raise OSError("synthetic write failure")

    monkeypatch.setattr(module.Image.Image, "save", replace_then_fail)
    with pytest.raises(OSError, match="synthetic"):
        build_mod(tmp_path / "foreign-file")
    stage = next(tmp_path.glob(".foreign-file.build-*"))
    assert (stage / "resources" / "gfx" / "ui" / "minimap1.png").read_text() == "foreign"


def test_build_mod_closes_metadata_fd_when_source_open_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import isaacvision.gym.minimap.build as module

    original_open = Path.open
    original_os_open = os.open
    opened_fd: list[int] = []

    def fail_metadata_open(self: Path, *args: object, **kwargs: object) -> object:
        if self == module._METADATA:
            raise OSError("synthetic metadata read failure")
        return original_open(self, *args, **kwargs)

    def record_open(*args: object, **kwargs: object) -> int:
        fd = original_os_open(*args, **kwargs)
        opened_fd.append(fd)
        return fd

    monkeypatch.setattr(Path, "open", fail_metadata_open)
    monkeypatch.setattr(module.os, "open", record_open)
    with pytest.raises(OSError, match="metadata read"):
        build_mod(tmp_path / "metadata-failure")
    assert opened_fd
    for fd in opened_fd:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_build_mod_closes_cleanup_descriptors_after_generation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import isaacvision.gym.minimap.build as module

    def fail_save(*args: object, **kwargs: object) -> None:
        raise OSError("synthetic write failure")

    monkeypatch.setattr(module.Image.Image, "save", fail_save)
    with pytest.raises(OSError, match="synthetic"):
        build_mod(tmp_path / "fd-cleanup")
    assert not list(tmp_path.glob(".fd-cleanup.build-*"))


def test_build_mod_rejects_replaced_parent_without_writing_to_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import isaacvision.gym.minimap.build as module

    parent = tmp_path / "parent"
    parent.mkdir()
    displaced = tmp_path / "displaced"
    original_save = module.Image.Image.save
    replaced = False

    def replace_parent(
        image: Image.Image, output: object, *args: object, **kwargs: object
    ) -> object:
        nonlocal replaced
        if not replaced:
            parent.rename(displaced)
            parent.mkdir()
            (parent / "sentinel").write_text("other owner")
            replaced = True
        return original_save(image, output, *args, **kwargs)

    monkeypatch.setattr(module.Image.Image, "save", replace_parent)
    with pytest.raises(OSError, match="parent"):
        build_mod(parent / "new-mod")
    assert (parent / "sentinel").read_text() == "other owner"
    assert not (parent / "new-mod").exists()
    assert not list(displaced.iterdir())


def test_build_mod_cleans_its_temporary_content_on_generation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import isaacvision.gym.minimap.build as module

    def fail_save(*args: object, **kwargs: object) -> None:
        raise OSError("synthetic write failure")

    monkeypatch.setattr(module.Image.Image, "save", fail_save)
    destination = tmp_path / "failed-mod"
    with pytest.raises(OSError, match="synthetic"):
        build_mod(destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".failed-mod.build-*"))
    assert not (tmp_path / ".failed-mod.isaacvision-minimap.lock").exists()


@pytest.mark.parametrize("name", ["resources", "gfx", "ui"])
def test_build_cleans_directories_even_if_open_fails_after_mkdir(tmp_path, monkeypatch, name):
    open_fd = os.open

    def fail_open(path, *args, **kwargs):
        if path == name:
            raise OSError(errno.EMFILE, "too many open files")
        return open_fd(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail_open)
    with pytest.raises(OSError, match="too many open files"):
        build_mod(tmp_path / "new-mod")
    assert not list(tmp_path.iterdir())


def test_cli_builds_mod_in_requested_new_directory(tmp_path: Path) -> None:
    destination = tmp_path / "isaacvision_hidden_minimap"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "isaacvision.gym.minimap.build",
            "--output",
            str(destination),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert not result.stderr
    assert result.stdout.strip() == str(destination)
    assert (destination / "metadata.xml").is_file()


def test_cli_rejects_existing_destination_without_modification(tmp_path: Path) -> None:
    destination = tmp_path / "exists"
    destination.mkdir()
    sentinel = destination / "sentinel"
    sentinel.write_text("keep")
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "isaacvision.gym.minimap.build",
            "--output",
            str(destination),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "already exists" in result.stderr
    assert sentinel.read_text() == "keep"

"""Test private staging with a synthetic game package, without launching it."""

import errno
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.env import install, launch

_EXE = "isaac-ng.exe"
_MAIN = "resources/scripts/main.lua"
_ENUMS = "resources/scripts/enums.lua"
_SOCKET = "resources/scripts/socket/core.dll"
_ASSET = "resources/gfx/room.png"
_PLATFORM = "steam_settings/configs.app.ini"
_REQUIRED_FILES = (
    _EXE,
    "Lua5.3.3r.dll",
    "OpenAL32.dll",
    "msvcp140.dll",
    "steam_api.dll",
    "vcruntime140.dll",
    _PLATFORM,
    "steam_settings/steam_appid.txt",
)
_INPUTS = (
    *_REQUIRED_FILES,
    _MAIN,
    _ENUMS,
    _ASSET,
    "resources-dlc3/gfx/dlc.png",
    "resources.jp/items.xml",
    "resources.kr/items.xml",
)


@pytest.fixture
def package(tmp_path, monkeypatch):
    source = tmp_path / "source"
    for name in _INPUTS:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"synthetic file: {name}".encode())
    project = tmp_path / "project"
    project.mkdir()
    bootstrap = project / "main.lua"
    bootstrap.write_bytes(b"synthetic project bootstrap")
    monkeypatch.setattr(install, "_PROJECT_MAIN", bootstrap)
    socket = tmp_path / "external-core.dll"
    socket.write_bytes(b"synthetic LuaSocket")
    paths = install.Paths(
        game_dir=source,
        luasocket=socket,
        wine="unused",
        wineserver=None,
        xvfb="unused",
        temp_dir=tmp_path,
        action_report=tmp_path / "unused-report",
        build_dir=tmp_path / "unused-build",
        toolchain_bin=None,
        box64=None,
        wine_home=None,
        x86_lib_dir=None,
    )
    return SimpleNamespace(paths=paths, bootstrap=bootstrap, target=tmp_path / "game")


def _assert_no_output(target):
    assert not target.exists()
    assert not list(target.parent.glob(".isaacvision-game-*"))


def test_staging_never_copies_a_private_socket_module(package, tmp_path, monkeypatch):
    steam_root = tmp_path / "steam-client"
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(steam_root))
    path = steam_root / "userdata" / "socket.dll"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"private module")
    with pytest.raises(ValueError, match="personal cloud"):
        install.stage_game(package.target, replace(package.paths, luasocket=path))
    _assert_no_output(package.target)


@pytest.mark.parametrize("force_copy", [False, True], ids=["normal", "no-reflink"])
def test_stage_complete_independent_package(package, monkeypatch, force_copy):
    paths, target = package.paths, package.target
    source = paths.game_dir
    (source / "mods").symlink_to(target, target_is_directory=True)
    os.mkfifo(source / "data")
    (source / "persistentgamedata1.dat").write_bytes(b"private")
    (source / "steam_settings/other-setting.txt").write_bytes(b"private")
    before = {name: (source / name).read_bytes() for name in _INPUTS}

    def unsupported(*args):
        raise OSError(errno.EXDEV, "no reflink")

    if force_copy:
        monkeypatch.setattr(install.fcntl, "ioctl", unsupported)
    assert install.stage_game(target, paths) is None

    assert {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()} == {
        *_INPUTS,
        _SOCKET,
    }
    assert not any(path.is_symlink() for path in target.rglob("*"))
    assert target.stat().st_mode & 0o777 == 0o700
    for name in ("mods", "data"):
        assert (target / name).is_dir()
        assert not list((target / name).iterdir())
    for name, original in before.items():
        path = target / name
        expected = package.bootstrap.read_bytes() if name == _MAIN else original
        assert path.read_bytes() == expected
        assert not path.samefile(source / name)
        path.write_bytes(b"private edit")
        assert (source / name).read_bytes() == original
    assert (target / _SOCKET).read_bytes() == paths.luasocket.read_bytes()
    assert not (target / _SOCKET).samefile(paths.luasocket)
    assert not (target / _MAIN).samefile(package.bootstrap)
    assert not list(target.parent.glob(".isaacvision-game-*"))


def test_accept_changed_bytes_and_resource_tree_shape(package):
    source = package.paths.game_dir
    changed = {
        _EXE: b"different executable",
        "steam_api.dll": b"different DLL",
        _PLATFORM: b"custom configuration",
        _ASSET: b"replacement asset",
        "resources/scripts/extra.lua": b"new resource",
    }
    for name, data in changed.items():
        (source / name).write_bytes(data)
    removed = (_ENUMS, "resources.jp/items.xml", "resources.kr/items.xml")
    for name in removed:
        (source / name).unlink()

    install.stage_game(package.target, package.paths)
    for name, data in changed.items():
        assert (package.target / name).read_bytes() == data
    for name in removed:
        assert not (package.target / name).exists()


def test_existing_resource_socket_is_replaced_only_in_private_copy(package):
    source_socket = package.paths.game_dir / _SOCKET
    source_socket.parent.mkdir(parents=True)
    source_socket.write_bytes(b"original package socket")

    install.stage_game(package.target, package.paths)
    staged_socket = package.target / _SOCKET
    assert staged_socket.read_bytes() == package.paths.luasocket.read_bytes()
    assert not staged_socket.samefile(package.paths.luasocket)
    assert source_socket.read_bytes() == b"original package socket"


@pytest.mark.parametrize(
    "name",
    [
        *_REQUIRED_FILES,
        "steam_settings",
        "resources",
        "resources/scripts",
        "resources-dlc3",
        "resources.jp",
        "resources.kr",
    ],
)
def test_missing_required_package_entry_is_rejected(package, name):
    path = package.paths.game_dir / name
    path.rename(package.target.parent / "omitted")

    with pytest.raises(FileNotFoundError):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


def test_missing_external_socket_is_rejected(package):
    package.paths.luasocket.unlink()
    with pytest.raises(FileNotFoundError):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


def test_scene_module_is_installed_only_in_a_prepared_session(package):
    scene = package.bootstrap.with_name("iv_scene.lua")
    with pytest.raises(FileNotFoundError):
        install.stage_game(package.target, package.paths, scenario=True)
    _assert_no_output(package.target)
    scene.write_text("return {test=true}")
    install.stage_game(package.target, package.paths, scenario=True)
    dest = package.target / "resources/scripts/iv_scene.lua"
    assert dest.read_bytes() == scene.read_bytes()
    assert not dest.samefile(scene)
    assert not (package.paths.game_dir / "resources/scripts/iv_scene.lua").exists()


@pytest.mark.parametrize("fault", ["symlink", "hardlink", "fifo", "empty", "oversize"])
@pytest.mark.parametrize("name", [_ASSET, "external"])
def test_reject_invalid_staging_file(package, fault, name):
    if name == "external":
        path = package.paths.luasocket
        limit = install._SOCKET_LIMIT
    else:
        path = package.paths.game_dir / name
        limit = install._RESOURCE_FILE_LIMIT
    original = package.target.parent / "unused"
    path.rename(original)
    if fault == "symlink":
        path.symlink_to(original)
    elif fault == "hardlink":
        path.hardlink_to(original)
    elif fault == "fifo":
        os.mkfifo(path)
    elif fault in ("empty", "oversize"):
        with path.open("wb") as stream:
            stream.truncate(limit + 1 if fault == "oversize" else 0)

    with pytest.raises(ValueError):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


@pytest.mark.parametrize("name", ["", "steam_settings", "resources", "resources/gfx"])
def test_reject_linked_source_directories(package, name):
    path = package.paths.game_dir / name
    original = package.target.parent / "moved"
    path.rename(original)
    path.symlink_to(original, target_is_directory=True)

    with pytest.raises(ValueError):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


@pytest.mark.parametrize("kind", ["inside-source", "linked-parent", "same-as-bootstrap"])
def test_reject_ambiguous_socket_selection(package, kind):
    core = package.paths.luasocket
    if kind == "inside-source":
        core = package.paths.game_dir / "core.dll"
        core.write_bytes(b"ignored input")
    elif kind == "linked-parent":
        alias = core.parent / "alias"
        alias.symlink_to(core.parent, target_is_directory=True)
        core = alias / core.name
    else:
        core = package.bootstrap
    with pytest.raises(ValueError):
        install.stage_game(package.target, replace(package.paths, luasocket=core))
    _assert_no_output(package.target)


@pytest.mark.parametrize(
    ("constant", "limit", "message"),
    [
        ("_RUNTIME_ENTRY_LIMIT", 8, "too many entries"),
        ("_RUNTIME_BYTES_LIMIT", 128, "total byte limit"),
        ("_RESOURCE_DEPTH_LIMIT", 0, "too deep"),
    ],
)
def test_reject_package_over_resource_budget(package, monkeypatch, constant, limit, message):
    monkeypatch.setattr(install, constant, limit)
    with pytest.raises(ValueError, match=message):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


def test_reject_input_replaced_during_copy(package, monkeypatch):
    copy_data = install._copy_data

    def replace_original(original, staged, size, name):
        copy_data(original, staged, size, name)
        if name == _ASSET:
            source = package.paths.game_dir / name
            new = source.with_name("new")
            new.write_bytes(source.read_bytes())
            new.replace(source)

    monkeypatch.setattr(install, "_copy_data", replace_original)
    with pytest.raises(ValueError, match="input changed"):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


def test_reject_replaced_source_root(package, monkeypatch):
    stage_runtime = install._stage_runtime

    def replace_source_root(source, staged):
        stage_runtime(source, staged)
        root = package.paths.game_dir
        root.rename(root.with_name("moved"))
        root.mkdir()

    monkeypatch.setattr(install, "_stage_runtime", replace_source_root)
    with pytest.raises(ValueError, match="directory was replaced"):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


def test_reject_silent_short_copy(package, monkeypatch):
    copy_data = install._copy_data

    def short_copy(original, staged, size, name):
        if name == _ASSET:
            staged.write(original.read(size - 1))
        else:
            copy_data(original, staged, size, name)

    monkeypatch.setattr(install, "_copy_data", short_copy)
    with pytest.raises(ValueError, match="changed size"):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


def test_partial_copy_error_is_cleaned_up(package, monkeypatch):
    copy_data = install._copy_data

    def disk_full(original, staged, size, name):
        if name == _ASSET:
            staged.write(b"partial")
            raise OSError(errno.ENOSPC, "no staging space")
        copy_data(original, staged, size, name)

    monkeypatch.setattr(install, "_copy_data", disk_full)
    with pytest.raises(OSError, match="no staging space"):
        install.stage_game(package.target, package.paths)
    _assert_no_output(package.target)


@pytest.mark.parametrize("alias", [False, True], ids=["direct", "symlink"])
def test_never_create_output_inside_original(package, alias):
    source = package.paths.game_dir
    destination = source
    if alias:
        destination = package.target.parent / "alias"
        destination.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError):
        install.stage_game(destination / "staged", package.paths)
    _assert_no_output(source / "staged")


def test_target_existing_at_publish_is_preserved(package, monkeypatch):
    publish = install._publish

    def concurrent_publish(parent, staged, name):
        package.target.mkdir()
        publish(parent, staged, name)

    monkeypatch.setattr(install, "_publish", concurrent_publish)
    with pytest.raises(FileExistsError):
        install.stage_game(package.target, package.paths)
    assert not list(package.target.iterdir())
    assert not list(package.target.parent.glob(".isaacvision-game-*"))


def test_two_private_copies_can_stage_in_parallel(package):
    first = package.target
    second = first.with_name("second")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(install.stage_game, target, package.paths) for target in (first, second)
        ]
        for job in jobs:
            job.result(timeout=5)
    assert not (first / _ASSET).samefile(second / _ASSET)
    (first / _ASSET).write_bytes(b"private edit")
    assert (second / _ASSET).read_bytes() == (package.paths.game_dir / _ASSET).read_bytes()


def test_launch_stages_mod_only_in_hidden_instance_and_keeps_original_untouched(package):
    hidden = replace(load_config(DEFAULT_CONFIG), paths=package.paths)
    native = hidden.with_minimap(False)
    assert hidden.paths.action_report == package.paths.action_report
    original = {name: (package.paths.game_dir / name).read_bytes() for name in _INPUTS}
    native_root = package.target.parent / "native-instance"
    hidden_root = package.target.parent / "hidden-instance"
    native_root.mkdir(mode=0o700)
    hidden_root.mkdir(mode=0o700)

    launch._stage(native_root, native)
    launch._stage(hidden_root, hidden)

    mod_rel = Path("mods/isaacvision_hidden_minimap")
    assert not (native_root / "game" / mod_rel).exists()
    mod = hidden_root / "game" / mod_rel
    expected_files = {
        "metadata.xml",
        "resources/gfx/ui/minimap1.png",
        "resources/gfx/ui/minimap2.png",
        "resources/gfx/ui/minimap_icons.png",
        "resources/gfx/ui/minimap_questionmark.png",
    }
    assert {path.relative_to(mod).as_posix() for path in mod.rglob("*") if path.is_file()} == (
        expected_files
    )
    for image_path in mod.rglob("*.png"):
        with Image.open(image_path) as image:
            assert image.mode == "RGBA"
            assert image.getbbox() is None
    for root in (native_root, hidden_root):
        assert (root / "game" / _EXE).read_bytes() == original[_EXE]
        assert not (root / "game" / _EXE).samefile(package.paths.game_dir / _EXE)
    assert {name: (package.paths.game_dir / name).read_bytes() for name in _INPUTS} == original


def test_launch_build_failure_removes_only_the_new_instance(package, monkeypatch):
    config = replace(load_config(DEFAULT_CONFIG), paths=package.paths).with_minimap(True)
    before = set(config.paths.temp_dir.iterdir())
    monkeypatch.setattr(launch, "wine_commands", lambda cfg: ("wine", ["wineserver"]))
    monkeypatch.setattr(launch, "require_support", lambda: None)
    monkeypatch.setattr(
        launch, "_pinned_save", lambda cfg: nullcontext((b"synthetic", 1, "a" * 64))
    )
    monkeypatch.setattr(launch, "guarded_wine", lambda *a, **kw: pytest.fail("started Wine"))

    def fail_build(destination):
        assert destination.parent.is_dir()
        assert destination.is_relative_to(config.paths.temp_dir)
        assert not destination.is_relative_to(config.paths.game_dir)
        raise OSError("synthetic mod build failure")

    monkeypatch.setattr(launch, "build_mod", fail_build)
    with (
        pytest.raises(OSError, match="synthetic mod build failure"),
        launch.open_comparison(config=config, control="keyboard"),
    ):
        pytest.fail("started a session without the requested Mod")
    assert set(config.paths.temp_dir.iterdir()) == before
    assert not launch._SESSION_LOCK.locked()
    assert (package.paths.game_dir / _EXE).is_file()

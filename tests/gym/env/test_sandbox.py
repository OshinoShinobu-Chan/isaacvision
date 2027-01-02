"""Exercise the Linux process guard on synthetic data and loopback sockets only."""

import os
import socket
import stat
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.env import sandbox


def test_private_wineserver_directory_is_unique_and_does_not_reuse_existing(tmp_path):
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    parent = tmp_path / "wine"
    parent.mkdir(mode=0o700)
    with sandbox._server_directory(prefix, parent) as server:
        assert server.is_dir() and stat.S_IMODE(server.stat().st_mode) == 0o700
        assert server.parent == parent
        other = parent / "other-instance"
        other.mkdir()
        (server / "lock").touch()
        with pytest.raises(FileExistsError), sandbox._server_directory(prefix, parent):
            pytest.fail("an existing Wine server was reused")
    assert not server.exists()
    assert other.is_dir()


def test_rejects_untrusted_server_root(tmp_path):
    parent = tmp_path / "wine"
    parent.mkdir()
    parent.chmod(0o777)
    for existing in (parent, tmp_path / "alias"):
        if existing != parent:
            existing.symlink_to(parent, target_is_directory=True)
        with pytest.raises(ValueError), sandbox._server_directory(tmp_path, existing):
            pytest.fail("unexpectedly used an unsafe Wine server root")
    assert not list(parent.iterdir())


def test_guard_does_not_silently_allow_an_old_or_disabled_kernel(monkeypatch):
    monkeypatch.setattr(sandbox, "_abi", lambda: 3)
    with pytest.raises(OSError, match="Landlock"):
        sandbox.require_support()


@pytest.mark.parametrize("sub", ["lib", "share"])
@pytest.mark.parametrize(
    "destination", ["Documents/My Games/Binding of Isaac Repentance", "backup"]
)
def test_wine_runtime_subtrees_cannot_grant_read_access_outside_the_install(
    tmp_path, sub, destination
):
    wine = tmp_path / "wine"
    binary = wine / "bin/wine"
    binary.parent.mkdir(parents=True)
    binary.touch()
    personal = tmp_path / destination
    personal.mkdir(parents=True)
    (wine / sub).symlink_to(personal, target_is_directory=True)
    with pytest.raises(ValueError, match="runtime|personal"):
        sandbox._runtime_files(load_config(DEFAULT_CONFIG).paths, binary, binary)


def test_arm_wrapper_rejects_a_private_library_root_even_with_a_clean_wine(tmp_path, monkeypatch):
    wrapper = DEFAULT_CONFIG.parent / "tools/wine-arm64"
    private = tmp_path / "steam-client/userdata"
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(private.parent))
    private.mkdir(parents=True)
    libraries = tmp_path / "libraries"
    libraries.symlink_to(private, target_is_directory=True)
    paths = replace(
        load_config(DEFAULT_CONFIG).paths,
        box64=wrapper,
        wine_home=tmp_path,
        x86_lib_dir=libraries,
    )
    with pytest.raises(ValueError, match="personal"):
        sandbox._runtime_files(paths, wrapper, wrapper)


def test_runtime_directory_cannot_grant_wine_access_to_the_read_only_baseline(tmp_path):
    # This checks path selection before any guarded process is launched.
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    binary = tmp_path / "wine/bin/wine"
    binary.parent.mkdir(parents=True)
    binary.touch()
    slot = tmp_path / "wine/share/baseline.dat"
    slot.parent.mkdir()
    slot.write_bytes(b"baseline")
    paths = load_config(DEFAULT_CONFIG).paths
    with (
        pytest.raises(ValueError, match="baseline"),
        sandbox.guarded_wine(root, paths, str(binary), [str(binary)], 12345, baseline=slot),
    ):
        pytest.fail("the source slot would be readable by Wine")
    assert not (root / "prefix").exists()


@pytest.mark.local_kernel
def test_real_guard_is_inherited_by_child_and_protects_sibling_data(tmp_path):
    sandbox.require_support()
    root = tmp_path / "instance"
    root.mkdir(mode=0o700)
    protected = tmp_path / "personal"
    protected.write_bytes(b"original")
    (root / "indirect").symlink_to(protected)
    probe = """
import errno, os, socket, sys
from pathlib import Path
p, one, two = sys.argv[1:]
Path('owned').write_bytes(b'ok')
for fn in [lambda:Path(p).read_bytes(), lambda:Path(p).write_bytes(b'bad'),
           lambda:Path('indirect').write_bytes(b'bad'), lambda:Path(p).unlink(),
            lambda:os.link(p,'other'), lambda:Path(p).rename('stolen'),
            lambda:socket.socket(socket.AF_NETLINK,socket.SOCK_RAW,socket.NETLINK_ROUTE),
            lambda:socket.socket(socket.AF_INET,socket.SOCK_DGRAM),
           lambda:socket.create_connection(('127.0.0.1',int(two)),timeout=1)]:
    try:
        fn()
    except OSError as exc:
        # Landlock denies cross-domain REFER with EXDEV, other rights with EACCES.
        if exc.errno == errno.EACCES or (exc.errno == errno.EXDEV and exc.filename == p):
            continue
        raise
    raise AssertionError('unconfined child')
with socket.create_connection(('127.0.0.1',int(one)),timeout=1) as conn:
    conn.sendall(b'private')
"""
    binary = str(Path(sys.executable).resolve())
    with socket.socket() as one, socket.socket() as two:
        for listener in (one, two):
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(1)
        port = one.getsockname()[1]
        with sandbox.guarded_wine(
            root, load_config(DEFAULT_CONFIG).paths, binary, [binary], port
        ) as (cmd, stop):
            assert cmd == stop
            subprocess.run(
                [
                    *cmd,
                    "-ISB",
                    "-c",
                    "import os,sys; os.execv(sys.argv[1],sys.argv[1:])",
                    binary,
                    "-ISB",
                    "-c",
                    probe,
                    str(protected),
                    str(port),
                    str(two.getsockname()[1]),
                ],
                cwd=root,
                check=True,
                timeout=10,
                env={"PATH": os.defpath, "HOME": str(root)},
            )
            with one.accept()[0] as conn:
                assert conn.recv(10) == b"private"
    assert protected.read_bytes() == b"original"
    assert (root / "owned").read_bytes() == b"ok"

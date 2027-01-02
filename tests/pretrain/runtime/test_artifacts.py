import os
from hashlib import sha256
from multiprocessing import Pipe

import pytest

from isaacvision.pretrain.runtime.artifacts import digest, new_directory, publish, read_json


def test_outputs_are_exclusive_and_validated_before_publication(tmp_path):
    root = new_directory(tmp_path, "trial")
    assert root.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        new_directory(tmp_path, "trial")
    generated = new_directory(tmp_path)
    assert generated.parent == tmp_path and len(generated.name) == 20
    assert bytes.fromhex(generated.name).hex() == generated.name
    target = root / "record.json"
    assert (
        publish(target, dict(value=1))
        == digest(dict(value=1))
        == sha256(target.read_bytes()).hexdigest()
    )
    assert target.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        publish(target, dict(value=2))
    with pytest.raises(ValueError):
        publish(root / "bad.json", dict(value=float("inf")))
    assert list(root.iterdir()) == [target]
    assert target.read_bytes() == b'{"value":1}\n'
    assert read_json(target, expected=digest(dict(value=1))) == dict(value=1)
    with pytest.raises(ValueError, match="size"):
        read_json(target, limit=4)
    with pytest.raises(ValueError, match="hash"):
        read_json(target, expected=digest(dict(value=2)))
    target.write_bytes(b'{"value":1,"value":1}\n')
    with pytest.raises(ValueError, match="canonical"):
        read_json(target)


def test_do_not_follow_aliases_or_write_personal_data(tmp_path, monkeypatch):
    (tmp_path / "alias").symlink_to(tmp_path)
    steam_root = tmp_path / "steam-client"
    cloud_root = tmp_path / "synced"
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(steam_root))
    monkeypatch.setenv("OneDrive", str(cloud_root))
    for parent in (tmp_path / "alias", steam_root / "userdata", cloud_root):
        with pytest.raises(ValueError):
            new_directory(parent)


def test_refusing_a_directory_does_not_leak_an_open_descriptor(tmp_path):
    before = len(os.listdir("/proc/self/fd"))
    with pytest.raises(ValueError, match="ordinary"):
        read_json(tmp_path)
    assert len(os.listdir("/proc/self/fd")) == before


@pytest.mark.parametrize("missing", [None, False, "", ...])
def test_an_explicit_digest_from_evidence_cannot_disable_the_binding(tmp_path, missing):
    path = tmp_path / "trace.json"
    publish(path, {"step": 1})
    assert read_json(path) == {"step": 1}
    with pytest.raises(ValueError, match="hash"):
        read_json(path, expected=missing)


def test_worker_cannot_send_an_unbound_read_as_a_receipt(tmp_path):
    from isaacvision.pretrain.runtime.artifacts import NO_DIGEST

    path = tmp_path / "trial.opening.json"
    checksum = publish(path, {"step": 1})
    reader, writer = Pipe(duplex=False)
    with reader, writer:
        writer.send(("opening", checksum))
        assert read_json(path, expected=reader.recv()[1]) == {"step": 1}
        writer.send(("opening", NO_DIGEST))
        with pytest.raises(ValueError, match="hash"):
            read_json(path, expected=reader.recv()[1])

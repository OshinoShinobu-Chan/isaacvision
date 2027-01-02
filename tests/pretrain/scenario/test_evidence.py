from hashlib import blake2b

import numpy as np
import pytest
from PIL import Image

from isaacvision.pretrain.scenario import evidence


def test_image_budget_and_exclusive_write(tmp_path):
    rgb = np.zeros((480, 854, 3), np.uint8)
    write = evidence.frame_writer(tmp_path, budget_bytes=2 << 20)
    write("initial", rgb)
    path = tmp_path / "initial.png"
    with Image.open(path) as image:
        assert np.array_equal(image, rgb)
    with pytest.raises(FileExistsError):
        write("initial", rgb)
    limited = evidence.frame_writer(tmp_path, budget_bytes=path.stat().st_size)
    limited("one", rgb)
    with pytest.raises(ValueError, match="budget"):
        limited("two", rgb)
    assert not (tmp_path / "two.png").exists()
    alias = tmp_path / "00-0-001.png"
    alias.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        write("00-0-001", rgb)
    assert not alias.exists()


def test_decode_uses_the_same_bounded_open_file_after_path_replacement(tmp_path, monkeypatch):
    rgb = np.zeros((480, 854, 3), np.uint8)
    evidence.frame_writer(tmp_path, budget_bytes=2 << 20)("frame", rgb)
    path = tmp_path / "frame.png"
    source = Image.open

    def replace_before_decode(stream, **kwargs):
        path.unlink()
        path.write_bytes(b"a different image")
        return source(stream, **kwargs)

    monkeypatch.setattr(Image, "open", replace_before_decode)
    with pytest.raises(ValueError, match="does not match"):
        evidence.verify_frame(path, {"rgb": "0" * 32}, geometry=False)


def test_retained_images_must_be_bounded_single_frame_rgb_files(tmp_path):
    path = tmp_path / "frame.png"
    a = Image.new("RGB", (854, 480))
    b = Image.new("RGB", (854, 480), "red")
    a.save(path, save_all=True, append_images=[b])
    with pytest.raises(ValueError, match="format"):
        evidence.verify_frame(path, {}, geometry=False)
    a.convert("RGBA").save(path)
    with pytest.raises(ValueError, match="format"):
        evidence.verify_frame(path, {}, geometry=False)
    path.write_bytes(b"a" * ((2 << 20) + 1))
    with pytest.raises(ValueError, match="oversized"):
        evidence.verify_frame(path, {}, geometry=False)
    alias = tmp_path / "alias.png"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="local artifact"):
        evidence.verify_frame(alias, {}, geometry=False)


def test_replay_recomputes_bound_digits_and_geometry(tmp_path, monkeypatch):
    rgb = np.zeros((480, 854, 3), np.uint8)
    evidence.frame_writer(tmp_path, budget_bytes=2 << 20)("frame", rgb)
    row = dict(
        rgb=blake2b(rgb, digest_size=16).hexdigest(),
        hud={"keys": 1},
        pixels={"coin": [100, 55]},
    )

    def digits(rgb):
        assert not rgb.any()
        return {"keys": 1}

    monkeypatch.setattr(evidence, "read_hud", digits)
    monkeypatch.setattr(evidence, "visual_start", lambda rgb, hud: {"coin": (100, 55)})
    path = tmp_path / "frame.png"
    evidence.verify_frame(path, row, geometry=True)
    for override in (dict(hud={"keys": 0}), dict(pixels={}), dict(rgb="a" * 32)):
        with pytest.raises(ValueError, match="RGB"):
            evidence.verify_frame(path, dict(row, **override), geometry=True)
    with pytest.raises(ValueError, match="RGB"):
        evidence.verify_frame(path, row, geometry=False)
    evidence.verify_frame(path, dict(row, pixels={}), geometry=False)
    bad_path = tmp_path / "wrong-size.png"
    Image.fromarray(np.zeros((479, 854, 3), np.uint8)).save(bad_path)
    with pytest.raises(ValueError, match="RGB"):
        evidence.verify_frame(bad_path, row, geometry=False)
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="RGB"):
        evidence.verify_frame(path, row, geometry=False)

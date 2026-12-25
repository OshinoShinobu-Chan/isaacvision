"""Activation records and exclusive, verified file publication on Windows."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid
from collections.abc import Callable

from .aspect import WINDOW_SIZES
from .validation import file_id, sha256

RECORD_VERSION = 1


def window_size_of(config: dict) -> str:
    """Return the validated window-size choice stored in an activation record.

    Notes:
        Records written before V10 have no ``window_size`` key and default to
        ``keep``. Only canonical keys in :data:`aspect.WINDOW_SIZES` are valid;
        an out-of-schema value is rejected instead of being applied.
    """
    value = config.get("window_size", "keep")
    if not isinstance(value, str) or value not in WINDOW_SIZES:
        raise RuntimeError("安装记录中的窗口尺寸配置无效，请点击「安装并启动」核对并重装。")
    return value


def read_binding(root: Path, bundle: Path, *, uninstall: bool = False) -> dict:
    """Validate this copy's activation before launch or cleanup.

    Unversioned records require the same directory binding. A missing worker
    is allowed only when retrying cleanup after an interrupted uninstall.
    """
    config = read_records(root, allow_partial=uninstall)
    if Path(config["bundle"]) != bundle.resolve():
        raise RuntimeError("采集已绑定到其他目录。请从原安装目录运行 IsaacVision.exe。")
    return config


def read_records(root: Path, *, allow_partial: bool = False) -> dict:
    """Validate activation records independently of the calling bundle.

    Only cleanup and explicitly confirmed repair may accept missing pointer
    files. A present pointer must agree with the manifest. Invalid window
    sizes are rejected for normal operation, but ignored during cleanup so an
    uninstall or repair can still recover the installation.
    """
    try:
        manifest = root / "install.json"
        worker = root / "worker.txt"
        log = root / "logpath.txt"
        if any(os.path.lexists(p) and not file_id(p) for p in (manifest, worker, log)):
            raise ValueError
        config = json.loads(manifest.read_text("utf-8"))
        if not isinstance(config, dict):
            raise ValueError
        version = config.get("record_version", 0)
        if type(version) is not int or version not in (0, RECORD_VERSION):
            raise ValueError
        installed = Path(config["bundle"])
        game = Path(config["game_dir"])
        if (not game.is_absolute() or not installed.is_absolute()
                or not isinstance(config.get("sidecars", {}), dict)):
            raise ValueError
        if not allow_partial or os.path.lexists(worker):
            if Path(worker.read_text("utf-8").strip()) != installed / "IsaacVision.exe":
                raise ValueError
        if not allow_partial or version == RECORD_VERSION:
            if (config.get("single_player_consent") is not True
                    or config.get("codec") not in ("hevc", "lossless")
                    or not Path(config["log_path"]).is_absolute()):
                raise ValueError
        if not allow_partial or os.path.lexists(log):
            if Path(log.read_text("utf-8").strip()) != Path(config["log_path"]):
                raise ValueError
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("未找到完整的启用记录，请核对原安装目录和安装记录。") from exc
    if not allow_partial:
        window_size_of(config)
    return config


def _publish_new(staged: Path, destination: Path) -> None:
    if os.name == "nt":
        staged.rename(destination)
    else:
        os.link(staged, destination)


def copy_new(source: Path, destination: Path) -> None:
    """Stage on the destination volume; Windows rename never replaces a competing file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=destination.parent, prefix=".iv-new-")
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as dst, source.open("rb") as src:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        if sha256(staged) != sha256(source):
            raise OSError(f"复制校验失败：{destination}")
        _publish_new(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def write_text_atomic(path: Path, text: str, *, replace: bool = False) -> None:
    """Publish a complete UTF-8 file; replacement requires explicit ownership."""
    fd, name = tempfile.mkstemp(prefix=".iv-", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            staged.replace(path)
        else:
            _publish_new(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def enable_capture(root: Path, base: Path, game_dir: Path, log_path: Path,
                   codec: str, mode: str, sidecars: dict) -> None:
    """Publish the worker last and roll back only our own activation records."""
    config = {
        "record_version": RECORD_VERSION, "game_dir": str(game_dir), "bundle": str(base),
        "log_path": str(log_path), "codec": codec, "window_size": "keep",
        "sidecars": sidecars, "reshade_mode": mode, "single_player_consent": True,
    }
    written = {}
    try:
        for name, text in (
            ("install.json", json.dumps(config, ensure_ascii=False, indent=2)),
            ("logpath.txt", str(log_path)),
            ("worker.txt", str(base / "IsaacVision.exe")),
        ):
            path = root / name
            write_text_atomic(path, text + "\n")
            written[path] = file_id(path)
    except BaseException:
        for path, identity in reversed(written.items()):
            if identity and file_id(path) == identity:
                path.unlink()
        raise


def preserve(path: Path, known: dict, retained: list[str],
             confirm_backup: Callable[[Path], bool] | None = None) -> None:
    """Rename only known sidecars or a file explicitly approved by the user."""
    if not os.path.lexists(path):
        return
    identity = file_id(path)
    approved = bool(identity and identity == known.get(path.name))
    if not approved and identity and path.name in known and confirm_backup:
        approved = confirm_backup(path)
    if approved and identity == file_id(path):
        moved = path.with_name(f"{path.name}.IsaacVision-{uuid.uuid4().hex[:10]}.bak")
        path.rename(moved)
        path = moved
    retained.append(str(path))

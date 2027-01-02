"""Filesystem isolation at the point of reading or publishing local resources."""

import os
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from io import BufferedReader
from pathlib import Path
from stat import S_ISREG

_SAVE_TITLES = {
    "binding of isaac afterbirth",
    "binding of isaac afterbirth+",
    "binding of isaac rebirth",
    "binding of isaac repentance",
    "binding of isaac repentance+",
}


def _declared(*variables: str) -> Iterator[Path]:
    """Only an absolute environment value identifies a specific location."""
    for variable in variables:
        value = os.environ.get(variable)
        if value and os.path.isabs(value):
            yield Path(value)


def _locations(*roots: Path) -> Iterator[Path]:
    """Include the current targets of relocated directories without scanning their contents."""
    for root in roots:
        yield root
        if os.path.lexists(root):
            target = Path(os.path.realpath(root))
            if target != root:
                yield target


def is_private_path(path: Path) -> bool:
    """Protect known data locations, never a directory name in an arbitrary workspace."""
    home = Path.home()
    private = _declared(
        "OneDrive", "OneDriveConsumer", "OneDriveCommercial", "STEAM_COMPAT_DATA_PATH"
    )
    if any(
        path.is_relative_to(root) for root in _locations(home / "Library/CloudStorage", *private)
    ):
        return True
    data = (home / ".local/share", *_declared("XDG_DATA_HOME"))
    for root in _locations(
        *data, home / "Documents/My Games", home / "Library/Application Support"
    ):
        if path.is_relative_to(root):
            parts = path.relative_to(root).parts
            if parts and parts[0].casefold().removeprefix("the ") in _SAVE_TITLES:
                return True
    for prefix in _locations(home / ".wine", *_declared("WINEPREFIX")):
        users = prefix / "drive_c/users"
        if path.is_relative_to(users):
            parts = path.relative_to(users).parts
            if (
                len(parts) >= 4
                and parts[1:3] in (("Documents", "My Games"), ("My Documents", "My Games"))
                and parts[3].casefold().removeprefix("the ") in _SAVE_TITLES
            ):
                return True
    for client in (
        *(root / "Steam" for root in data),
        home / ".steam/steam",
        home / ".steam/root",
        home / ".steam/debian-installation",
        home / ".var/app/com.valvesoftware.Steam/.local/share/Steam",
        *_declared("STEAM_COMPAT_CLIENT_INSTALL_PATH"),
    ):
        if any(
            path.is_relative_to(root)
            for root in _locations(
                client / "userdata", client / "cloud", client / "steamapps/compatdata/250900"
            )
        ):
            return True
    return False


def nonprivate_path(path: Path) -> Path:
    """Check an absolute spelling for readers that refuse links at every component."""
    absolute = path.absolute()
    if is_private_path(absolute):
        raise ValueError(f"path must be outside personal cloud data directories: {path}")
    return absolute


def resolve_nonprivate_path(
    path: Path, *, strict: bool = False, game_dir: Path | None = None
) -> Path:
    """Check the supplied location before following links, then check any different target."""
    absolute = nonprivate_path(path)
    try:
        resolved = absolute.resolve(strict=strict)
    except RuntimeError as exc:  # Python 3.12 reports cyclic symlinks as RuntimeError.
        raise ValueError(f"symlink loop in path: {path}") from exc
    if resolved != absolute and is_private_path(resolved):
        raise ValueError(f"path must be outside personal cloud data directories: {path}")
    if game_dir is not None and (
        absolute.is_relative_to(game_dir) or resolved.is_relative_to(game_dir.resolve())
    ):
        raise ValueError(f"path must be outside the game installation: {path}")
    return resolved


def checked_path(path: Path) -> Path:
    """Reject private data, symlinks and ambiguous local artifact paths before opening."""
    path = path.absolute()
    if resolve_nonprivate_path(path) != path:
        raise ValueError("expected a real local artifact path")
    return path


@contextmanager
def open_regular(path: Path) -> Generator[tuple[BufferedReader, os.stat_result]]:
    """Open the selected local target without following a link or waiting on a pipe."""
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not S_ISREG(info.st_mode):
            raise ValueError(f"expected an ordinary file: {path}")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream, info
    finally:
        os.close(fd)

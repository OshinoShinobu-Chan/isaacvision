"""Read bounded TOML overlays using only the standard library."""

import tomllib
from collections.abc import Callable, Mapping
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "isaacvision.toml"
_LOCAL_CONFIG = DEFAULT_CONFIG.with_name("isaacvision.local.toml")
Section = tuple[type["DataclassInstance"], Callable[[str, object, Path], object] | None]


def path_text(field: str, value: object) -> str:
    """Decode a required TOML path without touching its target."""
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\0\r\n"):
        raise ValueError(f"{field} must be a nonempty path string")
    return value


def _read(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"expected a TOML file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError(f"configuration exceeds 64 KiB: {path}")
    try:
        return tomllib.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: invalid TOML: {exc}") from exc


def load_sections(
    path: str | Path | None, sections: Mapping[str, Section], *, scoped: bool = False
) -> dict[str, dict]:
    """Read the defaults and one override, resolving each value at its declaring layer.

    Each entry supplies a dataclass and an optional path resolver. A scoped reader
    validates names in other sections against the shipped defaults without importing
    their owners. The project reader requires a schema for every section.
    """
    sources = [DEFAULT_CONFIG]
    if path is not None:
        override = Path(path).expanduser().absolute()
        if override != DEFAULT_CONFIG:
            sources.append(override)
    elif _LOCAL_CONFIG.exists() or _LOCAL_CONFIG.is_symlink():
        sources.append(_LOCAL_CONFIG)

    values = {key: {} for key in sections}
    keys = {key: {f.name for f in fields(cls)} for key, (cls, _) in sections.items()}
    for source in sources:
        tables = _read(source)
        if scoped and source == DEFAULT_CONFIG:
            for key, table in tables.items():
                if key not in keys and isinstance(table, dict):
                    keys[key] = set(table)
        for key, table in tables.items():
            if key not in keys or not isinstance(table, dict):
                raise ValueError(f"{source}: invalid configuration section {key}")
            for name, value in table.items():
                if name not in keys[key]:
                    raise ValueError(f"{source}: unknown setting {key}.{name}")
                if key in sections:
                    resolve = sections[key][1]
                    values[key][name] = resolve(name, value, source.parent) if resolve else value
    return values

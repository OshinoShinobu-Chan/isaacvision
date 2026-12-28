"""Command line for shared, content-pinned ``iv-dataset/1`` operations.

The commands only wrap the existing capacity and index interfaces. Release
publication and merging never create or load a policy from input data: a local
Python caller must explicitly pass a local ``ReleasePolicy`` or
``ScopedPolicies`` to :func:`main`.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import sqlite3
import stat
import sys
from pathlib import Path, PureWindowsPath

import zstandard as zstd

from . import capacity, coverage, index, source

MAX_JSON_BYTES = 1024 * 1024
MAX_MANIFEST_ITEMS = 4096
MAX_SOURCES_BYTES = 32 * 1024 * 1024
MAX_SOURCES_ITEMS = 2 * capacity.MAX_PARENT_FRAMES
_SHA = re.compile(r"[0-9a-f]{64}")
_CAPACITY_REQUIRED = frozenset({
    "attempted", "accepted", "stored_bytes", "extra_frames",
    "extra_bytes_per_frame", "shared_bytes", "temporary_peak", "elapsed_seconds",
})
_CAPACITY_OPTIONAL = frozenset({
    "special_attempted", "special_accepted", "room_frames", "room_b_overlap", "rejected_bytes",
    "retained_frames", "retained_bytes",
})


def _strict_json(data: bytes, label: str) -> object:
    try:
        return source.parse_json(data, label)
    except source.SourceError as exc:
        detail = str(exc)
        detail = detail.removeprefix(f"{label}: ")
        raise ValueError(f"{label}: invalid strict JSON: {detail}") from exc


def _read_json(path: Path, label: str, limit: int | None = None) -> object:
    if limit is None:
        limit = MAX_JSON_BYTES
    try:
        before = path.lstat()
    except OSError as exc:
        raise ValueError(f"{label}: cannot inspect {path}: {exc}") from exc
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label}: expected a regular file: {path}")
    if before.st_size > limit:
        raise ValueError(f"{label}: file exceeds {limit} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{label}: cannot open {path}: {exc}") from exc
    with os.fdopen(fd, "rb") as stream:
        current = os.fstat(stream.fileno())
        if (not stat.S_ISREG(current.st_mode)
                or (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino)):
            raise ValueError(f"{label}: file changed during read: {path}")
        if current.st_size > limit:
            raise ValueError(f"{label}: file exceeds {limit} bytes")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"{label}: file exceeds {limit} bytes")
        if len(data) != current.st_size:
            raise ValueError(f"{label}: file changed during read: {path}")
    return _strict_json(data, label)


def _pin(value: object, where: str) -> str:
    if type(value) is not str or _SHA.fullmatch(value) is None:
        raise ValueError(f"{where}: expected a lowercase 64-hex SHA-256 pin")
    return value


_LINK_REPARSE = 0x400
_UNVISITED = object()
_MISSING = object()


def _is_link_or_junction(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _LINK_REPARSE
    )


def _within_directory(base: str, target: str) -> bool:
    try:
        common = os.path.commonpath((base, target))
    except ValueError:
        return False
    return os.path.normcase(common) == os.path.normcase(base)


def _relative_path_info(
    base: Path, value: object, where: str, cache: dict[Path, object] | None = None,
) -> tuple[Path, Path]:
    if (type(value) is not str or not value or "\0" in value
            or len(value.encode("utf-8")) > 4096):
        raise ValueError(f"{where}: expected a nonempty relative path")
    windows = PureWindowsPath(value)
    if Path(value).is_absolute() or windows.anchor:
        raise ValueError(f"{where}: path must be relative to the manifest directory")
    components = re.split(r"[\\/]", value)
    for component in components:
        if component in ("", "."):
            continue
        if component == ".." or component.rstrip(" .") == "..":
            raise ValueError(f"{where}: relative path must not contain '..' components")
        if (component.endswith((".", " ")) or source.DEVICE_PATTERN.fullmatch(component.split(".")[0].rstrip(" "))
                or re.search(r'[\x00-\x1f<>:"|?*]', component)):
            raise ValueError(f"{where}: relative path contains a non-portable component")
    if not any(component not in ("", ".") for component in components):
        raise ValueError(
            f"{where}: relative path must not resolve to the manifest directory"
        )
    base = Path(os.path.abspath(base))
    # Use the same components that passed validation on both platforms.
    # A Windows separator must not become a literal filename on Linux.
    resolved = base.joinpath(*components)
    try:
        relative_parts = resolved.relative_to(base).parts
    except ValueError as exc:
        raise ValueError(
            f"{where}: path must be relative to the manifest directory"
        ) from exc
    if not relative_parts:
        raise ValueError(
            f"{where}: relative path must not resolve to the manifest directory"
        )
    if cache is None:
        cache = {}
    base_real = cache.get(base, _UNVISITED)
    if base_real is _UNVISITED:
        base_real = os.path.realpath(base)
        cache[base] = base_real
    current, current_real = base, base_real
    for position, part in enumerate(relative_parts):
        child = current / part
        cached = cache.get(child, _UNVISITED)
        if cached is _UNVISITED:
            try:
                info = os.lstat(child)
            except OSError as exc:
                if (exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ENAMETOOLONG,
                                  errno.EINVAL)
                        or getattr(exc, "winerror", None) in (123, 206)):
                    cached = _MISSING
                else:
                    raise ValueError(
                        f"{where}: cannot inspect relative path: {exc}"
                    ) from exc
            else:
                if _is_link_or_junction(info):
                    target = os.path.realpath(child)
                    if not _within_directory(base_real, target):
                        raise ValueError(
                            f"{where}: relative path escapes the manifest directory"
                        )
                    cached = target
                else:
                    cached = os.path.join(current_real, part)
            cache[child] = cached
        if cached is _MISSING:
            canonical = Path(current_real).joinpath(*relative_parts[position:])
            return resolved, canonical
        current, current_real = child, cached
    canonical = Path(current_real)
    if os.path.normcase(str(canonical)) == os.path.normcase(base_real):
        raise ValueError(
            f"{where}: relative path must not resolve to the manifest directory"
        )
    return resolved, canonical


def _relative_path(base: Path, value: object, where: str) -> Path:
    return _relative_path_info(base, value, where)[0]


def _manifest_base(path: Path) -> Path:
    return Path(os.path.abspath(path)).parent


def _load_sources(path: Path) -> list[Path]:
    label = "sources manifest"
    value = _read_json(path, label, MAX_SOURCES_BYTES)
    if type(value) is not dict or set(value) != {"sources"}:
        raise ValueError(f"{label}: expected exactly the 'sources' field")
    entries = value["sources"]
    if type(entries) is not list or not 1 <= len(entries) <= MAX_SOURCES_ITEMS:
        raise ValueError(
            f"{label}: 'sources' must contain 1..{MAX_SOURCES_ITEMS} relative paths"
        )
    base = _manifest_base(path)
    sources, seen, path_cache = [], set(), {}
    for position, entry in enumerate(entries):
        resolved, address = _relative_path_info(
            base, entry, f"{label}.sources[{position}]", path_cache,
        )
        if address in seen:
            raise ValueError(f"{label}: duplicate source path {entry!r}")
        seen.add(address)
        sources.append(resolved)
    return sources


def _load_releases(path: Path) -> list[tuple[Path, str]]:
    label = "releases manifest"
    value = _read_json(path, label)
    if type(value) is not dict or set(value) != {"releases"}:
        raise ValueError(f"{label}: expected exactly the 'releases' field")
    entries = value["releases"]
    if type(entries) is not list or not 1 <= len(entries) <= MAX_MANIFEST_ITEMS:
        raise ValueError(
            f"{label}: 'releases' must contain 1..{MAX_MANIFEST_ITEMS} entries"
        )
    base = _manifest_base(path)
    releases, paths, pins, path_cache = [], set(), set(), {}
    for position, item in enumerate(entries):
        where = f"{label}.releases[{position}]"
        if type(item) is not dict or set(item) != {"path", "pin"}:
            raise ValueError(f"{where}: expected exactly 'path' and 'pin' fields")
        release_path, address = _relative_path_info(
            base, item["path"], f"{where}.path", path_cache,
        )
        pin = _pin(item["pin"], f"{where}.pin")
        if address in paths:
            raise ValueError(f"{label}: duplicate release path {item['path']!r}")
        if pin in pins:
            raise ValueError(f"{label}: duplicate release pin {pin}")
        paths.add(address)
        pins.add(pin)
        releases.append((release_path, pin))
    return releases


def _capacity_command(args: argparse.Namespace) -> dict:
    label = "capacity parameters"
    value = _read_json(args.parameters, label)
    if type(value) is not dict:
        raise ValueError(f"{label}: expected a JSON object")
    keys = set(value)
    missing = sorted(_CAPACITY_REQUIRED - keys)
    if missing:
        raise ValueError(f"{label}: missing fields: {', '.join(missing)}")
    unknown = sorted(keys - _CAPACITY_REQUIRED - _CAPACITY_OPTIONAL)
    if unknown:
        raise ValueError(f"{label}: unknown fields: {', '.join(unknown)}")
    if "room_frames" in keys and value["room_frames"] is None:
        raise ValueError(f"{label}: room_frames must be an integer")
    retained = keys & {"retained_frames", "retained_bytes"}
    if len(retained) == 1 or any(value[key] is None for key in retained):
        raise ValueError(
            f"{label}: retained_frames and retained_bytes must be provided together"
        )
    return capacity.estimate_capacity(**value)


def _read_command(args: argparse.Namespace, policy: index.ReleasePolicy | index.ScopedPolicies | None) -> dict:
    pin = _pin(args.pin, "--pin")
    sources = _load_sources(args.sources)
    count = batches = total_bytes = 0
    minimum = maximum = None
    sizes: dict[tuple[int, int], list[int]] = {}
    for batch in index.iter_checked_batches(
        args.dataset, pin, sources, split=args.split, view=args.view,
        batch_size=args.batch_size, subset=args.subset, policy=policy, statistics=True,
    ):
        batches += 1
        for sample in batch:
            size = tuple(sample["size"])
            width, height = size
            image_bytes = sample["bytes"]
            if image_bytes != width * height * 3:
                raise ValueError("iter_batches image bytes do not match sample geometry")
            count += 1
            total_bytes += image_bytes
            minimum = image_bytes if minimum is None else min(minimum, image_bytes)
            maximum = image_bytes if maximum is None else max(maximum, image_bytes)
            entry = sizes.setdefault(size, [0, 0])
            entry[0] += 1
            entry[1] += image_bytes
    return {
        "pin": pin,
        "local_projection_checked": policy is not None,
        "split": args.split,
        "view": args.view,
        "subset": args.subset,
        "batch_size": args.batch_size,
        "count": count,
        "batches": batches,
        "image_bytes": {
            "total": total_bytes,
            "min": minimum,
            "max": maximum,
            "sizes": [
                {"width": width, "height": height, "count": values[0], "bytes": values[1]}
                for (width, height), values in sorted(sizes.items())
            ],
        },
    }


def _require_policy(policy: object) -> index.ReleasePolicy | index.ScopedPolicies:
    if policy is None:
        raise ValueError(
            "publish and merge require an explicit local ReleasePolicy or ScopedPolicies: call "
            "isaacvision.dataset.__main__.main(argv, policy=policy) from a trusted "
            "local Python process; no default or input-provided release rules are accepted"
        )
    if type(policy) not in (index.ReleasePolicy, index.ScopedPolicies):
        raise ValueError(
            "policy must be an explicit isaacvision.dataset.index.ReleasePolicy instance or ScopedPolicies"
        )
    return policy


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m isaacvision.dataset",
        description="Shared capacity, read and pinned iv-dataset/1 operations",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("capacity", help="estimate capacity from strict JSON parameters")
    command.add_argument("parameters", type=Path, help="size-limited strict JSON parameter file")

    command = commands.add_parser("read", help="stream-verify one pinned split and view")
    command.add_argument("dataset", type=Path, help="published iv-dataset/1 directory")
    command.add_argument("--pin", required=True, help="trusted manifest pin, explicitly supplied")
    command.add_argument("--split", required=True, choices=coverage.SPLITS)
    command.add_argument("--view", required=True, choices=("B", "E", "A", "D"))
    command.add_argument("--sources", required=True, type=Path, help="strict JSON source manifest")
    command.add_argument("--batch-size", type=int, default=8)
    command.add_argument("--subset", type=int, default=100)

    command = commands.add_parser("publish", help="publish a new release; requires local policy")
    command.add_argument("folder", type=Path, help="new output release directory")
    command.add_argument("--sources", required=True, type=Path, help="strict JSON source manifest")

    command = commands.add_parser("merge", help="merge pinned releases; requires local policy")
    command.add_argument("folder", type=Path, help="new merged output release directory")
    command.add_argument("--releases", required=True, type=Path,
                         help="strict JSON release manifest with explicit pins")
    command.add_argument("--sources", required=True, type=Path, help="strict JSON source manifest")
    return parser


def main(argv=None, *, policy=None) -> int:
    """Run one dataset command and return 0 on success or 2 on rejection.

    ``publish`` and ``merge`` require a locally constructed ``ReleasePolicy``
    or ``ScopedPolicies`` passed through ``policy=``. ``read`` returns only integrity statistics;
    supplying the local policy also verifies the task projections. Pins are
    never inferred from dataset files.
    """
    args = _parser().parse_args(argv)
    try:
        if args.command == "capacity":
            result = _capacity_command(args)
        elif args.command == "read":
            result = _read_command(args, policy)
        elif args.command == "publish":
            release_policy = _require_policy(policy)
            result = {"pin": index.publish(args.folder, _load_sources(args.sources), release_policy)}
        else:
            release_policy = _require_policy(policy)
            releases = _load_releases(args.releases)
            result = {"pin": index.merge(
                args.folder, releases, _load_sources(args.sources), release_policy,
            )}
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, OverflowError, RecursionError,
            sqlite3.Error, zstd.ZstdError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

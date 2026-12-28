"""Crash recovery for the private Wine workspace of an exclusively locked run."""

import os
import re
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path

from ..io import atomic, canonical, decode, digest, private, read, sync_dir

FORMAT = "iv-workspace/1"
RUN_FORMAT = "iv-run/2"
RUN_FORMATS = ("iv-run/1", RUN_FORMAT)
ATTEMPT = re.compile(r"attempt-([0-9a-f]{64})-([1-3])-([1-8])")
RECORD_NAME = "workspace.json"
MARKER_NAME = ".iv-workspace-marker"
WORK_NAME = "work"
RECORD_LIMIT = 4096
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW


def _mount_id(fd):
    # Linux exposes the actual mount id here, even for a same-device bind.
    with Path(f"/proc/self/fdinfo/{fd}").open("rb") as stream:
        for line in stream:
            if line.startswith(b"mnt_id:"):
                return int(line.split()[1])
    raise ValueError("cannot verify workspace mount")


def _is_mount_fd(fd):
    parent = os.open("..", _DIR, dir_fd=fd)
    try:
        return _mount_id(fd) != _mount_id(parent)
    finally:
        os.close(parent)


def _identity(info):
    return {"device": info.st_dev, "inode": info.st_ino, "uid": info.st_uid}


@contextmanager
def owned_directory(parent, name, *, identity=None):
    """Open a stable, owned child directory without following links or mounts."""
    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or info.st_dev != os.fstat(parent).st_dev
            or (identity is not None and canonical(_identity(info)) != canonical(identity))):
        raise ValueError("workspace directory identity mismatch")
    fd = os.open(name, _DIR, dir_fd=parent)
    try:
        if not os.path.samestat(info, os.fstat(fd)) or _is_mount_fd(fd):
            raise ValueError("workspace directory changed or is a mount point")
        yield fd
        if not os.path.samestat(info, os.stat(name, dir_fd=parent, follow_symlinks=False)):
            raise ValueError("workspace directory changed before removal")
    finally:
        os.close(fd)


def _record(run):
    path = run / RECORD_NAME
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & 0o022 or info.st_size > RECORD_LIMIT):
        raise ValueError("invalid workspace ownership record")
    raw = read(path, RECORD_LIMIT)
    record = decode(raw)
    if type(record) is not dict or canonical(record) != raw:
        raise ValueError("invalid workspace ownership record")
    return record


def _marker(fd, expected):
    try:
        stream = os.open(MARKER_NAME, _FILE, dir_fd=fd)
    except OSError as exc:
        raise ValueError("missing or invalid workspace marker") from exc
    try:
        info = os.fstat(stream)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1
                or _mount_id(stream) != _mount_id(fd)
                or os.read(stream, 65) != expected.encode("ascii")):
            raise ValueError("invalid workspace marker")
    finally:
        os.close(stream)


def _references(proc, prefix):
    # Inspect path references only. A dead worker can leave Wine children
    # behind even after the output lock has been released.
    for entry in (proc / "cwd", proc / "exe"):
        try:
            target = os.readlink(entry).removesuffix(" (deleted)")
        except FileNotFoundError:
            continue
        if target == prefix or target.startswith(prefix + "/"):
            return True
    with os.scandir(proc / "fd") as entries:
        for entry in entries:
            try:
                target = os.readlink(entry.path).removesuffix(" (deleted)")
            except FileNotFoundError:
                continue
            if target == prefix or target.startswith(prefix + "/"):
                return True
    return False


def _assert_idle(container):
    with os.scandir("/proc") as entries:
        for entry in entries:
            if not entry.name.isdigit() or int(entry.name) == os.getpid():
                continue
            try:
                if entry.stat().st_uid == os.getuid() and _references(Path(entry.path), str(container)):
                    raise RuntimeError(f"workspace still in use by PID {entry.name}; stop it before resuming")
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError as exc:
                raise PermissionError(exc.errno, f"cannot verify workspace references for PID {entry.name}") from exc


def _walk(fd, *, remove, remaining, depth=0, segment=False):
    """Preflight the whole tree, then repeat the same checks during deletion."""
    if depth > 128:
        raise ValueError("excessive workspace depth")
    device = os.fstat(fd).st_dev
    mount = _mount_id(fd) if segment else None
    with os.scandir(fd) as entries:
        for entry in entries:
            remaining -= 1
            if remaining < 0:
                raise ValueError("excessive workspace entries")
            info = entry.stat(follow_symlinks=False)
            if info.st_uid != os.getuid() or info.st_dev != device:
                raise ValueError("foreign workspace entry")
            if segment and info.st_mode & 0o022:
                raise ValueError("shared write access to staged segment")
            if stat.S_ISDIR(info.st_mode):
                with owned_directory(fd, entry.name, identity=_identity(info)) as child:
                    remaining = _walk(child, remove=remove, remaining=remaining, depth=depth + 1, segment=segment)
                if remove:
                    os.rmdir(entry.name, dir_fd=fd)
                continue
            if segment:
                # Only the Wine workspace can contain drive symlinks and
                # sockets. Do not traverse or unlink a foreign staged file.
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("invalid staged segment file or link")
                handle = os.open(entry.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    if not os.path.samestat(info, os.fstat(handle)) or _mount_id(handle) != mount:
                        raise ValueError("staged segment file changed or is a mount point")
                finally:
                    os.close(handle)
            if remove:
                os.unlink(entry.name, dir_fd=fd)
    return remaining


def discard_attempt(run: Path, name: str, *, finish: bool) -> None:
    """Discard an owned temporary segment under the run lock.

    The caller binds the checkpoint name to the current plan. Preserve its
    empty directory until publication or the failure record is durable.
    """
    if not ATTEMPT.fullmatch(name):
        raise ValueError("invalid attempt name")
    root = os.open(run, _DIR)
    try:
        with owned_directory(root, "staging") as staging:
            with owned_directory(staging, name) as checkpoint:
                if os.fstat(checkpoint).st_mode & 0o022:
                    raise ValueError("shared write access to attempt checkpoint")
                staged = False
                with os.scandir(checkpoint) as contents:
                    for item in contents:
                        if item.name != "segment":
                            raise ValueError("unexpected entry in attempt checkpoint")
                        staged = True
                if staged:
                    with owned_directory(checkpoint, "segment") as child:
                        if os.fstat(child).st_mode & 0o022:
                            raise ValueError("shared write access to staged segment")
                        _walk(child, remove=False, remaining=4096, segment=True)
                        _walk(child, remove=True, remaining=4096, segment=True)
                    os.rmdir("segment", dir_fd=checkpoint)
                    os.fsync(checkpoint)
            if finish:
                os.rmdir(name, dir_fd=staging)
                os.fsync(staging)
    finally:
        os.close(root)


def _cleanup(run, root, binding, prefix, *, expected=None):
    record = _record(run)
    if expected is not None and canonical(record) != canonical(expected):
        raise ValueError("workspace ownership record changed during use")
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name.startswith(prefix) and (not record or entry.name != record.get("name")):
                raise ValueError("workspace directory without its ownership record")
    if record is None:
        return
    name, marker, state = (record.get(k) for k in ("name", "marker", "state"))
    ready = state == "ready"
    if (state not in ("ready", "pending") or type(name) is not str
            or not re.fullmatch(re.escape(prefix) + "[0-9a-f]{24}", name)
            or type(marker) is not str or not re.fullmatch("[0-9a-f]{64}", marker)
            or (ready and type(record.get("workdir")) is not dict)
            or canonical(record) != canonical({
                **binding, "name": name, "marker": marker, "state": state,
                **({"workdir": record["workdir"]} if ready else {})})):
        raise ValueError("invalid workspace record or changed scratch binding")
    try:
        os.stat(name, dir_fd=root, follow_symlinks=False)
    except FileNotFoundError:
        # Crash before mkdir or after rmdir. No other directory can be claimed.
        pass
    else:
        with owned_directory(root, name, identity=record.get("workdir")) as fd:
            if os.fstat(fd).st_mode & 0o077:
                raise ValueError("workspace is not private")
            _marker(fd, marker)
            with os.scandir(fd) as entries:
                if any(e.name not in (MARKER_NAME, WORK_NAME) for e in entries):
                    raise ValueError("unexpected entries in workspace container")
            _assert_idle(Path(binding["scratch"]["path"]) / name)
            if WORK_NAME in os.listdir(fd):
                with owned_directory(fd, WORK_NAME) as work:
                    if os.fstat(work).st_mode & 0o077:
                        raise ValueError("workspace child is not private")
                    if not ready and os.listdir(work):
                        raise ValueError("nonempty pending workspace")
                    _walk(work, remove=False, remaining=200_000)
                    _walk(work, remove=True, remaining=200_000)
                os.rmdir(WORK_NAME, dir_fd=fd)
            _marker(fd, marker)
            os.unlink(MARKER_NAME, dir_fd=fd)
        os.rmdir(name, dir_fd=root)
        os.fsync(root)
    if canonical(_record(run)) != canonical(record):
        raise ValueError("workspace record changed before removal")
    (run / RECORD_NAME).unlink()
    sync_dir(run)


def _create_marker(root, name, fd, marker):
    """Roll back an incomplete marker only while we hold its creation descriptor."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    handle = None
    try:
        handle = os.open(MARKER_NAME, flags, 0o600, dir_fd=fd)
        if os.write(handle, marker.encode("ascii")) != len(marker):
            raise OSError("short workspace marker write")
        os.fsync(handle)
    except BaseException as exc:
        try:
            if not os.path.samestat(os.fstat(fd), os.stat(name, dir_fd=root, follow_symlinks=False)):
                raise ValueError("workspace directory replaced")
            if handle is not None:
                info = os.stat(MARKER_NAME, dir_fd=fd, follow_symlinks=False)
                if not os.path.samestat(info, os.fstat(handle)):
                    raise ValueError("workspace marker replaced")
                os.unlink(MARKER_NAME, dir_fd=fd)
            os.rmdir(name, dir_fd=root)  # Refuses any remaining entry.
            os.fsync(root)
        except (OSError, ValueError) as error:
            exc.add_note(f"incomplete workspace retained: {error}")
        raise
    finally:
        if handle is not None:
            os.close(handle)


@contextmanager
def workspace(scratch: Path, run: Path, plan_id: str):
    """Recover a previous workspace and yield an empty, owned Wine directory.

    Hold the output and run locks throughout. An interrupted create or cleanup
    that leaves a directory without a complete marker needs manual review.
    Unknown processes and directories are never terminated or adopted.
    """
    if (not scratch.is_absolute() or scratch.resolve(strict=True) != scratch
            or scratch.is_relative_to(run.resolve(strict=True))):
        raise ValueError("expected resolved scratch outside the run")
    info = private(scratch).stat()
    try:
        config = decode(read(private(run) / "run.json"))
    except OSError as exc:
        raise ValueError("missing workspace run record") from exc
    if (type(config) is not dict or config.get("format") not in RUN_FORMATS
            or type(plan_id) is not str or not plan_id or config.get("plan_id") != plan_id):
        raise ValueError("workspace plan mismatch")
    tag = digest(canonical([FORMAT, str(run.resolve()), plan_id]))[:16]
    prefix = f".iv-{tag}-"
    binding = {"format": FORMAT, "plan_id": plan_id,
               "scratch": {"path": str(scratch), "device": info.st_dev, "inode": info.st_ino}}
    root = os.open(scratch, _DIR)
    try:
        if not os.path.samestat(info, os.fstat(root)):
            raise ValueError("scratch changed")
        _cleanup(run, root, binding, prefix)
        name, marker = prefix + secrets.token_hex(12), secrets.token_hex(32)
        pending = {**binding, "name": name, "marker": marker, "state": "pending"}
        raw = canonical(pending)
        if len(raw) + 256 > RECORD_LIMIT:
            raise ValueError("excessive workspace record")
        atomic(run / RECORD_NAME, raw)
        os.mkdir(name, 0o700, dir_fd=root)
        try:
            with owned_directory(root, name) as fd:
                _create_marker(root, name, fd, marker)
                ready = {**pending, "state": "ready", "workdir": _identity(os.fstat(fd))}
            with owned_directory(root, name, identity=ready["workdir"]) as fd:
                os.mkdir(WORK_NAME, 0o700, dir_fd=fd)
                os.fsync(fd)
            os.fsync(root)
            atomic(run / RECORD_NAME, canonical(ready), replace=True)
        except BaseException as exc:
            try:
                _cleanup(run, root, binding, prefix, expected=pending)
            except (OSError, ValueError, RuntimeError) as error:
                exc.add_note(f"workspace retained after creation failure: {error}")
            raise
        try:
            yield scratch / name / WORK_NAME
        finally:
            _cleanup(run, root, binding, prefix, expected=ready)
    finally:
        os.close(root)

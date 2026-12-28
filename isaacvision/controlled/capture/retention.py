"""Account for all batches in a dedicated controlled capture output directory."""

import errno
import fcntl
import os
import stat
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Lock

from isaacvision.dataset import capacity

from ..io import atomic, private
from .workspace import owned_directory

_SCAN_WORKERS = 16


@contextmanager
def exclusive(root: Path):
    """Use the same nonblocking directory lock for capture and report writers."""
    fd = os.open(root, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def _measure(root_fd: int, exclude: str | None = None) -> tuple[int, int]:
    """Count physical segment directories and logical bytes under the held lock.

    Each committed controlled segment stores exactly one parent, even before
    sealing and even if another run has the same episode or identical pixels.
    A monitor or selection file may be stale after a crash. Neither is used.
    """
    device, uid = os.fstat(root_fd).st_dev, os.getuid()
    links = set()
    frames = size = entries = 0
    lock = Lock()

    def descend(fd, name, info, depth, segments):
        with owned_directory(fd, name) as child:
            if not os.path.samestat(info, os.fstat(child)):
                raise ValueError("retention directory changed")
            visit(child, depth, segments)

    def visit(fd, depth, segments=False):
        nonlocal frames, size, entries
        if depth > 128:
            raise ValueError("excessive retention directory depth")
        run = has_segments = False
        # Directory enumeration dominates on the NAS. Overlap only sibling
        # segments of a top-level run. Bound the queue and join every worker
        # before its parent fd can close, including on an interrupted scan.
        parallel = segments and depth == 2
        pool = ThreadPoolExecutor(_SCAN_WORKERS) if parallel else nullcontext()
        pending = set()
        with pool as workers, os.scandir(fd) as items:
            for item in items:
                if depth == 0 and item.name == exclude:
                    continue
                with lock:
                    entries += 1
                    if entries > 8_000_000:
                        raise ValueError("excessive retention directory entries")
                info = item.stat(follow_symlinks=False)
                if info.st_dev != device or info.st_uid != uid or info.st_mode & 0o022:
                    raise ValueError("untrusted retention entry")
                if stat.S_ISDIR(info.st_mode):
                    if segments:
                        with lock:
                            frames += 1
                    is_segments = depth > 0 and item.name == "segments"
                    has_segments |= is_segments
                    if workers is None:
                        descend(fd, item.name, info, depth + 1, is_segments)
                    else:
                        pending.add(workers.submit(descend, fd, item.name, info, depth + 1, is_segments))
                        if len(pending) >= 2 * _SCAN_WORKERS:
                            done, pending = wait(pending, return_when=FIRST_COMPLETED)
                            for task in done:
                                task.result()
                elif stat.S_ISREG(info.st_mode) and not segments:
                    run |= depth > 0 and item.name == "run.json"
                    # An interrupted atomic publication can leave two names.
                    with lock:
                        if info.st_nlink > 1:
                            if info.st_ino in links:
                                continue
                            links.add(info.st_ino)
                        size += info.st_size
                else:
                    raise ValueError("unexpected retention file or link")
            for task in pending:
                task.result()
        if run and not has_segments:
            raise ValueError("retention run has no segments directory")

    visit(root_fd, 0)
    return frames, size


def retained_usage(output: Path) -> dict[str, int]:
    """Measure the existing output for the two optional capacity-estimator inputs."""
    with exclusive(private(output)) as fd:
        frames, size = _measure(fd)
    return {"retained_frames": frames, "retained_bytes": size}


def capture_limit(fd: int, name: str, frames: int) -> int:
    """Reserve the entire current plan once, including its already committed prefix."""
    previous, used = _measure(fd, exclude=name)
    if previous + frames > capacity.MAX_PARENT_FRAMES:
        raise ValueError(f"retention limit exceeded: {previous} existing + {frames} requested frames")
    return capacity.MAX_SEALED_BYTES - used


@contextmanager
def report_space(run: Path, report: Path):
    """Protect the source while publishing, charging only in-root reports."""
    private(report.parent)
    root = run.resolve().parent
    destination = report.resolve()
    if not destination.is_relative_to(root):
        with exclusive(private(run)):
            yield capacity.MAX_SEALED_BYTES
        return
    # Capture takes these locks in the same order.
    with exclusive(private(root)) as fd, exclusive(private(run)):
        for folder in destination.parents:
            if folder == root:
                break
            if (folder / "run.json").exists():
                raise ValueError("cannot store a report inside a capture")
        _, size = _measure(fd)
        if size >= capacity.MAX_SEALED_BYTES:
            raise OSError(errno.ENOSPC, "no retention space for report")
        yield capacity.MAX_SEALED_BYTES - size


def write_report(run: Path, report: Path, data: bytes) -> None:
    """Publish a small report only if it fits the remaining root budget."""
    with report_space(run, report) as available:
        if len(data) > available:
            raise OSError(errno.ENOSPC, "insufficient retention space for report")
        atomic(report, data)

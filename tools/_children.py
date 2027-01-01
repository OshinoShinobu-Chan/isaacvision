"""Recover detached game helpers if a regression worker exits without unwinding."""

import ctypes
import os
import select
import signal
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

_PR_SET_CHILD_SUBREAPER = 36
_PR_GET_CHILD_SUBREAPER = 37
_CHILDREN = Path("/proc/thread-self/children")


def reap_exited_helpers(coordinator: int) -> None:
    """Release adopted Wine zombies during a run; Popen owns the coordinator's status."""
    for pid in map(int, _CHILDREN.read_text().split()):
        if pid != coordinator:
            os.waitpid(pid, os.WNOHANG)


def _drain(seconds: float, request: signal.Signals | None = None) -> bool:
    """Reap our own adopted descendants, including any newly orphaned grandchildren."""
    deadline = monotonic() + seconds
    while True:
        try:
            exited, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return True
        if exited:
            continue
        remaining = deadline - monotonic()
        if remaining <= 0:
            return False
        children = _CHILDREN.read_text().split()
        if not children:
            continue
        # This single-threaded supervisor owns the waits. Unreaped children
        # retain their PID, even if they exit after the /proc snapshot.
        if request is not None:
            for child in children:
                os.kill(int(child), request)
        fd = os.pidfd_open(int(children[0]))
        try:
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            poller.poll(max(1, int(remaining * 1000)))
        finally:
            os.close(fd)


@contextmanager
def supervise_helpers():
    """Own only the local regression's descendants, never unrelated Wine sessions."""
    if _CHILDREN.read_text().strip() or len(list(Path("/proc/self/task").iterdir())) != 1:
        raise OSError("the local regression requires a dedicated supervisor process")
    libc = ctypes.CDLL(None, use_errno=True)

    def prctl(option, argument):
        if libc.prctl(option, argument, 0, 0, 0) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))

    previous = ctypes.c_int()
    prctl(_PR_GET_CHILD_SUBREAPER, ctypes.byref(previous))
    prctl(_PR_SET_CHILD_SUBREAPER, 1)
    try:
        yield
    finally:
        try:
            # The stage leader has already exited. Give the multiprocessing
            # resource tracker time to observe EOF and exit normally.
            if not _drain(1):
                if not _drain(3, signal.SIGTERM) and not _drain(3, signal.SIGKILL):
                    raise OSError("could not confirm cleanup of detached game helpers")
                raise OSError("detached game helpers required supervisor cleanup")
        finally:
            prctl(_PR_SET_CHILD_SUBREAPER, previous.value)

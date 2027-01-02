"""Lifecycle of the read-only loopback dashboard and its producer bus."""

import multiprocessing
import socket
from contextlib import ExitStack
from multiprocessing.process import BaseProcess
from types import TracebackType
from typing import Self

from ..config import Settings
from ._transport import FrameBus, _Shared

_START_TIMEOUT = 5.0
_STOP_TIMEOUT = 1.0


def _serve(listener, life, shared, run_id, settings) -> None:
    from ._http import serve

    serve(listener, life, shared, run_id, settings)


def _disconnect(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    finally:
        sock.close()


def _reap(worker: BaseProcess) -> None:
    if worker.pid is not None:
        worker.join(_STOP_TIMEOUT)
        if worker.is_alive():
            worker.terminate()
            worker.join(_STOP_TIMEOUT)
        if worker.is_alive():
            worker.kill()
            worker.join(_STOP_TIMEOUT)
    if not worker.is_alive():
        worker.close()


class Dashboard:
    """Run a read-only, local preview in a separate spawn process.

    Notes:
        Own this context in the training process. Publishers receive `bus`
        through spawn, never through a queue. Publication and counter reads
        do not wait for Web clients or the service. A stopped service drops
        further publications. Start and shutdown are bounded.

    Attributes:
        url (str | None): Loopback HTTP origin with no trailing slash while
            entered; None outside the context.
        bus (FrameBus | None): Nonblocking publishing endpoint while entered;
            None outside the context. An earlier endpoint cannot be reused
            to publish to a later service.
    """

    def __init__(self, settings: Settings, run_id: str) -> None:
        self._settings = settings
        self._run = run_id
        self._worker = None
        self._shared = None
        self._final_stats = None
        self._cleanup = ExitStack()
        self.url: str | None = None
        self.bus: FrameBus | None = None

    def __enter__(self) -> Self:
        if self._worker is not None:
            raise RuntimeError("dashboard is already running")
        settings = self._settings
        context = multiprocessing.get_context("spawn")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", settings.port))
            listener.listen(settings.max_clients)
            listener.setblocking(False)
            port = listener.getsockname()[1]
            shared = _Shared(context, settings.producers)
            life, peer = socket.socketpair()
            public_settings = (
                settings.producers,
                settings.preview_fps,
                settings.preview_width,
                settings.max_clients,
                settings.stale_seconds,
            )
            with peer:
                worker = context.Process(
                    name="isaacvision-dashboard",
                    target=_serve,
                    args=(listener, peer, shared, self._run, public_settings),
                    daemon=True,
                )
                try:
                    worker.start()
                    peer.close()
                    life.settimeout(_START_TIMEOUT)
                    if life.recv(1) != b"\x01":
                        raise RuntimeError("dashboard exited before becoming ready")
                    life.setblocking(False)
                except BaseException:
                    _disconnect(life)
                    _reap(worker)
                    raise
        self._worker = worker
        self._shared = shared
        self._final_stats = None
        bus = FrameBus(shared.lanes, life, int(settings.stale_seconds * 1e9))
        self._cleanup.callback(self._stop, worker, bus, shared)
        self.bus = bus
        self.url = f"http://127.0.0.1:{port}"
        return self

    def update(self, state: dict) -> bool:
        """Try to replace the whole public status snapshot."""
        bus = self.bus
        shared = self._shared
        return bool(
            bus is not None and shared is not None and bus._online() and shared.update(state)
        )

    def stats(self) -> dict:
        """Read current telemetry, or the last totals after this context closes."""
        shared = self._shared
        bus = self.bus
        if shared is not None:
            return shared.stats(online=bus is not None and bus._online())
        if self._final_stats is not None:
            return self._final_stats.copy()
        return dict.fromkeys(
            "frames encoded served dropped stale clients encode_ms send_ms bytes frame_bytes frame_ms".split(),
            0,
        )

    def _stop(self, worker: BaseProcess, bus: FrameBus, shared: _Shared) -> None:
        self.bus = None
        self.url = None
        try:
            _disconnect(bus._life)
            bus._lanes = ()
            _reap(worker)
        finally:
            self._final_stats = shared.stats(online=False)
            self._shared = None
            self._worker = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._cleanup.close()

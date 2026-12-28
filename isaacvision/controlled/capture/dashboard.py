"""Read-only localhost monitoring for a Linux controlled capture run."""

from __future__ import annotations

import io
import json
import os
import re
import socketserver
import stat
import struct
import threading
import time
import unicodedata
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_PREVIEW = re.compile(r"previews/[a-f0-9]{64}\.png")
_RUN_STATES = frozenset(("ready", "running", "interrupted", "completed", "blocked", "failed"))
_WORKER_STATES = frozenset(("starting", "idle", "running", "stopped", "failed", "retrying"))
_MAX_STATUS = 512 * 1024
_MAX_PNG = 4 * 1024 * 1024
_MAX_INT = (1 << 53) - 1
_MAX_TIMESTAMP = 253402300799  # Last full Unix second in year 9999.
_MAX_REFRESH = 2_147_483  # Largest whole-second interval for a browser timer.
_MAX_REQUEST = 8192
_REQUEST_SECONDS = 3
_MAX_CLIENTS = 8
_PNG_ANCILLARY = frozenset((b"bKGD", b"cHRM", b"gAMA", b"pHYs", b"sBIT", b"sRGB", b"tEXt",
                           b"tIME", b"tRNS"))


def _open_root(path: Path) -> int:
    # Walk from the filesystem root without ever resolving a symlink.
    path = path.absolute()
    if ".." in path.parts:
        raise ValueError("the dashboard task directory may not contain '..'")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for name in path.parts[1:]:
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read_file(parent: int, name: str, limit: int) -> bytes:
    before_open = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not stat.S_ISREG(before_open.st_mode) or before_open.st_nlink != 1:
        raise ValueError("not an independent regular file")
    with open(
        name, "rb", opener=lambda path, flags: os.open(
            path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
        )
    ) as stream:
        before = os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink > 1
                or before.st_dev != os.fstat(parent).st_dev or not 0 < before.st_size <= limit):
            raise ValueError("not a bounded regular file")
        data = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
        if (len(data) != before.st_size or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns or after.st_nlink > 1):
            raise ValueError("file changed while reading")
        return data


def _object(value, keys: str, *, optional: str = "") -> dict:
    required = set(keys.split())
    if not isinstance(value, dict) or not required <= value.keys() <= required.union(optional.split()):
        raise ValueError("unexpected status fields")
    return value


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate status field")
    return result


def _text(value, limit: int, *, multiline: bool = False) -> None:
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError("invalid status text")
    allowed = "\r\n\t" if multiline else ""
    if any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} and char not in allowed
           for char in value):
        raise ValueError("unsafe status text")


def _number(value, maximum: int = _MAX_INT, *, integer: bool = False) -> None:
    types = (int,) if integer else (int, float)
    if type(value) not in types or not 0 <= value <= maximum:
        raise ValueError("invalid status number")


def _list(value, limit: int) -> list:
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError("invalid status list")
    return value


def _tags(value) -> None:
    for tag in _list(value, 64):
        _text(tag, 128)


def _state(value, states: frozenset[str]) -> None:
    if not isinstance(value, str) or value not in states:
        raise ValueError("invalid status state")


def validate_temporary(value) -> None:
    """Check the complete storage sample, including historical high-water marks."""
    _object(value, "limit_bytes sampled_bytes sampled_peak_bytes reserved_peak_bytes history_complete")
    for field in ("limit_bytes", "sampled_bytes", "sampled_peak_bytes", "reserved_peak_bytes"):
        _number(value[field], _MAX_INT, integer=True)
    if value["limit_bytes"] == 0:
        raise ValueError("invalid temporary limit")
    if value["sampled_peak_bytes"] < value["sampled_bytes"]:
        raise ValueError("temporary sampled peak below current sample")
    if value["reserved_peak_bytes"] > value["limit_bytes"]:
        raise ValueError("temporary reserved peak exceeds limit")
    if type(value["history_complete"]) is not bool:
        raise ValueError("invalid temporary history flag")


def _load_status(root: int) -> dict:
    raw = _read_file(root, "status.json", _MAX_STATUS)
    snapshot = _object(
        json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object),
        "format run_id state started_at updated_at total captured failed certified rate_per_min "
        "bytes budget_bytes message workers recent",
        optional="replayed temporary",
    )
    if snapshot["format"] != "iv-monitor/1":
        raise ValueError("unknown status format")
    _text(snapshot["run_id"], 256)
    _text(snapshot["message"], 2048, multiline=True)
    _state(snapshot["state"], _RUN_STATES)
    for field in ("started_at", "updated_at"):
        _number(snapshot[field], _MAX_TIMESTAMP)
    for field in ("total", "captured", "failed", "certified", "bytes", "budget_bytes"):
        _number(snapshot[field], integer=True)
    _number(snapshot.setdefault("replayed", 0), snapshot["captured"], integer=True)
    _number(snapshot["rate_per_min"])
    if "temporary" in snapshot:
        validate_temporary(snapshot["temporary"])

    worker_ids = set()
    for worker in _list(snapshot["workers"], 256):
        _object(worker, "id state episode_id tags captured failed updated_at message")
        for field in ("id", "captured", "failed"):
            _number(worker[field], integer=True)
        if worker["id"] in worker_ids:
            raise ValueError("duplicate worker")
        worker_ids.add(worker["id"])
        _state(worker["state"], _WORKER_STATES)
        _text(worker["episode_id"], 256)
        _tags(worker["tags"])
        _number(worker["updated_at"], _MAX_TIMESTAMP)
        _text(worker["message"], 2048, multiline=True)

    for preview in _list(snapshot["recent"], 64):
        _object(preview, "path episode_id worker tags captured_at")
        if not isinstance(preview["path"], str) or not _PREVIEW.fullmatch(preview["path"]):
            raise ValueError("invalid preview path")
        _text(preview["episode_id"], 256)
        _number(preview["worker"], integer=True)
        _tags(preview["tags"])
        _number(preview["captured_at"], _MAX_TIMESTAMP)
    return snapshot


def _check_png(payload: bytes) -> None:
    # Bound the image dimensions and exclude animated PNGs and compressed metadata.
    # Pixel decoding is left to the browser.
    if (len(payload) < 45 or payload[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
            or struct.unpack_from(">II", payload, 16) != (854, 480)):
        raise ValueError("invalid preview header")
    offset = 8
    seen_idat = False
    image_ended = False
    view = memoryview(payload)
    for _ in range(1024):
        if offset + 12 > len(payload):
            break
        size, kind = struct.unpack_from(">I4s", payload, offset)
        end = offset + size + 12
        if end > len(payload) or zlib.crc32(view[offset + 4:end - 4]) != struct.unpack_from(
            ">I", payload, end - 4
        )[0]:
            break
        if kind == b"IEND" and size == 0 and seen_idat and end == len(payload):
            return
        if kind == b"IDAT" and not image_ended:
            seen_idat = True
        elif (kind == b"IHDR" and offset == 8) or kind == b"PLTE" or kind in _PNG_ANCILLARY:
            image_ended = seen_idat
        else:
            break
        offset = end
    raise ValueError("invalid preview PNG chunks")


class _RequestInput(io.RawIOBase):
    """Bound both the size and elapsed time of a client's request headers."""

    def __init__(self, connection):
        super().__init__()
        self.connection = connection
        self.remaining = _MAX_REQUEST
        self.deadline = time.monotonic() + _REQUEST_SECONDS

    def readable(self) -> bool:
        return True

    def readinto(self, destination) -> int:
        remaining_time = self.deadline - time.monotonic()
        if remaining_time <= 0 or not self.remaining:
            raise TimeoutError
        self.connection.settimeout(remaining_time)
        received = self.connection.recv_into(destination, min(len(destination), self.remaining))
        self.remaining -= received
        return received


class _DashboardServer(ThreadingHTTPServer):
    request_queue_size = 16

    def __init__(self, root: int, port: int, refresh: int, assets: dict):
        self.root = None
        self.root_lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(_MAX_CLIENTS)
        self.refresh = refresh
        self.assets = assets
        super().__init__(("127.0.0.1", port), _DashboardHandler)
        self.root = root
        actual_port = self.server_address[1]
        self.hosts = {f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"}
        if actual_port == 80:
            self.hosts.update(("127.0.0.1", "localhost"))

    def server_bind(self) -> None:
        # HTTPServer's default bind also does a reverse hostname lookup.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def open_task(self) -> int:
        with self.root_lock:
            if self.root is None:
                raise FileNotFoundError
            return os.dup(self.root)

    def server_close(self) -> None:
        super().server_close()
        with self.root_lock:
            if self.root is not None:
                os.close(self.root)
                self.root = None


class _DashboardHandler(BaseHTTPRequestHandler):
    server: _DashboardServer
    server_version = "IsaacVision"
    sys_version = ""

    def setup(self) -> None:
        super().setup()
        self.rfile.close()
        self.rfile = io.BufferedReader(_RequestInput(self.connection))
        self.connection.settimeout(_REQUEST_SECONDS)

    def log_message(self, format, *args) -> None:
        pass

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def _send(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.connection.settimeout(_REQUEST_SECONDS)
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self'; "
                         "img-src 'self'; connect-src 'self'; object-src 'none'; "
                         "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.send_header("X-Dashboard-Refresh-Seconds", str(self.server.refresh))
        if status == HTTPStatus.METHOD_NOT_ALLOWED:
            self.send_header("Allow", "GET, HEAD")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None) -> None:
        status = HTTPStatus.METHOD_NOT_ALLOWED if code == HTTPStatus.NOT_IMPLEMENTED else HTTPStatus(code)
        self._send(status, "text/plain; charset=utf-8", f"{status.phrase}\n".encode())

    def do_GET(self) -> None:
        self._route()

    do_HEAD = do_GET

    def _route(self) -> None:
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.hosts:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        origins = self.headers.get_all("Origin", [])
        if ((origins and origins != [f"http://{hosts[0].lower()}"])
                or self.headers.get("Sec-Fetch-Site") not in (None, "none", "same-origin")):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        target = self.requestline.split()[1]
        if target in self.server.assets:
            content_type, data = self.server.assets[target]
            self._send(HTTPStatus.OK, content_type, data)
        elif target == "/status.json":
            self._status_response()
        elif target.startswith("/") and _PREVIEW.fullmatch(target[1:]):
            self._preview_response(target[1:])
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _status_response(self) -> None:
        try:
            root = self.server.open_task()
            try:
                snapshot = _load_status(root)
            finally:
                os.close(root)
        except FileNotFoundError:
            self.send_error(HTTPStatus.NOT_FOUND)
        except (OSError, ValueError, RecursionError):
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
        else:
            # Keep markup inert even when the endpoint is opened directly.
            body = json.dumps(snapshot, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            body = body.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
            self._send(HTTPStatus.OK, "application/json; charset=utf-8", body.encode("ascii"))

    def _preview_response(self, path: str) -> None:
        try:
            root = self.server.open_task()
            try:
                snapshot = _load_status(root)
                if not any(preview["path"] == path for preview in snapshot["recent"]):
                    raise FileNotFoundError
                previews = os.open("previews", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
                try:
                    if os.fstat(previews).st_dev != os.fstat(root).st_dev:
                        raise ValueError("preview directory is a separate filesystem")
                    data = _read_file(previews, path.split("/", 1)[1], _MAX_PNG)
                    _check_png(data)
                finally:
                    os.close(previews)
            finally:
                os.close(root)
        except (OSError, ValueError, RecursionError):
            self.send_error(HTTPStatus.NOT_FOUND)
        else:
            self._send(HTTPStatus.OK, "image/png", data)


def create_server(run_dir: Path, *, port: int = 8765, refresh: int = 60) -> ThreadingHTTPServer:
    """Bind a localhost dashboard to an existing Linux task directory.

    The directory and its ancestors must not be symlinks. ``port=0`` selects a
    free port; read it from ``server.server_address``. ``refresh`` is the
    browser poll interval in whole seconds, within the browser timer range.

    For background use, run ``server.serve_forever()`` in a thread and call
    ``server.shutdown()`` from a different thread before ``server.server_close()``.
    """
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("port must be an integer from 0 through 65535")
    if type(refresh) is not int or not 1 <= refresh <= _MAX_REFRESH:
        raise ValueError(f"refresh must be an integer from 1 through {_MAX_REFRESH}")
    web = Path(__file__).with_name("web")
    assets = {
        "/": ("text/html; charset=utf-8", (web / "index.html").read_bytes()),
        "/dashboard.css": ("text/css; charset=utf-8", (web / "dashboard.css").read_bytes()),
        "/dashboard.js": ("text/javascript; charset=utf-8", (web / "dashboard.js").read_bytes()),
    }
    root = _open_root(run_dir)
    try:
        return _DashboardServer(root, port, refresh, assets)
    except BaseException:
        os.close(root)
        raise


def serve(run_dir: Path, *, port: int = 8765, refresh: int = 60) -> None:
    """Serve a read-only dashboard on localhost until interrupted."""
    with create_server(run_dir, port=port, refresh=refresh) as server:
        print(f"监控面板 http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

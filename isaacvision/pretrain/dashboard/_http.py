"""Bounded single-loop HTTP worker for fixed read-only dashboard routes."""

import io
import json
import multiprocessing
import os
import re
import selectors
import socket
import stat
import time
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path

from PIL import Image

from ._protocol import encode
from ._transport import (
    BYTES,
    CLIENTS,
    ENCODE_NS,
    ENCODED,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    SEND_NS,
    SERVED,
    STALE,
)

_ASSETS = {
    b"/": ("index.html", "text/html; charset=utf-8"),
    b"/app.js": ("app.js", "text/javascript; charset=utf-8"),
    b"/style.css": ("style.css", "text/css; charset=utf-8"),
}
_ASSET_LIMIT = 256 * 1024
_JPEG_LIMIT = 512 * 1024
_HEADER_LIMIT = 8 * 1024
_LINE_LIMIT = 48
_REQUEST_NS = 1_000_000_000
_SEND_NS = 1_000_000_000
_SOCKET_BUFFER = 32 * 1024
_TOKEN = re.compile(rb"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_SECURITY = (
    b"Cache-Control: no-store, max-age=0\r\n"
    b"X-Content-Type-Options: nosniff\r\n"
    b"Cross-Origin-Resource-Policy: same-origin\r\n"
    b"Referrer-Policy: no-referrer\r\n"
    b"Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; "
    b"img-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; "
    b"base-uri 'none'; form-action 'none'\r\n"
    b"Connection: close\r\n"
)


def _assets() -> dict:
    assets = {}
    for route, (name, mime) in _ASSETS.items():
        path = Path(__file__).with_name(name)
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        except OSError:
            continue
        with os.fdopen(descriptor, "rb") as file:
            if stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                content = file.read(_ASSET_LIMIT + 1)
                if len(content) <= _ASSET_LIMIT:
                    assets[route] = _Reply(200, content, mime)
    return assets


def _request(data: bytes, hosts: frozenset[bytes]) -> tuple[int, bytes | None]:
    lines = data.split(b"\r\n")
    if len(lines) > _LINE_LIMIT:
        return 431, None
    try:
        method, target, version = lines[0].split(b" ")
    except ValueError:
        return 400, None
    if (
        version not in (b"HTTP/1.1", b"HTTP/1.0")
        or not _TOKEN.fullmatch(method)
        or not target.startswith(b"/")
        or any(byte < 33 or byte >= 127 for byte in target)
    ):
        return 400, None
    headers = {}
    for line in lines[1:]:
        name, colon, value = line.partition(b":")
        name = name.lower()
        if (
            not colon
            or not _TOKEN.fullmatch(name)
            or name in headers
            or any((byte < 32 and byte != 9) or byte >= 127 for byte in value)
        ):
            return 400, None
        headers[name] = value.strip(b" \t")
    host = headers.get(b"host")
    if host not in hosts:
        return 403, None
    origin = b"http://" + host
    referer = headers.get(b"referer", origin)
    if (
        headers.get(b"origin", origin) != origin
        or (referer != origin and not referer.startswith(origin + b"/"))
        or headers.get(b"sec-fetch-site", b"none") not in (b"none", b"same-origin")
    ):
        return 403, None
    if method != b"GET":
        return 405, None
    if headers.get(b"content-length", b"0") != b"0" or headers.keys() & {
        b"transfer-encoding",
        b"upgrade",
        b"expect",
    }:
        return 400, None
    return 200, target


@dataclass(frozen=True, slots=True)
class _JPEG:
    index: int
    serial: int
    ready_ns: int
    frame_header: bytes
    content: bytes


@dataclass(frozen=True, slots=True)
class _Reply:
    status: int
    content: bytes = b""
    mime: str | None = None
    image: _JPEG | None = None

    def headers(self, now_ns: int) -> bytes:
        headers = [
            f"HTTP/1.1 {self.status} {HTTPStatus(self.status).phrase}\r\n".encode("ascii"),
            _SECURITY,
        ]
        if self.status != 204:
            headers.append(f"Content-Length: {len(self.content)}\r\n".encode("ascii"))
        if self.mime is not None:
            headers.append(f"Content-Type: {self.mime}\r\n".encode("ascii"))
        if self.status == 405:
            headers.append(b"Allow: GET\r\n")
        if self.image is not None:
            age = (now_ns - self.image.ready_ns) / 1e6
            headers.extend((self.image.frame_header, f"X-Age-Ms: {age:.3f}\r\n".encode("ascii")))
        return b"".join(headers) + b"\r\n"


@dataclass(slots=True, eq=False)
class _Client:
    sock: socket.socket
    deadline: int
    request: bytearray = field(default_factory=bytearray)
    # Only the write event reads this; _read assigns it before enabling writes.
    reply: _Reply = field(init=False, repr=False)
    send_started: int = 0
    sent: int = 0
    output: deque[memoryview] = field(default_factory=deque)

    def send(self, now_ns: int) -> int:
        if not self.output:
            self.output.append(memoryview(self.reply.headers(now_ns)))
            if self.reply.content:
                self.output.append(memoryview(self.reply.content))
        return self.sock.sendmsg(self.output)


class _Web:
    def __init__(self, listener, life, shared, run_id, settings):
        self.listener = listener
        self.life = life
        self.shared = shared
        self.run = run_id
        self.producers, self.fps, self.width, self.max_clients, self.stale_seconds = settings
        port = listener.getsockname()[1]
        self.hosts = frozenset(
            f"{host}:{port}".encode("ascii") for host in ("127.0.0.1", "localhost")
        )
        self.stale_ns = int(self.stale_seconds * 1e9)
        self.interval_ns = (1_000_000_000 + self.fps - 1) // self.fps
        self.cache = [None] * len(shared.lanes)
        self.next_encode = [0] * len(shared.lanes)
        self.last_stale = [0] * len(shared.lanes)
        self.last_state = {}
        self.assets = _assets()
        self.clients = set()

    def _stream(self, index: int, record, now: int) -> tuple[str, float | None, dict | None]:
        if record is None:
            return "idle", None, None
        if record.terminal:
            return record.terminal, None, None
        if record.meta is None:
            return "idle", None, None
        age_ns = now - record.meta["ready_ns"]
        if not record.valid or age_ns >= self.stale_ns:
            if self.last_stale[index] != record.serial:
                self.last_stale[index] = record.serial
                self.shared.service[STALE] += 1
            return "stale", age_ns / 1e6, None
        return record.meta["status"], age_ns / 1e6, record.meta

    def _status(self) -> _Reply:
        state = self.shared.read_state()
        if state is not None:
            self.last_state = json.loads(state) if state else {}
        state = self.last_state.copy()
        if "heartbeat_ns" in state:
            state["age_ms"] = (time.monotonic_ns() - state["heartbeat_ns"]) / 1e6
        streams = []
        for index, lane in enumerate(self.shared.lanes):
            sample = lane.read()
            record = sample[0] if sample else None
            status, age, meta = self._stream(index, record, time.monotonic_ns())
            streams.append(
                {
                    "index": index,
                    "role": "teacher" if index < self.producers else "model",
                    "live": meta is not None,
                    "age_ms": age,
                    "status": status,
                    "meta": meta,
                }
            )
        payload = {
            "run": self.run,
            "producers": self.producers,
            "preview_fps": self.fps,
            "stale_seconds": self.stale_seconds,
            "state": state,
            "streams": streams,
            "counters": self.shared.stats(online=True),
        }
        return _Reply(200, encode(payload), "application/json")

    def _current(self, record, image: _JPEG, now_ns: int) -> bool:
        return (
            record.valid
            and record.serial == image.serial
            and now_ns - image.ready_ns < self.stale_ns
        )

    def _jpeg(self, index: int) -> _JPEG | None:
        lane = self.shared.lanes[index]
        sample = lane.read()
        if sample is None:
            return None
        record, _ = sample
        started = time.monotonic_ns()
        _, _, meta = self._stream(index, record, started)
        if meta is None:
            self.cache[index] = None
            return None
        cached = self.cache[index]
        if cached is not None and cached.serial == record.serial:
            return cached
        self.cache[index] = None
        if started < self.next_encode[index]:
            return None
        sample = lane.read(with_pixels=True)
        if sample is None:
            return None
        record, pixels = sample
        started = time.monotonic_ns()
        _, _, meta = self._stream(index, record, started)
        if meta is None or pixels is None:
            return None
        self.next_encode[index] = started + self.interval_ns
        with Image.frombytes("RGB", (FRAME_WIDTH, FRAME_HEIGHT), pixels) as image:
            image.thumbnail((self.width, FRAME_HEIGHT), Image.Resampling.BILINEAR)
            with io.BytesIO() as buffer:
                image.save(buffer, "JPEG", quality=76)
                content = buffer.getvalue()
        self.shared.service[ENCODED] += 1
        self.shared.service[ENCODE_NS] += time.monotonic_ns() - started
        if len(content) > _JPEG_LIMIT:
            return None
        header = b"X-Frame: " + encode(meta) + b"\r\n"
        result = _JPEG(index, record.serial, meta["ready_ns"], header, content)
        with lane.records.gate.try_lock() as locked:
            if not locked or not self._current(lane.record_locked(), result, time.monotonic_ns()):
                return None
            lane.encoded_serial.value = record.serial
        self.cache[index] = result
        return result

    def _route(self, target: bytes) -> _Reply:
        if target == b"/api/status":
            return self._status()
        if target in self.assets:
            return self.assets[target]
        if len(target) == len(b"/live/0") and target.startswith(b"/live/"):
            index = target[-1] - ord("0")
            if 0 <= index < len(self.shared.lanes):
                image = self._jpeg(index)
                if image is not None:
                    return _Reply(200, image.content, "image/jpeg", image)
                return _Reply(204)
        return _Reply(404)

    def _accept(self, selector) -> None:
        try:
            conn, peer = self.listener.accept()
        except (BlockingIOError, ConnectionAbortedError):
            return
        if len(self.clients) >= self.max_clients or not peer[0].startswith("127."):
            conn.close()
            return
        try:
            conn.setblocking(False)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _SOCKET_BUFFER)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _SOCKET_BUFFER)
            client = _Client(conn, time.monotonic_ns() + _REQUEST_NS)
            selector.register(conn, selectors.EVENT_READ, client)
        except OSError:
            conn.close()
            return
        self.clients.add(client)
        self.shared.service[CLIENTS] = len(self.clients)

    def _close(self, selector, client: _Client) -> None:
        selector.unregister(client.sock)
        client.sock.close()
        self.clients.remove(client)
        self.shared.service[CLIENTS] = len(self.clients)

    def _read(self, selector, client: _Client) -> None:
        chunk = client.sock.recv(_HEADER_LIMIT + 1 - len(client.request))
        if not chunk:
            self._close(selector, client)
            return
        client.request.extend(chunk)
        if len(client.request) > _HEADER_LIMIT:
            reply = _Reply(431)
        else:
            header, end, tail = bytes(client.request).partition(b"\r\n\r\n")
            if not end:
                return
            if tail:
                reply = _Reply(400)
            else:
                status, target = _request(header, self.hosts)
                reply = self._route(target) if target is not None else _Reply(status)
        client.reply = reply
        client.request.clear()
        client.send_started = time.monotonic_ns()
        client.deadline = client.send_started + _SEND_NS
        if reply.image is not None:
            client.deadline = min(client.deadline, reply.image.ready_ns + self.stale_ns)
        selector.modify(client.sock, selectors.EVENT_WRITE, client)

    def _send_image(self, client: _Client, image: _JPEG) -> int | None:
        lane = self.shared.lanes[image.index]
        # Serialize the freshness check and one nonblocking send with frame/finish.
        with lane.records.gate.try_lock() as locked:
            if not locked:
                return None
            record = lane.record_locked()
            now_ns = time.monotonic_ns()
            if not self._current(record, image, now_ns):
                return None
            return client.send(now_ns)

    def _write(self, selector, client: _Client) -> None:
        reply = client.reply
        sent = (
            self._send_image(client, reply.image)
            if reply.image is not None
            else client.send(time.monotonic_ns())
        )
        if sent is None:
            if client.sent:
                self._close(selector, client)
                return
            reply = client.reply = _Reply(204)
            client.output.clear()
            sent = client.send(time.monotonic_ns())
        if not sent:
            self._close(selector, client)
            return
        client.sent += sent
        while client.output and sent >= len(client.output[0]):
            sent -= len(client.output.popleft())
        if client.output:
            client.output[0] = client.output[0][sent:]
            return
        if reply.image is not None:
            self.shared.service[SERVED] += 1
            self.shared.service[BYTES] += len(reply.content)
            self.shared.service[SEND_NS] += time.monotonic_ns() - client.send_started
        self._close(selector, client)

    def run_loop(self) -> None:
        with selectors.DefaultSelector() as selector, self.listener, self.life:
            selector.register(self.listener, selectors.EVENT_READ)
            selector.register(self.life, selectors.EVENT_READ)
            parent = multiprocessing.parent_process()
            if parent is not None:
                selector.register(parent.sentinel, selectors.EVENT_READ)
            try:
                self.life.sendall(b"\x01")
                while True:
                    now = time.monotonic_ns()
                    for client in tuple(self.clients):
                        if client.deadline <= now:
                            self._close(selector, client)
                    for index, cached in enumerate(self.cache):
                        if cached and now - cached.ready_ns >= self.stale_ns:
                            self.cache[index] = None
                    deadlines = [client.deadline for client in self.clients]
                    deadlines.extend(jpeg.ready_ns + self.stale_ns for jpeg in self.cache if jpeg)
                    timeout = max(0, min(deadlines) - now) / 1e9 if deadlines else None
                    events = selector.select(timeout)
                    if any(
                        key.data is None and key.fileobj is not self.listener for key, _ in events
                    ):
                        return
                    for key, mask in events:
                        client = key.data
                        if client is None:
                            self._accept(selector)
                            continue
                        if client.deadline <= time.monotonic_ns():
                            self._close(selector, client)
                            continue
                        try:
                            if mask & selectors.EVENT_READ:
                                self._read(selector, client)
                            else:
                                self._write(selector, client)
                        except BlockingIOError:
                            continue
                        except OSError:
                            self._close(selector, client)
            finally:
                for client in tuple(self.clients):
                    self._close(selector, client)


def serve(listener, life, shared, run_id, settings) -> None:
    """Serve the already bound listener until its owner exits or closes it."""
    _Web(listener, life, shared, run_id, settings).run_loop()

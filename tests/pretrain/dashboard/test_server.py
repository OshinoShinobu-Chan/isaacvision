"""Exercise the dashboard through spawned publishers and loopback HTTP."""

import io
import json
import multiprocessing
import socket
import time
import tomllib
from contextlib import ExitStack
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

import numpy as np
import pytest
from PIL import Image

from isaacvision.pretrain.config import Settings
from isaacvision.pretrain.dashboard.server import Dashboard

_RUN = "f" * 20
_SHAPE = (480, 854, 3)
_CREDENTIAL = "private-field-that-must-not-appear"
_WAIT = 4


@pytest.fixture
def settings(tmp_path):
    config = Path(__file__).resolve().parents[3] / "isaacvision.toml"
    with config.open("rb") as file:
        values = tomllib.load(file)["pretrain"]
    values.update(
        recipe=tmp_path / "recipe.toml",
        output_dir=tmp_path / "example-output",
        model_dir=tmp_path / "example-snapshots",
        producers=2,
        port=0,
        max_clients=8,
        preview_width=160,
        preview_fps=15,
        stale_seconds=3.0,
    )
    return Settings(**values)


def _meta(*, generation=1, present=1, instance="1234abcd", segment=2, **fields):
    return {
        "instance": instance,
        "generation": generation,
        "segment": segment,
        "present": present,
        "step": 1,
        "ready_ns": time.monotonic_ns(),
        "scene": "pickup",
        "goal": "coin",
        "action": 1,
        "received": 1,
        "snapshot": None,
        "status": "acting",
        **fields,
    }


def _rgb(color):
    return np.broadcast_to(np.array(color, dtype=np.uint8), _SHAPE)


def _address(board):
    url = urlsplit(board.url)
    return url.hostname, url.port


def _get(board, path, *, method="GET", headers=None):
    conn = HTTPConnection(*_address(board), timeout=_WAIT)
    try:
        conn.request(method, path, headers=headers or {})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        conn.close()


def _status(board):
    code, headers, body = _get(board, "/api/status")
    assert code == 200
    assert headers["Content-Type"] == "application/json"
    return json.loads(body)


def _until(check):
    deadline = time.monotonic() + _WAIT
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        Event().wait(0.01)
    pytest.fail("dashboard condition did not become true before the deadline")


def _check_jpeg(reply, meta, color):
    code, headers, body = reply
    assert code == 200
    assert headers["Content-Type"] == "image/jpeg"
    assert json.loads(headers["X-Frame"]) == meta
    assert headers["X-Frame"].isascii() and " " not in headers["X-Frame"]
    assert 0 <= float(headers["X-Age-Ms"]) < 3000
    assert headers["Cache-Control"].startswith("no-store")
    with Image.open(io.BytesIO(body)) as image:
        assert image.format == "JPEG"
        assert image.width == 160
        assert all(
            abs(actual - expected) <= 3
            for actual, expected in zip(image.getpixel((8, 8)), color, strict=True)
        )
    return body


def _publish(bus, index, meta, color, sender):
    with sender:
        meta = {**meta, "ready_ns": time.monotonic_ns()}
        sender.send((bus.frame(index, meta, _rgb(color)), meta))


def _interrupted_publisher(bus, socket_pipe):
    # Simulate a writer being killed after touching the only raw frame slot.
    lane = bus._lanes[0]
    with socket_pipe, lane.records.gate.try_lock() as locked:
        if locked:
            lane.valid.value = 0
            lane.pixels[0] = 99
        socket_pipe.send(locked)
        socket_pipe.recv()


def _stop(child):
    if child.is_alive():
        child.kill()
    child.join(_WAIT)
    assert not child.is_alive()
    child.close()


def _state():
    return {
        "recipe": "b" * 12,
        "stage": "repair",
        "heartbeat_ns": time.monotonic_ns(),
        "seconds": 0.5,
        "memory_free_gib": None,
        "model_step": 4,
        "initial_loss": 3.4,
        "debug_loss": 2.7,
        "preview_ms": 0.8,
        "alerts": [
            {
                "severity": "fatal",
                "code": "resource",
                "source": "dashboard",
                "index": None,
                "first": 0,
                "last": 0.5,
                "count": 2,
                "evidence": "0" * 8,
            }
        ],
        "events": [{"seconds": 0.5, "kind": "stop", "step": 4, "evidence": "d" * 8}],
        "curves": [
            {
                "step": 4,
                "seconds": 0.5,
                "loss": 0.5,
                "lr": None,
                "grad": 0.2,
                "change": None,
                "targets": 2,
                "accuracy": 0.5,
                "press_f1": 0.75,
                "release_f1": 0.5,
                "cpu_percent": 80,
                "gpu_percent": None,
                "memory_gib": 10,
                "disk_gib": 2,
            }
        ],
        "quality": [
            {
                "scene": "chest",
                "goal": "golden_chest",
                "layout": "all",
                "scope": "train",
                "condition": "gold_icon",
                "target": 0.5,
                "actual": 0,
                "steps": 0,
                "unique": 0,
                "sources": 0,
                "rejected": 1,
                "gap": 1,
                "attempts": 1,
                "completed": 0,
                "mistakes": 1,
                "stops": 1,
                "recovery": None,
            }
        ],
        "pipeline": [{"name": "pool", "count": 0, "rate": None, "queue": 0, "status": "stopped"}],
    }


def test_read_only_routes_and_public_status(settings):
    with Dashboard(settings, _RUN) as board:
        assert board.url.startswith("http://127.0.0.1:") and not board.url.endswith("/")
        status = _status(board)
        assert status.keys() == {
            "run",
            "producers",
            "preview_fps",
            "stale_seconds",
            "state",
            "streams",
            "counters",
        }
        assert status["run"] == _RUN
        assert status["state"] == {}
        assert status["streams"] == [
            {
                "index": index,
                "role": role,
                "live": False,
                "age_ms": None,
                "status": "idle",
                "meta": None,
            }
            for index, role in enumerate(("teacher", "teacher", "model"))
        ]
        assert board.update(_state())
        snapshot = _status(board)["state"]
        assert snapshot["alerts"][0]["severity"] == "fatal"
        assert snapshot["quality"][0]["condition"] == "gold_icon"
        assert snapshot["age_ms"] >= 0

        assert _get(board, "/live/0")[0] == 204
        for path in (
            "/favicon.ico",
            "/live/3",
            "/live/00",
            "/live/0/1",
            "/api/status?x=1",
            "/api/control",
            "/app.js/..",
            "/../../isaacvision.toml",
        ):
            assert _get(board, path)[0] == 404
        assert _get(board, "/api/status", method="POST")[0] == 405
        assert _get(board, "/", method="HEAD")[0] == 405
        for headers in (
            {"Host": "external.example"},
            {"Origin": "http://external.example"},
            {"Referer": "http://external.example/go"},
            {"Sec-Fetch-Site": "same-site"},
        ):
            code, response_headers, body = _get(board, "/api/status", headers=headers)
            assert code == 403 and not body
            assert "Access-Control-Allow-Origin" not in response_headers
        assert _get(board, "/api/status", headers={"Origin": board.url})[0] == 200
        assert _get(board, "/api/status", headers={"Content-Length": "12"})[0] == 400
        assert _get(board, "/api/status", headers={"X-Large": "X" * 9000})[0] == 431
        for route, filename, mime in (
            ("/", "index.html", "text/html"),
            ("/app.js", "app.js", "text/javascript"),
            ("/style.css", "style.css", "text/css"),
        ):
            asset = (
                Path(__file__).resolve().parents[3]
                / "isaacvision"
                / "pretrain"
                / "dashboard"
                / filename
            )
            code, headers, body = _get(board, route)
            if asset.is_file():
                assert code == 200 and body == asset.read_bytes()
                assert headers["Content-Type"].startswith(mime)
                assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
            else:
                assert code == 404 and body == b""

        assert not board.update({"heartbeat_ns": snapshot["heartbeat_ns"] - 1})
        assert board.update({"stage": "decision"})
        assert _status(board)["state"] == {"stage": "decision"}


def test_dashboard_accepts_settings_from_the_typed_configuration_boundary(settings):
    board = Dashboard(settings, _RUN)
    assert board.url is None
    assert board.bus is None


def test_protocol_rejects_untrusted_fields_and_types(settings):
    with Dashboard(settings, _RUN) as board:
        assert board.update({"stage": "idle"})
        cases = [
            {"output_dir": _CREDENTIAL},
            {"stage": _CREDENTIAL},
            {"recipe": "../example"},
            {"age_ms": 0},
            {"seconds": float("nan")},
            {"seconds": -1},
            {"steps": True},
            {"heartbeat_ns": time.monotonic_ns() + 10**12},
            {"alerts": [_state()["alerts"][0]] * 25},
            {"events": [{"evidence": [_CREDENTIAL]}]},
            {"curves": [{**_state()["curves"][0], "accuracy": 1.5}]},
            {"quality": [{**_state()["quality"][0], "hidden": _CREDENTIAL}]},
            {"pipeline": [{**_state()["pipeline"][0], "status": "private"}]},
        ]
        for state in cases:
            with pytest.raises(ValueError, match="dashboard"):
                board.update(state)
        rgb = _rgb((0, 0, 0))
        for change in (
            {"condition": "normal_key"},
            {"instance": _CREDENTIAL},
            {"segment": 1},
            {"present": 0},
            {"generation": True},
            {"ready_ns": time.monotonic_ns() + 10**12},
            {"goal": "hidden"},
            {"step": 97},
            {"action": 4096, "received": 4096},
            {"action": 5, "received": 5},
            {"action": True},
            {"received": 1.0},
            {"received": None},
            {"snapshot": 1},
            {"status": "opening"},
        ):
            with pytest.raises(ValueError):
                board.bus.frame(0, _meta(**change), rgb)
        with pytest.raises(ValueError):
            board.bus.frame(2, _meta(), rgb)
        with pytest.raises(ValueError):
            board.bus.frame(True, _meta(), rgb)
        with pytest.raises(ValueError):
            board.bus.frame(0, _meta(), rgb[:, :1])
        with pytest.raises(ValueError):
            board.bus.finish(0, 1, _CREDENTIAL)

        code, headers, body = _get(board, "/api/status")
        assert code == 200 and _CREDENTIAL.encode() not in body
        assert _CREDENTIAL not in str(headers)
        assert json.loads(body)["state"] == {"stage": "idle"}
        assert _get(board, "/live/0")[0] == 204


@pytest.mark.parametrize(
    "fields",
    (
        {"action": 2, "received": 1},
        {"step": 0, "status": "acting"},
        {"step": 0, "status": "pending"},
    ),
)
def test_preview_requires_confirmed_action_and_opening_step(settings, fields):
    with Dashboard(settings, _RUN) as board:
        with pytest.raises(ValueError):
            board.bus.frame(0, _meta(**fields), _rgb((0, 0, 0)))
        assert _get(board, "/live/0")[0] == 204


@pytest.mark.parametrize(
    "fields",
    (
        {"scene": "chest"},
        {"goal": "key"},
        {"snapshot": 8},
        {"step": 4},
        {"step": 3},
        {"present": 40},
        {"instance": "00ff00ff"},
        {"segment": 13},
        {"generation": 5},
        {"generation": 5, "segment": 11},
        {"generation": 5, "segment": 13, "present": 39},
        {"generation": 3, "segment": 13},
    ),
)
def test_ordered_preview_fences_frame_identity_and_presentation(settings, fields):
    with Dashboard(settings, _RUN) as board:
        color = (204, 31, 98)
        rgb = _rgb(color)
        original = _meta(generation=4, segment=12, present=40, step=4, snapshot=7)
        assert board.bus.frame(2, original, rgb)
        candidate = _meta(
            **({"generation": 4, "segment": 12, "present": 41, "step": 5, "snapshot": 7} | fields)
        )
        assert not board.bus.frame(2, candidate, _rgb((0, 0, 0)))
        _check_jpeg(_get(board, "/live/2"), original, color)


def test_ordered_preview_accepts_skips_next_segment_and_instance_restart(settings):
    with Dashboard(settings, _RUN) as board:
        rgb = _rgb((204, 31, 98))
        assert board.bus.frame(
            2, _meta(generation=4, segment=12, present=40, step=4, snapshot=7), rgb
        )
        assert board.bus.frame(
            2, _meta(generation=4, segment=12, present=47, step=6, snapshot=7), rgb
        )
        assert board.bus.finish(2, 4, "accepted")
        assert not board.bus.frame(2, _meta(generation=5, segment=12, present=48, snapshot=8), rgb)
        assert board.bus.frame(
            2,
            _meta(
                generation=5, segment=13, present=49, scene="chest", goal="golden_chest", snapshot=8
            ),
            rgb,
        )
        restart = _meta(
            generation=6,
            instance="00ff00ff",
            segment=2,
            present=1,
            step=0,
            status="opening",
            action=None,
            received=None,
            snapshot=8,
        )
        assert board.bus.frame(2, restart, rgb)
        assert not board.bus.frame(2, _meta(generation=5, segment=14, present=50, snapshot=8), rgb)
        _check_jpeg(_get(board, "/live/2"), restart, (204, 31, 98))


def test_burst_keeps_latest_and_pollers_share_an_encoding(settings):
    settings = replace(settings, preview_fps=2)
    red = (205, 10, 10)
    blue = (10, 10, 205)
    with Dashboard(settings, _RUN) as board:
        # Each publication represents a distinct confirmed step, not a rerender.
        for step in range(1, 31):
            meta = _meta(present=step, step=step)
            assert board.bus.frame(0, meta, _rgb(red))
        for _ in range(3):
            assert _status(board)["streams"][0]["meta"] == meta
        assert board.stats()["encoded"] == 0
        assert board.stats()["frames"] == 30
        assert board.stats()["dropped"] == 29
        body = _check_jpeg(_get(board, "/live/0"), meta, red)
        assert _check_jpeg(_get(board, "/live/0"), meta, red) == body
        assert _get(board, "/live/1")[0] == 204
        stats = board.stats()
        assert stats["encoded"] == 1 and stats["served"] == 2
        assert stats["bytes"] == 2 * len(body)
        assert stats["frame_bytes"] == 30 * np.prod(_SHAPE)
        assert stats["encode_ms"] > 0 and stats["frame_ms"] > 0 and stats["send_ms"] > 0

        # The cached JPEG cannot substitute for the next generation during throttling.
        newer = _meta(generation=2, segment=3, present=31)
        _until(lambda: board.bus.frame(0, newer, _rgb(blue)))
        assert _get(board, "/live/0")[0] == 204
        assert board.stats()["encoded"] == 1

        def get_next():
            reply = _get(board, "/live/0")
            return reply if reply[0] == 200 else None

        _check_jpeg(_until(get_next), newer, blue)
        assert board.stats()["encoded"] == 2


def test_spawned_publishers_do_not_cross_lanes(settings):
    context = multiprocessing.get_context("spawn")
    red, green, blue = (205, 10, 10), (10, 205, 10), (10, 10, 205)
    cases = (
        (_meta(), red),
        (_meta(instance="cafef00d", status="pending"), green),
        (_meta(snapshot=7), blue),
    )
    with Dashboard(settings, _RUN) as board:
        children = []
        readers = []
        try:
            for index, (meta, color) in enumerate(cases):
                receiver, sender = context.Pipe(duplex=False)
                readers.append(receiver)
                with sender:
                    child = context.Process(
                        target=_publish, args=(board.bus, index, meta, color, sender)
                    )
                    child.start()
                    children.append(child)
            observed = []
            for index, (receiver, (_, color)) in enumerate(zip(readers, cases, strict=True)):
                assert receiver.poll(_WAIT)
                accepted, meta = receiver.recv()
                assert accepted
                observed.append(meta)
                _check_jpeg(_get(board, f"/live/{index}"), meta, color)
            assert [row["meta"] for row in _status(board)["streams"]] == observed
        finally:
            for receiver in readers:
                receiver.close()
            for child in children:
                _stop(child)


def test_expiry_finish_and_restart_fence_old_frames(settings):
    settings = replace(settings, stale_seconds=0.4)
    with Dashboard(settings, _RUN) as board:
        color = (204, 31, 98)
        rgb = _rgb(color)
        stale_heartbeat = time.monotonic_ns() - 500_000_000
        assert board.update({"stage": "stream", "heartbeat_ns": stale_heartbeat})
        assert _status(board)["state"]["age_ms"] >= 500
        original = _meta(generation=4, present=40, step=4)
        assert board.bus.frame(0, original, rgb)
        _check_jpeg(_get(board, "/live/0"), original, color)
        for old in (
            _meta(generation=3, present=42),
            _meta(generation=4, present=39, step=5),
            _meta(generation=4, present=41, step=2),
            _meta(generation=4, present=41, instance="ffffffff", step=5),
            _meta(generation=4, present=41, segment=3, step=5),
            _meta(generation=4, present=41, ready_ns=original["ready_ns"], step=5),
            _meta(generation=5, present=41, ready_ns=original["ready_ns"] - 500_000_000),
        ):
            assert not board.bus.frame(0, old, rgb)
        assert not board.bus.finish(0, 3, "accepted")
        # The socket write may briefly hold the publication gate after delivery.
        _until(lambda: board.bus.finish(0, 4, "rejected"))
        assert board.bus.finish(0, 4, "rejected")
        assert not board.bus.finish(0, 4, "accepted")
        assert not board.bus.frame(0, _meta(generation=4, present=45, step=5), rgb)
        assert _get(board, "/live/0")[0] == 204
        assert _status(board)["streams"][0]["status"] == "rejected"

        restart = _meta(
            generation=5, instance="ffffffff", step=0, status="opening", action=None, received=None
        )
        assert board.bus.frame(0, restart, rgb)
        assert not board.bus.frame(0, _meta(generation=4, present=100, step=6), rgb)
        assert _status(board)["streams"][0]["meta"] == restart

        def get_restart():
            reply = _get(board, "/live/0")
            return reply if reply[0] == 200 else None

        _check_jpeg(_until(get_restart), restart, color)

        def stale():
            stream = _status(board)["streams"][0]
            return stream if stream["status"] == "stale" else None

        expired = _until(stale)
        assert expired["live"] is False and expired["meta"] is None and expired["age_ms"] >= 400
        served = board.stats()["served"]
        assert _get(board, "/live/0")[0] == 204
        assert board.stats()["served"] == served
        assert board.stats()["stale"] == 1
        assert board.bus.finish(0, 6, "closed")
        assert not board.bus.frame(0, _meta(generation=6, instance="ffffffff", present=4), rgb)
        assert _status(board)["streams"][0]["status"] == "closed"


def test_slow_readers_are_bounded_and_other_routes_work(settings):
    settings = replace(settings, preview_width=854)
    with Dashboard(settings, _RUN) as board:
        rgb = np.random.default_rng(734).integers(0, 256, size=_SHAPE, dtype=np.uint8)
        meta = _meta()
        assert board.bus.frame(0, meta, rgb)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as slow:
            slow.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
            slow.settimeout(_WAIT)
            slow.connect(_address(board))
            host, port = _address(board)
            slow.sendall(f"GET /live/0 HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode("ascii"))
            _until(lambda: board.stats()["encoded"] == 1 and board.stats()["clients"] == 1)
            assert board.stats()["served"] == 0
            with socket.create_connection(_address(board), timeout=_WAIT) as incomplete:
                incomplete.sendall(b"GET /api/status HTTP/1.1\r\n")
                _until(lambda: board.stats()["clients"] == 2)
                assert _status(board)["streams"][0]["meta"] == meta
                code, headers, body = _get(board, "/live/0")
                assert code == 200 and json.loads(headers["X-Frame"]) == meta
                assert len(body) > 64 * 1024 and board.stats()["encoded"] == 1
                _until(lambda: board.bus.finish(0, 1, "closed"))
                assert _status(board)["streams"][0]["live"] is False
                assert _get(board, "/live/0")[0] == 204
                _until(lambda: board.stats()["clients"] == 0)
                assert incomplete.recv(1) == b""
            assert board.stats()["served"] == 1


def test_excess_connections_are_rejected_without_queueing(settings):
    with Dashboard(settings, _RUN) as board, ExitStack() as connections:
        clients = [
            connections.enter_context(socket.create_connection(_address(board), timeout=_WAIT))
            for _ in range(settings.max_clients)
        ]
        _until(lambda: board.stats()["clients"] == settings.max_clients)
        with socket.create_connection(_address(board), timeout=_WAIT) as overflow:
            assert overflow.recv(1) == b""
        clients.pop().close()
        _until(lambda: board.stats()["clients"] == settings.max_clients - 1)
        assert _status(board)["state"] == {}


def test_killed_publisher_releases_only_its_lane(settings):
    context = multiprocessing.get_context("spawn")
    with Dashboard(settings, _RUN) as board:
        color = (105, 7, 13)
        rgb = _rgb(color)
        before = _meta()
        assert board.bus.frame(0, before, rgb)
        _check_jpeg(_get(board, "/live/0"), before, color)
        left, right = context.Pipe()
        publisher = context.Process(target=_interrupted_publisher, args=(board.bus, right))
        try:
            with right:
                publisher.start()
            with left:
                assert left.poll(_WAIT)
                assert left.recv()
                assert not board.bus.frame(0, _meta(present=2), rgb)
                assert _get(board, "/live/0")[0] == 204
                assert board.bus.frame(1, _meta(), rgb)
        finally:
            _stop(publisher)
        assert _get(board, "/live/0")[0] == 204
        restart = _meta(generation=2, instance="eeeeeeee")
        assert board.bus.frame(0, restart, rgb)
        _check_jpeg(_get(board, "/live/0"), restart, color)


def test_crashed_web_isolated_and_context_can_restart_same_port(settings):
    with Dashboard(settings, _RUN) as board:
        _, port = _address(board)
        old_bus = board.bus
        board._worker.kill()
        board._worker.join(_WAIT)
        assert not board._worker.is_alive()
        assert board.stats()["clients"] == 0
        assert not board.update({"stage": "finished"})
        assert not old_bus.frame(0, _meta(), _rgb((10, 20, 30)))
        assert not old_bus.finish(0, 1, "closed")
    assert board.url is None and board.bus is None
    assert board.stats()["encoded"] == 0
    with Dashboard(replace(settings, port=port), "0" * 20) as restarted:
        assert _status(restarted)["run"] == "0" * 20
        assert not old_bus.frame(0, _meta(), _rgb((1, 2, 3)))
        assert _status(restarted)["streams"][0]["status"] == "idle"

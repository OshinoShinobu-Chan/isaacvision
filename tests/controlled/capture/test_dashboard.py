import http.client
import io
import json
import os
import queue
import socket
import struct
import tempfile
import threading
import time
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from isaacvision.controlled.capture import dashboard

PREVIEW = "previews/" + "a" * 64 + ".png"
OTHER_PREVIEW = "previews/" + "b" * 64 + ".png"


def png(width=854, height=480):
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = (b"\0" + b"\x64\xa0\x8d" * width) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


class _ControlledDashboardTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = base / "run"
        self.root.mkdir()
        self.outside = base / "outside"
        self.outside.mkdir()
        (self.root / "previews").mkdir()
        self.status_path = self.root / "status.json"
        stamp = time.time()
        self.status = {
            "format": "iv-monitor/1",
            "run_id": "试采-01",
            "state": "running",
            "started_at": stamp - 60,
            "updated_at": stamp,
            "total": 25,
            "captured": 9,
            "failed": 1,
            "certified": 2,
            "rate_per_min": 8.5,
            "bytes": 250000,
            "budget_bytes": 10000000,
            "message": "正在处理",
            "workers": [{
                "id": 3, "state": "running", "episode_id": "房间 01", "tags": ["房间", "遮挡"],
                "captured": 9, "failed": 1, "updated_at": stamp, "message": "",
            }],
            "recent": [{
                "path": PREVIEW, "episode_id": "房间 01", "worker": 3, "tags": ["房间", "遮挡"],
                "captured_at": stamp,
            }],
        }

    def publish(self):
        pending = self.root / ".status.pending"
        pending.write_text(json.dumps(self.status, ensure_ascii=False), encoding="utf-8")
        pending.replace(self.status_path)

    def test_standalone_cli_announces_the_bound_port_only_after_success(self):
        from isaacvision.controlled.__main__ import main

        output, errors = io.StringIO(), io.StringIO()
        with (redirect_stdout(output), redirect_stderr(errors),
              patch.object(dashboard._DashboardServer, "serve_forever", autospec=True) as serve):
            self.assertEqual(main(["dashboard", str(self.root), "--port", "0"]), 0)
            server = serve.call_args.args[0]
            self.assertGreater(server.server_port, 0)
            self.assertEqual(output.getvalue(), f"监控面板 http://127.0.0.1:{server.server_port}/\n")
            self.assertEqual(main(["dashboard", str(self.root / "missing"), "--port", "0"]), 2)
            self.assertEqual(output.getvalue().count("http://"), 1)
            serve.assert_called_once()

    def start(self, *, refresh=60):
        server = dashboard.create_server(self.root, port=0, refresh=refresh)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.server = server
        self.assertEqual(server.server_address[0], "127.0.0.1")
        self.assertGreater(server.server_port, 0)

    def request(self, target, *, method="GET", headers=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=2)
        try:
            connection.request(method, target, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.headers, response.read()
        finally:
            connection.close()

    def test_chinese_page_assets_status_and_png(self):
        self.publish()
        picture = png()
        (self.root / PREVIEW).write_bytes(picture)
        self.start(refresh=4)

        status, headers, html = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("受控采集监控", html.decode())
        self.assertIn("独立重放成功", html.decode())
        self.assertIn("训练认证通过", html.decode())
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        self.assertEqual(headers["X-Dashboard-Refresh-Seconds"], "4")
        for route, mime in (("/dashboard.css", "text/css"), ("/dashboard.js", "text/javascript")):
            with self.subTest(route=route):
                status, headers, body = self.request(route)
                self.assertEqual(status, 200)
                self.assertTrue(headers["Content-Type"].startswith(mime))
                self.assertTrue(body)

        status, headers, body = self.request("/status.json")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("application/json"))
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(json.loads(body), {**self.status, "replayed": 0})
        self.status["replayed"] = 6
        self.publish()
        self.assertEqual(json.loads(self.request("/status.json")[2]), self.status)

        status, headers, body = self.request("/" + PREVIEW)
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "image/png")
        self.assertEqual(body, picture)
        status, headers, body = self.request("/" + PREVIEW, method="HEAD")
        self.assertEqual((status, int(headers["Content-Length"]), body), (200, len(picture), b""))

    def test_missing_and_invalid_snapshots_then_atomic_recovery(self):
        self.start()
        self.assertEqual(self.request("/status.json")[0], 404)
        for payload in (b"{", b"[" * 1500, b"\xff", b" " * (512 * 1024 + 1)):
            with self.subTest(payload_size=len(payload)):
                self.status_path.write_bytes(payload)
                self.assertEqual(self.request("/status.json")[0], 503)
                self.assertEqual(self.request("/" + PREVIEW)[0], 404)
        self.publish()
        body = self.status_path.read_text(encoding="utf-8").replace(
            '"state": "running"', '"state": "running", "state": "ready"', 1
        )
        self.status_path.write_text(body, encoding="utf-8")
        self.assertEqual(self.request("/status.json")[0], 503)
        for key, value in (("captured", True), ("rate_per_min", float("inf")), ("replayed", 10),
                           ("message", "不安全\u202e"), ("unknown", "不公开")):
            with self.subTest(key=key):
                previous = self.status.copy()
                self.status[key] = value
                self.publish()
                self.assertEqual(self.request("/status.json")[0], 503)
                self.status = previous
        self.publish()
        self.assertEqual(self.request("/status.json")[0], 200)

    def test_markup_stays_json_data_and_cross_origin_requests_are_denied(self):
        text = '</script><img src="/private" onerror="alert(1)">'
        self.status["message"] = text
        self.status["workers"][0]["tags"].append(text)
        self.publish()
        self.start()
        status, _, body = self.request("/status.json")
        self.assertEqual(status, 200)
        self.assertNotIn(b"<", body)
        self.assertEqual(json.loads(body)["message"], text)
        for headers in (
            {"Host": "untrusted.invalid"},
            {"Origin": "http://untrusted.invalid"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("/status.json", headers=headers)[0], 403)
        status, headers, _ = self.request("/status.json", method="POST")
        self.assertEqual((status, headers["Allow"]), (405, "GET, HEAD"))
        self.assertEqual(json.loads(self.status_path.read_text(encoding="utf-8")), self.status)

    def test_only_exact_paths_and_currently_listed_previews_are_served(self):
        self.publish()
        self.start()
        (self.root / "private.txt").write_text("private", encoding="utf-8")
        (self.root / OTHER_PREVIEW).write_bytes(png())
        for route in (
            "/private.txt", "/.status.pending", "/previews/", "/" + OTHER_PREVIEW,
            "/status.json?other", "//status.json", "/%73tatus.json", "/previews/../status.json",
            "/previews/%2e%2e/status.json", "/previews\\" + "a" * 64 + ".png",
        ):
            with self.subTest(route=route):
                self.assertEqual(self.request(route)[0], 404)
        self.status["recent"][0]["path"] = OTHER_PREVIEW
        self.publish()
        self.assertEqual(self.request("/" + OTHER_PREVIEW)[0], 200)
        self.status["recent"] = []
        self.publish()
        self.assertEqual(self.request("/" + OTHER_PREVIEW)[0], 404)

    def test_linked_files_directories_and_nonregular_files_are_never_served(self):
        self.publish()
        self.start()
        photo = self.outside / "a.png"
        photo.write_bytes(png())
        path = self.root / PREVIEW
        path.symlink_to(photo)
        self.assertEqual(self.request("/" + PREVIEW)[0], 404)
        path.unlink()
        os.link(photo, path)
        self.assertEqual(self.request("/" + PREVIEW)[0], 404)
        path.unlink()
        os.mkfifo(path)
        self.assertEqual(self.request("/" + PREVIEW)[0], 404)
        path.unlink()
        path.parent.rmdir()
        path.parent.symlink_to(self.outside, target_is_directory=True)
        (self.outside / path.name).write_bytes(png())
        self.assertEqual(self.request("/" + PREVIEW)[0], 404)

        outside_status = self.outside / "status.json"
        self.status_path.replace(outside_status)
        self.status_path.symlink_to(outside_status)
        self.assertEqual(self.request("/status.json")[0], 503)
        self.status_path.unlink()
        os.link(outside_status, self.status_path)
        self.assertEqual(self.request("/status.json")[0], 503)
        self.status_path.unlink()
        os.mkfifo(self.status_path)
        self.assertEqual(self.request("/status.json")[0], 503)

    def test_incorrect_png_and_unsafe_status_paths_are_rejected(self):
        self.publish()
        self.start()
        path = self.root / PREVIEW
        for invalid in (b"<html>private</html>", png(width=853), png()[:-1], b"\0" * (4 * 1024 * 1024 + 1)):
            with self.subTest(size=len(invalid)):
                path.write_bytes(invalid)
                self.assertEqual(self.request("/" + PREVIEW)[0], 404)
        self.status["recent"][0]["path"] = "../" + PREVIEW
        self.publish()
        self.assertEqual(self.request("/status.json")[0], 503)

    def test_temporary_status_is_optional_strict_and_js_safe(self):
        self.publish()
        self.start()
        self.assertEqual(self.request("/status.json")[0], 200)

        limit_js = (1 << 53) - 1
        self.status["temporary"] = {
            "limit_bytes": 4_000_000,
            "sampled_bytes": 750_000,
            "sampled_peak_bytes": 900_000,
            "reserved_peak_bytes": 1_200_000,
            "history_complete": True,
        }
        self.publish()
        status, _, body = self.request("/status.json")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["temporary"], self.status["temporary"])

        # Sampling may legitimately exceed the configured limit, including at
        # the largest integer JavaScript represents exactly.
        for temporary in (
            {
                "limit_bytes": 100,
                "sampled_bytes": 150,
                "sampled_peak_bytes": 1_000_000_000,
                "reserved_peak_bytes": 100,
                "history_complete": False,
            },
            {
                "limit_bytes": limit_js,
                "sampled_bytes": limit_js,
                "sampled_peak_bytes": limit_js,
                "reserved_peak_bytes": limit_js,
                "history_complete": True,
            },
            {
                "limit_bytes": 1,
                "sampled_bytes": 0,
                "sampled_peak_bytes": 0,
                "reserved_peak_bytes": 0,
                "history_complete": False,
            },
        ):
            with self.subTest(temporary=temporary):
                self.status["temporary"] = temporary
                self.publish()
                self.assertEqual(json.loads(self.request("/status.json")[2])["temporary"], temporary)

        valid = {
            "limit_bytes": 1000,
            "sampled_bytes": 300,
            "sampled_peak_bytes": 500,
            "reserved_peak_bytes": 600,
            "history_complete": True,
        }
        self.status.pop("temporary")
        self.publish()
        self.assertEqual(self.request("/status.json")[0], 200)
        for key in valid:
            with self.subTest(partial_group=key):
                partial = dict(valid)
                del partial[key]
                self.status["temporary"] = partial
                self.publish()
                self.assertEqual(self.request("/status.json")[0], 503)

        invalid_values = [
            None, [], "temporary", 1,
            {**valid, "extra": 0},
            {**valid, "limit_bytes": 0},
            {**valid, "limit_bytes": -1},
            {**valid, "limit_bytes": True},
            {**valid, "limit_bytes": 1000.0},
            {**valid, "limit_bytes": "1000"},
            {**valid, "limit_bytes": limit_js + 1},
            {**valid, "sampled_bytes": -1},
            {**valid, "sampled_bytes": True},
            {**valid, "sampled_bytes": 1.0},
            {**valid, "sampled_bytes": limit_js + 1},
            {**valid, "sampled_peak_bytes": -1},
            {**valid, "sampled_peak_bytes": True},
            {**valid, "sampled_peak_bytes": 1.0},
            {**valid, "sampled_peak_bytes": limit_js + 1},
            {**valid, "sampled_peak_bytes": 299},
            {**valid, "reserved_peak_bytes": -1},
            {**valid, "reserved_peak_bytes": True},
            {**valid, "reserved_peak_bytes": 1.0},
            {**valid, "reserved_peak_bytes": limit_js + 1},
            {**valid, "reserved_peak_bytes": 1001},
            {**valid, "history_complete": 0},
            {**valid, "history_complete": 1},
            {**valid, "history_complete": "true"},
            {**valid, "history_complete": None},
        ]
        for temporary in invalid_values:
            with self.subTest(temporary=temporary):
                self.status["temporary"] = temporary
                self.publish()
                self.assertEqual(self.request("/status.json")[0], 503)
        self.status.pop("temporary")
        self.publish()
        self.assertEqual(self.request("/status.json")[0], 200)

    def test_temporary_panel_assets_distinguish_samples_limits_and_missing_history(self):
        self.publish()
        self.start()
        html = self.request("/")[2].decode()
        for label in ("暂存状态", "当前采样", "已采样峰值", "预留峰值", "限额"):
            with self.subTest(label=label):
                self.assertIn(label, html)
        for element_id in (
            "temporary-panel", "temporary-status", "temporary-sampled", "temporary-sampled-peak",
            "temporary-reserved-peak", "temporary-limit", "temporary-note",
        ):
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', html)
        script = self.request("/dashboard.js")[2].decode()
        for copy in (
            "旧状态未记录", "历史完整", "历史缺失",
            "无法追溯已有历史", "仅反映已记录范围", "不代表连续实测",
        ):
            with self.subTest(copy=copy):
                self.assertIn(copy, script)

    def test_symlink_ancestors_are_rejected_and_original_root_stays_pinned(self):
        self.publish()
        alias = self.root.parent / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(OSError):
            dashboard.create_server(alias, port=0)
        (self.root / "nested").mkdir()
        with self.assertRaises(OSError):
            dashboard.create_server(alias / "nested", port=0)
        self.start()
        self.root.rename(self.root.parent / "original")
        self.root.symlink_to(self.outside, target_is_directory=True)
        (self.outside / "status.json").write_text("not the original", encoding="utf-8")
        self.assertEqual(json.loads(self.request("/status.json")[2])["run_id"], self.status["run_id"])

    def test_saturated_request_slots_recover(self):
        self.publish()
        self.start()
        started = queue.Queue()
        finished = queue.Queue()
        accept = self.server.process_request_thread

        def record_start(request, client):
            started.put(client)
            try:
                accept(request, client)
            finally:
                finished.put(client)

        with patch.object(self.server, "process_request_thread", side_effect=record_start), patch.object(
            dashboard, "_REQUEST_SECONDS", 12
        ):
            clients = []
            try:
                for _ in range(dashboard._MAX_CLIENTS):
                    client = socket.create_connection(self.server.server_address, timeout=2)
                    clients.append(client)
                    client.sendall(b"GET / HTTP/1.1\r\n")
                    started.get(timeout=2)
                with socket.create_connection(self.server.server_address, timeout=2) as extra:
                    # The server closes excess connections without allocating a thread.
                    self.assertEqual(extra.recv(1), b"")
            finally:
                for client in clients:
                    client.close()
            for _ in clients:
                finished.get(timeout=2)
        self.assertEqual(self.request("/status.json")[0], 200)

    def test_partial_request_headers_time_out(self):
        self.publish()
        self.start()
        with patch.object(dashboard, "_REQUEST_SECONDS", 0.15), \
                socket.create_connection(self.server.server_address, timeout=2) as client:
            client.sendall(b"GET / HTTP/1.1\r\n")
            self.assertEqual(client.recv(1), b"")
        self.assertEqual(self.request("/status.json")[0], 200)

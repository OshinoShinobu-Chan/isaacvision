"""Tests for the read-only capture preview window and pixel conversion."""

from __future__ import annotations

import os
import pathlib
import tempfile
import tkinter as tk
import unittest

from isaacvision.capture.archive import Archive
from isaacvision.capture.preview import PreviewWindow, open_preview, to_ppm


def _bgra_colors(width: int, height: int) -> bytes:
    # Bottom-up rows: bottom [blue, white], top [red, green].
    bottom = [(255, 0, 0, 255), (255, 255, 255, 255)]
    top = [(0, 0, 255, 255), (0, 255, 0, 255)]
    rows = [bottom] * (height - 1) + [top]
    return bytes(channel for row in rows for pixel in row for channel in pixel)


def _meta(seq: int) -> dict:
    return {
        "frame_id": seq,
        "present_seq": seq + 10,
        "timestamp_ns": seq * 1_000_000,
        "width": 2,
        "height": 2,
        "observation": {
            "game_frame": 500 + seq,
            "player_character_id": 7,
            "coins": 3,
            "bombs": 1,
            "keys": 2,
            "paused": False,
        },
    }


class ToPpmTests(unittest.TestCase):
    def test_flip_and_color_order(self) -> None:
        ppm, width, height = to_ppm(_bgra_colors(2, 2), 2, 2)
        self.assertEqual(ppm[:11], b"P6\n2 2\n255\n")
        self.assertEqual((width, height), (2, 2))
        self.assertEqual(
            ppm[11:],
            bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]),
        )

    def test_downscale_keeps_whole_frame_and_aspect(self) -> None:
        # Top row BGRA: red, green, blue, white; bottom row: black x4.
        top = bytes([0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255])
        pixels = bytes([0, 0, 0, 255]) * 4 + top
        ppm, width, height = to_ppm(pixels, 4, 2, max_width=2, max_height=2)
        self.assertEqual((width, height), (2, 1))
        self.assertEqual(ppm[:11], b"P6\n2 1\n255\n")
        # Top row kept, every second column kept: red then blue.
        self.assertEqual(ppm[11:], bytes([255, 0, 0, 0, 0, 255]))
        with self.assertRaises(ValueError):
            to_ppm(b"\x00" * 4, 2, 2)


class PreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root_dir = pathlib.Path(self.temp.name)
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk unavailable: {exc}")
        self.root.withdraw()

    def tearDown(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _write_block(self, name: str, frames: int = 2, trace: bytes = b"") -> pathlib.Path:
        folder = self.root_dir / name / "segment"
        folder.mkdir(parents=True)
        archive = Archive(folder, "lossless", lambda extra: True)
        for seq in range(frames):
            archive.write(_meta(seq), _bgra_colors(2, 2), trace)
        archive.close()
        return next(folder.glob("*.ivc"))

    def test_open_preview_creates_child_window(self) -> None:
        self._write_block("run")
        open_preview(self.root, self.root_dir)
        children = [w for w in self.root.winfo_children() if isinstance(w, tk.Toplevel)]
        self.assertEqual(len(children), 1)
        children[0].withdraw()
        self.assertTrue(children[0].winfo_exists())
        children[0].destroy()

    def test_default_latest_step_and_check(self) -> None:
        older = self._write_block("older")
        latest = self._write_block("newer", frames=2)
        # Fast Windows writes may otherwise share one filesystem timestamp.
        earlier = latest.stat().st_mtime - 5
        os.utime(older, (earlier, earlier))
        view = PreviewWindow(self.root, self.root_dir)
        try:
            view.window.withdraw()
            self.assertEqual(view.files[0].parent.parent.name, "newer")
            self.assertEqual(view.current, latest)
            self.assertEqual(view.frame_count, 1)
            self.assertIn("帧号 0", view.info_var.get())
            self.assertIn("呈现号 10", view.info_var.get())
            self.assertIn("分辨率 2×2", view.info_var.get())
            self.assertIn("观测 game_frame 500", view.info_var.get())
            detail = view.detail_var.get()
            for text in ("角色 7", "金币 3", "炸弹 1", "钥匙 2", "暂停 否", "trace 长度 0 字节"):
                self.assertIn(text, detail)
            self.assertNotEqual(view.image_label.cget("image"), "")
            view.next_frame()
            self.assertEqual(view.frame_count, 2)
            self.assertIn("帧号 1", view.info_var.get())
            view.next_frame()
            self.assertEqual(view.frame_count, 2)
            self.assertIn("已到块末尾", view.check_var.get())
            view.check_block()
            self.assertIn("共 2 帧", view.check_var.get())
        finally:
            view.close()

    def test_full_check_rejects_bad_trace_even_with_valid_pixels(self):
        self._write_block("invalid", trace=b"raw-trace")
        view = PreviewWindow(self.root, self.root_dir)
        try:
            self.assertEqual(view.frame_count, 1)
            view.check_block()
            self.assertIn("检查失败", view.check_var.get())
        finally:
            view.close()

    def test_bad_block_is_reported(self) -> None:
        bad = self.root_dir / "badrun" / "segment" / "block-000001.ivc"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"not a block")
        view = PreviewWindow(self.root, self.root_dir)
        try:
            view.window.withdraw()
            self.assertIn("无法读取 block-000001.ivc", view.info_var.get())
            view.check_block()
            self.assertIn("检查失败", view.check_var.get())
        finally:
            view.close()


if __name__ == "__main__":
    unittest.main()

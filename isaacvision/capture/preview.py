"""Read-only Tk preview for diagnostic capture blocks."""

from __future__ import annotations

import pathlib
import tkinter as tk
from collections.abc import Iterator
from tkinter import ttk

import numpy as np

from isaacvision.capture.archive import read_block

__all__ = ["PreviewWindow", "open_preview", "to_ppm"]

MAX_WIDTH = 480
MAX_HEIGHT = 320
_SAMPLE_NOTICE = "仅供试采检查 · 未通过训练入库验收"
_FIELDS = (
    ("player_character_id", "角色"),
    ("coins", "金币"),
    ("bombs", "炸弹"),
    ("keys", "钥匙"),
    ("paused", "暂停"),
)


def to_ppm(pixels: bytes, width: int, height: int,
           max_width: int = MAX_WIDTH, max_height: int = MAX_HEIGHT) -> tuple[bytes, int, int]:
    """Convert bottom-up BGRA8 pixels to a bounded top-down RGB PPM image.

    Notes:
        Only whole-frame output is produced; the full image is kept and
        optionally subsampled by an integer step so aspect ratio is preserved
        without allocating extra image files. Raises ValueError on size mismatch.

    Attributes:
        None (function).
    """
    if len(pixels) != width * height * 4:
        raise ValueError("像素长度与分辨率不符")
    frame = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4)
    step = max(1, -(-width // max_width), -(-height // max_height))
    rgb = frame[::-step, ::step, 2::-1]
    out_h, out_w = rgb.shape[:2]
    ppm = b"P6\n%d %d\n255\n" % (out_w, out_h) + np.ascontiguousarray(rgb).tobytes()
    return ppm, out_w, out_h


def _format_value(key: str, value: object) -> str:
    if value is None:
        return "—"
    if key == "paused":
        return "是" if value is True else "否" if value is False else str(value)
    return str(value)


class PreviewWindow:
    """Read-only Tk window for stepping through one capture block at a time.

    Notes:
        Only finalized ``*.ivc`` blocks under ``runs_dir/{run}/{segment}/`` are
        listed; nothing outside ``runs_dir`` is scanned and no file is written.
        Stepping decodes pixels lazily and shows the trace length. A full
        check also validates IVT1 records and counters. Closing the window stops
        reading; the parent window is left untouched.

    Attributes:
        parent (tk.Misc): Owner widget for the child window.
        runs_dir (pathlib.Path): Root directory scanned for block files.
        window (tk.Toplevel): Child window owned by this object.
        files (list[pathlib.Path]): Candidate blocks, newest first.
        current (pathlib.Path | None): Block whose frames are being shown.
        frame_count (int): Frames successfully displayed from ``current``.
    """

    def __init__(self, parent: tk.Misc, runs_dir: pathlib.Path) -> None:
        self.parent = parent
        self.runs_dir = pathlib.Path(runs_dir)
        self.window = tk.Toplevel(parent)
        self.window.title("IsaacVision · 试采回看")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.files: list[pathlib.Path] = []
        self.current: pathlib.Path | None = None
        self.frame_count = 0
        self._records: Iterator[tuple[dict, bytes, bytes]] | None = None
        self._photo: tk.PhotoImage | None = None
        self._build()
        self._populate()

    def _build(self) -> None:
        body = ttk.Frame(self.window, padding=10)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=_SAMPLE_NOTICE, foreground="#8a4b00").pack(anchor="w", pady=(0, 6))
        ttk.Label(body, text="数据目录：" + str(self.runs_dir), wraplength=560).pack(anchor="w")
        select = ttk.Frame(body)
        select.pack(fill="x", pady=4)
        self.listbox = tk.Listbox(select, height=6, width=79, exportselection=False)
        bar = ttk.Scrollbar(select, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.listbox.pack(side="left", fill="x", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        controls = ttk.Frame(body)
        controls.pack(fill="x", pady=4)
        self.next_button = ttk.Button(controls, text="下一帧", command=self.next_frame)
        self.next_button.pack(side="left")
        ttk.Button(controls, text="完整检查此块", command=self.check_block).pack(side="left", padx=6)
        scroll = ttk.Frame(body, height=MAX_HEIGHT + 4)
        scroll.pack(anchor="w", pady=4)
        self.image_label = ttk.Label(scroll)
        self.image_label.pack()
        self.info_var = tk.StringVar(value="未载入数据块")
        self.detail_var = tk.StringVar(value="")
        self.check_var = tk.StringVar(value="")
        ttk.Label(body, textvariable=self.info_var, wraplength=560).pack(anchor="w")
        ttk.Label(body, textvariable=self.detail_var, wraplength=560).pack(anchor="w")
        ttk.Label(body, textvariable=self.check_var, wraplength=560).pack(anchor="w", pady=(6, 0))
        ttk.Button(body, text="关闭", command=self.close).pack(anchor="e", pady=(8, 0))

    def _populate(self) -> None:
        try:
            found = [p for p in self.runs_dir.glob("*/*/block-*.ivc") if p.is_file()]
            found.sort(key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)
        except OSError:
            found = []
        self.files = found
        self.listbox.delete(0, "end")
        for path in self.files:
            try:
                label = str(path.relative_to(self.runs_dir))
            except ValueError:
                label = str(path)
            self.listbox.insert("end", label)
        if not self.files:
            self.info_var.set("未在该试采目录中找到已完成的 *.ivc 数据块。")
            self.next_button.state(["disabled"])
            return
        self.listbox.selection_set(0)
        self._open(self.files[0])

    def _on_select(self, _event: object = None) -> None:
        selected = self.listbox.curselection()
        if selected and selected[0] < len(self.files):
            path = self.files[selected[0]]
            if path != self.current:
                self._open(path)

    def _open(self, path: pathlib.Path) -> None:
        self._close_records()
        self.current = path
        self.frame_count = 0
        self.check_var.set("")
        try:
            self._records = read_block(path)
        except Exception as exc:  # noqa: BLE001 - bad block shown to user
            self._show_error(path, exc)
            return
        self._advance()

    def _advance(self) -> None:
        if self._records is None:
            return
        try:
            meta, pixels, trace = next(self._records)
        except StopIteration:
            self.next_button.state(["disabled"])
            self.check_var.set(f"已到块末尾，共显示 {self.frame_count} 帧。")
            return
        except Exception as exc:  # noqa: BLE001 - bad block shown to user
            self._close_records()
            self._show_error(self.current, exc, self.frame_count)
            return
        try:
            width, height = meta["width"], meta["height"]
            ppm, out_w, out_h = to_ppm(pixels, width, height)
            photo = tk.PhotoImage(master=self.window, data=ppm)
        except (KeyError, TypeError, ValueError, tk.TclError) as exc:
            self._show_error(self.current, ValueError(f"帧显示失败：{exc}"), self.frame_count)
            return
        self._photo = photo
        self.image_label.configure(image=photo)
        self.frame_count += 1
        self.next_button.state(["!disabled"])
        obs = meta.get("observation")
        obs = obs if isinstance(obs, dict) else {}
        self.info_var.set(
            f"帧号 {meta.get('frame_id', '—')} | 呈现号 {meta.get('present_seq', '—')} | "
            f"分辨率 {width}×{height}（显示 {out_w}×{out_h}） | "
            f"观测 game_frame {_format_value('game_frame', obs.get('game_frame'))}"
        )
        parts = [f"{name} {_format_value(key, obs.get(key))}" for key, name in _FIELDS]
        parts.append(f"trace 长度 {len(trace)} 字节")
        self.detail_var.set(" | ".join(parts))

    def next_frame(self) -> None:
        """Decode and show the next frame of the current block, if any."""
        self._advance()

    def check_block(self) -> None:
        """Validate every record in the current block and report the count."""
        path = self.current
        if path is None:
            self.check_var.set("没有可检查的数据块。")
            return
        count = 0
        try:
            for _ in read_block(path, diagnostic=True):
                count += 1
        except Exception as exc:  # noqa: BLE001 - bad block shown to user
            self.check_var.set(f"检查失败：已通过 {count} 帧，随后出错：{exc}")
            return
        self.check_var.set(f"完整检查通过：共 {count} 帧，记录长度、CRC、像素解码与绘制记录有效。")

    def _show_error(self, path: pathlib.Path | None, exc: Exception,
                    shown: int = 0) -> None:
        name = path.name if path is not None else "数据块"
        suffix = f"（此前已显示 {shown} 帧）" if shown else ""
        self.info_var.set(f"无法读取 {name}{suffix}：{exc}")
        self.detail_var.set("")
        self.image_label.configure(image="")
        self._photo = None

    def _close_records(self) -> None:
        records = self._records
        self._records = None
        if records is not None and hasattr(records, "close"):
            records.close()

    def show(self) -> None:
        """Show the child window above its parent."""
        self.window.deiconify()
        self.window.lift()

    def close(self) -> None:
        """Stop decoding and destroy only the child window."""
        self._close_records()
        self._photo = None
        if self.window.winfo_exists():
            self.window.destroy()


def open_preview(parent: tk.Misc, runs_dir: pathlib.Path) -> None:
    """Open the diagnostic block preview child window for ``runs_dir``."""
    PreviewWindow(parent, runs_dir).show()

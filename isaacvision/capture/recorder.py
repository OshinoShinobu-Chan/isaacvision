"""Associate observation log intervals and presented frames for local tests.

There is deliberately no conversion to a training sample. Even one valid Mod
line between two presents is only a diagnostic association until the logging
and rendering paths have been validated in the target game.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import uuid
import zlib
from pathlib import Path
from typing import Callable

from . import MAX_STATUS_BYTES
from .archive import Archive, QuotaError
from .budget import RunBudget
from .observer import Observer
from .trace import trace_summary


def _atomic_json(path: Path, data: dict, delays: tuple[float, ...], *, bounded: bool = False) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    if bounded and len(payload.encode("utf-8")) > MAX_STATUS_BYTES:
        payload = json.dumps({"status": "error", "detail": "采集状态过大，请查看片段统计。"}, ensure_ascii=False)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
        # Windows can reject replacement while another process has the file
        # open. Never truncate the published copy to work around that lock.
        for delay in delays:
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(delay)
        os.replace(tmp, path)
    except BaseException:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass  # A sharing violation can also prevent cleanup.
        raise


def save_json(path: Path, data: dict) -> None:
    """Strict checkpoints: retry short locks, propagate persistent storage errors."""
    _atomic_json(path, data, (0.002, 0.005, 0.010, 0.020, 0.040))


def save_status(path: Path, data: dict) -> None:
    """Keep UI updates out of the failure path for captured frames and quotas."""
    if isinstance(segment := data.get("last_segment"), dict):
        fields = ("frames", "sealed_frames", "partial_blocks", "bytes", "sample_hz", "native_session")
        data = {**data, "last_segment": {key: segment[key] for key in fields if key in segment}}
    for target in (path, path.with_name("status.fallback.json")):
        try:
            _atomic_json(target, data, (0.002,), bounded=True)
            return
        except OSError:
            # The next heartbeat publishes a fresh snapshot. No successful
            # write is required for capture, and no write can grant consent.
            continue


class Recorder:
    """Manage run boundaries, observation intervals and one bounded archive.

    Notes:
        One consumer and one game process per installation. Run IDs are local
        random identifiers. A continuation conservatively charges the last
        run's full recorded size, including incomplete blocks. Each new start
        gets a separate segment and its own independently decodable blocks.

    Attributes:
        root (Path): Private application directory containing ``runs``.
        codec (str): Either ``hevc`` or ``lossless``; constant for this session.
        observer (Observer): Incremental parser for the configured game log.
        session (str): Random per-process session ID shared across runs.
        folder (Path | None): Current segment directory, or None outside a run.
        stats (dict): Diagnostic counters for the last or active segment.
        reason (str): Human-readable stop reason, empty during normal operation.
    """

    def __init__(self, root: Path, log_path: Path, codec: str, environment: dict,
                 *, clock: Callable[[], float] = time.monotonic):
        self.root = root
        self.codec = codec
        self.observer = Observer(log_path)
        self.session = uuid.uuid4().hex
        self.folder: Path | None = None
        self.stats: dict = {}
        self.reason = ""
        self._clock = clock
        self._environment = environment
        self._archive: Archive | None = None
        self._video = None
        self._last_frame = -1
        self._closed_run = False
        self._start = self._checked = 0.0
        self._seen = 0.0
        self._base = self._elapsed = 0
        self._budget = RunBudget()
        self._free = 0
        self._closing = False
        (root / "runs").mkdir(parents=True, exist_ok=True)

    def _video_for_block(self, width: int, height: int):
        from .video import Encoder
        if self._video is None or (width, height) != (self._video.width, self._video.height):
            self._video = Encoder(width, height)
        else:
            # No cross-run references: the next output carries parameter
            # sets and its own IDR. The encoder checks that contract.
            self._video.restart()
        return self._video

    def prepare(self, width: int, height: int) -> None:
        """Open NVENC once while waiting for the first run, without reading any pixels."""
        if (self.codec == "hevc" and self._video is None
                and 2 <= width <= 8192 and 2 <= height <= 8192 and width * height <= 8388608):
            self._video_for_block(width, height)

    def _begin(self, continued: bool, offset: int) -> None:
        self.finish("new_start")
        self._closed_run = False
        self.reason = ""
        last_file = self.root / "last_run.json"
        last = {}
        if continued and last_file.is_file():
            last = json.loads(last_file.read_text("utf-8"))
        run = last.get("run_id", "")
        if not re.fullmatch(r"[0-9a-f]{32}", run):
            run = uuid.uuid4().hex
        runs = self.root / "runs"
        base = runs / run
        if base.resolve().parent != runs.resolve():
            raise ValueError("invalid run folder")
        self._elapsed = max(0, int(last.get("seconds", 0)))
        # Charge a full allocation unit per existing file for metadata and
        # partial clusters. A continuation after a crash also includes .part.
        self._base = max(int(last.get("charged", 0)), sum(
            p.stat().st_size + 4096 for p in base.rglob("*") if p.is_file()
        ))
        self._budget = RunBudget(used_bytes=self._base)
        self._free = shutil.disk_usage(runs).free
        if not self._budget.can_write(65536, self._free):
            self.reason = "本局配额或磁盘余量不足"
            self._closed_run = True
            return
        folder = base / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        folder.mkdir(parents=True)
        self._start = self._checked = self._clock()
        self._seen = float("-inf")
        self._log_start = offset
        self._closing = False
        self._archive = Archive(folder, self.codec, self._can_write,
                                video_factory=self._video_for_block)
        self.folder = folder
        self.stats = {
            "format": "IVC1", "session_id": self.session, "run_id": run,
            "continued": continued, "codec": self.codec,
            "training_eligible": False, "replay_complete": False,
            "association": "log_byte_interval_unverified",
            "environment": self._environment,
            "frames": 0, "unmatched": 0, "no_trace": 0, "trace_truncated": 0,
            "gaps_max_ms": 0.0,
            "first_ns": None, "last_ns": None, "submit_peak_us": 0,
            "copy_peak_us": 0, "status": "recording",
        }
        self._checkpoint()

    def _usage(self) -> int:
        # Includes a conservative allowance per possible block, game log
        # growth, manifest, status and temporary files. No second export copy.
        archive = self._archive
        if archive is None:
            return self._base
        growth = max(0, self.observer.cursor - self._log_start)
        return self._base + archive.bytes_written + growth + 65536 + archive.frames * 4096

    def _can_write(self, extra: int) -> bool:
        used = self._usage()
        # The budget's last observation can lag by a second. Account for
        # every newly encoded byte even between two rate decisions.
        delta = max(0, used - self._budget.used_bytes)
        return self._budget.can_write(extra + delta, self._free, closing=self._closing)

    def _checkpoint(self) -> None:
        if self.folder is None or self._archive is None:
            return
        seconds = max(0.0, self._clock() - self._start)
        self.stats.update(
            sealed_frames=self._archive.sealed_frames,
            partial_blocks=self._archive.partial_blocks,
            seconds=round(seconds, 3), bytes=self._archive.bytes_written,
            run_budget_used=self._usage(), suggested_hz=self._budget.hz,
            projected_bytes=self._budget.projected_bytes,
            mean_hz=round(self.stats["frames"] / seconds, 2) if seconds else 0.0,
        )
        if self.stats["frames"] > 1:
            period = self.stats["last_ns"] - self.stats["first_ns"]
            self.stats["sample_hz"] = round((self.stats["frames"] - 1) * 1e9 / period, 2)
        save_json(self.folder / "summary.json", self.stats)
        save_json(self.root / "last_run.json", {
            "run_id": self.stats["run_id"], "seconds": int(self._elapsed + seconds),
            "charged": self._usage(),
        })

    def _advance(self, end: int) -> list[dict]:
        if end < 0:
            return []
        generation = self.observer.generation
        events = self.observer.read_until(end)
        boundary = self.observer.generation != generation
        if boundary:
            self.finish("log_truncated")
            self._last_frame = -1
            self._closed_run = True  # Require an explicit start in the new log.
        frames = []
        for item in events:
            kind = item["kind"]
            if kind == "start":
                self._begin(item["continued"], end)
                boundary = True
            elif kind == "end":
                self.finish("game_end")
                self._closed_run = True
                boundary = True
            elif kind == "frame" and not self._closed_run:
                if self.folder is None:
                    # A late attachment may have missed the start. Never reset
                    # the byte allowance just because the boundary was lost.
                    self._begin(True, end)
                if self.folder is not None:
                    self._seen = self._clock()
                    frames.append(item)
        # Apply every lifecycle event even when its interval cannot identify a frame.
        return [] if boundary else frames

    def idle(self, end: int) -> None:
        """Follow control events while no captures are requested."""
        self._advance(end)

    def rate(self) -> int:
        if not self.folder or self.reason or self._clock() - self._seen > 1.0:
            return 0
        return self._budget.hz

    def accept(self, meta: dict, pixels: bytes, trace: bytes) -> bool:
        """Store only intervals with exactly one complete single-player observation."""
        start, end = meta["log_begin"], meta["log_end"]
        if start < 0 or end < start:
            if self.folder:
                self.stats["unmatched"] += 1
            return False
        generation = self.observer.generation
        self._advance(start)
        if self.observer.cursor != start:
            if self.folder:
                self.stats["unmatched"] += 1
            return False
        complete = self.observer.at_line_boundary
        frames = self._advance(end)
        if (generation != self.observer.generation or not self.folder or not self._archive
                or self.reason or len(frames) != 1
                or not complete or not self.observer.at_line_boundary
                or self.observer.cursor != end or frames[0]["seq"] <= self._last_frame):
            if self.folder:
                self.stats["unmatched"] += 1
            return False
        obs = frames[0]
        data = {**meta, "frame_id": obs["seq"], "observation": obs,
                "session_id": self.session, "training_eligible": False}
        if self.codec == "hevc":
            # For a future comparison with a lossless reference. The decoded
            # HEVC picture is not expected to match this pre-encoding digest.
            from xxhash import xxh3_64_hexdigest
            data["raw_xxh3_64"] = xxh3_64_hexdigest(pixels)
        else:
            data["raw_crc32"] = zlib.crc32(pixels)
        data.update(trace_summary(trace))
        try:
            self._archive.write(data, pixels, trace)
        except QuotaError:
            self.reason = "配额或磁盘余量不足，已停止本局采集"
            self.finish("quota")
            self._closed_run = True
            return False
        self._last_frame = obs["seq"]
        now = meta["timestamp_ns"]
        if self.stats["last_ns"] is not None:
            gap = (now - self.stats["last_ns"]) / 1e6
            self.stats["gaps_max_ms"] = max(self.stats["gaps_max_ms"], gap)
        else:
            self.stats["first_ns"] = now
        self.stats["last_ns"] = now
        self.stats["frames"] += 1
        self.stats["no_trace"] += int(not trace)
        self.stats["trace_truncated"] += int(data.get("trace_truncated", False))
        for k in ("submit", "copy"):
            field = f"{k}_peak_us"
            self.stats[field] = max(self.stats[field], meta.get(f"{k}_us", 0))
        return True

    def update(self, native: dict) -> None:
        """Keep the last native counters and refresh the disk budget once per second."""
        if not self.folder:
            return
        self.stats["native_session"] = native
        now = self._clock()
        if now - self._checked < 1.0:
            return
        self._checked = now
        self._free = shutil.disk_usage(self.folder).free
        self._budget.observe(self._elapsed + now - self._start, self._usage(), self._free)
        if not self._budget.hz:
            self.reason = "本局达到容量上限" if self._budget.reason == "quota" else "磁盘余量不足"
            self.finish(self._budget.reason)
            self._closed_run = True
        else:
            self._checkpoint()

    def finish(self, status: str) -> None:
        """Seal the active segment even when the game closes without a callback."""
        if not self._archive:
            return
        self._closing = True
        try:
            try:
                self._archive.close()
            except OSError as exc:
                self.stats["status"] = "error"
                try:
                    self._checkpoint()
                except OSError as checkpoint_error:
                    exc.add_note(f"Could not persist final statistics: {checkpoint_error}")
                raise
            self.stats["status"] = status
            self._checkpoint()
        finally:
            self._archive = None
            self.folder = None

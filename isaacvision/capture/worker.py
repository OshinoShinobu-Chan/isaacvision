"""Local, per-game recorder. No service, network listener or desktop capture."""

from __future__ import annotations

from contextlib import ExitStack
import math
import os
import sys
import threading
import time
from pathlib import Path

from . import CAPTURE_VERSION, consent, hud
from .aspect import WINDOW_SIZES, matches_aspect
from .bridge import (Bridge, CONSOLE_OPEN, CONSOLE_UNAVAILABLE, COUNT, STATUS,
                     WRONG_ASPECT, overlay_names)
from .recorder import Recorder, save_status
from .tray import Tray
from .validation import is_reparse, sha256


def _environment(game: Path, log: Path) -> dict:
    """Record only allowlisted settings and hashes; no Steam or player identifiers."""
    options = {}
    ini = log.with_name("options.ini")
    allowed = {"HudOffset", "BossHpOnBottom", "Fullscreen", "MaxRenderScale",
               "WindowWidth", "WindowHeight", "Language", "EnableMods"}
    for line in ini.read_text("utf-8-sig", errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key in allowed:
            try:
                options[key] = float(value) if key == "HudOffset" else int(value)
                if key == "HudOffset" and not math.isfinite(options[key]):
                    options[key] = None
            except ValueError:
                options[key] = None

    def digest(path: Path) -> str:
        return sha256(path).lower()

    observer = game / "mods/isaacvision_observer/main.lua"
    # Actual Mod activation cannot be inferred from installation alone.
    mods = sorted(digest(p) for p in (game / "mods").glob("*/main.lua")
                  if not is_reparse(p.parent) and not is_reparse(p) and p.is_file())
    return {
        "exe_sha256": digest(game / "isaac-ng.exe"),
        "addon_sha256": digest(game / "IsaacVision.addon32"),
        "observer_sha256": digest(observer), "installed_mod_scripts": mods,
        "settings": options, "resource_manifest_complete": False,
        "capture_version": CAPTURE_VERSION, "reshade_version": "6.9.1",
    }


def _description(recorder: Recorder, native: dict, paused: bool) -> str:
    if native.get("overlay_pending"):
        return "已暂停 · " + "、".join(native["overlay_pending"]) + " 组件已加载，请在助手主界面确认叠加层风险"
    if native["status"] == 2 and native.get("overlay_approved"):
        return "已确认叠加层风险，请切回游戏等待画面刷新"
    if native["status"] == CONSOLE_OPEN and paused:
        return "控制台已打开，采集暂停。关闭后仍需在托盘选择「继续采集」。"
    if recorder.reason:
        return recorder.reason
    if native["status"] not in (1, WRONG_ASPECT):
        return STATUS.get(native["status"], "组件状态未知")
    if paused:
        return "手动暂停，请在托盘选择「继续采集」"
    if native["status"] == WRONG_ASPECT:
        return f"{native['width']}×{native['height']} · {STATUS[WRONG_ASPECT]}"
    if not native["foreground"]:
        return "游戏不在前台，已暂停"
    if not recorder.rate():
        return "等待单人观测，请确认已启用 IsaacVision Observer；其他 Mod 无需卸载"
    s = recorder.stats
    if not s["frames"] and s["unmatched"] >= 30:
        return "观测与画面无法逐帧配对，尚未保存，请检查游戏日志"
    return (f"试采 {s['frames']} 帧 · 实际 {s.get('sample_hz', 0)} / 目标 {recorder.rate()} Hz · "
            f"{s.get('bytes', 0) / 1e6:.1f} MB · 未配对 {s['unmatched']} 帧")


class _StartupWindow:
    """Submit at most one resize and confirm it against actual game presents."""

    def __init__(self, selection: str):
        if not isinstance(selection, str) or selection not in WINDOW_SIZES:
            raise ValueError("无效的窗口尺寸，请在助手中重新选择。")
        self.target = WINDOW_SIZES[selection]
        self._deadline = None
        self._submitted = False
        self.message = ""

    def update(self, bridge: Bridge, native: dict, now: float) -> None:
        if self.target is None:
            return
        w, h = self.target
        if self._deadline is None:
            self._deadline = now + 10
        if (native["width"], native["height"]) == self.target:
            self.target = None
            self.message = ""
        elif now >= self._deadline:
            self.target = None
            self.message = f"启动时未能确认 {w}×{h}，请检查游戏窗口。"
        elif (not self._submitted and native["foreground"]
              and native["status"] in (1, 2, 5, WRONG_ASPECT, CONSOLE_OPEN)):
            hwnd = bridge.game_window()
            if not hwnd:
                return
            from .window_size import resize_client
            try:
                resize_client(hwnd, bridge.pid, w, h)
            except (OSError, ValueError) as exc:
                self.target = None
                self.message = f"启动时未调整窗口：{str(exc)[:120]}"
            else:
                self._submitted = True
                self._deadline = now + 3
                self.message = f"正在调整至 {w}×{h}。"


def _accept_frame(recorder: Recorder, packet: tuple[dict, bytes, bytes], native: dict) -> bool:
    # A queued slot can predate the latest window status, even during exit drain.
    meta, pixels, trace = packet
    size = meta["width"], meta["height"]
    if size != (native["width"], native["height"]) or not matches_aspect(*size):
        return False
    return recorder.accept(meta, pixels, trace)


def run_worker(bridge: Bridge, recorder: Recorder, *, game: Path | None = None,
               window_size: str = "keep") -> None:
    """Pump the ring until the user stops or the parent exits."""
    stopped, paused = threading.Event(), threading.Event()

    def pause(flag: bool) -> None:
        (paused.set if flag else paused.clear)()

    tray = Tray(lambda: os.startfile(recorder.root), pause, stopped.set)

    def may_record() -> bool:
        return not stopped.is_set() and not paused.is_set() and tray.is_running

    status_path = recorder.root / "status.json"
    request = 0
    last_notice = last_heartbeat = idle_at = 0.0
    text = ""
    last_packet = time.monotonic()
    reason = "game_exit"
    last_status = None
    pending = 0
    prompt = None
    meter = hud.Meter()
    monitor = hud.ModMonitor(game)
    warning = 0
    try:
        window = _StartupWindow(window_size)
        tray.start()
        while not stopped.is_set() and tray.is_running and bridge.alive():
            native = bridge.stats()
            now = time.monotonic()
            # Revoke the old request before checking for clicks on a changed set.
            missing = native.get("overlay_seen", 0) & ~native.get("overlay_approved", 0)
            if prompt and missing == pending and prompt.confirmed():
                bridge.approve_overlays(pending)
                native = bridge.stats()
                missing = native["overlay_seen"] & ~native["overlay_approved"]
            changed = missing != pending
            if changed:
                if prompt:
                    prompt.close()
                pending = missing
                prompt = consent.Pending(recorder.root, pending) if pending else None
                last_notice = 0
            # Dimensions and status are separate shared words. Fail closed if a
            # resize is visible before the native gate publishes its status.
            if native["status"] == 1 and not matches_aspect(native["width"], native["height"]):
                native = {**native, "status": WRONG_ASPECT}
            previous_message = window.message
            window.update(bridge, native, now)
            if window.message != previous_message:
                last_notice = 0
            enabled = (not pending and not paused.is_set() and native["foreground"]
                       and native["status"] == 1 and window.target is None)
            if enabled and not request:
                recorder.prepare(native["width"], native["height"])
            packet = bridge.take()
            accepted = False
            if packet is not None:
                last_packet = now
                if enabled and request and may_record():
                    accepted = _accept_frame(recorder, packet, native)
            elif now >= idle_at and (not request or not enabled or now - last_packet > 0.75):
                # Never advance the log cursor past an in-flight GL transfer.
                # After 750 ms the outstanding association expires.
                recorder.idle(native["log_end"])
                idle_at = now + 0.05
            recorder.update(native)
            adjusting = window.target is not None and native["status"] == 1
            badge = meter.update(recorder, native, paused.is_set() or adjusting, now, accepted)
            console_paused = native["status"] in (CONSOLE_OPEN, CONSOLE_UNAVAILABLE)
            mod_state = monitor.check(recorder, now, console_paused=console_paused)
            if mod_state != warning:
                warning = mod_state
                last_notice = 0
            bridge.display(warning or badge)
            desired = recorder.rate() if enabled and may_record() else 0
            if desired != request or now - last_heartbeat >= 0.25:
                bridge.request(desired)
                request = desired
                last_heartbeat = now
            if now >= last_notice or last_status != native["status"]:
                text = _description(recorder, native, paused.is_set())
                if warning:
                    text = hud.MOD_WARNINGS[warning] + (" " + text if pending else "")
                if adjusting and window.message and not (warning or pending or paused.is_set() or recorder.reason):
                    text = window.message
                elif window.message:
                    text += " " + window.message
                tray.update("IsaacVision · " + text)
                save_status(status_path, {"status": text, "native": native,
                                          "mod_warning": hud.MOD_WARNINGS.get(warning),
                                          "overlay_token": prompt.token if prompt else None,
                                          "diagnostic_only": True, "requested_hz": request})
                if changed and pending:
                    consent.show_assistant(recorder.root)
                last_notice = now + 1.0
                last_status = native["status"]
            if packet is None:
                bridge.wait()
        # Windows keeps our mapping alive after the game exits. Finish only
        # already published frames, never wait for outstanding GL transfers.
        if request:
            for _ in range(COUNT):
                if not may_record():
                    break
                packet = bridge.take()
                if packet is None or not may_record():
                    break
                _accept_frame(recorder, packet, native)
        if stopped.is_set() or not tray.is_running:
            reason = "user_stop"
    except BaseException:
        reason = "error"
        raise
    finally:
        with ExitStack() as cleanup:
            cleanup.callback(recorder.observer.close)
            cleanup.callback(recorder.finish, reason)
            cleanup.callback(tray.close)
            cleanup.callback(bridge.close)
            cleanup.callback(bridge.display, hud.ERROR if reason == "error" else hud.STOP)
            if prompt:
                prompt.close()
        detail = recorder.reason or (text if not recorder.stats else "")
        if (not detail and last_status in (WRONG_ASPECT, CONSOLE_OPEN, CONSOLE_UNAVAILABLE)
                and not recorder.stats.get("frames")):
            detail = text
        if pending:
            detail = "未确认叠加层风险：" + "、".join(overlay_names(pending)) + "。下次启动请在助手主界面确认。"
        if warning:
            detail = hud.MOD_WARNINGS[warning] + (" " + detail if pending else "")
        save_status(status_path, {"status": reason, "last_segment": recorder.stats, "detail": detail})


def start(pid: int, root: Path) -> int:
    """Validate consent, process identity and component versions before requesting pixels."""
    from .paths import data_root, prepare_data
    from .discovery import GAME_EXE, GAME_SHA256, log_path
    from .installation import read_binding
    from .setup import RESHADE_OPENGL_SHA256, check_addon, check_mod_directories

    bridge = None
    bundle: Path | None = None
    try:
        exe = Path(sys.executable).resolve()
        bundle = exe.parent
        config = read_binding(root, bundle)
        if not exe.samefile(bundle / "IsaacVision.exe"):
            raise ValueError("请重新安装采集助手")
        game = Path(config["game_dir"])
        log = log_path(game)
        if log != Path(config["log_path"]):
            raise ValueError("游戏日志路径已变更")
        bridge = Bridge(pid, game / GAME_EXE)
        check_mod_directories(game)
        if not (game / "mods/isaacvision_observer/main.lua").is_file():
            bridge.display(hud.MOD_MISSING)
            raise ValueError(hud.MOD_WARNINGS[hud.MOD_MISSING])
        env = _environment(game, log)
        if env["exe_sha256"].upper() != GAME_SHA256:
            raise ValueError("游戏版本已变更")
        if sha256(game / "opengl32.dll") != RESHADE_OPENGL_SHA256:
            raise ValueError("ReShade 版本已变更")
        check_addon(bundle, env["addon_sha256"].upper())
        if env["observer_sha256"].upper() != sha256(bundle / "payload/isaacvision_observer/main.lua"):
            bridge.display(hud.MOD_MISSING)
            raise ValueError(hud.MOD_WARNINGS[hud.MOD_MISSING])
        env["reshade_mode"] = config.get("reshade_mode", "unknown")
        if config["codec"] == "hevc":
            from .video import encoder_info
            env["video"] = encoder_info()
        data = prepare_data(bundle)
        run_worker(bridge, Recorder(data, log, config["codec"], env), game=game,
                   window_size=config.get("window_size", "keep"))
        return 0
    except Exception as exc:
        if bundle is not None:
            try:
                data = data_root(bundle)
                if data.is_dir():
                    save_status(data / "status.json", {"status": "error", "type": type(exc).__name__,
                                                       "detail": str(exc)[:300]})
            except (OSError, ValueError):
                pass
        return 1
    finally:
        if bridge:
            bridge.close()

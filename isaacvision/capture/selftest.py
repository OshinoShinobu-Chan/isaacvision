"""Non-interactive packaged-codec checks, without any game or installation changes."""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

from .archive import read_block, verify
from . import CAPTURE_VERSION, consent
from .aspect import WINDOW_SIZES, matches_aspect
from .preview import PreviewWindow
from .recorder import Recorder, save_json
from .setup import valid_bundle
from .trace import parse_trace
from .wizard import Wizard


def passed(report: dict, *, external_installer: bool = True) -> bool:
    """Apply the same acceptance criteria to the CLI and extracted release."""
    gui = report.get("gui")
    if (not isinstance(gui, dict) or gui.get("test_event") is not True
            or gui.get("external_installer") is not external_installer
            or gui.get("window_sizes") != list(WINDOW_SIZES)):
        return False
    if gui.get("risk_button") != "确认风险并继续采集" or any(
        f"V{CAPTURE_VERSION}" not in str(gui.get(field, "")) for field in ("title", "heading")
    ):
        return False
    expected = {"frames": 8, "blocks": 2, "errors": [], "partial_blocks": 0, "preview_frames": 2}
    for codec in ("lossless", "hevc"):
        data = report.get(codec)
        if not isinstance(data, dict) or "error" in data or any(data.get(k) != v for k, v in expected.items()):
            return False
    return "error" not in gui


def run(bundle: Path) -> dict:
    """Test multiple independently decodable blocks, including an odd width."""
    valid_bundle(bundle, require_installer=False)
    result = {}
    wizard = Wizard(bundle, inspect_installation=False)
    wizard.window.withdraw()
    try:
        wizard.window.update_idletasks()
        sizes = []
        for index in range(len(wizard.window_size_combo["values"])):
            wizard.window_size_combo.current(index)
            sizes.append(wizard._selected_window_size())
        wizard.window_size_combo.current(0)
        result["gui"] = {"width": wizard.window.winfo_reqwidth(), "height": wizard.window.winfo_reqheight(),
                         "title": wizard.window.title(), "heading": wizard.heading.cget("text"),
                         "window_sizes": sizes,
                         "risk_button": wizard.confirm_button.cget("text"),
                         "external_installer": wizard.reshade_site_button is not None}
        # Never target an installed instance or any pending user request.
        with tempfile.TemporaryDirectory(prefix="iv-consent-test-") as tmp:
            root = Path(tmp)
            prompt = consent.Pending(root, 9)
            try:
                save_json(root / "status.json", {"status": "synthetic", "overlay_token": prompt.token,
                                                 "native": {"overlay_seen": 9, "overlay_approved": 0}})
                sent = consent.confirm(root, (prompt.token, 9))
                result["gui"]["test_event"] = sent and prompt.confirmed()
            finally:
                prompt.close()
        for codec in ("lossless", "hevc"):
            try:
                with tempfile.TemporaryDirectory(prefix="iv-selftest-") as tmp:
                    path = Path(tmp)
                    report = _check_codec(path, codec)
                    view = PreviewWindow(wizard.window, path / "runs")
                    try:
                        view.window.withdraw()
                        view.next_frame()
                        if view.frame_count != 2 or not view.image_label.cget("image"):
                            raise ValueError(view.info_var.get() or "preview did not advance")
                        report["preview_frames"] = view.frame_count
                    finally:
                        view.close()
                    result[codec] = report
            except Exception as exc:
                result[codec] = {"error": str(exc)[:500], "type": type(exc).__name__}
    finally:
        wizard.window.destroy()
    save_json(bundle / "self-test.json", result)
    return result


def _check_codec(path: Path, codec: str) -> dict:
    preset = WINDOW_SIZES["1281x720"]
    if not preset or not matches_aspect(*preset) or matches_aspect(3441, 1358):
        raise ValueError("unexpected capture aspect policy")
    width, height = preset
    log = path / "log.txt"
    writer = Recorder(path, log, codec, {"synthetic": True})
    trace = struct.pack("<4sIIII", b"IVT1", 0, 20, 0, 0)
    try:
        with log.open("xb", buffering=0) as stream:
            stream.write(b"IVOBS1|start|1|continued=0\n")
            writer.idle(stream.tell())
            for i in range(8):
                before = stream.tell()
                stream.write(f"IVOBS1|frame|{i+2}|single_player=1|game_frame={i}\n".encode())
                pixels = bytes((16, 122, 12 + 20 * i, 255)) * (width * height)
                frame = dict(width=width, height=height, present_seq=2*i+1,
                             log_begin=before, log_end=stream.tell(),
                             timestamp_ns=i*1_500_000_000)
                if not writer.accept(frame, pixels, trace):
                    raise ValueError(writer.reason or "unmatched test frame")
    finally:
        try:
            writer.finish("self_test")
        finally:
            writer.observer.close()
    report = verify(path)
    if (report["frames"] != 8 or report["errors"]
            or report["partial_blocks"] or report["blocks"] != 2):
        raise ValueError("block verification failed")
    for block in sorted(path.rglob("*.ivc")):
        for meta, image, raw_trace in read_block(block):
            i = meta["observation"]["game_frame"]
            if parse_trace(raw_trace)["draw_count"] or abs(image[2] - (12 + 20*i)) > 8:
                raise ValueError("unexpected test pixel or packet order")
    return report

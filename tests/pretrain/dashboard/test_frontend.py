"""Static contract checks for the read-only dashboard frontend."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HTML = ROOT / "isaacvision/pretrain/dashboard/index.html"
SCRIPT = ROOT / "isaacvision/pretrain/dashboard/app.js"
STYLE = ROOT / "isaacvision/pretrain/dashboard/style.css"


def test_dashboard_has_contract_selectors_and_sections() -> None:
    html = HTML.read_text(encoding="utf-8")
    for selector in (
        "connection-state",
        "run-label",
        "stage-label",
        "persistent-alerts",
        "pipeline-list",
        "stream-grid",
        "curve-axis",
        "curve-chart",
        "quality-body",
        "resource-grid",
        "event-list",
        "stream-dialog",
        "dialog-close",
        "recipe-label",
        "evaluation-body",
        "resource-chart",
        "counter-grid",
        "initial-loss",
        "debug-loss",
        "model-step",
    ):
        assert f'id="{selector}"' in html
    assert 'lang="zh-CN"' in html
    assert 'href="/style.css"' in html
    assert 'src="/app.js"' in html


def test_frontend_uses_only_read_only_local_endpoints() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    assert 'fetch("/api/status"' in script
    assert "`/live/${encodeURIComponent(index)}`" in script
    assert 'method: "GET"' in script
    assert 'credentials: "same-origin"' in script
    assert 'cache: "no-store"' in script
    assert not re.search(r"fetch\([\"']https?://|WebSocket|EventSource", script)
    assert not re.search(r"POST|PUT|PATCH|DELETE", script)


def test_live_frames_are_bound_to_metadata_and_expire() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    for required in (
        "X-Frame",
        "X-Age-Ms",
        "compatibleFrameMeta(stream.meta, meta)",
        "validateMeta(meta, stream)",
        "st.highwater = { instance: meta.instance",
        "URL.createObjectURL(blob)",
        "URL.revokeObjectURL",
        "controller.abort()",
        "document.hidden",
        "clearFrame(index",
        "response.status === 204",
        "frameExpired(age, Date.now() - headersReceivedAt",
        "scheduleFrame(index, previewDelayMs(currentStatus && currentStatus.preview_fps))",
    ):
        assert required in script
    assert "meta.role" not in script
    assert "setInterval" not in script
    assert "st.highwater" in script
    clear_frame = script.split("function clearFrame", maxsplit=1)[1].split(
        "function paintMeta", maxsplit=1
    )[0]
    assert "st.highwater =" not in clear_frame


def test_javascript_behavior_counterexample_is_available() -> None:
    test = ROOT / "tests/pretrain/dashboard/frontend.mjs"
    script = SCRIPT.read_text(encoding="utf-8")
    assert test.exists()
    assert "compatibleFrameMeta" in test.read_text(encoding="utf-8")
    assert "frameExpired" in script
    assert "previewDelayMs" in script


def test_sensitive_or_fake_content_is_not_embedded() -> None:
    html = HTML.read_text(encoding="utf-8")
    script = SCRIPT.read_text(encoding="utf-8")
    assert "https://" not in html
    assert not re.search(r"<script[^>]+src=[\"']https?://", html, re.IGNORECASE)
    assert "innerHTML" not in script
    assert "innerHTML" not in html
    assert "模拟数据" not in html + script
    assert "demo" not in html.lower() + script.lower()


def test_responsive_layout_and_accessible_controls() -> None:
    html = HTML.read_text(encoding="utf-8")
    css = STYLE.read_text(encoding="utf-8")
    assert 'name="viewport"' in html
    assert 'aria-label="曲线横轴"' in html
    assert 'aria-label="关闭放大画面"' in html
    assert "@media(max-width:620px)" in css
    assert "@media(max-width:1000px)" in css

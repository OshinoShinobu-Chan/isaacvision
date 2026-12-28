"""Scouting only. A chosen presentation must be recaptured with full evidence."""

import re
import struct
import tempfile
from pathlib import Path

from isaacvision.dataset.views import iv480

from ..io import canonical, decode, digest, read
from . import impact
from .game import Game, check_room_controls, parse_controls
from .graphics import PIXELS, build_layer

_MAX_PRESENTATION = PIXELS + (1 << 20) + 92
# present.c accepts up to 124 IVW1 swaps before a window is consumed.
MAX_WINDOW_BYTES = 124 * _MAX_PRESENTATION


def scene_signature(obs: dict) -> str:
    """Compare observed attributes at 1/1000 world unit, ignoring process-local IDs."""
    def stable(value, field=None):
        if isinstance(value, list):
            values = [stable(v) for v in value]
            return sorted(values, key=canonical) if field in ("entities", "grid", "doors") else values
        if isinstance(value, dict):
            return {k: stable(v, k) for k, v in value.items()
                    if k not in ("source", "init_seed", "binding", "bind_token", "gl_markers_logged",
                                 "untagged_sha256", "protected_sources")}
        return round(value, 3) if type(value) is float else value

    return digest(canonical(stable(obs)))


def presentations(folder: Path, reply: dict, last_rgb: bytes, *, commands=()) -> list[dict]:
    """Validate the complete sequence from update -1 through the requested update."""
    if (type(reply) is not dict or type(reply.get("seed")) is not int
            or type(reply.get("room_frame")) is not int):
        raise ValueError("invalid window reply")
    token = reply.get("bind_token")
    tick = reply.get("tick")
    if (type(token) is not str or not re.fullmatch("[0-9a-f]{64}", token)
            or type(tick) is not int or not 0 <= tick <= 60):
        raise ValueError("invalid window token or length")
    controls = parse_controls(commands)
    event = controls.get("impact")
    frozen = impact.FROZEN.get(event)
    if event is not None:
        impact.check_observation(reply, event)
    count = 2 + frozen if frozen else 2 * (tick + 2)
    paths = [folder / f"{token}-{n:03d}" for n in range(count)]
    if (folder / "failure").exists() or sorted(folder.glob(token + "-*")) != paths:
        raise ValueError("missing or extra window presentations")
    # Stage controls are in force before goto. The door closes on update
    # zero, after both presentations of update -1.
    before_event = {k: v for k, v in controls.items() if k != "closedoor"}
    previous = reference = None
    result, seen = [], set()
    for i, path in enumerate(paths):
        data = read(path, _MAX_PRESENTATION)
        end = len(data) - PIXELS - 12
        if (end <= 80 or data[:68] != b"IVW1" + token.encode()
                or data[end:end+4] != b"F\0\0\0"
                or struct.unpack_from("<I", data, end - 4)[0] != end - 80):
            raise ValueError("truncated or mismatched window frame")
        seq, = struct.unpack_from("<Q", data, 68)
        ns, = struct.unpack_from("<Q", data, end + 4)
        obs = decode(data[76:end-4])
        elapsed, ordinal = i // 2 - 1, i % 2 + 1
        if frozen and i >= 2:
            elapsed, ordinal = 0, i - 1
        clocks = {"frame": 75 + elapsed, "tick": elapsed, "render_ordinal": ordinal,
                  "seed": reply["seed"], "room_frame": reply["room_frame"] - tick + elapsed,
                  "players": 1}
        if (not seq or not ns or (previous and (seq != previous[0]+1 or ns <= previous[1]))
                or type(obs) is not dict or obs.get("greedy") is not False
                or any(type(obs.get(k)) is not int or obs[k] != value for k, value in clocks.items())):
            raise ValueError("window clock, phase or game mode mismatch")
        if elapsed < 0 and obs.get("spawned", [] if len(commands) == len(controls) else None) != []:
            raise ValueError("unexpected spawn or door batch before setup")
        previous = seq, ns
        rgb = iv480(data[-PIXELS:], 854, 480)
        key = digest(rgb)
        if event is None:
            check_room_controls(obs, before_event if elapsed < 0 else controls,
                                commands=None if elapsed < 0 else commands)
            selected = elapsed >= 0 and key not in seen
        else:
            if impact.baseline(event, obs):
                reference = obs, rgb
            # No intermediate screenshots or near-duplicate positions survive.
            selected = i == count-1
            if selected:
                check_room_controls(obs, controls, commands=commands)
                impact.check_change(event, reference, obs, rgb)
        result.append({"tick": elapsed, "render": ordinal, "scene_sha256": scene_signature(obs),
                       "rgb_sha256": key, "selected": selected})
        if elapsed >= 0:
            seen.add(key)
        if i == count-1:
            expected = {k: v for k, v in reply.items()
                        if k not in ("binding", "bind_token", "gl_markers_logged")}
            if rgb != last_rgb or canonical(expected) != canonical(obs):
                raise ValueError("window end differs from displayed frame or reply")
        path.unlink()
    return result


def scout(game: Path, wine: Path, requests: list, include: Path | None, *, layer_sha256: str) -> list:
    """Discover distinct RGB presentations without retaining any extra screenshots."""
    if not 1 <= len(requests) <= 64:
        raise ValueError("expected 1..64 short events")
    scratch = Path("/tmp/opencode")
    windows = []
    with tempfile.TemporaryDirectory(dir=scratch if scratch.is_dir() else None) as tmp:
        base = Path(tmp).resolve()
        engine = base / "engine"
        engine.mkdir()
        if build_layer(base, include) != layer_sha256:
            raise ValueError("compiled capture layer changed before window scan")
        with Game(game, wine, engine, extra_env={"IV_GL_DIR": str(base), "LD_LIBRARY_PATH": str(base)}) as instance:
            for request in requests:
                rgb, reply = instance.capture(request["scene"], scan=True)
                windows.append(presentations(base, reply, rgb, commands=request["scene"]["commands"]))
    return windows

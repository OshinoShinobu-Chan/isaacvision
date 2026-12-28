"""Write and audit a single atomic controlled segment. No training promotion."""

import struct
import threading
import time
import uuid
import zlib
from io import BytesIO
from pathlib import Path

import zstandard as zstd
from PIL import Image

from isaacvision.capture.archive import Archive
from isaacvision.dataset.source import iter_source, verify_source
from isaacvision.dataset.views import iv480

from ..io import atomic, canonical, decode, digest, fingerprint, read, unpack
from ..planning.room_binding import VERSION as ROOM_VERSION
from ..planning.room_binding import check_bound_room, check_template
from ..replay.ownership import recorded_groups, tint_conflicts
from . import impact
from .game import check_room_controls, parse_controls, render_ordinal
from .graphics import MAX_TRACE, double_replay, receive, records
from .room_seeds import check_room_seeds
from .window import presentations, scene_signature

_BACKEND = {"backend_id": "linux-egl-ivg", "backend_version": "1"}
_WRITER = threading.Lock()  # Archive's shared zstd metadata encoder is not reentrant.


def draw_groups(trace: bytes) -> list:
    """Index actual primitive ranges, not guessed game entity owners."""
    groups = []
    textures = {}
    bindings = {}
    target = None
    total = 0
    for kind, args in records(trace):
        if kind == "texture":
            uid, w, h, *_, raw = args
            textures[uid] = {"texture": uid, "width": w, "height": h,
                             "rgba_sha256": digest(raw) if raw is not None else None}
        elif kind == "state":
            target = args[0]
            bindings = {}
        elif kind == "uniform" and args[1] == 0x8B5E:
            unit, tex = struct.unpack_from("<II", args[3])
            if tex not in textures:
                raise ValueError("sampler references missing texture")
            bindings[str(unit)] = textures[tex]
        elif kind == "draw":
            program, n, _ = args
            total += n // 3
            if total > 65536 or target is None or len(groups) >= 8192:
                raise ValueError("invalid or excessive primitive inventory")
            groups.append({"id": f"draw-{len(groups)}", "program": program, "target": target,
                           "samplers": bindings, "triangles": n // 3})
    return groups


def _present(instance, folder: Path, episode: dict, tracked: bool, *, protected=()):
    rgb, obs = instance.capture(episode["scene"], track_entities=tracked, protected=protected)
    preflight = obs.pop("input_preflight")
    pixels, trace, seq, ns = receive(folder, obs)
    if rgb != iv480(pixels, 854, 480):
        raise ValueError("front-buffer pixels differ from the captured swap")
    check_template(episode, obs)
    if (obs["render_ordinal"] != render_ordinal(episode["scene"]["commands"])
            or obs["players"] != 1 or obs["greedy"] is not False):
        raise ValueError("unexpected runtime configuration or render phase")
    obs["binding"] = "egl-swap-mailbox-v1"
    return pixels, trace, seq, ns, preflight, obs


def grab(instance, folder: Path, episode: dict):
    """Require exact agreement with a clean run before accepting tracked triangles."""
    scene = episode["scene"]
    selected = None
    if "impact" in parse_controls(scene["commands"]):
        rgb, reply = instance.capture(scene, scan=True)
        selected = presentations(folder, reply, rgb, commands=scene["commands"])[-1]
    clean, control, prev, time0, previous_input, reference = _present(instance, folder, episode, False)
    if selected is not None and (not selected["selected"] or selected["scene_sha256"] != scene_signature(reference)
                                 or selected["rgb_sha256"] != digest(iv480(clean, 854, 480))):
        raise ValueError("impact recapture differs from the screened presentation")
    tokens = {reference["bind_token"]}
    protected = ()
    for attempt in range(2):
        pixels, trace, seq, ns, preflight, obs = _present(instance, folder, episode, True, protected=protected)
        if (prev >= seq or time0 >= ns or obs["bind_token"] in tokens
                or previous_input["window"] != preflight["window"]
                or previous_input["bind_token"] != reference["bind_token"]
                or preflight["bind_token"] != obs["bind_token"]
                or canonical(obs.get("protected_sources", [])) != canonical(list(protected))
                or scene_signature(obs) != scene_signature(reference)):
            raise ValueError("instrumented scene differs from uninstrumented control")
        conflicts = tint_conflicts(control, trace)
        if not conflicts:
            break
        if attempt:
            raise ValueError("active colorization overwritten after source protection")
        # Never seal the altered pass. Replay the original scene once, leaving
        # active tints intact and their unmarked triangles unresolved.
        protected, prev, time0 = conflicts, seq, ns
        tokens.add(obs["bind_token"])
        trace = b""  # Release the rejected stream before allocating the retry.
    if clean != pixels:
        raise ValueError("instrumented presentation differs from uninstrumented control")
    if "reference" in episode and episode["reference"]["scene_sha256"] != scene_signature(obs):
        raise ValueError("recapture differs from the selected event phase")
    obs["untagged_sha256"] = digest(clean)
    return pixels, trace, seq, ns, preflight, obs


def check_input(preflight: dict, row: dict, rgb: bytes):
    """Check the input route around this displayed swap, independently of game state."""
    if type(preflight) is not dict:
        raise ValueError("missing X11 input preflight")
    window = preflight.get("window")
    if (type(window) is not int or not 1 < window < 2**32 or
            canonical(preflight) != canonical({
                "format": "iv-x11-input/1", "window": window, "focus": [window, window],
                "bind_token": row["bind_token"], "present_seq": row["present_seq"],
                "viewport": [0, 0, 854, 480], "rgb_sha256": digest(rgb),
            })):
        raise ValueError("input preflight not bound to displayed game frame")


def resource_counts(hud: dict) -> dict:
    """Whitelist same-frame numeric observations for subsequent visual checking."""
    character = hud.get("character")
    if type(character) is not int or not 0 <= character <= 40:
        raise ValueError("invalid player character")
    keys = ["coins", "keys"]
    if character != 25:
        keys.append("bombs")
    special = {18: "soul_charges", 36: "blood_charges", 25: "poop_mana"}
    if character in special:
        keys.append(special[character])
    if any(type(hud.get(k)) is not int or hud[k] < 0 for k in keys):
        raise ValueError("invalid HUD counter observation")
    return {k: hud[k] for k in keys}


def preview(pixels: bytes) -> bytes:
    out = BytesIO()
    Image.frombytes("RGB", (854, 480), iv480(pixels, 854, 480)).save(out, "PNG", compress_level=2)
    return out.getvalue()


def write_segment(folder: Path, plan_id: str, env: dict, episode: dict, session: str,
                  worker: int, capture: tuple, game: Path, *, max_bytes: int,
                  diagnostic: tuple[int, str] | None = None) -> dict:
    """Stage, verify and independently replay. Caller exclusively publishes the whole directory."""
    pixels, trace, seq, ns, preflight, obs = capture
    check_room_seeds(episode["scene"], obs)
    commands = episode["scene"]["commands"]
    check_room_controls(obs, parse_controls(commands), commands=commands)
    check_bound_room(episode, obs, diagnostic)
    folder.mkdir(mode=0o700)
    (folder / "evidence").mkdir(mode=0o700)
    draws = draw_groups(trace)
    if "impact" in obs:
        impact.check_effect(obs, trace, draws, digest(iv480(pixels, 854, 480)))
    groups = recorded_groups(trace, obs, {"source_channels": 2})
    if obs["untagged_sha256"] != digest(pixels):
        raise ValueError("missing uninstrumented presentation")
    uid = f"c:{plan_id}:{episode['episode_id']}:{episode['step_id']}"
    ids = {"session_id": session, "run_id": uuid.uuid4().hex, "segment_id": uuid.uuid4().hex}
    env_bytes = canonical(env)
    binding = {"frame_uid": uid, "bind_token": obs["bind_token"], "present_seq": seq,
               "environment_sha256": digest(env_bytes)}
    frame = {**binding, "frame_id": seq, "timestamp_ns": ns, "width": 854, "height": 480}
    preflight = {**preflight, "present_seq": seq}
    check_input(preflight, frame, iv480(pixels, 854, 480))
    remaining = max_bytes

    def put(path, data):
        nonlocal remaining
        if len(data) > remaining:
            raise OSError("segment exceeds storage reservation")
        remaining -= len(data)
        atomic(folder / path, data)
        return {"path": path, "sha256": digest(data)}

    put("environment.json", env_bytes)
    with _WRITER:
        archive = Archive(folder, "lossless", lambda n: n <= remaining)
        try:
            archive.write({**frame, **ids, "training_eligible": False, "raw_crc32": zlib.crc32(pixels)},
                          pixels, b"")
        finally:
            archive.close()
    remaining -= archive.bytes_written
    block = folder / "block-000001.ivc"
    compressed = zstd.ZstdCompressor(level=3).compress(trace)
    resource = put(f"evidence/{digest(compressed)}.ivg.zst", compressed)
    observation = put("evidence/observation.json", canonical({
        **binding, "offline_candidates": obs, "direct_values": resource_counts(obs["hud"]),
        "input_preflight": preflight,
        "external_values": {"player_character_id": obs["hud"]["character"]},
    }))
    snapshot = put("evidence/snapshot.json", canonical({
        **binding, **_BACKEND, "draw_groups": groups, "draws": draws, "resources": [resource],
        "stream_sha256": digest(trace), "source_channels": 2, "entity_ownership_verified": False,
    }))
    scene = put("evidence/scene.json", canonical({"plan_id": plan_id, **episode}))
    row = {**frame, "block_sha256": fingerprint(block), "record_index": 0,
           "pixels_sha256": digest(pixels), "observation_ref": observation,
           "snapshot_ref": snapshot, "scene_ref": scene}
    put("frames.jsonl.zst", zstd.ZstdCompressor().compress(canonical(row)))
    # Read back both independent inputs from disk. Never replay from the screenshot.
    stored = unpack(read(folder / resource["path"], MAX_TRACE), MAX_TRACE)
    if digest(stored) != digest(trace):
        raise ValueError("draw stream readback mismatch")
    report = double_replay(stored, game, pixels)
    put("evidence/replay.json", canonical(report))
    put("summary.json", canonical({**ids, "format": "IVC1", "codec": "lossless", "frames": 1,
                                  "sealed_frames": 1, "partial_blocks": 0, "training_eligible": False}))
    files = [{"path": path.relative_to(folder).as_posix(), "bytes": path.stat().st_size,
              "sha256": fingerprint(path)} for path in sorted(folder.rglob("*")) if path.is_file()]
    manifest = {
        "format": "iv-source/1", "origin": "controlled", "schema_version": "2.0",
        "view_profile": "iv480-area-v1", **ids, **_BACKEND, "frames": 1,
        "environment_sha256": binding["environment_sha256"], "state": "pending", "files": files,
        "scene_sha256": scene_signature(obs), "captured_at": time.time(), "worker": worker,
    }
    put("source.json", canonical(manifest))
    verify_source(folder)
    return summary(folder, episode, manifest, row)


def summary(folder, episode, manifest, row):
    return {"episode_id": episode["episode_id"], "number": episode["number"],
            "step_id": episode["step_id"], "split": episode["split"],
            "frame_uid": row["frame_uid"], "scene_sha256": manifest["scene_sha256"],
            "pixels_sha256": row["pixels_sha256"], "worker": manifest["worker"],
            "captured_at": manifest["captured_at"], "session_id": manifest["session_id"],
            "bind_token": row["bind_token"], "timestamp_ns": row["timestamp_ns"],
            "present_seq": row["present_seq"], "source_sha256": fingerprint(folder / "source.json"),
            "bytes": sum(f["bytes"] for f in manifest["files"]) + (folder / "source.json").stat().st_size}


def load_segment(folder: Path, plan_id: str, episode: dict, env: dict, *, replay_game: Path | None = None,
                 diagnostic: tuple[int, str] | None = None):
    """Re-validate a committed segment, including strict association to the locked plan."""
    manifest = decode(read(folder / "source.json"))
    (row, pixels, observation, snapshot), = iter_source(folder)
    obs = observation["offline_candidates"]
    commands = episode["scene"]["commands"]
    controls = parse_controls(commands)
    check_room_controls(obs, controls, commands=commands)
    if "capture/room_seeds.py" in env.get("capture", {}) or "room_seeds.py" in env.get("capture", {}):
        check_room_seeds(episode["scene"], obs)
    if "template_readback" in env:
        if env["template_readback"] != ROOM_VERSION:
            raise ValueError("unsupported room readback")
        check_bound_room(episode, obs, diagnostic)
        if (obs["render_ordinal"] != render_ordinal(commands)
                or canonical(obs.get("overlay")) != canonical(controls.get("overlay"))):
            raise ValueError("presentation does not match the locked render phase")
    if "input_preflight" in observation or "input_preflight" in env:
        check_input(observation.get("input_preflight"), row, iv480(pixels, 854, 480))
    if "resource_counts" in env and (
            env["resource_counts"] != "iv-hud-counts/1" or
            canonical(observation["direct_values"]) != canonical(resource_counts(obs["hud"]))):
        raise ValueError("resource counts differ from the bound observation")
    if (manifest["origin"] != "controlled" or manifest["environment_sha256"] != digest(canonical(env))
            or any(manifest.get(k) != v for k, v in _BACKEND.items())
            or manifest["scene_sha256"] != scene_signature(obs)
            or obs["bind_token"] != row["bind_token"] or obs["binding"] != "egl-swap-mailbox-v1"
            or read(folder / row["scene_ref"]["path"]) != canonical({"plan_id": plan_id, **episode})):
        raise ValueError("segment does not belong to this plan")
    resource, = snapshot["resources"]
    trace = unpack(read(folder / resource["path"], MAX_TRACE), MAX_TRACE)
    if (digest(trace) != snapshot["stream_sha256"] or trace[4:68] != row["bind_token"].encode()
            or struct.unpack_from("<Q", trace, 68)[0] != row["present_seq"]
            or (snapshot["draw_groups"] != draw_groups(trace) if "draws" not in snapshot else
                (snapshot["draws"] != draw_groups(trace)
                 or obs["untagged_sha256"] != digest(pixels)
                  or snapshot["draw_groups"] != recorded_groups(trace, obs, snapshot)))):
        raise ValueError("invalid recorded draw inventory")
    if "impact" in obs:
        impact.check_effect(obs, trace, snapshot["draws"], digest(iv480(pixels, 854, 480)))
    report = decode(read(folder / "evidence/replay.json"))
    if report != {"passes": 2, "sha256": [digest(pixels)] * 2, "training_eligible": False}:
        raise ValueError("missing matching replay passes")
    if replay_game:
        double_replay(trace, replay_game, pixels)
    return summary(folder, episode, manifest, row), pixels, trace

"""Deterministic candidate plans. Locks contain requirements, never captured answers."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

from isaacvision.dataset import capacity, coverage, hud_layout
from isaacvision.dataset.domains import field_matrix
from isaacvision.dataset.publication import publish_directory

from .. import PACKAGE, ROOT
from ..capture import display
from ..capture.game import (
    EXE_HASH,
    OPTIONS,
    identity_domains,
    render_ordinal,
    validate_scene,
)
from ..capture.graphics import build_layer
from ..capture.window import scout
from ..effects import effect_stacks
from ..io import atomic, canonical, decode, digest, fingerprint, read, sync_dir
from ..visual.assets import supplements, visual_inventory
from ..visual.references import reference_gaps
from . import impact_scenes, pilot_start, world_scenes
from .room_binding import VERSION as ROOM_VERSION
from .room_binding import (
    config_digest,
    diagnostic_configs,
    mapped_content,
    mapped_variant,
)
from .room_exposure import check_diagnostic_catalog
from .rooms import catalog

DEFAULT_OUTPUT = Path("/mnt/nas/isaacvision-controlled")
DEFAULT_WINE = Path("/tmp/opencode/runtime/wine-12.0-rc2-amd64-wow64/bin/wine")
LOCKS = ("environment.lock.json", "catalog.lock.json", "policy.json")
MAX_BYTES = capacity.MAX_SEALED_BYTES
MAX_TRACES = capacity.MAX_PARENT_FRAMES
_PILOT_QUOTAS = (("train", 160), ("val", 20), ("test", 20))
_ROOM_HASH = "e8543f00f187e0af388d1ab589c4ae1b4927fb848b9b2fedcf0c2c6d74359d48"
_STAGES_HASH = "6fc966af2156977f86cbc4fe2d0ce901d6d7a71e3f10639c079bb2ed318296d0"
_RECORDER_FILES = (
    "requirements.txt", "__init__.py", "io.py",
    "capture/native/present.c", "capture/graphics.py", "capture/game.py", "capture/display.py",
    "capture/segment.py", "capture/window.py", "capture/room_seeds.py", "capture/impact.py",
    "replay/render.py", "replay/atlas_edits.py", "replay/draw_templates.py", "replay/ownership.py",
    "replay/materials.py", "replay/validation.py",
    "planning/rooms.py", "planning/room_binding.py", "planning/pilot_start.py", "planning/impact_scenes.py",
    "visual/assets.py", "room/dice_edits.py", "room/door_edits.py", "room/door_poses.py",
    "room/doors.py", "room/floor.py", "effects/effect_stacks.py", "effects/creep_edits.py",
    "world/player_edits.py",
)
# FUN_007e7a90 reads PTR_DAT_00a09160, indexed by room type in this build.
_TYPES = ("", "default", "shop", "error", "treasure", "boss", "miniboss", "secret",
          "supersecret", "arcade", "curse", "challenge", "library", "sacrifice", "devil",
          "angel", "itemdungeon", "bossrush", "isaacs", "barren", "chest", "dice",
          "blackmarket", "", "planetarium", "teleporter", "teleporterexit", "secretexit",
          "blue", "ultrasecret")


def _tree(path: Path, *, exclude: tuple[str, ...] = ()) -> tuple[str, int]:
    manifest = hashlib.sha256()
    count = 0
    for file in sorted(path.rglob("*")):
        rel = file.relative_to(path)
        if rel.parts[0] in exclude or file.is_dir():
            continue
        if not file.is_file():
            raise ValueError(f"invalid resource {rel}")
        count += 1
        if count > 100_000:
            raise ValueError("excessive resource tree")
        manifest.update(rel.as_posix().encode("utf-8") + b"\0" + bytes.fromhex(fingerprint(file)))
    if not count:
        raise ValueError(f"missing resources in {path}")
    return manifest.hexdigest(), count


def environment(game: Path, wine: Path, *, mapped: bool = False, include: Path | None = None) -> dict:
    """Fingerprint the effective clean copy, excluding personal files and old mods."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("this runner requires Linux x86_64")
    binaries = {name: fingerprint(game / name) for name in (
        "isaac-ng.exe", "Lua5.3.3r.dll", "msvcp140.dll", "OpenAL32.dll", "steam_api.dll",
        "vcruntime140.dll", "steam_settings/configs.app.ini", "steam_settings/steam_appid.txt")}
    if binaries["isaac-ng.exe"] != EXE_HASH:
        raise ValueError("unsupported game executable")
    dependencies = {}
    for name in ("Xvfb", "xdotool", "import", "gcc", "xauth", "glxinfo"):
        path = shutil.which(name)
        if not path:
            raise ValueError(f"missing {name}")
        dependencies[name] = fingerprint(Path(path))
    version = subprocess.check_output([wine, "--version"], text=True, timeout=10).strip()
    dependencies.update(wine=fingerprint(wine), wineserver=fingerprint(wine.with_name("wineserver")))
    if "12.0-rc2" not in version:
        raise ValueError(f"unsupported Wine build: {version}")
    with display.server(display.mesa_environment()) as (_, env):
        gl = subprocess.check_output(["glxinfo", "-B"], timeout=20, text=True, env=env)
    renderer = [s for s in gl.splitlines() if s.startswith(("OpenGL renderer", "OpenGL version"))]
    if "llvmpipe" not in " ".join(renderer):
        raise ValueError("required software renderer unavailable")
    # Pin the product, including effects of compiler, linker and GL headers.
    # Neither another host's include path nor a binary travels in the recipe.
    scratch = Path("/tmp/opencode")
    with tempfile.TemporaryDirectory(dir=scratch if scratch.is_dir() else None) as tmp:
        layer = build_layer(Path(tmp), include)
    resources = {d: list(_tree(game / d, exclude=("scripts",) if d == "resources" else ()))
                 for d in ("resources", "resources-dlc3", "resources.jp", "resources.kr")}
    resources["overlay_sha256"] = digest(canonical(
        {k: fingerprint(p) for k, p in supplements(game).items()}))
    mods = {"ivcontrol": _tree(PACKAGE / "capture/mod")[0]}
    if mapped:
        mods["room_content_sha256"] = digest(mapped_content(game))
    return {
        "game": {"version": "Repentance v1.7.9b.J835", "files": binaries},
        "config": {"wine": version, "progress": "fresh", "dependencies": dependencies,
                   "egl_layer_sha256": layer},
        "mods": mods, "template_readback": ROOM_VERSION,
        "resources": resources,
        "fonts": {"resource_sets_sha256": digest(canonical(resources))},
        "shaders": {d: _tree(game / d / "shaders")[0] for d in ("resources", "resources-dlc3")},
        "calibrations": {"effect-shot-geometry.jsonl": effect_stacks.calibration_pin()},
        "capture": {name: fingerprint(PACKAGE / name) for name in _RECORDER_FILES},
        "os": "linux-x86_64", "gpu": renderer, "render_pipeline": "Wine/EGL/llvmpipe/IVG1",
        "input_preflight": "iv-x11-input/1",
        "resource_counts": "iv-hud-counts/1",
        "options": {"ini": OPTIONS, "width": 854, "height": 480},
    }


def _seed(master: int, purpose: str, ordinal: int) -> int:
    # Keep headroom for the game's per-entity seeds, including with 128 spawns.
    raw = hashlib.sha256(canonical(["iv-seed/1", master, purpose, ordinal])).digest()
    return 1 + int.from_bytes(raw[:8], "big") % (2**31 - 132)


def _quota_policy():
    return {
        "world_thresholds": coverage.WORLD_BIN_THRESHOLDS, "world_quota": coverage.WORLD_BIN_QUOTAS,
        "world_minima": dict(coverage.WORLD_MINIMA), "positive_lanes": coverage.WORLD_POSITIVE_LANES,
        "room_quota": dict(coverage.ROOM_PURPOSE_QUOTAS), "room_splits": coverage.ROOM_SPLIT_QUOTAS,
        "local_quota": dict(coverage.LOCAL_HEAD_QUOTAS), "reuse": coverage.MIN_REUSED_FRAMES,
        "reuse_fraction": coverage.MIN_REUSED_ROOM_FRACTION, "splits": coverage.SPLITS,
        "pilot": {"per_bin": capacity.TRIAL_PER_BIN, "special": capacity.SPECIAL_ITEMS,
                  "per_special": capacity.SPECIAL_TRIAL_COUNTS, "per_split": dict(_PILOT_QUOTAS),
                  "impact_per_split": {s: len(v) for s, v in impact_scenes.POSITIONS.items()}},
        "max_bytes": MAX_BYTES, "max_frames": MAX_TRACES, "staging_bytes": capacity.MAX_TEMPORARY_BYTES,
    }


def _step(number, tick, ordinal, *, legacy=False):
    prefix = "" if legacy else f"s{number}-"
    return f"{prefix}t{tick}-r{ordinal}"


def _episode(number: int, scene: dict, tags: list[str], template: dict | None = None,
             *, reference: dict | None = None, legacy: bool = False) -> dict:
    validate_scene(scene)
    if (not isinstance(tags, list) or not 1 <= len(tags) <= 32 or any(
            not isinstance(t, str) or not t.isprintable() or not 1 <= len(t) <= 96 for t in tags)):
        raise ValueError("invalid recipe tags")
    layout = None if template is None else {
        k: template[k] for k in ("file", "index", "layout_sha256", "record_sha256", "reason")}
    if template is not None and "config_sha256" in template:
        layout["config_sha256"] = template["config_sha256"]
    split = "targeted" if template is None else template["split"]
    ordinal = render_ordinal(scene["commands"])
    spec = {"number": number, "scene": scene, "tags": tags, "template": layout,
            "split": "validation" if split == "val" else split,
            "step_id": _step(number, scene["tick"], ordinal, legacy=legacy)}
    if reference is not None:
        spec["reference"] = reference
    return {"episode_id": digest(canonical(spec)), **spec}


def _probe_rows(seed: int):
    # These are requested appearances. The game may refuse a spawn or obscure an item.
    # Only the actual observation and replay may be used to evaluate the request.
    cases = [
        ("原版基准", None, 0, []),
        ("双道具底座", None, 24, ["spawn 5.100.1 205 230", "spawn 5.100.2 385 230"]),
        ("局部遮挡", None, 24, ["spawn 5.100.1 280 220", "spawn 5.100.2 295 230"]),
        ("交叉投射物", None, 16, ["spawn 9.0.0 230 200 5 2", "spawn 9.0.0 410 205 -5 2"]),
        ("地面效果", None, 8, ["spawn 1000.22.0 245 270"]),
        ("原版房间", "d.1", 0, []),
        ("滚动房间", "d.348", 0, []),
        ("底座出现对照", None, 3, ["spawn 5.100.1 205 230", "spawn 5.100.2 385 230"]),
    ]
    for i, (name, room, tick, commands) in enumerate(cases):
        expected = None
        if room:
            expected = {"config_stage_id": 1, "variant": int(room[2:]), "type": 1, "subtype": 0,
                        "shape": 4 if room == "d.348" else 1}
        scene = {"seed": seed, "stage": "1" if room else None, "room": room,
                 "expected": expected, "tick": tick, "commands": commands}
        yield _episode(i, scene, [name, room or "初始房间", f"第 {tick} 次更新"])


def _load_probes(seed: int):
    """Vary one factor in the same room. Only ablation can establish actual L."""
    for i, count in enumerate((0, 5, 12, 21, 34, 56, 81)):
        commands = [f"spawn 9.0.0 {110 + n % 15 * 30} {175 + n // 15 * 25} 0 0"
                    for n in range(count)]
        scene = {"seed": seed, "stage": None, "room": None, "expected": None,
                 "commands": commands, "tick": 16}
        yield _episode(i, scene, ["负载对照", f"目标档 {i}", f"请求弹体 {count}"], None)


def _destinations(inventory, game):
    # Stage configuration comes from stages.xml; FUN_007e79c0 and FUN_006655c0
    # map stage arguments to candidate config IDs. Read back every ID at runtime.
    # The stage paths determine which normal structures can be required as
    # original baselines. Check the table itself, even for unused stage IDs.
    stages = read(game / "resources-dlc3/stages.xml", 1 << 20)
    if digest(stages) != _STAGES_HASH:
        raise ValueError("unsupported original stage configuration")
    config = ElementTree.fromstring(stages)
    commands = {i+1: f"{(i//3)*2+1}{('', 'a', 'b')[i%3]}" for i in range(12)}
    commands.update({0: "1", 13: "9", 14: "10", 15: "10a", 16: "11", 17: "11a",
                     35: "13", 36: "9c"})
    commands.update({27+i: f"{(i//2)*2+1}{'cd'[i%2]}" for i in range(7)})
    # The pinned stages.xml maps 26 to 01.Basement; neither the file named
    # 26.The Void nor 34.Mortis has a matching stage path. Keep these gaps.
    stage_ids = {Path(el.attrib["path"]).with_suffix(".stb").name.lower(): int(el.attrib["id"])
                 for el in config.findall("stage") if int(el.attrib["id"]) in commands}
    for row in inventory["rooms"]:
        row["config_sha256"] = config_digest(row)
        sid = stage_ids.get(row["file"])
        kind = row["type"]
        if not 0 < kind < len(_TYPES) or not _TYPES[kind]:
            raise ValueError("unknown or excluded room type")
        if sid is None:
            row["load_gap"] = "missing_matching_stage_path"
            continue
        if sid == 0:
            prefix = f"s.{_TYPES[kind]}"
        elif kind == 1:
            prefix = "d"
        else:
            prefix = f"x.{_TYPES[kind]}"
        row["destination"] = {"config_stage_id": sid, "stage": commands[sid],
                              "room": f"{prefix}.{row['variant']}"}
    inventory["stats"]["selected_load_gaps"] = sum(
        r["selected"] and "load_gap" in r for r in inventory["rooms"])


def _room_scene(row, seed, tick, commands):
    target = row["destination"]
    expected = {k: row[k] for k in ("type", "variant", "subtype", "shape")}
    if "mapped_variant" in target:
        expected["variant"] = target["mapped_variant"]
    expected["config_stage_id"] = target["config_stage_id"]
    return {"seed": seed, "stage": target["stage"], "room": target["room"],
            "expected": expected, "tick": tick, "commands": commands}


def _room_rows(inventory, seed, *, targeted=False, mapped=False, legacy=False):
    index = 0
    # Keep the same layout and generation seed across all views. Only the
    # extra draw for a multi-candidate spawn changes that seed.
    if mapped:
        # Keep the original catalog and its natural loading gaps intact.
        rooms = []
        for r in inventory["rooms"]:
            if not r["selected"] or r.get("load_gap") != "missing_matching_stage_path":
                continue
            variant = mapped_variant(r["file"], r["index"])
            rooms.append({**r, "split": "targeted", "reason": "isolated_mod_content",
                          "destination": {"config_stage_id": 1, "stage": "1", "room": f"d.{variant}",
                                          "mapped_variant": variant}})
        # Probe both source files before visiting the remaining layouts.
        rooms.sort(key=lambda r: (r["index"], r["file"]))
    else:
        rooms = sorted((r for r in inventory["rooms"] if "destination" in r
                        and (r["split"] == "targeted" if targeted else r["selected"])),
                       key=lambda r: (r["split"], r["file"], r["index"]))
    for row in rooms:
        views = row["positions"] - int(row["multi_candidate"])
        for pos in range(row["positions"]):
            extra = int(pos == views)
            view = pos % views
            commands = [f"view {view}"] if views > 1 else []
            scene = _room_scene(row, _seed(seed, row["record_sha256"], extra),
                                30 if commands else 0, commands)
            tag = "多候选生成复测" if extra else "原版模板"
            if mapped:
                tag = f"仅定向 · Mod 追加 · 原变体 {row['variant']}"
            yield _episode(index, scene, [f"仅定向 · {tag}" if targeted else tag, row["file"],
                                          scene["room"], f"形状 {row['shape']}",
                                          f"视口 {view+1}/{views}"], row, legacy=legacy)
            index += 1


def _check_room_prefix(inventory, seed, rows, *, mapped, legacy, require_config=True):
    """Bind diagnostic requests, including --limit prefixes, to the locked catalog.

    A runtime configuration digest alone cannot distinguish two sources of
    x.teleporter.2. Recreate each scene, source, view, seed and step in order.
    This checks internal consistency only; it grants no training eligibility.
    """
    if type(seed) is not int or not 1 <= seed <= 2**31 - 132 or not rows:
        raise ValueError("invalid diagnostic room catalog or seed")
    check_diagnostic_catalog(inventory, mapped=mapped, require_config=require_config)
    expected = _room_rows(inventory, seed, mapped=mapped, targeted=not mapped, legacy=legacy)
    for row in rows:
        original = next(expected, None)
        if original is None or canonical(row) != canonical(original):
            raise ValueError("diagnostic room differs from catalog prefix")


def _layout_rows(inventory, seed):
    from .layouts import layout_requests

    rows = list(_room_rows(inventory, seed))
    requests, report = layout_requests(inventory, seed)
    # Keep a clean baseline before the extra requests and avoid restarting
    # Wine at each change of split. The assignment table follows episode order.
    report["first_episode"] = len(rows)
    order = sorted(range(len(requests)), key=lambda i: requests[i]["row"]["split"])
    report["request_triples"] = [report["request_triples"][i] for i in order]
    for i in order:
        request = requests[i]
        base = request["row"]
        scene = _room_scene(base, _seed(seed, "layouts", i), request["tick"], request["commands"])
        rows.append(_episode(len(rows), scene, request["tags"], base))
    inventory["layout_requests"] = report
    return rows


_EXPOSURE_INPUTS = ("icons", "combat", "creeps", "pickups", "hud")
_EXPOSURES = (*_EXPOSURE_INPUTS, "packed")
BALANCED_PROFILES = ("layouts", "pilot", *_EXPOSURES, *world_scenes.PROFILES)


def _backgrounds(inventory):
    # All three empty, non-Greed layouts were probed independently. Only
    # the special template can be reused after a change of stage.
    targets = {"train": (0, "s.default.2"), "val": (36, "d.119"), "test": (4, "d.170")}
    result = {}
    for row in inventory["rooms"]:
        dest = row.get("destination", {})
        key = dest.get("config_stage_id"), dest.get("room")
        if key not in targets.values():
            continue
        split = row["split"]
        if (row["spawn_points"] or row["shape"] != 1 or row["type"] != 1
                or targets.get(split) != key or split in result):
            raise ValueError("unexpected empty background template")
        result[split] = row
    if set(result) != set(targets) or len({r["layout_sha256"] for r in result.values()}) != 3:
        raise ValueError("missing or overlapping held-out backgrounds")
    return result


def _exposure_split(position, count, packed):
    # Reserve whole rounds for each split so every primary has held-out
    # requests. Distribute the fractional round over the ordered batches.
    if packed:
        exposure, column = divmod(position, count // 24)
        if exposure in (3, 18) or (exposure == 10 and column % 5 < 2):
            return "val"
        if exposure in (4, 19) or (exposure == 11 and column % 5 < 2):
            return "test"
    else:
        column, exposure = divmod(position, 16)
        if exposure == 2 or (exposure == 13 and column % 5 < 3):
            return "val"
        if exposure == 3 or (exposure == 15 and column % 5 < 3):
            return "test"
    return "train"


def _exposure_rows(inventory, game, seed, profile):
    from .combat import combat_scenes
    from .creep_scenes import creep_requests
    from .exposures import icon_scenes
    from .pickups import pickup_requests

    if profile == "packed":
        return _packed_rows(inventory, game, seed)
    backgrounds = _backgrounds(inventory)
    packed = profile in ("icons", "hud")
    report = {}
    if profile == "icons":
        requests = [(stage, commands, 30, tags)
                    for stage, commands, tags in icon_scenes(identity_domains(game), seed)]
    elif profile == "hud":
        from .hud_scenes import hud_requests
        requests, report = hud_requests(identity_domains(game), seed)
    elif profile == "combat":
        requests = list(combat_scenes(inventory["visual"], seed))
    elif profile in ("pickups", "creeps"):
        make = pickup_requests if profile == "pickups" else creep_requests
        requests, report = make(inventory["visual"], seed)
    else:
        raise ValueError("unknown exposure profile")
    if not requests or len(requests) % (24 if packed else 16):
        raise ValueError("incomplete exposure rounds")
    partitions = {"train": [], "val": [], "test": []}
    for i in range(len(requests)):
        partitions[_exposure_split(i, len(requests), packed)].append(i)
    rows = []
    for split, indices in partitions.items():
        base = backgrounds[split]
        for i in indices:
            stage, commands, tick, tags = requests[i]
            scene = _room_scene(base, _seed(seed, profile, i), tick, commands)
            if split == "train":
                scene["stage"] = stage
            tags = [t for t in tags if not t.startswith("关卡 ")]
            tags.extend([f"关卡 {scene['stage']}", scene["room"]])
            rows.append(_episode(len(rows), scene, tags, base))
    inventory["exposure_requests"] = {
        "profile": profile, "training_eligible": False, "details": report,
        "rounds": 24 if packed else 16, "order": "round_first" if packed else "identity_first",
        "request_indices": [i for part in partitions.values() for i in part],
    }
    return rows


def _packed_rows(inventory, game, seed):
    """Freeze each input plan, then bind its members to the final episode order."""
    from .packing import pack_exposures

    sources, reports = {}, {}
    for profile in _EXPOSURE_INPUTS:
        local = {"rooms": inventory["rooms"], "visual": inventory["visual"]}
        rows = _exposure_rows(local, game, seed, profile)
        sources[profile] = rows
        reports[profile] = {**local["exposure_requests"],
                            "episodes_sha256": digest(b"".join(map(canonical, rows)))}
    packed, counts = pack_exposures(sources)
    remaining = {(p, r["number"]) for p, rows in sources.items() for r in rows}
    episodes, members = [], []
    for i, item in enumerate(packed):
        origins = item["members"]
        if not 1 <= len(origins) <= 2:
            raise ValueError("invalid exposure membership")
        for profile, number in origins:
            if type(number) is not int or (profile, number) not in remaining:
                raise ValueError("missing or duplicated exposure member")
            remaining.remove((profile, number))
            original = sources[profile][number]
            if original["split"] != item["split"] or original["template"] != item["template"]:
                raise ValueError("packed exposure changed partition or layout")
        base = {**item["template"], "split": item["split"]}
        episodes.append(_episode(i, item["scene"], item["tags"], base))
        members.append(origins)
    if remaining:
        raise ValueError("incomplete packed exposure plan")
    inventory["exposure_requests"] = {
        "profile": "packed", "training_eligible": False, "sources": reports,
        "members": members, "details": counts,
    }
    return episodes


def _custom_rows(path, *, window):
    """Check requests and the mandatory first recapture before launching Wine."""
    lines = read(path, 32 << 20).splitlines()
    if not 1 <= len(lines) <= (64 if window else MAX_TRACES):
        raise ValueError("empty or excessive custom request list")
    rows = []
    for i, line in enumerate(lines):
        row = decode(line)
        if type(row) is not dict or row.keys() != {"scene", "tags"}:
            raise ValueError(f"invalid custom recipe line {i+1}")
        rows.append(_episode(i, row["scene"], row["tags"]))
        if window:
            if row["scene"]["tick"] > 60:
                raise ValueError("window must end at tick 0..60")
            # This also checks tag and command limits after appending the
            # presentation selector, and rejects controls that need settling.
            first = {"tick": 0, "render": 1, "selected": True}
            next(_window_rows([row], [[first]]))
    return rows


def _window_rows(requests, windows, *, legacy=False):
    n = 0
    for event, (request, frames) in enumerate(zip(requests, windows, strict=True)):
        for frame in frames:
            if not frame["selected"]:
                continue
            scene = request["scene"]
            scene = {**scene, "tick": frame["tick"],
                     "commands": [*scene["commands"], f"render {frame['render']}"]}
            tags = [*request["tags"], f"事件 {event+1} · 更新 {frame['tick']} · 呈现 {frame['render']}"]
            yield _episode(n, scene, tags, reference={"event": event, **frame}, legacy=legacy)
            n += 1


def _check_windows(windows, rows, *, legacy=False):
    """Rebuild the selected positions, including the first RGB occurrence per event."""
    if type(windows) is not list or not 1 <= len(windows) <= 64:
        raise ValueError("invalid event window inventory")
    requests = []
    count = 0
    for frames in windows:
        if (type(frames) is not list or not 4 <= len(frames) <= 124 or len(frames) % 2
                or count >= len(rows)):
            raise ValueError("incomplete event window")
        # Tick 0, ordinal 1 is always selected. Recover the event from this
        # request and require every other position to use the same controls.
        first = rows[count]
        scene = first["scene"]
        if len(first["tags"]) < 2 or scene["commands"][-1:] != ["render 1"]:
            raise ValueError("invalid window event origin")
        requests.append({"scene": {**scene, "commands": scene["commands"][:-1]},
                         "tags": first["tags"][:-1]})
        seen, scenes = set(), set()
        for i, frame in enumerate(frames):
            tick = i // 2 - 1
            if (type(frame) is not dict or frame.keys() != {
                    "tick", "render", "scene_sha256", "rgb_sha256", "selected"}
                    or type(frame["tick"]) is not int or frame["tick"] != tick
                    or type(frame["render"]) is not int or frame["render"] != i % 2 + 1
                    or any(type(frame[k]) is not str or not re.fullmatch("[0-9a-f]{64}", frame[k])
                           for k in ("scene_sha256", "rgb_sha256"))
                    or frame["scene_sha256"] in scenes
                    or frame["selected"] is not (tick >= 0 and frame["rgb_sha256"] not in seen)):
                raise ValueError("invalid window presentation or RGB selection")
            scenes.add(frame["scene_sha256"])
            if frame["selected"]:
                seen.add(frame["rgb_sha256"])
                count += 1
    if count != len(rows) or any(canonical(expected) != canonical(actual) for expected, actual in
                                 zip(_window_rows(requests, windows, legacy=legacy), rows, strict=True)):
        raise ValueError("incomplete or mismatched event window")


def _pilot_splits(inventory, seed):
    """Derive each split's offset, room pools and fixed tail without game assets."""
    first = 0
    for split, quota in _PILOT_QUOTAS:
        pool = sorted((r for r in inventory["rooms"] if r["split"] == split and "destination" in r),
                      key=lambda r: (digest(canonical([seed, "pilot", r["record_sha256"]])),
                                     r["file"], r["index"]))
        small = [r for r in pool if r["shape"] == r["type"] == 1]
        blank = [r for r in small if not r["spawn_points"]]
        big = [r for r in pool if r["selected"] and r["shape"] >= 4]
        if not blank or not big:
            raise ValueError(f"pilot templates unavailable for {split}")
        challenges = []
        offset = first + 9 * quota
        for number, (base, tick, commands, tags, purpose) in enumerate(impact_scenes.requests(split, blank), offset):
            scene = _room_scene(base, _seed(seed, purpose, number), tick, commands)
            challenges.append(_episode(number, scene, tags, base))
        yield first, quota, small, blank, big, challenges
        first = offset + len(challenges)


def _impact_rows(inventory, seed, *, diagnostic):
    challenges = [row for *_, tail in _pilot_splits(inventory, seed) for row in tail]
    if not diagnostic:
        return challenges
    return [_episode(i, *req) for i, req in enumerate(impact_scenes.diagnostics(challenges))]


def _check_impact_plan(inventory, policy, rows):
    """Rebuild the exact pilot positions or their independent diagnostic copies."""
    seed = policy.get("seed")
    if policy["format"] != "iv-plan/2" or type(seed) is not int or not 1 <= seed <= 2**31 - 132:
        raise ValueError("invalid impact plan seed or format")
    diagnostic = policy["profile"] == "impact-check"
    if not diagnostic:
        rows = [r for r in rows if r["tags"][0] == impact_scenes.TAG
                or any(cmd.startswith("impact ") for cmd in r["scene"]["commands"])]
    try:
        expected = _impact_rows(inventory, seed, diagnostic=diagnostic)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid impact room catalog") from exc
    if len(rows) != len(expected) or canonical(rows) != canonical(expected):
        raise ValueError("incomplete or mismatched impact positions")


def _pilot_rows(inventory, game, seed):
    """Nine 200-position strata and 20 independent visual challenges."""
    from .exposures import EXPOSURE_CURSES

    start = pilot_start.template(inventory)
    items = sorted(identity_domains(game)["collectible"],
                   key=lambda n: (_seed(seed, "pilot-icon", n), n))
    if len(items) < 3:
        raise ValueError("insufficient pilot icons")
    rounds = 0
    for number, quota, small, blank, big, challenges in _pilot_splits(inventory, seed):
        # Variety within the nominal bins. Static counts rank requests only;
        # a measured load always requires all 21 lanes of the accepted B task.
        strata = [sorted(small, key=lambda r: abs(len(r["spawn_points"]) - size))
                  for size in (2, 7, 14, 23, 38, 60, 84)]
        for rep in range(quota):
            for choice in range(9):
                if number in pilot_start.POSITIONS:
                    scene, tags = pilot_start.request(number)
                    yield _episode(number, scene, tags, start)
                    number += 1
                    continue
                base = blank[(rep + choice) % len(blank)]
                # Seed by round and lane so resizing the event stratum does
                # not change any ordinary scene, camera pair or control.
                ordinal = (rounds + rep) * 10 + choice
                commands = []
                if choice <= 6:
                    tag = f"世界负载目标 {choice}"
                    tick = 1 + rep % 6
                    if rep % 4 in (0, 1):
                        subset = strata[choice]
                        base = subset[(2 * (rep // 4) + rep % 4) % len(subset)]
                    if rep % 4:
                        size = (0, 4, 10, 17, 29, 45, 84)[choice]
                        if rep % 4 == 1:
                            size //= 3
                        commands.append(f"curse {EXPOSURE_CURSES[rep % len(EXPOSURE_CURSES)]}")
                        for n in range(size):
                            x, y = 105 + (n % 12) * 38, 165 + (n // 12) * 30
                            if rep % 4 == 3 and n % 5 == 0:
                                commands.append(f"spawn 4.0.0 {x} {y}")
                            else:
                                commands.append(f"spawn 9.0.0 {x} {y} {1-2*(n%2)} 0")
                elif choice == 7:
                    # Compare two viewpoints of exactly the same generation.
                    pair, side = divmod(rep, 2)
                    base = big[pair % len(big)]
                    views = base["positions"] - int(base["multi_candidate"])
                    if views < 2:
                        raise ValueError("expected at least two camera positions")
                    ordinal -= 10 * side
                    commands = [f"view {(pair + side) % views}"]
                    tick, tag = 30, "大房间及门位"
                else:
                    commands = [f"spawn 5.100.{items[((rounds+rep)*3+j)%len(items)]} {185+j*(20 if rep%2 else 110)} 240"
                                for j in range(3)]
                    tick, tag = 24, "图标与遮挡"
                scene = _room_scene(base, _seed(seed, "pilot", ordinal), tick, commands)
                yield _episode(number, scene, [tag, base["file"], scene["room"], f"第 {tick} 次更新"], base)
                number += 1
        rounds += quota
        yield from challenges


def _world_rows(inventory, game, seed, profile):
    """Bind each source request and the additional commands to one original layout."""
    source = {"rooms": inventory["rooms"], "visual": inventory["visual"]}
    packed = _packed_rows(source, game, seed)
    positions, large, rows = [], [], []
    requests = world_scenes.requests(inventory["rooms"], packed, seed, profile)
    for number, (level, base, commands, tick, kind, anchor) in enumerate(requests):
        if anchor is None:
            if kind == world_scenes.LARGE_ROOM:
                large.append(number)
            derived = _seed(seed, profile, number)
            if derived == 2:
                derived = _seed(seed, f"{profile}-retry", number)
            scene = _room_scene(base, derived, tick, commands)
        else:
            scene = {**anchor["scene"], "commands": commands}
            positions.append([number, anchor["number"]])
        tags = [f"世界负载目标 {level}", kind, scene["room"], f"第 {tick} 次更新"]
        rows.append(_episode(number, scene, tags, base))
    inventory["world_requests"] = {
        "format": world_scenes.VERSION, "profile": profile, "training_eligible": False,
        "targets": world_scenes.targets(profile), "packed_positions": positions,
        "large_room_positions": large,
        "packed_sha256": digest(b"".join(map(canonical, packed))),
        "packed_source": source["exposure_requests"],
    }
    return rows


def _original_rows(inventory, game, seed, profile):
    if profile == "rooms":
        return list(_room_rows(inventory, seed))
    if profile == "layouts":
        return _layout_rows(inventory, seed)
    if profile in _EXPOSURES:
        return _exposure_rows(inventory, game, seed, profile)
    if profile in world_scenes.PROFILES:
        return _world_rows(inventory, game, seed, profile)
    if profile == "pilot":
        return list(_pilot_rows(inventory, game, seed))
    raise ValueError("unknown recipe profile")


def _plan_policy(profile, seed, cap, count, episodes_sha256, windows):
    rules = ROOT / "docs/architecture/label_sources.json"
    policy = {"format": "iv-plan/2", "profile": profile, "seed": seed, "cap": cap,
              "attempts": 3, "episodes": count, "episodes_sha256": episodes_sha256,
              "random_state": "v1.7.9b-mt19937-frame1-59-60", "scene_decimal_places": 3,
              **_quota_policy(),
              "view_profile": "iv480-area-v1", "schema_version": "2.0",
              "label_sources_sha256": fingerprint(rules), "fields": decode(read(rules))["fields"],
              "schema_sha256": fingerprint(ROOT / "schema/model_output.schema.json"),
              "layout_sha256": hud_layout.fingerprint(),
              "windows": windows}
    if profile == "pilot":
        policy["pilot_start"] = pilot_start.VERSION
    return policy


def verify_original_plan(plan_id, locked, config, episodes, game, visual):
    """Rebuild every non-diagnostic lock locally before authorizing a selection.

    ``rooms`` permits a prefix; balanced requests must be complete. The plan
    identity also binds the full catalog, including packed member assignments.
    """
    seed, cap, profile = config["seed"], config["cap"], config["profile"]
    if (type(seed) is not int or not 1 <= seed <= 2**31 - 132
            or type(cap) is not int or cap not in (2, 4, 8)):
        raise ValueError("invalid seed or room cap")
    inventory = catalog(game, cap=cap, diverse=True, seed=seed)
    if inventory["fingerprint"] != _ROOM_HASH:
        raise ValueError("unsupported original room catalog")
    _destinations(inventory, game)
    inventory.update(visual=visual, reference_gaps=reference_gaps(visual), fields=field_matrix())
    expected = _original_rows(inventory, game, seed, profile)
    if profile == "rooms":
        expected = expected[:len(episodes)]
    if len(expected) != len(episodes) or not expected:
        raise ValueError("incomplete original request set")
    hasher = hashlib.sha256()
    for actual, original in zip(episodes, expected, strict=True):
        encoded = canonical(original)
        if canonical(actual) != encoded:
            raise ValueError("request differs from regenerated template or scene")
        hasher.update(encoded)
    policy = _plan_policy(profile, seed, cap, len(expected), hasher.hexdigest(), [])
    pins = {k: digest(canonical(value)) for k, value in zip(LOCKS, (locked, inventory, policy), strict=True)}
    if canonical(policy) != canonical(config) or _plan_id(pins) != plan_id:
        raise ValueError("regenerated plan or catalog differs from sealed selection")
    return inventory


def plan(folder: Path, game: Path, wine: Path, *, profile: str = "probe", seed: int = 1234567,
         cap: int = 4, limit: int | None = None, custom: Path | None = None,
         include: Path | None = None) -> dict:
    """Compile and exclusively publish a relocatable, immutable candidate recipe."""
    if (type(seed) is not int or not 1 <= seed <= 2**31 - 132
            or type(cap) is not int or cap not in (2, 4, 8)):
        raise ValueError("invalid seed or room cap")
    if limit is not None and (type(limit) is not int or not 1 <= limit <= MAX_TRACES):
        raise ValueError("invalid plan length")
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    if (profile in ("custom", "window")) != (custom is not None):
        raise ValueError("only custom and window require a scene file")
    if profile in ("window", "load-probe", "impact-check", *BALANCED_PROFILES) and limit is not None:
        raise ValueError("cannot truncate a balanced or event plan; use capture --max-new")
    if custom is not None:
        rows = _custom_rows(custom, window=profile == "window")
    env = environment(game, wine, mapped=profile == "mapped", include=include)
    inventory = catalog(game, cap=cap, diverse=True, seed=seed)
    if inventory["fingerprint"] != _ROOM_HASH:
        raise ValueError("unknown room resource set; inspect catalog first")
    _destinations(inventory, game)
    inventory["visual"] = visual_inventory(game)
    inventory["reference_gaps"] = reference_gaps(inventory["visual"])
    inventory["fields"] = field_matrix()
    if inventory["visual"]["supplements_sha256"] != env["resources"]["overlay_sha256"]:
        raise ValueError("extracted resources changed during planning")
    windows = []
    if custom is not None:
        diagnostic_configs(inventory, rows)
        if profile == "window":
            windows = scout(game, wine, rows, include, layer_sha256=env["config"]["egl_layer_sha256"])
            rows = list(_window_rows(rows, windows))
            _check_windows(windows, rows)
    elif profile == "probe":
        rows = list(_probe_rows(seed))
        diagnostic_configs(inventory, rows)
    elif profile == "load-probe":
        rows = list(_load_probes(seed))
    elif profile == "impact-check":
        rows = _impact_rows(inventory, seed, diagnostic=True)
        diagnostic_configs(inventory, rows)
    elif profile in ("targeted", "mapped"):
        rows = list(_room_rows(inventory, seed, targeted=profile == "targeted", mapped=profile == "mapped"))
    else:
        rows = _original_rows(inventory, game, seed, profile)
    rows = rows[:limit]
    if not 1 <= len(rows) <= MAX_TRACES:
        raise ValueError("empty or excessive recipe")
    episodes = b"".join(map(canonical, rows))
    if len(episodes) > 64 << 20:
        raise ValueError("episode list exceeds reader limit")
    policy = _plan_policy(profile, seed, cap, len(rows), digest(episodes), windows)
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".recipe-") as tmp:
        root = Path(tmp) / "plan"
        root.mkdir(mode=0o700)
        checksums = {}
        for name, value in zip(LOCKS, (env, inventory, policy), strict=True):
            data = canonical(value)
            checksums[name] = digest(data)
            atomic(root / name, data)
        atomic(root / "episodes.jsonl", episodes)
        checksums["episodes.jsonl"] = digest(episodes)
        atomic(root / "checksums.json", canonical(checksums))
        publish_directory(root, folder)
        sync_dir(folder.parent)
    return {"plan_id": _plan_id(checksums), "profile": profile, "episodes": len(rows),
            "indexed": inventory["stats"]["total"], "selected": inventory["stats"]["selected"],
            "selected_load_gaps": inventory["stats"]["selected_load_gaps"]}


def _plan_id(checksums: dict) -> str:
    return digest(b"".join(bytes.fromhex(checksums[key]) for key in LOCKS))


def load_catalog(folder: Path, plan_id: str) -> dict:
    """Bind a later catalog read to the plan used for segment verification."""
    checks = decode(read(folder / "checksums.json"))
    payload = read(folder / "catalog.lock.json", 256 << 20)
    if (type(checks) is not dict or checks.keys() != {*LOCKS, "episodes.jsonl"}
            or any(type(checks[k]) is not str or len(checks[k]) != 64 for k in LOCKS)
            or _plan_id(checks) != plan_id or digest(payload) != checks["catalog.lock.json"]):
        raise ValueError("catalog changed during run verification")
    return decode(payload)


def _plan_file(folder: Path, name: str, limit: int) -> Path:
    path = folder / name
    try:
        info = path.lstat()
    except OSError as exc:
        raise ValueError(f"invalid plan file: {name}") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError(f"invalid plan file: {name}")
    return path


def _read_verified(folder: Path, name: str, expected: str, limit: int | None = None) -> bytes:
    path = _plan_file(folder, name, 4 << 20 if limit is None else limit)
    try:
        data = read(path) if limit is None else read(path, limit)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid plan file: {name}") from exc
    if digest(data) != expected:
        raise ValueError(f"invalid plan file: {name}")
    return data


def _stream_verified(folder: Path, name: str, expected: str, limit: int) -> None:
    path = _plan_file(folder, name, limit)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        with open(path, "rb", opener=lambda target, _: os.open(target, flags)) as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise ValueError(f"invalid plan file: {name}")
            checksum = hashlib.sha256()
            remaining = info.st_size
            while remaining:
                chunk = file.read(min(1 << 20, remaining))
                if not chunk:
                    raise ValueError(f"invalid plan file: {name}")
                checksum.update(chunk)
                remaining -= len(chunk)
            if file.read(1):
                raise ValueError(f"invalid plan file: {name}")
    except OSError as exc:
        raise ValueError(f"invalid plan file: {name}") from exc
    if checksum.hexdigest() != expected:
        raise ValueError(f"invalid plan file: {name}")


def load_plan(folder: Path) -> tuple[str, dict, dict, list]:
    checks = decode(read(folder / "checksums.json"))
    if type(checks) is not dict or checks.keys() != {*LOCKS, "episodes.jsonl"}:
        raise ValueError("missing or unexpected plan files")
    _stream_verified(folder, LOCKS[1], checks[LOCKS[1]], 256 << 20)
    env = decode(_read_verified(folder, LOCKS[0], checks[LOCKS[0]]))
    policy = decode(_read_verified(folder, LOCKS[2], checks[LOCKS[2]]))
    episodes = _read_verified(folder, "episodes.jsonl", checks["episodes.jsonl"], 64 << 20)
    if type(env) is not dict or type(env.get("mods", {})) is not dict:
        raise ValueError("invalid plan environment")
    if (type(policy) is not dict or type(policy.get("profile")) is not str
            or policy.get("format") not in ("iv-plan/1", "iv-plan/2")
            or policy.get("episodes_sha256") != checks["episodes.jsonl"]
            or type(policy.get("episodes")) is not int or not 1 <= policy["episodes"] <= MAX_TRACES
            or type(policy.get("attempts")) is not int or policy["attempts"] != 3
            or type(policy.get("max_bytes")) is not int or policy["max_bytes"] != MAX_BYTES):
        raise ValueError("invalid plan policy")
    legacy = policy["format"] == "iv-plan/1"
    profile = policy["profile"]
    world = profile in world_scenes.PROFILES
    if world and (legacy or policy["episodes"] != sum(map(sum, world_scenes.targets(profile).values()))):
        raise ValueError("incomplete world request plan")
    diagnostic = profile in ("probe", "load-probe", "impact-check", "custom", "window")
    mapped = profile == "mapped"
    starts = "pilot_start" in policy
    if starts and (legacy or profile != "pilot" or policy["pilot_start"] != pilot_start.VERSION
                   or policy["episodes"] != 7 * capacity.TRIAL_PER_BIN + capacity.SPECIAL_TRIAL_POSITIONS):
        raise ValueError("unexpected pilot start policy")
    if mapped != ("room_content_sha256" in env.get("mods", {})):
        raise ValueError("mapped rooms require a separate, pinned Mod environment")
    if not legacy:
        current = _quota_policy()
        if canonical({k: policy.get(k) for k in current}) != canonical(current):
            raise ValueError("unsupported locked trial or coverage policy")
    rows = []
    for i, line in enumerate(episodes.splitlines()):
        row = decode(line)
        keys = {"episode_id", "scene", "number", "step_id", "tags", "template", "split"}
        if policy["profile"] == "window":
            keys.add("reference")
        if type(row) is not dict or row.keys() != keys:
            raise ValueError("invalid episode row")
        spec = {k: v for k, v in row.items() if k != "episode_id"}
        step = _episode(i, row["scene"], row["tags"], legacy=legacy)["step_id"]
        is_start = starts and i in pilot_start.POSITIONS
        if is_start:
            pilot_start.check(row)
        if (diagnostic and row["template"] is not None
                or profile in ("targeted", "mapped")
                   and (type(row["template"]) is not dict or row["split"] != "targeted")
                or not legacy and (profile == "pilot" or world)
                   and (row["template"] is None or row["split"] == "targeted")
                or row["template"] is None and row["split"] != "targeted"):
            raise ValueError("unexpected template or split")
        if (not is_start and row["template"] is not None
                and (row["scene"]["stage"] is None or row["scene"]["room"] is None)):
            raise ValueError("unexpected template or split for a scene without a destination")
        if (type(row["number"]) is not int or row["number"] != i or row["step_id"] != step
                or row["episode_id"] != digest(canonical(spec))
                or row["split"] not in ("train", "validation", "test", "targeted")):
            raise ValueError("invalid episode ID, order or split")
        rows.append(row)
    if policy["profile"] == "window":
        _check_windows(policy.get("windows"), rows, legacy=legacy)
    if len(rows) != policy["episodes"]:
        raise ValueError("episode count mismatch")
    if profile in ("targeted", "mapped"):
        _check_room_prefix(load_catalog(folder, _plan_id(checks)), policy.get("seed"), rows,
                           mapped=mapped, legacy=legacy, require_config="template_readback" in env)
    if profile == "impact-check" or (profile == "pilot" and not legacy):
        inventory = load_catalog(folder, _plan_id(checks))
        if starts:
            original = pilot_start.template(inventory)
            if any(rows[i]["template"]["reason"] != original["reason"] for i in pilot_start.POSITIONS):
                raise ValueError("pilot start template disagrees with catalog")
        _check_impact_plan(inventory, policy, rows)
    return _plan_id(checks), env, policy, rows

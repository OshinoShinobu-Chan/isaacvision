"""Static room-catalog progress from locked plans and verified capture IDs.

This module never reads files, starts the game, or interprets spawn-point
candidates as visible or successfully generated objects. It joins a catalog
inventory to the locked episode list and the caller's verified/exhausted
episode IDs. Only a regular, selected original template requested as an
unmodified baseline with matching destination can contribute to baseline
accounting; extra, isolated-Mod and pilot/exposure requests stay separate.
Only templates locking ``config_sha256`` can enter a verified load count.
"""

from __future__ import annotations

import math
import re
import struct
from collections import Counter

from ..io import canonical
from . import pilot_start
from .room_binding import config_digest, mapped_variant
from .rooms import TARGETED_TYPES, VIEWPORTS

__all__ = ["check_diagnostic_catalog", "loaded_room_roles", "normal_group_index",
           "normal_group_progress", "room_exposure"]

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_VIEW = re.compile(r"view (?:0|[1-9][0-9]*)\Z")
_STATUSES = ("unselected", "unscheduled", "pending", "partial", "exhausted", "verified")
_BASE_TEMPLATE = frozenset(("file", "index", "layout_sha256", "record_sha256", "reason"))
_LOCKED_TEMPLATE = _BASE_TEMPLATE | frozenset(("config_sha256",))
_BASELINE_TAGS = frozenset(("原版模板", "多候选生成复测"))
_MAPPED_REASON = "isolated_mod_content"
_TRAIN_BACKGROUND = "s.default.2"


def _integer(value, where: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {where}")
    return value


def _sha(value, where: str) -> str:
    if type(value) is not str or _SHA.fullmatch(value) is None:
        raise ValueError(f"invalid {where}")
    return value


def _doors(value, where: str) -> list[list[int]]:
    if type(value) is not list:
        raise ValueError(f"invalid {where}")
    result = []
    for pair in value:
        if (type(pair) is not list or len(pair) != 2
                or type(pair[0]) is not int or type(pair[1]) is not int):
            raise ValueError(f"invalid {where}")
        result.append([pair[0], pair[1]])
    if result != [[x, y] for x, y in sorted({(x, y) for x, y in result})]:
        raise ValueError(f"unsorted or duplicate {where}")
    return result


def _triples(row: dict) -> set[tuple[int, int, int]]:
    points = row["spawn_points"]
    if type(points) is not list:
        raise ValueError("invalid spawn points")
    result = set()
    for point in points:
        if (type(point) is not dict or type(point.get("candidates")) is not list
                or type(point.get("x")) is not int or type(point.get("y")) is not int):
            raise ValueError("invalid spawn point")
        for candidate in point["candidates"]:
            if type(candidate) is not dict:
                raise ValueError("invalid spawn candidate")
            result.add(tuple(_integer(candidate.get(key), f"spawn candidate {key}")
                             for key in ("type", "variant", "subtype")))
            weight = candidate.get("weight")
            if (type(weight) not in (int, float) or not math.isfinite(weight)
                    or weight < 0):
                raise ValueError("invalid spawn candidate weight")
    return result


def _group_key(row: dict) -> tuple:
    return row["file"], row["subtype"], row["shape"], tuple(
        (x, y) for x, y in row["enabled_doors"]
    )


def normal_group_index(rows):
    """Index a validated full catalog independently of seed, cap or requested prefix.

    A group is addressable if any of its original records has a destination.
    Keep groups with no matching stage separate, including after a Mod load.
    """
    all_groups, by_template = set(), {}
    for row in rows:
        if row["type"] != 1 or row["split"] == "targeted":
            continue
        group = _group_key(row)
        all_groups.add(group)
        if row.get("destination") is not None:
            if row.get("load_gap") is not None:
                raise ValueError("contradictory normal room destination and load gap")
            by_template[row["file"], row["index"]] = group
    return by_template, frozenset(all_groups.difference(by_template.values()))


def normal_group_progress(index, planned, loaded):
    """Count unique normal structures from validated baseline template keys only."""
    templates, unavailable = index
    addressable = set(templates.values())
    requested = templates.keys() & planned
    verified = templates.keys() & loaded
    if not verified <= requested:
        raise ValueError("loaded unplanned normal room template")
    scheduled = {templates[k] for k in requested}
    successful = {templates[k] for k in verified}

    def by_file(groups):
        return dict(sorted(Counter(group[0] for group in groups).items()))

    return {
        "addressable": len(addressable),
        "missing_destination_by_file": by_file(unavailable),
        "baseline_planned": len(scheduled),
        "baseline_loaded": len(successful),
        "missing_baseline_by_file": by_file(addressable - successful),
    }


def _validate_inventory(inventory: dict):
    if type(inventory) is not dict or type(inventory.get("rooms")) is not list:
        raise ValueError("inventory must contain a room list")
    raw_rows = inventory["rooms"]
    rows, by_key, layouts, triples = [], {}, {}, {}
    for raw in raw_rows:
        if type(raw) is not dict:
            raise ValueError("invalid room row")
        row = {key: raw.get(key) for key in ("file", "layout_sha256", "record_sha256")}
        if type(row["file"]) is not str or not row["file"]:
            raise ValueError("invalid room file")
        row["index"] = _integer(raw.get("index"), "room index")
        for key in ("type", "variant", "subtype"):
            row[key] = _integer(raw.get(key), f"room {key}")
        row["shape"] = _integer(raw.get("shape"), "room shape", minimum=1)
        if row["shape"] >= len(VIEWPORTS):
            raise ValueError("invalid room shape")
        split = raw.get("split")
        if split not in ("train", "val", "test", "targeted"):
            raise ValueError("invalid room split")
        row["split"] = split
        selected = raw.get("selected")
        if type(selected) is not bool:
            raise ValueError("invalid selected flag")
        row["selected"] = selected
        if (split == "targeted") != (row["type"] in TARGETED_TYPES):
            raise ValueError("targeted split requires a targeted-only room type")
        row["layout_sha256"] = _sha(row["layout_sha256"], "layout digest")
        row["record_sha256"] = _sha(row["record_sha256"], "record digest")
        row["enabled_doors"] = _doors(raw.get("enabled_doors"), "enabled doors")
        row["positions"] = _integer(raw.get("positions"), "room positions", minimum=1)
        multi = raw.get("multi_candidate")
        if type(multi) is not bool:
            raise ValueError("invalid multi-candidate flag")
        row["multi_candidate"] = multi
        if row["positions"] != VIEWPORTS[row["shape"]] + int(multi):
            raise ValueError("room position count disagrees with shape or multi-candidate")
        row["load_gap"] = raw.get("load_gap")
        if row["load_gap"] is not None and (
                type(row["load_gap"]) is not str or not row["load_gap"]):
            raise ValueError("invalid room load gap")
        reason = raw.get("reason")
        if type(reason) is not str or not reason:
            raise ValueError("invalid room reason")
        row["reason"] = reason
        row["spawn_points"] = raw.get("spawn_points")
        destination = raw.get("destination")
        if destination is not None and (
                type(destination) is not dict
                or type(destination.get("config_stage_id")) is not int
                or type(destination.get("stage")) is not str
                or type(destination.get("room")) is not str):
            raise ValueError("invalid room destination")
        row["destination"] = destination
        if "config_sha256" in raw:
            row["config_sha256"] = _sha(raw["config_sha256"], "config digest")
        key = row["file"], row["index"]
        if key in by_key:
            raise ValueError("duplicate catalog room")
        by_key[key] = row
        rows.append(row)
        triples[key] = _triples(raw)
        # A shared original-layout digest must describe the same normalized
        # raw structure, independent of dictionary iteration formatting.
        signature = (row["shape"], row["split"], canonical(row["enabled_doors"]),
                     canonical(raw.get("spawn_points")))
        if layouts.setdefault(row["layout_sha256"], signature) != signature:
            raise ValueError("inconsistent shared layout digest")
    rows.sort(key=lambda row: (row["file"], row["index"]))

    computed = {
        "total": len(rows),
        "regular": sum(row["type"] not in TARGETED_TYPES and row["split"] != "targeted"
                       for row in rows),
        "targeted": sum(row["type"] in TARGETED_TYPES or row["split"] == "targeted"
                        for row in rows),
        "selected": sum(row["selected"] for row in rows),
        "positions": sum(row["positions"] for row in rows if row["selected"]),
        "targeted_positions": sum(row["positions"] for row in rows
                                  if row["type"] in TARGETED_TYPES or row["split"] == "targeted"),
        "multi_candidate": sum(row["multi_candidate"] for row in rows),
        "normal": sum(row["type"] == 1 for row in rows),
        "layout_groups": len(layouts),
        "shared_layout_groups": sum(
            count > 1 for count in Counter(row["layout_sha256"] for row in rows).values()),
        "selected_load_gaps": sum(row["selected"] and row["load_gap"] is not None
                                  for row in rows),
        "groups": len({_group_key(row) for row in rows
                       if row["type"] == 1 and row["split"] != "targeted"}),
        "initial_selected": sum(row["selected"] and row["reason"] != "triple_supplement"
                                for row in rows),
        "supplemental_selected": sum(row["selected"] and row["reason"] == "triple_supplement"
                                     for row in rows),
        "initial_positions": sum(row["positions"] for row in rows
                                 if row["selected"] and row["reason"] != "triple_supplement"),
        "splits": {name: sum(row["split"] == name for row in rows)
                   for name in ("train", "val", "test", "targeted")},
        "files": len({row["file"] for row in rows}),
    }
    stats = inventory.get("stats")
    if stats is not None:
        if type(stats) is not dict:
            raise ValueError("invalid catalog stats")
        for key, value in computed.items():
            if key in stats and stats[key] != value:
                raise ValueError(f"catalog stats disagree for {key}")
    files = inventory.get("files")
    if files is not None:
        if type(files) is not list:
            raise ValueError("invalid catalog files")
        names, records = [], Counter(row["file"] for row in rows)
        for entry in files:
            if (type(entry) is not dict or type(entry.get("file")) is not str
                    or type(entry.get("records")) is not int or entry["records"] < 0):
                raise ValueError("invalid catalog file entry")
            names.append(entry["file"])
            if entry["records"] != records[entry["file"]]:
                raise ValueError("catalog file record count mismatch")
        if len(names) != len(set(names)) or set(names) != set(records):
            raise ValueError("catalog file inventory mismatch")
    return rows, by_key, triples


def check_diagnostic_catalog(inventory: dict, *, mapped: bool, require_config: bool) -> None:
    """Validate diagnostic source records before generating even a limited prefix.

    The full inventory determines order and membership. Check the original
    configuration of every candidate before applying the private Mod variant.
    Historical plans without template readback can lack a configuration pin.
    """
    try:
        _validate_inventory(inventory)
        for row in inventory["rooms"]:
            if mapped:
                if not row["selected"] or row.get("load_gap") != "missing_matching_stage_path":
                    continue
                mapped_variant(row["file"], row["index"])
                if "destination" in row or row["type"] != 1:
                    raise ValueError("invalid mapped source")
            elif row["split"] != "targeted":
                continue
            elif (row.get("destination") is None or "load_gap" in row
                  or row["selected"] or row["reason"] != "targeted_only"):
                raise ValueError("invalid targeted source")
            if row["multi_candidate"] != any(len(p["candidates"]) > 1 for p in row["spawn_points"]):
                raise ValueError("invalid diagnostic multi-candidate flag")
            if (require_config or "config_sha256" in row) and row.get("config_sha256") != config_digest(row):
                raise ValueError("diagnostic room configuration digest mismatch")
    except (KeyError, TypeError, OverflowError, struct.error) as exc:
        raise ValueError("malformed diagnostic room catalog") from exc


def _special_train_background(row: dict, episode: dict) -> bool:
    destination = row["destination"]
    return (row["type"] == 1 and row["split"] == "train" and row["selected"] is True
            and destination is not None
            and destination.get("config_stage_id") == 0
            and destination.get("room") == _TRAIN_BACKGROUND
            and episode.get("split") == "train")


def _validate_scene(row: dict, episode: dict, *, mapped: bool) -> bool:
    """Validate destination/config and return whether the stage matched exactly."""
    scene = episode.get("scene")
    if type(scene) is not dict:
        raise ValueError("episode requires a scene")
    expected = scene.get("expected")
    if type(expected) is not dict:
        raise ValueError("room episode requires expected configuration")
    destination = row["destination"]
    if mapped:
        variant = mapped_variant(row["file"], row["index"])
        if (row["selected"] is not True or row["load_gap"] != "missing_matching_stage_path"
                or episode.get("split") != "targeted"
                or scene.get("stage") != "1" or scene.get("room") != f"d.{variant}"):
            raise ValueError("mapped template requires an isolated targeted destination")
        wanted = {"type": row["type"], "variant": variant, "subtype": row["subtype"],
                  "shape": row["shape"], "config_stage_id": 1}
        exact_stage = True
    else:
        if destination is None:
            raise ValueError("template has no loadable destination")
        if scene.get("room") is None and destination == pilot_start.DESTINATION:
            # The untouched starting cell is verified separately from goto
            # and can never count toward an original-destination baseline.
            pilot_start.check(episode)
            pilot_start.validate_template(row)
            exact_stage = False
        elif scene.get("room") != destination["room"]:
            raise ValueError("scene destination disagrees with catalog destination")
        else:
            exact_stage = scene.get("stage") == destination["stage"]
            # recipe._exposure_rows intentionally changes only the training
            # background stage after validating the base layout and partition.
            if (not exact_stage
                    and (not _special_train_background(row, episode)
                         or type(scene.get("stage")) is not str or not scene["stage"])):
                raise ValueError("scene stage disagrees with catalog destination")
        wanted = {"type": row["type"], "variant": row["variant"],
                  "subtype": row["subtype"], "shape": row["shape"],
                  "config_stage_id": destination["config_stage_id"]}
    for key, value in wanted.items():
        if type(expected.get(key)) is not int or expected[key] != value:
            raise ValueError(f"scene expected {key} disagrees with template")
    return exact_stage


def _episode_role(row: dict, episode: dict, *, mapped: bool, exact_stage: bool) -> str:
    commands = episode["scene"].get("commands")
    if type(commands) is not list or any(type(command) is not str for command in commands):
        raise ValueError("invalid episode commands")
    tags = episode.get("tags")
    if type(tags) is not list or any(type(tag) is not str for tag in tags):
        raise ValueError("invalid episode tags")
    baseline = (
        not mapped
        and row["type"] not in TARGETED_TYPES
        and row["split"] != "targeted"
        and row["selected"] is True
        and bool(tags) and tags[0] in _BASELINE_TAGS
        and (not commands or (len(commands) == 1 and _VIEW.fullmatch(commands[0]) is not None))
        and exact_stage
    )
    return "baseline" if baseline else "extra"


def _bind_episode(episode: dict, by_key: dict):
    if type(episode) is not dict:
        raise ValueError("invalid episode row")
    episode_id = episode.get("episode_id")
    if type(episode_id) is not str or not episode_id:
        raise ValueError("invalid episode id")
    template = episode.get("template")
    if template is None:
        return episode_id, None
    if type(template) is not dict:
        raise ValueError("invalid episode template")
    if frozenset(template) not in (_BASE_TEMPLATE, _LOCKED_TEMPLATE):
        raise ValueError("invalid template fields")
    if type(template["file"]) is not str:
        raise ValueError("invalid template file")
    index = _integer(template["index"], "template index")
    key = template["file"], index
    row = by_key.get(key)
    if row is None:
        raise ValueError("episode template is not in the locked catalog")
    if _sha(template["layout_sha256"], "template layout digest") != row["layout_sha256"]:
        raise ValueError("template layout digest mismatch")
    if _sha(template["record_sha256"], "template record digest") != row["record_sha256"]:
        raise ValueError("template record digest mismatch")
    reason = template["reason"]
    if type(reason) is not str or not reason:
        raise ValueError("invalid template reason")
    mapped = reason == _MAPPED_REASON
    if mapped:
        if row["reason"] == _MAPPED_REASON:
            raise ValueError("catalog row cannot use the mapped override reason")
        mapped_variant(row["file"], row["index"])
    elif reason != row["reason"]:
        raise ValueError("template reason mismatch")
    locked = "config_sha256" in template
    if locked:
        if row.get("config_sha256") is None:
            raise ValueError("template locks a configuration absent from the catalog")
        if _sha(template["config_sha256"], "template config digest") != row["config_sha256"]:
            raise ValueError("template config digest mismatch")
    expected_split = "targeted" if mapped else (
        "validation" if row["split"] == "val" else row["split"]
    )
    if episode.get("split") != expected_split:
        raise ValueError("episode split disagrees with locked template")
    exact_stage = _validate_scene(row, episode, mapped=mapped)
    role = _episode_role(row, episode, mapped=mapped, exact_stage=exact_stage)
    return episode_id, (row, key, locked, role)


def _new_counts() -> dict:
    return {
        "planned": 0, "successful": 0, "exhausted": 0, "pending": 0, "unlocked": 0,
        "baseline_planned": 0, "baseline_successful": 0, "baseline_exhausted": 0,
        "extra_planned": 0, "extra_successful": 0, "extra_exhausted": 0,
    }


def _bind_plan(inventory, episodes, captured, exhausted):
    if type(episodes) is not list:
        raise ValueError("episodes must be a list")
    for name, values in (("captured", captured), ("exhausted", exhausted)):
        if type(values) is not set:
            raise ValueError(f"{name} must be a set")
        if any(type(value) is not str or not value for value in values):
            raise ValueError(f"invalid {name} episode id")
    if captured & exhausted:
        raise ValueError("episode cannot be both captured and exhausted")

    rows, by_key, triples = _validate_inventory(inventory)
    bound = {}
    for episode in episodes:
        episode_id, entry = _bind_episode(episode, by_key)
        if episode_id in bound:
            raise ValueError("duplicate episode id")
        bound[episode_id] = entry
    if (captured | exhausted) - bound.keys():
        raise ValueError("result sets reference episodes outside the plan")
    return rows, triples, bound


def loaded_room_roles(inventory: dict, episodes: list, captured: set[str]) -> dict[str, str]:
    """Map verified, config-locked episode IDs to ``baseline`` or ``extra``.

    Release callers must first regenerate the plan locally and verify the
    capture readbacks. Roles describe requests only, never visual evidence.
    Do not transfer a baseline role to another episode of the same template.
    """
    _, _, bound = _bind_plan(inventory, episodes, captured, set())
    roles = {}
    for uid, entry in bound.items():
        if uid in captured and entry is not None:
            _, _, locked, role = entry
            if locked:
                roles[uid] = role
    return roles


def room_exposure(inventory: dict, episodes: list, captured: set[str],
                  exhausted: set[str]) -> dict:
    """Report catalog-template load progress without claiming visual coverage.

    The function is a pure static join. It validates the catalog inventory,
    every template binding to its catalog record, configuration locks, scene
    destination, split and episode/result-set membership before counting.

    Only episodes carrying a template whose ``config_sha256`` matches the
    catalog record may enter successful load counts; legacy templates without
    that lock remain planned but can never be counted as verified loaded.
    Episodes without a template (probe/custom/non-room diagnostics) are ignored
    as configuration candidates. A baseline request requires a regular selected
    original template, an exact original-template or multi-candidate-retest tag,
    only an optional single ``view`` command, and an exact stage/target match.
    Extra layout requests, isolated-Mod requests, type 25/26 targets and
    pilot/exposure requests are accounted separately as extra.

    Args:
        inventory: Locked ``catalog.lock.json`` mapping with ``rooms`` entries
            and optional coherent ``stats``/``files`` tables.
        episodes: Locked episode rows from ``load_plan()[3]`` in plan order.
        captured: Episode IDs already verified by capture readback. Unknown
            IDs are rejected; IDs of template-less diagnostic episodes are
            counted as ignored, never as room loads.
        exhausted: Episode IDs that exhausted all three attempts.

    Returns:
        A deterministic JSON-ready mapping with ordered ``rows`` for every
        catalog record and a ``summary``. The summary always carries
        ``training_eligible=False`` and ``coverage_passed=False``; it is only
        progress accounting, not a coverage or training certification.

    Raises:
        ValueError: If the inventory, stats, episodes, template bindings,
            configuration locks, scene expectations, splits, or result sets are
            malformed, contradictory, unknown, or inconsistent.
    """
    rows, triples, bound = _bind_plan(inventory, episodes, captured, exhausted)

    results = {}
    unmatched_captured = unmatched_exhausted = 0
    for episode_id in captured:
        entry = bound[episode_id]
        if entry is None:
            unmatched_captured += 1
            continue
        _, key, locked, role = entry
        if locked:
            counts = results.setdefault(key, _new_counts())
            counts["successful"] += 1
            counts[f"{role}_successful"] += 1
    for episode_id in exhausted:
        entry = bound[episode_id]
        if entry is None:
            unmatched_exhausted += 1
            continue
        _, key, _, role = entry
        counts = results.setdefault(key, _new_counts())
        counts["exhausted"] += 1
        counts[f"{role}_exhausted"] += 1
    for entry in bound.values():
        if entry is None:
            continue
        _, key, locked, role = entry
        counts = results.setdefault(key, _new_counts())
        counts["planned"] += 1
        counts[f"{role}_planned"] += 1
        if not locked:
            counts["unlocked"] += 1
    for counts in results.values():
        counts["pending"] = counts["planned"] - counts["successful"] - counts["exhausted"]
        if counts["pending"] < 0:
            raise ValueError("capture results exceed planned positions")

    output_rows = []
    for row in rows:
        key = row["file"], row["index"]
        counts = results.get(key) or _new_counts()
        planned, successful = counts["planned"], counts["successful"]
        exhausted_count, pending = counts["exhausted"], counts["pending"]
        kind = ("targeted_only"
                if row["type"] in TARGETED_TYPES or row["split"] == "targeted"
                else "regular")
        if planned == 0:
            status = "unscheduled" if row["selected"] else "unselected"
        elif successful == planned:
            status = "verified"
        elif successful > 0:
            status = "partial"
        elif exhausted_count == planned:
            status = "exhausted"
        else:
            status = "pending"
        reasons = []
        if row["load_gap"] is not None:
            reasons.append(row["load_gap"])
        if planned == 0:
            if row["selected"] and row["load_gap"] is None:
                reasons.append("not_scheduled")
        else:
            if counts["unlocked"]:
                reasons.append("unlocked_config_sha256")
            if exhausted_count:
                reasons.append("exhausted_positions")
            if pending:
                reasons.append("pending_positions")
        output_rows.append({
            "file": row["file"], "index": row["index"], "type": row["type"],
            "variant": row["variant"], "subtype": row["subtype"], "shape": row["shape"],
            "split": row["split"], "selected": row["selected"],
            "layout_sha256": row["layout_sha256"], "record_sha256": row["record_sha256"],
            "enabled_doors": [[x, y] for x, y in row["enabled_doors"]],
            "structure_group": [row["file"], row["subtype"], row["shape"],
                                [[x, y] for x, y in row["enabled_doors"]]],
            "kind": kind, "config_locked": row.get("config_sha256") is not None,
            "status": status,
            "planned_positions": planned, "successful_positions": successful,
            "pending_positions": pending, "exhausted_positions": exhausted_count,
            "unlocked_positions": counts["unlocked"],
            "baseline_planned": counts["baseline_planned"],
            "baseline_successful": counts["baseline_successful"],
            "baseline_exhausted": counts["baseline_exhausted"],
            "extra_planned": counts["extra_planned"],
            "extra_successful": counts["extra_successful"],
            "extra_exhausted": counts["extra_exhausted"],
            "gap_reason": reasons[0] if reasons else None,
            "gap_reasons": reasons,
            "triples": [list(triple) for triple in sorted(triples[key])],
        })

    status_counts = Counter(row["status"] for row in output_rows)
    by_status = {status: status_counts.get(status, 0) for status in _STATUSES}
    by_kind = {
        kind: {
            "total": sum(row["kind"] == kind for row in output_rows),
            "by_status": {status: sum(
                row["kind"] == kind and row["status"] == status for row in output_rows
            ) for status in _STATUSES},
        }
        for kind in ("regular", "targeted_only")
    }
    selected_rows = [row for row in output_rows if row["selected"]]
    shape_data = {}
    for shape in sorted({row["shape"] for row in output_rows}):
        subset = [row for row in output_rows if row["shape"] == shape]
        shape_data[str(shape)] = {
            "total": len(subset),
            "candidates": sum(row["kind"] == "regular" for row in subset),
            "selected": sum(row["selected"] for row in subset),
            "successful_positions": sum(row["successful_positions"] for row in subset),
            "baseline_successful_positions": sum(row["baseline_successful"] for row in subset),
            "extra_successful_positions": sum(row["extra_successful"] for row in subset),
            "exhausted_positions": sum(row["exhausted_positions"] for row in subset),
            "pending_positions": sum(row["pending_positions"] for row in subset),
            "loaded_templates": sum(row["successful_positions"] > 0 for row in subset),
            "baseline_loaded_templates": sum(row["baseline_successful"] > 0 for row in subset),
            "verified_templates": sum(row["status"] == "verified" for row in subset),
            "by_status": {status: sum(row["status"] == status for row in subset)
                          for status in _STATUSES},
        }
    triple_data = {}
    for row in output_rows:
        for triple in triples[(row["file"], row["index"])]:
            bucket = triple_data.setdefault(triple, {
                "templates": 0, "candidates": 0, "selected": 0,
                "loaded_templates": 0, "baseline_loaded_templates": 0,
                "extra_loaded_templates": 0, "verified_templates": 0,
                "successful_positions": 0, "baseline_successful_positions": 0,
            })
            bucket["templates"] += 1
            bucket["candidates"] += row["kind"] == "regular"
            bucket["selected"] += row["selected"]
            bucket["loaded_templates"] += row["successful_positions"] > 0
            bucket["baseline_loaded_templates"] += row["baseline_successful"] > 0
            bucket["extra_loaded_templates"] += row["extra_successful"] > 0
            bucket["verified_templates"] += row["status"] == "verified"
            bucket["successful_positions"] += row["successful_positions"]
            bucket["baseline_successful_positions"] += row["baseline_successful"]
    by_triple = [{"triple": list(triple), **triple_data[triple]}
                 for triple in sorted(triple_data)]

    layouts = Counter(row["layout_sha256"] for row in output_rows)
    group_index = normal_group_index(rows)
    progress = normal_group_progress(
        group_index, {k for k, c in results.items() if c["baseline_planned"]},
        {k for k, c in results.items() if c["baseline_successful"]})
    gap_counts = Counter()
    for row in output_rows:
        gap_counts.update(row["gap_reasons"])
    total = {
        f"{role}_{outcome}": sum(row[f"{role}_{outcome}"] for row in output_rows)
        for role in ("baseline", "extra") for outcome in ("planned", "successful", "exhausted")
    }
    summary = {
        "format": "iv-room-exposure/1",
        "mode": "diagnostic_plan_progress_only",
        "training_eligible": False,
        "coverage_passed": False,
        "coverage_certified": False,
        "total": len(output_rows),
        "candidates": sum(row["kind"] == "regular" for row in output_rows),
        "targeted_only": sum(row["kind"] == "targeted_only" for row in output_rows),
        "selected": len(selected_rows),
        "selected_load_gaps": sum(row["selected"] and row["load_gap"] is not None for row in rows),
        "layouts": len(layouts),
        "shared_layouts": sum(count > 1 for count in layouts.values()),
        "normal_groups": progress["addressable"] + len(group_index[1]),
        "normal_group_progress": progress,
        "structure_groups": len({_group_key(row) for row in rows}),
        "config_locked": sum(row["config_locked"] for row in output_rows),
        "config_unlocked": sum(not row["config_locked"] for row in output_rows),
        "planned_positions": sum(row["planned_positions"] for row in output_rows),
        "successful_positions": sum(row["successful_positions"] for row in output_rows),
        "exhausted_positions": sum(row["exhausted_positions"] for row in output_rows),
        "pending_positions": sum(row["pending_positions"] for row in output_rows),
        "unlocked_positions": sum(row["unlocked_positions"] for row in output_rows),
        "selected_templates": len(selected_rows),
        "loaded_templates": sum(row["successful_positions"] > 0 for row in output_rows),
        "verified_templates": by_status["verified"],
        **total,
        "baseline_loaded_templates": sum(row["baseline_successful"] > 0 for row in output_rows),
        "selected_baseline_loaded_templates": sum(
            row["selected"] and row["baseline_successful"] > 0 for row in output_rows),
        "extra_loaded_templates": sum(row["extra_successful"] > 0 for row in output_rows),
        "by_status": by_status,
        "by_kind": by_kind,
        "by_shape": shape_data,
        "by_triple": by_triple,
        "gap_reasons": dict(sorted(gap_counts.items())),
        "episodes": {
            "total": len(episodes),
            "matched": sum(entry is not None for entry in bound.values()),
            "unmatched": sum(entry is None for entry in bound.values()),
            "captured": len(captured),
            "exhausted": len(exhausted),
            "verified_outcomes": sum(row["successful_positions"] for row in output_rows),
            "unmatched_captured": unmatched_captured,
            "unmatched_exhausted": unmatched_exhausted,
            "unlocked_captures": sum(
                1 for episode_id in captured
                if (entry := bound[episode_id]) is not None and not entry[2]),
        },
    }
    return {"rows": output_rows, "summary": summary}

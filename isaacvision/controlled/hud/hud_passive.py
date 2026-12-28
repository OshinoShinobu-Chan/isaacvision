"""Check Tainted Isaac passive-item grid labels from visible HUD evidence.

The rule accepts only the measured character-21 layouts: complete 2x4 (eight
slots) and 2x6 (twelve slots) grids with one or two occupied passive icons and
exactly one selected slot.  Every slot marker or icon, and the white selection
frame, must contribute in its own authoritative crop under per-primitive
ablation.  Occupied icons must match exactly one passive collectible candidate
on the complete actual crop, and the matched identity must be in the verified
passive subset.  Hidden inventory, Birthright and command history are never
consulted.
"""

from __future__ import annotations

from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels
from isaacvision.dataset.views import hud_crop_index, restore_crop

from ..replay.backend import primitive_id
from ..visual.icon_layers import hud_layers, item_candidates
from .passive_grid import passive_masks

_RULE = "AL-HUD-05"
# Only these passive identities have been verified on sealed real frames.
_VERIFIED_PASSIVE_IDS = frozenset({1, 2})
_LAYOUTS = {
    "grid_2x4": (8, (0, 1, 2, 3, 6, 7, 8, 9)),
    "grid_2x6": (12, tuple(range(12))),
}


def _fail(reason: str, cause: Exception | None = None) -> None:
    failure = ReplayError(_RULE, reason)
    if cause is None:
        raise failure
    raise failure from cause


def _display_slot(layout: str, physical: int) -> int:
    cols = 4 if layout == "grid_2x4" else 6
    return (physical // 6) * cols + physical % 6


def _grid_plan(grid: object) -> tuple[str, int, dict[int, tuple], tuple]:
    """Check that the visible grid is complete and has exactly one selection."""
    if type(grid) is not dict:
        _fail("missing visible passive grid")
    layout = grid.get("visible_grid")
    if type(layout) is not str or layout not in _LAYOUTS:
        _fail("unsupported passive grid layout")
    count, expected_physical = _LAYOUTS[layout]
    cells = grid.get("cells")
    if type(cells) not in (tuple, list) or len(cells) != count:
        _fail("incomplete passive grid markers")
    spans = {}
    for entry in cells:
        if type(entry) not in (tuple, list) or len(entry) != 4:
            _fail("invalid passive grid cell span")
        physical, draw, first, span = entry
        if (any(type(value) is not int for value in entry)
                or physical not in expected_physical or physical in spans
                or draw < 0 or first < 0 or first % 2 or span not in (2, 4)):
            _fail("invalid passive grid cell span")
        spans[physical] = (physical, draw, first, span)
    if set(spans) != set(expected_physical):
        _fail("incomplete passive grid layout")
    occupied = grid.get("occupied")
    if type(occupied) is not dict or not 1 <= len(occupied) <= 2:
        _fail("unsupported occupied passive slot count")
    occupied_physical = set()
    for physical, draw in occupied.items():
        if (type(physical) is not int or physical not in spans
                or type(draw) is not int or spans[physical][1] != draw
                or spans[physical][3] != 4):
            _fail("inconsistent occupied passive slot markers")
        occupied_physical.add(physical)
    if (len(occupied_physical) != len(occupied)
            or occupied_physical != {p for p, cell in spans.items() if cell[3] == 4}):
        _fail("inconsistent occupied passive slot count")
    selection = grid.get("selection")
    if type(selection) not in (tuple, list) or len(selection) != 4:
        _fail("exactly one passive selection marker is required")
    cell, draw, first, marker = selection
    if (any(type(value) is not int for value in selection)
            or cell not in spans or draw < 0 or first < 0 or first % 2
            or marker != 2):
        _fail("invalid passive selection marker")
    selection_key = primitive_id(draw, first, marker)
    marker_keys = {primitive_id(span[1], start, 2)
                   for span in spans.values()
                   for start in range(span[2], span[2] + span[3], 2)}
    if len(marker_keys) != count + len(occupied):
        _fail("duplicate passive grid primitive")
    if selection_key in marker_keys:
        _fail("passive selection reuses a grid primitive")
    return layout, count, spans, tuple(selection)


def _inventory(replay) -> dict[str, frozenset[str]]:
    """Read the replay's declared replacement inventory without mutating it."""
    try:
        groups = replay.inventory
        result = {}
        for group in groups:
            for primitive in group.primitives:
                key = primitive.id
                replacements = primitive.replacements
                if type(key) is not str or key in result:
                    _fail("invalid or repeated passive replay primitive")
                if type(replacements) not in (tuple, list, set, frozenset):
                    _fail("invalid passive replay replacement inventory")
                if any(type(value) is not str for value in replacements):
                    _fail("invalid passive replay replacement inventory")
                result[key] = frozenset(replacements)
        if not result:
            _fail("empty passive replay inventory")
        return result
    except ReplayError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        _fail("missing passive replay inventory", exc)


def _layer_consistency(options, layout, spans, item_keys):
    """Require hud_layers options to describe exactly the occupied grid slots."""
    if type(options) is not dict:
        _fail("invalid HUD layer options")
    expected = {}
    for physical, span in spans.items():
        if span[3] == 4:
            draw = span[1]
            if draw in expected:
                _fail("batched passive icon draw cannot address one slot")
            expected[draw] = physical
    observed = set()
    for draw, layer in options.items():
        if type(layer) is not dict:
            _fail("invalid HUD layer option")
        slot = layer.get("slot")
        if type(slot) not in (tuple, list) or len(slot) != 2:
            _fail("invalid HUD layer slot descriptor")
        if slot[0] != "passive_items":
            continue
        if draw not in expected:
            _fail("unexpected passive HUD layer option")
        physical = expected[draw]
        if (slot[1] != f"passive_item_{physical}"
                or tuple(layer.get("draws", ())) != (draw,)
                or layer.get("visible_grid") != layout
                or draw in observed):
            _fail("inconsistent passive HUD layer option")
        keys = layer.get("keys")
        if type(keys) not in (tuple, list) or frozenset(keys) != item_keys:
            _fail("incomplete passive icon layer candidate inventory")
        observed.add(draw)
    if observed != set(expected):
        _fail("missing occupied passive HUD layer option")


def _proof(evidence, replay, trace, icons):
    """Measure and identify every slot, rejecting any unsupported case."""
    try:
        row = evidence.row
        observation = evidence.observation
        snapshot = evidence.snapshot
    except AttributeError as exc:
        _fail("missing same-frame passive evidence", exc)
    if type(row) is not dict or type(observation) is not dict:
        _fail("invalid same-frame passive evidence")
    external = observation.get("external_values")
    if type(external) is not dict:
        _fail("missing external character context")
    character = external.get("player_character_id")
    if type(character) is not int or character != 21:
        _fail("unsupported character layout for passive grid")
    offline = observation.get("offline_candidates")
    if offline is not None:
        if type(offline) is not dict:
            _fail("invalid passive HUD observation context")
        hud = offline.get("hud")
        if hud is not None:
            if type(hud) is not dict:
                _fail("invalid passive HUD observation context")
            if "character" in hud and (type(hud["character"]) is not int
                                       or hud["character"] != character):
                _fail("inconsistent passive HUD character context")
    uid = row.get("frame_uid")
    if type(uid) is not str or not uid:
        _fail("invalid frame UID for passive grid")
    if type(snapshot) is not dict:
        _fail("missing passive HUD snapshot")
    draws = snapshot.get("draws")
    groups = snapshot.get("draw_groups")
    if not isinstance(draws, list) or not isinstance(groups, list):
        _fail("invalid passive HUD draw inventory")

    try:
        item_keys = item_candidates(icons)
    except ValueError as exc:
        _fail(str(exc), exc)
    try:
        options, grid = hud_layers(trace, draws, groups, icons)
    except ReplayError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        _fail("invalid HUD layer trace or inventory", exc)
    layout, count, spans, selection = _grid_plan(grid)
    _layer_consistency(options, layout, spans, item_keys)

    try:
        passive = passive_masks(grid, replay, uid, character)
    except ReplayError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        _fail("passive crop contribution failed", exc)
    if (type(passive) is not dict or passive.get("status") != "candidate"
            or passive.get("visible_grid") != layout):
        _fail("incomplete passive slot or selection contribution")
    raw_slots = passive.get("slots")
    if type(raw_slots) not in (tuple, list) or len(raw_slots) != count:
        _fail("incomplete passive grid slot proof")
    try:
        reported_selection = tuple(passive.get("selection"))
    except TypeError as exc:
        _fail("missing passive selection contribution", exc)
    if reported_selection != selection:
        _fail("passive selection marker differs from grid evidence")

    by_physical = {}
    for entry in raw_slots:
        if type(entry) is not dict:
            _fail("invalid passive slot proof")
        physical = entry.get("physical")
        if type(physical) is not int or physical not in spans or physical in by_physical:
            _fail("invalid or repeated passive physical slot")
        span = spans[physical]
        display = _display_slot(layout, physical)
        expected_ids = [primitive_id(span[1], start, 2)
                        for start in range(span[2], span[2] + span[3], 2)]
        if (entry.get("slot") != display
                or entry.get("present") is not (span[3] == 4)
                or type(entry.get("selected")) is not bool
                or tuple(entry.get("primitives", ())) != tuple(expected_ids)
                or type(entry.get("in_crop_rgb")) is not int
                or entry["in_crop_rgb"] <= 0):
            _fail("inconsistent passive slot contribution proof")
        by_physical[physical] = entry
    if set(by_physical) != set(spans):
        _fail("incomplete passive slot set")
    selected = [physical for physical, entry in by_physical.items() if entry["selected"]]
    if selected != [selection[0]]:
        _fail("exactly one passive slot must be selected")

    inventory = _inventory(replay)
    selection_key = primitive_id(*selection[1:])
    if selection_key not in inventory or inventory[selection_key]:
        _fail("selection marker lacks isolated replay primitives")
    for physical, entry in by_physical.items():
        expected_ids = entry["primitives"]
        if any(key not in inventory for key in expected_ids):
            _fail("missing passive slot replay primitives")
        if not entry["present"]:
            if any(inventory[key] for key in expected_ids):
                _fail("empty passive marker exposes icon replacements")
        elif sum(bool(inventory[key]) for key in expected_ids) != 1:
            _fail("missing or ambiguous addressable passive icon")

    resolved = {}
    for physical, entry in by_physical.items():
        display = _display_slot(layout, physical)
        present = entry["present"]
        collectible_id = None
        if present:
            editable = [key for key in entry["primitives"] if inventory[key]]
            key = editable[0]
            if inventory[key] != item_keys:
                _fail("incomplete passive icon candidate inventory")
            slot = f"passive_item_{physical}"
            try:
                crop = hud_crop_index(
                    uid, "passive_items", slot,
                    player_character_id=character, visible_grid=layout)
            except (KeyError, TypeError, ValueError) as exc:
                _fail("invalid passive icon crop reference", exc)
            if crop.get("selectors", {}).get("display_slot") != display:
                _fail("passive crop display slot mismatch")
            try:
                matches = replay.matching_candidates(
                    key, slot, lambda rgb, crop=crop: restore_crop(rgb, crop, expected=crop))
            except ReplayError:
                raise
            except (KeyError, TypeError, ValueError) as exc:
                _fail("passive icon comparison failed", exc)
            if type(matches) not in (tuple, list) or len(matches) != 1:
                _fail("passive icon alternatives collide or do not apply")
            matched = matches[0]
            if type(matched) is not str or matched not in item_keys:
                _fail("matched passive icon is outside the complete inventory")
            collectible_id = int(matched[5:])
            if collectible_id not in _VERIFIED_PASSIVE_IDS:
                _fail("matched icon is not a verified passive collectible")
        resolved[physical] = {
            "slot": display,
            "present": present,
            "collectible_id": collectible_id,
            "selected": entry["selected"],
        }
    if sorted(item["slot"] for item in resolved.values()) != list(range(count)):
        _fail("incomplete passive display slot mapping")
    slots = [resolved[physical]
             for physical in sorted(resolved, key=lambda p: _display_slot(layout, p))]
    return slots


def passive_labels(evidence, replay, trace, icons) -> TaskLabels:
    """Label character-21 visible passive slots from the sealed HUD evidence.

    Args:
        evidence: Same-frame evidence containing the bound row, snapshot and
            external ``player_character_id`` context.
        replay: Fresh replay pass exposing the declared primitive inventory and
            isolated ablation/replacement comparisons.
        trace: Verified frame trace passed to :func:`hud_layers`.
        icons: Raw local ``comparison_textures(game, visual)`` dictionary, or
            an empty value when icon comparison is disabled.

    Returns:
        ``TaskLabels`` whose labels are exactly
        ``{"hud": {"passive_items": {"slots": [...]}}}`` with complete
        ``AL-HUD-05`` leaves for ``slot``, ``present``, ``collectible_id`` and
        ``selected`` on every display slot.  Empty slots carry a null
        ``collectible_id`` with an ``NA`` leaf.

    Notes:
        Only complete 2x4 and 2x6 grids with one or two occupied slots,
        complete 721-candidate ``item-`` inventories, real-crop ablation
        contribution for every marker and the selection frame, exactly one
        selected slot (which may be empty), and one verified passive icon
        identity on the actual crop are accepted.  Unsupported layouts,
        collisions, ambiguous markers, incomplete inventories and unverified
        identities raise ``ReplayError('AL-HUD-05', ...)``; replay failures
        such as ``AL-RPL-01``/``AL-RPL-02`` propagate unchanged.
    """
    return _labels(_proof(evidence, replay, trace, icons))


def _labels(slots):
    base = "/hud/passive_items/slots/"
    leaves = {}
    for index, slot in enumerate(slots):
        prefix = f"{base}{index}/"
        leaves[prefix + "slot"] = LeafConclusion("VALUE", _RULE)
        leaves[prefix + "present"] = LeafConclusion("VALUE", _RULE)
        if slot["present"]:
            leaves[prefix + "collectible_id"] = LeafConclusion("VALUE", _RULE)
        else:
            leaves[prefix + "collectible_id"] = LeafConclusion(
                "NA", _RULE, "empty_passive_slot")
        leaves[prefix + "selected"] = LeafConclusion("VALUE", _RULE)
    return TaskLabels({"hud": {"passive_items": {"slots": slots}}}, leaves)


def passive_crops(uid: str, parent: TaskLabels) -> list[dict]:
    """Resolve the measured display slots of a checked TG-2E parent back to physical inputs."""
    labels = parent.labels
    hud = labels.get("hud")
    if (labels.keys() != {"hud"} or type(hud) is not dict
            or hud.keys() != {"resources", "passive_items"}):
        _fail("missing complete passive parent")
    grid = hud["passive_items"]
    if grid is None:
        return []
    resources = hud["resources"]
    if (type(resources) is not dict
            or resources.keys() != {"coins", "keys", "bombs", "golden_key", "golden_bomb",
                                     "giga_bomb", "character_specific"}
            or resources["character_specific"] is not None
            or any(type(resources[k]) is not int or not 0 <= resources[k] <= 99
                   for k in ("coins", "keys", "bombs"))
            or any(type(resources[k]) is not bool for k in ("giga_bomb", "golden_key"))
            or (resources["giga_bomb"] and (resources["golden_bomb"] is not None or not resources["bombs"]))
            or (not resources["giga_bomb"] and type(resources["golden_bomb"]) is not bool)
            or type(grid) is not dict or grid.keys() != {"slots"} or type(grid["slots"]) is not list):
        _fail("conflicting passive parent branch")
    slots = grid["slots"]
    layout = next((k for k, (n, _) in _LAYOUTS.items() if n == len(slots)), None)
    if not layout:
        _fail("incomplete passive grid")
    for index, slot in enumerate(slots):
        if (type(slot) is not dict or slot.keys() != {"slot", "present", "selected", "collectible_id"}
                or type(slot["slot"]) is not int or slot["slot"] != index
                or type(slot["selected"]) is not bool or type(slot["present"]) is not bool
                or (slot["present"] and (type(slot["collectible_id"]) is not int
                                         or slot["collectible_id"] not in _VERIFIED_PASSIVE_IDS))
                or (not slot["present"] and slot["collectible_id"] is not None)):
            _fail("invalid passive slot")
    actual = {k: v for k, v in parent.leaves.items() if k.startswith("/hud/passive_items/")}
    if (sum(s["selected"] for s in slots) != 1 or not 1 <= sum(s["present"] for s in slots) <= 2
            or actual != _labels(slots).leaves):
        _fail("incomplete checked passive slot evidence")
    return [hud_crop_index(uid, "passive_items", f"passive_item_{i}",
                           player_character_id=21, visible_grid=layout) for i in _LAYOUTS[layout][1]]

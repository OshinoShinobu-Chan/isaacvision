"""Prove isolated active-item icons and their visible charge ticks on the same HUD."""

from dataclasses import asdict

import numpy as np

from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule
from isaacvision.dataset.views import hud_crop_index, restore_crop

from ..io import canonical, digest
from ..replay.backend import primitive_id, replay_stream
from ..replay.draw_templates import draw_signatures
from ..visual import screen
from ..visual.assets import read_xml
from ..visual.icon_layers import hud_layers, item_candidates
from . import hud_empty, hud_hourglass, hud_pocket, hud_trinkets
from .charge_bars import measure_slots

_ACTIVE = "TG-2B-ACTIVE"
_POCKET = "TG-2C-POCKET"
_RULES = {_ACTIVE: "AL-HUD-02", _POCKET: "AL-HUD-03"}
# Complete measured layout: each icon stack is followed by one independent
# bar draw. Positions refer to layers of the isolated HUD, never inventory.
_LAYERS = {
    "primary": (30, 4, "active_items_top_left", "active_primary"),
    "secondary": (28, 4, "active_items_top_left", "active_secondary"),
    "pocket_slot_0": (32, 12, "pocket", "pocket_slot_0"),
}
# Candidate domains come from independent full-crop comparisons. They only
# narrow applicability: the draw signature cannot supply an item identity.
_MEASURED = {
    _ACTIVE: ((33, 44), (728, 477), (419, 33), (160, 263), (124, 78), (58, 485), (56, 422)),
    _POCKET: ((35,), (58,), (136,), (38,), (713,)),
}
_BASE = {33: 4, 44: 2, 35: 4}
_MAXIMA = {**_BASE, 38: 1, 56: 2, 58: 3, 78: 6, 124: 2, 136: 3, 160: 4, 263: 4,
           419: 4, 422: 2, 477: 6, 485: 4, 713: 300, 728: 2}


def _slots(task):
    return ("primary", "secondary") if task == _ACTIVE else ("pocket_slot_0",)


def _static_charges(game, *, mixed=False):
    # FUN_006f14d0 / 006f3cd0: the default charge type is normal. Never
    # substitute the older base items.xml, or infer the type from cooldown.
    expected = _MAXIMA if mixed else _BASE
    result = {}
    for node in read_xml(game / "resources-dlc3/items.xml"):
        if node.tag != "active":
            continue
        item = int(node.attrib["id"])
        if item not in expected:
            continue
        kind = "timed" if item == 713 else "normal"
        if item in result or node.get("chargetype", "normal") != kind:
            raise ValueError("unsupported active charge configuration")
        result[item] = int(node.attrib["maxcharges"])
    if result != expected:
        raise ValueError("changed or incomplete active charge configuration")
    return result


def _labels(task, items=None):
    """Project the measured bar and dedicated-icon appearances onto the schema."""
    if items is None:
        items = _MEASURED[task][0]
    if items not in _MEASURED[task]:
        raise ReplayError(_RULES[task], "unverified combination of active items")
    rule = _RULES[task]
    if task == _ACTIVE:
        result = TaskLabels({"hud": {"active_items": []}}, {})
    else:
        result = hud_empty.slot_labels(_POCKET)
    for i, slot in enumerate(_slots(task)):
        item = items[i]
        continuous = item in (38, 713)
        ticks = _MAXIMA[item] if task == _POCKET else 0
        values = {"item_id": item, "charge_mode": "timed" if item == 713 else "rooms",
                  "charge": None if continuous else ticks, "full": True if continuous else None,
                  "overcharge": None if continuous else 0, "extra_hud": []}
        if task == _ACTIVE:
            values.update(slot=slot, selected=slot == "primary")
            if item == 422:
                values.update(charge=None, overcharge=None, extra_hud=[{
                    "kind": "glowing_hour_glass", "active": True, "count": None, "icon_index": None,
                }])
            result.labels["hud"]["active_items"].append(values)
            prefix = f"/hud/active_items/{i}/"
        else:
            target = result.labels["hud"]["pocket"]["slots"][0]
            target.update(present=True, kind="active_item", **values)
            values = target
            prefix = "/hud/pocket/slots/0/"
        for name, value in values.items():
            leaf_rule = "AL-PRG-01" if name in ("charge_mode", "selected") else rule
            if name == "extra_hud" and value:
                for key, field in value[0].items():
                    leaf = (LeafConclusion("NA", rule, "state_only_icon") if field is None
                            else LeafConclusion("VALUE", rule))
                    result.leaves[prefix + "extra_hud/0/" + key] = leaf
            elif value is None:
                reason = "ticked_charge_bar" if name == "full" else "not_applicable_to_active_item"
                if name in ("charge", "overcharge"):
                    reason = "continuous_charge_bar"
                if item == 422:
                    reason = "no_visible_charge_bar"
                result.leaves[prefix + name] = LeafConclusion("NA", leaf_rule, reason)
            else:
                result.leaves[prefix + name] = LeafConclusion("VALUE", leaf_rule)
    return result


def _observed(task, items, bars, config, *, hourglass=False):
    """Require agreement of every measured icon, mode and visible fill.

    In the two continuous presentations BarOverlay 1 only repeats the
    outline. The full-height fill is measured independently of that overlay
    and of the configured maximum (300 for the timed item).
    """
    rule = _RULES[task]
    if items.keys() != set(_slots(task)):
        raise ReplayError(rule, "incomplete active item group")
    pair = tuple(items[slot] for slot in _slots(task))
    if pair not in _MEASURED[task]:
        raise ReplayError(rule, "unverified combination of active items")
    if (hourglass is not (pair == (56, 422))
            or bars.keys() != ({"primary"} if hourglass else items.keys())):
        raise ReplayError(rule, "incomplete state icon or charge bar evidence")
    for slot, item in items.items():
        # The configuration supplies the mode only. FUN_00757d80:38-40
        # permits a suppressed bar; the verified HUD stack must show it.
        if type(config.get(item)) is not int or config[item] != _MAXIMA[item]:
            raise ReplayError(rule, "unverified static active item mode")
        if hourglass and slot == "secondary":
            continue
        maximum = 1 if item in (38, 713) else _MAXIMA[item]
        visible = {"charge": maximum if task == _POCKET else 0,
                   "max_charge": maximum, "overcharge": 0}
        if canonical(bars.get(slot)) != canonical(visible):
            raise ReplayError(rule, "conflicting active icon, static mode or visible charge")
    return _labels(task, pair)


def _check_icon(evidence, replay, layers, keys, slot, rule, *, draw=None):
    default, count, region, physical = _LAYERS[slot]
    if draw is None:
        draw = default
    layer = layers.get(draw)
    if (not layer or layer.get("slot") != (region, physical) or layer.get("draws") != (draw,)
            or len(layer["keys"]) != len(keys) or set(layer["keys"]) != keys
            or evidence.snapshot["draws"][draw]["triangles"] != count):
        raise ReplayError(rule, "incomplete or displaced active icon stack")
    ids = tuple(primitive_id(draw, first, 2) for first in range(0, count, 2))
    inventory = {p.id: p.replacements for group in replay.inventory for p in group.primitives}
    if (len(inventory.get(ids[0], ())) != len(keys) or set(inventory[ids[0]]) != keys
            or any(inventory.get(key) != () for key in ids[1:])):
        raise ReplayError(rule, "ambiguous active replacement address")
    crop = hud_crop_index(evidence.row["frame_uid"], region, physical)
    x, y, r, b = crop["roi_px"]
    # The last quad is the untinted foreground. The preceding quads are
    # the shadow and, for the pocket, the four outline offsets.
    for targets in (*((key,) for key in ids), ids):
        _, mask = replay.ablate_primitives(*targets)
        if not mask.any() or mask[y:b, x:r].sum() != mask.sum():
            raise ReplayError(rule, "incomplete active foreground or combined crop contribution")
    matches = replay.matching_candidates(
        ids[0], physical, lambda rgb: restore_crop(rgb, crop, expected=crop))
    if len(matches) != 1 or matches[0] not in keys:
        raise ReplayError(rule, "ambiguous active icon on the actual input")
    return int(matches[0][5:])


def _measure(task, evidence, replay, trace, icons, config, index, sheets, *, mixed=None, controls=None):
    rule = _RULES[task]
    hud_empty.check_context(evidence, rule)
    try:
        keys = item_candidates(icons)
    except ValueError as exc:
        raise ReplayError(rule, "unverified active icon comparison inventory") from exc
    draws = evidence.snapshot["draws"]
    layers, grid = hud_layers(trace, draws, evidence.snapshot["draw_groups"], icons)
    positions = {slot: layer[0] for slot, layer in _LAYERS.items()} if mixed is None else mixed.active
    expected = set(positions.values())
    if mixed is not None:
        expected.add(mixed.trinket[0])
        if layers.get(mixed.trinket[0], {}).get("slot") != ("held_trinkets", "trinket_0"):
            raise ReplayError(rule, "unverified trinket in active HUD stack")
    if grid or layers.keys() != expected:
        raise ReplayError(rule, "unknown active icon layout")
    hourglass = task == _ACTIVE and mixed is not None and (len(draws), mixed.heart) == (41, 32)
    ordinary = ("primary",) if hourglass else _slots(task)
    if any(slot not in positions for slot in ordinary):
        raise ReplayError(rule, "unsupported secondary icon or non-active pocket")
    if task == _POCKET:
        rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
        hud_pocket.different_size(rgb, None, sheets, index, icons)
    uid = evidence.row["frame_uid"]
    bars = measure_slots(trace, draws, replay, uid, 27 if mixed is None else mixed.heart,
                         positions, _slots(task))
    # The bound suffix contains only the measured icon pairs (plus the
    # pocket outline), bars, known trinkets, pocket text and final copy.
    # The item comparison must also match the complete crop, including any
    # text overlap. A dedicated icon or an additional layer changes this
    # composition and cannot acquire extra_hud=[] from the item ID.
    items = {slot: _check_icon(evidence, replay, layers, keys, slot, rule, draw=positions[slot])
             for slot in ordinary}
    if hourglass:
        items["secondary"] = hud_hourglass.measure(evidence, replay, trace, icons, controls)
    return _observed(task, items, bars, config, hourglass=hourglass)


def _rule(task, fallback, icons, config, index, sheets, *, controls=None):
    def label(evidence, replay):
        draws = evidence.snapshot["draws"]
        if len(draws) == 36:
            trace = replay_stream(evidence)
            try:
                signature = digest(canonical(draw_signatures(trace, draws)))
            except ValueError as exc:
                raise ReplayError(_RULES[task], "invalid active presentation") from exc
            if signature == screen.ACTIVE_LAYOUT:
                return _measure(task, evidence, replay, trace, icons, config, index, sheets)
        elif len(draws) >= 39:
            trace = replay_stream(evidence)
            mixed = screen.mixed_hud(trace, draws)
            if mixed is not None and (task == _ACTIVE or "pocket_slot_0" in mixed.active):
                return _measure(task, evidence, replay, trace, icons, config, index, sheets,
                                mixed=mixed, controls=controls)
        return fallback.new_labeler()(evidence, replay)

    def validate(evidence, replay, result):
        expected = label(evidence, replay)
        if type(result) is not TaskLabels or canonical(asdict(result)) != canonical(asdict(expected)):
            raise ReplayError(_RULES[task], "active or pocket labels differ from same-frame evidence")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: label(e, r), validate)


def slot_rules(game, visual, pockets, icons, *, controls=None):
    """Build the three complete slot checks, including measured empty layouts."""
    rules = hud_empty.empty_rules(game, visual)
    rules[hud_trinkets.TASK] = hud_trinkets.trinket_rule(rules[hud_trinkets.TASK], icons)
    rules[_POCKET] = hud_pocket.pocket_rule(game, pockets, icons)
    config, sheets = _static_charges(game, mixed=True), hud_pocket.pocket_sheets(game, pockets[0])
    for task in (_ACTIVE, _POCKET):
        rules[task] = _rule(task, rules[task], icons, config, pockets[0], sheets, controls=controls)
    return rules


def check_slot_labels(task, result):
    """Reject a partial parent or a label outside the measured slot domain."""
    actual = canonical(asdict(result))
    if task in _RULES and any(actual == canonical(asdict(_labels(task, item))) for item in _MEASURED[task]):
        return
    if task == _POCKET:
        hud_pocket.check_pocket_labels(result)
    elif task == hud_trinkets.TASK:
        hud_trinkets.check_labels(result)
    elif actual != canonical(asdict(hud_empty.slot_labels(task))):
        raise ReplayError("AL-LBL-01", "unsupported or incomplete HUD result")

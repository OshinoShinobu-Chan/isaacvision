"""Project checked HUD tasks into strict per-slot visual A-crop supervision.

Only already checked ``TG-2B-ACTIVE``, ``TG-2C-POCKET``, ``TG-2D-TRINKET``
and ``TG-2E-RESOURCES`` task labels are transformed.  Program-filled,
readback, hidden-selector, sibling-slot and original-frame data never enter
the visual supervision, and no coverage conditions or training authority are
attached.
"""

from __future__ import annotations

import re
from copy import deepcopy

from isaacvision.dataset.index import Projection
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
)
from isaacvision.dataset.views import hud_crop_index

from ..hud.hud_active import check_slot_labels
from ..hud.hud_passive import passive_crops
from ..hud.hud_spells import spell_crops

_UID_PATTERN = re.compile(r"[A-Za-z0-9_.:-]{1,775}\Z")
_ACTIVE = "TG-2B-ACTIVE"
_POCKET = "TG-2C-POCKET"
_TRINKET = "TG-2D-TRINKET"
_RESOURCES = "TG-2E-RESOURCES"
_FORBIDDEN_RULES = frozenset({"AL-PRG-01", "AL-HUD-08"})
_ACTIVE_SLOTS = (
    ("primary", "active_primary"),
    ("secondary", "active_secondary"),
)
_TRINKET_SLOTS = ("trinket_0", "trinket_1")
_PASSIVE_PREFIX = "/hud/passive_items/slots/"
_SPELL_PREFIX = "/hud/resources/character_specific/poop_spell_slots/"


def _require_parent(task: str, parent: object) -> TaskLabels:
    if type(parent) is not TaskLabels:
        raise ValueError(f"{task} requires TaskLabels")
    return parent


def _relocate(
    parent: TaskLabels,
    prefix: str,
    slot: dict,
    removed: tuple[str, ...],
    *,
    present: bool | None = None,
    present_rule: str | None = None,
) -> TaskLabels:
    """Copy one slot's visual fields and root-relocate its conclusions."""
    if type(slot) is not dict:
        raise ReplayError("AL-LBL-01", "invalid HUD slot object")
    excluded = set(removed)
    records = []
    for pointer, leaf in parent.leaves.items():
        if type(pointer) is not str or not pointer.startswith(prefix + "/"):
            continue
        relative = pointer[len(prefix):]
        encoded_root = relative[1:].split("/", 1)[0]
        root = encoded_root.replace("~1", "/").replace("~0", "~")
        if leaf.rule_id in _FORBIDDEN_RULES:
            excluded.add(root)
        records.append((relative, root, leaf))
    labels = deepcopy(slot)
    for field in excluded:
        labels.pop(field, None)
    leaves = {}
    for relative, root, leaf in records:
        if root not in excluded:
            leaves[relative] = leaf
    if present is not None:
        if "present" in labels:
            raise ReplayError("AL-LBL-01", "duplicate HUD slot presence")
        if type(present_rule) is not str:
            raise ReplayError("AL-LBL-01", "missing HUD slot presence rule")
        labels["present"] = present
        leaves["/present"] = LeafConclusion("VALUE", present_rule)
    return TaskLabels(labels, leaves)


def _empty(rule: str) -> TaskLabels:
    return TaskLabels({"present": False}, {
        "/present": LeafConclusion("VALUE", rule),
    })


def _projection(crop: dict, supervision: TaskLabels) -> Projection:
    return Projection("A", crop["subject"], crop["route"], supervision, crop)


def _active(uid: str, parent: TaskLabels) -> list[Projection]:
    check_slot_labels(_ACTIVE, parent)
    hud = parent.labels.get("hud") if type(parent.labels) is dict else None
    items = hud.get("active_items") if type(hud) is dict else None
    if type(items) is not list:
        raise ReplayError("AL-LBL-01", "missing active item list")
    result = []
    for index, (slot_name, physical) in enumerate(_ACTIVE_SLOTS):
        if index < len(items):
            item = items[index]
            if (type(item) is not dict or item.get("slot") != slot_name):
                raise ReplayError("AL-LBL-01", "active slot order mismatch")
            supervision = _relocate(
                parent, f"/hud/active_items/{index}", item,
                ("slot", "selected", "charge_mode"),
                present=True, present_rule="AL-HUD-02",
            )
        else:
            supervision = _empty("AL-HUD-02")
        crop = hud_crop_index(uid, "active_items_top_left", physical)
        result.append(_projection(crop, supervision))
    return result


def _pocket(uid: str, parent: TaskLabels) -> list[Projection]:
    check_slot_labels(_POCKET, parent)
    hud = parent.labels.get("hud") if type(parent.labels) is dict else None
    pocket = hud.get("pocket") if type(hud) is dict else None
    slots = pocket.get("slots") if type(pocket) is dict else None
    if type(slots) is not list or len(slots) != 4:
        raise ReplayError("AL-LBL-01", "incomplete pocket slot list")
    result = []
    for index, slot in enumerate(slots):
        if type(slot) is not dict or slot.get("slot") != index:
            raise ReplayError("AL-LBL-01", "pocket slot order mismatch")
        supervision = _relocate(
            parent, f"/hud/pocket/slots/{index}", slot,
            ("slot", "charge_mode"),
        )
        crop = hud_crop_index(uid, "pocket", f"pocket_slot_{index}")
        result.append(_projection(crop, supervision))
    return result


def _trinket(uid: str, parent: TaskLabels) -> list[Projection]:
    check_slot_labels(_TRINKET, parent)
    hud = parent.labels.get("hud") if type(parent.labels) is dict else None
    held = hud.get("held_items") if type(hud) is dict else None
    trinkets = held.get("trinkets") if type(held) is dict else None
    if type(trinkets) is not list:
        raise ReplayError("AL-LBL-01", "missing held trinket list")
    result = []
    for index, physical in enumerate(_TRINKET_SLOTS):
        if index < len(trinkets):
            item = trinkets[index]
            if type(item) is not dict or item.get("slot") != index:
                raise ReplayError("AL-LBL-01", "trinket slot order mismatch")
            supervision = _relocate(
                parent, f"/hud/held_items/trinkets/{index}", item,
                ("slot",), present=True, present_rule="AL-HUD-04",
            )
        else:
            supervision = _empty("AL-HUD-04")
        crop = hud_crop_index(uid, "held_trinkets", physical)
        result.append(_projection(crop, supervision))
    return result


def _resources(uid: str, parent: TaskLabels) -> list[Projection]:
    passive = passive_crops(uid, parent)
    spells = spell_crops(uid, parent)
    result = []
    if passive:
        hud = parent.labels.get("hud") if type(parent.labels) is dict else None
        grid = hud.get("passive_items") if type(hud) is dict else None
        slots = grid.get("slots") if type(grid) is dict else None
        if type(slots) is not list:
            raise ReplayError("AL-HUD-05", "missing passive slot list")
        seen = set()
        for crop in passive:
            selectors = crop.get("selectors") if type(crop) is dict else None
            display = selectors.get("display_slot") if type(selectors) is dict else None
            if (type(display) is not int or not 0 <= display < len(slots)
                    or display in seen):
                raise ReplayError("AL-HUD-05", "invalid passive display slot mapping")
            seen.add(display)
            slot = slots[display]
            if type(slot) is not dict or slot.get("slot") != display:
                raise ReplayError("AL-HUD-05", "passive display slot order mismatch")
            supervision = _relocate(
                parent, f"{_PASSIVE_PREFIX}{display}", slot, ("slot",),
            )
            result.append(_projection(crop, supervision))
    if spells:
        hud = parent.labels.get("hud") if type(parent.labels) is dict else None
        resources = hud.get("resources") if type(hud) is dict else None
        special = (resources.get("character_specific")
                   if type(resources) is dict else None)
        slots = special.get("poop_spell_slots") if type(special) is dict else None
        if type(slots) is not list or len(slots) != len(spells):
            raise ReplayError("AL-HUD-05", "missing spell slot list")
        for index, crop in enumerate(spells):
            slot = slots[index]
            if type(slot) is not dict or slot.get("slot") != index:
                raise ReplayError("AL-HUD-05", "spell slot order mismatch")
            supervision = _relocate(
                parent, f"{_SPELL_PREFIX}{index}", slot, ("slot",),
            )
            result.append(_projection(crop, supervision))
    return result


def hud_projections(uid: str, tasks: dict[str, TaskLabels]) -> list[Projection]:
    """Project checked HUD task labels into strict per-slot A-crop supervision.

    Args:
        uid: Checked frame UID; validated with the same pattern as view
            diagnostics.  It is used only to resolve crop geometry and never
            enters supervision.
        tasks: Already checked and independently validated task results.  Only
            the four HUD parent keys are inspected; all other task keys are
            ignored without accessing their values.

    Returns:
        Projections in ``view_checks`` order: active primary/secondary, four
        pocket slots, trinket 0/1, then passive display slots and fixed-order
        spell slots.  Each supervision is a single-slot ``TaskLabels`` whose
        labels are that slot's visual fields at the root and whose leaves are
        relocated to root pointers.  ``conditions`` remains the empty tuple.

    Raises:
        ValueError: If the UID or task mapping has an invalid type, or a
            present HUD parent is not a ``TaskLabels``.
        ReplayError: If an existing parent fails its complete-domain check or
            is a partial/unsupported slot branch.

    Notes:
        Fixed ``slot`` addressing, active ``selected``, active/pocket
        ``charge_mode`` and any ``AL-PRG-01``/``AL-HUD-08`` leaves are removed.
        Passive/spell ``selected`` and every applicable sibling field are
        retained.  Active and trinket arrays become per-slot ``present``
        booleans; absent slots contain only ``present=False`` with the
        corresponding ``AL-HUD-02``/``AL-HUD-04`` value conclusion.  Inputs are
        never mutated, unknown visual fields are preserved, and no report,
        hidden selector, sibling slot, frame location, coverage condition or
        training authorization is read or emitted.
    """
    if type(uid) is not str or _UID_PATTERN.fullmatch(uid) is None:
        raise ValueError("invalid frame UID")
    if type(tasks) is not dict:
        raise ValueError("invalid task results")
    result = []
    for task, project in (
        (_ACTIVE, _active),
        (_POCKET, _pocket),
        (_TRINKET, _trinket),
    ):
        if task in tasks:
            result.extend(project(uid, _require_parent(task, tasks[task])))
    if _RESOURCES in tasks:
        parent = _require_parent(_RESOURCES, tasks[_RESOURCES])
        result.extend(_resources(uid, parent))
    return result

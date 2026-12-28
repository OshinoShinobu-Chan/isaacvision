from __future__ import annotations

import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.hud import hud_passive as hud
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.replay.backend import primitive_id
from isaacvision.controlled.visual import icon_layers
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH, hud_crop_index

_ROOT = Path(__file__).resolve().parents[3]
_FIELDS = (
    "slot", "present", "collectible_id", "selected",
)
_LAYOUTS = {
    "grid_2x4": (8, (0, 1, 2, 3, 6, 7, 8, 9)),
    "grid_2x6": (12, tuple(range(12))),
}
_ITEM_KEYS = tuple(f"item-{number}" for number in range(1, 733)
                   if number not in (43, 61, 235, 587, 613, 620, 630, 648, 662, 666, 718))
_ICONS = {key: key.encode().ljust(4096, b"\0") for key in _ITEM_KEYS}
_TEST_PIN = digest(canonical({k: digest(v) for k, v in _ICONS.items()}))
_ICONS["trinket-1"] = b"trinket-texture"
_DEFAULT_ICONS = object()
_FRAME = np.arange(FRAME_WIDTH * FRAME_HEIGHT * 3, dtype=np.int64)
_FRAME = (_FRAME % 251).astype(np.uint8).tobytes()
_FRAME_ARRAY = np.frombuffer(_FRAME, np.uint8).reshape(FRAME_HEIGHT, FRAME_WIDTH, 3)

def _roi(layout, physical):
    crop = hud_crop_index(
        "test-frame", "passive_items", f"passive_item_{physical}",
        player_character_id=21, visible_grid=layout)
    return tuple(crop["roi_px"])

def _mask_at(layout, physical, *, inside=True):
    mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), bool)
    left, top, _right, _bottom = _roi(layout, physical)
    if inside:
        mask[top, left] = True
    else:
        mask[0, 0] = True
    return mask

def _grid_and_options(layout, occupied, selected):
    _, physicals = _LAYOUTS[layout]
    cells = []
    occupied_map = {}
    empty = 0
    for physical in physicals:
        if physical in occupied:
            draw = 10 + physical
            cells.append((physical, draw, 0, 4))
            occupied_map[physical] = draw
        else:
            cells.append((physical, 40, 2 * empty, 2))
            empty += 1
    selection = None if selected is None else (selected, 41, 0, 2)
    grid = {
        "visible_grid": layout,
        "cells": tuple(cells),
        "selection": selection,
        "occupied": occupied_map,
    }
    options = {}
    for physical, draw in occupied_map.items():
        options[draw] = {
            "draws": (draw,),
            "slot": ("passive_items", f"passive_item_{physical}"),
            "visible_grid": layout,
            "grid_cells": tuple(cells),
            "keys": tuple(sorted(_ITEM_KEYS)),
        }
    return grid, options

class _FakeReplay:
    def __init__(self, grid, matched_ids, *, drop=(), replacements=None,
                 ablate_error=None, match_error=None):
        self.grid = grid
        self.ablate_error = ablate_error
        self.match_error = match_error
        self.calls = []
        self.matching_calls = []
        self.inputs = {}
        layout = grid["visible_grid"]
        self.masks = {}
        inventory = {}
        for physical, draw, first, count in grid["cells"]:
            ids = [primitive_id(draw, start, 2)
                   for start in range(first, first + count, 2)]
            if count == 4:
                inventory[ids[0]] = tuple(sorted(_ITEM_KEYS))
                inventory[ids[1]] = ()
                self.masks[frozenset((ids[1],))] = _mask_at(layout, physical)
            else:
                for key in ids:
                    inventory[key] = ()
            keys = frozenset(ids)
            self.masks[keys] = _mask_at(layout, physical)
        selection = grid.get("selection")
        if selection is not None:
            key = primitive_id(*selection[1:])
            inventory[key] = ()
            self.masks[frozenset((key,))] = _mask_at(layout, selection[0])
        if replacements is not None:
            replacements(inventory)
        self.matches = {}
        for physical in sorted(grid["occupied"]):
            key = primitive_id(10 + physical, 0, 2)
            self.matches[key] = (matched_ids.get(physical, "item-1"),)
        self.inventory = tuple(
            SimpleNamespace(
                id=f"group-{index}",
                primitives=(SimpleNamespace(
                    id=key, source_id="test",
                    replacements=tuple(values)),))
            for index, (key, values) in enumerate(inventory.items())
            if key not in drop
        )

    def ablate_primitives(self, *keys):
        self.calls.append(tuple(keys))
        if self.ablate_error is not None:
            raise self.ablate_error
        mask = self.masks[frozenset(keys)]
        return mask, mask

    def matching_candidates(self, key, input_id, model_input):
        self.matching_calls.append((key, input_id))
        if self.match_error is not None:
            raise self.match_error
        self.inputs[input_id] = model_input(_FRAME)
        return self.matches[key]

def _prepare(layout="grid_2x4", occupied=(0,), selected=0, matched_ids=None,
             *, character=21, icons=_DEFAULT_ICONS, drop=(), replacements=None,
             confirm_inventory=None, ablate_error=None, match_error=None):
    grid, options = _grid_and_options(layout, set(occupied), selected)
    if matched_ids is None:
        matched_ids = {physical: ("item-1" if index == 0 else "item-2")
                       for index, physical in enumerate(sorted(occupied))}
    replay = _FakeReplay(
        grid, matched_ids, drop=drop, replacements=replacements,
        ablate_error=ablate_error, match_error=match_error)
    if icons is _DEFAULT_ICONS:
        icons = dict(_ICONS)
    import_ = confirm_inventory if confirm_inventory is not None else [619, 1, 2]
    observation = {
        "external_values": {"player_character_id": character},
        "offline_candidates": {"hud": {
            "character": 21, "confirmed_inventory": import_,
        }},
    }
    evidence = SimpleNamespace(
        row={"frame_uid": "test-frame"},
        observation=observation,
        snapshot={"draws": [{"triangles": 0}] * 64, "draw_groups": []},
        environment={},
    )
    return {
        "evidence": evidence, "replay": replay, "trace": b"trace",
        "icons": icons, "grid": grid, "options": options,
    }

def _label(case):
    with (patch.object(icon_layers, "_POOL_SHA256", _TEST_PIN),
          patch.object(hud, "hud_layers", return_value=(case["options"], case["grid"]))):
        return hud.passive_labels(
            case["evidence"], case["replay"], case["trace"], case["icons"])

def _field_rules():
    sources = json.loads(
        (_ROOT / "docs/architecture/label_sources.json").read_text(
            encoding="utf-8"))
    return sources["fields"]

class _SyntheticLabelTests(unittest.TestCase):
    def test_2x4_labels_exact_structure_leaves_and_verified_ids(self):
        result = _label(_prepare(
            "grid_2x4", (0, 1), 0, {0: "item-1", 1: "item-2"}))
        self.assertIsInstance(result, TaskLabels)
        self.assertEqual(result.labels.keys(), {"hud"})
        self.assertEqual(result.labels["hud"].keys(), {"passive_items"})
        self.assertEqual(result.labels["hud"]["passive_items"].keys(), {"slots"})
        slots = result.labels["hud"]["passive_items"]["slots"]
        self.assertEqual(len(slots), 8)
        self.assertEqual([slot["slot"] for slot in slots], list(range(8)))
        self.assertEqual(slots[0], {
            "slot": 0, "present": True, "collectible_id": 1, "selected": True,
        })
        self.assertEqual(slots[1], {
            "slot": 1, "present": True, "collectible_id": 2, "selected": False,
        })
        for index in range(2, 8):
            self.assertEqual(slots[index], {
                "slot": index, "present": False, "collectible_id": None,
                "selected": False,
            })
        self.assertEqual(len(result.leaves), 8 * 4)
        rules = _field_rules()
        for index in range(8):
            for field in _FIELDS:
                pointer = f"/hud/passive_items/slots/{index}/{field}"
                leaf = result.leaves[pointer]
                self.assertEqual(leaf.rule_id,
                                 rules["hud.passive_items.slots[]." + field])
                self.assertEqual(leaf.rule_id, "AL-HUD-05")
                if field == "collectible_id" and not slots[index]["present"]:
                    self.assertEqual(leaf.state, "NA")
                    self.assertTrue(leaf.reason.strip())
                else:
                    self.assertEqual(leaf.state, "VALUE")
                    self.assertIsNone(leaf.reason)
        validate_labels(result, frozenset(result.leaves))
    def test_2x6_selected_empty_slot_and_single_slot_selection(self):
        result = _label(_prepare("grid_2x6", (0, 11), 4, {0: "item-2", 11: "item-1"}, confirm_inventory=[619, 33, 44]))
        slots = result.labels["hud"]["passive_items"]["slots"]
        self.assertEqual([s["slot"] for s in slots], list(range(12)))
        self.assertEqual((slots[0]["collectible_id"], slots[11]["collectible_id"]), (2, 1))
        self.assertEqual(slots[4], {"slot": 4, "present": False, "collectible_id": None, "selected": True})
        self.assertEqual(result.leaves["/hud/passive_items/slots/4/collectible_id"],
                         LeafConclusion("NA", "AL-HUD-05", "empty_passive_slot"))
        self.assertEqual([s["slot"] for s in slots if s["selected"]], [4])
        validate_labels(result, frozenset(result.leaves))
        result = _label(_prepare("grid_2x4", (0,), 6, {0: "item-1"}))
        slots = result.labels["hud"]["passive_items"]["slots"]
        self.assertEqual((len(slots), slots[4]["present"], slots[4]["selected"], slots[0]["selected"]), (8, False, True, False))
        result = _label(_prepare("grid_2x6", (7,), 7, {7: "item-2"}))
        slots = result.labels["hud"]["passive_items"]["slots"]
        self.assertEqual((slots[7]["present"], slots[7]["collectible_id"], slots[7]["selected"],
                          sum(s["present"] for s in slots)), (True, 2, True, 1))
    def test_hidden_inventory_never_changes_identity_or_layout(self):
        first = _prepare("grid_2x4", (0,), 0, {0: "item-1"})
        second = deepcopy(first)
        second["evidence"].observation = deepcopy(
            first["evidence"].observation)
        second["evidence"].observation["offline_candidates"]["hud"].update({
            "confirmed_inventory": [619, 33, 44],
            "active": [{"item": 33, "charge": 4}] * 4,
        })
        one, two = _label(first), _label(second)
        self.assertEqual(one.labels, two.labels)
        self.assertEqual(one.leaves, two.leaves)
        self.assertEqual(len(one.labels["hud"]["passive_items"]["slots"]), 8)

    def test_crop_lambda_restores_exact_slot_input_for_each_icon(self):
        case = _prepare("grid_2x4", (0, 1), 0, {0: "item-1", 1: "item-2"})
        _label(case)
        replay = case["replay"]
        self.assertEqual(replay.matching_calls, [
            (primitive_id(10, 0, 2), "passive_item_0"),
            (primitive_id(11, 0, 2), "passive_item_1"),
        ])
        for physical in (0, 1):
            left, top, right, bottom = _roi("grid_2x4", physical)
            expected = _FRAME_ARRAY[top:bottom, left:right].tobytes()
            self.assertEqual(
                replay.inputs[f"passive_item_{physical}"], expected)

    def test_missing_foreground_gray_dot_or_selection_contribution_rejects(self):
        cases = [
            ("only_shadow", "grid_2x4", (0, 1), 0, frozenset((primitive_id(10, 2, 2),)), 0),
            ("occupied", "grid_2x4", (0, 1), 0,
             frozenset((primitive_id(10, 0, 2), primitive_id(10, 2, 2))),
             0),
            ("gray_dot", "grid_2x4", (0, 1), 0,
             frozenset((primitive_id(40, 0, 2),)), 2),
            ("selection", "grid_2x4", (0, 1), 3,
             frozenset((primitive_id(41, 0, 2),)), 3),
        ]
        for name, layout, occupied, selected, keys, mask_slot in cases:
            for inside in (True, False):
                with self.subTest(name=name, inside=inside):
                    case = _prepare(layout, occupied, selected)
                    replay = case["replay"]
                    mask = _mask_at(layout, mask_slot, inside=inside)
                    if not inside:
                        mask[:] = False
                        mask[0, 0] = True
                    else:
                        mask[:] = False
                    replay.masks[keys] = mask
                    with self.assertRaises(ReplayError) as caught:
                        _label(case)
                    self.assertEqual(caught.exception.rule_id, "AL-HUD-05")

class _RejectionTests(unittest.TestCase):
    def assert_rejects(self, case, message=None):
        with self.assertRaises(ReplayError) as caught:
            _label(case)
        self.assertEqual(caught.exception.rule_id, "AL-HUD-05")
        if message is not None:
            self.assertRegex(caught.exception.detail, message)
        return caught.exception

    def test_character_and_icon_inventory_limits(self):
        for character in (None, False, 0, 20, 22, 21.0, "21"):
            with self.subTest(character=character):
                case = _prepare(character=character)
                self.assert_rejects(case, "character")
        case = _prepare()
        case["evidence"].observation["offline_candidates"]["hud"]["character"] = 0
        self.assert_rejects(case, "character")

        malformed = (
            {}, None, [], {"item-1": b"x"},
        )
        for icons in malformed:
            with self.subTest(icons=type(icons).__name__):
                self.assert_rejects(_prepare(icons=icons), "inventory")

        incomplete = dict(_ICONS)
        del incomplete["item-1"]
        self.assert_rejects(_prepare(icons=incomplete), "721")
        swapped = dict(_ICONS)
        swapped["item-3"], swapped["item-4"] = swapped["item-4"], swapped["item-3"]
        self.assert_rejects(_prepare(icons=swapped), "inventory")
        wrong_domain = dict(_ICONS)
        wrong_domain["item-43"] = wrong_domain.pop("item-732")
        self.assert_rejects(_prepare(icons=wrong_domain), "inventory")
        bad_key = dict(_ICONS)
        del bad_key["item-1"]
        bad_key["item-01"] = b"x"
        self.assert_rejects(_prepare(icons=bad_key), "canonical")
        out_of_range = dict(_ICONS)
        del out_of_range["item-1"]
        out_of_range["item-733"] = b"x"
        self.assert_rejects(_prepare(icons=out_of_range), "range")
        non_string = dict(_ICONS)
        non_string[7] = b"x"
        self.assert_rejects(_prepare(icons=non_string), "key")

    def test_grid_layout_selection_and_occupied_count_limits(self):
        case = _prepare()
        case["grid"]["visible_grid"] = "grid_2x5"
        self.assert_rejects(case, "layout")
        for occupied in ((), (0, 1, 2)):
            with self.subTest(occupied=occupied):
                self.assert_rejects(_prepare(occupied=occupied), "count")
        case = _prepare()
        case["grid"]["cells"] = case["grid"]["cells"][:-1]
        self.assert_rejects(case, "grid")
        case = _prepare()
        case["grid"]["selection"] = None
        self.assert_rejects(case, "selection")
        case = _prepare()
        cell, draw, first, _ = case["grid"]["selection"]
        case["grid"]["selection"] = (cell, draw, first, 4)
        self.assert_rejects(case, "selection")
        case = _prepare()
        cell, draw, first, _ = case["grid"]["selection"]
        case["grid"]["selection"] = (11, draw, first, 2)
        self.assert_rejects(case, "selection")
        case = _prepare()
        case["grid"]["selection"] = (0, 10, 0, 2)
        self.assert_rejects(case, "reuses")
        case = _prepare()
        case["grid"]["occupied"] = {0: 99}
        self.assert_rejects(case, "occupied")
        for mutate, message in (
            (lambda c: c["options"][10].update(keys=c["options"][10]["keys"][:-1]), "inventory"),
            (lambda c: c["options"].pop(10), "missing"),
            (lambda c: c["options"].__setitem__(99, deepcopy(c["options"][10])), "unexpected"),
            (lambda c: c["options"][10].update(slot=("passive_items", "passive_item_1")), "inconsistent"),
        ):
            case = _prepare(); mutate(case); self.assert_rejects(case, message)

    def test_passive_masks_must_report_exactly_one_selected_bool(self):
        from isaacvision.controlled.hud.passive_grid import passive_masks

        for mutate, message in (
            (lambda panel: panel.update(selection=None), "selection"),
            (lambda panel: panel["slots"][0].update(selected=False),
             "exactly one"),
            (lambda panel: (panel["slots"][0].update(selected=True),
                            panel["slots"][1].update(selected=True)),
             "exactly one"),
            (lambda panel: panel["slots"][0].update(selected=None),
             "inconsistent"),
        ):
            with self.subTest(message=message):
                case = _prepare("grid_2x4", (0, 1), 0)
                real = passive_masks(case["grid"], case["replay"],
                                     "test-frame", 21)

                def fake(grid, replay, uid, character, real=real, mutate=mutate):
                    panel = deepcopy(real)
                    mutate(panel)
                    return panel

                with patch.object(hud, "passive_masks", side_effect=fake), \
                        self.assertRaises(ReplayError) as caught:
                    _label(case)
                self.assertEqual(caught.exception.rule_id, "AL-HUD-05")
                self.assertRegex(caught.exception.detail, message)
    def test_replay_inventory_must_be_complete_and_addressable(self):
        key = primitive_id(10, 0, 2)
        cases = (
            ("missing", _prepare(drop=(key,))),
            ("inventory", _prepare(replacements=lambda inv: inv.__setitem__(key, inv[key][:-1]))),
            ("ambiguous", _prepare(replacements=lambda inv: inv.__setitem__(primitive_id(10, 2, 2), ("item-1",)))),
            ("empty", _prepare(replacements=lambda inv: inv.__setitem__(primitive_id(40, 0, 2), ("item-1",)))),
            ("selection", _prepare(replacements=lambda inv: inv.__setitem__(primitive_id(41, 0, 2), ("item-1",)))),
        )
        for message, case in cases:
            with self.assertRaisesRegex(ReplayError, message): _label(case)
        case = _prepare(); case["replay"].inventory += case["replay"].inventory[:1]
        with self.assertRaisesRegex(ReplayError, "repeated"): _label(case)
        case = _prepare(); case["replay"].inventory = ()
        with self.assertRaisesRegex(ReplayError, "empty"): _label(case)

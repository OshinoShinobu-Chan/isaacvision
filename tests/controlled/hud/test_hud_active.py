"""Unit counterexample checks for measured active-item HUD layouts."""

from __future__ import annotations

import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.hud import hud_active
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.replay.backend import primitive_id
from isaacvision.controlled.review import view_checks
from isaacvision.dataset.index import model_input_key
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH, hud_crop_index

_ACTIVE = "TG-2B-ACTIVE"
_POCKET = "TG-2C-POCKET"
_SCREEN = "TG-1-SCREEN"
_UID = "c:plan:episode:step"

def _checked(result):
    return {
        **asdict(result),
        "status": "checked",
        "replay_sha256": "f" * 64,
        "label_sha256": validate_labels(result, frozenset(result.leaves)),
    }

class _LabelTests(unittest.TestCase):
    def test_mixed_ticked_and_continuous_pocket_bars_use_separate_domains(self):
        for item, mode, ticks in ((58, "rooms", 3), (35, "rooms", 4), (136, "rooms", 3),
                                  (38, "rooms", None), (713, "timed", None)):
            with self.subTest(item=item):
                bar = {"charge": ticks or 1, "max_charge": ticks or 1, "overcharge": 0}
                label = hud_active._observed(_POCKET, {"pocket_slot_0": item}, {"pocket_slot_0": bar},
                                             {item: 300 if item == 713 else ticks or 1})
                hud_active.check_slot_labels(_POCKET, label)
                validate_labels(label, frozenset(label.leaves))
                slot = label.labels["hud"]["pocket"]["slots"][0]
                self.assertEqual(slot["item_id"], item)
                self.assertEqual(slot["charge_mode"], mode)
                self.assertEqual(slot["charge"], ticks)
                self.assertIs(slot["full"], True if ticks is None else None)
                self.assertEqual(slot["overcharge"], None if ticks is None else 0)
                self.assertEqual(len(label.leaves), 52)
                for field in ("charge", "overcharge", "full"):
                    leaf = label.leaves[f"/hud/pocket/slots/0/{field}"]
                    self.assertEqual(leaf.state, "NA" if slot[field] is None else "VALUE")
                slot["charge"] = 300 if item == 713 else 1
                with self.assertRaises(ReplayError):
                    hud_active.check_slot_labels(_POCKET, label)

    def test_mixed_icon_pair_bar_and_mode_must_agree(self):
        items = {"primary": 728, "secondary": 477}
        bars = {slot: {"charge": 0, "max_charge": maximum, "overcharge": 0}
                for slot, maximum in (("primary", 2), ("secondary", 6))}
        config = {728: 2, 477: 6, 78: 6}
        result = hud_active._observed(_ACTIVE, items, bars, config)
        hud_active.check_slot_labels(_ACTIVE, result)
        self.assertEqual([v["selected"] for v in result.labels["hud"]["active_items"]], [True, False])
        for wrong_items, wrong_bars, wrong_config in (
            ({"primary": 728}, bars, config),
            ({**items, "secondary": 78}, bars, config),
            (items, {"primary": bars["primary"]}, config),
            (items, {**bars, "primary": {**bars["primary"], "charge": False}}, config),
            (items, bars, {**config, 477: 4}),
        ):
            with self.assertRaises(ReplayError):
                hud_active._observed(_ACTIVE, wrong_items, wrong_bars, wrong_config)
        for charge, maximum, config in ((0, 1, 300), (1, 1, 1), (300, 300, 300)):
            with self.assertRaises(ReplayError):
                hud_active._observed(_POCKET, {"pocket_slot_0": 713},
                                     {"pocket_slot_0": {"charge": charge, "max_charge": maximum,
                                                        "overcharge": 0}}, {713: config})

    def test_complete_active_and_pocket_labels_have_sixteen_and_fifty_two_leaves(self):
        active = hud_active._labels(_ACTIVE)
        self.assertEqual(active.labels, {
            "hud": {"active_items": [
                {
                    "item_id": 33, "charge_mode": "rooms", "charge": 0,
                    "full": None, "overcharge": 0, "extra_hud": [],
                    "slot": "primary", "selected": True,
                },
                {
                    "item_id": 44, "charge_mode": "rooms", "charge": 0,
                    "full": None, "overcharge": 0, "extra_hud": [],
                    "slot": "secondary", "selected": False,
                },
            ]},
        })
        self.assertEqual(len(active.leaves), 16)
        expected_active = set()
        for index, slot in enumerate(("primary", "secondary")):
            base = f"/hud/active_items/{index}/"
            for name in ("item_id", "charge", "overcharge", "extra_hud", "slot"):
                pointer = base + name
                expected_active.add(pointer)
                self.assertEqual(active.leaves[pointer],
                                 LeafConclusion("VALUE", "AL-HUD-02"))
            for name in ("charge_mode", "selected"):
                pointer = base + name
                expected_active.add(pointer)
                self.assertEqual(active.leaves[pointer],
                                 LeafConclusion("VALUE", "AL-PRG-01"))
            pointer = base + "full"
            expected_active.add(pointer)
            self.assertEqual(active.leaves[pointer],
                             LeafConclusion("NA", "AL-HUD-02", "ticked_charge_bar"))
        self.assertEqual(set(active.leaves), expected_active)
        validate_labels(active, frozenset(active.leaves))

        pocket = hud_active._labels(_POCKET)
        self.assertEqual(len(pocket.leaves), 52)
        self.assertEqual(pocket.labels["hud"]["pocket"]["slots"][0], {
            "slot": 0, "present": True, "kind": "active_item",
            "item_id": 35, "card_id": None, "card_back": None,
            "rune_back": None, "pill": None, "charge_mode": "rooms",
            "charge": 4, "full": None, "overcharge": 0, "extra_hud": [],
        })
        base = "/hud/pocket/slots/0/"
        for name in ("slot", "present", "kind", "item_id", "charge",
                     "overcharge", "extra_hud"):
            self.assertEqual(pocket.leaves[base + name],
                             LeafConclusion("VALUE", "AL-HUD-03"))
        for name in ("card_id", "card_back", "rune_back", "pill"):
            self.assertEqual(
                pocket.leaves[base + name],
                LeafConclusion("NA", "AL-HUD-03",
                               "not_applicable_to_active_item"),
            )
        self.assertEqual(pocket.leaves[base + "charge_mode"],
                         LeafConclusion("VALUE", "AL-PRG-01"))
        self.assertEqual(pocket.leaves[base + "full"],
                         LeafConclusion("NA", "AL-HUD-03", "ticked_charge_bar"))
        self.assertNotIn("selected", pocket.labels["hud"]["pocket"]["slots"][0])
        self.assertNotIn(base + "selected", pocket.leaves)
        for index in (1, 2, 3):
            slot = pocket.labels["hud"]["pocket"]["slots"][index]
            self.assertIs(slot["present"], False)
            prefix = f"/hud/pocket/slots/{index}/"
            self.assertEqual(pocket.leaves[prefix + "slot"],
                             LeafConclusion("VALUE", "AL-HUD-03"))
            self.assertEqual(pocket.leaves[prefix + "charge_mode"],
                             LeafConclusion("NA", "AL-PRG-01", "empty_pocket_slot"))
            self.assertEqual(pocket.leaves[prefix + "item_id"],
                             LeafConclusion("NA", "AL-HUD-03", "empty_pocket_slot"))
        validate_labels(pocket, frozenset(pocket.leaves))

    def test_view_checks_emits_complete_a_references_for_active_and_pocket(self):
        rgb = bytes(FRAME_WIDTH * FRAME_HEIGHT * 3)
        screen = TaskLabels(
            {"screen": {"playable": True}},
            {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")},
        )
        active = hud_active._labels(_ACTIVE)
        pocket = hud_active._labels(_POCKET)
        views = view_checks.check_views(_UID, rgb, {
            _SCREEN: _checked(screen),
            _ACTIVE: _checked(active),
            _POCKET: _checked(pocket),
        })
        expected = []
        for region, slots in (
            ("active_items_top_left", ("active_primary", "active_secondary")),
            ("pocket", tuple(f"pocket_slot_{i}" for i in range(4))),
        ):
            for slot in slots:
                crop = hud_crop_index(_UID, region, slot)
                expected.append({
                    "view": "A",
                    "subject": crop["subject"],
                    "route": crop["route"],
                    "input": model_input_key(rgb, "A", crop["route"], crop),
                    "crop": crop,
                })
        self.assertEqual(views["entries"], expected)
        self.assertEqual([entry["route"] for entry in expected], [
            "hud_active_item_slot", "hud_active_item_slot",
            "hud_pocket_slot", "hud_pocket_slot", "hud_pocket_slot",
            "hud_pocket_slot",
        ])
        self.assertIs(views["three_views"], False)

    def test_check_slot_labels_rejects_forged_sibling_fields_and_extra_slots(self):
        active = hud_active._labels(_ACTIVE)
        pocket = hud_active._labels(_POCKET)
        hud_active.check_slot_labels(_ACTIVE, active)
        hud_active.check_slot_labels(_POCKET, pocket)

        forged = deepcopy(active)
        forged.labels["hud"]["active_items"][1]["item_id"] = 33
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            hud_active.check_slot_labels(_ACTIVE, forged)

        forged = deepcopy(active)
        forged.leaves["/hud/active_items/0/selected"] = LeafConclusion(
            "VALUE", "AL-HUD-02")
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            hud_active.check_slot_labels(_ACTIVE, forged)

        forged = deepcopy(active)
        forged.labels["hud"]["active_items"].append(
            {**forged.labels["hud"]["active_items"][1], "slot": "extra"})
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            hud_active.check_slot_labels(_ACTIVE, forged)

        forged = deepcopy(active)
        forged.labels["hud"]["active_items"].pop()
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            hud_active.check_slot_labels(_ACTIVE, forged)

        forged = deepcopy(pocket)
        forged.labels["hud"]["pocket"]["slots"][1]["present"] = True
        with self.assertRaisesRegex(ReplayError, "incomplete or unsupported checked pocket slots"):
            hud_active.check_slot_labels(_POCKET, forged)

        forged = deepcopy(pocket)
        forged.labels["hud"]["pocket"]["slots"].append(
            {**forged.labels["hud"]["pocket"]["slots"][3], "slot": 4})
        with self.assertRaisesRegex(ReplayError, "incomplete or unsupported checked pocket slots"):
            hud_active.check_slot_labels(_POCKET, forged)

class _ValidatorTests(unittest.TestCase):
    def test_validator_independently_remeasures_and_rejects_forged_results(self):
        fallback = Mock()
        fallback.new_labeler.return_value = lambda evidence, replay: TaskLabels(
            {"fallback": {"task": "unused"}}, {})
        signature = digest(canonical(["measured-signature"]))
        with (
            patch.object(hud_active, "replay_stream", return_value=b"trace"),
            patch.object(hud_active, "draw_signatures",
                         return_value=["measured-signature"]),
            patch.object(hud_active.screen, "ACTIVE_LAYOUT", signature),
        ):
            for task in (_ACTIVE, _POCKET):
                expected = hud_active._labels(task)
                rule = hud_active._rule(
                    task, fallback, None, None, None, None)
                replay = Mock()
                evidence = SimpleNamespace(snapshot={"draws": [{"triangles": 0}] * 36})
                measure = Mock(return_value=expected)
                with patch.object(hud_active, "_measure", measure):
                    result = rule.new_labeler()(evidence, replay)
                measure.assert_called_once()
                self.assertEqual(result.labels, expected.labels)
                self.assertEqual(result.leaves, expected.leaves)

                measure = Mock(side_effect=lambda *args, expected=expected: expected)
                with patch.object(hud_active, "_measure", measure):
                    required = rule.validator(evidence, replay, result)
                    self.assertEqual(required, frozenset(expected.leaves))
                    self.assertEqual(measure.call_count, 1)

                    forged = deepcopy(result)
                    if task == _ACTIVE:
                        forged.labels["hud"]["active_items"][1]["item_id"] = 33
                    else:
                        forged.labels["hud"]["pocket"]["slots"][1]["present"] = True
                    with self.assertRaisesRegex(
                            ReplayError, hud_active._RULES[task]):
                        rule.validator(evidence, replay, forged)
                    self.assertEqual(measure.call_count, 2)

                    measure.side_effect = ReplayError(
                        "AL-RPL-01", "lost restore")
                    with self.assertRaisesRegex(ReplayError, "lost restore"):
                        rule.validator(evidence, replay, result)

class _IconReplay:
    def __init__(self, inventory, last_mask, combined_mask, matches):
        self.inventory = inventory
        self.last_mask = last_mask
        self.combined_mask = combined_mask
        self.matches = list(matches)
        self.ablate_calls = []
        self.candidate_calls = []
        self.transformed = None

    def ablate_primitives(self, *keys):
        self.ablate_calls.append(keys)
        mask = self.last_mask if len(keys) == 1 else self.combined_mask
        return None, mask

    def matching_candidates(self, primitive, physical, transform):
        self.candidate_calls.append((primitive, physical))
        self.transformed = transform(bytes(FRAME_WIDTH * FRAME_HEIGHT * 3))
        return list(self.matches)

def _icon_fixture(slot, key):
    draw, count, region, physical = hud_active._LAYERS[slot]
    draws = [{"triangles": 0}] * (draw + 1)
    draws[draw]["triangles"] = count
    evidence = SimpleNamespace(
        row={"frame_uid": "test-frame"},
        snapshot={"draws": draws},
    )
    keys = frozenset({key})
    layers = {
        draw: {
            "slot": (region, physical),
            "draws": (draw,),
            "keys": keys,
        },
    }
    ids = tuple(primitive_id(draw, first, 2) for first in range(0, count, 2))
    primitives = [SimpleNamespace(id=ids[0], replacements=tuple(sorted(keys)))]
    primitives.extend(
        SimpleNamespace(id=primitive, replacements=()) for primitive in ids[1:])
    inventory = (SimpleNamespace(primitives=tuple(primitives)),)
    crop = hud_crop_index("test-frame", region, physical)
    left, top, _right, _bottom = crop["roi_px"]
    mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=bool)
    mask[top + 1, left + 1] = True
    replay = _IconReplay(inventory, mask.copy(), mask.copy(), [key])
    return SimpleNamespace(
        evidence=evidence, layers=layers, keys=keys, replay=replay,
        ids=ids, draw=draw, count=count, crop=crop,
    )

class _CheckIconTests(unittest.TestCase):
    def test_accepts_complete_foreground_and_returns_item_id(self):
        for slot, key, item, rule in (
            ("primary", "item-33", 33, "AL-HUD-02"),
            ("secondary", "item-44", 44, "AL-HUD-02"),
            ("pocket_slot_0", "item-35", 35, "AL-HUD-03"),
        ):
            with self.subTest(slot=slot):
                fixture = _icon_fixture(slot, key)
                self.assertEqual(
                    hud_active._check_icon(
                        fixture.evidence, fixture.replay, fixture.layers,
                        fixture.keys, slot, rule),
                    item,
                )
                self.assertEqual(fixture.replay.ablate_calls, [*((key,) for key in fixture.ids), fixture.ids])
                self.assertEqual(
                    fixture.replay.candidate_calls,
                    [(fixture.ids[0], hud_active._LAYERS[slot][3])],
                )
                left, top, right, bottom = fixture.crop["roi_px"]
                self.assertEqual(
                    len(fixture.replay.transformed),
                    (right - left) * (bottom - top) * 3,
                )

    def test_rejects_missing_ambiguous_or_out_of_domain_candidates(self):
        for matches, label in (
            ([], "missing"),
            (["item-33", "item-99"], "multiple"),
            (["item-99"], "outside keys"),
        ):
            with self.subTest(label=label):
                fixture = _icon_fixture("primary", "item-33")
                fixture.replay.matches = matches
                with self.assertRaisesRegex(
                        ReplayError, "ambiguous active icon on the actual input"):
                    hud_active._check_icon(
                        fixture.evidence, fixture.replay, fixture.layers,
                        fixture.keys, "primary", "AL-HUD-02")

        fixture = _icon_fixture("primary", "item-33")
        fixture.replay.inventory[0].primitives[0].replacements = ()
        with self.assertRaisesRegex(
                ReplayError, "ambiguous active replacement address"):
            hud_active._check_icon(
                fixture.evidence, fixture.replay, fixture.layers,
                fixture.keys, "primary", "AL-HUD-02")

        fixture = _icon_fixture("primary", "item-33")
        fixture.replay.inventory[0].primitives[1].replacements = ("item-44",)
        with self.assertRaisesRegex(
                ReplayError, "ambiguous active replacement address"):
            hud_active._check_icon(
                fixture.evidence, fixture.replay, fixture.layers,
                fixture.keys, "primary", "AL-HUD-02")
    def test_rejects_wrong_slot_or_incomplete_icon_stack_metadata(self):
        for label, mutate in (
            ("missing layer", lambda f: f.layers.pop(f.draw)),
            ("displaced slot", lambda f: f.layers[f.draw].update(
                slot=("active_items_top_left", "active_secondary"))),
            ("wrong draws", lambda f: f.layers[f.draw].update(draws=(f.draw + 1,))),
            ("extra layer key", lambda f: f.layers[f.draw].update(
                keys=frozenset({"item-33", "item-44"}))),
            ("wrong triangle count", lambda f: f.evidence.snapshot["draws"][f.draw].update(
                triangles=6)),
        ):
            f = _icon_fixture("primary", "item-33"); mutate(f)
            with self.subTest(label=label), self.assertRaisesRegex(
                    ReplayError, "incomplete or displaced active icon stack"):
                hud_active._check_icon(f.evidence, f.replay, f.layers,
                                       f.keys, "primary", "AL-HUD-02")
    def test_rejects_missing_foreground_or_combined_crop_contribution(self):
        for target in ("last empty", "last outside", "combined empty",
                       "combined outside"):
            with self.subTest(target=target):
                fixture = _icon_fixture("primary", "item-33")
                outside = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=bool)
                outside[0, 0] = True
                if target == "last empty":
                    fixture.replay.last_mask = np.zeros_like(outside)
                elif target == "last outside":
                    fixture.replay.last_mask = outside
                elif target == "combined empty":
                    fixture.replay.combined_mask = np.zeros_like(outside)
                else:
                    fixture.replay.combined_mask = outside
                with self.assertRaisesRegex(
                        ReplayError,
                        "incomplete active foreground or combined crop contribution"):
                    hud_active._check_icon(
                        fixture.evidence, fixture.replay, fixture.layers,
                        fixture.keys, "primary", "AL-HUD-02")

class _StaticChargeTests(unittest.TestCase):
    def _write(self, game, text, *, dlc3=True):
        path = game / ("resources-dlc3" if dlc3 else "resources") / "items.xml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_reads_dlc3_normal_charge_types_and_ignores_base_items(self):
        with tempfile.TemporaryDirectory() as directory:
            game = Path(directory)
            self._write(
                game,
                '<items><active id="33" maxcharges="9"/>'
                '<active id="44" maxcharges="9"/>'
                '<active id="35" maxcharges="9"/></items>',
                dlc3=False,
            )
            self._write(
                game,
                '<items>'
                '<active id="33" maxcharges="4" chargetype="normal"/>'
                '<active id="44" maxcharges="2"/>'
                '<active id="35" maxcharges="4" chargetype="normal"/>'
                '<active id="1" maxcharges="99" chargetype="rooms"/>'
                '<passive id="33" maxcharges="99"/>'
                '</items>',
            )
            self.assertEqual(hud_active._static_charges(game),
                             {33: 4, 44: 2, 35: 4})
        with tempfile.TemporaryDirectory() as directory:
            self._write(Path(directory), '<items><active id="33" maxcharges="4"/>'
                        '<active id="44" maxcharges="2"/><active id="35" maxcharges="4"/></items>', dlc3=False)
            with self.assertRaises(FileNotFoundError): hud_active._static_charges(Path(directory))

    def test_non_normal_charge_type_duplicate_or_incomplete_entries_reject(self):
        cases = {
            "non-normal": (
                ('<items><active id="33" maxcharges="4" chargetype="rooms"/>'
                 '<active id="44" maxcharges="2"/>'
                 '<active id="35" maxcharges="4"/></items>'),
                "unsupported active charge configuration",
            ),
            "duplicate": (
                ('<items><active id="33" maxcharges="4"/><active id="33" '
                 'maxcharges="4"/><active id="44" maxcharges="2"/>'
                 '<active id="35" maxcharges="4"/></items>'),
                "unsupported active charge configuration",
            ),
            "missing": (
                ('<items><active id="33" maxcharges="4"/>'
                 '<active id="44" maxcharges="2"/></items>'),
                "changed or incomplete active charge configuration",
            ),
            "changed": (('<items><active id="33" maxcharges="3"/><active id="44" '
                         'maxcharges="2"/><active id="35" maxcharges="4"/></items>'),
                        "changed or incomplete active charge configuration"),
        }
        for name, (text, message) in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                game = Path(directory)
                self._write(game, text)
                with self.assertRaisesRegex(ValueError, message):
                    hud_active._static_charges(game)

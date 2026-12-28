"""Four-slot labels must follow visible crops, including shared card backs."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.hud import hud_pocket as hud
from isaacvision.controlled.review import view_checks
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)
from isaacvision.dataset.views import hud_crop_index

_UID = "c:plan:episode:step"


def _checked(result):
    return {**asdict(result), "status": "checked", "replay_sha256": "f" * 64,
            "label_sha256": validate_labels(result, frozenset(result.leaves))}


def _views(result):
    screen = TaskLabels({"screen": {"playable": True}},
                        {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")})
    return view_checks.check_views(_UID, bytes(480 * 854 * 3),
                                   {"TG-1-SCREEN": _checked(screen), hud._TASK: _checked(result)})


class _SlotTests(TestCase):
    def test_all_verified_card_pill_and_empty_appearances_have_four_crops(self):
        pairs = [(None, None), (hud._EMPRESS, hud._MAGIC),
                 *((a, b) for a in hud._BLUE for b in hud._GOLD)]
        for pair in pairs:
            result = hud._labels(*pair)
            views = _views(result)
            self.assertEqual([e["crop"] for e in views["entries"]],
                             [hud_crop_index(_UID, "pocket", f"pocket_slot_{n}") for n in range(4)])
            self.assertIs(views["three_views"], False)
            slots = result.labels["hud"]["pocket"]["slots"]
            self.assertEqual([s["slot"] for s in slots], list(range(4)))
            self.assertEqual([s["present"] for s in slots], [pair[0] is not None]*2 + [False]*2)
            if pair[0] in hud._BLUE:
                self.assertEqual(len(result.leaves), 54)
                self.assertEqual(slots[0]["pill"], {"color_id": 1, "giant": hud._BLUE[pair[0]]})
                self.assertEqual(slots[1]["pill"], {"color_id": 14, "giant": hud._GOLD[pair[1]]})
            else:
                self.assertEqual(len(result.leaves), 52)
        with self.assertRaisesRegex(ReplayError, "unverified pocket appearance"):
            hud._labels(hud._EMPRESS, next(iter(hud._GOLD)))

    def test_hidden_rear_id_or_unknown_leaf_never_becomes_a_crop(self):
        for kind in ("id", "unknown", "misplaced", "missing"):
            result = hud._labels(hud._EMPRESS, hud._MAGIC)
            slots = result.labels["hud"]["pocket"]["slots"]
            self.assertEqual(slots[0]["card_id"], 4)
            self.assertEqual(slots[1]["card_back"], "magic_card")
            self.assertIsNone(slots[1]["card_id"])
            pointer = "/hud/pocket/slots/1/card_id"
            self.assertEqual(result.leaves[pointer].state, "NA")
            if kind == "id":
                slots[1]["card_id"] = 42
                result.leaves[pointer] = LeafConclusion("VALUE", hud._RULE)
            elif kind == "unknown":
                result.leaves[pointer] = LeafConclusion("UNK", hud._RULE, "ambiguous")
            elif kind == "misplaced":
                slots[0]["slot"] = False
            else:
                slots.pop()
                result = TaskLabels(result.labels, {k: v for k, v in result.leaves.items() if "/3/" not in k})
            with self.subTest(kind=kind), self.assertRaisesRegex(ReplayError, "AL-HUD-03"):
                _views(result)

    def test_validator_remeasures_presentation_and_rejects_changed_labels(self):
        for name in ("pocket_sheets", "replay_stream"):
            self.enterContext(patch.object(hud, name))
        self.enterContext(patch.object(hud.hud_empty, "check_context"))
        self.enterContext(patch.object(hud, "inspect_pocket", return_value={
            "status": "candidate", "reason": "fixture", "tiles": [{}]}))
        measure = self.enterContext(patch.object(hud, "_measure"))
        measure.side_effect = lambda *_: hud._labels(hud._EMPRESS, hud._MAGIC)
        rule = hud.pocket_rule(Path("."), ({}, {}), {})
        e, r = SimpleNamespace(snapshot={"draws": []}), Mock()
        result = rule.new_labeler()(e, r)
        self.assertEqual(rule.validator(e, r, result), frozenset(result.leaves))
        forged = deepcopy(result)
        forged.labels["hud"]["pocket"]["slots"][0]["card_id"] = 42
        with self.assertRaisesRegex(ReplayError, "AL-HUD-03"):
            rule.validator(e, r, forged)
        self.assertEqual(measure.call_count, 3)
        measure.side_effect = ReplayError("AL-RPL-01", "lost restore")
        with self.assertRaisesRegex(ReplayError, "lost restore"):
            rule.validator(e, r, result)

    def test_soul_stone_front_and_shared_playing_card_back_are_verified_together(self):
        result = hud._labels(hud._SOUL_STONE, hud._PLAYING_CARD)
        slots = result.labels["hud"]["pocket"]["slots"]
        self.assertEqual(len(result.leaves), 52)
        self.assertEqual(slots[0], {
            "slot": 0, "present": True, "kind": "soul_stone", "item_id": None,
            "card_id": 85, "card_back": None, "rune_back": None, "pill": None,
            "charge_mode": None, "charge": None, "full": None,
            "overcharge": None, "extra_hud": None,
        })
        self.assertEqual(slots[1], {
            "slot": 1, "present": True, "kind": "card", "item_id": None,
            "card_id": None, "card_back": "playing_card", "rune_back": None,
            "pill": None, "charge_mode": None, "charge": None, "full": None,
            "overcharge": None, "extra_hud": None,
        })
        self.assertEqual([slot["present"] for slot in slots], [True, True, False, False])
        self.assertEqual(result.leaves["/hud/pocket/slots/0/card_id"],
                         LeafConclusion("VALUE", hud._RULE))
        self.assertEqual(result.leaves["/hud/pocket/slots/0/kind"],
                         LeafConclusion("VALUE", hud._RULE))
        self.assertEqual(result.leaves["/hud/pocket/slots/1/card_back"],
                         LeafConclusion("VALUE", hud._RULE))
        self.assertEqual(result.leaves["/hud/pocket/slots/1/card_id"],
                         LeafConclusion("NA", hud._RULE, "rear_card_uses_back_category"))
        self.assertEqual(result.leaves["/hud/pocket/slots/0/card_back"],
                         LeafConclusion("NA", hud._RULE, "not_applicable_to_soul_stone"))
        hud.check_pocket_labels(result)
        validate_labels(result, frozenset(result.leaves))
        views = _views(result)
        self.assertEqual([e["crop"] for e in views["entries"]],
                         [hud_crop_index(_UID, "pocket", f"pocket_slot_{n}") for n in range(4)])
        for front, back in (
            (hud._SOUL_STONE, hud._MAGIC),
            (hud._EMPRESS, hud._PLAYING_CARD),
            (hud._SOUL_STONE, next(iter(hud._GOLD))),
            (next(iter(hud._BLUE)), hud._PLAYING_CARD),
        ):
            with self.subTest(front=front, back=back), self.assertRaisesRegex(
                    ReplayError, "unverified pocket appearance"):
                hud._labels(front, back)
        for forged in (
            {**deepcopy(slots[0]), "card_id": 84},
            {**deepcopy(slots[1]), "card_back": "magic_card"},
            {**deepcopy(slots[1]), "card_id": 26},
            {**deepcopy(slots[0]), "kind": "card"},
        ):
            bad = deepcopy(result)
            bad.labels["hud"]["pocket"]["slots"][0 if forged["slot"] == 0 else 1] = forged
            with self.subTest(forged=forged["slot"]), self.assertRaisesRegex(
                    ReplayError, "incomplete or unsupported checked pocket slots"):
                hud.check_pocket_labels(bad)

    def test_mixed_size_batch_requires_declared_pair_and_unique_full_crop_match(self):
        choices = {f"pocket-{i}": [i, 0, i+32, 32] for i in range(62)}
        tile = {"draw": 28, "first": 2, "slot": "pocket_slot_0", "sheet": hud._SMALL,
                "crop": [0, 0, 32, 32]}
        primitive = SimpleNamespace(id="d28-t2-n2", replacements=tuple(choices))
        replay = Mock(inventory=[SimpleNamespace(primitives=[primitive])])
        self.enterContext(patch.object(hud, "pocket_choices", return_value=choices))
        replay.matching_candidates.return_value = ("pocket-0",)
        self.assertEqual(hud.compare_tile(tile, replay, _UID, {})["tested"], 62)
        key, slot, transform = replay.matching_candidates.call_args.args
        self.assertEqual((key, slot), ("d28-t2-n2", "pocket_slot_0"))
        rgb = np.zeros((480, 854, 3), np.uint8)
        rgb[450, 763] = (8, 9, 10)  # Inside the real input, left of the sprite.
        self.assertEqual(transform(rgb.tobytes()), rgb[406:474, 758:826].tobytes())
        for matches in ((), ("pocket-0", "pocket-1"), ("pocket-1",), ("pocket-62",)):
            replay.matching_candidates.return_value = matches
            with self.assertRaisesRegex(ReplayError, "collision or mismatch"):
                hud.compare_tile(tile, replay, _UID, {})
        primitive.replacements = tuple(choices)[:-1]
        with self.assertRaisesRegex(ReplayError, "incomplete"):
            hud.compare_tile(tile, replay, _UID, {})


class _MixedPocketTests(TestCase):
    def _fixture(self):
        draws = [{"triangles": 0}] * 42
        draws[39] = {"triangles": 4}
        evidence = SimpleNamespace(
            snapshot={"draws": draws}, row={"frame_uid": _UID})
        sheets = {
            sheet: np.zeros((192, 512, 4), np.uint8)
            for sheet in (hud._SMALL, hud._FRONTS)
        }
        for sheet in sheets.values():
            sheet[:, :, 3] = 255
        tiles = [
            {"draw": 39, "first": 0, "slot": "pocket_slot_1", "sheet": hud._SMALL,
             "crop": list(hud._PLAYING_CARD), "box_px": [790, 396, 822, 428]},
            {"draw": 39, "first": 2, "slot": "pocket_slot_0", "sheet": hud._SMALL,
             "crop": list(hud._SOUL_STONE), "box_px": [766, 412, 830, 476]},
        ]

        class Replay:
            model_rgb = bytes(480 * 854 * 3)

            def ablate_primitives(self, key):
                mask = np.zeros((480, 854), dtype=bool)
                if key == "d39-t0-n2":
                    mask[400, 800] = True
                elif key == "d39-t2-n2":
                    mask[420, 784] = True
                else:
                    raise AssertionError(key)
                return None, mask

        return evidence, Replay(), tiles, sheets

    def test_mixed_layout_uses_gate_ablation_and_both_62_candidate_crops(self):
        evidence, replay, tiles, sheets = self._fixture()
        with (
            patch.object(hud, "draw_signatures", return_value=["mixed-soul-stone"]),
            patch.object(hud.screen, "mixed_hud",
                         return_value=SimpleNamespace(
                             active={"primary": 35, "secondary": 33})),
            patch.object(hud, "different_size") as different,
            patch.object(hud, "compare_tile",
                         side_effect=lambda tile, *_: {
                             "tested": 62, "matches": ["match"], "crop": tile["crop"]}
                         ) as compare,
        ):
            result = hud._measure(evidence, replay, b"trace", tiles, ({}, {}), sheets, {})
        self.assertEqual(different.call_count, 1)
        self.assertIs(different.call_args.args[1], hud._SMALL)
        self.assertEqual(compare.call_count, 2)
        self.assertEqual([call.args[0] is tile for call, tile in zip(
            compare.call_args_list, tiles, strict=True)], [True, True])
        self.assertEqual(result.labels["hud"]["pocket"]["slots"][0]["kind"], "soul_stone")
        self.assertEqual(result.labels["hud"]["pocket"]["slots"][0]["card_id"], 85)
        self.assertEqual(result.labels["hud"]["pocket"]["slots"][1]["card_back"], "playing_card")

    def test_mixed_layout_rejects_missing_gate_wrong_draw_count_or_displaced_tiles(self):
        evidence, replay, tiles, sheets = self._fixture()
        active = {"primary": 35, "secondary": 33}
        for mixed, draws, selected_tiles, detail in (
            (None, 42, tiles, "unverified pocket HUD composition"),
            (SimpleNamespace(active={**active, "pocket_slot_0": 36}), 42, tiles,
             "unverified pocket HUD composition"),
            (SimpleNamespace(active=active), 41, tiles,
             "unverified pocket HUD composition"),
            (SimpleNamespace(active=active), 42, [tiles[1], tiles[0]],
             "incomplete or displaced pocket stack"),
            (SimpleNamespace(active=active), 42,
             [{**tiles[0], "draw": 40}, tiles[1]],
             "incomplete or displaced pocket stack"),
        ):
            current = SimpleNamespace(
                snapshot={"draws": evidence.snapshot["draws"][:draws]},
                row=evidence.row)
            with (
                self.subTest(draws=draws, tiles=selected_tiles[0]["draw"]),
                patch.object(hud, "draw_signatures", return_value=["mixed-soul-stone"]),
                patch.object(hud.screen, "mixed_hud", return_value=mixed),
                self.assertRaisesRegex(ReplayError, detail),
            ):
                hud._measure(current, replay, b"trace", selected_tiles,
                             ({}, {}), sheets, {})

"""Reject partial or ambiguous character-25 resource proofs and crops."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.hud import hud_resources
from isaacvision.controlled.hud import hud_spells as spells
from isaacvision.dataset.replay import LeafConclusion, ReplayError

_ORDER = ("bomb", "black", "fart", "stinky", "stinky", "burning")
_EXPECTED = [{"spell": name, "slot": i, "selected": i == 0, "active": False}
             for i, name in enumerate(_ORDER)]

def _proof():
    counters = {"status": "candidate", "direct_bound": True,
                "rows": [{"field": name, "draw": 20 + 2 * i, "value": 0}
                         for i, name in enumerate(("coins", "character_specific.poop_mana", "keys"))]}
    icons = {"status": "candidate",
             "tiles": [{"row": name, "draw": 19 + 2 * i, "frame": frame}
                       for i, (name, frame) in enumerate((("coins", 0), ("poop_mana", 16), ("keys", 1)))],
             "values": {"golden_bomb": None, "giga_bomb": None, "golden_key": False}}
    tiles = [{"slot": i, "frame": frame, "layer": "front", "bright": False,
              "tested": 16, "matches": [f"spell-{frame}"], "draw": 27}
              for i, frame in enumerate((10, 6, 9, 5, 5, 3))]
    tiles.insert(1, {"slot": 0, "frame": 0, "layer": "bracket", "bright": False, "draw": 27})
    return counters, icons, {"status": "candidate", "tiles": tiles[::-1]}

class _Spells(TestCase):
    def test_mana_lights_exactly_the_visible_prefix_and_bracket(self):
        for mana in range(10):
            counts, icons, proof = _proof()
            counts["rows"][1]["value"] = mana
            for tile in proof["tiles"]:
                tile["bright"] = tile["slot"] < mana
            with self.subTest(mana=mana):
                parent = spells.spell_resources(counts, icons, proof)
                special = parent.labels["hud"]["resources"]["character_specific"]
                self.assertEqual(special["poop_mana"], mana)
                self.assertEqual(special["poop_spell_slots"],
                                 [slot | {"active": i < mana} for i, slot in enumerate(_EXPECTED)])
                self.assertEqual(len(spells.spell_crops("u", parent)), 6)
                special["poop_spell_slots"][-1]["active"] = not (mana > 5)
                with self.assertRaises(ReplayError):
                    spells.spell_crops("u", parent)
                proof["tiles"][-2]["bright"] = not mana
                with self.assertRaises(ReplayError):
                    spells.spell_resources(counts, icons, proof)

    def test_bright_overlap_distinguishes_occlusion_from_same_colour(self):
        # Blue followed by blue: the earlier layer is hidden, and removing the
        # later one cannot change the RGB at an identical, underlying texel.
        sheet = np.zeros((1, 3, 4), np.uint8)
        sheet[0] = [[0, 0, 220, 255], [0, 0, 220, 255], [255, 0, 0, 255]]
        tiles = [{"bright": True, "box_px": [2 * i, 0, 2 * i + 4, 2],
                  "crop": [i, 0, i + 2, 1]} for i in range(2)]
        bg = np.zeros((480, 854, 3), np.uint8)
        rgb = bg.copy()
        rgb[:2, :4, 2] = 220
        rgb[:2, 4:6, 0] = 255
        changed, delta = spells._supports(tiles, sheet, bg.tobytes(), rgb.tobytes())
        self.assertEqual(changed.tolist(), [[True, True, False, False]] * 2)
        self.assertEqual(delta.tolist(), [[False, False, True, True]] * 2)
        sheet[0, 1] = [0, 0, 110, 128]
        with self.assertRaises(ReplayError):
            spells._supports(tiles, sheet, bg.tobytes(), rgb.tobytes())
        rgb[:2, 2:4, 2] = 165
        masks = spells._supports(tiles, sheet, bg.tobytes(), rgb.tobytes())
        self.assertTrue(all(mask.all() for mask in masks))
        rgb[1, 3, 2] -= 1
        with self.assertRaisesRegex(ReplayError, "tint"):
            spells._supports(tiles, sheet, bg.tobytes(), rgb.tobytes())

    def test_shifted_draw_block_and_different_queue_require_verified_fronts(self):
        counts, icons, proof = _proof()
        for tile in proof["tiles"] + icons["tiles"] + counts["rows"]:
            tile["draw"] -= 2
        proof["tiles"][-1].update(frame=2, matches=["spell-2"])
        parent = spells.spell_resources(counts, icons, proof)
        slots = parent.labels["hud"]["resources"]["character_specific"]["poop_spell_slots"]
        self.assertEqual(slots[0]["spell"], "corny")
        self.assertEqual(len(spells.spell_crops("u", parent)), 6)
        for change in ({"matches": ["spell-1"]}, {"tested": 15}, {"draw": 27}):
            altered = deepcopy(proof)
            altered["tiles"][-1].update(change)
            with self.assertRaises(ReplayError):
                spells.spell_resources(counts, icons, altered)

    def test_complete_branch_and_six_physical_inputs(self):
        parent = spells.spell_resources(*_proof())
        fields = parent.labels["hud"]["resources"]
        self.assertEqual(fields["character_specific"],
                         {"kind": "poop", "poop_mana": 0, "poop_spell_slots": _EXPECTED})
        self.assertEqual(len(parent.leaves), 33)
        for field in ("bombs", "golden_bomb", "giga_bomb"):
            self.assertIsNone(fields[field])
            leaf = parent.leaves["/hud/resources/" + field]
            self.assertEqual(leaf.state, "NA")
            self.assertEqual(leaf.rule_id, "AL-HUD-08" if field == "bombs" else "AL-HUD-05")
        crops = spells.spell_crops("u", parent)
        self.assertEqual([c["selectors"]["display_slot"] for c in crops], list(range(6)))
        self.assertTrue(all(c["route"] == "hud_poop_spell_slot" for c in crops))

    def test_atlas_match_with_unproven_name_cannot_label_a_resource_row(self):
        for frame in (7, 8, 11):
            counts, icons, proof = _proof()
            proof["tiles"][-1].update(frame=frame, matches=[f"spell-{frame}"])
            with self.subTest(frame=frame), self.assertRaisesRegex(ReplayError, "unverified spell"):
                spells.spell_resources(counts, icons, proof)

    def test_missing_candidates_conflicting_counter_or_changed_stack(self):
        for what in ("unbound", "row", "bomb", "frame", "missing", "extra", "order", "bright",
                     "bracket", "replaced", "unknown", "mixed"):
            counts, icons, proof = _proof()
            tiles = proof["tiles"]
            if what == "unbound":
                counts["direct_bound"] = False
            elif what == "row":
                counts["rows"][1]["value"] = 1
            elif what == "bomb":
                icons["values"]["giga_bomb"] = False
            elif what == "frame":
                icons["tiles"][2]["frame"] = True
            elif what == "missing":
                tiles.pop()
            elif what == "extra":
                tiles.append(tiles[0])
            elif what == "order":
                tiles.reverse()
            elif what == "bright":
                tiles[-1]["bright"] = True
            elif what == "bracket":
                tiles[-2]["slot"] = 1
            elif what == "replaced":
                tiles[1]["frame"] = 3
            elif what == "unknown":
                tiles[1]["frame"] = 16
            else:
                proof["status"] = "unresolved"
            with self.subTest(what=what), self.assertRaises(ReplayError):
                spells.spell_resources(counts, icons, proof)

    def test_parent_forgery_rejects_all_six_crops(self):
        for what in ("missing", "misplaced", "spell", "bright", "extra", "leaf", "bomb"):
            parent = spells.spell_resources(*_proof())
            fields = parent.labels["hud"]["resources"]
            slots = fields["character_specific"]["poop_spell_slots"]
            if what == "missing":
                slots.pop()
            elif what == "misplaced":
                slots[0]["slot"] = False
            elif what == "spell":
                slots[2]["spell"] = "unknown"
            elif what == "bright":
                slots[2]["active"] = True
            elif what == "extra":
                parent.labels["hud"]["passive_items"] = {"slots": []}
            elif what == "leaf":
                parent.leaves["/hud/resources/coins"] = LeafConclusion("VALUE", "AL-HUD-05")
            else:
                fields["bombs"] = 0
            with self.subTest(what=what), self.assertRaises(ReplayError):
                spells.spell_crops("u", parent)

    def test_independent_slot_comparison_and_ablation(self):
        tile = {"slot": 1, "layer": "front", "draw": 27, "first": 8, "frame": 6,
                "box_px": [140, 90, 172, 122], "crop": [0, 0, 16, 16], "bright": False}
        sheet = np.full((16, 16, 4), 255, np.uint8)
        key = "d27-t8-n2"
        mask = np.zeros((480, 854), bool)
        mask[90:122, 140:172] = True
        replay = Mock(model_rgb=bytes(854 * 480 * 3))
        replay.ablate_primitives.return_value = mask, mask
        replay.matching_candidates.return_value = ("spell-6",)
        inventory = {key: tuple(spells._CHOICES)}
        support = np.ones((32, 32), bool)
        measured = spells._layer(tile, "u", replay, inventory, support)
        self.assertEqual(measured["tested"], 16)
        primitive, slot, crop = replay.matching_candidates.call_args.args
        self.assertEqual((primitive, slot), (key, "poop_spell_slot_1"))
        self.assertEqual(len(crop(replay.model_rgb)), 32 * 32 * 3)
        for matches in (("spell-1",), ("spell-6", "spell-7"), ()):
            replay.matching_candidates.return_value = matches
            with self.assertRaisesRegex(ReplayError, "collision"):
                spells._layer(tile, "u", replay, inventory, support)
        with self.assertRaisesRegex(ReplayError, "inventory"):
            spells._layer(tile, "u", replay, {key: inventory[key][:-1]}, support)
        with self.assertRaisesRegex(ReplayError, "tint"):
            spells._supports([dict(tile, bright=True)], sheet, replay.model_rgb, replay.model_rgb)
        mask[90, 140] = False
        with self.assertRaisesRegex(ReplayError, "occluded"):
            spells._layer(tile, "u", replay, inventory, support)

    def test_validator_remeasures_and_rejects_altered_or_unbound_labels(self):
        counts, icons, stack = _proof()
        for name in ("upload_index", "load_digits", "counter_index", "resource_index",
                     "replay_stream", "inspect_digits"):
            self.enterContext(patch.object(hud_resources, name))
        self.enterContext(patch.object(hud_resources, "counter_evidence", return_value=counts))
        self.enterContext(patch.object(hud_resources, "icon_evidence", return_value=icons))
        measure = self.enterContext(patch.object(hud_resources, "spell_evidence", return_value=stack))
        rule = hud_resources.resource_rule(Path("."), {}, spells=({}, {}))
        e = SimpleNamespace(observation={"external_values": {"player_character_id": 25},
                                         "offline_candidates": {}})
        replay = Mock()
        result = rule.new_labeler()(e, replay)
        self.assertEqual(rule.validator(e, replay, result), frozenset(result.leaves))
        forged = deepcopy(result)
        forged.labels["hud"]["resources"]["bombs"] = 0
        with self.assertRaisesRegex(ReplayError, "AL-HUD-05"):
            rule.validator(e, replay, forged)
        self.assertEqual(measure.call_count, 3)
        measure.side_effect = ReplayError("AL-RPL-02", "lost primitive")
        with self.assertRaisesRegex(ReplayError, "lost primitive"):
            rule.validator(e, replay, result)

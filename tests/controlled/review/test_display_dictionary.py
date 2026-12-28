"""The display dictionary must retain aliases on every measured projection."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from isaacvision.controlled import io
from isaacvision.controlled.__main__ import main
from isaacvision.controlled.review import display_dictionary as dictionary
from isaacvision.dataset.replay import ReplayError


class _DisplayDictionaryTests(unittest.TestCase):
    def test_group_exclusions_require_both_actual_inputs_and_upload_provenance(self):
        a, b, c = (n * 64 for n in "abc")
        inputs = {34: a, 59: a, 319: b, 392: c}
        shared = {319: ["gfx/familiar/other.png", "gfx/items/collectibles/icon.png"]}
        self.assertEqual(dictionary._collisions(inputs, shared), {
            "distinct": 3, "ambiguous": {a: [34, 59]}, "excluded": [34, 59, 319]})
        # Different keys on a second projection cannot resolve the first
        # projection's ambiguity, and an upload shared with a familiar is
        # still excluded when its input happens to be unique.
        more = dictionary._collisions({**inputs, 59: c, 392: b}, shared)
        self.assertEqual(more["ambiguous"], {b: [319, 392]})
        self.assertEqual(more["excluded"], [319, 392])

    def test_invalid_indices_and_output_locations_cannot_start_a_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, run, game = [root / folder for folder in ("plan", "run", "game")]
            for folder in (plan, run, game):
                folder.mkdir()
            occupied = root / "occupied"
            occupied.write_bytes(b"keep")
            for number, path in ((-1, root / "new"), (True, root / "new"), (0, occupied),
                                 (0, plan / "out"), (0, run / "out"), (0, game / "out")):
                with (self.subTest(path=path, number=number), patch.object(dictionary, "audit_presentations") as restore,
                      self.assertRaises(ValueError)):
                    dictionary.build_dictionary(plan, run, game, Path("wine"), path, number=number)
                restore.assert_not_called()
            self.assertEqual(occupied.read_bytes(), b"keep")
            self.assertFalse((root / "new").exists())

    def test_missing_group_or_inexact_candidate_pool_is_rejected_before_rendering(self):
        for choices in ((), ("item-2",), ("item-2", "item-1"), ("item-1", "item-2", "item-2")):
            with self.subTest(choices=choices):
                primitive = SimpleNamespace(id="d14-t0-n2", replacements=choices)
                group = SimpleNamespace(id="entity-2", primitives=(primitive,))
                replay = SimpleNamespace(inventory=(group,))
                with self.assertRaisesRegex(ReplayError, "AL-ENU-01"):
                    dictionary._addresses(replay, ("item-1", "item-2"))

    def test_joint_boxes_must_use_the_exact_ordered_separated_layout(self):
        keys = ("item-1", "item-2")

        def group(source, draw, replacements=keys):
            return SimpleNamespace(id=f"entity-{source}", primitives=(
                SimpleNamespace(id=f"d{draw-1}-t0-n2", replacements=()),
                SimpleNamespace(id=f"d{draw-1}-t2-n2", replacements=()),
                SimpleNamespace(id=f"d{draw}-t0-n2", replacements=replacements)))

        pair = (group(2, 14), group(3, 12))
        triple = (group(2, 15), group(3, 13), group(4, 11))
        for groups in pair, triple:
            replay = SimpleNamespace(inventory=groups)
            parts = dictionary._addresses(replay, keys, len(groups))
            self.assertEqual(parts, [tuple(p.id for p in g.primitives) for g in groups])
        for count, groups in ((3, pair), (2, triple), (2, (group(2, 12), group(3, 14))),
                              (3, triple[:2]), (3, (*triple[:2], group(4, 11, keys[:1]))),
                              (3, (*triple, triple[0])), (1, pair), (0, ()), (4, triple)):
            with self.subTest(count=count, groups=groups), self.assertRaisesRegex(ReplayError, "AL-ENU-01"):
                dictionary._addresses(SimpleNamespace(inventory=groups), keys, count)

    def test_cli_uses_explicit_zero_based_frame_and_writes_only_after_dual_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "out.json"
            args = ["display-dictionary", "plan", "run", "--number", "1",
                    "--report", str(report), "--game", "game", "--wine", "wine", "--gl-include", "headers"]
            with (patch.object(dictionary, "build_dictionary", return_value={"certified": False}) as build,
                  patch("builtins.print") as display):
                self.assertEqual(main(args), 0)
            build.assert_called_once_with(Path("plan"), Path("run"), Path("game"), Path("wine"),
                                          report, number=1, include=Path("headers"))
            self.assertEqual(json.loads(display.call_args.args[0]), {"certified": False})

    def test_mutated_source_or_disagreeing_pass_cannot_leave_an_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fail in (False, True):
                path = root / "out"
                result = {"frame_uid": "f", "training_eligible": False, "replay_sha256": "a" * 64,
                          "diagnostics": {}}
                expected = {"frame_uid": "f", "source_sha256": "b" * 64}
                error = ReplayError("AL-REP-01", "different results")
                with (self.subTest(fail=fail), patch.object(dictionary, "audit_presentations",
                      side_effect=error if fail else None, return_value=iter((result,))),
                      patch.object(io, "fingerprint", side_effect=["b" * 64, "c" * 64]),
                      self.assertRaisesRegex(ReplayError, "AL-REP-01" if fail else "AL-FRM-01")):
                    dictionary._checked_frame(root, expected, None, None)
                self.assertFalse(path.exists())

    def test_rule_changes_while_building_do_not_get_attributed_to_the_new_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.json"
            baseline = {"frame_uid": "f", "source_sha256": "c" * 64}
            inputs = ("p", {}, {}, [{"split": "targeted", "episode_id": "e"}], [baseline], {})
            side = {"primitive": "display", "distinct": 1, "ambiguous": {}, "excluded": []}
            check = {"diagnostics": {"sides": [side, side]}}
            with (patch.object(dictionary.audit, "verified_inputs", return_value=inputs),
                  patch.object(dictionary.audit, "rule_versions", side_effect=[{"index": "a"}, {"index": "b"}]),
                  patch.object(dictionary, "comparison_textures"), patch.object(dictionary, "item_candidates"),
                  patch.object(dictionary, "_resources", return_value=({}, {})),
                  patch.object(dictionary, "linux_registry"), patch.object(dictionary, "scene_proof"),
                  patch.object(dictionary, "screen_rule"), patch.object(dictionary, "_checked_frame", return_value=check),
                  self.assertRaisesRegex(ValueError, "rules changed")):
                dictionary.build_dictionary(root, root, root, root, report, number=0)
            self.assertFalse(report.exists())

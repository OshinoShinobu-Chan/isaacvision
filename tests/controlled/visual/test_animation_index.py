import json
import unittest
from copy import deepcopy

from isaacvision.controlled.visual.animation_index import (
    animation_index,
    inspect_animation,
)

_SHA_A = "a" * 64
_SHA_B = "b" * 64


def _texture(width=8, height=8, sha=_SHA_A):
    return {
        "path": "resources/gfx/synthetic.png",
        "sha256": _SHA_B,
        "size": [width, height],
        "rgba_sha256": _SHA_A,
        "upload_size": [width, height],
        "upload_sha256": sha,
    }


def _visual():
    return {
        "format": "iv-visual-candidates/1",
        "actors": [
            {"id": [9, 1, 0], "animation": "gfx/Test_Player.anm2"},
            {"id": [9, 2, 0], "animation": "gfx/test_player.anm2"},
            {"id": [9, 1, 0], "animation": "gfx/TEST_PLAYER.anm2"},
            {"id": [7, 0, 0], "animation": "gfx/other.anm2"},
            {"id": "not-a-triple", "animation": "gfx/test_player.anm2"},
        ],
        "animations": {
            "gfx/Test_Player.anm2": {
                "textures": ["gfx/shared_a.png", "gfx/only_player.png"],
                "phases": [["Idle", 4], ["Walk", 3]],
            },
            "gfx/other.anm2": {
                "textures": ["gfx/shared_b.png"],
                "phases": [["Idle", 2]],
            },
            "gfx/third.anm2": {
                "textures": ["gfx/shared_b.png", "gfx/shared_c.png"],
                "phases": [["Idle", 1]],
            },
            "gfx/dup_phase.anm2": {
                "textures": ["gfx/aux.png"],
                "phases": [["Idle", 2], ["Idle", 3]],
            },
            "gfx/missing_tex.anm2": {
                "textures": ["gfx/absent.png"],
                "phases": [["Idle", 2]],
            },
            "gfx/bad_tex_path.anm2": {
                "textures": ["../escape.png"],
                "phases": [["Idle", 2]],
            },
            "gfx/empty_tex.anm2": {
                "textures": [],
                "phases": [["Idle", 2]],
            },
            "gfx/no_phases.anm2": {
                "textures": ["gfx/aux.png"],
                "phases": [],
            },
            "gfx/zero_frames.anm2": {
                "textures": ["gfx/aux.png"],
                "phases": [["Idle", 0]],
            },
            "gfx/dup_sprite.anm2": {
                "textures": ["gfx/aux.png"],
                "phases": [["Idle", 2]],
            },
            "GFX/DUP_SPRITE.ANM2": {
                "textures": ["gfx/aux.png"],
                "phases": [["Idle", 2]],
            },
        },
        "textures": {
            "gfx/shared_a.png": _texture(8, 8, _SHA_A),
            "gfx/shared_b.png": _texture(8, 8, _SHA_A),
            "gfx/shared_c.png": _texture(8, 8, _SHA_A),
            "gfx/only_player.png": _texture(16, 16, _SHA_B),
            "gfx/aux.png": _texture(24, 24, "c" * 64),
        },
        "missing": ["gfx/absent.png"],
        "invalid": [],
        "collisions": {},
        "upload_collisions": {},
        "icon_collisions": {},
        "certified": False,
    }


def _entry(sprite="gfx/Test_Player.anm2", animation="Walk", frame=2):
    return {
        "source": 1,
        "sprite": sprite,
        "animation": animation,
        "animation_frame": frame,
        "type": 123,
        "variant": 456,
        "subtype": 789,
    }


class _AnimationIndexTests(unittest.TestCase):
    def setUp(self):
        self.visual = _visual()
        self.index = animation_index(self.visual)

    def inspect(self, entry=None, paths=None):
        if entry is None:
            entry = _entry()
        if paths is None:
            paths = {"gfx/only_player.png", "gfx/shared_a.png"}
        result = inspect_animation(self.index, entry, paths)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        return result

    def test_index_is_pure_deterministic_and_does_not_mutate_inventory(self):
        before = deepcopy(self.visual)
        first = animation_index(self.visual)
        second = animation_index(self.visual)
        self.assertEqual(first, second)
        self.assertEqual(self.visual, before)
        self.assertEqual(first["format"], "iv-animation-index/1")
        self.assertEqual(first["duplicates"], ("gfx/dup_sprite.anm2",))
        self.assertEqual(first["actors"]["gfx/test_player.anm2"],
                         ((9, 1, 0), (9, 2, 0)))

    def test_candidate_reports_normalized_sprite_intersection_actors_and_aliases(self):
        entry = _entry(sprite="GFX\\Test_Player.ANM2")
        result = self.inspect(entry, {"GFX\\SHARED_A.PNG", "gfx/only_player.png"})
        self.assertEqual(result, {
            "status": "candidate",
            "reason": "sprite_animation_upload_overlap",
            "sprite": "gfx/test_player.anm2",
            "matched_sheets": ["gfx/only_player.png", "gfx/shared_a.png"],
            "actor_candidates": [[9, 1, 0], [9, 2, 0]],
            "alternative_count": 3,
        })

    def test_upload_alias_alone_does_not_match_animation_texture(self):
        result = self.inspect(paths={"gfx/shared_b.png"})
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(result["reason"], "no_intersection")
        self.assertEqual(result["matched_sheets"], [])
        # No matched sheet means no upload was established by the intersection.
        self.assertEqual(result["alternative_count"], 0)
        self.assertEqual(result["actor_candidates"], [[9, 1, 0], [9, 2, 0]])

    def test_alternative_count_only_uses_other_animations(self):
        # Drop other animations that reference aliases of shared_a's upload.
        visual = _visual()
        del visual["animations"]["gfx/other.anm2"]
        del visual["animations"]["gfx/third.anm2"]
        result = inspect_animation(animation_index(visual), _entry(), {"gfx/shared_a.png"})
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["alternative_count"], 0)

    def test_invalid_paths_and_inputs_are_unresolved(self):
        for sprite in ("", "../bad.anm2", "/abs.anm2", "gfx/a.txt", "gfx//a.anm2",
                       "c:/gfx/a.anm2", None, 7):
            result = self.inspect(_entry(sprite=sprite))
            self.assertEqual((result["status"], result["reason"]),
                             ("unresolved", "invalid_path"), sprite)
            self.assertIsNone(result["sprite"])
        result = self.inspect(paths={"../up.png"})
        self.assertEqual((result["status"], result["reason"]), ("unresolved", "invalid_path"))
        result = inspect_animation(self.index, _entry(), ["gfx/only_player.png"])
        self.assertEqual((result["status"], result["reason"]), ("unresolved", "invalid_input"))
        result = inspect_animation(self.index, None, set())
        self.assertEqual((result["status"], result["reason"]), ("unresolved", "invalid_input"))
        result = inspect_animation({}, _entry(), set())
        self.assertEqual((result["status"], result["reason"]), ("unresolved", "invalid_index"))

    def test_empty_animation_and_missing_names_are_unresolved(self):
        for value in ("", "   ", None, 5):
            result = self.inspect(_entry(animation=value))
            self.assertEqual((result["status"], result["reason"]),
                             ("unresolved", "empty_animation"))
        result = self.inspect(_entry(animation="Spin"))
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "missing_animation"))
        result = self.inspect(_entry(sprite="gfx/no_phases.anm2"))
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "empty_animation"))
        result = self.inspect(_entry(sprite="gfx/empty_tex.anm2", animation="Idle"))
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "empty_animation"))

    def test_missing_and_ambiguous_sprites_are_unresolved(self):
        result = self.inspect(_entry(sprite="gfx/unknown.anm2"))
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "missing_sprite"))
        result = self.inspect(_entry(sprite="gfx/DUP_SPRITE.anm2", animation="Idle"),
                              {"gfx/shared_a.png"})
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "duplicate_sprite"))
        self.assertEqual(result["actor_candidates"], [])

    def test_duplicate_phase_name_and_frame_bounds_are_unresolved(self):
        result = self.inspect(_entry(sprite="gfx/dup_phase.anm2", animation="Idle", frame=1))
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "duplicate_animation"))
        for frame, reason in (
            (-1, "negative_frame"),
            (3, "frame_out_of_range"),
            (99, "frame_out_of_range"),
            ("0", "invalid_frame"),
            (True, "invalid_frame"),
            (None, "invalid_frame"),
        ):
            result = self.inspect(_entry(frame=frame))
            self.assertEqual((result["status"], result["reason"]),
                             ("unresolved", reason), frame)
        result = self.inspect(_entry(sprite="gfx/zero_frames.anm2", animation="Idle", frame=0),
                              {"gfx/aux.png"})
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "empty_animation"))

    def test_missing_or_invalid_texture_and_no_intersection_are_unresolved(self):
        result = self.inspect(_entry(sprite="gfx/missing_tex.anm2", animation="Idle"),
                              {"gfx/absent.png"})
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "missing_texture"))
        result = self.inspect(_entry(sprite="gfx/bad_tex_path.anm2", animation="Idle"),
                              {"gfx/only_player.png"})
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "invalid_path"))
        result = self.inspect(paths={"gfx/unrelated.png"})
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "no_intersection"))
        result = self.inspect(paths=set())
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "no_intersection"))
        # Same valid sprite but unrelated numeric IDs must not add actors or
        # trigger behavior inferred from those IDs.
        result = self.inspect(_entry(sprite="gfx/test_player.anm2"),
                              {"gfx/only_player.png"})
        self.assertEqual(result["actor_candidates"], [[9, 1, 0], [9, 2, 0]])

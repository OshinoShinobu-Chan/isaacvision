import unittest
from copy import deepcopy

from isaacvision.controlled.visual.references import reference_gaps


class _ReferenceGapsTests(unittest.TestCase):
    def fixture(self):
        return {
            "actors": [
                {"id": [1, 0, 0], "animation": "gfx/player.anm2"},
                {"id": [9, 0, 0], "animation": None},
                {"id": [2, 0, 0], "animation": "gfx/broken.anm2"},
            ],
            "icons": [{"type": "passive", "id": 7, "image": "gfx/icon_missing.png"}],
            "animations": {"gfx/player.anm2": {
                "sha256": "a" * 64, "phases": [],
                "textures": ["gfx/sheet.png", "gfx/missing_tex.png", "gfx/ui/target.png"],
            }},
            "textures": {
                "gfx/sheet.png": {"path": "resources/gfx/sheet.png", "sha256": "c" * 64},
                "gfx/other/target.png": {"path": "resources-dlc3/gfx/other/target.png",
                                         "sha256": "b" * 64},
            },
            "missing": ["actor:[9, 0, 0]", "gfx/ui/target.png", "gfx/missing_tex.png",
                        "gfx/icon_missing.png", "gfx/absent.png"],
            "invalid": ["gfx/broken.anm2"],
        }

    def test_shape_sources_categories_and_same_name_leads(self):
        visual = self.fixture()
        original = deepcopy(visual)
        gaps = reference_gaps(visual)
        self.assertEqual(visual, original)
        self.assertEqual([gap["name"] for gap in gaps], [
            "actor:[9, 0, 0]", "gfx/absent.png", "gfx/broken.anm2",
            "gfx/icon_missing.png", "gfx/missing_tex.png", "gfx/ui/target.png",
        ])
        self.assertEqual([(gap["status"], gap["category"]) for gap in gaps], [
            ("missing", "empty_animation_reference"), ("missing", "not_found"),
            ("invalid", "invalid"), ("missing", "not_found"),
            ("missing", "not_found"), ("missing", "same_name_other_directory"),
        ])
        self.assertTrue(all(gap.keys() == {"name", "status", "category", "sources",
                                          "same_name"} for gap in gaps))
        by_name = {gap["name"]: gap for gap in gaps}
        self.assertEqual(by_name["actor:[9, 0, 0]"]["sources"],
                         [{"kind": "actor", "id": [9, 0, 0], "animation": None}])
        self.assertEqual(by_name["gfx/icon_missing.png"]["sources"],
                         [{"kind": "icon", "type": "passive", "id": 7,
                           "image": "gfx/icon_missing.png"}])
        self.assertEqual(by_name["gfx/missing_tex.png"]["sources"],
                         [{"kind": "animation", "name": "gfx/player.anm2", "sha256": "a" * 64}])
        self.assertEqual(by_name["gfx/ui/target.png"]["same_name"],
                         [{"path": "gfx/other/target.png", "sha256": "b" * 64}])
        self.assertEqual(by_name["gfx/absent.png"]["same_name"], [])
        self.assertNotIn("gfx/sheet.png", by_name)

    def test_duplicate_references_collapse_without_ordering_dependence(self):
        visual = self.fixture()
        visual["missing"] += ["gfx/absent.png", "gfx/missing_tex.png"]
        visual["invalid"] += ["gfx/broken.anm2", "gfx/missing_tex.png"]
        visual["actors"] += [dict(visual["actors"][2]), {"id": [9, 0, 0], "animation": ""}]
        visual["icons"] += [dict(visual["icons"][0])]
        visual["animations"]["gfx/player.anm2"]["textures"] *= 2
        gaps = reference_gaps(visual)
        self.assertEqual(len(gaps), 6)
        by_name = {gap["name"]: gap for gap in gaps}
        self.assertEqual(by_name["gfx/missing_tex.png"]["status"], "invalid")
        self.assertEqual(by_name["gfx/missing_tex.png"]["category"], "invalid")
        self.assertEqual(len(by_name["gfx/broken.anm2"]["sources"]), 1)
        self.assertEqual(len(by_name["gfx/missing_tex.png"]["sources"]), 1)
        self.assertEqual(len(by_name["gfx/icon_missing.png"]["sources"]), 1)
        empty = by_name["actor:[9, 0, 0]"]["sources"]
        self.assertEqual(len(empty), 2)
        self.assertEqual({source["animation"] for source in empty}, {None, ""})

    def test_broken_entries_and_large_linear_inventory(self):
        visual = self.fixture()
        visual["actors"].append({"id": [3, 0, 0]})
        visual["missing"].append("actor:[3, 0, 0]")
        visual["animations"]["gfx/bad_entry.anm2"] = None
        visual["textures"]["gfx/no_sha.png"] = {"path": "resources/gfx/no_sha.png"}
        visual["invalid"] += ["gfx/no_sha.png"]
        gaps = reference_gaps(visual)
        by_name = {gap["name"]: gap for gap in gaps}
        self.assertIn({"kind": "actor", "id": [3, 0, 0], "animation": None},
                      by_name["actor:[3, 0, 0]"]["sources"])
        self.assertEqual(by_name["gfx/no_sha.png"]["sources"], [])
        self.assertEqual(by_name["gfx/no_sha.png"]["category"], "invalid")
        self.assertEqual(by_name["gfx/no_sha.png"]["same_name"],
                         [{"path": "gfx/no_sha.png", "sha256": None}])

        count = 5000
        large = {
            "actors": [], "icons": [],
            "animations": {f"gfx/a{i}.anm2": {"sha256": "a" * 64, "textures": [f"gfx/m{i}.png"]}
                           for i in range(count)},
            "textures": {f"gfx/other/m{i}.png": {"sha256": "b" * 64} for i in range(count)},
            "missing": [f"gfx/m{i}.png" for i in range(count)],
            "invalid": [],
        }
        result = reference_gaps(large)
        self.assertEqual(len(result), count)
        self.assertTrue(all(gap["category"] == "same_name_other_directory" for gap in result))
        self.assertEqual(result[0]["sources"][0]["name"], "gfx/a0.anm2")
        with self.assertRaises(ValueError):
            reference_gaps([])

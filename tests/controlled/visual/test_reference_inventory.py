from __future__ import annotations

import os
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from isaacvision.controlled import io
from isaacvision.controlled.visual import assets, references

_GAME_ENV = os.environ.get("IV_TEST_GAME")
_GAME = Path(_GAME_ENV).resolve() if _GAME_ENV is not None else None
_MAX_XML, _ABSENT = 16 << 20, "<absent>"
_VISUAL_SHA = "59e56a9f8616e7e058fcaf6d1dfd7aff8d30d2d63a722b40ceebb2164eddaf52"
_GAPS_SHA = "18c71e61c40f4ee94ac0010cf381cef41dbf0032f01c8754d675f0de0e3287b2"
_REPORT_SHA = "a835f213b2a6150092b957a1e5f5e767a3dbb1b2f4eda4734dfa8281a3779713"
_HASHES = {
    "gfx/908.000_derpy plum.anm2": "727155b17a9cd1e94a0abc29636dbd3c97555cfb64f8a1818d526972bf8109ab", "gfx/919.000_raglich.anm2": "2bf49de313d35e99800adb8d3abea8dc69b56bb1a542f56497f35e4d380d64e7",
    "gfx/characters/022x_theintruder2.anm2": "4bd69a71c93ab29aa986d6ee96cb4e83bda40b06c34bbd512f38433ea36f7f84", "gfx/1000.049_immortalheart.anm2": "032b6cb56ef9593e54a028f9b12ab1802b4765f0f786aa6b1255549ae2a2813d",
    "gfx/ui/giantbook/giantbookbig.anm2": "9407d04a275ec2a6611b46c9e6a90d4daf4c9bcf2137df5cfbf602eea243fdef", "gfx/ui/stage/death screen.anm2": "7fcd22ba6bb28e4ebf788c9270daaf54070249838784c78d87689bb78317910c",
    "gfx/characters/costumes/character_001_isaac.png": "0b2e616820b17f5780c34c57543281977ac1f4c1ac40e980a23e8492c1ec9006", "gfx/effects/effect_bloodgush.png": "c1f09a64cceae4ce837299eb2f9c8434f8aaa7ac1bd337d62edeadb740768914",
    "gfx/ui/death bosses.png": "944817e1e5a2640f2f4dc05dbf049ccbea5dccfff3265e01da368299824a4f02", "gfx/ui/death enemies.png": "e76ad17034b8af00c0488ed884040ede6007eb07339e58baba398dd721a50599",
    "gfx/ui/death items.png": "2bb99fc98c9c7af4cb3335c173924eab08a866bc0d6fc86b6cbc23631afaafec", "gfx/ui/death portraits.png": "9ac00332b86c2d51e02b209baead2f28f6e41b6cd2362ca5e4d63491255b50d4",
    "gfx/ui/seed paper.png": "db0f876ae9dd012fe9eaaeb2e32b6008c39ca7bd77baba4f57950a5ac06761ca",
}
# target: (animation, sheets, layers, ref_anims, tracks, frames, track_visible, frame_visible, tracks_with_frames, visible_tracks_with_frames, hidden_tracks_with_frames, tracks_with_visible_frame, lead_or_None)
_STATIC = {
    "gfx/bosses/repentance/derpyplum.png": ("gfx/908.000_derpy plum.anm2", ["0"], ["0"], 9, 9, 232, {"true": 9}, {"false": 1, "true": 231}, 9, 9, 0, 9, None),
    "gfx/bosses/repentance/screenshot.png": ("gfx/919.000_raglich.anm2", ["2"], ["7"], 43, 43, 48, {"false": 40, "true": 3}, {"true": 48}, 40, 0, 40, 40, None),
    "gfx/characters/characters/costumes/character_001_isaac.png": ("gfx/characters/022x_theintruder2.anm2", ["0"], ["0"], 1, 1, 1, {"true": 1}, {"true": 1}, 1, 1, 0, 1, "gfx/characters/costumes/character_001_isaac.png"),
    "gfx/characters/effects/effect_bloodgush.png": ("gfx/characters/022x_theintruder2.anm2", ["1"], ["1"], 1, 1, 10, {"true": 1}, {"true": 10}, 1, 1, 0, 1, "gfx/effects/effect_bloodgush.png"),
    "gfx/effects/effect_006x_immortalheart.png": ("gfx/1000.049_immortalheart.anm2", ["0"], ["0"], 1, 1, 11, {"true": 1}, {"true": 11}, 1, 1, 0, 1, None),
    "gfx/ui/bgwhite.png": ("gfx/ui/giantbook/giantbookbig.anm2", ["1"], ["1"], 2, 2, 8, {"True": 2}, {"True": 8}, 2, 2, 0, 2, None),
    "gfx/ui/stage/death bosses.png": ("gfx/ui/stage/death screen.anm2", ["1"], ["3"], 1, 1, 147, {"true": 1}, {"true": 147}, 1, 1, 0, 1, "gfx/ui/death bosses.png"),
    "gfx/ui/stage/death enemies.png": ("gfx/ui/stage/death screen.anm2", ["2"], ["5"], 1, 1, 334, {"true": 1}, {"false": 1, "true": 333}, 1, 1, 0, 1, "gfx/ui/death enemies.png"),
    "gfx/ui/stage/death items.png": ("gfx/ui/stage/death screen.anm2", ["3"], ["6"], 1, 1, 552, {"true": 1}, {"true": 552}, 1, 1, 0, 1, "gfx/ui/death items.png"),
    "gfx/ui/stage/death portraits.png": ("gfx/ui/stage/death screen.anm2", ["0"], ["0", "1", "2", "4"], 1, 4, 37, {"true": 4}, {"true": 37}, 4, 4, 0, 4, "gfx/ui/death portraits.png"),
    "gfx/ui/stage/seed paper.png": ("gfx/ui/stage/death screen.anm2", ["4"], ["7"], 1, 1, 1, {"true": 1}, {"true": 1}, 1, 1, 0, 1, "gfx/ui/seed paper.png"),
}
_EXPECTED = {
    **{n: ("same_name_other_directory" if r[12] else "not_found", r[0], r[12]) for n, r in _STATIC.items()},
    "actor:[9001, 1, 0]": ("empty_animation_reference", None, None),
}
_STATIC_FIELDS = ("animation", "spritesheet_ids", "layer_ids", "referenced_animations", "track_count", "frame_count", "track_visible", "frame_visible", "tracks_with_frames", "explicit_visible_tracks_with_frames", "explicit_hidden_tracks_with_frames", "tracks_with_explicit_visible_frame")
_AGG_FIELDS = ("sheets", "layers", "refs", "track_count", "frame_count", "explicit_visible_tracks", "explicit_hidden_tracks", "tracks_with_frames", "explicit_visible_tracks_with_frames", "explicit_hidden_tracks_with_frames", "tracks_with_explicit_visible_frame", "explicit_visible_frames", "explicit_hidden_frames")
def _sheet_target(animation, relative):
    if not isinstance(relative, str): raise TypeError("non-string spritesheet path")
    parts = animation.split("/")[:-1]
    for part in relative.lower().replace("\\", "/").split("/"):
        if part == ".." and len(parts) > 1: parts.pop()
        elif part not in ("", "."): parts.append(part)
    return assets.asset_name("/".join(parts), ".png")
def _visible_counts(elements):
    counts = Counter(e.get("Visible", _ABSENT) for e in elements)
    if any(v != _ABSENT and v.casefold() not in ("true", "false") for v in counts):
        raise ValueError("unexpected Visible value")
    return dict(sorted(counts.items()))
def _count_visible(counts, expected):
    return sum(n for value, n in counts.items() if value != _ABSENT and value.casefold() == expected)
def _ids(nodes, match, animation, label):
    result = []
    for node in nodes:
        if match(node):
            key = node.get("Id")
            if not key or key in result: raise ValueError(f"bad {label} id: {animation}")
            result.append(key)
    return result
def _static_refs(raw, animation, target):
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw: raise ValueError("unexpected XML declaration")
    root = ET.fromstring(raw)
    if root.tag != "AnimatedActor": raise ValueError(f"unexpected animation root: {animation}")
    sheets = _ids(root.findall("./Content/Spritesheets/Spritesheet"),
                  lambda n: _sheet_target(animation, n.get("Path", "")) == target, animation, "spritesheet")
    if not sheets: raise ValueError(f"{animation} does not reference {target}")
    layers = _ids(root.findall("./Content/Layers/Layer"),
                  lambda n: n.get("SpritesheetId") in sheets, animation, "layer")
    animations, layer_set, referenced, tracks = root.findall("./Animations/Animation"), set(layers), [], []
    for node in animations:
        hits = [t for t in node.findall("./LayerAnimations/LayerAnimation") if t.get("LayerId") in layer_set]
        if hits:
            referenced.append(node.get("Name")); tracks.extend(hits)
    frames = [frame for track in tracks for frame in track.findall("Frame")]
    tv, fv = _visible_counts(tracks), _visible_counts(frames)
    return {
        "animation": animation, "sha256": io.digest(raw), "spritesheet_ids": sorted(sheets),
        "layer_ids": sorted(layers), "referenced_animations": referenced,
        "track_count": len(tracks), "frame_count": len(frames),
        "track_visible": tv, "frame_visible": fv,
        "explicit_visible_tracks": _count_visible(tv, "true"),
        "explicit_hidden_tracks": _count_visible(tv, "false"),
        "tracks_with_frames": sum(bool(t.findall("Frame")) for t in tracks),
        "explicit_visible_tracks_with_frames": sum(bool(t.findall("Frame")) for t in tracks if (t.get("Visible") or "").casefold() == "true"),
        "explicit_hidden_tracks_with_frames": sum(bool(t.findall("Frame")) for t in tracks if (t.get("Visible") or "").casefold() == "false"),
        "tracks_with_explicit_visible_frame": sum(any((f.get("Visible") or "").casefold() == "true" for f in t.findall("Frame")) for t in tracks),
        "explicit_visible_frames": _count_visible(fv, "true"),
        "explicit_hidden_frames": _count_visible(fv, "false"),
    }
def _source_path(game, extra, name):
    """Select the first reversed-tree hit, honoring DLC supplements per tree."""
    for tree in reversed(assets.RESOURCE_TREES):
        rel = f"{tree}/{name}"
        path = extra.get(rel, game / rel)
        if path.is_file(): return path
    return None
def _static_report(game, extra, visual, gaps):
    report = {}
    for gap in gaps:
        name, empty = gap["name"], gap["category"] == "empty_animation_reference"
        static = None if empty else []
        if not empty:
            for source in gap["sources"]:
                animation = source.get("name")
                spec = visual.get("animations", {}).get(animation)
                if source.get("kind") != "animation" or not isinstance(spec, dict) or animation in visual.get("invalid", ()):
                    raise ValueError(f"invalid source for {name}: {animation!r}")
                path = _source_path(game, extra, animation)
                if path is None: raise ValueError(f"missing source animation: {animation}")
                raw = io.read(path, _MAX_XML)
                if io.digest(raw) != spec.get("sha256") or io.digest(raw) != source.get("sha256"):
                    raise ValueError(f"source animation mismatch: {animation}")
                static.append(_static_refs(raw, animation, name))
        report[name] = {**gap, "static": static}
    return report

class _StaticInventoryParserTests(unittest.TestCase):
    """Synthetic checks for path resolution, DLC precedence and XML counting."""
    def test_sheet_paths_and_raw_visibility_only_for_linked_layers(self):
        self.assertEqual(_sheet_target("gfx/ui/stage/death screen.anm2", "..\\Death.PNG"), "gfx/ui/death.png")
        with self.assertRaises(TypeError): _sheet_target("gfx/t.anm2", None)
        raw = (b'<AnimatedActor><Content><Spritesheets><Spritesheet Id="0" Path="../Sheet.PNG"/></Spritesheets>'
               b'<Layers><Layer Id="0" SpritesheetId="0"/><Layer Id="1" SpritesheetId="missing"/></Layers></Content>'
               b'<Animations><Animation Name="Idle" FrameNum="2"><LayerAnimations>'
               b'<LayerAnimation LayerId="0" Visible="True"><Frame Visible="true"/><Frame Visible="false"/></LayerAnimation>'
               b'<LayerAnimation LayerId="1" Visible="true"><Frame Visible="true"/></LayerAnimation>'
               b'<LayerAnimation LayerId="0" Visible="false"/></LayerAnimations></Animation></Animations></AnimatedActor>')
        rec = _static_refs(raw, "gfx/ui/stage/test.anm2", "gfx/ui/sheet.png")
        self.assertEqual((rec["spritesheet_ids"], rec["layer_ids"], rec["referenced_animations"], rec["track_count"],
                          rec["frame_count"], rec["track_visible"], rec["frame_visible"], rec["explicit_visible_tracks"],
                          rec["explicit_hidden_tracks"], rec["tracks_with_frames"], rec["explicit_visible_tracks_with_frames"],
                          rec["explicit_hidden_tracks_with_frames"], rec["tracks_with_explicit_visible_frame"]),
                         (["0"], ["0"], ["Idle"], 2, 2, {"True": 1, "false": 1}, {"false": 1, "true": 1}, 1, 1, 1, 1, 0, 1))
    def test_dlc_supplement_wins_over_base_same_name_actual_file(self):
        with TemporaryDirectory() as tmp:
            game = Path(tmp)
            (game / "resources/gfx").mkdir(parents=True); (game / "resources-dlc3").mkdir()
            base = game / "resources/gfx/test.anm2"; base.write_text("<AnimatedActor/>", encoding="utf-8")
            (game / "resources-dlc3/entities2.xml").write_text(
                '<entities><entity id="1" variant="0" subtype="0" anm2path="test.anm2"/></entities>', encoding="utf-8")
            (game / "resources-dlc3/items.xml").write_text("<items/>", encoding="utf-8")
            candidate = game / assets._key("resources-dlc3/gfx/test.anm2"); candidate.write_text("<AnimatedActor/>", encoding="utf-8")
            extra = assets.supplements(game)
            self.assertEqual(extra, {"resources-dlc3/gfx/test.anm2": candidate})
            self.assertEqual(_source_path(game, extra, "gfx/test.anm2"), candidate)
            self.assertNotEqual(_source_path(game, extra, "gfx/test.anm2"), base)

@unittest.skipUnless(_GAME_ENV is not None, "set IV_TEST_GAME to a local v1.7.9b game root")
class _RealReferenceInventoryTests(unittest.TestCase):
    """Recompute visual gaps and check the corresponding animation XML."""
    @classmethod
    def setUpClass(cls):
        if _GAME is None or not _GAME.is_dir(): raise ValueError(f"invalid IV_TEST_GAME directory: {_GAME_ENV!r}")
        for rel in ("resources", "resources-dlc3", "resources-dlc3/items.xml", "resources-dlc3/entities2.xml"):
            if not (_GAME / rel).exists(): raise ValueError(f"IV_TEST_GAME missing {rel}: {_GAME}")
        cls.game, cls.extra = _GAME, assets.supplements(_GAME)
        cls.visual = assets.visual_inventory(_GAME)
        cls.gaps = references.reference_gaps(cls.visual)
        cls.report = _static_report(_GAME, cls.extra, cls.visual, cls.gaps)
    def test_twelve_gaps_exact_sources_and_same_name_leads_only(self):
        v = self.visual
        self.assertEqual((v["format"], v["certified"]), ("iv-visual-candidates/1", False))
        self.assertEqual((len(v["actors"]), len(v["icons"]), len(v["animations"]), len(v["textures"])), (1337, 909, 2104, 8009))
        self.assertEqual(io.digest(io.canonical(v)), _VISUAL_SHA)
        self.assertEqual((v["invalid"], len(v["missing"]), v["missing"]), ([], 12, sorted(_EXPECTED)))
        self.assertEqual([g["name"] for g in self.gaps], sorted(_EXPECTED))
        self.assertEqual(io.digest(io.canonical(self.gaps)), _GAPS_SHA)
        self.assertEqual(io.digest(io.canonical(references.reference_gaps(v))), _GAPS_SHA)
        self.assertEqual([a for a in v["actors"] if not a.get("animation")], [{"id": [9001, 1, 0], "animation": None}])
        cats = Counter()
        for gap in self.gaps:
            cat, source_name, lead = _EXPECTED[gap["name"]]
            self.assertEqual((gap["status"], gap["category"], set(gap)), ("missing", cat, {"name", "status", "category", "sources", "same_name"}))
            cats[cat] += 1
            self.assertEqual(gap["sources"], [{"kind": "actor", "id": [9001, 1, 0], "animation": None}] if source_name is None
                             else [{"kind": "animation", "name": source_name, "sha256": _HASHES[source_name]}])
            if lead is None:
                self.assertEqual(gap["same_name"], []); continue
            self.assertNotEqual(lead, gap["name"])
            self.assertEqual(gap["same_name"], [{"path": lead, "sha256": _HASHES[lead]}])
            self.assertNotIn(gap["name"], v["textures"])
            self.assertEqual(v["textures"][lead]["sha256"], _HASHES[lead])
            lead_path = _source_path(self.game, self.extra, lead)
            self.assertEqual((lead_path is not None, io.fingerprint(lead_path) if lead_path else None), (True, _HASHES[lead]))
        self.assertEqual(dict(cats), {"empty_animation_reference": 1, "not_found": 4, "same_name_other_directory": 7})
    def test_eleven_valid_anm2_static_layer_track_and_visibility_inventory(self):
        totals = Counter()
        for name, row in _STATIC.items():
            with self.subTest(target=name):
                rec = self.report[name]["static"][0]; exp = dict(zip(_STATIC_FIELDS, row[:12], strict=True))
                animation = exp["animation"]
                self.assertEqual((rec["animation"], rec["sha256"]), (animation, _HASHES[animation]))
                self.assertIn(animation, self.visual["animations"]); self.assertNotIn(animation, self.visual["invalid"])
                self.assertEqual(len(rec["referenced_animations"]), exp["referenced_animations"])
                fields = [k for k in _STATIC_FIELDS if k != "referenced_animations"]
                self.assertEqual([rec[k] for k in fields], [exp[k] for k in fields])
                tv, fv = rec["track_visible"], rec["frame_visible"]
                self.assertEqual((rec["explicit_visible_tracks"], rec["explicit_hidden_tracks"]), (_count_visible(tv, "true"), _count_visible(tv, "false")))
                self.assertEqual((rec["explicit_visible_frames"], rec["explicit_hidden_frames"]), (_count_visible(fv, "true"), _count_visible(fv, "false")))
                self.assertEqual((rec["explicit_visible_tracks"] + rec["explicit_hidden_tracks"], rec["explicit_visible_frames"] + rec["explicit_hidden_frames"]), (rec["track_count"], rec["frame_count"]))
                totals.update({"sheets": len(rec["spritesheet_ids"]), "layers": len(rec["layer_ids"]), "refs": len(rec["referenced_animations"])})
                for field in _AGG_FIELDS[3:]: totals[field] += rec[field]
        self.assertEqual(tuple(totals[k] for k in _AGG_FIELDS), (11, 14, 62, 65, 1381, 25, 40, 62, 22, 40, 62, 1379, 2))
        rag = self.report["gfx/bosses/repentance/screenshot.png"]["static"][0]
        self.assertEqual((rag["explicit_visible_tracks"], rag["explicit_visible_tracks_with_frames"], rag["explicit_hidden_tracks_with_frames"], rag["tracks_with_frames"], rag["explicit_visible_frames"]), (3, 0, 40, 40, 48))
        self.assertEqual(len({row[0] for row in _STATIC.values()}), 6)
        self.assertEqual(io.digest(io.canonical(self.report)), _REPORT_SHA)
        self.assertEqual(self.report, _static_report(self.game, self.extra, self.visual, self.gaps))

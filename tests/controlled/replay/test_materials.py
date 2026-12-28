import struct
import unittest
from contextlib import ExitStack, contextmanager
from unittest import mock

from isaacvision.controlled.replay import materials
from isaacvision.controlled.replay.materials import material_report
from isaacvision.controlled.room.doors import DOOR_PROJECTION
from isaacvision.controlled.visual import icon_layers
from isaacvision.controlled.visual.icon_layers import hud_edits

_ATTRS = [(0, b"Position"), (1, b"TexCoord"), (2, b"Color")]
_SHADOW = (0.0, 0.0, 0.0, 0.3)
_FOREGROUND = (1.0, 1.0, 1.0, 1.0)
_HUD_BOXES = [(52, 28, 116, 92), (48, 24, 112, 88)]
_TRINKET_BOXES = [(92, 396, 156, 460), (88, 392, 152, 456)]


def _fake_digest(raw):
    return raw.decode("ascii") if isinstance(raw, bytes) else raw


@contextmanager
def _patched(module, events, **constants):
    with ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(module, "records", lambda _trace: iter(events))
        )
        stack.enter_context(mock.patch.object(module, "digest", _fake_digest))
        for name, value in constants.items():
            stack.enter_context(mock.patch.object(module, name, value))
        yield


def _quad_values(boxes, multiply):
    values = []
    for x, y, r, b in boxes:
        for px, py in ((x, y), (x, b), (r, y), (r, y), (x, b), (r, b)):
            values.extend((px / multiply[0], py / multiply[1]))
    return values


def _position(boxes):
    values = _quad_values(boxes, (2, 2))
    vertices = [
        value
        for i in range(0, len(values), 2)
        for value in (values[i], values[i + 1], 0.0)
    ]
    return (3, 0x1406, 0, struct.pack(f"<{len(vertices)}f", *vertices))


def _texcoord(boxes):
    values = _quad_values(boxes, (32, 32))
    return (2, 0x1406, 0, struct.pack(f"<{len(values)}f", *values))


def _colors(values):
    data = b"".join(struct.pack("<4f", *rgba) * 6 for rgba in values)
    return (4, 0x1406, 0, data)


def _arrays(boxes, colors):
    return {
        0: _position(boxes),
        1: _texcoord([(0, 0, 32, 32)] * len(boxes)),
        2: _colors(colors),
    }


def _program(pid, raw=("vs", "fs")):
    shaders = [(0x8B31, raw[0].encode()), (0x8B30, raw[1].encode())]
    return ("program", (pid, shaders, _ATTRS))


def _texture(texid=7, spec=(32, 32, 6408, 9728, 9728, 33071, 33071)):
    return ("texture", (texid, *spec, None))


def _state(target):
    return ("state", (target, *([0] * 17)))


def _clear(mask=0x4000):
    return ("clear", (mask, 0.0, 0.0, 0.0, 0.0))


def _draw_event(pid, boxes, colors):
    arrays = _arrays(boxes, colors)
    return ("draw", (pid, len(boxes) * 6, arrays))


def _icon_draw(triangles, texid=7, rgba="icon-bytes", target=1):
    sampler = {"texture": texid, "rgba_sha256": rgba}
    return {
        "triangles": triangles,
        "samplers": {"0": sampler},
        "target": target,
    }


def _whole_groups(draws, source=None):
    return [
        {
            "source": source,
            "ranges": [
                {"draw": i, "first": 0, "count": draw["triangles"]}
            ],
        }
        for i, draw in enumerate(draws)
    ]


def _material_draw(program, target, samplers=None):
    return {"program": program, "target": target, "samplers": samplers or {}}


def _sampler(texid, rgba, width=32, height=32):
    return {
        "texture": texid,
        "rgba_sha256": rgba,
        "width": width,
        "height": height,
    }


class _HudLayerTests(unittest.TestCase):
    """Check exact shadow/foreground pairing and rejection boundaries."""

    def _hud(self, events, draws, icons, groups=None):
        prepared = []
        for kind, data in events:
            if kind == "draw":
                prepared.append(("state", (1, 1, 0, 0, 854, 480)))
                prepared.append(("uniform", (data[0], 0x8B5C, b"Transform", struct.pack("<16f", *DOOR_PROJECTION))))
            prepared.append((kind, data))
        with _patched(
            icon_layers,
            prepared,
            SPRITE_SHADER=("vs", "fs"),
            GOLD_SHADERS=("gvs", "gfs"),
        ):
            return hud_edits(None, draws, groups or _whole_groups(draws), icons)

    def test_batched_primary_shadow_and_foreground(self):
        offset, box = _HUD_BOXES
        events = [
            _texture(),
            _program(1),
            _draw_event(1, [offset, box], [_SHADOW, _FOREGROUND]),
        ]
        draws = [_icon_draw(4)]
        result = self._hud(events, draws, {"item-sword": b"icon-bytes"})
        self.assertEqual(result, {
            0: {
                "draws": (0,),
                "slot": ("active_items_top_left", "active_primary"),
                "keys": ("item-sword",),
            }
        })

    def test_secondary_and_complete_outlined_pocket(self):
        secondary = [(32, 26, 64, 58), (30, 24, 62, 56)]
        pocket = [(754, 412, 818, 476), (752, 408, 816, 472), (750, 410, 814, 474),
                  (750, 406, 814, 470), (748, 408, 812, 472), (750, 408, 814, 472)]
        colors = [_SHADOW, *([(0, 0, 0, 1)] * 4), _FOREGROUND]
        events = [_texture(), _program(1), _draw_event(1, secondary, [_SHADOW, _FOREGROUND]),
                  _draw_event(1, pocket, colors)]
        icons = {"item-a": b"icon-bytes"}
        result = self._hud(events, [_icon_draw(4), _icon_draw(12)], icons)
        self.assertEqual(result[0]["slot"], ("active_items_top_left", "active_secondary"))
        self.assertEqual(result[1]["slot"], ("pocket", "pocket_slot_0"))
        for boxes, rgba in ((pocket[:-1], colors[:-1]), (pocket, [_SHADOW] * 5 + [_FOREGROUND]),
                            (pocket[:1] + pocket[2:3] + pocket[2:], colors)):
            with self.subTest(boxes=boxes):
                invalid = events[:-1] + [_draw_event(1, boxes, rgba)]
                self.assertNotIn(1, self._hud(invalid, [_icon_draw(4), _icon_draw(len(boxes)*2)], icons))
        single = events[:-1] + [_draw_event(1, [pocket[0], pocket[-1]], [_SHADOW, _FOREGROUND])]
        self.assertEqual(self._hud(single, [_icon_draw(4)] * 2, icons)[1]["slot"][0], "pocket")

    def test_passive_grid_needs_every_cell_from_the_same_visible_layout(self):
        for cols in (4, 6):
            cell = [(x, y, x+32, y+32) for y in (90, 114) for x in range(116, 116 + 24*cols, 24)]
            atlas = _texture(8, (32, 16, 6408, 9728, 9728, 33071, 33071))
            atlas_hash = "aff0ba0ada7933a22a2f3b5bb56bda2e77fed7ee744b58a38f03de45e0609b76"
            for count in (len(cell) - 1, len(cell) - 2):
                markers = _arrays(cell[1:count+1], [(0.5,) * 4] * count)
                markers[1] = _texcoord([(16, 0, 32, 32)] * count)
                events = [_texture(), _program(1), atlas, _draw_event(
                    1, [(118, 92, 150, 124), cell[0]], [_SHADOW, _FOREGROUND]),
                    ("draw", (1, count * 6, markers))]
                draws = [_icon_draw(4), _icon_draw(count*2, 8, atlas_hash)]
                result = self._hud(events, draws, {"item-1": b"icon-bytes"})
                if count + 1 == len(cell):
                    self.assertEqual(result[0]["slot"], ("passive_items", "passive_item_0"))
                    self.assertEqual(result[0]["visible_grid"], f"grid_2x{cols}")
                    self.assertEqual(len(result[0]["grid_cells"]), 2*cols)
                else:
                    self.assertEqual(result, {})

    def test_selected_empty_cell_and_duplicate_markers(self):
        atlas = icon_layers._INVENTORY
        sprite = icon_layers.SPRITE_SHADER
        dots = [(1, j, 8, box, sprite, icon_layers._GREY, 8, 1, atlas, (16, 0, 32, 16))
                for j, box in enumerate(box for box, n in icon_layers._CELLS.items() if n % 6 < 4)]
        frame = (2, 0, 1, dots[4][3], sprite, icon_layers._WHITE, 8, 1, atlas, (0, 0, 16, 16))
        grid = icon_layers._grid([], [*dots, frame], set())
        self.assertEqual(grid["selection"], (6, 2, 0, 2))
        self.assertEqual(grid["visible_grid"], "grid_2x4")
        self.assertFalse(icon_layers._grid([], [*dots, frame, frame], set()))
        self.assertFalse(icon_layers._grid([], [*dots, dots[-1]], set()))

    def test_golden_trinket_uses_two_consecutive_draws(self):
        offset, box = _TRINKET_BOXES
        events = [
            _texture(),
            _program(1, ("vs", "fs")),
            _draw_event(1, [offset], [_SHADOW]),
            _program(2, ("gvs", "gfs")),
            _draw_event(2, [box], [_FOREGROUND]),
        ]
        draws = [_icon_draw(2), _icon_draw(2)]
        result = self._hud(events, draws, {"trinket-0-tile0": b"icon-bytes"})
        self.assertEqual(result, {
            0: {
                "draws": (0, 1),
                "slot": ("held_trinkets", "trinket_0"),
                "keys": ("trinket-0-tile0",),
            }
        })

    def test_rejects_misaligned_foreign_and_extra_layers(self):
        offset, box = _HUD_BOXES
        icons = {"item-sword": b"icon-bytes"}
        foreign_draws = []
        for texid in (7, 8):
            foreign_draws.append({
                "triangles": 2,
                "target": 1,
                "samplers": {"0": {
                    "texture": texid, "rgba_sha256": "icon-bytes",
                }},
            })
        cases = [
            (
                "misaligned",
                [_texture(), _program(1),
                 _draw_event(1, [offset, (48, 24, 112, 89)],
                             [_SHADOW, _FOREGROUND])],
                [_icon_draw(4)],
            ),
            (
                "foreign_gold_source",
                [
                    _texture(7), _texture(8),
                    _program(1, ("vs", "fs")),
                    _draw_event(1, [offset], [_SHADOW]),
                    _program(2, ("gvs", "gfs")),
                    _draw_event(2, [box], [_FOREGROUND]),
                ],
                foreign_draws,
            ),
            (
                "extra_layer",
                [_texture(), _program(1),
                 _draw_event(1, [offset, offset, box],
                             [_SHADOW, _SHADOW, _FOREGROUND])],
                [_icon_draw(6)],
            ),
        ]
        for name, events, draws in cases:
            with self.subTest(name=name):
                self.assertEqual(self._hud(events, draws, icons), {})

    def test_rejects_wrong_sampler_and_incomplete_group(self):
        offset, box = _HUD_BOXES
        events = [
            _texture(spec=(64, 32, 6408, 9728, 9728, 33071, 33071)),
            _program(1),
            _draw_event(1, [offset, box], [_SHADOW, _FOREGROUND]),
        ]
        draws = [_icon_draw(4)]
        icons = {"item-sword": b"icon-bytes"}
        self.assertEqual(self._hud(events, draws, icons), {})

        events[0] = _texture()
        groups = [{
            "source": "tagged",
            "ranges": [{"draw": 0, "first": 0, "count": 4}],
        }]
        self.assertEqual(self._hud(events, draws, icons, groups), {})
        groups = [{
            "source": None,
            "ranges": [{"draw": 0, "first": 0, "count": 2}],
        }]
        self.assertEqual(self._hud(events, draws, icons, groups), {})


class _MaterialReportTests(unittest.TestCase):
    """Check aliases, target generations, and explicit unmapped outcomes."""

    def _report(self, events, draws, uploads=None, floor=None):
        with _patched(
            materials,
            events,
            SPRITE_SHADER=("vs", "fs"),
            SOLID_SHADER=("svs", "sfs"),
        ):
            return material_report(
                None, draws, uploads or {}, floor or {}
            )

    def test_upload_keeps_every_alias_for_same_texture(self):
        events = [
            _state(1), _clear(),
            _program(1),
            _draw_event(1, [(0, 0, 1, 1)], [_FOREGROUND]),
        ]
        sampler = _sampler(7, "same-sha")
        draws = [_material_draw(
            1, 1, {"0": sampler, "1": dict(sampler)}
        )]
        uploads = {(32, 32, "same-sha"): ["a.png", "b.png"]}
        report = self._report(events, draws, uploads)
        expected = {
            "unit": "0",
            "paths": ["a.png", "b.png"],
            "kind": "upload",
        }
        self.assertEqual(report["draws"][0][0], expected)
        self.assertEqual(report["draws"][0][1], {**expected, "unit": "1"})
        self.assertEqual(report["counts"], {"upload": 2})

    def test_wall_strip_is_52_texels_and_104_frame_pixels(self):
        uv = _quad_values([(0, 0, 52, 286)], (1024, 512))
        attrs = {name: i for i, name in _ATTRS}
        for right, expected in ((89, "wall_surface_candidate"), (37, "unmapped")):
            arrays = {0: _position([(-15, -46, right, 526)]),
                      1: (2, 0x1406, 0, struct.pack("<12f", *uv))}
            self.assertEqual(materials._surface_kind(
                materials.SPRITE_SHADER, attrs, arrays, (1024, 512), [], {}, 5), expected)

    def test_minimap_surface_accepts_only_measured_crop_variants(self):
        def report(uv_box):
            uv = _quad_values([uv_box], (64, 64))
            arrays = {
                0: _position([(698, 36, 796, 122)]),
                1: (2, 0x1406, 0, struct.pack("<12f", *uv)),
                2: _colors([_FOREGROUND]),
            }
            events = [
                _program(1, ("surface-vs", "surface-fs")),
                _state(1), _clear(),
                _draw_event(1, [(0, 0, 32, 32)], [_FOREGROUND]),
                ("draw", (1, 6, arrays)),
            ]
            draws = [
                _material_draw(1, 1, {"0": _sampler(7, "minimap-bytes", 128, 256)}),
                _material_draw(1, 1, {"0": _sampler(171, "surface-bytes", 64, 64)}),
            ]
            with _patched(materials, events, SURFACE_SHADER=("surface-vs", "surface-fs")):
                return material_report(
                    None, draws,
                    {(128, 256, "minimap-bytes"): ["gfx/ui/minimap1.png"]}, {},
                )

        for uv_box in ((6, 6, 55, 49), (6, 9, 55, 52)):
            with self.subTest(uv_box=uv_box):
                self.assertEqual(report(uv_box)["draws"][1], [{
                    "unit": "0", "paths": [], "kind": "minimap_surface_candidate",
                }])
        self.assertEqual(report((6, 12, 55, 55))["draws"][1], [{
            "unit": "0", "paths": [], "kind": "unmapped",
        }])

    def test_render_target_tracks_clear_generation_and_last_draw(self):
        events = [
            _program(1, ("svs", "sfs")),
            _program(2, ("vs", "fs")),
            _state(1), _clear(),
            _draw_event(1, [(0, 0, 1, 1)], [_FOREGROUND]),
            _draw_event(1, [(0, 0, 1, 1)], [_FOREGROUND]),
            _state(2), _clear(),
            _draw_event(2, [(0, 0, 1, 1)], [_FOREGROUND]),
            _state(1), _clear(),
            _state(2),
            _draw_event(2, [(0, 0, 1, 1)], [_FOREGROUND]),
        ]
        target_sampler = _sampler(1, None)
        draws = [
            _material_draw(1, 1),
            _material_draw(1, 1),
            _material_draw(2, 2, {"0": target_sampler}),
            _material_draw(2, 2, {"0": target_sampler}),
        ]
        report = self._report(events, draws)
        first = report["draws"][2][0]
        second = report["draws"][3][0]
        self.assertEqual(first, {
            "unit": "0",
            "paths": [],
            "kind": "render_target",
            "generation": 1,
            "last_draw": 1,
        })
        self.assertEqual(second, {
            "unit": "0",
            "paths": [],
            "kind": "render_target",
            "generation": 2,
            "last_draw": None,
        })
        self.assertEqual(
            report["counts"], {"solid": 2, "render_target": 2}
        )

    def test_rejects_inconsistent_draws_and_bad_target_sampling(self):
        base = [
            _state(1), _clear(),
            _program(1),
            _draw_event(1, [(0, 0, 1, 1)], [_FOREGROUND]),
        ]
        uniform = _sampler(1, None)
        uninitialized = _sampler(99, None)

        with self.assertRaisesRegex(ValueError, "inconsistent draw"):
            self._report(base, [_material_draw(1, 2)])
        with self.assertRaisesRegex(ValueError, "inconsistent draw"):
            self._report(base, [_material_draw(2, 1)])
        with self.assertRaisesRegex(ValueError, "incomplete draw"):
            self._report(base[:3], [{}])
        with self.assertRaisesRegex(ValueError, "uninitialized or recursive"):
            self._report(
                base + [
                    _state(2), _clear(),
                    _draw_event(1, [(0, 0, 1, 1)], [_FOREGROUND]),
                ],
                [_material_draw(1, 1),
                 _material_draw(1, 2, {"0": uninitialized})],
            )
        with self.assertRaisesRegex(ValueError, "uninitialized or recursive"):
            self._report(
                base + [_draw_event(1, [(0, 0, 1, 1)], [_FOREGROUND])],
                [_material_draw(1, 1),
                 _material_draw(1, 1, {"0": uniform})],
            )

    def test_classifies_unknown_program_solid_and_unsupported_geometry(self):
        invalid_arrays = _arrays([(1, 1, 3, 3)], [_FOREGROUND])
        invalid_arrays[0] = (
            3, 0x1406, 0, struct.pack("<18f", *([0.0] * 18))
        )
        events = [
            _program(1, ("uvs", "ufs")),
            _program(2, ("svs", "sfs")),
            _program(3, ("vs", "fs")),
            _state(1), _clear(),
            _draw_event(1, [(0, 0, 1, 1)], [_FOREGROUND]),
            _draw_event(2, [(0, 0, 1, 1)], [_FOREGROUND]),
            ("draw", (3, 6, invalid_arrays)),
        ]
        sampler = _sampler(9, "unknown-sha", 1024, 512)
        draws = [
            _material_draw(1, 1),
            _material_draw(2, 1),
            _material_draw(3, 1, {"0": sampler}),
        ]
        report = self._report(events, draws)
        self.assertEqual(
            report["draws"][0][0], {"kind": "unmapped", "paths": []}
        )
        self.assertEqual(
            report["draws"][1][0], {"kind": "solid", "paths": []}
        )
        self.assertEqual(report["draws"][2][0], {
            "unit": "0",
            "paths": [],
            "kind": "unmapped",
        })
        self.assertEqual(report["counts"], {"unmapped": 2, "solid": 1})

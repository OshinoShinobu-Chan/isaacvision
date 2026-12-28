"""Synthetic IVG1 and ANM2 cases independent of the local game installation."""

import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.io import digest
from isaacvision.controlled.room import doors

_TEXTURE_NAME = "gfx/grid/door_synthetic.png"
_PIXELS = bytes((48, 32, 16, 255)) * (32 * 32)
_UPLOAD_KEY = (32, 32, digest(_PIXELS))
_SHADERS = ((35633, b"synthetic vs"), (35632, b"synthetic fs"))


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _symbol(name):
    return _words(len(name)) + name


def _trace(*batches):
    trace = bytearray(b"IVG1" + b"0" * 64 + struct.pack("<Q", 1))
    trace.extend(_words(ord("P"), 5))
    for stage, source in _SHADERS:
        trace.extend(_words(stage, len(source)) + source)
    trace.extend(_words(2, 3) + _symbol(b"Position") + _words(1) + _symbol(b"TexCoord"))
    trace.extend(_words(ord("T"), 17, 32, 32, 0x8058, 0, 0, 0, 0, 1) + _PIXELS)
    for target, viewport, vertices in batches:
        trace.extend(_words(ord("S"), target, 0, 0, 0, *viewport, *([0] * 12)))
        transform = (2 / 427, 0, 0, 0, 0, 2 / 240, 0, 0, 0, 0, -0.001, 0, -1, -1, 0, 1)
        if viewport == (780, 468):
            transform = (2/780, 0, 0, 0, 0, 2/468, *transform[6:])
        trace.extend(_words(ord("U"), 5, 0x8B5C) + _symbol(b"Transform")
                     + struct.pack("<16f", *transform))
        if viewport != (1, 1):
            trace.extend(_words(ord("U"), 5, 0x8B5E) + _symbol(b"Texture0")
                         + _words(0, 17, *([0] * 14)))
        trace.extend(_words(ord("D"), 5, len(vertices), 3, 3, 0x1406, 0))
        trace.extend(b"".join(struct.pack("<3f", *p) for p, _ in vertices))
        trace.extend(_words(1, 2, 0x1406, 0))
        trace.extend(b"".join(struct.pack("<2f", *uv) for _, uv in vertices))
        trace.extend(_words(0xffffffff))
    return bytes(trace)


def _quad(anchor, layer, *, top=False, z=-1):
    # The leaf changes crop, horizontal scale and position on frame 1.
    pixel, width, offset = {"back": (0, 8, 0), "old_leaf": (8, 8, 0),
                            "leaf": (16, 4, -2)}[layer]
    corners = []
    for u, v in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, y = offset + u * width, v * 4
        screen = (anchor[0] + x, anchor[1] + y) if top else (anchor[0] + y, anchor[1] - x)
        corners.append(((*screen, z), ((pixel + 8 * u) / 32, v * 4 / 32)))
    return [corners[i] for i in (0, 1, 2, 2, 1, 3)]


def _batch(*quads, target=10, viewport=(854, 480)):
    return target, viewport, [vertex for quad in quads for vertex in quad]


def _door(slot, *, frame=1, x=40, y=280):
    return {"slot": slot, "x": x, "y": y, "target": 17, "variant": 103,
            "sprite": "gfx/grid/Door_Synthetic.anm2", "animation": "Moving",
            "animation_frame": frame}


def _animation():
    base = 'XPosition="0" YPosition="0" XScale="100" YScale="100" Rotation="0"'
    base += (' RedTint="255" GreenTint="255" BlueTint="255" AlphaTint="255"'
             ' RedOffset="0" GreenOffset="0" BlueOffset="0"')
    crop = 'XPivot="0" YPivot="0" YCrop="0" Width="8" Height="4" Delay="1"'
    modified = base.replace('XPosition="0"', 'XPosition="-2"').replace('XScale="100"', 'XScale="50"')
    return f"""<AnimatedActor>
      <Content>
        <Spritesheets><Spritesheet Path="door_synthetic.png" Id="0"/></Spritesheets>
        <Layers><Layer Id="0" SpritesheetId="0"/><Layer Id="1" SpritesheetId="0"/></Layers>
      </Content>
      <Animations><Animation Name="Moving" FrameNum="3">
        <RootAnimation><Frame {base} Delay="3"/></RootAnimation>
        <LayerAnimations>
          <LayerAnimation LayerId="0"><Frame {base} {crop} XCrop="0"/></LayerAnimation>
          <LayerAnimation LayerId="1">
            <Frame {base} {crop} XCrop="8"/>
            <Frame {modified} {crop} XCrop="16"/>
            <Frame {modified} {crop} XCrop="16" Visible="false"/>
          </LayerAnimation>
        </LayerAnimations>
      </Animation></Animations>
    </AnimatedActor>"""


class _DoorTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(tmp)
        folder = self.game / "resources/gfx/grid"
        folder.mkdir(parents=True)
        (folder / "door_synthetic.anm2").write_text(_animation(), encoding="utf-8")
        self.enterContext(patch.object(doors, "_COLOROFFSET",
                                       tuple((stage, digest(src)) for stage, src in _SHADERS)))

    def inspect(self, trace, observations, *, scroll=(0, 0), uploads=None, draws=None):
        if draws is None:
            draws = draw_groups(trace)
        if uploads is None:
            uploads = {_UPLOAD_KEY: [_TEXTURE_NAME]}
        report = doors.inspect_doors(self.game, trace, draws, {
            "doors": observations, "scroll_x": scroll[0], "scroll_y": scroll[1],
        }, uploads)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        return report

    def test_interleaved_same_texture_layers_are_grouped_by_projected_slot(self):
        first, second = (46.5, 120), (46.5, 224)
        trace = _trace(_batch(_quad(second, "leaf"), _quad(first, "back"),
                              _quad(second, "back"), _quad(first, "leaf")))
        result = self.inspect(trace, [_door(4, y=440), _door(0)])
        self.assertEqual(result["status"], "matched")
        self.assertEqual([(d["slot"], d["ranges"]) for d in result["doors"]],
                         [(0, [[0, 2, 2], [0, 6, 2]]), (4, [[0, 0, 2], [0, 4, 2]])])
        # Changing navigation metadata does not change any assigned ranges.
        self.assertEqual(result, self.inspect(trace, [_door(0) | {"target": -1, "variant": 0},
                                                      _door(4, y=440) | {"target": 19}]))

    def test_layers_cross_draw_boundaries_and_use_recorded_camera(self):
        point = (213.5, 31)
        trace = _trace(_batch(_quad(point, "back", top=True)),
                       _batch(_quad(point, "leaf", top=True)))
        door = _door(1, x=320, y=400)
        result = self.inspect(trace, [door], scroll=(0, -182))
        self.assertEqual(result["doors"][0]["ranges"], [[0, 0, 2], [1, 0, 2]])
        self.assertEqual(self.inspect(trace, [door])["status"], "unresolved")

    def test_visibility_frame_and_crop_are_required(self):
        anchor = (46.5, 120)
        trace = _trace(_batch(_quad(anchor, "back"), _quad(anchor, "old_leaf")))
        self.assertEqual(self.inspect(trace, [_door(0, frame=0)])["status"], "matched")
        for frame in (1, -1, 3, True):
            with self.subTest(frame=frame):
                self.assertEqual(self.inspect(trace, [_door(0, frame=frame)])["doors"][0]["ranges"], [])
        trace = _trace(_batch(_quad(anchor, "back")))
        self.assertEqual(self.inspect(trace, [_door(0, frame=2)])["status"], "matched")
        self.assertEqual(self.inspect(trace, [_door(0, frame=1)])["status"], "unresolved")

    def test_small_displacement_is_not_a_rounding_residual(self):
        for shift, expected in ((0.00002, "matched"), (0.05, "unresolved")):
            point = (46.5 + shift, 120)
            trace = _trace(_batch(_quad(point, "back"), _quad(point, "leaf")))
            with self.subTest(shift=shift):
                self.assertEqual(self.inspect(trace, [_door(0)])["status"], expected)

    def test_unverified_color_or_opacity_does_not_match_a_plain_layer(self):
        anchor = (46.5, 120)
        trace = _trace(_batch(_quad(anchor, "back"), _quad(anchor, "leaf")))
        path = self.game / "resources/gfx/grid/door_synthetic.anm2"
        for key in ('.//RootAnimation/Frame', './/Frame[@XCrop="16"]'):
            for attr, value in (("AlphaTint", "0"), ("AlphaTint", "128"), ("RedTint", "0"),
                                ("GreenOffset", "1"), ("BlueTint", "NaN"), ("RedOffset", None)):
                root = ElementTree.fromstring(_animation())
                frame = root.find(key)
                if value is None:
                    del frame.attrib[attr]
                else:
                    frame.set(attr, value)
                ElementTree.ElementTree(root).write(path)
                with self.subTest(key=key, attr=attr, value=value):
                    result = self.inspect(trace, [_door(0)])
                    self.assertEqual(result["status"], "unresolved")
                    self.assertEqual(result["doors"][0]["ranges"], [])

    def test_indistinguishable_slots_and_duplicate_layers_are_unresolved(self):
        point = (46.5, 120)
        back, leaf = _quad(point, "back"), _quad(point, "leaf")
        trace = _trace(_batch(back, leaf))
        result = self.inspect(trace, [_door(0), _door(4)])
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual([door["ranges"] for door in result["doors"]], [[], []])
        partial = self.inspect(_trace(_batch(back)), [_door(0, frame=2), _door(4)])
        self.assertEqual([door["ranges"] for door in partial["doors"]], [[], []])
        for other_pass in (_batch(back), _batch(back, leaf, target=20)):
            duplicate = _trace(_batch(back, leaf), other_pass)
            self.assertEqual(self.inspect(duplicate, [_door(0)])["doors"][0]["ranges"], [])

    def test_unverified_projection_stays_unassigned(self):
        point = (46.5, 120)
        batch = _batch(_quad(point, "back"), _quad(point, "leaf"))
        trace = _trace(batch, (20, (780, 468), batch[2]))
        result = self.inspect(trace, [_door(0)])
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(result["unresolved_draws"], [1])
        self.assertEqual(result["doors"][0]["ranges"], [[0, 0, 2], [0, 2, 2]])

    def test_water_transfer_requires_two_complete_projections(self):
        direct = _batch(_quad((46.5, 120), "back"), _quad((46.5, 120), "leaf"))
        off = _batch(_quad((54, 143), "back"), _quad((54, 143), "leaf"),
                     viewport=(780, 468), target=20)
        transfer = {"source": 20, "target": 10, "draw": 1, "offset": [-7.5, -23.0]}
        # Synthetic stand-in for the floor module's already verified water pass.
        filler = _batch(_quad((1, 1), "back"), viewport=(1, 1))
        trace = _trace(off, filler, direct)
        with patch("isaacvision.controlled.room.floor.inspect_floor",
                   return_value={"status": "matched", "water_transfer": transfer}):
            result = self.inspect(trace, [_door(0)])
            self.assertEqual(result["doors"][0]["ranges"], [
                [0, 0, 2], [0, 2, 2], [2, 0, 2], [2, 2, 2]])
            self.assertEqual(result["status"], "matched")
            self.assertEqual(self.inspect(_trace(off, direct), [_door(0)])["status"], "unresolved")
            partial = _trace((20, off[1], off[2][:6]), filler, direct)
            self.assertEqual(self.inspect(partial, [_door(0)])["doors"][0]["ranges"], [])
            transfer["offset"] = [0, 0]
            self.assertEqual(self.inspect(trace, [_door(0)])["status"], "unresolved")

    def test_projected_outside_is_separate_from_a_dropped_visible_quad(self):
        trace = _trace(_batch(_quad((0, 0), "back"), viewport=(1, 1)))
        with patch("isaacvision.controlled.room.floor.inspect_floor", return_value={"status": "matched"}):
            result = self.inspect(trace, [_door(1, x=320, y=400)], scroll=(-338, -182))
            self.assertEqual(result["doors"][0]["status"], "outside_viewport")
            self.assertEqual(result["doors"][0]["ranges"], [])
            self.assertEqual(self.inspect(trace, [_door(0)])["status"], "unresolved")

    def test_rejects_unproven_upload_or_nonquad_or_inventory(self):
        point = (46.5, 120)
        back, leaf = _quad(point, "back"), _quad(point, "leaf")
        trace = _trace(_batch(back, leaf))
        for uploads in ({}, {_UPLOAD_KEY: [_TEXTURE_NAME, "gfx/other.png"]}):
            self.assertEqual(self.inspect(trace, [_door(0)], uploads=uploads)["doors"][0]["ranges"], [])
        self.assertEqual(self.inspect(trace, [_door(0)], draws=[])["status"], "unresolved")
        self.assertEqual(self.inspect(trace[:-1], [_door(0)], draws=[])["status"], "unresolved")
        broken = _trace(_batch(back[:3] * 2, leaf))
        self.assertEqual(self.inspect(broken, [_door(0)])["doors"][0]["ranges"], [])
        odd_first = _trace(_batch(back[:3], back, leaf))
        self.assertEqual(self.inspect(odd_first, [_door(0)])["doors"][0]["ranges"], [])
        self.assertEqual(self.inspect(trace, [_door(0), _door(0)])["doors"], [])
        self.assertEqual(self.inspect(trace, [_door(0) | {"x": float("nan")}])["status"], "unresolved")

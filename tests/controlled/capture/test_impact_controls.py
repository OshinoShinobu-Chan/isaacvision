"""Behavior tests for restricted impact requests and observation readback."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from isaacvision.controlled.capture import impact
from isaacvision.controlled.capture.game import (
    Game,
    _confirm_controls,
    check_room_controls,
    render_ordinal,
    validate_scene,
)
from isaacvision.controlled.planning.room_binding import START_EXPECTED

_TICKS = {
    1: (12,), 2: (6, 18), 3: (3, 4), 4: (10, 12), 5: (28,),
    6: (43, 50, 56), 7: (56, 58, 60), 8: (0,), 9: (0,),
}
_FROZEN = {8: 99, 9: 119}
_ITEMS = {1: 33, 2: 441, 3: 483}
_PIXELS = bytes(854 * 480 * 3)
_TOKEN = "c" * 64


def _scene(**changes):
    return {"seed": 12345, "stage": None, "room": None, "expected": None,
            "commands": [], "tick": 0} | changes


def _fresh(event, **changes):
    return _scene(seed=1234567, expected=dict(START_EXPECTED),
                  commands=[f"impact {event}"], tick=_TICKS[event][0]) | changes


def _room(event, **changes):
    return _scene(
        seed=196093499, stage="1", room="d.36",
        expected={"type": 1, "variant": 36, "subtype": 0, "shape": 1,
                  "config_stage_id": 1},
        commands=[f"impact {event}"], tick=_TICKS[event][0],
    ) | changes


def _entities(event):
    seed = 1234567
    player = {"type": 1, "variant": 0, "subtype": 0, "visible": True,
              "init_seed": 1,
              "animation": "PickupWalkDown" if event in (1, 3, 4) else "WalkDown"}
    entities = [player]
    if event == 2:
        entities.append({"type": 7, "variant": 6, "subtype": 0, "visible": True,
                         "init_seed": 1, "animation": "LargeRedLaser"})
    elif event == 6:
        entities.append({"type": 27, "variant": 0, "subtype": 0, "visible": True,
                         "init_seed": seed + 3, "animation": "Shoot"})
    elif event == 7:
        entities.append({"type": 262, "variant": 0, "subtype": 0, "visible": True,
                         "init_seed": seed + 3, "animation": "FireRing"})
    elif event in _FROZEN:
        entities.extend([
            {"type": 3, "variant": 24, "subtype": 0, "visible": True,
             "init_seed": 2, "animation": "FloatDown"},
            {"type": 3, "variant": 64, "subtype": 0, "visible": True,
             "init_seed": 3, "animation": "FloatDown"},
            {"type": 3, "variant": 102, "subtype": 0, "visible": False,
             "init_seed": 4, "animation": "FloatDown"},
        ])
    return entities


def _obs(event, **changes):
    frozen = event in _FROZEN
    tick = _TICKS[event][0]
    item = _ITEMS.get(event, 0)
    obs = {
        "impact": event, "tick": tick, "frame": 75 + tick,
        "render_ordinal": _FROZEN.get(event, 2),
        "paused": frozen, "player_dead": False, "spawned": [], "hud_visible": True,
        "controls_enabled": True, "accepts_controls": True,
        "seed": 1234567, "room_frame": 75 if frozen else 75 + tick,
        "entities": _entities(event),
        "hud": {
            "character": 0, "coins": 0, "keys": 0, "bombs": 1,
            "trinkets": [0, 0],
            "pockets": [{"card": 0, "pill": 0} for _ in range(4)],
            "active": [{"item": i, "charge": 0} for i in (item, 0, 0, 0)],
        },
        "curses": 0, "players": 1, "greedy": False, "hud_offset": 1,
        "type": 1, "variant": 2, "subtype": 0, "shape": 1,
        "config_stage_id": 0, "room_index": 0x54,
    }
    return obs | changes


def _entities_with(event, mutate):
    obs = _obs(event)
    obs["entities"] = mutate(copy.deepcopy(obs["entities"]))
    return obs


class _ImpactRequestTests(unittest.TestCase):
    """Validate restricted scene requests for each native impact event."""

    def test_supported_events_ticks_and_seed_bounds(self):
        for event, ticks in _TICKS.items():
            for tick in ticks:
                with self.subTest(event=event, tick=tick):
                    validate_scene(_fresh(event, tick=tick))
            self.assertEqual(render_ordinal([f"impact {event}"]),
                             _FROZEN.get(event, 2))
            if event in _FROZEN:
                with self.subTest(event=event), self.assertRaises(ValueError):
                    validate_scene(_room(event))
            else:
                validate_scene(_room(event))
        validate_scene(_room(1, seed=2**31 - 132))
        with self.assertRaises(ValueError):
            validate_scene(_room(1, seed=2**31 - 131))

    def test_rejects_bad_tick_combinations_unknown_events_and_controls(self):
        cases = [
            ("wrong tick", _fresh(1, tick=11)),
            ("late tick", _fresh(1, tick=13)),
            ("other event tick", _fresh(2, tick=7)),
            ("frozen nonzero tick", _fresh(8, tick=12)),
            ("bool tick", _fresh(1, tick=True)),
            ("curse mix", _fresh(1, commands=["impact 1", "curse 0"])),
            ("overlay mix", _fresh(1, commands=["impact 1", "overlay 1"])),
            ("render mix", _fresh(1, commands=["render 1", "impact 1"])),
            ("spawn mix", _fresh(1, commands=["impact 1",
                                              "spawn 9.0.0 100 100 0 0"])),
            ("duplicate impact", _fresh(1, commands=["impact 1", "impact 1"])),
            ("unknown event zero", _fresh(1, commands=["impact 0"])),
            ("unknown event ten", _fresh(1, commands=["impact 10"])),
            ("missing event", _fresh(1, commands=["impact"])),
            ("negative event", _fresh(1, commands=["impact -1"])),
            ("padded event", _fresh(1, commands=["impact 01"])),
            ("case-sensitive control", _fresh(1, commands=["Impact 1"])),
            ("fresh seed", _fresh(1, seed=1234568)),
            ("fresh stage", _fresh(1, stage="1")),
            ("fresh expected", _fresh(1, expected=None)),
            ("destination stage", _room(1, stage=None)),
            ("destination frozen 8", _room(8)),
            ("destination frozen 9", _room(9)),
            ("destination expected", _room(1, expected=None)),
            ("missing config stage", _room(1, expected={
                "type": 1, "variant": 36, "subtype": 0, "shape": 1})),
            ("wrong shape", _room(1, expected={
                "type": 1, "variant": 36, "subtype": 0, "shape": 2,
                "config_stage_id": 1})),
            ("wrong type", _room(1, expected={
                "type": 2, "variant": 36, "subtype": 0, "shape": 1,
                "config_stage_id": 1})),
            ("variant mismatch", _room(1, expected={
                "type": 1, "variant": 35, "subtype": 0, "shape": 1,
                "config_stage_id": 1})),
            ("seed above bound", _room(1, seed=2**31 - 131)),
        ]
        for name, scene in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                validate_scene(scene)


class _ImpactObservationTests(unittest.TestCase):
    """Check observation binding, actors, poses, clocks and controls."""

    def test_all_supported_observations_and_event_binding_controls(self):
        for event in _TICKS:
            with self.subTest(event=event):
                obs = _obs(event)
                impact.check_observation(obs, event)
                check_room_controls(obs, {"impact": event})
                _confirm_controls(obs, {"impact": event})
        plain = _obs(1)
        del plain["impact"]
        impact.check_observation(plain, None)
        check_room_controls(plain, {})
        for event, controls in ((2, {"impact": 1}), (1, {"impact": 2}),
                                (1, {})):
            with self.subTest(event=event, controls=controls), \
                    self.assertRaises(ValueError):
                check_room_controls(_obs(event), controls)
        with self.assertRaises(ValueError):
            check_room_controls(plain, {"impact": 1})
        with self.assertRaises(ValueError):
            impact.check_observation(_obs(1), None)

    def test_rejects_wrong_tick_clock_overlay_and_frozen_state(self):
        room = _obs(1, room_index=-3, room_frame=27, seed=196093499)
        impact.check_observation(room, 1)
        with self.assertRaises(ValueError):
            impact.check_observation(room | {"room_frame": 87}, 1)
        bad_event_1 = (
            {"frame": 87.0}, {"seed": 1234567.0},
            {"seed": 0}, {"room_frame": 28}, {"door_setup": 0}, {"view_index": 1},
            {"volley_tick": 8}, {"hud": _obs(1)["hud"] | {"character": 25}},
            {"room_index": True}, {"greedy": True}, {"players": True}, {"curses": 1},
            {"tick": 11}, {"tick": True}, {"tick": 12.0},
            {"frame": 86}, {"frame": 88}, {"render_ordinal": 1},
            {"render_ordinal": 41}, {"render_ordinal": True},
            {"render_ordinal": 2.0}, {"paused": True}, {"paused": 1},
            {"paused": None}, {"player_dead": True}, {"player_dead": 0},
            {"spawned": [{"type": 9}]}, {"overlay": 1}, {"overlay": None},
            {"entities": []}, {"entities": ["bad"]},
            {"entities": [{"type": 1}]},
        )
        for change in bad_event_1:
            with self.subTest(event=1, change=change), self.assertRaises(ValueError):
                impact.check_observation(_obs(1) | change, 1)
        bad_event_8 = (
            {"room_frame": 75.0}, {"seed": 1234567.0},
            {"render_ordinal": 2}, {"render_ordinal": 119},
            {"render_ordinal": 99.0}, {"paused": False}, {"paused": 1},
            {"paused": None}, {"seed": 1234568}, {"seed": True},
            {"room_frame": 74}, {"room_frame": True}, {"room_frame": None},
        )
        for change in bad_event_8:
            with self.subTest(event=8, change=change), self.assertRaises(ValueError):
                impact.check_observation(_obs(8) | change, 8)
        with self.assertRaises(ValueError):
            impact.check_observation(_obs(9, render_ordinal=99), 9)
        for event in (0, 10, True, "1"):
            with self.subTest(event=event), self.assertRaises(ValueError):
                impact.check_observation(_obs(1), event)

    def test_rejects_missing_or_ambiguous_actors_and_wrong_poses(self):
        def drop(kind, variant):
            return lambda entities: [
                e for e in entities
                if not (e["type"] == kind and e["variant"] == variant)
            ]

        def duplicate(kind, variant, **changes):
            def mutate(entities):
                target = next(e for e in entities
                              if e["type"] == kind and e["variant"] == variant)
                entities.append(target | changes)
                return entities
            return mutate

        def edit(kind, variant, **changes):
            def mutate(entities):
                target = next(e for e in entities
                              if e["type"] == kind and e["variant"] == variant)
                target.update(changes)
                return entities
            return mutate

        cases = [
            (1, drop(1, 0)), (1, duplicate(1, 0)),
            (1, edit(1, 0, visible=False)),
            (6, edit(27, 0, init_seed=1234570.0)),
            (8, edit(3, 64, visible=False)),
            (1, edit(1, 0, subtype=1)),
            (1, edit(1, 0, animation="WalkDown")),
            (3, edit(1, 0, animation="Idle")),
            (4, edit(1, 0, animation="PickupWalkUp")),
            (2, drop(7, 6)), (2, duplicate(7, 6)),
            (2, edit(7, 6, subtype=1)),
            (2, edit(7, 6, visible=False)),
            (2, edit(7, 6, animation="RedLaser")),
            (6, drop(27, 0)), (6, duplicate(27, 0)),
            (6, edit(27, 0, subtype=1)),
            (6, edit(27, 0, visible=False)),
            (6, edit(27, 0, animation="Idle")),
            (6, edit(27, 0, animation="Spit")),
            (7, drop(262, 0)), (7, duplicate(262, 0)),
            (7, edit(262, 0, visible=False)),
            (7, edit(262, 0, animation="Idle")),
            (7, edit(262, 0, animation="Shoot")),
            (7, edit(262, 0, animation="Spit")),
            (8, drop(3, 102)), (8, edit(3, 102, visible=True)),
            (9, drop(3, 24)), (9, drop(3, 64)),
            (9, edit(3, 24, subtype=1)),
            (9, duplicate(3, 64)),
        ]
        for event, mutate in cases:
            with self.subTest(event=event, mutate=mutate), \
                    self.assertRaises(ValueError):
                impact.check_observation(_entities_with(event, mutate), event)
        for mutation in (
            {"seed": 1234568}, {"seed": True}, {"seed": "1234567"},
        ):
            with self.subTest(event=6, change=mutation), \
                    self.assertRaises(ValueError):
                impact.check_observation(_obs(6) | mutation, 6)
        with self.assertRaises(ValueError):
            impact.check_observation(
                _entities_with(6, edit(27, 0, init_seed=1234571)), 6,
            )
        with self.assertRaises(ValueError):
            impact.check_observation(
                _entities_with(7, edit(262, 0, init_seed=None)), 7,
            )

    def test_rejects_wrong_active_item_and_hud_readback(self):
        for event in (4, 5):
            obs = _obs(event)
            for change in ({"pockets": []}, {"pockets": [{"pill": 0, "card": 52}] * 4},
                           {"active": []}, {"trinkets": [0, True]}, {"bombs": True}):
                with self.subTest(event=event, change=change), self.assertRaises(ValueError):
                    impact.check_observation(obs | {"hud": obs["hud"] | change}, event)
        for event, item in _ITEMS.items():
            bad = [
                _obs(event) | {"hud": None},
                _obs(event) | {"hud": {**_obs(event)["hud"], "active": []}},
                _obs(event) | {"hud": {**_obs(event)["hud"], "active": [None]}},
                _obs(event) | {"hud": {
                    **_obs(event)["hud"],
                    "active": [{"item": item + 1}, {"item": 0}, {"item": 0}],
                }},
            ]
            for obs in bad:
                with self.subTest(event=event, item=item), \
                        self.assertRaises(ValueError):
                    impact.check_observation(obs, event)


class _ImpactCaptureTests(unittest.TestCase):
    """Exercise capture request/readback wiring with patched game I/O."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.source = root / "source"
        self.scratch = root / "scratch"
        self.gl = root / "gl"
        self.wine = root / "wine"
        for folder in (self.source, self.scratch, self.gl):
            folder.mkdir()
        self.wine.touch()
        log = root / "log.txt"
        log.write_bytes(b"")
        self.game = Game(self.source, self.wine, self.scratch,
                         extra_env={"IV_GL_DIR": str(self.gl)})
        self.game._mailbox = root / "save1.dat"
        self.game._window = 37
        self.game._stack = Mock()
        self.game._scratch = self.scratch
        self.game._env = {}
        self.game.log_path = log
        self.game._identities = {
            "active": set(), "collectible": set(),
            "trinket": set(), "card": set(),
        }
        self.enterContext(patch.object(self.game, "_alive"))

    def test_capture_sends_impact_request_and_accepts_readback(self):
        sent = []
        with (
            patch("isaacvision.controlled.capture.game.secrets.token_hex",
                  return_value=_TOKEN),
            patch.object(self.game, "_send", side_effect=sent.append),
            patch.object(self.game, "_receive", return_value=_obs(1)),
            patch.object(self.game, "_focus", return_value=37),
            patch("isaacvision.controlled.capture.game.subprocess.run",
                  return_value=SimpleNamespace(stdout=_PIXELS)),
        ):
            pixels, obs = self.game.capture(_fresh(1))
        self.assertEqual(pixels, _PIXELS)
        self.assertEqual(obs["binding"], "unbound")
        self.assertEqual(obs["bind_token"], _TOKEN)
        self.assertEqual(sent, [
            f"Q {_TOKEN} 1234567 - - 12 1\nimpact 1\n".encode("ascii"),
            b"ACK",
        ])

    def test_capture_rejects_mismatched_readback_and_still_acks(self):
        sent = []
        with (
            patch("isaacvision.controlled.capture.game.secrets.token_hex",
                  return_value=_TOKEN),
            patch.object(self.game, "_send", side_effect=sent.append),
            patch.object(self.game, "_receive",
                         return_value=_obs(1, impact=2)),
            patch.object(self.game, "_focus", return_value=37),
            patch("isaacvision.controlled.capture.game.subprocess.run",
                  return_value=SimpleNamespace(stdout=_PIXELS)),
            self.assertRaisesRegex(ValueError, "unconfirmed impact event"),
        ):
            self.game.capture(_fresh(1))
        self.assertEqual(sent[-1], b"ACK")

    def test_capture_rejects_invalid_request_before_sending(self):
        with patch.object(self.game, "_send") as send, \
                patch.object(self.game, "_receive") as receive, \
                self.assertRaises(ValueError):
            self.game.capture(_fresh(1, tick=11))
        send.assert_not_called()
        receive.assert_not_called()
        plain = Game(self.source, self.wine, self.scratch)
        plain._stack = Mock()
        plain._identities = dict(self.game._identities)
        plain._scratch = self.scratch
        plain._env = {}
        with patch.object(plain, "_send") as send, \
                self.assertRaisesRegex(ValueError, "private EGL"):
            plain.capture(_fresh(1))
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()

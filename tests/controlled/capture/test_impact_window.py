"""Regression tests for impact window clocks, selection and visual-change gates."""

from __future__ import annotations

import copy
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.capture import impact, window
from isaacvision.controlled.io import canonical, digest
from tests.controlled.capture.test_impact_controls import _obs


def _at(obs, *, x=200, y=200):
    obs = copy.deepcopy(obs)
    kind = impact._ENEMIES[obs["impact"]][0] if obs["impact"] in impact._ENEMIES else 1
    for entity in obs["entities"]:
        if entity["type"] == kind and entity["variant"] == 0:
            entity.update(screen_x=x, screen_y=y)
    return obs


def _origin(event, *, x=200, y=200):
    obs = _at(_obs(event), x=x, y=y)
    del obs["impact"]
    obs.update(tick=-1, frame=74, room_frame=74, render_ordinal=2, paused=False)
    return obs


def _frame(value=40):
    return np.full((480, 854, 3), value, dtype=np.uint8)


class _WindowTests(unittest.TestCase):
    """Exercise window clocks, unique impact selection and rejected sequences."""

    def setUp(self):
        self.token = "1" * 64
        self.enterContext(patch.multiple(
            window, PIXELS=64, iv480=lambda raw, width, height: bytes(raw)))

    def _write(self, folder, index, reply, *, event=None, obs_change=None):
        frozen = event in impact.FROZEN
        elapsed, ordinal = index // 2 - 1, index % 2 + 1
        if frozen and index >= 2:
            elapsed, ordinal = 0, index - 1
        obs = {k: v for k, v in reply.items()
               if k not in ("binding", "bind_token", "gl_markers_logged")}
        obs.update(
            frame=75 + elapsed, tick=elapsed, render_ordinal=ordinal,
            room_frame=reply["room_frame"] - reply["tick"] + elapsed,
            players=1, greedy=False,
        )
        if event is not None and elapsed < 0:
            obs.pop("impact", None)
            obs["paused"] = False
        if obs_change:
            obs.update(obs_change)
        payload = canonical(obs)
        raw = bytes([index % 256]) * window.PIXELS
        data = (
            b"IVW1" + self.token.encode() + struct.pack("<Q", index + 1)
            + payload + struct.pack("<I", len(payload)) + b"F\0\0\0"
            + struct.pack("<Q", 1000 + index) + raw
        )
        (folder / f"{self.token}-{index:03d}").write_bytes(data)

    def _fixture(self, folder, *, tick=1, event=None):
        if event is None:
            reply = {
                "bind_token": self.token, "tick": tick, "seed": 9, "curses": 2,
                "room_frame": 80 + tick, "players": 1, "greedy": False,
                "frame": 75 + tick, "render_ordinal": 2,
            }
            count = 2 * (tick + 2)
        else:
            reply = _obs(event) | {"bind_token": self.token}
            count = (2 + impact.FROZEN[event] if event in impact.FROZEN
                     else 2 * (reply["tick"] + 2))
        for index in range(count):
            self._write(folder, index, reply, event=event)
        path = folder / f"{self.token}-{count - 1:03d}"
        rgb = window.iv480(path.read_bytes()[-window.PIXELS:], 854, 480)
        return reply, rgb

    def test_frozen_clocks_keep_only_the_final_presentation(self):
        for event, clock in ((8, 99), (9, 119)):
            with self.subTest(event=event), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                reply, rgb = self._fixture(folder, event=event)
                with (patch.dict(impact.CUTSCENE_RGB, {event: digest(rgb)}),
                      patch.object(impact, "_check_reference_pixels") as verify):
                    rows = window.presentations(
                        folder, reply, rgb, commands=[f"impact {event}"])
                verify.assert_called_once()
                self.assertEqual(len(rows), 2 + clock)
                self.assertEqual(
                    [(row["tick"], row["render"]) for row in rows[:2]],
                    [(-1, 1), (-1, 2)],
                )
                self.assertEqual(
                    [(row["tick"], row["render"]) for row in rows[2:]],
                    [(0, ordinal) for ordinal in range(1, clock + 1)],
                )
                self.assertEqual(
                    [i for i, row in enumerate(rows) if row["selected"]],
                    [len(rows) - 1],
                )
                self.assertEqual(list(folder.iterdir()), [])

    def test_ordinary_window_keeps_both_render_ordinals(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            reply, rgb = self._fixture(folder, tick=1)
            rows = window.presentations(folder, reply, rgb)
            self.assertEqual(
                [(row["tick"], row["render"]) for row in rows],
                [(-1, 1), (-1, 2), (0, 1), (0, 2), (1, 1), (1, 2)],
            )
            self.assertEqual(
                [row["selected"] for row in rows],
                [False, False, True, True, True, True],
            )

    def test_rejects_wrong_clock_missing_frame_and_wrong_trigger(self):
        for name, index, change, message in (
            ("clock", 2, {"tick": 1}, "window clock"),
            ("ordinal", 100, {"render_ordinal": 98}, "window clock"),
            ("trigger", 2, {"impact": 9}, "changed trigger"),
        ):
            with self.subTest(fault=name), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                reply, rgb = self._fixture(folder, event=8)
                self._write(folder, index, reply, event=8, obs_change=change)
                with patch.dict(impact.CUTSCENE_RGB, {8: digest(rgb)}), \
                        self.assertRaisesRegex(ValueError, message):
                    window.presentations(folder, reply, rgb, commands=["impact 8"])
        with self.subTest(fault="missing"), TemporaryDirectory() as tmp:
            folder = Path(tmp)
            reply, rgb = self._fixture(folder, event=8)
            (folder / f"{self.token}-050").unlink()
            with patch.dict(impact.CUTSCENE_RGB, {8: digest(rgb)}), \
                    self.assertRaisesRegex(ValueError, "missing or extra"):
                window.presentations(folder, reply, rgb, commands=["impact 8"])

    def test_rejects_window_without_enemy_idle_baseline(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            reply, rgb = self._fixture(folder, event=6)
            with self.assertRaisesRegex(ValueError, "missing stable impact reference"):
                window.presentations(folder, reply, rgb, commands=["impact 6"])

    def test_rejects_corrupt_pretrigger_state_before_selecting_a_frozen_pose(self):
        for change in ({"entities": []}, {"player_dead": True}, {"hud": None}, {"hud_visible": False}):
            with self.subTest(change=change), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                reply, rgb = self._fixture(folder, event=8)
                self._write(folder, 1, reply, event=8, obs_change=change)
                with patch.dict(impact.CUTSCENE_RGB, {8: digest(rgb)}), self.assertRaises(ValueError):
                    window.presentations(folder, reply, rgb, commands=["impact 8"])

    def test_bomb_window_confirms_trigger_order_identity_and_spawn_pose(self):
        bomb = {"type": 4, "variant": 0, "subtype": 0, "init_seed": 12, "x": 220, "y": 240, "vx": 0, "vy": 0}
        for index, change in ((0, {}), (2, {"init_seed": 11}), (3, {"x": 200}), (4, {"type": 5})):
            with self.subTest(index=index, change=change), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                reply, rgb = self._fixture(folder)
                reply["spawned"] = [bomb]
                for n in range(6):
                    spawned = [bomb | change] if n == index else ([] if n < 2 else [bomb])
                    self._write(folder, n, reply, obs_change={"spawned": spawned})
                with self.assertRaises(ValueError):
                    window.presentations(folder, reply, rgb, commands=["spawn 4.0.0 220 240"])


class _BaselineTests(unittest.TestCase):
    """Check when a window may establish its visual-impact reference."""

    def test_flat_reference_is_rejected_even_with_the_correct_counter_mask(self):
        obs = _origin(1)
        with self.assertRaisesRegex(ValueError, "reference HUD"):
            impact._check_reference_pixels(obs, _frame(40).tobytes())
        with (patch.object(impact, "digest", return_value=(
                "3cbb1bb93d0e007fe20c2ac4b90940f1945c61d315a9d900a9befdbca3423439")),
              self.assertRaisesRegex(ValueError, "player detail")):
            impact._check_reference_pixels(obs, _frame(40).tobytes())

    def test_accepts_only_pretrigger_or_idle_enemy_baselines(self):
        before1 = _origin(1)
        self.assertTrue(impact.baseline(1, before1))
        self.assertFalse(impact.baseline(1, before1 | {"render_ordinal": 1}))
        self.assertFalse(impact.baseline(1, _obs(1)))
        before8 = _origin(8)
        self.assertTrue(impact.baseline(8, before8))
        self.assertFalse(impact.baseline(8, _obs(8)))

        idle = _obs(6, tick=50, frame=125, room_frame=125)
        enemy = next(e for e in idle["entities"] if e["type"] == 27)
        enemy["animation"] = "Idle"
        self.assertTrue(impact.baseline(6, idle))
        self.assertFalse(impact.baseline(6, idle | {"render_ordinal": 1}))
        self.assertFalse(impact.baseline(6, idle | {"tick": 19, "room_frame": 94, "frame": 94}))
        enemy["animation"] = "Shoot"
        self.assertFalse(impact.baseline(6, idle))

    def test_rejects_changed_trigger_pause_spawn_and_enemy_identity(self):
        post1 = _obs(1)
        no_trigger = {k: v for k, v in post1.items() if k != "impact"}
        cases = (
            (1, _origin(1) | {"impact": 1}),
            (1, no_trigger),
            (1, post1 | {"impact": 2}),
            (1, _origin(1) | {"paused": True}),
            (1, _origin(1) | {"overlay": 1}),
            (1, _origin(1) | {"spawned": [{}]}),
            (8, _obs(8) | {"paused": False}),
            (8, _origin(8) | {"paused": True}),
        )
        for event, obs in cases:
            with self.subTest(event=event, obs=obs), self.assertRaises(ValueError):
                impact.baseline(event, obs)
        idle = _obs(6, tick=50, frame=125, room_frame=125)
        enemy = next(e for e in idle["entities"] if e["type"] == 27)
        enemy.update(animation="Idle", init_seed=1234571)
        with self.assertRaisesRegex(ValueError, "enemy identity"):
            impact.baseline(6, idle)


class _ChangeTests(unittest.TestCase):
    """Check synthetic local and full-screen impact change decisions."""

    def setUp(self):
        # These artificial backgrounds isolate the difference filter.
        self.enterContext(patch.object(impact, "_check_reference_pixels"))

    def test_local_change_accepts_obvious_and_rejects_weak_or_shifted(self):
        origin = _origin(1)
        obs = _at(_obs(1))
        prior = _frame(40)
        before = prior.tobytes()

        good = prior.copy()
        impact._region(good, obs, 1, 64)[10:60, 20:80] = (200, 140, 90)
        impact.check_change(1, (origin, before), obs, good.tobytes())

        with self.assertRaisesRegex(ValueError, "missing stable impact reference"):
            impact.check_change(1, None, obs, good.tobytes())
        with self.assertRaisesRegex(ValueError, "invalid or identical"):
            impact.check_change(1, (_obs(1), before), obs, good.tobytes())
        with self.assertRaisesRegex(ValueError, "invalid or identical"):
            impact.check_change(1, (origin, before), obs, before)
        with self.assertRaisesRegex(ValueError, "invalid or identical"):
            impact.check_change(
                1, (origin, before), obs | {"seed": obs["seed"] + 1}, good.tobytes())

        slight = prior.copy()
        impact._region(slight, obs, 1, 64)[10:20, 20:30] = (200, 200, 200)
        with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
            impact.check_change(1, (origin, before), obs, slight.tobytes())

        moved_obs = _at(_obs(1), x=210, y=210)
        moved_prior = _frame(40)
        moved = _frame(40)
        impact._region(moved_prior, origin, 1, 64)[10:110, 10:90] = (200, 200, 200)
        impact._region(moved, moved_obs, 1, 64)[10:110, 10:90] = (200, 200, 200)
        with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
            impact.check_change(
                1, (origin, moved_prior.tobytes()), moved_obs, moved.tobytes())

        bright = np.clip(prior.astype(np.int16) + 50, 0, 255).astype(np.uint8)
        bright[::9, ::9] = 108
        with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
            impact.check_change(1, (origin, before), obs, bright.tobytes())

    def test_full_screen_changes_reject_flashes_and_accept_obvious(self):
        origin2, obs2 = _origin(2), _obs(2)
        prior2 = _frame(90)
        before2 = prior2.tobytes()
        beam = prior2.copy()
        beam[200:, 340:520] = (240, 40, 40)
        impact.check_change(2, (origin2, before2), obs2, beam.tobytes())
        flash2 = np.clip(prior2.astype(np.int16) + 100, 0, 255).astype(np.uint8)
        with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
            impact.check_change(2, (origin2, before2), obs2, flash2.tobytes())
        weak2 = prior2.copy()
        weak2[:10] = (240, 40, 40)
        with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
            impact.check_change(2, (origin2, before2), obs2, weak2.tobytes())
        for color in ((240, 40, 40), (255, 180, 180)):
            solid = _frame(color)
            with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
                impact.check_change(2, (origin2, before2), obs2, solid.tobytes())
        for region in (np.s_[:120], np.s_[:, :250], np.s_[::2, ::2]):
            fake = prior2.copy()
            fake[region] = (240, 40, 40)
            with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
                impact.check_change(2, (origin2, before2), obs2, fake.tobytes())

        origin3, obs3 = _origin(3), _obs(3)
        prior3 = _frame(60)
        before3 = prior3.tobytes()
        blast = prior3.copy()
        blast[65:420, 130:680] = (230, 180, 205)
        blast[145:340, 245:595] = (240, 240, 240)
        impact.check_change(3, (origin3, before3), obs3, blast.tobytes())
        uniform = _frame(230)
        with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
            impact.check_change(3, (origin3, before3), obs3, uniform.tobytes())
        with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
            impact.check_change(3, (origin3, before3), obs3, _frame((255, 180, 180)).tobytes())
        weak3 = prior3.copy()
        weak3[:10] = (230, 180, 205)
        with self.assertRaisesRegex(ValueError, "insufficient visual impact"):
            impact.check_change(3, (origin3, before3), obs3, weak3.tobytes())

    def test_frozen_change_requires_known_cutscene_image(self):
        origin, obs = _origin(8), _obs(8)
        with self.assertRaisesRegex(ValueError, "unknown cutscene image"):
            impact.check_change(8, (origin, b"before"), obs, b"after")
        with patch.dict(impact.CUTSCENE_RGB, {8: digest(b"after")}):
            impact.check_change(8, (origin, b"before"), obs, b"after")


if __name__ == "__main__":
    unittest.main()

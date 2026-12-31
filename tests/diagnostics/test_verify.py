"""The allowlist requires actual game receipts from two independent controls."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.bridge.actions import (
    BASE_ACTIONS,
    CANDIDATES,
    CTRL,
    DIRECTION_MASK,
    ESC,
    FUNCTION_MASK,
    KEYS,
    SPACE,
    E,
    Q,
    describe,
)
from isaacvision.bridge.protocol import game_seed
from isaacvision.config import load_config
from isaacvision.diagnostics import verified_actions, verify
from isaacvision.env.launch import GAME_SHA


def _episode(script, instance, number, pause_renders):
    segment = f"{instance}:{number + 2}"
    ready = number * 1000 + 2
    start = dict(
        run=number + 2,
        step=0,
        tick=10,
        seed=game_seed(12345),
        character=0,
        stage=1,
        room=84,
        x=1.0,
        y=2.0,
        vx=0.0,
        vy=0.0,
        red_hearts=6,
        soul_hearts=0,
        fire_direction=-1,
        clear=1,
        controls=1,
        queried=0,
        received=0,
        interim_queried=0,
        interim_received=0,
        present=number * 300 + 1,
        input_tick=0,
        pressed_queried=0,
        pressed_received=0,
        triggered_queried=0,
        triggered_received=0,
        buttons=0,
        bombs=2,
        active=0,
        charge=0,
        card=0,
        pill=0,
        paused=0,
        held_shoot=0,
        extra_animation=0,
        frozen_renders=0,
    )
    if script in verify.ITEM_SCRIPTS:
        start.update(active=34, charge=3, card=2)
    rows = []
    result = dict(segment=segment, start=start, ready_ns=ready, rows=rows)
    old = start
    for step, mask in enumerate(script, 1):
        state, transition = _state(old, step, mask, start["bombs"], pause_renders)
        if script in verify.ITEM_SCRIPTS:
            _inventory(state, old, script, step, mask)
        rows.append(
            dict(
                kind="step",
                instance=instance,
                segment=segment,
                source_ready_ns=ready,
                source_tick=old["tick"],
                source_present=old["present"],
                proposed=mask,
                selected=mask,
                dispatched=mask,
                received=mask,
                selected_ns=ready + 1,
                dispatched_ns=ready + 2,
                response_ns=ready + 3,
                ready_ns=ready + 4,
                state=state,
                paired=True,
                valid=True,
                dropped=0,
                intervening_renders=state["present"] - old["present"] - 1,
                terminated=False,
                truncated=False,
                identical_pixels=False,
                paused=bool(state["paused"]),
                **transition,
            )
        )
        ready, old = ready + 4, state
    return result


def _inventory(state, old, script, step, mask):
    if script == verify._DROP:
        state["card"] = 8 if step <= 60 else 0
        return
    if script == verify._CARDS:
        if step in (2, 5):
            state["card"] = 10 - old["card"]
        if step in (7, 35):
            state["card"] = 8 if step == 7 else 0
        active = 7 <= step < 25 or step >= 35
    else:
        state["charge"] = 3 if step == 1 else 0
        active = 2 <= step < 20
        if step == 5:
            state.update(present=state["present"] + 66, triggered_received=0, frozen_renders=66)
    state["extra_animation"] = int(active)
    if old["extra_animation"]:
        state["interim_queried"] = 15
        state["interim_received"] &= 15
    if active:
        state.update(queried=15, received=mask & 15, fire_direction=-1)
        state["pressed_queried"] &= ~240
        state["pressed_received"] &= ~240


def _state(old, step, mask, starting_bombs, pause_renders):
    if mask == ESC and not old["paused"]:
        edge = old["present"] + 2
        return (
            dict(
                old,
                step=step,
                present=edge + pause_renders,
                queried=0,
                interim_queried=0,
                interim_received=0,
                received=0,
                input_tick=0,
                pressed_queried=0,
                pressed_received=0,
                triggered_queried=0,
                triggered_received=0,
                buttons=0,
                held_shoot=0,
                paused=1,
            ),
            dict(transition="pause", escape_present=edge),
        )
    transition = {}
    if mask == ESC:
        transition = dict(transition="resume", escape_present=old["present"] + 1)
        mask = 0
    vx = {2: -1.0, 8: 1.0}.get(mask & 10, 0.0)
    vy = {1: -1.0, 4: 1.0}.get(mask & 5, 0.0)
    pressed = 240 | CTRL | SPACE
    triggered = CTRL | SPACE | Q
    if old["bombs"] == starting_bombs:
        triggered |= E
    edges = mask & triggered & ~old["buttons"]
    return (
        dict(
            old,
            step=step,
            tick=old["tick"] + 1,
            present=old["present"] + 2,
            queried=DIRECTION_MASK,
            interim_queried=DIRECTION_MASK,
            interim_received=old["received"],
            received=mask & DIRECTION_MASK,
            held_shoot=mask & 240,
            x=old["x"] + vx,
            y=old["y"] + vy,
            vx=vx,
            vy=vy,
            fire_direction={0: -1, 16: 1, 32: 0, 64: 3, 128: 2}[mask & 240],
            input_tick=old["tick"] + 1,
            pressed_queried=pressed,
            pressed_received=mask & pressed,
            triggered_queried=triggered,
            triggered_received=edges,
            buttons=mask & FUNCTION_MASK,
            frozen_renders=0,
            bombs=old["bombs"] - bool(edges & E),
            paused=0,
        ),
        transition,
    )


def _report(pause_renders):
    data = dict(
        task="compare",
        seed=12345,
        game_sha256=GAME_SHA,
        training_eligible=False,
        started_ns=1,
        finished_ns=100000,
        passed=True,
        actions=[dict(describe(mask), enabled=True) for mask in CANDIDATES],
    )
    for i, control in enumerate(("mod", "keyboard"), 1):
        instance = f"{i:032x}"
        metadata = dict(
            authorized=True,
            training_eligible=False,
            control=control,
            seed=12345,
            game_sha256=GAME_SHA,
            game="v1.7.9b.J835",
            platform="Linux/Wine",
            bindings=list(KEYS),
            size=[854, 480],
            frame_repeat=1,
            vsync=False,
            max_render_scale=1,
            pause_renders=pause_renders,
            software_rendering=True,
            lp_num_threads=6,
            sources={"current": "0123"},
            clock="monotonic_ns",
        )
        data[control] = dict(
            instance=instance,
            metadata=metadata,
            isolation=dict(display=f":{i}", prefix=f"isaacvision-{i}", port=10000 + i),
            episodes=[
                _episode(script, instance, n, pause_renders)
                for n, script in enumerate(verify.SCRIPTS)
            ],
        )
    return data


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "report.json"
        self.config = load_config(self._profile(854, 480))
        self.enterContext(patch.object(verify, "source_hashes", return_value={"current": "0123"}))

    def _profile(self, width, height):
        profile = self.path.parent / f"{width}x{height}.toml"
        profile.write_text(
            '[paths]\naction_report="report.json"\n'
            f"[display]\nwidth={width}\nheight={height}\nmax_render_scale=1\nvsync=false\n"
            "pause_renders=12\n"
            "[runtime]\nsoftware_rendering=true\nlp_num_threads=6\n"
        )
        return profile

    def _load(self, data):
        self.path.write_text(json.dumps(data, separators=(",", ":")))
        return verified_actions(self.path, config=self.config)

    def _report(self):
        return _report(self.config.display.pause_renders)

    def test_two_complete_controllers_enable_every_candidate(self):
        data = self._report()
        self.assertEqual(len(CANDIDATES), 721)
        self.assertEqual({mask for script in verify.SCRIPTS for mask in script}, set(CANDIDATES))
        self.assertTrue(
            all(
                script == (0, mask, mask, mask, 0, 0)
                for mask, script in zip(
                    BASE_ACTIONS, verify.SCRIPTS[: len(BASE_ACTIONS)], strict=True
                )
            )
        )
        self.assertEqual(self._load(data), CANDIDATES)
        self.assertLess(self.path.stat().st_size, verify.MAX_REPORT_BYTES)

    def test_matching_non_default_report_is_rejected_at_a_different_resolution(self):
        profile = self._profile(1280, 720)
        data = self._report()
        for control in ("mod", "keyboard"):
            data[control]["metadata"]["size"] = [1280, 720]
        self.path.write_text(json.dumps(data, separators=(",", ":")))
        self.assertEqual(verified_actions(config=profile), CANDIDATES)
        with self.assertRaisesRegex(ValueError, "size"):
            verified_actions(self.path, config=self.config)

    def test_bomb_combinations_cover_all_masks_and_release_before_knockback(self):
        masks = []
        for script in verify._COMBINATIONS:
            if script[1] & E:
                self.assertEqual((script[0], script[-1]), (0, 0))
                # J835's ordinary bomb starts at 45. At +45 ticks the same input
                # already gives different knockback velocities on repeated runs.
                self.assertLess(len(script) - 2, 45)
                masks.extend(script[1:-1])
        self.assertCountEqual(masks, [mask for mask in CANDIDATES if mask & E])

    def test_velocity_drift_is_still_rejected_and_identifies_the_step(self):
        data = self._report()
        script = next(s for s in verify._COMBINATIONS if s[1] & E)
        index = verify.SCRIPTS.index(script)
        rows = data["keyboard"]["episodes"][index]["rows"]
        rows[-1]["state"]["vx"] += 0.01
        with self.assertRaisesRegex(ValueError, f"episode {index + 1} step {len(rows)}.*vx"):
            verify.check_comparison(data, self.config)

    def test_positive_flags_cannot_override_inconsistent_evidence(self):
        data = self._report()
        control = data["mod"]
        metadata = control["metadata"]
        episode = control["episodes"][0]
        row = episode["rows"][0]
        state = row["state"]
        for target, key, value in (
            (data, "task", "other"),
            (data, "finished_ns", 1),
            (metadata, "authorized", False),
            (metadata, "training_eligible", True),
            (metadata, "sources", {"stale": "1"}),
            (metadata, "bindings", list(reversed(KEYS))),
            (metadata, "size", [480, 854]),
            (metadata, "max_render_scale", 2),
            (metadata, "vsync", True),
            (metadata, "pause_renders", 13),
            (metadata, "software_rendering", False),
            (metadata, "lp_num_threads", 1),
            (control["isolation"], "port", 10002),
            (control, "isolation", None),
            (episode["start"], "seed", "AAAA AAAA"),
            (episode["start"], "x", 3.0),
            (episode["start"], "run", 3),
            (episode, "rows", []),
            (row, "segment", "wrong"),
            (row, "instance", "a" * 32),
            (row, "selected_ns", 20),
            (row, "response_ns", 1),
            (row, "source_ready_ns", 0),
            (row, "source_present", 0),
            (row, "source_tick", 0),
            (row, "received", False),
            (row, "dispatched", 1),
            (row, "truncated", True),
            (row, "paused", 0),
            (row, "intervening_renders", 0),
            (state, "input_tick", 0),
            (state, "pressed_received", 16),
            (state, "queried", 0),
            (state, "received", 1),
            (state, "interim_received", 1),
            (state, "present", 4),
            (control["episodes"][-1]["rows"][0]["state"], "x", 3.0),
        ):
            with self.subTest(key=key), patch.dict(target, {key: value}):
                with self.assertRaises(ValueError):
                    verify.check_comparison(data, self.config)

    def test_report_result_must_match_recomputed_actions(self):
        data = self._report()
        for target, key, value in (
            (data, "passed", 1),
            (data["actions"][0], "enabled", 1),
            (data["actions"][0], "mask", 255),
        ):
            with self.subTest(key=key), patch.dict(target, {key: value}):
                with self.assertRaisesRegex(ValueError, "passed|actions differ"):
                    self._load(data)

    def test_both_controllers_must_actually_move_shoot_and_release(self):
        for mask, step, key, value in (
            (8, 3, "vx", 0.0),
            (16, 3, "fire_direction", -1),
            (16, 3, "fire_direction", 2),
            (16, -1, "fire_direction", 0),
        ):
            data = self._report()
            for control in ("mod", "keyboard"):
                episode = data[control]["episodes"][CANDIDATES.index(mask)]
                episode["rows"][step]["state"][key] = value
            with (
                self.subTest(mask=mask, step=step),
                self.assertRaisesRegex(ValueError, "movement|shooting"),
            ):
                verify.check_comparison(data, self.config)

    def test_missing_button_queries_do_not_count_as_confirmed_release(self):
        data = self._report()
        for control in ("mod", "keyboard"):
            data[control]["episodes"][0]["rows"][0]["state"]["pressed_queried"] = 0
        with self.assertRaisesRegex(ValueError, "pressed"):
            verify.check_comparison(data, self.config)

    def test_function_effects_and_engine_queries_must_match(self):
        data = self._report()
        state = data["keyboard"]["episodes"][0]["rows"][1]["state"]
        for key, value in (
            ("bombs", state["bombs"] + 1),
            ("active", 1),
            ("charge", 1),
            ("card", 1),
            ("pill", 1),
            ("pressed_queried", state["pressed_queried"] ^ CTRL),
            ("triggered_queried", state["triggered_queried"] ^ SPACE),
        ):
            with self.subTest(key=key), patch.dict(state, {key: value}):
                with self.assertRaisesRegex(
                    ValueError, "controller outcomes differ|missing .*queries"
                ):
                    verify.check_comparison(data, self.config)

    def test_item_evidence_must_show_real_switch_use_recovery_and_drop(self):
        for script, step, changes in (
            (verify._CARDS, 2, {"card": 2}),
            (verify._CARDS, 7, {"card": 2}),
            (verify._CARDS, 35, {"card": 8}),
            (verify._ACTIVE, 2, {"charge": 3}),
            (verify._ACTIVE, 5, {"triggered_received": Q}),
            (verify._ACTIVE, 5, {"frozen_renders": 65}),
            (verify._ACTIVE, 2, {"extra_animation": 0}),
            (verify._ACTIVE, 2, {"held_shoot": 0}),
            (verify._DROP, 61, {"card": 8}),
            (verify._DROP, 60, {"card": 0}),
        ):
            data = self._report()
            index = verify.SCRIPTS.index(script)
            for control in ("keyboard", "mod"):
                state = data[control]["episodes"][index]["rows"][step - 1]["state"]
                state.update(changes)
            with self.subTest(step=step, changes=changes), self.assertRaises(ValueError):
                verify.check_comparison(data, self.config)

    def test_held_function_buttons_alone_do_not_prove_an_engine_query(self):
        for button in (CTRL, SPACE, Q):
            data = self._report()
            index = verify.SCRIPTS.index((0, button, button, 0, button, 0))
            for control in ("mod", "keyboard"):
                for row in data[control]["episodes"][index]["rows"]:
                    state = row["state"]
                    for field in (
                        "pressed_queried",
                        "pressed_received",
                        "triggered_queried",
                        "triggered_received",
                    ):
                        state[field] &= ~button
            with self.subTest(button=button), self.assertRaises(ValueError):
                verify.check_comparison(data, self.config)

    def test_e_needs_starting_bombs_first_consumption_and_cooldown(self):
        data = self._report()
        index = verify.SCRIPTS.index((0, E, E, 0, E, 0))
        episode = data["mod"]["episodes"][index]
        first_press = episode["rows"][1]["state"]
        second_press = episode["rows"][4]["state"]
        for target, changes, error in (
            (episode["start"], {"bombs": 0}, "no bombs"),
            (first_press, {"bombs": episode["start"]["bombs"]}, "first E press"),
            (
                first_press,
                {
                    "triggered_queried": first_press["triggered_queried"] & ~E,
                    "triggered_received": 0,
                },
                "first E press",
            ),
            (second_press, {"bombs": first_press["bombs"] - 1}, "cooldown"),
            (
                second_press,
                {
                    "triggered_queried": second_press["triggered_queried"] | E,
                    "triggered_received": E,
                },
                "cooldown",
            ),
        ):
            with self.subTest(changes=changes), patch.dict(target, changes):
                with self.assertRaisesRegex(ValueError, error):
                    verify.check_comparison(data, self.config)

    def test_esc_requires_a_real_edge_and_separate_pause_and_resume_frames(self):
        data = self._report()
        index = verify.SCRIPTS.index((24, ESC, ESC, 0, ESC, ESC, 8, 0))
        _, paused, resumed, *_ = data["mod"]["episodes"][index]["rows"]
        for target, key, value, error in (
            (paused, "transition", "resume", "transition"),
            (paused, "escape_present", True, "escape_present"),
            (paused, "escape_present", paused["source_present"], "escape_present"),
            (paused, "escape_present", paused["escape_present"] + 1, "paused renders"),
            (paused["state"], "tick", paused["source_tick"] + 1, "frame pairing"),
            (paused["state"], "triggered_queried", E, "input receipts"),
            (paused["state"], "pressed_queried", SPACE, "input receipts"),
            (resumed, "escape_present", resumed["state"]["present"], "escape_present"),
            (resumed, "received", 0, "received"),
            (resumed["state"], "interim_queried", 0, "frame pairing"),
            (resumed["state"], "buttons", CTRL, "input receipts"),
        ):
            with self.subTest(key=key, value=value), patch.dict(target, {key: value}):
                with self.assertRaisesRegex(ValueError, error):
                    verify.check_comparison(data, self.config)

    def test_esc_frames_do_not_require_a_firing_direction(self):
        data = self._report()
        index = verify.SCRIPTS.index((24, ESC, ESC, 0, ESC, ESC, 8, 0))
        episode = data["mod"]["episodes"][index]
        episode["rows"][1]["state"]["fire_direction"] = 2
        episode["rows"][2]["state"]["fire_direction"] = 3
        self.assertEqual(len(verify.check_comparison(data, self.config)), len(CANDIDATES))

    def test_oversized_report_is_rejected_before_parsing(self):
        self.path.write_bytes(b" " * (verify.MAX_REPORT_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "exceeds 4 MiB"):
            verified_actions(self.path, config=self.config)

    def test_rejects_malformed_json(self):
        for text in ('{"passed": true, "passed": false}', '{"data": NaN}', '{"data": 1e999}', "{"):
            with self.subTest(text=text):
                self.path.write_text(text)
                with self.assertRaises(ValueError):
                    verified_actions(self.path, config=self.config)

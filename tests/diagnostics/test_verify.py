"""The allowlist requires actual game receipts from two independent controls."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.bridge.actions import CANDIDATES, KEYS, describe
from isaacvision.bridge.protocol import game_seed
from isaacvision.config import load_config
from isaacvision.diagnostics import verified_actions, verify
from isaacvision.env.launch import GAME_SHA


def _episode(script, instance, number):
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
    )
    rows = []
    result = dict(segment=segment, start=start, ready_ns=ready, rows=rows)
    old = start
    for step, mask in enumerate(script, 1):
        vx = {2: -1.0, 8: 1.0}.get(mask & 10, 0.0)
        vy = {1: -1.0, 4: 1.0}.get(mask & 5, 0.0)
        state = dict(
            old,
            step=step,
            tick=old["tick"] + 1,
            present=old["present"] + 2,
            queried=255,
            interim_queried=255,
            interim_received=old["received"],
            received=mask,
            x=old["x"] + vx,
            y=old["y"] + vy,
            vx=vx,
            vy=vy,
            fire_direction={0: -1, 16: 1, 32: 0, 64: 3, 128: 2}[mask & 240],
            input_tick=old["tick"] + 1,
            pressed_queried=240,
            pressed_received=mask & 240,
        )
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
                intervening_renders=1,
                terminated=False,
                truncated=False,
                identical_pixels=False,
            )
        )
        ready, old = ready + 4, state
    return result


def _report():
    data = dict(
        task="compare",
        seed=12345,
        game_sha256=GAME_SHA,
        training_eligible=False,
        started_ns=1,
        finished_ns=50000,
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
            software_rendering=True,
            lp_num_threads=6,
            sources={"current": "0123"},
            clock="monotonic_ns",
        )
        data[control] = dict(
            instance=instance,
            metadata=metadata,
            isolation=dict(display=f":{i}", prefix=f"isaacvision-{i}", port=10000 + i),
            episodes=[_episode(script, instance, n) for n, script in enumerate(verify.SCRIPTS)],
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
            "[runtime]\nsoftware_rendering=true\nlp_num_threads=6\n"
        )
        return profile

    def _load(self, data):
        self.path.write_text(json.dumps(data))
        return verified_actions(self.path, config=self.config)

    def test_two_complete_controllers_enable_all_45_actions(self):
        data = _report()
        self.assertEqual(sum(len(e["rows"]) for e in data["mod"]["episodes"]), 308)
        self.assertEqual(self._load(data), CANDIDATES)

    def test_matching_non_default_report_is_rejected_at_a_different_resolution(self):
        profile = self._profile(1280, 720)
        data = _report()
        for control in ("mod", "keyboard"):
            data[control]["metadata"]["size"] = [1280, 720]
        self.path.write_text(json.dumps(data))
        self.assertEqual(verified_actions(config=profile), CANDIDATES)
        with self.assertRaisesRegex(ValueError, "size"):
            verified_actions(self.path, config=self.config)

    def test_positive_flags_cannot_override_inconsistent_evidence(self):
        data = _report()
        control = data["mod"]
        metadata = control["metadata"]
        episode = control["episodes"][0]
        row = episode["rows"][0]
        state = row["state"]
        for target, key, value in (
            (data, "passed", 1),
            (data, "task", "other"),
            (data, "finished_ns", 1),
            (metadata, "authorized", False),
            (metadata, "training_eligible", True),
            (metadata, "sources", {"stale": "1"}),
            (metadata, "bindings", list(reversed(KEYS))),
            (metadata, "size", [480, 854]),
            (metadata, "max_render_scale", 2),
            (metadata, "vsync", True),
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
            (state, "input_tick", 0),
            (state, "pressed_received", 16),
            (state, "queried", 0),
            (state, "received", 1),
            (state, "interim_received", 1),
            (state, "present", 4),
            (control["episodes"][-1]["rows"][0]["state"], "x", 3.0),
            (data["actions"][0], "enabled", 1),
            (data["actions"][0], "mask", 255),
        ):
            with self.subTest(key=key), patch.dict(target, {key: value}):
                with self.assertRaises(ValueError):
                    self._load(data)

    def test_both_controllers_must_actually_move_shoot_and_release(self):
        for mask, step, key, value in (
            (8, 3, "vx", 0.0),
            (16, 3, "fire_direction", -1),
            (16, 3, "fire_direction", 2),
            (16, -1, "fire_direction", 0),
        ):
            data = _report()
            for control in ("mod", "keyboard"):
                episode = data[control]["episodes"][CANDIDATES.index(mask)]
                episode["rows"][step]["state"][key] = value
            with (
                self.subTest(mask=mask, step=step),
                self.assertRaisesRegex(ValueError, "movement|shooting"),
            ):
                self._load(data)

    def test_missing_button_queries_do_not_count_as_confirmed_release(self):
        data = _report()
        for control in ("mod", "keyboard"):
            data[control]["episodes"][0]["rows"][0]["state"]["pressed_queried"] = 0
        with self.assertRaisesRegex(ValueError, "pressed"):
            self._load(data)

    def test_rejects_malformed_json(self):
        for text in ('{"passed": true, "passed": false}', '{"data": NaN}', '{"data": 1e999}', "{"):
            with self.subTest(text=text):
                self.path.write_text(text)
                with self.assertRaises(ValueError):
                    verified_actions(self.path, config=self.config)

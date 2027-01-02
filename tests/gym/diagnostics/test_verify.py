"""The allowlist requires actual game receipts from two independent controls."""

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.gym.bridge.actions import (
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
from isaacvision.gym.bridge.protocol import game_seed
from isaacvision.gym.config import load_config
from isaacvision.gym.diagnostics import verified_actions, verify
from isaacvision.gym.diagnostics.runtime_identity import runtime_identity

_BASELINE = "a" * 64
_RUNTIME = dict(machine="aarch64", wine_sha256="b" * 64, wineserver_sha256="c" * 64)


def _proof(run, seed, tick, replica):
    return dict(
        players=1,
        character=0,
        difficulty=1,
        challenge=0,
        greed=0,
        controller=0,
        controls=1,
        paused=0,
        tick=tick,
        seed=seed,
        version="Binding of Isaac: Repentance v1.7.9b.J835",
        slot=1,
        storage="local",
        file="persistentgamedata1.dat",
        selection_line=27,
        new_run_line=45 + run,
        native_loads=2,
        chunks=11,
        run=run,
        unlocked=637,
        baseline_sha256=_BASELINE,
        instance=f"{replica:032x}",
        save_id=f"{replica:064x}",
        replica_sha256=f"{replica:064x}",
        saved_difficulty=int(run != 1),
        log_sha256=f"{replica * 1000 + run:064x}",
        log_bytes=2048 + 100 * run,
    )


def _episode(script, instance, number, pause_renders, replica):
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
        bombs=1,
        active=105,
        charge=6,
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
    result = dict(
        segment=segment,
        start=start,
        ready_ns=ready,
        admission=_proof(start["run"], start["seed"], start["tick"], replica),
        rows=rows,
    )
    if number == 0:
        result["cold_start"] = _proof(1, game_seed(replica), 18, replica)
    old = start
    for step, mask in enumerate(script, 1):
        state, transition = _state(old, step, mask, start["bombs"], pause_renders)
        if script in verify.ITEM_SCRIPTS:
            _inventory(state, old, script, step, mask)
        elif step >= 2 and script[1] & SPACE:
            state["charge"] = 0
            _animation(state, old, mask, step < 20)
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
    _animation(state, old, mask, active)


def _animation(state, old, mask, active):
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


def _report(pause_renders, runtime=_RUNTIME):
    data = dict(
        task="compare",
        seed=12345,
        training_eligible=False,
        started_ns=1,
        finished_ns=100000,
        passed=True,
        actions=[dict(describe(mask), enabled=True) for mask in CANDIDATES],
    )
    for i, control in enumerate(("mod", "keyboard"), 1):
        instance = f"{i:032x}"
        metadata = dict(
            training_eligible=False,
            control=control,
            seed=12345,
            game="v1.7.9b.J835",
            platform="Linux/Wine",
            runtime_identity=runtime.copy(),
            bindings=list(KEYS),
            size=[854, 480],
            frame_repeat=1,
            vsync=False,
            hide_minimap=False,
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
            isolation=dict(
                display=f":{i}", prefix=f"isaacvision-{i}", port=10000 + i, save_id=f"{i:064x}"
            ),
            episodes=[
                _episode(script, instance, n, pause_renders, i)
                for n, script in enumerate(verify.SCRIPTS)
            ],
        )
    return data


class SourceTests(unittest.TestCase):
    def test_socket_identity_does_not_follow_a_redirected_dependency(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        profile = root / "settings.toml"
        profile.write_text('[paths]\ngame_dir="game"\nluasocket="socket-module.dll"\n')
        cfg = load_config(profile)
        cloud_root = root / "synced"
        for directory, error in (
            (cloud_root, "personal cloud"),
            (cfg.paths.game_dir, "outside the game"),
        ):
            with self.subTest(directory=directory):
                directory.mkdir()
                target = directory / "original.dll"
                target.write_bytes(b"unrelated")
                cfg.paths.luasocket.symlink_to(target)
                try:
                    with patch.dict("os.environ", {"OneDrive": str(cloud_root)}):
                        with self.assertRaisesRegex(ValueError, error):
                            verify.source_hashes(cfg)
                finally:
                    cfg.paths.luasocket.unlink()


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "report.json"
        self.config = load_config(self._profile(854, 480))
        self.enterContext(patch.object(verify, "source_hashes", return_value={"current": "0123"}))
        self.runtime = self.enterContext(
            patch.object(verify, "runtime_identity", return_value=_RUNTIME)
        )

    def _profile(self, width, height):
        profile = self.path.parent / f"{width}x{height}.toml"
        profile.write_text(
            '[paths]\naction_report="report.json"\ngame_dir="game"\n'
            f"[display]\nwidth={width}\nheight={height}\nmax_render_scale=1\nvsync=false\n"
            "hide_minimap=false\n"
            "pause_renders=12\n"
            "[runtime]\nsoftware_rendering=true\nlp_num_threads=6\n"
            f'[admission]\nbaseline_file="not-a-real-save.dat"\nbaseline_sha256="{_BASELINE}"\n'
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

    def test_receipts_are_bound_to_the_runtime_of_both_controls(self):
        data = self._report()
        for key, wrong in (
            ("machine", "x86_64"),
            ("wine_sha256", "e" * 64),
            ("wineserver_sha256", "f" * 64),
            ("path", "/fixture/wine"),
        ):
            with (
                self.subTest(key=key),
                patch.dict(data["keyboard"]["metadata"]["runtime_identity"], {key: wrong}),
                self.assertRaisesRegex(ValueError, "keyboard metadata: .*runtime_identity"),
            ):
                verify.check_comparison(data, self.config)
        del data["mod"]["metadata"]["runtime_identity"]
        with self.assertRaisesRegex(ValueError, "mod metadata: .*runtime_identity"):
            verify.check_comparison(data, self.config)

    def test_overriding_wine_in_the_same_config_rejects_the_previous_runtime_report(self):
        original = self.path.parent / "wine"
        alternate = self.path.parent / "other-wine"
        for path in (original, alternate, self.path.parent / "wineserver"):
            path.write_text(path.name)
            path.chmod(0o700)
        config = replace(self.config, paths=replace(self.config.paths, wine=str(original)))
        self.runtime.side_effect = runtime_identity
        data = _report(config.display.pause_renders, runtime_identity(config))
        self.path.write_text(json.dumps(data, separators=(",", ":")))
        self.assertEqual(verified_actions(self.path, config=config), CANDIDATES)
        config = replace(config, paths=replace(config.paths, wine=str(alternate)))
        with self.assertRaisesRegex(ValueError, "runtime_identity"):
            verified_actions(self.path, config=config)

    def test_each_instance_must_use_its_own_private_save_id(self):
        data = self._report()
        isolation = data["mod"]["isolation"]
        for save_id in (None, "a" * 63, "A" * 64):
            with (
                self.subTest(save_id=save_id),
                patch.dict(isolation, save_id=save_id),
                self.assertRaisesRegex(ValueError, "save_id"),
            ):
                verify.check_comparison(data, self.config)
        isolation["save_id"] = data["keyboard"]["isolation"]["save_id"]
        for episode in data["mod"]["episodes"]:
            for key in ("admission", "cold_start"):
                if key in episode:
                    episode[key]["save_id"] = isolation["save_id"]
        with self.assertRaisesRegex(ValueError, "share.*isolation"):
            verify.check_comparison(data, self.config)

    def test_cold_and_reset_proofs_must_match_their_own_instance_and_save(self):
        data = self._report()
        episode = data["keyboard"]["episodes"][0]
        for name in ("cold_start", "admission"):
            for field, wrong in (
                ("instance", "bad value"),
                ("instance", f"{1:032x}"),
                ("save_id", "bad value"),
                ("save_id", f"{1:064x}"),
            ):
                with (
                    self.subTest(proof=name, field=field, wrong=wrong),
                    patch.dict(episode[name], {field: wrong}),
                    self.assertRaisesRegex(ValueError, f"keyboard episode 1 {name}: .*{field}"),
                ):
                    verify.check_comparison(data, self.config)

    def test_admission_chain_cannot_be_copied_from_the_other_control(self):
        data = self._report()
        original, copied = data["mod"]["episodes"], data["keyboard"]["episodes"]
        for source, destination in zip(original, copied, strict=True):
            for proof in ("cold_start", "admission"):
                if proof in source:
                    destination[proof] = source[proof].copy()
        with self.assertRaisesRegex(ValueError, "keyboard episode 1 cold_start: .*instance"):
            verify.check_comparison(data, self.config)

    def test_identical_native_log_contents_are_allowed_across_instances(self):
        data = self._report()
        original, other = data["mod"]["episodes"], data["keyboard"]["episodes"]
        for source, destination in zip(original, other, strict=True):
            for proof in ("cold_start", "admission"):
                if proof in source:
                    for key in ("seed", "log_sha256", "log_bytes"):
                        destination[proof][key] = source[proof][key]
        self.assertEqual(len(verify.check_comparison(data, self.config)), 721)

    def test_native_log_byte_length_must_exceed_its_latest_line_number(self):
        data = self._report()
        episode = data["mod"]["episodes"][0]
        for name in ("cold_start", "admission"):
            proof = episode[name]
            with (
                self.subTest(proof=name),
                patch.dict(proof, new_run_line=proof["log_bytes"]),
                self.assertRaisesRegex(ValueError, f"mod episode 1 {name}: .*log_bytes"),
            ):
                verify.check_comparison(data, self.config)

    def test_admission_requires_the_verified_save_and_same_run_scope(self):
        data = self._report()
        episode = data["keyboard"]["episodes"][0]
        proof = episode["admission"]
        for key, value in (
            ("baseline_sha256", "b" * 64),
            ("unlocked", 636),
            ("replica_sha256", "0" * 65),
            ("players", True),
            ("version", "Binding of Isaac: Repentance v1.7.9a.J834"),
            ("slot", 2),
            ("storage", "steam"),
            ("file", "/home/user/persistentgamedata1.dat"),
            ("native_loads", 1),
            ("chunks", 10),
            ("character", 1),
            ("difficulty", 0),
            ("challenge", 1),
            ("greed", 1),
            ("controller", 2),
            ("saved_difficulty", 2),
            ("controls", 0),
            ("paused", 1),
            ("run", 3),
            ("seed", game_seed(23456)),
            ("tick", 11),
        ):
            with (
                self.subTest(key=key),
                patch.dict(proof, {key: value}),
                self.assertRaisesRegex(ValueError, f"keyboard episode 1 admission: .*{key}"),
            ):
                verify.check_comparison(data, self.config)
        with (
            patch.dict(proof, user="person"),
            self.assertRaisesRegex(ValueError, "unexpected proof fields"),
        ):
            verify.check_comparison(data, self.config)
        del episode["admission"]
        with self.assertRaisesRegex(ValueError, "keyboard episode 1 admission"):
            verify.check_comparison(data, self.config)

    def test_cold_start_is_mandatory_and_only_recorded_once(self):
        data = self._report()
        first, second, *_ = data["mod"]["episodes"]
        cold = first["cold_start"]
        for key, value in (("run", 2), ("tick", 9), ("seed", "bad seed"), ("unlocked", 636)):
            with (
                self.subTest(key=key),
                patch.dict(cold, {key: value}),
                self.assertRaisesRegex(ValueError, f"cold_start: .*{key}"),
            ):
                verify.check_comparison(data, self.config)
        with (
            patch.dict(second, cold_start=cold),
            self.assertRaisesRegex(ValueError, "repeated cold_start"),
        ):
            verify.check_comparison(data, self.config)
        del first["cold_start"]
        with self.assertRaisesRegex(ValueError, "cold_start"):
            verify.check_comparison(data, self.config)

    def test_native_log_stays_on_one_selection_and_advances_at_every_reset(self):
        data = self._report()
        first, second, *_ = data["mod"]["episodes"]
        for key, value, error in (
            ("selection_line", 25, "selection_line"),
            ("new_run_line", first["admission"]["new_run_line"], "log did not advance"),
            ("log_bytes", first["admission"]["log_bytes"], "log did not advance"),
            ("log_sha256", first["cold_start"]["log_sha256"], "log did not advance"),
        ):
            with (
                self.subTest(key=key),
                patch.dict(second["admission"], {key: value}),
                self.assertRaisesRegex(ValueError, error),
            ):
                verify.check_comparison(data, self.config)

    def test_serial_step_ranges_are_rejected_even_with_overlapping_report_bounds(self):
        for gap in (0, 1):
            data = self._report()
            mod_last = data["mod"]["episodes"][-1]["rows"][-1]["response_ns"]
            keyboard = data["keyboard"]["episodes"]
            shift = mod_last - keyboard[0]["rows"][0]["dispatched_ns"] + gap
            data["finished_ns"] += shift
            for episode in keyboard:
                episode["ready_ns"] += shift
                for row in episode["rows"]:
                    for key in (
                        "source_ready_ns",
                        "selected_ns",
                        "dispatched_ns",
                        "response_ns",
                        "ready_ns",
                    ):
                        row[key] += shift
            with (
                self.subTest(gap=gap),
                self.assertRaisesRegex(ValueError, "step timing does not strictly overlap"),
            ):
                verify.check_comparison(data, self.config)

    def test_interleaved_controllers_need_overlap_between_actual_steps(self):
        for shift in (9, 10, 11):
            data = self._report()
            data["finished_ns"] *= 10
            for control, offset in (("mod", 0), ("keyboard", shift)):
                for episode in data[control]["episodes"]:
                    episode["ready_ns"] = episode["ready_ns"] * 10 + offset
                    for row in episode["rows"]:
                        for key in (
                            "source_ready_ns",
                            "selected_ns",
                            "dispatched_ns",
                            "response_ns",
                            "ready_ns",
                        ):
                            row[key] = row[key] * 10 + offset
            with self.subTest(shift=shift):
                if shift < 10:
                    self.assertEqual(len(verify.check_comparison(data, self.config)), 721)
                else:
                    with self.assertRaisesRegex(
                        ValueError, "step timing does not strictly overlap"
                    ):
                        verify.check_comparison(data, self.config)

    def test_matching_non_default_report_is_rejected_at_a_different_resolution(self):
        profile = self._profile(1280, 720)
        data = self._report()
        for control in ("mod", "keyboard"):
            data[control]["metadata"]["size"] = [1280, 720]
        self.path.write_text(json.dumps(data, separators=(",", ":")))
        self.assertEqual(verified_actions(config=profile), CANDIDATES)
        with self.assertRaisesRegex(ValueError, "size"):
            verified_actions(self.path, config=self.config)

    def test_minimap_mode_is_required_strict_and_bound_to_both_controls(self):
        data = self._report()
        self.assertEqual(self._load(data), CANDIDATES)
        for control in ("mod", "keyboard"):
            metadata = data[control]["metadata"]
            del metadata["hide_minimap"]
            with (
                self.subTest(control=control, case="missing"),
                self.assertRaisesRegex(ValueError, f"{control} metadata: .*hide_minimap"),
            ):
                verify.check_comparison(data, self.config)
            metadata["hide_minimap"] = False

        for value in (0, 1, "false", None):
            data = self._report()
            data["keyboard"]["metadata"]["hide_minimap"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "keyboard metadata: .*hide_minimap"),
            ):
                verify.check_comparison(data, self.config)

        data = self._report()
        data["keyboard"]["metadata"]["hide_minimap"] = True
        with self.assertRaisesRegex(ValueError, "keyboard metadata: .*hide_minimap"):
            verify.check_comparison(data, self.config)

        hidden_config = replace(
            self.config, display=replace(self.config.display, hide_minimap=True)
        )
        hidden_data = _report(hidden_config.display.pause_renders)
        for control in ("mod", "keyboard"):
            hidden_data[control]["metadata"]["hide_minimap"] = True
        self.path.write_text(json.dumps(hidden_data, separators=(",", ":")))
        self.assertEqual(verified_actions(self.path, config=hidden_config), CANDIDATES)

    def test_bomb_combinations_cover_all_masks_and_release_before_knockback(self):
        masks = []
        for script in verify._COMBINATIONS:
            batch = script[21:] if script[-2] & SPACE else script
            if batch[1] & E:
                self.assertEqual((batch[0], batch[-1]), (0, 0))
                # J835's ordinary bomb starts at 45. At +45 ticks the same input
                # already gives different knockback velocities on repeated runs.
                self.assertLess(len(batch) - 2, 45)
                masks.extend(batch[1:-1])
        self.assertCountEqual(masks, [mask for mask in CANDIDATES if mask & E])

    def test_bomb_sweeps_do_not_double_back_through_the_placement_point(self):
        # Keep each real E edge and five shots per heading. The former
        # NW, NE, SW, SE route reentered the bomb while firing to the right.
        routes = ((0, 1, 9, 8, 4), (3, 2, 6, 12))
        for buttons in range(E, FUNCTION_MASK + 1, CTRL):
            batches = [s for s in verify._COMBINATIONS if s[-2] & FUNCTION_MASK == buttons]
            self.assertEqual(len(batches), 2)
            for batch, route in zip(batches, routes, strict=True):
                first = 22 if buttons & SPACE else 1
                self.assertEqual((batch[first - 1], batch[-1]), (0, 0))
                self.assertEqual(
                    batch[first:-1],
                    tuple(buttons | move | shot for move in route for shot in (0, 16, 64, 32, 128)),
                )
        self.assertEqual((len(verify.SCRIPTS), sum(map(len, verify.SCRIPTS))), (78, 1465))
        self.assertEqual(verify.SCRIPTS[60][41], 2956)

    def test_space_batches_preserve_native_d6_and_recover_before_the_batch(self):
        space = [script for script in verify._COMBINATIONS if script[-2] & SPACE]
        self.assertEqual(len(space), 12)
        prep = (0, SPACE | 16, SPACE | 16) + (16,) * 18
        for script in space:
            self.assertEqual(script[:22], prep + (0,))
            self.assertTrue(script[22] & SPACE)
        data = self._report()
        batch = next(script for script in space if script[22] & E)
        index = verify.SCRIPTS.index(batch)
        for step, changes in (
            (0, dict(active=0, charge=0)),
            (1, dict(charge=0)),
            (2, dict(charge=6)),
            (
                2,
                dict(
                    queried=255,
                    received=16,
                    fire_direction=1,
                    pressed_queried=1008,
                    pressed_received=SPACE | 16,
                ),
            ),
            (21, dict(extra_animation=1)),
            (23, dict(bombs=1)),
            (23, dict(charge=6)),
            (24, dict(extra_animation=1, queried=15, received=0, fire_direction=-1)),
        ):
            episode = data["mod"]["episodes"][index]
            state = episode["rows"][step - 1]["state"] if step else episode["start"]
            other = data["keyboard"]["episodes"][index]
            twin = other["rows"][step - 1]["state"] if step else other["start"]
            with (
                self.subTest(step=step, changes=changes),
                patch.dict(state, changes),
                patch.dict(twin, changes),
                self.assertRaises(ValueError),
            ):
                verify.check_comparison(data, self.config)

    def test_held_combination_is_followed_by_a_neutral_reset_and_fresh_ctrl_press(self):
        held = 24 | CTRL | Q | E
        index = verify.SCRIPTS.index((0, held, held))
        self.assertEqual(verify.SCRIPTS[index + 1], (0, CTRL, CTRL, 0, CTRL, 0))
        data = self._report()
        for control in ("mod", "keyboard"):
            episode = data[control]["episodes"][index]
            episode["rows"][1]["state"]["bombs"] = 1
        with self.assertRaisesRegex(ValueError, "combined E"):
            verify.check_comparison(data, self.config)

    def test_unconfigured_baseline_cannot_consume_a_report_with_a_missing_digest(self):
        cfg = replace(self.config, admission=replace(self.config.admission, baseline_sha256=None))
        data = self._report()
        for control in ("mod", "keyboard"):
            for episode in data[control]["episodes"]:
                for key in ("admission", "cold_start"):
                    if key in episode:
                        episode[key]["baseline_sha256"] = None
        with self.assertRaisesRegex(ValueError, "baseline_sha256"):
            verify.check_comparison(data, cfg)

    def test_velocity_drift_is_still_rejected_and_identifies_the_step(self):
        data = self._report()
        script = next(s for s in verify._COMBINATIONS if s[1] & E)
        index = verify.SCRIPTS.index(script)
        rows = data["keyboard"]["episodes"][index]["rows"]
        rows[-1]["state"]["vx"] += 0.01
        with self.assertRaisesRegex(ValueError, f"episode {index + 1} step {len(rows)}.*vx"):
            verify.check_comparison(data, self.config)

    def test_unequal_effects_include_mask_and_verified_values_in_error_notes(self):
        data = self._report()
        mask = 2956
        index = next(i for i, script in enumerate(verify.SCRIPTS) if mask in script)
        step = verify.SCRIPTS[index].index(mask) + 1
        mod = data["mod"]["episodes"][index]["rows"][step - 1]["state"]
        keyboard = data["keyboard"]["episodes"][index]["rows"][step - 1]["state"]
        mod.update(x=0.0, vx=1.0)
        keyboard.update(x=0.25, vx=2.0)

        expected_note = (
            f"mask={mask}; x: mod={mod['x']} keyboard={keyboard['x']}; "
            f"vx: mod={mod['vx']} keyboard={keyboard['vx']}"
        )
        with self.assertRaisesRegex(
            ValueError,
            f"controller outcomes differ in episode {index + 1} step {step}: .*x.*vx",
        ) as caught:
            verify.check_comparison(data, self.config)
        self.assertIn(expected_note, caught.exception.__notes__)

    def test_tiny_motion_difference_at_the_end_of_a_bomb_sweep_still_fails(self):
        data = self._report()
        for key in ("x", "y", "vx", "vy"):
            with self.subTest(key=key):
                state = data["keyboard"]["episodes"][60]["rows"][41]["state"]
                with patch.dict(state, {key: math.nextafter(state[key], math.inf)}):
                    with self.assertRaisesRegex(ValueError, f"episode 61 step 42: {key}$"):
                        verify.check_comparison(data, self.config)

    def test_room_and_stage_must_not_change_even_if_both_controls_agree(self):
        for field in ("stage", "room"):
            data = self._report()
            for control in ("mod", "keyboard"):
                data[control]["episodes"][0]["rows"][0]["state"][field] += 1
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, f"step 1: .*{field}"),
            ):
                verify.check_comparison(data, self.config)

    def test_clear_is_a_compared_effect(self):
        data = self._report()
        data["keyboard"]["episodes"][0]["rows"][0]["state"]["clear"] = 0
        with self.assertRaisesRegex(ValueError, "outcomes differ.*clear"):
            verify.check_comparison(data, self.config)

    def test_pausing_does_not_change_hearts(self):
        index = verify.SCRIPTS.index((24, ESC, ESC, 0, ESC, ESC, 8, 0))
        for field in ("red_hearts", "soul_hearts"):
            data = self._report()
            for control in ("mod", "keyboard"):
                data[control]["episodes"][index]["rows"][1]["state"][field] += 1
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, f"step 2: .*{field}"),
            ):
                verify.check_comparison(data, self.config)

    def test_comparison_rejects_unexpected_step_and_frame_fields(self):
        data = self._report()
        episode = data["mod"]["episodes"][0]
        row = episode["rows"][0]
        for target, message in (
            (row, "step fields"),
            (row["state"], "frame fields"),
            (episode["start"], "frame fields"),
        ):
            with (
                self.subTest(message=message),
                patch.dict(target, unrelated_path="/synthetic/do-not-publish"),
                self.assertRaisesRegex(ValueError, message),
            ):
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
            (metadata, "training_eligible", True),
            (metadata, "game", "v1.7.9a.J834"),
            (metadata, "platform", "Linux/Steam/Proton"),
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
                    ValueError, "controller outcomes differ|missing .*queries|native inventory"
                ):
                    verify.check_comparison(data, self.config)

    def test_item_evidence_must_show_real_switch_use_recovery_and_drop(self):
        for script, step, changes in (
            (verify._CARDS, 3, {"charge": 0}),
            (verify._CARDS, 5, {"active": 105}),
            (verify._CARDS, 2, {"card": 2}),
            (verify._CARDS, 7, {"card": 2}),
            (verify._CARDS, 35, {"card": 8}),
            (verify._ACTIVE, 1, {"card": 0}),
            (verify._ACTIVE, 3, {"pill": 1}),
            (verify._ACTIVE, 2, {"charge": 3}),
            (verify._ACTIVE, 5, {"triggered_received": Q}),
            (verify._ACTIVE, 5, {"frozen_renders": 65}),
            (verify._ACTIVE, 2, {"extra_animation": 0}),
            (verify._ACTIVE, 2, {"held_shoot": 0}),
            (verify._DROP, 61, {"card": 8}),
            (verify._DROP, 60, {"card": 0}),
            (verify._DROP, 61, {"charge": 0}),
            (verify._DROP, 12, {"bombs": 0}),
        ):
            data = self._report()
            index = verify.SCRIPTS.index(script)
            for control in ("keyboard", "mod"):
                state = data[control]["episodes"][index]["rows"][step - 1]["state"]
                state.update(changes)
            with self.subTest(step=step, changes=changes), self.assertRaises(ValueError):
                verify.check_comparison(data, self.config)

    def test_matching_controllers_cannot_hide_an_inconsistent_start_or_lost_effect(self):
        data = self._report()
        for script, step, changes in (
            (verify.SCRIPTS[0], 1, {"bombs": 0}),
            (verify.SCRIPTS[1], 0, {"clear": 0}),
            (verify.SCRIPTS[1], 0, {"fire_direction": 2}),
            (verify._SWITCH, 20, {"vx": 0.0}),
            (verify._SWITCH, 34, {"vx": 1.0}),
            (verify._ESCAPE, 3, {"bombs": 0}),
        ):
            groups = [
                data[key]["episodes"][verify.SCRIPTS.index(script)] for key in ("mod", "keyboard")
            ]
            left, right = [
                group["rows"][step - 1]["state"] if step else group["start"] for group in groups
            ]
            with (
                self.subTest(step=step, changes=changes),
                patch.dict(left, changes),
                patch.dict(right, changes),
                self.assertRaises(ValueError),
            ):
                verify.check_comparison(data, self.config)

    def test_held_function_buttons_alone_do_not_prove_an_engine_query(self):
        for button in (CTRL, SPACE, Q):
            data = self._report()
            script = next(s for s in verify._BUTTON_SCRIPTS if s[1] == button)
            index = verify.SCRIPTS.index(script)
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
            (episode["start"], {"bombs": 0}, "inconsistent bombs"),
            (first_press, {"bombs": episode["start"]["bombs"]}, "first E press"),
            (
                first_press,
                {
                    "triggered_queried": first_press["triggered_queried"] & ~E,
                    "triggered_received": 0,
                },
                "first E press",
            ),
            (second_press, {"bombs": first_press["bombs"] + 1}, "cooldown"),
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
            (paused["state"], "room", paused["state"]["room"] + 1, "room"),
            (paused["state"], "stage", paused["state"]["stage"] + 1, "stage"),
            (paused["state"], "red_hearts", paused["state"]["red_hearts"] - 1, "red_hearts"),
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

    def test_missing_comparison_is_a_report_validation_error(self):
        for path in (self.path, self.path / "missing.json"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "report"):
                verified_actions(path, config=self.config)

    def test_snapshot_report_cannot_be_redirected_into_the_game_after_loading(self):
        directory = self.path.parent / "reports"
        cfg = load_config(self.config, action_report=directory / "report.json")
        cfg.paths.game_dir.mkdir()
        (cfg.paths.game_dir / "report.json").write_bytes(b"{}")
        directory.symlink_to(cfg.paths.game_dir)
        with patch.object(Path, "open", side_effect=AssertionError("read from game directory")):
            with self.assertRaisesRegex(ValueError, "outside the game"):
                verified_actions(config=cfg)
            with self.assertRaisesRegex(ValueError, "outside the game"):
                verify.verified_evidence(cfg)

    def test_explicit_report_path_cannot_enter_a_private_directory_directly_or_via_alias(self):
        protected = self.path.parent / "synced"
        protected.mkdir()
        alias = self.path.parent / "alias"
        alias.symlink_to(protected)
        with patch.dict("os.environ", {"OneDrive": str(protected)}):
            for path in (protected / "report.json", alias / "report.json"):
                with (
                    self.subTest(path=path),
                    patch.object(Path, "open", side_effect=AssertionError("read a protected path")),
                    self.assertRaisesRegex(ValueError, "personal cloud data"),
                ):
                    verified_actions(path, config=self.config)

    def test_rejects_malformed_json(self):
        for text in ('{"passed": true, "passed": false}', '{"data": NaN}', '{"data": 1e999}', "{"):
            with self.subTest(text=text):
                self.path.write_text(text)
                with self.assertRaises(ValueError):
                    verified_actions(self.path, config=self.config)

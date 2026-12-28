from __future__ import annotations

import unittest
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

from isaacvision.controlled.hud import hud_boss, hud_empty, hud_health
from isaacvision.controlled.io import canonical, decode, digest
from isaacvision.controlled.visual import screen, screen_calibration, tinted_screen
from isaacvision.dataset.replay import ReplayError

_BIND = "a" * 64
_SEQ = 7
_RGB = bytes(854 * 480 * 3)
_RULE = "AL-SCR-01"
_SYSTEM_RULE = "AL-SYS-02"
_TABLES = {
    "background": (screen_calibration, "_BACKGROUNDS", "_SHA"),
    "dice": (screen_calibration, "_DICE", "_DICE_SHA"),
    "backdrop": (screen_calibration, "_BACKDROP", "_BACKDROP_SHA"),
    "world": (screen_calibration, "_WORLD", "_WORLD_SHA"),
    "scroll": (screen_calibration, "_SCROLL", "_SCROLL_SHA"),
    "tinted": (tinted_screen, "CALIBRATION_TABLE", "CALIBRATION_SHA"),
}
_TABLE_NAMES = tuple(_TABLES)


def _draws(length):
    result = []
    for _ in range(length):
        result.append({"id": "draw", "program": 1, "target": 0,
                       "triangles": 0, "samplers": {}})
    return result


def _tinted_draws(*, sampler=True):
    draws = _draws(29)
    if sampler:
        draws[5] = {
            "id": "draw-5", "program": 1, "target": 0, "triangles": 2,
            "samplers": {"0": {"rgba_sha256": next(iter(tinted_screen._GRADES))}},
        }
    return draws


def _preflight():
    return {
        "format": "iv-x11-input/1",
        "window": 123,
        "focus": [123, 123],
        "bind_token": _BIND,
        "present_seq": _SEQ,
        "viewport": [0, 0, 854, 480],
        "rgb_sha256": digest(_RGB),
    }


def _offline(*, overlay=False):
    off = {
        "hud": {"character": 0},
        "paused": overlay,
        "player_dead": False,
        "hud_visible": True,
        "controls_enabled": True,
        "accepts_controls": True,
    }
    if overlay:
        off.update({
            "overlay": 1,
            "render_ordinal": 41,
            "frame": 75,
            "room_frame": 75,
            "tick": 0,
        })
    return off


def _evidence(draws, *, overlay=False):
    observation = {
        "input_preflight": _preflight(),
        "external_values": {"player_character_id": 0},
        "offline_candidates": _offline(overlay=overlay),
    }
    row = {
        "frame_uid": "frame-1",
        "bind_token": _BIND,
        "present_seq": _SEQ,
        "width": 854,
        "height": 480,
    }
    return SimpleNamespace(
        row=row,
        environment={"input_preflight": "iv-x11-input/1"},
        observation=observation,
        snapshot={"draws": draws, "resources": [], "draw_groups": []},
    )


class _Replay:
    def __init__(self):
        self.model_rgb = _RGB


class _ScratchTables:
    @classmethod
    def setUpClass(cls):
        cls.originals = {
            name: getattr(module, attr).read_bytes() for name, (module, attr, _) in _TABLES.items()
        }

    @contextmanager
    def _scratch(self, *, draw=False):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            folder = Path(directory)
            paths = {}
            for name, (module, attr, _) in _TABLES.items():
                path = paths[name] = folder / f"{name}-screen.jsonl"
                path.write_bytes(self.originals[name])
                stack.enter_context(mock.patch.object(module, attr, path))
            if draw:
                for module in (screen, screen_calibration, tinted_screen):
                    stack.enter_context(mock.patch.object(
                        module, "draw_signatures", return_value=[]))
            yield paths

    def _damage(self, path, name, kind):
        if kind == "missing":
            path.unlink(missing_ok=True)
        elif kind == "malformed":
            path.write_bytes(b"{}\n")
        elif kind == "oversized":
            path.write_bytes(b"x" * (16321 if name == "dice" else 8193))
        elif kind == "digest":
            path.write_bytes(self.originals[name] + b" ")
        else:  # pragma: no cover - test programming error
            raise AssertionError(kind)

    def _restore(self, paths):
        for name, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.originals[name])


class _ScreenTableIntegrityTests(_ScratchTables, unittest.TestCase):
    def test_world_table_is_pinned_and_requires_its_own_disjoint_hud_masks(self):
        from isaacvision.controlled.review import audit

        self.assertEqual(audit.rule_versions()["world-screen.jsonl"], screen_calibration._WORLD_SHA)
        rows = list(map(decode, self.originals["world"].splitlines()))
        self.assertEqual(len(rows), 13)
        other = decode(self.originals["backdrop"].splitlines()[0])
        missing = {k: v for k, v in rows[0].items() if k != "hud_masks"}
        with self._scratch() as paths:
            for row in (other, missing, rows[1]):
                raw = b"".join(map(canonical, [row, *rows[1:]]))
                paths["world"].write_bytes(raw)
                with (self.subTest(row=row), mock.patch.object(
                        screen_calibration, "_WORLD_SHA", digest(raw)),
                        self.assertRaisesRegex(ReplayError, _SYSTEM_RULE)):
                    screen_calibration.load_all()

    def test_repinned_backdrop_must_have_distinct_stacks_and_valid_masks(self):
        rows = list(map(decode, self.originals["backdrop"].splitlines()))
        other = decode(self.originals["dice"].splitlines()[0])
        with self._scratch() as paths:
            for change in ({"stack": other["stack"]}, {"hud_masks": ""},
                           {"hud_masks": "X" * 64}, {"hud_masks": 0},
                           {"bindings": "x"}, {"contributions": None}):
                raw = b"".join(map(canonical, [rows[0] | change, *rows[1:]]))
                paths["backdrop"].write_bytes(raw)
                with (self.subTest(change=change), mock.patch.object(
                        screen_calibration, "_BACKDROP_SHA", digest(raw)),
                        self.assertRaisesRegex(ReplayError, _SYSTEM_RULE)):
                    screen_calibration.load_all()

    def test_all_decision_branches_check_all_tables(self):
        with self._scratch(draw=True) as paths:
            for name in _TABLE_NAMES:
                for kind in ("missing", "malformed", "oversized", "digest"):
                    self._damage(paths[name], name, kind)
                    try:
                        for branch, make in (
                                ("plain24", lambda: (_draws(24), False)),
                                ("overlay", lambda: (_draws(29), True)),
                                ("tinted", lambda: (_tinted_draws(), False)),
                                ("tinted_unmatched",
                                 lambda: (_tinted_draws(sampler=False), False)),
                                ("background", lambda: (_draws(25), False)),
                                ("character", lambda: (_draws(26), False))):
                            draws, overlay = make()
                            evidence = _evidence(draws, overlay=overlay)
                            args = (evidence, _Replay(), b"", {}, {}, {}, {})
                            for entry, action in (
                                    ("decision",
                                     lambda args=args: screen._decision(*args)),
                                    ("inspect",
                                     lambda args=args: screen.inspect_screen(*args))):
                                with self.subTest(table=name, damage=kind,
                                                  branch=branch, entry=entry):
                                    with self.assertRaises(ReplayError) as raised:
                                        action()
                                    self.assertEqual(
                                        raised.exception.rule_id, _SYSTEM_RULE)
                    finally:
                        self._restore(paths)

    def test_direct_helpers_check_all_tables(self):
        with self._scratch(draw=True) as paths:
            for name in _TABLE_NAMES:
                for kind in ("missing", "malformed", "oversized", "digest"):
                    self._damage(paths[name], name, kind)
                    try:
                        snapshots = {
                            "plain24": _draws(24),
                            "plain25": _draws(25),
                            "tinted": _tinted_draws(),
                            "tinted_unmatched": _tinted_draws(sampler=False),
                        }
                        snapshot29 = {"draws": snapshots["tinted"]}
                        plain24 = {"draws": snapshots["plain24"]}
                        plain25 = {"draws": snapshots["plain25"]}
                        unmatched = {"draws": snapshots["tinted_unmatched"]}
                        cases = (
                            ("background24",
                             lambda s=plain24: screen.background_hud(
                                 s, b"", {}, {})),
                            ("background25",
                             lambda s=plain25: screen.background_hud(
                                 s, b"", {}, {})),
                            ("tinted24",
                             lambda s=plain24: screen.tinted_hud(
                                 s, b"", {}, {})),
                            ("tinted_matched",
                             lambda s=snapshot29: screen.tinted_hud(
                                 s, b"", {}, {})),
                            ("tinted_unmatched",
                             lambda s=unmatched: screen.tinted_hud(
                                 s, b"", {}, {})),
                            ("plain_proof24",
                             lambda s=plain24: hud_empty.plain_proof(
                                 s, b"", {}, {}, "TG-2B-ACTIVE",
                                 "AL-HUD-02", {})),
                            ("plain_proof25",
                             lambda s=plain25: hud_empty.plain_proof(
                                 s, b"", {}, {}, "TG-2B-ACTIVE",
                                 "AL-HUD-02", {})),
                        )
                        for label, action in cases:
                            with self.subTest(table=name, damage=kind,
                                              entry=label):
                                with self.assertRaises(ReplayError) as raised:
                                    action()
                                self.assertEqual(
                                    raised.exception.rule_id, _SYSTEM_RULE)
                    finally:
                        self._restore(paths)

    def test_row_count_mismatch_aborts_on_early_paths(self):
        original_controls = screen_calibration.controls
        with self._scratch(draw=True) as paths:
            for name in _TABLE_NAMES:
                raw = self.originals[name]
                truncated = b"\n".join(raw.splitlines()[:-1]) + b"\n"
                paths[name].write_bytes(truncated)
                module, _, pin = _TABLES[name]
                try:
                    with mock.patch.object(module, pin, digest(truncated)):
                        for label, action in (
                                ("background", lambda: screen.background_hud(
                                    {"draws": _draws(24)}, b"", {}, {})),
                                ("tinted", lambda: screen.tinted_hud(
                                    {"draws": _draws(24)}, b"", {}, {})),
                                ("plain_proof", lambda: hud_empty.plain_proof(
                                    {"draws": _draws(24)}, b"", {}, {},
                                    "TG-2B-ACTIVE", "AL-HUD-02", {})),
                                ("decision", lambda: screen._decision(
                                    _evidence(_draws(24)), _Replay(), b"",
                                    {}, {}, {}, {}))):
                            with self.subTest(table=name, entry=label):
                                with self.assertRaises(ReplayError) as raised:
                                    action()
                                self.assertEqual(
                                    raised.exception.rule_id, _SYSTEM_RULE)
                finally:
                    self._restore(paths)
        self.assertIs(screen_calibration.controls, original_controls)

    def test_screen_rule_checks_all_tables_for_all_branches(self):
        with self._scratch(draw=True) as paths:
            for name in _TABLE_NAMES:
                self._damage(paths[name], name, "malformed")
                try:
                    for branch, make in (
                            ("plain24", lambda: (_draws(24), False)),
                            ("overlay", lambda: (_draws(29), True)),
                            ("tinted", lambda: (_tinted_draws(), False)),
                            ("background", lambda: (_draws(25), False)),
                            ("character", lambda: (_draws(26), False))):
                        draws, overlay = make()
                        evidence = _evidence(draws, overlay=overlay)
                        with mock.patch.object(screen, "upload_index",
                                               return_value={}), \
                                mock.patch.object(screen, "load_digits",
                                                  return_value={}), \
                                mock.patch.object(screen, "heart_index",
                                                  return_value={}), \
                                mock.patch.object(screen, "replay_stream",
                                                  return_value=b""), \
                                mock.patch.object(screen, "inspect_floor",
                                                  return_value={}), \
                                mock.patch.object(screen, "material_report",
                                                  return_value={"draws": []}), \
                                mock.patch.object(screen, "inspect_digits",
                                                  return_value={}), \
                                mock.patch.object(screen, "inspect_hearts",
                                                  return_value={}):
                            rule = screen.screen_rule(Path("."), {})
                            labeler = rule.new_labeler()
                            for entry, action in (
                                    ("label",
                                     lambda labeler=labeler,
                                     evidence=evidence: labeler(
                                         evidence, _Replay())),
                                    ("validate",
                                     lambda rule=rule,
                                     evidence=evidence: rule.validator(
                                         evidence, _Replay(),
                                         SimpleNamespace(
                                             labels={}, leaves={})))):
                                with self.subTest(table=name, branch=branch,
                                                  entry=entry):
                                    with self.assertRaises(ReplayError) as raised:
                                        action()
                                    self.assertEqual(
                                        raised.exception.rule_id, _SYSTEM_RULE)
                finally:
                    self._restore(paths)

    def test_health_and_boss_rules_check_tables_before_branches(self):
        with self._scratch(draw=True) as paths:
            for name in _TABLE_NAMES:
                self._damage(paths[name], name, "missing")
                try:
                    with mock.patch.object(
                            hud_health, "heart_templates",
                            return_value={}), \
                            mock.patch.object(
                                hud_health, "heart_index",
                                return_value={}), \
                            mock.patch.object(
                                hud_health, "upload_index",
                                return_value={}):
                        health_rule = hud_health.health_rule(Path("."), {})
                    with mock.patch.object(
                            hud_boss, "upload_index", return_value={}):
                        boss_rule = hud_boss.boss_rule(Path("."), {})
                    for label, rule in (("health", health_rule),
                                        ("boss", boss_rule)):
                        with self.subTest(table=name, rule=label):
                            with self.assertRaises(ReplayError) as raised:
                                rule.new_labeler()(SimpleNamespace(), _Replay())
                            self.assertEqual(
                                raised.exception.rule_id, _SYSTEM_RULE)
                finally:
                    self._restore(paths)

    def test_empty_slot_rules_detect_table_damage_before_missing_observations(self):
        with self._scratch() as paths, mock.patch.object(hud_empty, "upload_index", return_value={}):
            rules = hud_empty.empty_rules(Path("."), {})
            for name in _TABLE_NAMES:
                self._damage(paths[name], name, "missing")
                try:
                    for task, rule in rules.items():
                        for method, args in ((rule.new_labeler(), ()), (rule.validator, (None,))):
                            with self.subTest(table=name, task=task, entry=method.__name__):
                                with self.assertRaises(ReplayError) as raised:
                                    method(SimpleNamespace(), _Replay(), *args)
                                self.assertEqual(raised.exception.rule_id, _SYSTEM_RULE)
                finally:
                    self._restore(paths)

    def test_each_operation_reads_all_tables_once_and_never_caches(self):
        original_controls = screen_calibration.controls
        calls = []

        def recording(path, expected, count):
            calls.append(Path(path))
            return original_controls(path, expected, count)

        with self._scratch(draw=True) as paths, \
                mock.patch.object(screen_calibration, "controls",
                                  side_effect=recording):
            expected = Counter(Path(path) for path in paths.values())
            draws = _tinted_draws()
            evidence = _evidence(draws)
            args = (evidence, _Replay(), b"", {}, {}, {}, {})
            with self.assertRaises(ReplayError):
                screen._decision(*args)
            self.assertEqual(Counter(calls), expected)
            calls.clear()
            self.assertEqual(screen.inspect_screen(*args)["status"], "unresolved")
            self.assertEqual(Counter(calls), expected)
            calls.clear()
            self.assertIsNone(screen.background_hud(
                {"draws": _draws(25)}, b"", {}, {}))
            self.assertEqual(Counter(calls), expected)
            calls.clear()
            self.assertIsNone(screen.tinted_hud(
                {"draws": draws}, b"", {}, {}))
            self.assertEqual(Counter(calls), expected)
            calls.clear()
            with self.assertRaises(ReplayError):
                hud_empty.plain_proof(
                    {"draws": draws}, b"", {}, {}, "TG-2B-ACTIVE",
                    "AL-HUD-02", {})
            self.assertEqual(Counter(calls), expected)

            # A valid read must not make a later damaged file invisible.
            paths["tinted"].write_bytes(b"{}\n")
            with self.assertRaises(ReplayError) as raised:
                screen.background_hud({"draws": _draws(25)}, b"", {}, {})
            self.assertEqual(raised.exception.rule_id, _SYSTEM_RULE)
            self._restore(paths)
            self.assertIsNone(screen.background_hud(
                {"draws": _draws(25)}, b"", {}, {}))


class _InputValidationTests(unittest.TestCase):
    def _valid_evidence(self):
        evidence = _evidence(_draws(24))
        return evidence

    def test_missing_or_malformed_observation_is_replay_error(self):
        for label, observation in (
                ("missing_attr", None),
                ("none", None),
                ("list", []),
                ("text", "observation")):
            evidence = self._valid_evidence()
            if label == "missing_attr":
                del evidence.observation
            else:
                evidence.observation = observation
            with self.subTest(case=label):
                with self.assertRaises(ReplayError) as raised:
                    screen.check_input_frame(evidence, _RGB)
                self.assertEqual(raised.exception.rule_id, _RULE)

    def test_missing_or_malformed_fields_are_replay_errors(self):
        cases = (
            ("external_missing", "external_values", None, "delete"),
            ("external_none", "external_values", None, "set"),
            ("external_list", "external_values", [], "set"),
            ("external_text", "external_values", "external", "set"),
            ("offline_missing", "offline_candidates", None, "delete"),
            ("offline_none", "offline_candidates", None, "set"),
            ("offline_list", "offline_candidates", [], "set"),
            ("offline_text", "offline_candidates", "offline", "set"),
        )
        for label, field, value, mode in cases:
            evidence = self._valid_evidence()
            if mode == "delete":
                del evidence.observation[field]
            else:
                evidence.observation[field] = value
            with self.subTest(case=label):
                with self.assertRaises(ReplayError) as raised:
                    screen.check_input_frame(evidence, _RGB)
                self.assertEqual(raised.exception.rule_id, _RULE)

    def test_missing_or_malformed_environment_and_row_are_replay_errors(self):
        for label, mutate in (
                ("environment_missing", lambda ev: setattr(ev, "environment", None)),
                ("environment_list", lambda ev: setattr(ev, "environment", [])),
                ("row_missing", lambda ev: setattr(ev, "row", None)),
                ("row_list", lambda ev: setattr(ev, "row", []))):
            evidence = self._valid_evidence()
            mutate(evidence)
            with self.subTest(case=label):
                with self.assertRaises(ReplayError) as raised:
                    screen.check_input_frame(evidence, _RGB)
                self.assertEqual(raised.exception.rule_id, _RULE)

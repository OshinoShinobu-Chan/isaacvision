"""Version-1 local adapter vectors; none qualifies any real game environment."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from isaacvision.dataset.replay import (
    DrawGroup,
    DrawPrimitive,
    LeafConclusion,
    ReplayCheck,
    ReplayError,
    ReplayRegistration,
    ReplayRegistry,
    TaskLabels,
    TaskRule,
    iter_replay_checks,
)
from isaacvision.dataset.source import SourceError
from tests.test_dataset_source import _Fixture

_TASK = "TG-1-SCREEN"
_RULE = "AL-SCR-01"
_INVENTORY = (DrawGroup("g0", (DrawPrimitive("p0", "fixture:solid", ("color", "original")),)),)


class _Context:
    def __init__(self, size, number, fault):
        self.size, self.number, self.fault = size, number, fault

    def inventory(self):
        if self.fault == "bad-source" and self.number == 2:
            return (DrawGroup("g0", (DrawPrimitive("p0", "fixture:wrong", ("color", "original")),)),)
        if self.fault == "missing-inventory":
            return ()
        return _INVENTORY

    def render(self, *, ablate=(), replace=None):
        if ablate:
            if self.fault == "no-ablation":
                raise ReplayError("AL-RPL-02", "native render group cannot be isolated")
            if self.fault == "alpha":
                return bytes([5, 10, 20, 0]) * self.size
            if self.fault == "unstable-ablation" and self.number == 2:
                return bytes([5, 10, 21, 255]) * self.size
            return bytes([0, 0, 0, 255]) * self.size
        if replace is not None:
            if replace[1] == "original" and self.fault != "no-candidate":
                return bytes([5, 10, 20, 255]) * self.size
            return bytes([0, 1, 2, 255]) * self.size
        if self.fault == "bad-baseline" and self.number == 2:
            return bytes([5, 10, 20, 0]) * self.size
        return bytes([5, 10, 20, 255]) * self.size


class _Backend:
    def __init__(self, fault=None):
        self.fault = fault
        self.restores = 0
        self.released = 0
        self.opened = 0
        self.previous = None

    def validate_evidence(self, evidence):
        if self.fault == "no-proof":
            raise ReplayError("AL-FRM-01", "fixture has no acquisition proof")
        if self.fault == "false-return":
            return False
        if self.fault == "open-archive":
            ref = {"path": "block-000001.ivc", "sha256": evidence.row["block_sha256"]}
        else:
            ref = evidence.snapshot["resources"][0]
        with evidence.open_resource(ref) as stream:
            if stream.read() != b"synthetic draw data":
                raise ReplayError("AL-SYS-02", "fixture resource contents differ")
            self.opened += 1

    @contextmanager
    def restore(self, evidence):
        self.restores += 1
        if self.fault == "mutate":
            evidence.observation["external_values"]["screen_playable"] = 1
        context = _Context(evidence.row["width"] * evidence.row["height"], self.restores, self.fault)
        if self.fault == "reused" and self.previous is not None:
            context = self.previous
        self.previous = context
        try:
            yield context
        finally:
            self.released += 1


def _value_labeler():
    def label(evidence, replay):
        assert replay.candidate_rgb("p0", "color")[:3] == bytes([2, 1, 0])
        assert replay.model_rgb[:3] == bytes([20, 10, 5])
        return TaskLabels({"screen": {"playable": True}}, {
            "/screen/playable": LeafConclusion("VALUE", _RULE),
        })

    return label


def _required(evidence, replay, result):
    return frozenset({"/screen/playable"})


class TestReplay(unittest.TestCase):
    """Check replay isolation, source trust, geometric masks and leaf comparison.

    Notes:
        The adapter and task rules are local test code, with no production
        registry or external game dependencies.

    Attributes:
        None.
    """

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fixture = _Fixture(Path(directory.name), frames=1)

    def registration(self, backend, *, factory=_value_labeler, validator=_required):
        fixture = self.fixture
        return ReplayRegistration(
            fixture.backend, fixture.version, fixture.manifest["environment_sha256"],
            fixture.origin, fixture.width, fixture.height, backend, {_TASK: TaskRule(factory, validator)},
        )

    def check(self, backend, *, factory=_value_labeler, validator=_required):
        registry = ReplayRegistry([self.registration(backend, factory=factory, validator=validator)])
        output, = iter_replay_checks(self.fixture.root, registry, _TASK)
        return output

    def test_two_fresh_contexts_and_pending_package(self):
        backend = _Backend()
        result = self.check(backend)
        self.assertIsInstance(result, ReplayCheck)
        self.assertEqual(result.result.labels, {"screen": {"playable": True}})
        self.assertEqual(result.pixels_sha256, self.fixture.rows[0]["pixels_sha256"])
        self.assertEqual((backend.opened, backend.restores, backend.released), (2, 2, 2))
        self.assertEqual(self.fixture.get("source.json")["state"], "pending")
        self.assertFalse((self.fixture.root / "manifest.json").exists())
        self.assertEqual(self.check(_Backend()), result)

    def test_scene_reuse_is_bound_per_restore_and_validator(self):
        calls = []

        def measure(frame, replay):
            calls.append(id(replay))
            return {"geometry": [(1, 2, 3, 4)]}

        def factory():
            def label(frame, replay):
                with self.assertRaisesRegex(ReplayError, "AL-FRM-01"):
                    replay.scene_proof(replace(frame), measure)
                replay.scene_proof(frame, measure)["geometry"].clear()
                self.assertEqual(replay.scene_proof(frame, measure)["geometry"], [(1, 2, 3, 4)])
                return _value_labeler()(frame, replay)
            return label

        def validate(frame, replay, result):
            self.assertEqual(replay.scene_proof(frame, measure)["geometry"], [(1, 2, 3, 4)])
            return _required(frame, replay, result)

        self.assertIsInstance(self.check(_Backend(), factory=factory, validator=validate), ReplayCheck)
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[::2], calls[1::2])
        self.assertNotEqual(calls[0], calls[2])

    def test_changed_shared_scene_fails_even_if_labels_are_identical(self):
        counts = iter((1, 2, 1, 2))

        def measure(*_):
            return {"count": next(counts)}

        def label(frame, replay):
            replay.scene_proof(frame, measure)
            return _value_labeler()(frame, replay)

        def validate(frame, replay, result):
            replay.scene_proof(frame, measure)
            return _required(frame, replay, result)

        failure = self.check(_Backend(), factory=lambda: lambda e, r: label(e, r), validator=validate)
        self.assertEqual(failure.rule_id, "AL-REP-01")

    def test_primitive_background_has_the_same_binding_and_consistency_as_masks(self):
        def factory():
            def label(evidence, replay):
                for invalid in ((), ("p0", "p0"), ("p1",), (1,)):
                    with self.assertRaisesRegex(ReplayError, "AL-RPL-02"):
                        replay.without_primitives_rgb(*invalid)
                rgb = replay.without_primitives_rgb("p0")
                self.assertEqual(rgb, bytes(854 * 480 * 3))
                self.assertTrue(replay.ablate_primitives("p0")[1].all())
                return _value_labeler()(evidence, replay)
            return label

        def remove(ctx, ids):
            self.assertEqual(ids, ("p0",))
            return ctx.render(ablate=("g0",))

        with patch.object(_Context, "render_without_primitives", remove, create=True):
            self.assertIsInstance(self.check(_Backend(), factory=factory), ReplayCheck)
            calls = iter((0, 1))

            def inconsistent(ctx, ids):
                return bytes([0, 0, 0, next(calls)]) * ctx.size

            with patch.object(_Context, "render_without_primitives", inconsistent):
                self.assertEqual(self.check(_Backend(), factory=factory).rule_id, "AL-REP-01")

    def test_missing_trust_and_source_proof_reject_before_restore(self):
        fixture = self.fixture
        fixture.manifest["replay_verified"] = True  # Input assertion has no effect.
        fixture.put("source.json", fixture.manifest)
        for registry in (
            ReplayRegistry(),
            ReplayRegistry([replace(self.registration(_Backend()), width=32, height=18)]),
            ReplayRegistry([replace(self.registration(_Backend()), environment_sha256="f" * 64)]),
            ReplayRegistry([replace(self.registration(_Backend()), origin="controlled")]),
            ReplayRegistry([replace(self.registration(_Backend()), tasks={})]),
        ):
            outcome, = iter_replay_checks(fixture.root, registry, _TASK)
            self.assertEqual(outcome.rule_id, "AL-CER-01")
            self.assertEqual(outcome.frame_uid, fixture.rows[0]["frame_uid"])
        for fault, rule in (("no-proof", "AL-FRM-01"), ("open-archive", "AL-SYS-02"),
                            ("false-return", "AL-CER-01")):
            backend = _Backend(fault)
            self.assertEqual(self.check(backend).rule_id, rule)
            self.assertEqual(backend.restores, 0)
        with self.assertRaisesRegex(ValueError, "duplicate local replay scope"):
            entry = self.registration(_Backend())
            ReplayRegistry([entry, entry])

    def test_structurally_invalid_source_never_enters_backend(self):
        backend = _Backend()
        (self.fixture.root / "evidence/solid.bin").write_bytes(b"tampered")
        registry = ReplayRegistry([self.registration(backend)])
        with self.assertRaises(SourceError):
            next(iter_replay_checks(self.fixture.root, registry, _TASK))
        self.assertEqual(backend.restores, 0)

    def test_native_exactness_is_stricter_than_rgb_attribution(self):
        def factory():
            def label(evidence, replay):
                native, model = replay.ablate("g0")
                self.assertEqual(native.shape, (9, 16))
                self.assertEqual(model.shape, (480, 854))
                self.assertFalse(native.any())
                self.assertFalse(model.any())
                return _value_labeler()(evidence, replay)
            return label

        self.assertIsInstance(self.check(_Backend("alpha"), factory=factory), ReplayCheck)
        self.assertEqual(self.check(_Backend("bad-baseline")).rule_id, "AL-RPL-01")

    def test_independent_source_and_group_attribution_are_required(self):
        for fault, rule in (
            ("reused", "AL-REP-01"), ("bad-source", "AL-REP-01"),
            ("unstable-ablation", "AL-REP-01"), ("no-ablation", "AL-RPL-02"),
            ("missing-inventory", "AL-ENU-01"), ("mutate", "AL-FRM-01"),
        ):
            with self.subTest(fault=fault):
                backend = _Backend(fault)
                result = self.check(backend)
                self.assertEqual(result.rule_id, rule)
                self.assertEqual(backend.restores, backend.released)

    def test_leaf_values_states_and_reasons_are_independently_reproduced(self):
        for left, right in (
            ((True, "VALUE", None), (False, "VALUE", None)),
            ((True, "VALUE", None), (1, "VALUE", None)),
            ((None, "NA", "condition"), (None, "UNK", "multiple candidates")),
            ((None, "UNK", "left candidate"), (None, "UNK", "right candidate")),
        ):
            with self.subTest(left=left, right=right):
                outcomes = iter((left, right))

                def factory(outcomes=outcomes):
                    value, state, reason = next(outcomes)
                    return lambda *_: TaskLabels({"screen": {"playable": value}}, {
                        "/screen/playable": LeafConclusion(state, _RULE, reason),
                    })

                self.assertEqual(self.check(_Backend(), factory=factory).rule_id, "AL-REP-01")

    def test_fail_unexplained_null_missing_keys_and_reused_labeler_are_rejected(self):
        for value, leaves, rule_id in (
            (None, {"/screen/playable": LeafConclusion("FAIL", "AL-ENU-01", "unproven")}, "AL-ENU-01"),
            (None, {"/screen/playable": LeafConclusion("UNK", _RULE)}, "AL-LBL-02"),
            (None, {"/screen/playable": LeafConclusion("VALUE", _RULE)}, "AL-LBL-02"),
            (False, {"/screen/playable": LeafConclusion("NA", _RULE, "inapplicable")}, "AL-LBL-02"),
            (True, {}, "AL-LBL-01"),
        ):
            with self.subTest(value=value, leaves=leaves):
                outcome = self.check(_Backend(), factory=lambda value=value, leaves=leaves: (
                    lambda *_: TaskLabels({"screen": {"playable": value}}, leaves)
                ))
                self.assertEqual(outcome.rule_id, rule_id)
        reused_labeler = _value_labeler()
        self.assertEqual(self.check(_Backend(), factory=lambda: reused_labeler).rule_id, "AL-REP-01")
        self.assertEqual(self.check(_Backend(), validator=lambda *_: frozenset({
            "/screen/playable", "/screen/other",
        })).rule_id, "AL-LBL-01")

    def test_unknown_replacement_is_not_a_semantic_result(self):
        def factory():
            def label(evidence, replay):
                replay.candidate_rgb("p0", "unknown")
            return label

        self.assertEqual(self.check(_Backend(), factory=factory).rule_id, "AL-RPL-04")

    def test_comparison_reuses_only_pixels_within_one_restore(self):
        from unittest.mock import patch

        from isaacvision.dataset import replay as module

        calls = []
        render = _Context.render

        def counted(context, *, ablate=(), replace=None):
            if replace is not None:
                calls.append((context.number, replace[1]))
            return render(context, ablate=ablate, replace=replace)

        def factory():
            def label(evidence, replay):
                for _ in range(2):
                    self.assertEqual(replay.matching_candidates("p0", "rgb", lambda rgb: rgb),
                                     ("original",))
                self.assertEqual(replay.matching_candidates("p0", "masked", lambda rgb: b"hidden"),
                                 ("color", "original"))
                return TaskLabels({"screen": {"playable": True}}, {
                    "/screen/playable": LeafConclusion("VALUE", _RULE)})
            return label

        with patch.object(_Context, "render", counted):
            cached = self.check(_Backend(), factory=factory)
            self.assertIsInstance(cached, ReplayCheck)
            self.assertEqual(calls, [(1, "color"), (1, "original"), (2, "color"), (2, "original")])
            calls.clear()
            with patch.object(module, "_MAX_COMPARISON_CACHE", 0):
                self.assertEqual(self.check(_Backend(), factory=factory), cached)
                self.assertEqual(len(calls), 12)

    def test_comparison_rejects_a_transform_change_for_the_same_input(self):
        def factory():
            def label(evidence, replay):
                replay.matching_candidates("p0", "slot", lambda rgb: rgb)
                replay.matching_candidates("p0", "slot", lambda rgb: b"hidden")
                return _value_labeler()(evidence, replay)
            return label

        self.assertEqual(self.check(_Backend(), factory=factory).rule_id, "AL-REP-01")

    def test_exact_full_input_matching_rejects_zero_alternatives(self):
        def factory():
            def label(evidence, replay):
                matches = replay.matching_candidates("p0", "full", lambda rgb: rgb + b"context")
                self.assertEqual(matches, ("original",))
                return _value_labeler()(evidence, replay)
            return label

        self.assertIsInstance(self.check(_Backend(), factory=factory), ReplayCheck)
        self.assertEqual(self.check(_Backend("no-candidate"), factory=factory).rule_id, "AL-RPL-04")

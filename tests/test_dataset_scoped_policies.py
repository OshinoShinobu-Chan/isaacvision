"""Synthetic multi-domain scoped policies; no real capture scope is certified."""

import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from isaacvision.dataset import index, replay
from tests.test_dataset_index import (
    _TASKS,
    _authority,
    _Fixture,
    _policy,
    _project,
    _world,
)

_CALLS = ("validate_frame", "validate_rejections", "project", "world_box", "certify")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _scope(f):
    m = f.manifest
    return (f.origin, m["environment_sha256"], f.backend, f.version, f.width, f.height)


def _frame_scope(frame):
    row = frame["row"]
    return (frame["origin"], frame["environment_sha256"], frame["backend_id"],
            frame["backend_version"], row["width"], row["height"])


def _layout(f):
    scene = f.rows[0]["scene_ref"]["path"]
    f.put(scene, {**f.get(scene), "split": "train", "template": {"layout_sha256": "a" * 64}})
    f.rows[0]["scene_ref"] = f.ref(scene)
    f.seal()


def _scoped(f, calls):
    """Bind callbacks to one exact fixture domain and count every call."""
    policy, scope = _policy(f), _scope(f)
    rgb, prefix = (20, "h:") if f.origin == "human" else (4, "c:")

    def validate_frame(frame):
        _require(_frame_scope(frame) == scope, "foreign frame scope")
        calls["validate_frame"] += 1

    def validate_rejections(tasks, rejected):
        _require(tasks["TG-D-PLAYER"].labels["value"] == rgb, "foreign rejection tasks")
        calls["validate_rejections"] += 1

    def certify(domain, rows):
        rows = list(rows)
        _require(tuple(domain) == scope, "foreign domain certification")
        _require(rows and all(_frame_scope(r["frame"]) == scope for r in rows),
                 "foreign certification row")
        calls["certify"] += 1
        return dict.fromkeys(("rules", "resources", "coverage", "tests", "dictionary"), "a" * 64)

    def world_box(labels, subject, route):
        _require(labels == _world(rgb).labels, "foreign world box")
        calls["world_box"] += 1
        return _authority(labels, subject, route)

    def project(uid, tasks):
        _require(uid.startswith(prefix) and tasks["TG-D-PLAYER"].labels["value"] == rgb,
                 "foreign projection")
        calls["project"] += 1
        return _project(uid, tasks)

    return replace(policy, validate_frame=validate_frame, validate_rejections=validate_rejections,
                   certify=certify, world_box=world_box, project=project)


def _declining(f):
    """Approve one room decline for this domain only."""
    task, code, detail = "TG-6A-ROOM", "AL-ROOM-04", "no visual proof"

    def new_labeler():
        def decline(evidence, replay_pass):
            raise replay.TaskDeclined(code, detail)
        return decline

    def project(uid, tasks):
        _require(set(tasks) == {"TG-1-SCREEN", *_TASKS} - {task}, "unexpected checked tasks")
        yield index.Projection("B", "frame", "world", tasks["TG-B-WORLD"])

    policy = _policy(f, override={task: replay.TaskRule(new_labeler, lambda *_: frozenset({"/value"}))})
    return replace(policy, project=project, task_rejections=frozenset({(task, code, detail)}))


class _ScopedPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.human = _Fixture(self.root / "human", frames=2)
        self.game = _Fixture(self.root / "controlled", origin="controlled", frames=1,
                             color=(2, 3, 4, 255))
        _layout(self.game)
        self.calls = {"human": Counter(), "controlled": Counter()}
        self.policies = {f.origin: _scoped(f, self.calls[f.origin]) for f in (self.human, self.game)}
        self.scoped = index.ScopedPolicies(
            [(_scope(f), self.policies[f.origin]) for f in (self.human, self.game)])
        self.roots = [self.human.root, self.game.root]

    def _one(self, f, policy=None):
        return index.ScopedPolicies([(_scope(f), self.policies[f.origin] if policy is None else policy)])

    def _reset(self):
        for calls in self.calls.values():
            calls.clear()

    def _expect(self, human, controlled):
        self.assertEqual((
            tuple(self.calls["human"][n] for n in _CALLS),
            tuple(self.calls["controlled"][n] for n in _CALLS)), (human, controlled))

    def test_callbacks_dispatch_by_domain_through_publish_merge_and_read(self):
        h, g = self.human, self.game
        h_out, g_out = self.root / "human-release", self.root / "game-release"
        h_pin = index.publish(h_out, [h.root], self._one(h))
        self._expect((2, 2, 2, 16, 1), (0, 0, 0, 0, 0))
        g_pin = index.publish(g_out, [g.root], self._one(g))
        self._expect((2, 2, 2, 16, 1), (1, 1, 1, 8, 1))
        self._reset()
        mixed, merged = self.root / "mixed", self.root / "merged"
        mixed_pin = index.publish(mixed, self.roots, self.scoped)
        self._expect((2, 2, 2, 16, 1), (1, 1, 1, 8, 1))
        self._reset()
        merged_pin = index.merge(merged, [(h_out, h_pin), (g_out, g_pin)], self.roots, self.scoped)
        self.assertEqual(mixed_pin, merged_pin)
        self._expect((2, 2, 2, 16, 1), (1, 1, 1, 8, 1))
        self._reset()
        origins = Counter(s["trace"]["origin"] for b in index.iter_batches(
            mixed, mixed_pin, self.roots, split="train", view="B", policy=self.scoped) for s in b)
        # Both human parents are validated; one is an unselected duplicate.
        self.assertEqual(origins, Counter({"human": 1, "controlled": 1}))
        self._expect((2, 2, 2, 16, 0), (1, 1, 1, 8, 0))

    def test_listed_domains_must_match_whole_index_without_scope_fallback(self):
        h, policy = self.human, self.policies["human"]
        with self.assertRaises(ValueError):
            index.publish(self.root / "extra-listed", [h.root], self.scoped)
        h_out = self.root / "h-solo"
        h_pin = index.publish(h_out, [h.root], self._one(h))
        with self.assertRaises(ValueError):
            index.merge(self.root / "missing-listed", [(h_out, h_pin)], [h.root], self.scoped)
        env = h.manifest["environment_sha256"]
        for n, scope in enumerate((("human", "f" * 64, h.backend, h.version, h.width, h.height),
                                   ("human", env, h.backend, h.version,
                                    h.width * 2, h.height * 2))):
            with self.subTest(scope=scope):
                wrong = index.ScopedPolicies([(scope, policy)])
                with self.assertRaises(ValueError):
                    index.publish(self.root / f"wrong-{n}", [h.root], wrong)
                self.assertFalse((self.root / f"wrong-{n}").exists())
                with self.assertRaises(ValueError):
                    next(index.iter_batches(h_out, h_pin, [h.root], split="train",
                                             view="B", policy=wrong))

    def test_merged_hud_geometry_is_local_to_each_parent_size(self):
        large = _Fixture(self.root / "large", size=(1280, 720), frames=1)
        human = _scoped(large, Counter())
        policy = index.ScopedPolicies([(_scope(large), human),
                                       (_scope(self.game), self.policies["controlled"])])
        releases = []
        for fixture, local in ((large, human), (self.game, self.policies["controlled"])):
            out = self.root / f"{fixture.origin}-export"
            releases.append((out, index.publish(out, [fixture.root], self._one(fixture, local))))
        roots = [large.root, self.game.root]
        merged = self.root / "merged"
        pin = index.merge(merged, releases, roots, policy)
        batches = index.iter_batches(merged, pin, roots, split="train", view="A", policy=policy)
        sizes = {s["trace"]["origin"]: s["size"] for batch in batches for s in batch}
        self.assertEqual(sizes, {"human": [75, 76], "controlled": [74, 76]})

    def test_trusted_exports_require_merge_and_bind_their_own_domain(self):
        h, g = self.human, self.game
        h_out = self.root / "trusted-h"
        h_pin = index.publish(h_out, [h.root], self._one(h))
        export = (h_pin, h.origin, h.backend, h.version,
                  h.manifest["environment_sha256"], h.width, h.height)
        foreign_h = replace(self.policies["human"], registry=replay.ReplayRegistry(),
                            trusted_exports=frozenset({export}))
        with self.assertRaises((ValueError, replay.ReplayError)):
            index.publish(self.root / "raw-trusted", [h.root],
                          index.ScopedPolicies([(_scope(h), foreign_h)]))
        self.assertFalse((self.root / "raw-trusted").exists())
        self.assertEqual(index.merge(self.root / "foreign", [(h_out, h_pin)], [h.root],
                                     index.ScopedPolicies([(_scope(h), foreign_h)])), h_pin)
        foreign = replace(self.policies["human"], registry=replay.ReplayRegistry())
        with self.assertRaisesRegex(replay.ReplayError, "no trusted replay adapter"):
            index.merge(self.root / "unreviewed", [(h_out, h_pin)], [h.root], self._one(h, foreign))
        with self.assertRaises(ValueError):
            index.ScopedPolicies([(_scope(h), foreign), (_scope(g), replace(
                self.policies["controlled"], trusted_exports=frozenset({export})))])

    def test_rejection_approvals_do_not_cross_domain_boundaries(self):
        h, g = self.human, self.game
        h_policy, g_policy = _declining(h), _declining(g)
        h_out, g_out = self.root / "decline-h", self.root / "decline-g"
        h_pin = index.publish(h_out, [h.root], self._one(h, h_policy))
        g_pin = index.publish(g_out, [g.root], self._one(g, g_policy))
        unapproved_g = replace(g_policy, task_rejections=frozenset())
        with self.assertRaises((ValueError, replay.ReplayError)):
            index.publish(self.root / "cross-decline", self.roots, index.ScopedPolicies([
                (_scope(h), h_policy), (_scope(g), unapproved_g)]))
        self.assertFalse((self.root / "cross-decline").exists())
        for name, pair in (
                ("game-unapproved", (h_policy, unapproved_g)),
                ("human-unapproved", (replace(h_policy, task_rejections=frozenset()), g_policy))):
            with self.subTest(name=name), self.assertRaises((ValueError, replay.ReplayError)):
                index.merge(self.root / name, [(h_out, h_pin), (g_out, g_pin)], self.roots,
                            index.ScopedPolicies([(_scope(h), pair[0]), (_scope(g), pair[1])]))
            self.assertFalse((self.root / name).exists())
        both = index.ScopedPolicies([(_scope(h), h_policy), (_scope(g), g_policy)])
        out = self.root / "approved"
        pin = index.merge(out, [(h_out, h_pin), (g_out, g_pin)], self.roots, both)
        # An approved export authorizes its replay transcript only. The human
        # task decline must still pass the local policy for that exact scope.
        export = (h_pin, h.origin, h.backend, h.version, h.manifest["environment_sha256"],
                  h.width, h.height)
        restricted = replace(h_policy, registry=replay.ReplayRegistry(), task_rejections=frozenset(),
                             trusted_exports=frozenset({export}))
        scoped = index.ScopedPolicies([(_scope(h), restricted), (_scope(g), g_policy)])
        with self.assertRaisesRegex(ValueError, "unapproved task rejection"):
            index.merge(self.root / "denied", [(h_out, h_pin), (g_out, g_pin)], self.roots, scoped)
        self.assertFalse((self.root / "denied").exists())
        with self.assertRaisesRegex(ValueError, "unapproved task rejection"):
            next(index.iter_batches(out, pin, self.roots, split="train", view="B", policy=scoped))

    def test_required_frames_are_checked_per_domain_before_publish_merge_and_batch(self):
        h, g = self.human, self.game
        h_out, g_out = self.root / "req-h", self.root / "req-g"
        h_pin = index.publish(h_out, [h.root], self._one(h))
        g_pin = index.publish(g_out, [g.root], self._one(g))
        mixed = self.root / "req-mixed"
        mixed_pin = index.publish(mixed, self.roots, self.scoped)
        own = index.ScopedPolicies([
            (_scope(h), replace(self.policies["human"],
                                required_frames=frozenset({h.rows[1]["frame_uid"]}))),
            (_scope(g), replace(self.policies["controlled"],
                                required_frames=frozenset({g.rows[0]["frame_uid"]})))])
        own_pin = index.publish(self.root / "req-own", self.roots, own)
        self.assertTrue(sum(len(b) for b in index.iter_batches(
            self.root / "req-own", own_pin, self.roots, split="train", view="B", policy=own)))
        wrong = index.ScopedPolicies([
            (_scope(h), self.policies["human"]),
            (_scope(g), replace(self.policies["controlled"],
                                required_frames=frozenset({h.rows[0]["frame_uid"]})))])
        calls = (
            ("publish", lambda: index.publish(self.root / "bad-publish", self.roots, wrong)),
            ("merge", lambda: index.merge(self.root / "bad-merge",
                                          [(h_out, h_pin), (g_out, g_pin)], self.roots, wrong)),
            ("batch", lambda: next(index.iter_batches(
                mixed, mixed_pin, self.roots, split="train", view="B", policy=wrong))))
        for name, call in calls:
            with self.subTest(name=name), self.assertRaises(ValueError):
                call()
        self.assertFalse((self.root / "bad-publish").exists())
        self.assertFalse((self.root / "bad-merge").exists())


if __name__ == "__main__":
    unittest.main()

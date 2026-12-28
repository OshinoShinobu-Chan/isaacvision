"""Portable synthetic publication vectors. No real capture scope is certified."""

import hashlib
import json
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import zstandard as zstd

from isaacvision.controlled.room import basic_room
from isaacvision.controlled.world import basic_world
from isaacvision.dataset import coverage, index, replay, views
from tests.test_dataset_replay import _Backend, _Context
from tests.test_dataset_source import _Fixture as _SourceFixture

_HUD_SIZE = (854, 480)


def _Fixture(root: Path, **kwargs):
    """Build a full-size synthetic source unless the caller overrides its size."""
    kwargs.setdefault("size", _HUD_SIZE)
    return _SourceFixture(root, **kwargs)


_CROP = views.WorldCropPolicy("test", (1,) * 4, (12, 12))
_TASKS = ("TG-B-WORLD", "TG-6A-ROOM", "TG-6B-DOORS-ENTR", "TG-6A-GEOMETRY", "TG-2D-TRINKET", "TG-D-PLAYER")


def _target(value):
    return replay.TaskLabels({"value": value}, {"/value": replay.LeafConclusion("VALUE", "AL-TPL-01")})


def _world(x):
    return basic_world._detector({lane: [] for lane in coverage.WORLD_LANES} | {
        "player": [(x, 5, x + 30, 30)]})


def _project(uid, tasks):
    yield index.Projection("B", "frame", "world", tasks["TG-B-WORLD"])
    room, doors = tasks["TG-6A-ROOM"], tasks["TG-6B-DOORS-ENTR"]
    yield index.Projection("E", "frame", "room", replay.TaskLabels(
        {"room": {**room.labels["room"], **doors.labels["room"]}}, {**room.leaves, **doors.leaves}))
    hud = views.hud_crop_index(uid, "held_trinkets", "trinket_0")
    yield index.Projection("A", hud["subject"], hud["route"], tasks["TG-2D-TRINKET"], hud)
    for offset in range(8):
        key = f"player-{offset}"
        box, _ = _authority(None, key, "player")
        crop = views.world_crop_index(uid, key, "player", box, _CROP)
        yield index.Projection("D", key, "player", tasks["TG-D-PLAYER"], crop, ("visible",))


def _authority(labels, subject, route):
    x = int(subject.split("-")[-1])
    return (x, 5, x+30, 30), _CROP


def _certify(scope, rows):
    if list(scope[4:]) != list(_HUD_SIZE) or not list(rows):
        raise ValueError("empty synthetic domain")
    return dict.fromkeys(("rules", "resources", "coverage", "tests", "dictionary"), "a" * 64)


class _Solid(_Backend):
    replacement_failure = None

    def __init__(self, fixture):
        super().__init__()
        self.fixture = fixture

    @contextmanager
    def restore(self, evidence):
        class Context(_Context):
            def render(inner, *, ablate=(), replace=None):
                if replace is not None and self.replacement_failure:
                    raise self.replacement_failure
                return bytes(len(self.fixture.pixels)) if ablate else self.fixture.pixels
        yield Context(self.fixture.width * self.fixture.height, 0, None)


def _policy(*fixtures, override=None):
    entries = []
    screen = replay.TaskLabels({"screen": {"playable": True}}, {
        "/screen/playable": replay.LeafConclusion("VALUE", "AL-SCR-01")})
    rules = {"TG-1-SCREEN": replay.TaskRule(lambda: lambda e, r: screen,
                                             lambda *args: frozenset({"/screen/playable"}))}
    for task in _TASKS:
        rules[task] = replay.TaskRule(lambda: lambda e, r: _target(r.model_rgb[0]),
                                      lambda *args: frozenset({"/value"}))
    rules["TG-B-WORLD"] = replay.TaskRule(lambda: lambda e, r: _world(r.model_rgb[0]),
                                           lambda *args: frozenset(_world(0).leaves))
    for task, make in (("TG-6A-ROOM", lambda: basic_room._room_projection(1)),
                       ("TG-6A-GEOMETRY", basic_room._geometry_projection),
                       ("TG-6B-DOORS-ENTR", basic_room._three_projection)):
        rules[task] = replay.TaskRule(lambda make=make: lambda e, r: make(),
                                      lambda *args, make=make: frozenset(make().leaves))
    if override:
        rules.update(override)
    for f in fixtures:
        entries.append(replay.ReplayRegistration(f.backend, f.version, f.manifest["environment_sha256"],
                                                 f.origin, f.width, f.height, _Solid(f), rules))
    return index.ReleasePolicy("a"*64, replay.ReplayRegistry(entries), _TASKS, _project, _authority,
                               _certify)


class _IndexTests(unittest.TestCase):
    def test_candidate_payload_matches_reader_and_binds_only_model_context(self):
        rgb = bytes(854 * 480 * 3)
        world = views.world_crop_index("frame-a", "player-0", "player", (4, 5, 34, 30), _CROP)
        hud = views.hud_crop_index("frame-a", "held_trinkets", "trinket_0")
        for crop in (world, hud):
            payload = index.crop_input_bytes(rgb, crop, expected=crop)
            self.assertEqual(hashlib.sha256(payload).hexdigest(),
                             index.model_input_key(rgb, crop["view"], crop["route"], crop))
            context, pixels = payload.split(b"\0", 1)
            visible = {"route": crop["route"]}
            if crop is world:
                visible.update(source_px=crop["source_px"], source_on_canvas_px=crop["source_on_canvas_px"])
            self.assertEqual(json.loads(context), [crop["view"], crop["canvas_px"], visible])
            self.assertEqual(pixels, views.restore_crop(rgb, crop, expected=crop))
            other = {**crop, "frame_uid": "frame-b"}
            self.assertEqual(index.crop_input_bytes(rgb, other, expected=other), payload)
            with self.assertRaises(ValueError):
                index.crop_input_bytes(rgb, other, expected=crop)
        shifted = views.world_crop_index("frame-a", "player-0", "player", (5, 5, 35, 30), _CROP)
        self.assertNotEqual(index.crop_input_bytes(rgb, world, expected=world),
                            index.crop_input_bytes(rgb, shifted, expected=shifted))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.human = _Fixture(self.root / "human", frames=2)
        self.game = _Fixture(self.root / "controlled", origin="controlled", frames=1, color=(2, 3, 4, 255))
        self.layout("train")
        self.policy = _policy(self.human, self.game)
        self.out = self.root / "out"

    def layout(self, split):
        game = self.game
        scene = game.rows[0]["scene_ref"]["path"]
        game.put(scene, {**game.get(scene), "split": split, "template": {"layout_sha256": "a" * 64}})
        game.rows[0]["scene_ref"] = game.ref(scene)
        game.seal()

    def change(self, path, edit):
        """Simulate an incompatible producer which correctly pins its own files."""
        name = path + "-00000.jsonl.zst"
        shard = self.out / name
        rows = [json.loads(row) for row in zstd.ZstdDecompressor().decompress(
            shard.read_bytes()).splitlines()]
        edit(rows[0])
        encoded = zstd.ZstdCompressor().compress(b"".join(json.dumps(row).encode()+b"\n" for row in rows))
        shard.write_bytes(encoded)
        path = self.out / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["files"][name] = {"bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()}
        path.write_bytes(json.dumps(manifest).encode())
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_mixed_release_is_idempotent_and_reads_all_views(self):
        sources = [self.human.root, self.game.root]
        releases = [(self.root / str(i), index.publish(self.root / str(i), [p], self.policy))
                    for i, p in enumerate(sources)]
        pin = index.merge(self.out, releases + releases, sources, self.policy)
        self.assertEqual(index.merge(self.root / "again", reversed(releases), sources, self.policy), pin)
        manifest = json.loads((self.out / "manifest.json").read_bytes())
        self.assertEqual(manifest["counts"]["duplicates"], 11)
        for view in "BEAD":
            batches = list(index.iter_batches(self.out, pin, sources, split="train", view=view,
                                              batch_size=3, policy=self.policy))
            samples = [s for batch in batches for s in batch]
            self.assertEqual({s["trace"]["origin"] for s in samples}, {"human", "controlled"})
            self.assertEqual(len(samples), 16 if view == "D" else 2)
            for sample in samples:
                w, h = sample["size"]
                self.assertEqual(len(sample["rgb"]), w*h*3)
                if view == "E":
                    self.assertEqual(sample["labels"]["room"]["room_type_id"], 1)
                    self.assertEqual(sample["loss_mask"], {"/room/room_type_id": True})
                elif view == "B":
                    self.assertEqual(sample["labels"], _world(4 if sample["trace"]["origin"] == "controlled"
                                                               else 20).labels)
                    self.assertNotIn("loss_mask", sample)
                else:
                    self.assertEqual(sample["labels"]["value"], 4 if sample["trace"]["origin"] == "controlled" else 20)
                self.assertLessEqual(set(sample["context"]), {"route", "source_px", "source_on_canvas_px"})
        sets = [{(s["trace"]["frame_uid"], s["trace"]["subject"]) for batch in
                 index.iter_batches(self.out, pin, sources, split="train", view="D", subset=n, policy=self.policy)
                 for s in batch} for n in (25, 50, 100)]
        self.assertTrue(sets[0] < sets[1] < sets[2])
        self.assertEqual(list(map(len, sets)), [4, 8, 16])
        self.assertEqual(self.human.get("source.json")["state"], "pending")

    def test_merge_replays_independently_even_if_a_producer_is_self_consistent(self):
        roots = [self.game.root]
        fabricated = replay.TaskRule(lambda: lambda e, r: _world(333),
                                     lambda *args: frozenset(_world(333).leaves))
        producer = _policy(self.game, override={"TG-B-WORLD": fabricated})
        pin = index.publish(self.out, roots, producer)
        target = self.root / "merged"
        with self.assertRaisesRegex(ValueError, "local replay"):
            index.merge(target, [(self.out, pin)], roots, self.policy)
        self.assertFalse(target.exists())

    def test_merge_runs_local_validator_for_unprojected_parent(self):
        roots = [self.game.root]
        pin = index.publish(self.out, roots, self.policy)

        def reject(*args):
            raise replay.ReplayError("AL-CER-01", "local validator rejected")

        rule = replay.TaskRule(lambda: lambda e, r: _target(r.model_rgb[0]), reject)
        local = _policy(self.game, override={"TG-6B-DOORS-ENTR": rule})
        target = self.root / "merged"
        with self.assertRaisesRegex(replay.ReplayError, "local validator rejected"):
            index.merge(target, [(self.out, pin)], roots, local)
        self.assertFalse(target.exists())

    def _partial(self, factory, validator=None):
        task = "TG-6A-ROOM"
        rule = replay.TaskRule(factory, validator or (lambda *_: frozenset({"/value"})))

        def project(uid, tasks):
            self.assertEqual(set(tasks), {"TG-1-SCREEN", *_TASKS} - {task})
            yield index.Projection("B", "frame", "world", tasks["TG-B-WORLD"])

        return replace(_policy(self.game, override={task: rule}), project=project,
                       task_rejections=frozenset({(task, "AL-ROOM-04", "no visual proof")}))

    @staticmethod
    def _decline(*_):
        raise replay.TaskDeclined("AL-ROOM-04", "no visual proof")

    def test_task_decline_is_reproduced_recorded_and_never_used_as_supervision(self):
        calls = []

        def decline(evidence, renderer):
            calls.append(renderer)
            self._decline()

        policy = self._partial(lambda: lambda e, r: decline(e, r))
        roots = [self.game.root]
        pin = index.publish(self.out, roots, policy)
        self.assertEqual(len(calls), 2)
        self.assertIsNot(calls[0], calls[1])
        (record, _, _), = list(index._read(self.out, pin))
        checks = record["tasks"]
        self.assertEqual(checks["TG-6A-ROOM"], {
            "status": "rejected", "rule": "AL-ROOM-04", "detail": "no visual proof",
            "replay_sha256": checks["TG-B-WORLD"]["replay_sha256"]})
        for view, expected in (("B", 1), ("E", 0)):
            batches = list(index.iter_batches(self.out, pin, roots, policy=policy, split="train", view=view))
            self.assertEqual(len(batches), expected)
        self.assertEqual(index.merge(self.root / "merged", [(self.out, pin)], roots, policy), pin)
        self.assertEqual(len(calls), 4)
        with self.assertRaisesRegex(ValueError, "local replay"):
            index.merge(self.root / "disagree", [(self.out, pin)], roots, self.policy)
        with self.assertRaisesRegex(ValueError, "unapproved"):
            next(index.iter_batches(self.out, pin, roots, policy=self.policy, split="train", view="B"))
        with self.assertRaisesRegex(ValueError, "parent"):
            index.publish(self.root / "parent", roots, replace(policy, project=lambda *_: [
                index.Projection("E", "frame", "room", _target(2))]))

    def test_approved_foreign_declines_still_require_complete_evidence_and_pinned_reason(self):
        policy = self._partial(lambda: lambda *_: self._decline())
        g = self.game
        for i, edit in enumerate((None, lambda r: r.update(detail="unknown"),
                                  lambda r: r.update(labels={}), lambda r: r.update(replay_sha256="a" * 64))):
            self.out = self.root / f"foreign-decline-{i}"
            pin = index.publish(self.out, [g.root], policy)
            if edit is not None:
                pin = self.change("index/tasks", lambda t, edit=edit: edit(t["TG-6A-ROOM"]))
            spec = (pin, g.origin, g.backend, g.version, g.manifest["environment_sha256"],
                    g.width, g.height)
            foreign = replace(policy, registry=replay.ReplayRegistry(), trusted_exports=frozenset({spec}))
            target = self.root / f"import-{i}"
            if edit is None:
                self.assertEqual(index.merge(target, [(self.out, pin)], [g.root], foreign), pin)
            else:
                with self.subTest(i=i), self.assertRaisesRegex(ValueError, "rejection"):
                    index.merge(target, [(self.out, pin)], [g.root], foreign)
                with self.subTest(i=i), self.assertRaisesRegex(ValueError, "rejection"):
                    next(index.iter_batches(self.out, pin, [g.root], policy=policy, split="train", view="B"))
                self.assertFalse(target.exists())

    def test_other_allowed_decline_for_wrong_parent_blocks_release_import_and_training(self):
        wrong = "TG-6A-ROOM", "AL-ROOM-04", "other visual condition"

        def decline(*args):
            raise replay.TaskDeclined(*wrong[1:])

        def validate(tasks, rejected):
            self.assertIsInstance(rejected, frozenset)
            self.assertEqual(set(tasks), {"TG-1-SCREEN", *_TASKS} - {wrong[0]})
            if wrong in rejected and tasks["TG-B-WORLD"].labels == _world(4).labels:
                raise ValueError("condition conflicts with world")

        producer = self._partial(lambda: lambda *_: decline())
        producer = replace(producer, task_rejections=producer.task_rejections | {wrong})
        g = self.game
        pin = index.publish(self.out, [g.root], producer)
        spec = (pin, g.origin, g.backend, g.version, g.manifest["environment_sha256"],
                g.width, g.height)
        policy = replace(producer, validate_rejections=validate, trusted_exports=frozenset({spec}))
        with self.assertRaisesRegex(ValueError, "condition conflicts"):
            index.publish(self.root / "rejected", [g.root], policy)
        with self.assertRaisesRegex(ValueError, "condition conflicts"):
            index.merge(self.root / "merged", [(self.out, pin)], [g.root], policy)
        with self.assertRaisesRegex(ValueError, "condition conflicts"):
            next(index.iter_batches(self.out, pin, [g.root], policy=policy, split="train", view="B"))
        self.assertFalse((self.root / "rejected").exists())
        self.assertFalse((self.root / "merged").exists())

    def test_rejection_cannot_hide_validation_failure_mutation_or_restore_disagreement(self):
        def changed(e, r):
            e.row["frame_id"] += 1
            self._decline()

        valid = lambda *_: _target(1)
        labels = iter((self._decline, valid))
        for i, (policy, code) in enumerate((
            (self._partial(lambda: lambda *_: _target(1), self._decline), "AL-ROOM-04"),
            (self._partial(lambda: lambda e, r: changed(e, r)), "AL-FRM-01"),
            (self._partial(lambda: next(labels)), "AL-REP-01"),
            (replace(self._partial(lambda: lambda *_: self._decline()), task_rejections=frozenset()),
             "AL-ROOM-04"),
        )):
            with self.subTest(i=i), self.assertRaisesRegex(replay.ReplayError, code):
                index.publish(self.out, [self.game.root], policy)
            self.assertFalse(self.out.exists())

    def test_local_rejections_cannot_cover_screen_replay_or_unregistered_tasks(self):
        for task, rule in (("TG-1-SCREEN", "AL-ROOM-04"), ("TG-UNKNOWN", "AL-ROOM-04"),
                           *(("TG-6A-ROOM", f"AL-{k}-01") for k in (
                               "RPL", "FRM", "REP", "SCR", "CER", "SYS", "LBL", "ENU"))):
            policy = replace(self.policy, task_rejections=frozenset({(task, rule, "no proof")}))
            with self.subTest(task=task, rule=rule), self.assertRaisesRegex(ValueError, "rejection policy"):
                index.publish(self.out, [], policy)

    def test_adapter_failure_with_approved_text_aborts_release(self):
        def label(e, r):
            r.candidate_rgb("p0", "color")
            self.fail("the renderer should fail")

        policy = self._partial(lambda: lambda e, r: label(e, r))
        backend, _ = policy.registry.lookup(self.game.manifest, self.game.rows[0])
        for error in (replay.ReplayError, replay.TaskDeclined):
            backend.replacement_failure = error("AL-ROOM-04", "no visual proof")
            with self.subTest(error=error), self.assertRaisesRegex(replay.ReplayError, "no visual proof"):
                index.publish(self.out, [self.game.root], policy)
            self.assertFalse(self.out.exists())

    def test_ordinary_error_or_different_reviewed_declines_abort_release(self):
        def error(*_):
            raise replay.ReplayError("AL-ROOM-04", "no visual proof")

        def other(*_):
            raise replay.TaskDeclined("AL-ROOM-04", "different visual reason")

        choices = iter((self._decline, other))
        policy = self._partial(lambda: next(choices))
        approved = policy.task_rejections | {("TG-6A-ROOM", "AL-ROOM-04", "different visual reason")}
        for case, rule in ((self._partial(lambda: error), "AL-ROOM-04"),
                           (replace(policy, task_rejections=approved), "AL-REP-01")):
            with self.subTest(rule=rule), self.assertRaisesRegex(replay.ReplayError, rule):
                index.publish(self.out, [self.game.root], case)
            self.assertFalse(self.out.exists())

    def test_same_replay_requests_must_belong_to_same_tasks_on_both_restores(self):
        def measured(e, r):
            r.candidate_rgb("p0", "color")
            return _target(1)

        def plain(e, r):
            return _target(1)

        def rule(first, second):
            sequence = iter((first, second))
            return replay.TaskRule(lambda: next(sequence), lambda *_: frozenset({"/value"}))

        policy = _policy(self.game, override={
            "TG-B-WORLD": rule(plain, measured), "TG-6A-ROOM": rule(measured, plain),
        })
        with self.assertRaisesRegex(replay.ReplayError, "AL-REP-01"):
            index.publish(self.out, [self.game.root], policy)
        self.assertFalse(self.out.exists())

    def test_frame_binding_also_checks_unselected_duplicate_parents(self):
        sources = [self.human.root]
        single = replace(self.policy, project=lambda uid, tasks: [next(_project(uid, tasks))])
        pin = index.publish(self.out, sources, single)
        omitted, = [doc["frame"]["row"]["frame_uid"]
                    for doc, _, selected in index._read(self.out, pin) if not selected]

        def validate(frame):
            if frame["row"]["frame_uid"] == omitted:
                raise ValueError("unapproved parent")

        policy = replace(single, validate_frame=validate)
        for call in (
            lambda: index.publish(self.root / "again", sources, policy),
            lambda: index.merge(self.root / "import", [(self.out, pin)], sources, policy),
            lambda: next(index.iter_batches(self.out, pin, sources, policy=policy, split="train", view="B")),
        ):
            with self.assertRaisesRegex(ValueError, "unapproved parent"):
                call()

    def test_required_selection_includes_duplicates_and_cannot_omit_a_source(self):
        roots = [self.human.root, self.game.root]
        single = replace(self.policy, project=lambda uid, tasks: [next(_project(uid, tasks))])
        pin = index.publish(self.out, roots[:1], single)
        expect = frozenset(row["frame_uid"] for f in (self.human, self.game) for row in f.rows)
        strict = replace(single, required_frames=expect)
        for call in (
            lambda: index.publish(self.root / "partial", roots[:1], strict),
            lambda: index.merge(self.root / "import", [(self.out, pin)], roots, strict),
            lambda: next(index.iter_batches(self.out, pin, roots, policy=strict, split="train", view="B")),
        ):
            with self.assertRaisesRegex(ValueError, "incomplete sealed frame selection"):
                call()
        self.assertFalse((self.root / "partial").exists())
        self.assertFalse((self.root / "import").exists())
        full = self.root / "full"
        full_pin = index.publish(full, roots, strict)
        self.assertEqual(len(list(index._read(full, full_pin))), 3)
        self.assertEqual(sum(len(batch) for batch in index.iter_batches(
            full, full_pin, roots, policy=strict, split="train", view="B")), 2)
        for invalid in (set(expect), frozenset({None}), frozenset({""})):
            with self.assertRaises(ValueError):
                index._policy(replace(single, required_frames=invalid))

    def test_foreign_approval_binds_manifest_origin_adapter_environment_and_size(self):
        h = self.human
        pin = index.publish(self.out, [h.root], self.policy)
        spec = (pin, h.origin, h.backend, h.version, h.manifest["environment_sha256"],
                h.width, h.height)
        for n, export in enumerate((spec, ("b"*64, *spec[1:]), (*spec[:-2], 32, 18))):
            policy = replace(self.policy, registry=replay.ReplayRegistry(),
                             trusted_exports=frozenset([export]))
            dest = self.root / f"foreign{n}"
            if n == 0:
                self.assertEqual(index.merge(dest, [(self.out, pin)], [h.root], policy), pin)
                with self.assertRaisesRegex(ValueError, "trusted replay"):
                    index.publish(self.root / "raw", [h.root], policy)
            else:
                with self.assertRaisesRegex(ValueError, "trusted replay"):
                    index.merge(dest, [(self.out, pin)], [h.root], policy)

    def test_replay_digest_must_be_shared_even_without_declines(self):
        g = self.game
        extra = "TG-2F-BOSS-BAR"
        rule = replay.TaskRule(lambda: lambda e, r: _target(1), lambda *_: frozenset({"/value"}))
        policy = replace(_policy(g, override={extra: rule}), tasks=(*_TASKS, extra))
        index.publish(self.out, [g.root], policy)
        pin = self.change("index/tasks", lambda t: t[extra].update(replay_sha256="f" * 64))
        spec = (pin, g.origin, g.backend, g.version, g.manifest["environment_sha256"],
                g.width, g.height)
        foreign = replace(policy, registry=replay.ReplayRegistry(), trusted_exports=frozenset({spec}))
        with self.assertRaisesRegex(ValueError, "same frame replay"):
            index.merge(self.root / "merge", [(self.out, pin)], [g.root], foreign)
        with self.assertRaisesRegex(ValueError, "same frame replay"):
            next(index.iter_batches(self.out, pin, [g.root], policy=policy, split="train", view="B"))

    def test_merge_checks_frame_binding_and_reprojects_all_items_before_publish(self):
        roots = [self.human.root]
        for n, (path, edit) in enumerate((
            ("index/frames", lambda f: f["row"].update(timestamp_ns=f["row"]["timestamp_ns"] + 1)),
            ("index/frames", lambda f: f.update(run_id="incorrect")),
            ("index/tasks", lambda t: t.pop("TG-B-WORLD")),
            ("index/tasks", lambda t: t["TG-B-WORLD"]["labels"].update(value=4)),
            ("index/tasks", lambda t: t["TG-6B-DOORS-ENTR"].update(replay_sha256="f" * 64)),
            ("index/crops", lambda c: c[-1]["source_px"].__setitem__(0, 12)),
            ("views/selection", lambda s: s["items"][0].update(input="b" * 64)),
        )):
            self.out = self.root / f"rel{n}"
            index.publish(self.out, roots, self.policy)
            pin = self.change(path, edit)
            target = self.root / f"merged{n}"
            with self.subTest(n=n), self.assertRaises(ValueError):
                index.merge(target, [(self.out, pin)], roots, self.policy)
            self.assertFalse(target.exists())

    def test_reader_rejects_reassigned_or_duplicated_selections_before_first_batch(self):
        human = _Fixture(self.root / "one-human", frames=1)
        for origin, fixture in (("human", human), ("controlled", self.game)):
            for case, edit in (
                ("partition", lambda s: s.update(split="test")),
                ("duplicate", lambda s: s["selected"].append(s["selected"][0])),
                ("subset", lambda s: s["selected"][0].__setitem__(1, 100)),
            ):
                self.out = self.root / f"{origin}-{case}"
                roots = [fixture.root]
                index.publish(self.out, roots, self.policy)
                pin = self.change("views/selection", edit)
                with self.subTest(origin=origin, case=case), self.assertRaises(ValueError):
                    next(index.iter_batches(self.out, pin, roots, policy=self.policy, split=(
                        "test" if case == "partition" else "train"), view="B", batch_size=1))

    def test_reader_rebuilds_crops_even_if_wrong_pixels_have_a_matching_input_digest(self):
        roots = [self.game.root]
        rgb = views.iv480(self.game.pixels, self.game.width, self.game.height)
        for case, view, n in (("absent", "A", 2), ("slot", "A", 2), ("world", "D", 3)):
            self.out = self.root / case
            pin = index.publish(self.out, roots, self.policy)
            (record, _, _), = list(index._read(self.out, pin))
            item = record["items"][n]
            uid = record["frame"]["row"]["frame_uid"]
            if case == "absent":
                wrong = None
            elif case == "slot":
                wrong = views.hud_crop_index(uid, "held_trinkets", "trinket_1")
            else:
                wrong = views.world_crop_index(uid, item["subject"], "player", (4, 4, 36, 30), _CROP)
            new_key = index._image(rgb, {**item, "crop": wrong}, wrong)[-1]
            self.change("index/crops", lambda c, n=n, wrong=wrong: c.__setitem__(n, wrong))
            pin = self.change(
                "views/selection",
                lambda s, n=n, new_key=new_key: s["items"][n].update(input=new_key),
            )
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, "crop"):
                next(index.iter_batches(self.out, pin, roots, split="train", view=view,
                                        batch_size=1, policy=self.policy))

    def test_reader_rejects_self_consistent_rewrites_even_with_fresh_pin(self):
        roots = [self.game.root]
        rgb = views.iv480(self.game.pixels, self.game.width, self.game.height)
        for case in ("box", "margin", "canvas", "version", "fill", "supervision", "conditions"):
            self.out = self.root / case
            pin = index.publish(self.out, roots, self.policy)
            (record, _, _), = list(index._read(self.out, pin))
            uid = record["frame"]["row"]["frame_uid"]
            item = record["items"][3]
            box, transform = _authority(None, item["subject"], item["route"])
            if case == "box":
                box = (7, 8, 37, 33)
            elif case == "margin":
                transform = replace(transform, margin_px=(2,) * 4)
            elif case == "canvas":
                transform = replace(transform, canvas_px=(32, 32))
            elif case == "version":
                transform = replace(transform, version="other")
            elif case == "fill":
                transform = replace(transform, fill_rgb=(7, 8, 9))
            elif case == "supervision":
                item["supervision"]["labels"]["value"] += 1
            else:
                item["conditions"] = ["other"]
            crop = views.world_crop_index(uid, item["subject"], item["route"], box, transform)
            item.update(crop=crop, basis=index._basis(crop, record["tasks"]))
            item["input"] = index._image(rgb, item, crop)[-1]
            item["projection_sha256"] = index.projection_digest(uid, item, record["tasks"])
            self.change("index/crops", lambda c, crop=crop: c.__setitem__(3, crop))
            item.pop("crop")
            pin = self.change("views/selection", lambda s, item=item: s["items"].__setitem__(3, item))
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, "local projection"):
                next(index.iter_batches(self.out, pin, roots, split="train", view="B",
                                        batch_size=1, policy=self.policy))

    def test_self_consistent_hud_size_substitution_fails_preflight_and_merge(self):
        roots = [self.game.root]
        rgb = views.iv480(self.game.pixels, self.game.width, self.game.height)
        for size in ((1708, 960), (1920, 1080)):
            self.out = self.root / f"wrong-size-{size[0]}"
            pin = index.publish(self.out, roots, self.policy)
            (record, _, _), = index._read(self.out, pin)
            uid = record["frame"]["row"]["frame_uid"]
            n, item = next((n, v) for n, v in enumerate(record["items"]) if v["view"] == "A")
            crop = views.hud_crop_index(uid, "held_trinkets", "trinket_0", native_size=size)
            key = index.model_input_key(rgb, "A", item["route"], crop)
            # The first substitution yields byte-identical model pixels.
            self.assertEqual(item["input"] == key, size == (1708, 960))
            item.update(input=key, basis=index._basis(crop, record["tasks"]))
            item["projection_sha256"] = index.projection_digest(uid, item, record["tasks"])
            self.change("index/crops", lambda c, n=n, crop=crop: c.__setitem__(n, crop))
            item.pop("crop")
            pin = self.change("views/selection", lambda s, n=n, item=item: s["items"].__setitem__(n, item))
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "stored crop"):
                next(index.iter_batches(self.out, pin, roots, split="train", view="B", policy=self.policy))
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "local projection"):
                index.merge(self.root / "refused", [(self.out, pin)], roots, self.policy)
            self.assertFalse((self.root / "refused").exists())

    def test_reader_reprojects_visible_passive_grid_from_same_frame_resources(self):
        task = "TG-2E-RESOURCES"
        slots = [{"slot": i} for i in range(8)]
        result = replay.TaskLabels({"hud": {"passive_items": {"slots": slots}}}, {
            f"/hud/passive_items/slots/{i}/slot": replay.LeafConclusion("VALUE", "AL-HUD-05")
            for i in range(8)})
        rule = replay.TaskRule(lambda: lambda e, r: result, lambda *args: frozenset(result.leaves))

        def passive(uid, grid):
            return views.hud_crop_index(uid, "passive_items", "passive_item_0",
                                        player_character_id=21, visible_grid=grid)

        def project(uid, tasks):
            count = len(tasks[task].labels["hud"]["passive_items"]["slots"])
            crop = passive(uid, {8: "grid_2x4", 12: "grid_2x6"}[count])
            yield index.Projection("A", crop["subject"], crop["route"], _target(1), crop)

        policy = replace(_policy(self.game, override={task: rule}), tasks=(task,), project=project)
        roots = [self.game.root]
        pin = index.publish(self.out, roots, policy)
        (record, _, _), = list(index._read(self.out, pin))
        uid = record["frame"]["row"]["frame_uid"]
        item, = record["items"]
        crop = passive(uid, "grid_2x6")
        item.update(crop=crop, basis=index._basis(crop, record["tasks"]))
        item["input"] = index._image(
            views.iv480(self.game.pixels, self.game.width, self.game.height), item, crop)[-1]
        item["projection_sha256"] = index.projection_digest(uid, item, record["tasks"])
        self.change("index/crops", lambda c: c.__setitem__(0, crop))
        item.pop("crop")
        pin = self.change("views/selection", lambda s: s["items"].__setitem__(0, item))
        with self.assertRaisesRegex(ValueError, "local projection"):
            next(index.iter_batches(self.out, pin, roots, split="train", view="A", policy=policy))

    def test_reader_requires_matching_local_policy_but_no_render_backend(self):
        roots = [self.game.root]
        pin = index.publish(self.out, roots, self.policy)

        def batch(policy):
            return next(index.iter_batches(self.out, pin, roots, split="train", view="D", policy=policy))

        self.assertEqual(len(batch(replace(self.policy, registry=replay.ReplayRegistry()))), 8)
        for policy in (None, object(), replace(self.policy, semantics_sha256="b" * 64),
                       replace(self.policy, tasks=_TASKS[:-1])):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                batch(policy)

    def test_reader_rejects_projector_mutations_before_first_batch(self):
        roots = [self.game.root]
        pin = index.publish(self.out, roots, self.policy)

        def mutate(uid, tasks):
            yield from _project(uid, tasks)
            # Even a change to an unrequested sibling after the last projection
            # must invalidate the entire preflight.
            tasks["TG-D-PLAYER"].labels["value"] += 1

        with self.assertRaisesRegex(ValueError, "projector changed"):
            next(index.iter_batches(self.out, pin, roots, split="train", view="B",
                                    batch_size=1, policy=replace(self.policy, project=mutate)))

    def test_invalid_policy_does_not_open_sources(self):
        def sources():
            self.fail("source iteration before validating policy")
            yield self.game.root

        with self.assertRaisesRegex(ValueError, "policy"):
            next(index.iter_batches(self.out, "0" * 64, sources(), split="train",
                                    view="A", policy=object()))

    def test_pending_missing_proofs_and_wrong_policy_block_publication(self):
        for policy in (replace(self.policy, registry=replay.ReplayRegistry()),
                       replace(self.policy, tasks=_TASKS[:-1]),
                       replace(self.policy, tasks=_TASKS[1:]),
                       replace(self.policy, certify=lambda scope, rows: {})):
            with self.assertRaises(ValueError):
                index.publish(self.out, [self.human.root], policy)
            self.assertFalse(self.out.exists())
        self.layout("targeted")
        with self.assertRaisesRegex(ValueError, "dedicated"):
            index.publish(self.out, [self.game.root], self.policy)

    def test_wrong_crop_parent_and_conflicting_inputs_reject(self):
        def wrong(uid, tasks):
            for item in _project(uid, tasks):
                if item.view == "D":
                    item.crop["source_px"][0] += 1
                yield item

        def conflict(uid, tasks):
            yield index.Projection("B", "frame", "world", _target(uid[-1]))

        for project, error in ((wrong, "authoritative"), (conflict, "conflicting visual")):
            with self.assertRaisesRegex(ValueError, error):
                index.publish(self.out, [self.human.root], replace(self.policy, project=project))
        self.assertFalse(self.out.exists())

    def test_cross_split_same_input_and_changed_sources_reject(self):
        self.game = _Fixture(self.root / "other", origin="controlled", frames=1)
        self.layout("test")
        with self.assertRaisesRegex(ValueError, "crosses partitions"):
            index.publish(self.out, [self.human.root, self.game.root], _policy(self.human, self.game))
        pin = index.publish(self.out, [self.human.root], self.policy)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            index.merge(self.root / "fail", [(self.out, pin)], [self.human.root],
                        replace(self.policy, semantics_sha256="b"*64))
        for roots, expected in (([], pin), ([self.human.root], "0"*64)):
            with self.assertRaises(ValueError):
                next(index.iter_batches(self.out, expected, roots, view="B", split="train", policy=self.policy))
        path = self.out / "index/tasks-00000.jsonl.zst"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "changed dataset"):
            next(index.iter_batches(self.out, pin, [self.human.root], view="B", split="train", policy=self.policy))

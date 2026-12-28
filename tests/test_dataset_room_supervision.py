"""Synthetic end-to-end room supervision vectors without native replay.

These tests build real measured room and door label projections, then let the
dataset index derive optional room-type supervision from checked evidence.
"""

from __future__ import annotations

import hashlib
import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import zstandard as zstd

from isaacvision.controlled.room import basic_room, dry_room
from isaacvision.controlled.world import basic_world
from isaacvision.dataset import coverage, index, replay, room_supervision
from tests.test_dataset_index import _authority, _certify, _Fixture, _Solid, _target

_TASKS = (
    "TG-B-WORLD",
    "TG-6A-ROOM",
    "TG-6A-GEOMETRY",
    "TG-6B-DOORS-ENTR",
    "TG-2D-TRINKET",
    "TG-D-PLAYER",
)
_SCREEN = "TG-1-SCREEN"
_ROOM = "TG-6A-ROOM"
_GEOMETRY = "TG-6A-GEOMETRY"
_DOORS = "TG-6B-DOORS-ENTR"
_TYPE = "/room/room_type_id"
_DECLINE = ("AL-ROOM-04", "missing tutorial room proof")
_SCREEN_LABELS = replay.TaskLabels(
    {"screen": {"playable": True}},
    {"/screen/playable": replay.LeafConclusion("VALUE", "AL-SCR-01")},
)


def _json_leaves(result):
    return {
        pointer: {"state": leaf.state, "rule_id": leaf.rule_id, "reason": leaf.reason}
        for pointer, leaf in result.leaves.items()
    }


def _merge(*results):
    room, leaves = {}, {}
    for result in results:
        room.update(deepcopy(result.labels["room"]))
        leaves.update(deepcopy(result.leaves))
    return replay.TaskLabels({"room": room}, leaves)


def _geometry(result=None):
    full = basic_room._room_projection(1) if result is None else result
    labels = deepcopy(full.labels)
    del labels["room"]["room_type_id"]
    leaves = {
        pointer: leaf for pointer, leaf in full.leaves.items() if pointer != _TYPE
    }
    return replay.TaskLabels(labels, leaves)


def _single_door():
    slot, box = dry_room.normal_door_boxes()[0]
    return basic_room._door_projection([basic_room._door_box(slot, "normal", box)])


def _world(bomb=False, *, projectile=False):
    lanes = {name: [] for name in coverage.WORLD_LANES}
    lanes["player"] = [(399, 308, 455, 374)] if bomb else [(87, 188, 143, 254)]
    if bomb:
        lanes["bomb"] = [(279, 150, 315, 192)]
    if projectile:
        lanes["projectile"] = [(340, 220, 350, 230)]
    return basic_world._detector(lanes)


def _checked_record(result, replay_sha):
    return {
        "labels": deepcopy(result.labels),
        "leaves": _json_leaves(result),
        "replay_sha256": replay_sha,
        "label_sha256": replay.validate_labels(result, frozenset(result.leaves)),
    }


def _rule(spec):
    if isinstance(spec, tuple):
        rule_id, detail = spec

        def new_labeler():
            def decline(evidence, replay_pass):
                raise replay.TaskDeclined(rule_id, detail)

            return decline

        return replay.TaskRule(new_labeler, lambda *args: frozenset())
    factory = spec if callable(spec) else (lambda: spec)
    return replay.TaskRule(
        lambda: lambda evidence, replay_pass: factory(),
        lambda evidence, replay_pass, result: frozenset(result.leaves),
    )


def _room_project(uid, tasks):
    yield index.Projection("B", "frame", "world", tasks["TG-B-WORLD"])
    if _GEOMETRY not in tasks or _DOORS not in tasks:
        return
    if _ROOM in tasks:
        yield index.Projection(
            "E", "frame", "room", _merge(tasks[_ROOM], tasks[_DOORS])
        )
    else:
        yield index.Projection(
            "E", "room_geometry", "room", _merge(tasks[_GEOMETRY], tasks[_DOORS])
        )


def _eager_full_project(uid, tasks):
    yield index.Projection("B", "frame", "world", tasks["TG-B-WORLD"])
    yield index.Projection(
        "E",
        "frame",
        "room",
        _merge(basic_room._room_projection(1), basic_room._three_projection()),
    )


def _eager_aux_project(uid, tasks):
    yield index.Projection("B", "frame", "world", tasks["TG-B-WORLD"])
    yield index.Projection(
        "E",
        "room_geometry",
        "room",
        _merge(_geometry(), basic_room._three_projection()),
    )


def _room_policy(
    fixture,
    *,
    room=None,
    geometry=None,
    doors=None,
    world=None,
    project=None,
    rejections=frozenset(),
):
    room_spec = room if room is not None else lambda: basic_room._room_projection(1)
    geometry_spec = geometry if geometry is not None else _geometry
    doors_spec = doors if doors is not None else basic_room._three_projection
    rules = {_SCREEN: _rule(_SCREEN_LABELS)}
    for task in _TASKS:
        if task == _ROOM:
            rules[task] = _rule(room_spec)
        elif task == _GEOMETRY:
            rules[task] = _rule(geometry_spec)
        elif task == _DOORS:
            rules[task] = _rule(doors_spec)
        elif task == "TG-B-WORLD":
            rules[task] = _rule(_world if world is None else world)
        else:
            rules[task] = replay.TaskRule(
                lambda: lambda evidence, replay_pass: _target(replay_pass.model_rgb[0]),
                lambda *args: frozenset({"/value"}),
            )
    entry = replay.ReplayRegistration(
        fixture.backend,
        fixture.version,
        fixture.manifest["environment_sha256"],
        fixture.origin,
        fixture.width,
        fixture.height,
        _Solid(fixture),
        rules,
    )
    return index.ReleasePolicy(
        "a" * 64,
        replay.ReplayRegistry([entry]),
        _TASKS,
        project or _room_project,
        _authority,
        _certify,
        task_rejections=frozenset(rejections),
    )


def _e_row(row):
    return next(item for item in row["items"] if item["view"] == "E")


class _RoomSupervisionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.game = _Fixture(
            self.root / "controlled",
            origin="controlled",
            frames=1,
            color=(2, 3, 4, 255),
        )
        scene = self.game.rows[0]["scene_ref"]["path"]
        self.game.put(
            scene,
            {
                **self.game.get(scene),
                "split": "train",
                "template": {"layout_sha256": "a" * 64},
            },
        )
        self.game.rows[0]["scene_ref"] = self.game.ref(scene)
        self.game.seal()
        self.roots = [self.game.root]

    def _aux(self, **overrides):
        rejections = {(_ROOM, *_DECLINE)}
        rejections.update(overrides.pop("rejections", ()))
        overrides.setdefault("doors", _single_door)
        return _room_policy(
            self.game, room=_DECLINE, rejections=rejections, **overrides
        )

    def _rewrite(self, folder, path, edit):
        name = path + "-00000.jsonl.zst"
        shard = folder / name
        rows = [
            json.loads(row)
            for row in zstd.ZstdDecompressor()
            .decompress(shard.read_bytes())
            .splitlines()
        ]
        edit(rows[0])
        encoded = zstd.ZstdCompressor().compress(
            b"".join(json.dumps(row).encode() + b"\n" for row in rows)
        )
        shard.write_bytes(encoded)
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["files"][name] = {
            "bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }
        raw = json.dumps(manifest).encode()
        manifest_path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def _tampered(self, policy, name, path, edit):
        out = self.root / name
        pin = index.publish(out, self.roots, policy)
        pin = self._rewrite(out, path, edit)
        with self.assertRaises(ValueError):
            next(
                index.iter_batches(
                    out,
                    pin,
                    self.roots,
                    split="train",
                    view="E",
                    batch_size=1,
                    policy=policy,
                )
            )
        target = self.root / (name + "-merged")
        with self.assertRaises(ValueError):
            index.merge(target, [(out, pin)], self.roots, policy)
        self.assertFalse(target.exists())
        return out, pin

    def _assert_no_e_release(self, name, policy):
        out = self.root / name
        try:
            pin = index.publish(out, self.roots, policy)
        except ValueError:
            self.assertFalse(out.exists())
            return
        samples = [
            sample
            for batch in index.iter_batches(
                out, pin, self.roots, split="train", view="E", policy=policy
            )
            for sample in batch
        ]
        self.assertEqual(len(samples), 0)

    def test_publish_merge_and_first_batch_keep_full_room_supervision(self):
        policy = _room_policy(self.game)
        out, merged = self.root / "full", self.root / "full-merged"
        pin = index.publish(out, self.roots, policy)
        self.assertEqual(index.merge(merged, [(out, pin)], self.roots, policy), pin)
        expected = _merge(
            basic_room._room_projection(1), basic_room._three_projection()
        )
        for folder in (out, merged):
            with self.subTest(folder=folder.name):
                (sample,) = next(
                    index.iter_batches(
                        folder,
                        pin,
                        self.roots,
                        split="train",
                        view="E",
                        batch_size=1,
                        policy=policy,
                    )
                )
                self.assertEqual(sample["labels"], expected.labels)
                self.assertEqual(sample["leaves"], _json_leaves(expected))
                self.assertEqual(sample["loss_mask"], {_TYPE: True})
                self.assertEqual(sample["labels"]["room"]["room_type_id"], 1)
                self.assertIn(_TYPE, sample["leaves"])
                self.assertEqual(sample["size"], [854, 480])
                self.assertEqual(sample["context"], {"route": "room"})

    def test_auxiliary_room_omits_room_type_after_exact_approved_decline(self):
        policy = self._aux(doors=_single_door)
        out, merged = self.root / "aux", self.root / "aux-merged"
        pin = index.publish(out, self.roots, policy)
        self.assertEqual(index.merge(merged, [(out, pin)], self.roots, policy), pin)
        expected = _merge(_geometry(), _single_door())
        self.assertNotIn("room_type_id", expected.labels["room"])
        for folder in (out, merged):
            with self.subTest(folder=folder.name):
                (sample,) = next(
                    index.iter_batches(
                        folder,
                        pin,
                        self.roots,
                        split="train",
                        view="E",
                        batch_size=1,
                        policy=policy,
                    )
                )
                self.assertEqual(sample["labels"], expected.labels)
                self.assertEqual(sample["leaves"], _json_leaves(expected))
                self.assertNotIn("room_type_id", sample["labels"]["room"])
                self.assertNotIn(_TYPE, sample["leaves"])
                self.assertEqual(sample["loss_mask"], {_TYPE: False})
        ((record, _, _),) = list(index._read(out, pin))
        self.assertEqual(
            record["tasks"][_ROOM],
            {
                "status": "rejected",
                "rule": _DECLINE[0],
                "detail": _DECLINE[1],
                "replay_sha256": record["tasks"][_DOORS]["replay_sha256"],
            },
        )

    def test_auxiliary_decline_must_agree_with_doors_and_world_for_each_policy(self):
        phase = ("AL-ROOM-04", room_supervision.PHASE_DECLINE)
        for name, decline, doors, world in (
            ("three-dry", _DECLINE, basic_room._three_projection, _world()),
            ("single-bomb", phase, _single_door, _world(True)),
            ("no-bomb", phase, basic_room._three_projection, _world()),
            ("extra-actor", phase, basic_room._three_projection, _world(True, projectile=True)),
            ("incomplete", _DECLINE, _single_door, _target(1)),
        ):
            policy = _room_policy(self.game, room=decline, doors=doors, world=world,
                                  rejections=room_supervision.DECLINES)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "decline disagrees"):
                index.publish(self.root / name, self.roots, policy)
        valid = _room_policy(self.game, room=phase, world=_world(True), rejections=room_supervision.DECLINES)
        folder = self.root / "phase"
        pin = index.publish(folder, self.roots, valid)
        sample, = next(index.iter_batches(folder, pin, self.roots, split="train", view="E", policy=valid))
        self.assertEqual(sample["loss_mask"], {_TYPE: False})

    def test_repinning_all_digests_cannot_exchange_the_two_approved_declines(self):
        out = self.root / "exchanged"
        policy = self._aux(rejections=room_supervision.DECLINES)
        pin = index.publish(out, self.roots, policy)
        (record, _, _), = index._read(out, pin)
        uid, checks = record["frame"]["row"]["frame_uid"], record["tasks"]
        checks[_ROOM]["detail"] = room_supervision.PHASE_DECLINE
        self._rewrite(out, "index/tasks", lambda row: row.update(checks))

        def exchange(row):
            for item in row["items"]:
                item["projection_sha256"] = index.projection_digest(uid, item, checks)

        pin = self._rewrite(out, "views/selection", exchange)
        for verifier in (None, policy):
            with self.subTest(statistics=verifier is None), self.assertRaisesRegex(ValueError, "decline disagrees"):
                index._reader_preflight(out, pin, verifier, sources=self.roots)
        g = self.game
        scope = (pin, g.origin, g.backend, g.version, g.manifest["environment_sha256"],
                 g.width, g.height)
        foreign = replace(policy, registry=replay.ReplayRegistry(), trusted_exports=frozenset({scope}))
        with self.assertRaisesRegex(ValueError, "decline disagrees"):
            index.merge(self.root / "exchanged-merge", [(out, pin)], self.roots, foreign)

    def test_relabeling_auxiliary_counts_as_full_is_rejected_before_read_or_merge(self):
        policy = self._aux(doors=_single_door)
        folder = self.root / "recount"
        index.publish(folder, self.roots, policy)
        manifest = folder / "manifest.json"
        data = json.loads(manifest.read_bytes())
        counts = data["counts"]
        self.assertNotIn("controlled/train/E", counts)
        counts["controlled/train/E"] = counts.pop("controlled/train/room_geometry_only")
        self.assertEqual(counts["controlled/train/E"], 1)
        raw = json.dumps(data).encode()
        manifest.write_bytes(raw)
        pin = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "manifest counts"):
            next(index.iter_batches(folder, pin, self.roots, split="train", view="B", policy=policy))
        merged = self.root / "recount-merge"
        with self.assertRaisesRegex(ValueError, "manifest counts"):
            index.merge(merged, [(folder, pin)], self.roots, policy)
        self.assertFalse(merged.exists())

    def test_non_training_room_types_and_greed_doors_are_rejected_with_or_without_geometry(self):
        def project(uid, tasks):
            yield index.Projection("E", "frame", "room", _merge(tasks[_ROOM], tasks[_DOORS]))

        for kind, door in ((23, "normal"), (1, "greed_exit")):
            for masked in (True, False):
                doors = _single_door()
                doors.labels["room"]["doors"][0]["type"] = door
                policy = _room_policy(self.game, room=basic_room._room_projection(kind),
                                      doors=doors, project=project)
                if not masked:
                    policy = replace(policy, tasks=tuple(t for t in _TASKS if t != _GEOMETRY))
                out = self.root / f"excluded-{kind}-{door}-{masked}"
                with self.subTest(kind=kind, door=door, masked=masked):
                    with self.assertRaisesRegex(ValueError, "room type|door type"):
                        index.publish(out, self.roots, policy)
                    self.assertFalse(out.exists())

    def test_full_e_cannot_opt_out_of_independent_geometry_by_omitting_the_task(self):
        policy = _room_policy(self.game, project=_eager_full_project)
        policy = replace(policy, tasks=tuple(t for t in _TASKS if t != _GEOMETRY))
        out = self.root / "unmasked"
        with self.assertRaisesRegex(ValueError, "missing parent task"):
            index.publish(out, self.roots, policy)
        self.assertFalse(out.exists())
        # A policy which only issues world views does not need a room task.
        world = replace(policy, tasks=("TG-B-WORLD",), project=_room_project)
        pin = index.publish(out, self.roots, world)
        batch = next(index.iter_batches(out, pin, self.roots, split="train", view="B", policy=world))
        self.assertNotIn("loss_mask", batch[0])

    def test_unmasked_legacy_e_is_rejected_even_with_coherent_legacy_digests(self):
        out = self.root / "legacy"
        policy = _room_policy(self.game, project=_eager_full_project)
        pin = index.publish(out, self.roots, policy)
        (record, _, _), = index._read(out, pin)
        uid = record["frame"]["row"]["frame_uid"]
        checks = record["tasks"]
        del checks[_GEOMETRY]
        self._rewrite(out, "index/tasks", lambda row: row.pop(_GEOMETRY))

        def legacy(row):
            item = _e_row(row)
            item["supervision"].pop("loss_mask")
            evidence = {k: (checks[k]["label_sha256"], checks[k]["replay_sha256"])
                        for k in (_SCREEN, _ROOM, _DOORS)}
            item["projection_sha256"] = index.sha256_digest(index.canonical_json([
                (uid, "E", "frame", "room"), evidence, item["input"], item["basis"],
                item["conditions"], item["supervision"]]))

        pin = self._rewrite(out, "views/selection", legacy)
        policy = replace(policy, tasks=tuple(t for t in _TASKS if t != _GEOMETRY))
        for verifier in (None, policy):
            with self.subTest(statistics=verifier is None), self.assertRaisesRegex(ValueError, "missing parent task"):
                index._reader_preflight(out, pin, verifier, sources=self.roots)
        g = self.game
        scope = (pin, g.origin, g.backend, g.version, g.manifest["environment_sha256"],
                 g.width, g.height)
        foreign = replace(policy, registry=replay.ReplayRegistry(), trusted_exports=frozenset({scope}))
        with self.assertRaisesRegex(ValueError, "missing parent task"):
            index.merge(self.root / "legacy-merge", [(out, pin)], self.roots, foreign)

    def test_same_frame_context_digest_distinguishes_full_and_auxiliary_room(self):
        full_policy, aux_policy = _room_policy(self.game), self._aux()
        full_out, aux_out = self.root / "digest-full", self.root / "digest-aux"
        full_pin = index.publish(full_out, self.roots, full_policy)
        aux_pin = index.publish(aux_out, self.roots, aux_policy)
        full_sample, = next(index.iter_batches(
            full_out, full_pin, self.roots, split="train", view="E",
            batch_size=1, policy=full_policy))
        aux_sample, = next(index.iter_batches(
            aux_out, aux_pin, self.roots, split="train", view="E",
            batch_size=1, policy=aux_policy))
        for key in ("frame_uid", "rgb", "size", "context"):
            left = full_sample["trace"][key] if key == "frame_uid" else full_sample[key]
            right = aux_sample["trace"][key] if key == "frame_uid" else aux_sample[key]
            self.assertEqual(left, right)
        self.assertNotEqual(full_sample["loss_mask"], aux_sample["loss_mask"])
        ((full_record, _, _),) = list(index._read(full_out, full_pin))
        ((aux_record, _, _),) = list(index._read(aux_out, aux_pin))
        full_item, aux_item = _e_row(full_record), _e_row(aux_record)
        self.assertEqual(full_item["input"], aux_item["input"])
        self.assertNotEqual(full_item["projection_sha256"], aux_item["projection_sha256"])

    def test_forged_mask_or_invented_room_type_cannot_pass_reader_or_merge(self):
        full = _room_policy(self.game)
        aux = self._aux()
        for n, (policy, mutate) in enumerate(
            (
                (
                    full,
                    lambda row: _e_row(row)["supervision"]["loss_mask"].__setitem__(
                        _TYPE, False
                    ),
                ),
                (full, lambda row: _e_row(row)["supervision"]["loss_mask"].pop(_TYPE)),
                (
                    aux,
                    lambda row: _e_row(row)["supervision"]["loss_mask"].__setitem__(
                        _TYPE, True
                    ),
                ),
            )
        ):
            with self.subTest(case=n):
                self._tampered(policy, f"mask-{n}", "views/selection", mutate)
        for n, (value, state, reason) in enumerate(
            (
                (1, "VALUE", None),
                (None, "UNK", "invented room type"),
            )
        ):

            def invent(row, value=value, state=state, reason=reason):
                item = _e_row(row)
                item["supervision"]["labels"]["room"]["room_type_id"] = value
                item["supervision"]["leaves"][_TYPE] = {
                    "state": state,
                    "rule_id": "AL-ROOM-04",
                    "reason": reason,
                }

            with self.subTest(invented=value):
                self._tampered(aux, f"type-{n}", "views/selection", invent)

        def null_room_type_project(uid, tasks):
            yield index.Projection("B", "frame", "world", tasks["TG-B-WORLD"])
            result = _merge(_geometry(), basic_room._three_projection())
            result.labels["room"]["room_type_id"] = None
            result.leaves[_TYPE] = replay.LeafConclusion(
                "UNK", "AL-ROOM-04", "invented"
            )
            yield index.Projection("E", "room_geometry", "room", result)

        out = self.root / "invented-publish"
        with self.assertRaises(ValueError):
            index.publish(out, self.roots, self._aux(project=null_room_type_project))
        self.assertFalse(out.exists())

    def test_tampered_rejection_cannot_authorize_or_augment_room_views(self):
        aux = self._aux()

        def wrong_detail(row):
            row[_ROOM]["detail"] = "different visual condition"

        def become_checked(row):
            replay_sha = row[_ROOM]["replay_sha256"]
            row[_ROOM] = _checked_record(basic_room._room_projection(1), replay_sha)

        self._tampered(aux, "reject-detail", "index/tasks", wrong_detail)
        self._tampered(aux, "reject-checked", "index/tasks", become_checked)

        full = _room_policy(self.game)

        def become_rejected(row):
            row[_ROOM] = {
                "status": "rejected",
                "rule": "AL-ROOM-04",
                "detail": "different visual condition",
                "replay_sha256": row[_ROOM]["replay_sha256"],
            }

        self._tampered(full, "checked-rejected", "index/tasks", become_rejected)

    def test_non_reviewed_decline_does_not_produce_auxiliary_room(self):
        for name, decline in (
            ("rule", ("AL-ROOM-01", _DECLINE[1])),
            ("detail", ("AL-ROOM-04", "other visual proof")),
        ):
            policy = _room_policy(
                self.game, room=decline, rejections=frozenset({(_ROOM, *decline)})
            )
            out = self.root / f"other-{name}"
            with self.subTest(name=name), self.assertRaises(ValueError):
                index.publish(out, self.roots, policy)
            self.assertFalse(out.exists())

    def test_full_geometry_must_match_the_accepted_room(self):
        def shifted():
            result = basic_room._room_projection(1)
            result.labels["room"]["floor_box"]["x_min"] += 0.01
            return _geometry(result)

        def changed_leaf():
            result = _geometry()
            result.leaves["/room/shape"] = replay.LeafConclusion("VALUE", "AL-ROOM-05")
            return result

        for name, geometry in (("box", shifted), ("leaf", changed_leaf)):
            policy = _room_policy(self.game, geometry=geometry)
            out = self.root / f"geometry-{name}"
            with self.subTest(name=name), self.assertRaises(ValueError):
                index.publish(out, self.roots, policy)
            self.assertFalse(out.exists())

    def test_missing_geometry_or_doors_cannot_produce_room_or_geometry_views(self):
        geometry_missing = ("AL-ROOM-01", "missing geometry proof")
        doors_missing = ("AL-ROOM-02", "missing door proof")
        cases = (
            ("full-no-geometry", {_GEOMETRY: geometry_missing}, _eager_full_project),
            ("full-no-doors", {_DOORS: doors_missing}, _eager_full_project),
            (
                "aux-no-geometry",
                {_ROOM: _DECLINE, _GEOMETRY: geometry_missing},
                _eager_aux_project,
            ),
            (
                "aux-no-doors",
                {_ROOM: _DECLINE, _DOORS: doors_missing},
                _eager_aux_project,
            ),
        )
        for name, rules, eager in cases:
            rejections = frozenset((task, *reason) for task, reason in rules.items())
            with self.subTest(name=name):
                policy = _room_policy(
                    self.game,
                    room=rules.get(_ROOM),
                    geometry=rules.get(_GEOMETRY),
                    doors=rules.get(_DOORS),
                    rejections=rejections,
                )
                out = self.root / f"missing-{name}"
                pin = index.publish(out, self.roots, policy)
                samples = [
                    sample
                    for batch in index.iter_batches(
                        out, pin, self.roots, split="train", view="E", policy=policy
                    )
                    for sample in batch
                ]
                self.assertEqual(len(samples), 0)
                eager_policy = _room_policy(
                    self.game,
                    room=rules.get(_ROOM),
                    geometry=rules.get(_GEOMETRY),
                    doors=rules.get(_DOORS),
                    project=eager,
                    rejections=rejections,
                )
                self._assert_no_e_release(f"eager-missing-{name}", eager_policy)


if __name__ == "__main__":
    unittest.main()

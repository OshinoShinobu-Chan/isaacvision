"""Plan and control checks for door shots paired with pilot-start projectile batches."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from isaacvision.controlled.capture import game
from isaacvision.controlled.io import canonical
from isaacvision.controlled.planning import pilot_start, recipe

_SEED = 1234567
_SLOTS = (0, 2, 3)
_BINS = tuple(range(7))
_TAILS = ((), ("render 1",), ("render 2",))
_SPAWN_FIELDS = ("type", "variant", "subtype", "init_seed", "x", "y", "vx", "vy")


def _shots(bin_):
    return pilot_start.request(pilot_start.POSITIONS[bin_])[0]["commands"]


def _scene(slot, bin_=0, tail=(), **changes):
    scene = {
        "seed": _SEED, "stage": None, "room": None, "expected": None, "tick": 12,
        "commands": [f"closedoor {slot}", *_shots(bin_), *tail],
    }
    return scene | changes


def _spawned(shots):
    result = []
    for index, command in enumerate(shots):
        _, identity, x, y, vx, vy = command.split()
        kind, variant, subtype = map(int, identity.split("."))
        result.append({
            "type": kind, "variant": variant, "subtype": subtype,
            "init_seed": _SEED + 3 + index,
            "x": float(x), "y": float(y), "vx": float(vx), "vy": float(vy),
        })
    return result


def _observation(slot, bin_):
    return {
        "curses": 0, "seed": _SEED, "tick": 3, "door_setup": slot,
        "doors": [{"slot": value} for value in _SLOTS],
        "spawned": _spawned(_shots(bin_)),
    }


class _DoorShotValidationTests(unittest.TestCase):
    def test_accepts_closedoor_with_each_pilot_start_batch(self):
        for slot in _SLOTS:
            for bin_ in _BINS:
                for tail in _TAILS:
                    for tick in (0, 12):
                        with self.subTest(slot=slot, bin=bin_, tail=tail, tick=tick):
                            game.validate_scene(_scene(slot, bin_, tail, tick=tick))

    def test_rejects_tampered_scene_and_shot_commands(self):
        base = _scene(3, 6)
        shots = _shots(6)
        first = shots[0].split()
        changed_x = [*first]
        changed_x[2] = str(int(changed_x[2]) + 1)
        changed_type = [*first]
        changed_type[1] = "9.0.1"
        changed_speed = [*first]
        changed_speed[-1] = "1"
        cases = {
            "seed": base | {"seed": 1},
            "stage": base | {"stage": "1"},
            "room": base | {"room": "d.36"},
            "expected": base | {"expected": {"type": 1, "variant": 2, "subtype": 0, "shape": 1}},
            "late-tick": base | {"tick": 13},
            "negative-tick": base | {"tick": -1},
            "closedoor-late": [*shots, "closedoor 3"],
            "reordered": ["closedoor 3", shots[1], shots[0], *shots[2:]],
            "coordinate": ["closedoor 3", " ".join(changed_x), *shots[1:]],
            "identity": ["closedoor 3", " ".join(changed_type), *shots[1:]],
            "speed": ["closedoor 3", " ".join(changed_speed), *shots[1:]],
            "missing-shot": ["closedoor 3", *shots[:-1]],
            "duplicate-shot": ["closedoor 3", *_shots(0), *_shots(0)],
            "render-first": ["closedoor 3", "render 1", *shots],
            "render-middle": ["closedoor 3", *shots[:1], "render 1", *shots[1:]],
            "duplicate-render": ["closedoor 3", *shots, "render 1", "render 2"],
            "volley": ["closedoor 3", *shots, "volley 1", "spawn 9.0.0 200 200 0 0"],
            "curse": ["closedoor 3", *shots, "curse 0"],
            "character": ["closedoor 3", *shots, "character 18"],
            "view": ["closedoor 3", *shots, "view 0"],
            "other-spawn": ["closedoor 3", *shots, "spawn 4.0.0 200 200"],
        }
        for name, value in cases.items():
            scene = value if isinstance(value, dict) else base | {"commands": value}
            with self.subTest(case=name), self.assertRaises(ValueError):
                game.validate_scene(scene)

    def test_slots_outside_the_measured_doors_are_rejected(self):
        for slot in (1, 4):
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                game.validate_scene(_scene(slot))


class _DoorShotControlTests(unittest.TestCase):
    def test_room_controls_confirm_each_shot_batch_and_legacy_requests(self):
        for slot in _SLOTS:
            for bin_ in (0, 1, 6):
                for tail in _TAILS:
                    commands = _scene(slot, bin_, tail)["commands"]
                    controls = game.parse_controls(commands)
                    with self.subTest(slot=slot, bin=bin_, tail=tail):
                        game.check_room_controls(_observation(slot, bin_), controls, commands=commands)
        obs = _observation(0, 1)
        first = obs["spawned"][0]
        first.update(x=int(first["x"]), y=int(first["y"]), vx=int(first["vx"]), vy=int(first["vy"]))
        commands = _scene(0, 1)["commands"]
        game.check_room_controls(obs, game.parse_controls(commands), commands=commands)
        legacy = {"curses": 0, "door_setup": 3, "doors": [{"slot": value} for value in _SLOTS]}
        game.check_room_controls(legacy, {"closedoor": 3})
        game.check_room_controls(legacy, {"closedoor": 3}, commands=["closedoor 3"])
        game.check_room_controls(legacy | {"spawned": []}, {"closedoor": 3}, commands=["closedoor 3"])
        for invalid in (False, None, {}, "", [first]):
            with self.subTest(spawned=invalid), self.assertRaises(ValueError):
                game.check_room_controls(legacy | {"spawned": invalid}, {"closedoor": 3}, commands=["closedoor 3"])

    def test_room_controls_reject_missing_or_tampered_shot_readback(self):
        slot, bin_ = 2, 1
        commands = _scene(slot, bin_)["commands"]
        controls = game.parse_controls(commands)
        obs = _observation(slot, bin_)
        game.check_room_controls(obs, controls, commands=commands)

        def edited(index, **changes):
            spawned = [dict(item) for item in obs["spawned"]]
            spawned[index].update(changes)
            return obs | {"spawned": spawned}

        def without(index, key):
            spawned = [dict(item) for item in obs["spawned"]]
            del spawned[index][key]
            return obs | {"spawned": spawned}

        cases = {
            "missing-spawned": {key: value for key, value in obs.items() if key != "spawned"},
            "missing-shot": obs | {"spawned": obs["spawned"][:-1]},
            "extra-shot": obs | {"spawned": [*obs["spawned"], dict(obs["spawned"][0])]},
            "swapped-order": obs | {"spawned": [obs["spawned"][1], obs["spawned"][0], *obs["spawned"][2:]]},
            "seed": obs | {"seed": _SEED + 1},
            "init-seed": edited(0, init_seed=obs["spawned"][0]["init_seed"] + 1),
            "type": edited(0, type=4),
            "variant": edited(0, variant=1),
            "subtype": edited(0, subtype=1),
            "x": edited(0, x=obs["spawned"][0]["x"] + 0.5),
            "y": edited(0, y=obs["spawned"][0]["y"] + 0.5),
            "vx": edited(0, vx=1.0),
            "vy": edited(0, vy=-1.0),
            "bool-x": edited(0, x=True),
            "bool-y": edited(0, y=False),
            "bool-vx": edited(0, vx=False),
            "bool-vy": edited(0, vy=False),
            "bool-type": edited(0, type=True),
            "bool-variant": edited(0, variant=False),
            "bool-subtype": edited(0, subtype=False),
            "bool-init-seed": edited(0, init_seed=False),
            **{f"missing-{field}": without(0, field) for field in _SPAWN_FIELDS},
        }
        for name, changed in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                game.check_room_controls(changed, controls, commands=commands)


class _DoorShotWindowTests(unittest.TestCase):
    def test_window_recapture_appends_render_to_door_shot_requests(self):
        requests = [
            {"scene": _scene(slot, bin_), "tags": ["door-shots"]}
            for slot, bin_ in zip(_SLOTS, (0, 1, 6), strict=True)
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            path.write_bytes(b"".join(canonical(request) for request in requests))
            rows = recipe._custom_rows(path, window=True)
        self.assertEqual([row["scene"] for row in rows], [request["scene"] for request in requests])
        frames = [
            {"tick": 0, "render": 1, "selected": True},
            {"tick": 0, "render": 2, "selected": True},
            {"tick": 1, "render": 1, "selected": True},
        ]
        generated = list(recipe._window_rows(requests, [frames for _ in requests]))
        self.assertEqual(len(generated), len(requests) * len(frames))
        for request_index, request in enumerate(requests):
            for frame_index, frame in enumerate(frames):
                row = generated[request_index * len(frames) + frame_index]
                with self.subTest(request=request_index, frame=frame):
                    self.assertEqual(row["scene"]["tick"], frame["tick"])
                    self.assertEqual(
                        row["scene"]["commands"],
                        [*request["scene"]["commands"], f"render {frame['render']}"],
                    )
                    game.validate_scene(row["scene"])

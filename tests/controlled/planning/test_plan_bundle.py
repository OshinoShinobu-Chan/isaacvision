"""Verify the delivered candidates offline, without the game or recorded frames."""

import os
import shutil
import stat
import tarfile
import tempfile
import unittest
from collections import Counter
from io import BytesIO
from itertools import groupby
from pathlib import Path, PurePosixPath

import zstandard as zstd

from isaacvision.controlled import io
from isaacvision.controlled.capture import game
from isaacvision.controlled.planning import (
    pilot_start,
    recipe,
    room_binding,
    room_exposure,
)
from isaacvision.dataset.coverage import SPLITS, WORLD_BIN_QUOTAS

_REGULAR = ("rooms", "pilot", "world-1", "world-2", "world-3", "world-4")
_ENV_SHA = "fa175c8d50c08d9223e5c1cc677cecf3bdedf83088bfca320291d0e56e571378"

_BUNDLE = os.environ.get("IV_TEST_PLAN_BUNDLE")
_BUNDLE_SIZE = 118_067_237
_BUNDLE_SHA256 = "42a8453fbee81d05d74cc438bfb586fd04c2fb9dd5b531541dfe0f6cc35ce916"
_MAPPED_ENV_SHA = "e5acc7168be2186c3787597826f8e9475af5bdce31e5e18fca30dcb35a5850fa"
_EXPANDED_LIMIT = 2 << 30
_FILES = ("environment.lock.json", "catalog.lock.json", "policy.json", "episodes.jsonl", "checksums.json")
_LIMITS = dict(zip(_FILES, (4 << 20, 256 << 20, 4 << 20, 64 << 20, 4 << 20)))
_DIAGNOSTIC = {
    "blank-contrast": 25, "bomb-window": 135, "door-window": 27,
    "effect-goto": 46, "effect-shot": 50, "large-check": 24,
    "mapped": 181, "pilot-check": 11, "impact-check": 22, "start-check": 7, "targeted": 25}
_MEMBERS = {f"plans/{name}-v45/{filename}" for name in (*_REGULAR, *_DIAGNOSTIC)
            for filename in _FILES}
_DEFAULT_SPLITS = {"train": 75_240, "validation": 9_412, "test": 9_403}


class _BoundedReader:
    """Expose a read-only stream with one hard total byte limit."""

    def __init__(self, stream, limit: int):
        self._stream, self._limit, self._used = stream, limit, 0

    def read(self, size: int = -1) -> bytes:
        remaining = self._limit - self._used
        data = self._stream.read(min(size, remaining + 1) if size >= 0 else remaining + 1)
        self._used += len(data)
        if self._used > self._limit:
            raise ValueError("bundle expanded beyond limit")
        return data


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _grid_census(folder, name, plan_id, rows):
    """Count disjoint grid and character exclusions, without inferring labels."""
    catalog = recipe.load_catalog(folder, plan_id)
    roles = room_exposure.loaded_room_roles(catalog, rows, {r["episode_id"] for r in rows})
    role = "baseline" if name == "rooms" else "extra"
    _require(Counter(roles.values()) == {role: len(rows)}, f"unexpected catalog roles in {name}")
    templates = {(r["file"], r["index"]): r for r in catalog["rooms"]}
    excluded, specials, characters = Counter(), Counter(), Counter()
    verified = set()
    for row in rows:
        template, scene = row["template"], row["scene"]
        key = template["file"], template["index"]
        room = templates[key]
        if key not in verified:
            _require(room_binding.config_digest(room) == template["config_sha256"],
                     f"configuration digest mismatch for {key}")
            verified.add(key)
        sized = (room["width"], room["height"]) == (13, 7)
        _require(sized == (room["shape"] in (1, 2, 3)), f"unexpected grid for {key}")
        if not sized:
            excluded[row["split"]] += 1
        character = game.parse_controls(scene["commands"]).get("character")
        if character is not None:
            _require(sized, f"character and grid exclusions overlap at {name} {row['number']}")
            characters[character, row["split"]] += 1
        if name == "pilot" and row["tags"][0] in ("大房间及门位", "图标与遮挡", "显著视觉变化"):
            _require(scene["room"] is not None, "unexpected fresh start in a pilot special stratum")
            specials[row["tags"][0], sized, row["split"]] += 1
    return excluded, specials, characters


def _summarize(folder: Path, name: str) -> dict:
    plan_id, env, policy, rows = recipe.load_plan(folder)
    requests = [(io.digest(io.canonical(row["scene"])), row["split"]) for row in rows]
    starts = []
    if name in _REGULAR or name == "start-check":
        for row in rows:
            scene = row["scene"]
            if scene["room"] is not None:
                _require(scene["stage"] is not None, "destination without a stage")
                continue
            if name != "start-check":
                _require(name == "pilot", "unexpected fresh start outside pilot")
                pilot_start.check(row)
            starts.append((row["number"], row["split"], requests[row["number"]][0]))
    return {"id": plan_id, "env": io.digest(io.canonical(env)),
            "grid": _grid_census(folder, name, plan_id, rows) if name in _REGULAR else None,
            "format": policy["format"], "splits": Counter(row["split"] for row in rows),
            "starts": starts, "requests": requests,
            "pilot_tags": {r["number"]: r["tags"][0] for r in rows
                           if r["tags"][0].startswith("诊断 · pilot ")}}


def _control_bindings(summaries):
    """Match complete requests before capture; never reassign a targeted frame's split."""
    originals = {}
    for name in _REGULAR:
        plan = summaries[name]
        for i, (digest, split) in enumerate(plan["requests"]):
            key = plan["env"], digest
            _require(key not in originals, f"repeated regular scene at {name} {i}")
            originals[key] = name, i, split
    bindings = {}
    for name in _DIAGNOSTIC:
        plan = summaries[name]
        for i, (digest, split) in enumerate(plan["requests"]):
            _require(split == "targeted", f"unexpected diagnostic split at {name} {i}")
            if original := originals.get((plan["env"], digest)):
                bindings[name, i] = original
    return bindings


def _plan_name(member: tarfile.TarInfo) -> str:
    _require(member.name in _MEMBERS, f"unexpected bundle path: {member.name}")
    return member.name.split("/")[1].removesuffix("-v45")


@unittest.skipUnless(_BUNDLE is not None, "set IV_TEST_PLAN_BUNDLE to the v45 plan archive")
class _PlanBundleTests(unittest.TestCase):
    """Verify the complete v45 plan archive without relying on local plans."""

    @classmethod
    def setUpClass(cls):
        bundle = Path(_BUNDLE)
        info = bundle.lstat()
        _require(stat.S_ISREG(info.st_mode) and info.st_size == _BUNDLE_SIZE,
                 "invalid bundle file type or size")
        raw = io.read(bundle, _BUNDLE_SIZE)
        _require(io.digest(raw) == _BUNDLE_SHA256, "unexpected bundle digest")
        seen, summaries = set(), {}
        with tempfile.TemporaryDirectory() as work, zstd.ZstdDecompressor().stream_reader(
            BytesIO(raw)
        ) as stream:
            bounded = _BoundedReader(stream, _EXPANDED_LIMIT)
            with tarfile.open(fileobj=bounded, mode="r|") as package:
                for name, members in groupby(package, key=_plan_name):
                    with tempfile.TemporaryDirectory(dir=work) as temp:
                        folder = Path(temp)
                        files = set()
                        for member in members:
                            path = PurePosixPath(member.name)
                            _require(
                                not path.is_absolute() and ".." not in path.parts
                                and member.name not in seen and member.mode == 0o600
                                and member.isreg() and 0 < member.size <= _LIMITS[path.name],
                                f"invalid bundle member: {member.name}",
                            )
                            seen.add(member.name)
                            _, _, filename = path.parts
                            with package.extractfile(member) as src, (folder / filename).open("xb") as output:
                                shutil.copyfileobj(src, output, 1 << 20)
                            files.add(filename)
                        _require(files == set(_FILES), f"incomplete plan: {name}")
                        summaries[name] = _summarize(folder, name)
                # Include any padding already prefetched by the tar reader.
                while tail := package.fileobj.read(1 << 20):
                    _require(not tail.strip(b"\0"), "unexpected trailing bundle content")
        _require(seen == _MEMBERS, "missing bundle files")
        _require(set(summaries) == set(_REGULAR) | set(_DIAGNOSTIC), "missing bundle plans")
        cls.summaries = summaries

    def test_bundle_locks_ids_environments_counts_and_splits(self):
        self.assertEqual(len({s["id"] for s in self.summaries.values()}), len(self.summaries))
        for name, summary in self.summaries.items():
            with self.subTest(plan=name):
                expected_env = _MAPPED_ENV_SHA if name == "mapped" else _ENV_SHA
                self.assertEqual(summary["format"], "iv-plan/2")
                self.assertEqual(summary["env"], expected_env)
        splits = sum((self.summaries[name]["splits"] for name in _REGULAR), Counter())
        self.assertEqual(dict(splits), _DEFAULT_SPLITS)
        for name, expected in _DIAGNOSTIC.items():
            with self.subTest(plan=name):
                self.assertEqual(self.summaries[name]["splits"], Counter({"targeted": expected}))

    def test_fresh_start_controls_repeat_the_only_seven_default_start_scenes(self):
        starts = {name: self.summaries[name]["starts"] for name in _REGULAR}
        self.assertEqual([name for name, rows in starts.items() if rows], ["pilot"])
        self.assertEqual([(n, split) for n, split, _ in starts["pilot"]],
                         [(n, "train") for n in range(270, 277)])
        self.assertEqual(self.summaries["start-check"]["starts"], [
            (i, "targeted", digest) for i, (_, _, digest) in enumerate(starts["pilot"])
        ])

    def test_every_default_plan_includes_requests_outside_the_supported_grid(self):
        excluded = Counter()
        for name in _REGULAR:
            counts, specials, _ = self.summaries[name]["grid"]
            expected = {"rooms": (6482, 828, 804), "pilot": (160, 20, 20)}.get(name, (640, 80, 80))
            self.assertEqual(counts, dict(zip(SPLITS, expected, strict=True)), name)
            excluded.update(counts)
            if name == "pilot":
                self.assertEqual(specials, {
                    (tag, sized, split): count
                    for tag, sized, counts in (("大房间及门位", False, (160, 20, 20)),
                                               ("图标与遮挡", True, (160, 20, 20)),
                                               ("显著视觉变化", True, (16, 2, 2)))
                    for split, count in zip(SPLITS, counts, strict=True)
                })
        self.assertEqual(sum(excluded.values()), 11_514)
        # A size match is only necessary. Comparing counts cannot show that
        # a frame passes B, let alone that any specific bin reaches its quota.
        bounds = [_DEFAULT_SPLITS[s] - excluded[s] - sum(q)
                  for s, q in zip(SPLITS, zip(*WORLD_BIN_QUOTAS, strict=True), strict=True)]
        self.assertEqual(bounds, [2038, 244, 259])

    def test_grid_and_character_requirements_leave_too_few_world_candidates(self):
        # Game.capture requires the specified character on readback. The B
        # proof starts with character 0 even if a separate HUD rule passes.
        # Treat every other character-unspecified request as potentially valid.
        characters, grids = Counter(), Counter()
        per_plan = {
            "rooms": (0, 0, 0), "pilot": (0, 0, 0),
            "world-1": (696, 87, 106), "world-2": (684, 80, 87),
            "world-3": (689, 96, 79), "world-4": (637, 80, 63),
        }
        for name in _REGULAR:
            sizes, _, counts = self.summaries[name]["grid"]
            by_split = tuple(sum(n for (_, s), n in counts.items() if s == split) for split in SPLITS)
            self.assertEqual(by_split, per_plan[name], name)
            characters.update(counts)
            grids.update(sizes)
        self.assertEqual(characters, {
            (character, split): n
            for character, totals in ((18, (18, 3, 3)), (21, (2650, 335, 327)),
                                      (25, (18, 3, 3)), (36, (20, 2, 2)))
            for split, n in zip(SPLITS, totals, strict=True)
        })
        ceilings = [_DEFAULT_SPLITS[split] - grids[split]
                    - sum(n for (_, s), n in characters.items() if s == split) for split in SPLITS]
        self.assertEqual(ceilings, [63_332, 7901, 7924])
        quotas = [sum(q) for q in zip(*WORLD_BIN_QUOTAS, strict=True)]
        self.assertEqual([q - c for q, c in zip(quotas, ceilings, strict=True)], [668, 99, 76])
        self.assertEqual(sum(ceilings), 79_157)

    def test_control_overlap_by_locked_environment_and_scene(self):
        bindings = _control_bindings(self.summaries)
        self.assertEqual({(name, index): tag for name, plan in self.summaries.items()
                          for index, tag in plan["pilot_tags"].items()},
                         {key: f"诊断 · pilot {number}" for key, (name, number, _) in bindings.items()
                          if name == "pilot"})
        self.assertEqual(Counter(name for name, _ in bindings), {
            "start-check": 7, "large-check": 24, "effect-goto": 9,
            "blank-contrast": 25, "pilot-check": 11, "impact-check": 20,
        })
        positions = [*range(1440, 1456), 1636, 1637, 1818, 1819]
        self.assertEqual([bindings["impact-check", i][:2] for i in range(20)],
                         [("pilot", number) for number in positions])
        self.assertEqual([i for name, i in bindings if name == "effect-goto"], list(range(3, 36, 4)))
        self.assertEqual(Counter(split for _, _, split in set(bindings.values())),
                         {"train": 52, "validation": 21, "test": 22})
        repeated = {k for k, n in Counter(bindings.values()).items() if n > 1}
        self.assertEqual(repeated, {("pilot", 630, "train")})
        self.assertEqual({key for key, value in bindings.items() if value in repeated},
                         {("blank-contrast", 2), ("pilot-check", 0)})
        scenes = Counter((p["env"], digest) for p in self.summaries.values()
                         for digest, _ in p["requests"])
        self.assertEqual(Counter(scenes.values()), {1: 94_417, 2: 94, 3: 1})

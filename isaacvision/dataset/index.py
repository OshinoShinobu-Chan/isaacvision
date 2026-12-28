"""Build, merge and read content-pinned iv-dataset/1 indexes.

Only installed application code supplies replay rules, task projections and
the domain certifier. A raw source or a JSON approval flag grants no access.
Original IVC1 blocks and evidence stay in their sealed source directories.
Pass their local paths separately on each machine; no paths are published.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path
from types import MappingProxyType

import zstandard as zstd

from . import (
    capacity,
    coverage,
    replay,
    reuse,
    room_supervision,
    source,
    views,
    world_selection,
)
from .observations import checked_labels
from .publication import publish_directory
from .replay import canonical_json, sha256_digest

_SCREEN = "TG-1-SCREEN"
_WORLD = "TG-B-WORLD"
_MAX_SHARD = 32 << 20
_MAX_INDEX = 16_000_000_000
_TABLES = ("index/frames", "index/tasks", "index/crops", "views/selection")


@dataclass(frozen=True, slots=True)
class Projection:
    """One checked visual target projected from complete replay tasks.

    Notes:
        Only the trusted task projector may construct these. It removes
        program-filled values and verifies all applicable sibling labels
        on the actual routed input. No arbitrary model context is accepted.

    Attributes:
        view (str): B, E, A or D.
        subject (str): ``frame``, ``room_geometry`` for auxiliary E, a physical
            HUD slot, or a stable target key. Never passed to the model.
        route (str): ``world``, ``room`` or the model route.
        supervision (replay.TaskLabels): Visual loss targets and all conclusions.
        crop (dict | None): HUD slot on the calibration grid, or authoritative
            world crop. Absent for B/E. The index binds HUD slots to the
            verified parent dimensions before computing model inputs.
        conditions (tuple[str, ...]): Certified coverage conditions; bound into the
            projection digest and used to prioritize rare conditions in
            training subset sampling.
    """

    view: str
    subject: str
    route: str
    supervision: replay.TaskLabels
    crop: dict | None = None
    conditions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReleasePolicy:
    """Local, reviewed implementation of task and domain acceptance.

    Notes:
        Never load these functions from a dataset. There is no default
        certificate or permissive built-in policy. A certifier must reject
        missing semantic, resource, visual or coverage proofs by raising.
        Projecting E requires checked world, independent geometry and doors,
        plus the full room task or an approved auxiliary decline.

    Attributes:
        semantics_sha256 (str): Pinned rules, schema, routing and preprocessing digest.
        registry (replay.ReplayRegistry): Local per-environment replay rules.
        tasks (tuple[str, ...]): Complete task groups required, excluding the screen gate.
        project (Callable): Given a frame UID and checked task results, return
            its deterministic ``Projection`` iterable. Resolve HUD selectors
            from the checked parent on the calibration grid. The release
            layer uses the verified frame size for the actual crop. Empty
            selects no views. Called again during training preflight,
            without rendering or reading stored crops.
        world_box (Callable): Resolve a (subject, route) against checked B
            labels to a validated pixel box and locked ``WorldCropPolicy``.
        certify (Callable): Given a scope and its deduplicated training/evaluation
            rows, verify the complete domain and return proof digests.
        trusted_exports (frozenset[tuple]): Independently approved foreign
            (release pin, origin, backend ID, version, environment hash, width,
            height) scopes. All other scopes require fresh local replay and
            exact agreement with each task's full exported evidence.
            This grants no permission to replay or publish a new raw source.
        task_rejections (frozenset[tuple[str, str, str]]): Exact reviewed
            (task, visual rule, detail) labeler declines. Both restores must
            agree. Only accepted tasks reach ``project``. The default is
            strict; screen, validator, frame and replay failures always abort.
        validate_frame (Callable | None): Optional local binding to a sealed
            selection. Check each frame, including unselected duplicates,
            before publication, import and training. Raise on any mismatch.
            None leaves scope checks to the registry and domain certifier.
        required_frames (frozenset[str]): Parent UIDs which must all be in the
            index, including parents with no view left after deduplication.
            Empty by default. ``validate_frame`` controls which UIDs are allowed.
        validate_rejections (Callable | None): Check the accepted labels and
            immutable set of actual (task, rule, detail) declines together
            before each projection. Raise on incompatible combinations.
            None applies only the per-task allowlist.
    """

    semantics_sha256: str
    registry: replay.ReplayRegistry
    tasks: tuple[str, ...]
    project: Callable
    world_box: Callable
    certify: Callable
    trusted_exports: frozenset[tuple] = frozenset()
    task_rejections: frozenset[tuple[str, str, str]] = frozenset()
    validate_frame: Callable[[dict], None] | None = None
    required_frames: frozenset[str] = frozenset()
    validate_rejections: Callable[[dict, frozenset[tuple[str, str, str]]], None] | None = None


def _visual_rejection(task, rule, detail):
    return (task != _SCREEN and type(rule) is str and replay.RULE_PATTERN.fullmatch(rule)
            and rule.split("-")[1] in {"HUD", "ROOM", "OBJ", "FX", "FRD", "ENM", "NEU", "IND"}
            and type(detail) is str and 1 <= len(detail) <= 512 and detail.isprintable() and bool(detail.strip()))


def _validate_scope(scope):
    if type(scope) is not tuple or len(scope) != 6:
        raise ValueError("expected a six-field release scope")
    origin, env, adapter, version, width, height = scope
    source.require_match(source.IDENTIFIER_PATTERN, adapter, "export backend")
    source.require_match(source.IDENTIFIER_PATTERN, version, "export backend version")
    source.require_match(source.SHA256_PATTERN, env, "export environment")
    if (type(origin) is not str or origin not in ("human", "controlled")
            or not source.matches_aspect(width, height)
            or max(width, height) > source.archive.MAX_DIMENSION
            or width * height > source.archive.MAX_PIXELS):
        raise ValueError("invalid trusted export scope")


def _validate_policy(policy):
    if (type(policy) is not ReleasePolicy or type(policy.registry) is not replay.ReplayRegistry
            or type(policy.tasks) is not tuple or not policy.tasks or _SCREEN in policy.tasks
            or len(set(policy.tasks)) != len(policy.tasks) or len(policy.tasks) > 64
            or policy.validate_frame is not None and not callable(policy.validate_frame)
            or policy.validate_rejections is not None and not callable(policy.validate_rejections)
            or not all(callable(f) for f in (policy.project, policy.world_box, policy.certify))):
        raise ValueError("complete local release policy required")
    source.require_match(source.SHA256_PATTERN, policy.semantics_sha256, "semantic fingerprint")
    if (type(policy.required_frames) is not frozenset
            or any(type(uid) is not str or not 1 <= len(uid) <= 775 for uid in policy.required_frames)):
        raise ValueError("invalid required parent selection")
    if type(policy.trusted_exports) is not frozenset:
        raise ValueError("immutable import scopes required")
    for entry in policy.trusted_exports:
        if type(entry) is not tuple or len(entry) != 7:
            raise ValueError("invalid trusted export scope")
        pin, origin, adapter, version, env, width, height = entry
        source.require_match(source.SHA256_PATTERN, pin, "trusted export pin")
        _validate_scope((origin, env, adapter, version, width, height))
    for task in policy.tasks:
        source.require_match(replay.TASK_PATTERN, task, "task")
    if (type(policy.task_rejections) is not frozenset or len(policy.task_rejections) > 1024
            or any(type(entry) is not tuple or len(entry) != 3 or entry[0] not in policy.tasks
                   or not _visual_rejection(*entry) for entry in policy.task_rejections)):
        raise ValueError("invalid local task rejection policy")


@dataclass(frozen=True, slots=True, init=False)
class ScopedPolicies:
    """Bind separately reviewed local release policies to exact capture domains.

    Notes:
        Pass an iterable of ``(scope, ReleasePolicy)`` pairs. Scope is
        ``(origin, environment_sha256, backend_id, backend_version, width, height)``.
        Each scope must appear once in the bindings and be represented in the
        final release. Input releases of a merge may each cover a subset.
        All policies must agree on the semantic fingerprint and ordered tasks.
        Required parents and export approvals apply only to the bound scope.
        Supply these bindings in trusted local code, never from a package.

    Attributes:
        by_scope (Mapping[str, ReleasePolicy]): Immutable snapshot keyed by the
            canonical domain strings used in the index. One to 4096 bindings.
        semantics_sha256 (str): Shared lowercase SHA-256 for the release.
    """

    by_scope: Mapping[str, ReleasePolicy]
    semantics_sha256: str

    def __init__(self, bindings: Iterable[tuple[tuple[str, str, str, str, int, int], ReleasePolicy]]):
        policies = {}
        contract = None
        for scope, policy in bindings:
            _validate_scope(scope)
            _validate_policy(policy)
            key = canonical_json(scope).decode()
            if key in policies or len(policies) >= 4096:
                raise ValueError("duplicate or excessive release scope bindings")
            if contract is None:
                contract = policy.semantics_sha256, policy.tasks
            if contract != (policy.semantics_sha256, policy.tasks):
                raise ValueError("incompatible task semantics or task order across scopes")
            origin, env, adapter, version, width, height = scope
            if any(entry[1:] != (origin, adapter, version, env, width, height)
                   for entry in policy.trusted_exports):
                raise ValueError("trusted export outside its bound scope")
            policies[key] = policy
        if contract is None:
            raise ValueError("empty release scope bindings")
        object.__setattr__(self, "by_scope", MappingProxyType(policies))
        object.__setattr__(self, "semantics_sha256", contract[0])


def _policy(policy):
    if type(policy) is not ScopedPolicies:
        _validate_policy(policy)


def _for_scope(policy, scope):
    if type(policy) is not ScopedPolicies:
        return policy
    try:
        return policy.by_scope[scope]
    except KeyError as exc:
        raise ValueError("AL-CER-01: no local policy for release scope") from exc


def _labels(result):
    replay.validate_labels(result, frozenset(result.leaves))
    return {"labels": result.labels, "leaves": {p: asdict(v) for p, v in result.leaves.items()}}


def _sibling(route):
    return "TG-D-" + route.upper().replace("_", "-")


def _hud_selectors(crop):
    """Recompute the display slot from the physical slot and layout inputs."""
    if type(crop) is not dict or type(crop.get("selectors")) is not dict:
        raise ValueError("missing HUD crop selectors")
    return {k: v for k, v in crop["selectors"].items()
            if k in ("player_character_id", "visible_grid", "boss_hp_on_bottom")}


def _crop(policy, uid, item, tasks, native_size):
    if item.view == "D":
        task = _sibling(item.route)
        if task not in tasks:
            raise ValueError(f"missing local sibling task: {task}")
        box, transform = policy.world_box(tasks[_WORLD].labels, item.subject, item.route)
        expected = views.world_crop_index(uid, item.subject, item.route, box, transform)
    elif item.view == "A":
        # Projectors know the checked slot and its selectors. Only the
        # verified frame row supplies the size of the original game surface.
        _, region, slot = item.subject.split("/")
        selectors = _hud_selectors(item.crop)
        expected = views.hud_crop_index(uid, region, slot, **selectors)
    else:
        if item.crop is not None:
            raise ValueError("unexpected crop on a full-frame task")
        return None
    if not views.matches_crop_index(item.crop, expected):
        raise ValueError("projected crop differs from its authoritative parent or geometry")
    if item.view == "A":
        return views.hud_crop_index(uid, region, slot, native_size=native_size, **selectors)
    return expected


def _basis(expected, checks):
    """Freeze parent-approved geometry separately from the crop shard."""
    if expected is None:
        return None
    parent = checks[expected["parent_task"]]["label_sha256"]
    if expected["view"] == "A":
        return {"parent": parent, "selectors": _hud_selectors(expected),
                "native_size_px": expected["native_size_px"], "crop_version": expected["crop_version"]}
    sibling = _sibling(expected["route"])
    return {"parent": parent, "sibling": checks[sibling]["label_sha256"], **{k: expected[k] for k in (
        "source_px", "crop_version", "margin_px", "canvas_px", "fill_rgb")}}


def _read_crop(row, item, checks):
    """Check internal crop consistency; the reader separately reprojects from tasks."""
    uid = row["frame_uid"]
    view, subject, route = item["view"], item["subject"], item["route"]
    required, _ = coverage.view_requirements((uid, view, subject, route))
    if any(name not in checks or "label_sha256" not in checks[name] for name in required):
        raise ValueError("missing parent task")
    basis = item["basis"]
    if view == "D":
        if "label_sha256" not in checks.get(_sibling(route), {}):
            raise ValueError("missing local sibling task")
        policy = views.WorldCropPolicy(basis["crop_version"], tuple(basis["margin_px"]),
                                       tuple(basis["canvas_px"]), tuple(basis["fill_rgb"]))
        expected = views.world_crop_index(uid, subject, route, tuple(basis["source_px"]), policy)
    elif view == "A":
        _, region, slot = subject.split("/")
        expected = views.hud_crop_index(uid, region, slot, native_size=(row["width"], row["height"]),
                                        **basis["selectors"])
    else:
        expected = None
    if (not views.matches_crop_index(item["crop"], expected)
            or not views.matches_crop_index(basis, _basis(expected, checks))):
        raise ValueError("stored crop differs from its authoritative parent or geometry")
    return expected


def _image_parts(rgb, record, expected):
    crop = record["crop"]
    image = rgb if crop is None else views.restore_crop(rgb, crop, expected=expected)
    size = crop["canvas_px"] if crop else [views.FRAME_WIDTH, views.FRAME_HEIGHT]
    # Include precisely the context returned to the network. A subject ID,
    # session or hidden UI selector must never separate identical inputs.
    context = {"route": record["route"]}
    if record["view"] == "D":
        context["source_px"] = crop["source_px"]
        context["source_on_canvas_px"] = crop["source_on_canvas_px"]
    return image, size, context, canonical_json([record["view"], size, context]) + b"\0" + image


def _image(rgb, record, expected):
    image, size, context, payload = _image_parts(rgb, record, expected)
    return image, size, context, sha256_digest(payload)


def crop_input_bytes(rgb: bytes, crop: dict, *, expected: dict) -> bytes:
    """Serialize the exact crop and model context used for the input key.

    Resolve ``expected`` from the same verified parent and locked crop policy.
    For a candidate substitution the parent box and policy stay fixed. Frame
    and subject IDs are checked by ``restore_crop`` but never enter the input.
    """
    if type(crop) is not dict or crop.get("view") not in ("A", "D") or type(crop.get("route")) is not str:
        raise ValueError("expected a routed HUD or world crop")
    return _image_parts(rgb, {"view": crop["view"], "route": crop["route"], "crop": crop}, expected)[-1]


def model_input_key(rgb: bytes, view: str, route: str, crop: dict | None = None) -> str:
    """Hash one actual model input from a freshly resolved, local crop or full frame.

    Used for offline comparisons. Callers must construct crop geometry directly
    from the same frame's verified subject. Stored crop records require the
    separate authority check in the dataset reader.
    """
    if type(rgb) is not bytes or len(rgb) != views.FRAME_WIDTH * views.FRAME_HEIGHT * 3:
        raise ValueError("expected complete 854×480 RGB8 model input")
    if crop is None:
        if (view, route) not in (("B", "world"), ("E", "room")):
            raise ValueError("invalid full-frame model route")
    elif (view not in ("A", "D") or type(crop) is not dict or crop.get("view") != view
          or crop.get("route") != route):
        raise ValueError("invalid model crop route")
    return _image(rgb, {"view": view, "route": route, "crop": crop}, crop)[-1]


def _conditions(values):
    if (len(values) > 1024
            or any(type(c) is not str or not source.TOKEN_PATTERN.fullmatch(c) for c in values)
            or len(set(values)) != len(values)):
        raise ValueError("invalid coverage conditions")
    return sorted(values)


def projection_digest(uid, item, checks):
    """Bind a projected target to its same-frame evidence, including both E tasks."""
    key = uid, item["view"], item["subject"], item["route"]
    parents, _ = coverage.view_requirements(key)
    if item["view"] == "D":
        parents = (*parents, _sibling(item["route"]))
    if item["conditions"]:
        # A condition can depend on other views' checked tasks, even when
        # those views are later deduplicated. Bind their same-frame proofs.
        parents = (*parents, *(k for k, v in checks.items() if "label_sha256" in v))
    evidence = {name: (checks[name]["label_sha256"], checks[name]["replay_sha256"])
                for name in (_SCREEN, *parents)}
    evidence.update((name, result) for name, result in checks.items() if result.get("status") == "rejected")
    return sha256_digest(canonical_json([key, evidence, item["input"], item["basis"],
                         item["conditions"], item["supervision"]]))


def _targets(policy, uid, tasks, checks, native_size):
    """Rebuild supervision and geometry from trusted code and parent tasks alone."""
    seen = set()
    for item in policy.project(uid, tasks):
        if type(item) is not Projection or len(seen) >= 4096:
            raise ValueError("invalid or excessive view projections")
        key = (uid, item.view, item.subject, item.route)
        required, _ = coverage.view_requirements(key)
        if key in seen or not set(required) <= tasks.keys():
            raise ValueError("repeated selection or missing parent task")
        seen.add(key)
        if type(item.conditions) is not tuple:
            raise ValueError("invalid coverage conditions")
        expected = _crop(policy, uid, item, tasks, native_size)
        record = {"view": item.view, "subject": item.subject, "route": item.route,
                  "crop": expected, "basis": _basis(expected, checks), "conditions": _conditions(item.conditions),
                  "supervision": _labels(item.supervision)}
        if item.view == "E":
            room_supervision.check_domain(item.supervision.labels)
            record["supervision"]["loss_mask"] = room_supervision.loss_mask(
                item.subject, item.supervision, tasks, checks)
        if any(leaf.rule_id in ("AL-PRG-01", "AL-HUD-08") for leaf in item.supervision.leaves.values()):
            raise ValueError("program-filled field in training supervision")
        yield record


def _segment_key(package):
    with package.open("source.json") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _frame(package, manifest, key, row):
    binding = {k: manifest[k] for k in (
        "origin", "session_id", "run_id", "segment_id", "environment_sha256",
        "backend_id", "backend_version")}
    split = layout = None
    if binding["origin"] == "controlled":
        scene = package.json(row["scene_ref"]["path"])
        split = scene.get("split")
        if split not in coverage.SPLITS or type(scene.get("template")) is not dict:
            raise ValueError("dedicated or missing controlled layout")
        layout = source.require_match(source.SHA256_PATTERN, scene["template"].get("layout_sha256"), "layout")
    return {**binding, "source_sha256": key, "row": row, "layout": layout, "split": split}


def _validate_frame(policy, frame):
    if policy is not None and policy.validate_frame is not None:
        before = canonical_json(frame)
        if policy.validate_frame(frame) is not None or before != canonical_json(frame):
            raise ValueError("invalid frame selection validator")


def project_checked(policy, uid, tasks, checks, *, native_size=(views.FRAME_WIDTH, views.FRAME_HEIGHT)):
    """Project checked tasks using the original frame size, before iv480."""
    if tasks[_SCREEN].labels.get("screen", {}).get("playable") is not True:
        raise ValueError("screen gate did not establish playable")
    room_supervision.check_tasks(tasks)
    sealed = canonical_json(checks)
    try:
        if policy.validate_rejections is not None:
            rejected = frozenset((task, result["rule"], result["detail"])
                                 for task, result in checks.items() if result.get("status") == "rejected")
            if policy.validate_rejections(tasks, rejected) is not None:
                raise ValueError("invalid task rejection validator")
        items = list(_targets(policy, uid, tasks, checks, native_size))
    except KeyError as exc:
        raise ValueError(f"incomplete parent or sibling projection: {exc}") from exc
    if (sealed != canonical_json(checks) or tasks.keys() != {k for k, v in checks.items() if "label_sha256" in v}
            or any(replay.validate_labels(result, frozenset(result.leaves)) != checks[task]["label_sha256"]
                   for task, result in tasks.items())):
        raise ValueError("projector changed checked results")
    return items


def _projections(policy, row, bgra, tasks, checks):
    uid = row["frame_uid"]
    items = project_checked(policy, uid, tasks, checks, native_size=(row["width"], row["height"]))
    rgb = views.iv480(bgra, row["width"], row["height"])
    for item in items:
        item["input"] = _image(rgb, item, item["crop"])[-1]
        item["projection_sha256"] = projection_digest(uid, item, checks)
    return items


def _local_tasks(policy, package, manifest, environment, row, bgra, obs, snap):
    """Run all tasks in each of two fresh restores, with one shared transcript."""
    backend, registered = policy.registry.lookup(manifest, row)
    try:
        rules = {task: registered[task] for task in (_SCREEN, *policy.tasks)}
    except KeyError as exc:
        raise replay.ReplayError("AL-CER-01", f"no trusted task rule for {exc}") from exc
    with replay.evidence_factory(package, row, environment, obs, snap) as create:
        transcript, hashes, declined, tasks = replay.compare_restores(
            backend, rules, create, bgra, screen=_SCREEN, rejections=policy.task_rejections)
    checks = {task: {**_labels(result), "replay_sha256": transcript, "label_sha256": hashes[task]}
              for task, result in tasks.items()}
    for task, (rule, detail) in declined.items():
        checks[task] = {"status": "rejected", "rule": rule, "detail": detail, "replay_sha256": transcript}
    return checks, tasks


def _checked(root, policy):
    with source.verified_source(root) as (package, manifest, environment, blocks):
        key = _segment_key(package)
        for row, bgra, obs, snap in source.iter_records(package, manifest, blocks):
            frame = _frame(package, manifest, key, row)
            local = _for_scope(policy, scope_key(frame))
            _validate_frame(local, frame)
            checks, tasks = _local_tasks(local, package, manifest, environment, row, bgra, obs, snap)
            items = _projections(local, row, bgra, tasks, checks)
            if items:
                yield {"frame": frame, "tasks": checks, "items": items}
        package.inventory()


def _connect():
    db = sqlite3.connect("")
    db.executescript("""
        PRAGMA temp_store=FILE;
        PRAGMA cache_size=-16384;
        CREATE TABLE frames(uid TEXT PRIMARY KEY, data BLOB, src TEXT, seq INTEGER,
                            scope TEXT, origin TEXT, split TEXT, session TEXT, run TEXT, layout TEXT,
                            token TEXT, stamp INTEGER, present INTEGER,
                            UNIQUE(session,seq), UNIQUE(session,token));
        CREATE TABLE samples(uid TEXT, n INTEGER, view TEXT, input TEXT, target TEXT,
                             selected INTEGER DEFAULT 0, subset INTEGER DEFAULT 100,
                              priority INTEGER, rank TEXT, full_room INTEGER, proof BLOB, PRIMARY KEY(uid,n));
        CREATE INDEX inputs ON samples(input);
        CREATE TEMP TABLE detectors(id INTEGER PRIMARY KEY, level INTEGER, traits TEXT,
                                    withheld INTEGER DEFAULT 0);
        CREATE INDEX domains ON frames(scope);
        CREATE INDEX sessions ON frames(session);
        CREATE TABLE appearances(uid TEXT, n INTEGER, condition TEXT);
        CREATE INDEX by_condition ON appearances(condition);
    """)
    return db


def scope_key(frame):
    """Return the canonical domain key used for policies and proofs."""
    domain = [frame[k] for k in ("origin", "environment_sha256", "backend_id", "backend_version")]
    return canonical_json([*domain, frame["row"]["width"], frame["row"]["height"]]).decode()


def _add(db, record, *, frozen_selection=None):
    frame = record["frame"]
    row = frame["row"]
    uid = row["frame_uid"]
    # A reader needs the partition keys, sample digests and the claimed
    # selection only. Do not spool a second copy of all labels and crops.
    data = canonical_json(record if frozen_selection is None else frozen_selection)
    if len(data) > _MAX_SHARD // 2:
        raise ValueError("excessive index record")
    old = db.execute("SELECT data FROM frames WHERE uid=?", (uid,)).fetchone()
    if old is not None:
        if frozen_selection is not None or old[0] != data:
            raise ValueError("same frame key with different source or checked results")
        return
    scope = scope_key(frame)
    prefix = frame["origin"] + ":"
    try:
        db.execute("INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            uid, data, frame["source_sha256"], row["frame_id"], scope, frame["origin"], frame["split"],
            prefix + frame["session_id"], prefix + frame["run_id"], frame["layout"],
            row["bind_token"], row["timestamp_ns"], row["present_seq"]))
    except (sqlite3.IntegrityError, OverflowError) as exc:
        raise ValueError("session sequence or binding conflict") from exc
    for n, item in enumerate(record["items"]):
        rank = sha256_digest(canonical_json([uid, item["view"], item["subject"], item["route"]]))
        full = item["view"] == "E" and item["subject"] == "frame" and item["route"] == "room"
        entry = db.execute("INSERT INTO samples(uid,n,view,input,target,rank,full_room,proof) VALUES (?,?,?,?,?,?,?,?)", (
            uid, n, item["view"], item["input"], sha256_digest(canonical_json(item["supervision"])), rank,
            full, canonical_json(item["conditions"])))
        if frame["origin"] == "controlled" and item["view"] == "B":
            db.execute("INSERT INTO detectors(id,level,traits) VALUES (?,?,?)",
                       (entry.lastrowid, *world_selection.measure(item)))
        db.executemany("INSERT INTO appearances VALUES (?,?,?)",
                       ((uid, n, c) for c in item["conditions"]))


def _representatives(db, *, local_only=False):
    """Pick one source for each eligible input, before same-domain alignment.

    A player duplicate must not displace the controlled reference needed
    for a quota. The choice is repeated for crops if the B cap changed the
    matching. Supervision conflicts and split leaks are always checked first.
    """
    db.execute("""UPDATE samples SET selected=1 WHERE rowid IN (
                  SELECT id FROM (SELECT s.rowid AS id,row_number() OVER
                  (PARTITION BY input ORDER BY origin!='controlled',rank,s.uid,n) AS i
                  FROM samples s JOIN frames USING(uid)
                  WHERE input NOT IN (SELECT input FROM quarantine)
                    AND (NOT ? OR view IN ('A','D'))) WHERE i=1)""", (local_only,))


def _partition(db):
    controlled, = db.execute("SELECT count(*) FROM frames WHERE origin='controlled'").fetchone()
    if controlled > capacity.MAX_PARENT_FRAMES:
        raise ValueError("excessive controlled selection")
    # Session and run IDs form a bipartite graph; resumed runs join components.
    links = {}

    def find(k):
        while links.setdefault(k, k) != k:
            links[k] = links[links[k]]
            k = links[k]
        return k

    for session, run, layout in db.execute("SELECT DISTINCT session,run,layout FROM frames"):
        group = [find("s:" + session), find("r:" + run)]
        if layout is not None:
            group.append(find("l:" + layout))
        for key in group:
            links[key] = min(group)
    assigned = {}
    for session, split in db.execute("SELECT DISTINCT session,split FROM frames").fetchall():
        group = find("s:" + session)
        if split is None:
            fraction = int(sha256_digest(group.encode())[:16], 16) * 10
            split = coverage.SPLITS[int(fraction >= 8 * 2**64) + int(fraction >= 9 * 2**64)]
            db.execute("UPDATE frames SET split=? WHERE session=?", (split, session))
        if assigned.setdefault(group, split) != split:
            raise ValueError("cross-partition session, continued run or layout")
    previous = None
    for session, stamp, present in db.execute(
            "SELECT session,stamp,present FROM frames ORDER BY session,seq"):
        if previous and previous[0] == session and (stamp <= previous[1] or present <= previous[2]):
            raise ValueError("non-increasing cross-segment presentation")
        previous = session, stamp, present
    if db.execute("SELECT 1 FROM samples GROUP BY input HAVING count(distinct target)>1 LIMIT 1").fetchone():
        raise ValueError("AL-EQ-01: conflicting visual labels for identical model input")
    # Keep the complete source and all projections. Cross-split local inputs
    # lose every reference, even siblings that repeat within just one split.
    # Check all supervision above before excluding anything from selection.
    db.execute("CREATE TEMP TABLE quarantine(input TEXT PRIMARY KEY) WITHOUT ROWID")
    db.execute("""INSERT INTO quarantine SELECT input FROM samples JOIN frames USING(uid)
                  GROUP BY input HAVING min(split) != max(split)""")
    if db.execute("""SELECT 1 FROM samples JOIN quarantine USING(input)
                     WHERE view NOT IN ('A','D') LIMIT 1""").fetchone():
        raise ValueError("identical model input crosses partitions")
    _representatives(db)
    reuse.align(db)
    if world_selection.limit(db):
        # A withheld B can free a crop, and a player fallback can enable
        # a new match. Restore the original local tie breaks first.
        db.execute("UPDATE samples SET selected=0 WHERE view IN ('A','D')")
        _representatives(db, local_only=True)
        reuse.align(db)
    # Prefer rare conditions; never change validation or test selections.
    db.executescript("""
        CREATE TEMP TABLE rarity AS
        SELECT condition,count(*) AS freq FROM appearances JOIN samples USING(uid,n)
        JOIN frames USING(uid) WHERE selected=1 AND split='train' GROUP BY condition;
        CREATE INDEX rarity_key ON rarity(condition);
        CREATE INDEX by_sample ON appearances(uid,n);
        UPDATE samples SET priority=coalesce((
            SELECT min(freq) FROM appearances a JOIN rarity USING(condition)
            WHERE samples.uid=a.uid AND samples.n=a.n),2147483647);
        CREATE TEMP TABLE ranked AS
        SELECT samples.rowid AS id,row_number() OVER (PARTITION BY view,level ORDER BY priority,rank) AS pos,
            count(*) OVER (PARTITION BY view,level) AS size
        FROM samples JOIN frames USING(uid) LEFT JOIN detectors ON samples.rowid=detectors.id
        WHERE selected=1 AND split='train';
        UPDATE samples SET subset=25 WHERE rowid IN (SELECT id FROM ranked WHERE 4*(pos-1)<size);
        UPDATE samples SET subset=50 WHERE subset=100 AND rowid IN (
            SELECT id FROM ranked WHERE 2*(pos-1)<size);
    """)


def _rows(db, scope=None):
    query = "SELECT uid,data,split FROM frames"
    args = ()
    if scope is not None:
        query += " WHERE scope=?"
        args = (scope,)
    for uid, data, split in db.execute(query + " ORDER BY src,seq", args):
        record = source.parse_json_object(data, "index record")
        yield record, split, _selected(db, uid)


def _selected(db, uid):
    return list(db.execute(
        "SELECT n,subset FROM samples WHERE uid=? AND selected=1 ORDER BY n", (uid,)))


def _domain_rows(db, scope):
    for record, split, selection in _rows(db, scope):
        for n, subset in selection:
            yield {"frame": record["frame"], "tasks": record["tasks"], "split": split,
                   "subset": subset, **record["items"][n]}


def _check_proof(proof):
    if type(proof) is not dict or set(proof) != {"rules", "resources", "dictionary", "coverage", "tests"}:
        raise ValueError("AL-CER-01: missing domain audit or incomplete certification")
    for name, value in proof.items():
        source.require_match(source.SHA256_PATTERN, value, name)


def _require_selected(db, scope):
    """Each proof must cover a view that survived selection in its own domain."""
    if not db.execute("""SELECT 1 FROM frames JOIN samples USING(uid)
                         WHERE scope=? AND selected=1 LIMIT 1""", (scope,)).fetchone():
        raise ValueError("AL-CER-01: no selected views for domain")


def _proofs(db, policy):
    proofs = {}
    for scope, in db.execute("SELECT DISTINCT scope FROM frames ORDER BY scope"):
        rows = _domain_rows(db, scope)
        local = _for_scope(policy, scope)
        proof = local.certify(source.parse_json(scope.encode(), "domain"), rows)
        if next(rows, None) is not None:
            raise ValueError("AL-CER-01: missing domain audit or incomplete certification")
        _require_selected(db, scope)
        _check_proof(proof)
        proofs[scope] = proof
    if not proofs:
        raise ValueError("no certified views")
    return proofs


def _write(path, data):
    with path.open("xb") as stream:
        if stream.write(data) != len(data):
            raise OSError("short index write")
        stream.flush()
        os.fsync(stream.fileno())
    return {"bytes": len(data), "sha256": sha256_digest(data)}


def _check_selection(db, policy):
    # Use the full UID table, not the deduplicated rows handed to certify().
    # Never accumulate state on a policy that might be reused for a later run.
    if type(policy) is ScopedPolicies:
        domains = {key for key, in db.execute("SELECT DISTINCT scope FROM frames")}
        if domains != policy.by_scope.keys():
            raise ValueError("AL-CER-01: release does not cover the exact policy scopes")
        for key, local in policy.by_scope.items():
            if local.required_frames:
                parents = db.execute("SELECT uid FROM frames WHERE scope=?", (key,))
                if sum(uid in local.required_frames for uid, in parents) != len(local.required_frames):
                    raise ValueError("AL-CER-01: incomplete sealed frame selection for scope")
    elif policy is not None and policy.required_frames:
        found = sum(uid in policy.required_frames for uid, in db.execute("SELECT uid FROM frames"))
        if found != len(policy.required_frames):
            raise ValueError("AL-CER-01: incomplete sealed frame selection")


def _count_selection(counts, origin, split, items, selected):
    """Use identical accounting at publication, import and batch preflight."""
    counts["frames"] += 1
    counts["duplicates"] += len(items) - len(selected)
    last = -1
    for n, subset in selected:
        if (type(n) is not int or not last < n < len(items) or type(subset) is not int
                or subset not in (25, 50, 100) or (split != "train" and subset != 100)):
            raise ValueError("invalid partition, deduplication or training subset")
        last = n
        item = items[n]
        name = item["view"]
        if name == "E" and item["subject"] == coverage.ROOM_GEOMETRY_SUBJECT:
            name = "room_geometry_only"
        counts[f"{origin}/{split}/{name}"] += 1


def _count_quarantine(db, counts):
    """Separate withheld references from ordinary duplicates, using the full index."""
    groups, = db.execute("SELECT count(*) FROM quarantine").fetchone()
    if groups:
        counts["quarantined_inputs"] = groups
        for origin, split, view, total in db.execute("""
                SELECT origin,split,view,count(*) FROM quarantine
                JOIN samples USING(input) JOIN frames USING(uid) GROUP BY origin,split,view"""):
            counts[f"{origin}/{split}/quarantined_{view}"] = total
            counts["quarantined_crops"] += total
            counts["duplicates"] -= total


def _publish(folder, policy, db, frozen=False):
    """Consume the staging database and verify the serialized selection before rename."""
    _check_selection(db, policy)
    _partition(db)
    if frozen and db.execute("""SELECT 1 FROM frames JOIN frozen USING(uid)
                                WHERE frames.split != frozen.split LIMIT 1""").fetchone():
        raise ValueError("merging would move a frozen session across partitions")
    proofs = _proofs(db, policy)
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".dataset-") as tmp:
        out = Path(tmp) / "publish"
        out.mkdir(mode=0o700)
        for name in ("index", "views", "reports"):
            (out / name).mkdir(mode=0o700)
        files, counts = {}, Counter()
        buffers = [bytearray() for _ in _TABLES]
        shards = used = 0

        def flush():
            nonlocal shards, used
            if not buffers[0]:
                return
            for name, buffer in zip(_TABLES, buffers, strict=True):
                dest = f"{name}-{shards:05d}.jsonl.zst"
                data = zstd.ZstdCompressor(write_checksum=True).compress(buffer)
                used += len(data)
                if used > _MAX_INDEX or shards >= 20000:
                    raise ValueError("index exceeds publication limit")
                files[dest] = _write(out / dest, data)
                buffer.clear()
            shards += 1

        for record, split, selected in _rows(db):
            items = record["items"]
            crops = [item.pop("crop") for item in items]
            lines = [canonical_json(value) + b"\n" for value in (
                record["frame"], record["tasks"], crops,
                {"split": split, "items": items, "selected": selected})]
            if any(len(a) + len(b) > _MAX_SHARD for a, b in zip(buffers, lines)):
                flush()
            for buffer, line in zip(buffers, lines, strict=True):
                buffer.extend(line)
            _count_selection(counts, record["frame"]["origin"], split, items, selected)
        flush()
        _count_quarantine(db, counts)
        world_selection.account(db, counts)
        # No subsequent step needs the full label and crop spool. Release
        # its temporary files before readback builds a fresh selection DB.
        db.close()
        domain_bytes = canonical_json(proofs)
        if len(domain_bytes) > source.MAX_JSON_BYTES:
            raise ValueError("domain proofs exceed reader limit")
        files["reports/domains.json"] = _write(out / "reports/domains.json", domain_bytes)
        manifest = {"format": "iv-dataset/1", "state": "certified", "schema_version": "2.0",
                    "view_profile": views.VIEW_PROFILE, "semantics_sha256": policy.semantics_sha256,
                    "files": files, "shards": shards, "counts": dict(counts)}
        raw = canonical_json(manifest)
        _write(out / "manifest.json", raw)
        pin = sha256_digest(raw)
        count = sum(1 for _ in _read(out, pin))
        if count != counts["frames"]:
            raise ValueError("published index record count mismatch")
        publish_directory(out, folder)
        return pin


def publish(folder: Path, sources: Iterable[Path], policy: ReleasePolicy | ScopedPolicies) -> str:
    """Replay and check all selected tasks; return the independent manifest pin."""
    _policy(policy)
    with closing(_connect()) as db:
        for root in sources:
            for record in _checked(root, policy):
                _add(db, record)
        return _publish(folder, policy, db)


def _read(folder, pin, semantics=None):
    """Verify one release independently, including before combining multiple releases."""
    with closing(_connect()) as db:
        yield from _read_shards(folder, pin, semantics, selection_db=db)


def _selection_keys(frame, selection, tasks, crops):
    """Validate keys and bounds before building the temporary SQLite index."""
    source.require_object(frame, "frame")
    row = source.require_object(frame.get("row"), "frame row")
    source.require_object(selection, "selection")
    items = source.require_list(selection.get("items"), "selection items")
    selected = source.require_list(selection.get("selected"), "selected positions")
    split = selection.get("split")
    if (not 1 <= len(items) <= 4096 or len(selected) > len(items)
            or len(source.require_list(crops, "crops")) != len(items)
            or not 1 <= len(source.require_object(tasks, "task checks")) <= 65
            or split not in coverage.SPLITS or frame.get("origin") not in ("controlled", "human")):
        raise ValueError("invalid dataset selection")
    if frame["origin"] == "human":
        if frame["split"] is not None or frame["layout"] is not None:
            raise ValueError("human source cannot set a partition")
    elif frame.get("split") != split or not source.require_match(source.SHA256_PATTERN, frame.get("layout"), "layout"):
        raise ValueError("controlled split differs from parent layout")
    for name in ("session_id", "run_id", "segment_id"):
        source.require_match(source.UUID_PATTERN, frame.get(name), name)
    source.require_match(source.SHA256_PATTERN, frame.get("source_sha256"), "source")
    for name in source.SEQUENCE_FIELDS:
        source.require_uint(row.get(name), name)
    source.require_frame_uid(row, frame)
    source.require_match(source.TOKEN_PATTERN, row.get("bind_token"), "bind_token")
    for item in items:
        source.require_object(item, "projection")
        if item.get("view") not in ("B", "E", "A", "D"):
            raise ValueError("invalid view")
        source.require_match(source.SHA256_PATTERN, item.get("input"), "model input")
        conditions = source.require_list(item.get("conditions"), "coverage conditions")
        if conditions != _conditions(conditions):
            raise ValueError("invalid coverage conditions")


def _read_shards(folder, pin, semantics=None, *, selection_db=None):
    """Stream pinned shards. Only a second pass over a verified pin may omit selection_db."""
    source.require_match(source.SHA256_PATTERN, pin, "trusted release pin")
    with source.open_package(folder) as package:
        with package.open("manifest.json") as stream:
            raw = stream.read(source.MAX_JSON_BYTES + 1)
        if len(raw) > source.MAX_JSON_BYTES or sha256_digest(raw) != pin:
            raise ValueError("untrusted dataset manifest")
        manifest = source.parse_json_object(raw, "manifest.json")
        source.require_same(manifest, {"format": "iv-dataset/1", "state": "certified",
                                "schema_version": "2.0", "view_profile": views.VIEW_PROFILE},
                     "dataset manifest")
        declared = source.require_match(source.SHA256_PATTERN, manifest.get("semantics_sha256"), "semantic fingerprint")
        if semantics is not None and semantics != declared:
            raise ValueError("incompatible task semantics or preprocessing")
        shards = source.require_uint(manifest["shards"], "shards", 20000)
        files = manifest["files"]
        expected = {f"{name}-{n:05d}.jsonl.zst" for n in range(shards) for name in _TABLES}
        if not shards or files.keys() != expected | {"reports/domains.json"}:
            raise ValueError("incomplete shard inventory")
        # Preflight all shards, including the final footer, before yielding.
        total = 0
        for path, spec in files.items():
            size = source.require_uint(spec["bytes"], "shard size", _MAX_SHARD + 65536)
            if path != "reports/domains.json":
                total += size
                if total > _MAX_INDEX:
                    raise ValueError("index exceeds publication limit")
            with package.open(path) as stream:
                if (os.fstat(stream.fileno()).st_size != size
                        or hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]):
                    raise ValueError(f"changed dataset file {path}")
        with package.open("reports/domains.json") as stream:
            raw = stream.read(source.MAX_JSON_BYTES + 1)
        if len(raw) > source.MAX_JSON_BYTES or sha256_digest(raw) != files["reports/domains.json"]["sha256"]:
            raise ValueError("invalid or changed domain proofs")
        proofs = source.parse_json_object(raw, "reports/domains.json")
        for proof in proofs.values():
            _check_proof(proof)
        seen_scopes = set()
        previous = None
        counts = Counter()
        for n in range(shards):
            columns = []
            for name in _TABLES:
                path = f"{name}-{n:05d}.jsonl.zst"
                with package.open(path) as stream:
                    data = stream.read(files[path]["bytes"] + 1)
                if sha256_digest(data) != files[path]["sha256"]:
                    raise ValueError("shard changed during read")
                try:
                    parameters = zstd.get_frame_parameters(data)
                    if (not 0 < parameters.content_size <= _MAX_SHARD
                            or parameters.window_size > _MAX_SHARD):
                        raise ValueError("excessive index shard")
                    raw = zstd.ZstdDecompressor().decompress(
                        data, max_output_size=_MAX_SHARD, allow_extra_data=False)
                except zstd.ZstdError as exc:
                    raise ValueError(f"invalid compressed index shard: {path}") from exc
                if len(raw) != parameters.content_size:
                    raise ValueError("index shard size mismatch")
                columns.append(raw.splitlines())
            for raw_row in zip(*columns, strict=True):
                frame, tasks, crops, selection = (source.parse_json(v, "dataset row") for v in raw_row)
                if selection_db is not None:
                    _selection_keys(frame, selection, tasks, crops)
                    position = frame["source_sha256"], frame["row"]["frame_id"]
                    if previous is not None and position < previous:
                        raise ValueError("unordered dataset frames")
                    previous = position
                scope = scope_key(frame)
                if scope not in proofs:
                    raise ValueError("AL-CER-01: missing domain for frame")
                seen_scopes.add(scope)
                for item, crop in zip(selection["items"], crops, strict=True):
                    item["crop"] = crop
                _count_selection(counts, frame["origin"], selection["split"],
                                 selection["items"], selection["selected"])
                record = {"frame": frame, "tasks": tasks, "items": selection["items"]}
                split, selected = selection["split"], selection["selected"]
                if selection_db is not None:
                    _add(selection_db, record, frozen_selection=(split, selected))
                yield record, split, selected
        if not seen_scopes or seen_scopes != proofs.keys():
            raise ValueError("AL-CER-01: empty release or unused domain proofs")
        if selection_db is not None:
            _partition(selection_db)
            for scope in seen_scopes:
                _require_selected(selection_db, scope)
            for uid, split, frozen in selection_db.execute("SELECT uid,split,data FROM frames"):
                if canonical_json((split, _selected(selection_db, uid))) != frozen:
                    raise ValueError("invalid partition, deduplication or training subset")
            _count_quarantine(selection_db, counts)
            world_selection.account(selection_db, counts)
            if canonical_json(dict(counts)) != canonical_json(manifest.get("counts")):
                raise ValueError("dataset manifest counts differ from selected views")


def _source_inputs(root, db):
    """Rebuild every routed input, including duplicates and quarantined references."""
    key = None

    def check(package, manifest, row, bgra):
        nonlocal key
        if key is None:
            key = _segment_key(package)
        uid = row["frame_uid"]
        match = db.execute("SELECT binding,inputs FROM pending WHERE uid=? AND src=?", (uid, key)).fetchone()
        if match is None:
            return
        if sha256_digest(canonical_json(_frame(package, manifest, key, row))) != match[0]:
            raise ValueError("source index mismatch")
        rgb = views.iv480(bgra, row["width"], row["height"])
        for view, route, crop, expected in source.parse_json(match[1], "input references"):
            if model_input_key(rgb, view, route, crop) != expected:
                raise ValueError("actual training input differs from certified input")
        db.execute("DELETE FROM pending WHERE uid=?", (uid,))

    with source.verified_source(root, check_row=check):
        return key


def _bindings(roots, *, db=None):
    paths = {}
    for root in roots:
        if db is None:
            with source.verified_source(root) as (package, *_):
                paths[_segment_key(package)] = root
        else:
            paths[_source_inputs(root, db)] = root
    if db is not None and db.execute("SELECT 1 FROM pending LIMIT 1").fetchone():
        raise ValueError("missing sealed source or dataset frame")
    return paths


def decode_task_checks(checks, policy):
    """Validate every task record before exposing only accepted labels to projectors."""
    if (type(checks) is not dict or _SCREEN not in checks
            or policy is not None and checks.keys() != {_SCREEN, *policy.tasks}):
        raise ValueError("incompatible or missing local projection tasks")
    tasks = {}
    for task, result in checks.items():
        source.require_match(replay.TASK_PATTERN, task, "task")
        source.require_object(result, "task evidence")
        source.require_match(source.SHA256_PATTERN, result.get("replay_sha256"), "task replay digest")
        if result.get("status") == "rejected":
            reason = task, result.get("rule"), result.get("detail")
            if (result.keys() != {"status", "rule", "detail", "replay_sha256"}
                    or not _visual_rejection(*reason)
                    or policy is not None and reason not in policy.task_rejections):
                raise ValueError("invalid or unapproved task rejection")
            continue
        if (result.keys() != {"labels", "leaves", "replay_sha256", "label_sha256"}
                or any(type(leaf) is not dict or leaf.keys() != {"state", "rule_id", "reason"}
                       for leaf in source.require_object(result["leaves"], "task conclusions").values())):
            raise ValueError("incomplete task evidence")
        tasks[task] = replay.TaskLabels(*checked_labels({"status": "checked", **result}))
    if len({r["replay_sha256"] for r in checks.values()}) != 1:
        raise ValueError("task results or rejection not bound to the same frame replay")
    if tasks[_SCREEN].labels.get("screen", {}).get("playable") is not True:
        raise ValueError("nonplayable frame in release")
    return tasks


def _import_tasks(policy, pin, frame, checks, package, manifest, environment, bgra, obs, snap):
    """Only an independently pinned export may stand in for local replay."""
    row = frame["row"]
    scope = (pin, frame["origin"], frame["backend_id"], frame["backend_version"],
             frame["environment_sha256"], row["width"], row["height"])
    required = (_SCREEN, *policy.tasks)
    if type(checks) is not dict or checks.keys() != set(required):
        raise ValueError("incompatible or missing exported tasks")
    if scope not in policy.trusted_exports:
        local, tasks = _local_tasks(policy, package, manifest, environment, row, bgra, obs, snap)
        if canonical_json(local) != canonical_json(checks):
            raise ValueError("exported tasks differ from local replay")
        return tasks
    return decode_task_checks(checks, policy)


def _import_release(db, directory, pin, paths, policy):
    with closing(_read(directory, pin, policy.semantics_sha256)) as entries:
        _import_segments(db, entries, pin, paths, policy)


def _import_segments(db, entries, pin, paths, policy):
    for key, rows in groupby(entries, lambda entry: entry[0]["frame"]["source_sha256"]):
        if key not in paths:
            raise ValueError("missing sealed source")
        with source.verified_source(paths[key]) as (package, manifest, environment, blocks):
            if _segment_key(package) != key:
                raise ValueError("changed sealed source")
            with closing(source.iter_records(package, manifest, blocks)) as records:
                for record, split, _ in rows:
                    uid = record["frame"]["row"]["frame_uid"]
                    for row, bgra, obs, snap in records:
                        if row["frame_uid"] == uid:
                            break
                    else:
                        raise ValueError("missing or unordered exported frame")
                    frame = _frame(package, manifest, key, row)
                    if canonical_json(record["frame"]) != canonical_json(frame) or split not in coverage.SPLITS:
                        raise ValueError("exported frame differs from sealed source")
                    local = _for_scope(policy, scope_key(frame))
                    _validate_frame(local, frame)
                    tasks = _import_tasks(local, pin, frame, record["tasks"], package, manifest,
                                          environment, bgra, obs, snap)
                    items = _projections(local, row, bgra, tasks, record["tasks"])
                    if not items or canonical_json(record["items"]) != canonical_json(items):
                        raise ValueError("exported views differ from local projection")
                    _add(db, record)
                    db.execute("INSERT INTO frozen VALUES (?,?)", (uid, split))
            package.inventory()


def merge(folder: Path, releases: Iterable[tuple[Path, str]], sources: Iterable[Path],
          policy: ReleasePolicy | ScopedPolicies) -> str:
    """Merge pinned releases with local replay or exact, independently approved exports."""
    _policy(policy)
    paths = _bindings(sources)
    with closing(_connect()) as db:
        db.execute("CREATE TABLE frozen(uid TEXT,split TEXT)")
        for directory, pin in releases:
            try:
                _import_release(db, directory, pin, paths, policy)
            except (KeyError, TypeError, IndexError, AttributeError) as exc:
                raise ValueError(f"invalid exported record: {exc}") from exc
        return _publish(folder, policy, db, frozen=True)


def _reader_preflight(folder, pin, policy, *, sources):
    """Recompute grouping, inputs and subsets under the caller-validated policy."""
    semantics = policy.semantics_sha256 if policy is not None else None
    with closing(_connect()) as db, closing(_read_shards(folder, pin, semantics, selection_db=db)) as entries:
        # Only the routing and geometry needed to recheck the source pixels
        # are retained on disk. Sources may arrive in any order.
        db.execute("""CREATE TEMP TABLE pending(uid TEXT PRIMARY KEY,src TEXT,binding TEXT,inputs BLOB)
                      WITHOUT ROWID""")
        for record, _, _ in entries:
            frame, checks = record["frame"], record["tasks"]
            local = _for_scope(policy, scope_key(frame))
            _validate_frame(local, frame)
            row = frame["row"]
            uid = row["frame_uid"]
            tasks = decode_task_checks(checks, local)
            if local is None:
                room_supervision.check_tasks(tasks)
            seen = set()
            for item in record["items"]:
                _read_crop(row, item, checks)
                key = item["view"], item["subject"], item["route"]
                if key in seen:
                    raise ValueError("duplicate dataset view")
                seen.add(key)
                supervision = item["supervision"]
                masked = item["view"] == "E"
                fields = {"labels", "leaves"}
                if supervision.keys() != (fields | {"loss_mask"} if masked else fields):
                    raise ValueError("invalid supervision")
                labels, leaves = checked_labels({"status": "checked", **{k: supervision[k] for k in fields}})
                if masked:
                    room_supervision.check_domain(labels)
                    expected_mask = room_supervision.loss_mask(
                        item["subject"], replay.TaskLabels(labels, leaves), tasks, checks)
                    if canonical_json(supervision["loss_mask"]) != canonical_json(expected_mask):
                        raise ValueError("room loss mask disagrees with checked tasks")
                if any(leaf.rule_id in ("AL-PRG-01", "AL-HUD-08") for leaf in leaves.values()):
                    raise ValueError("program-filled field in training supervision")
                if item.get("projection_sha256") != projection_digest(uid, item, checks):
                    raise ValueError("training projection differs from checked task evidence")
            if local is not None:
                expected = project_checked(local, uid, tasks, checks, native_size=(row["width"], row["height"]))
                # Geometry and routing are never authorized by a second copy
                # in the selection shard, even if the whole release was re-pinned.
                # RGB is reconstructed later from the separately sealed source.
                stored = [{k: v for k, v in item.items() if k not in ("input", "projection_sha256")}
                          for item in record["items"]]
                if canonical_json(expected) != canonical_json(stored):
                    raise ValueError("stored views differ from local projection of checked tasks")
            inputs = [(v["view"], v["route"], v["crop"], v["input"]) for v in record["items"]]
            db.execute("INSERT INTO pending VALUES (?,?,?,?)",
                       (uid, frame["source_sha256"], sha256_digest(canonical_json(frame)), canonical_json(inputs)))
        _check_selection(db, policy)
        return _bindings(sources, db=db)


@contextmanager
def _pixels(root, digest):
    with source.verified_source(root) as (package, manifest, _, blocks):
        if _segment_key(package) != digest:
            raise ValueError("source changed since certification")
        records = source.iter_records(package, manifest, blocks)
        try:
            yield package, manifest, records
        finally:
            records.close()


def iter_batches(folder: Path, pin: str, sources: Iterable[Path], *, split: str, view: str,
                 policy: ReleasePolicy | ScopedPolicies, batch_size: int = 8,
                 subset: int = 100) -> Iterator[list[dict]]:
    """Read one pinned B/E/A/D selection; batch elements keep their own geometry.

    The caller supplies an independently approved manifest pin and a trusted
    local policy. Preflight rebuilds all views using ``project`` and ``world_box``
    and verifies their actual inputs from the sealed pixels across all splits.
    This requires no native replay and cannot authorize a new or foreign release.
    Use ``merge`` for imports. All E samples return
    ``loss_mask`` alongside ``labels`` and ``leaves``. A false entry omits
    the room type and its leaf entirely. Never fill it from the frame metadata.
    """
    yield from iter_checked_batches(folder, pin, sources, split=split, view=view, policy=policy,
                        batch_size=batch_size, subset=subset, statistics=False)


def iter_checked_batches(folder, pin, sources, *, split, view, policy, batch_size, subset, statistics):
    """Stream checked samples, or only byte counts for the standalone integrity CLI."""
    if not statistics and policy is None:
        raise ValueError("training batches require an explicit local ReleasePolicy")
    if policy is not None:
        _policy(policy)
    if (split not in coverage.SPLITS or view not in ("B", "E", "A", "D")
            or type(batch_size) is not int or not 1 <= batch_size <= 128
            or type(subset) is not int or subset not in (25, 50, 100)
            or (split != "train" and subset != 100)):
        raise ValueError("invalid training batch selection")
    try:
        paths = _reader_preflight(folder, pin, policy, sources=sources)
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise ValueError(f"invalid dataset selection or crop: {exc}") from exc
    with closing(_read_shards(folder, pin)) as entries:
        yield from _stream_batches(entries, paths, split, view, subset, batch_size, statistics)


def _stream_batches(entries, paths, split, view, subset, batch_size, statistics):
    batch = []
    for key, rows in groupby(entries, lambda entry: entry[0]["frame"]["source_sha256"]):
        if key not in paths:
            raise ValueError("missing sealed source")
        with ExitStack() as stack:
            package = manifest = records = None
            for record, actual_split, selected in rows:
                frame = record["frame"]
                choices = [record["items"][n] for n, minimum in selected if
                           actual_split == split and minimum <= subset and record["items"][n]["view"] == view]
                if not choices:
                    continue
                if records is None:
                    package, manifest, records = stack.enter_context(_pixels(paths[key], key))
                row = frame["row"]
                for current, bgra, _, _ in records:
                    if current["frame_uid"] == row["frame_uid"]:
                        break
                else:
                    raise ValueError("dataset frame missing from source")
                if canonical_json(frame) != canonical_json(_frame(package, manifest, key, current)):
                    raise ValueError("source index mismatch")
                rgb = views.iv480(bgra, row["width"], row["height"])
                for item in choices:
                    expected = _read_crop(row, item, record["tasks"])
                    image, size, context, checked = _image(rgb, item, expected)
                    if checked != item["input"]:
                        raise ValueError("actual training input differs from certified input")
                    if statistics:
                        batch.append({"size": size, "bytes": len(image)})
                    else:
                        batch.append({"rgb": image, "size": size, "context": context,
                                      **item["supervision"], "trace": {
                                          "origin": frame["origin"], "frame_uid": row["frame_uid"],
                                          "subject": item["subject"], "source_sha256": key}})
                    if len(batch) == batch_size:
                        yield batch
                        batch = []
    if batch:
        yield batch

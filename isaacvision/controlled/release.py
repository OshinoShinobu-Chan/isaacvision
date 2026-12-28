"""Bind Linux release rules to verified, sealed captures and local resources.

The input runs are evidence, never a source of release approvals. The rules
can be exercised on dedicated diagnostics, but the index excludes those
frames and the domain gate cannot issue a proof for them.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain, groupby
from pathlib import Path

from isaacvision.dataset import coverage, domains, index, views
from isaacvision.dataset.replay import ReplayError

from . import io
from .capture import runner
from .effects import target_inputs
from .hud.hud_active import slot_rules
from .hud.hud_resources import resource_rule
from .hud.layers.pocket_layers import pocket_index
from .hud.layers.spell_layers import spell_index
from .hud.secondary_atlas import load_controls
from .planning import recipe
from .planning.room_exposure import (
    loaded_room_roles,
    normal_group_index,
    normal_group_progress,
)
from .replay.backend import linux_registry
from .review import audit, projection
from .review.task_batch import SCREEN
from .room import basic_room
from .visual.assets import upload_index
from .visual.icon_layers import comparison_textures
from .visual.screen import screen_rule
from .world import basic_world, prop_inputs
from .world.basic_scene import scene_proof


@dataclass(frozen=True, slots=True)
class ReleaseReview:
    """An independent, local approval of one exact controlled selection.

    Notes:
        The approving application verifies dictionary completeness, actual-input
        equivalence, semantic and condition coverage and regression results.
        It pins the scope and all five proof digests together. A capture, an
        attribution report or a digest computed by the producer is insufficient.

    Attributes:
        dictionary (Path): Local reviewed visual dictionary and collision evidence.
        tests (Path): Local reviewed semantic, field coverage and test evidence.
        pin (str): Independently approved lowercase SHA-256 of the canonical
            pair ``[scope, proofs]``. Never take this value from the input package.
    """

    dictionary: Path
    tests: Path
    pin: str


@dataclass(frozen=True, slots=True)
class _Frame:
    source: str
    pixels: str
    scene: str
    split: str
    layout: str | None
    session: str
    token: str
    sequence: int
    timestamp: int
    run: str
    segment: str
    row_sha256: str
    baseline: bool


def _require(ok, reason):
    if not ok:
        raise ReplayError("AL-CER-01", reason)


def _registry(game: Path, locked: dict, visual: dict):
    """Install only the task groups with implemented training projections."""
    icons = comparison_textures(game, visual)
    controls = load_controls(game)
    uploads = upload_index(visual)
    pockets = pocket_index(game, visual), uploads
    spells = spell_index(game, visual), uploads
    measure = scene_proof(game, visual, icons=icons)

    def prove(evidence, replay):
        return replay.scene_proof(evidence, measure)

    world = basic_world.world_rules(prove)
    rules = {
        SCREEN: screen_rule(game, visual),
        projection.WORLD: world[projection.WORLD],
        **basic_room.room_rules(prove),
        coverage.ROOM_GEOMETRY_TASK: basic_room.geometry_rule(prove),
        **slot_rules(game, visual, pockets, icons, controls=controls),
        "TG-2E-RESOURCES": resource_rule(game, visual, icon_pool=icons, spells=spells),
        projection.DISPLAY_TASK: projection.display_rule(prove),
        **{task: world[task] for task in projection.MEASURED_TASKS},
        target_inputs.TASK: basic_world.indicator_rule(prove),
        # As for displays, this sibling measures the complete schema family
        # and independently compares the actual B-derived input.
        prop_inputs.TASK: world[prop_inputs.EXPERT],
    }
    if tuple(rules) != (SCREEN, *projection.PROJECTION_TASKS):
        raise ValueError("incomplete controlled projection rule set")
    return linux_registry(game, locked, icons, rules, pockets=pockets, spells=spells, controls=controls,
                          targets=target_inputs.load_uploads(game, visual))


def _sealed_rows(run, selected):
    """Reopen only the two small metadata files pinned by the verified selection."""
    root = io.private(run / "segments")
    for item in selected:
        segment = io.private(root / item["episode_id"])
        raw = io.read(segment / "source.json")
        _require(io.digest(raw) == item["source_sha256"], "source changed after verification")
        manifest = io.decode(raw)
        entry, = (file for file in manifest["files"] if file["path"] == "frames.jsonl.zst")
        data = io.read(segment / entry["path"])
        _require(io.digest(data) == entry["sha256"], "frame index changed after verification")
        yield manifest, io.decode(io.unpack(data, 4 << 20))


def _selection(plan_id, episodes, selected, records, *, baselines=frozenset()):
    frames = {}
    for ep, item, (manifest, row) in zip(episodes, selected, records, strict=True):
        uid = f"c:{plan_id}:{ep['episode_id']}:{ep['step_id']}"
        _require(uid not in frames and uid == item["frame_uid"]
                 and io.canonical([ep[k] for k in ("number", "episode_id", "step_id", "split")])
                 == io.canonical([item[k] for k in ("number", "episode_id", "step_id", "split")]),
                 "selection does not match the locked episodes")
        _require(type(row) is dict and row.keys() == {
            "frame_uid", "frame_id", "bind_token", "present_seq", "timestamp_ns", "width", "height",
            "environment_sha256", "pixels_sha256", "record_index", "block_sha256", "scene_ref",
            "snapshot_ref", "observation_ref",
        } and row["frame_uid"] == uid and manifest["session_id"] == item["session_id"],
                 "unexpected controlled frame metadata")
        layout = ep["template"]["layout_sha256"] if ep["template"] else None
        frames[uid] = _Frame(item["source_sha256"], item["pixels_sha256"], item["scene_sha256"],
                             ep["split"], layout, item["session_id"], item["bind_token"],
                             item["present_seq"], item["timestamp_ns"], manifest["run_id"],
                             manifest["segment_id"], io.digest(io.canonical(row)),
                             ep["episode_id"] in baselines)
    return frames


def _validate_frame(frame, scope, frames):
    _require(type(frame) is dict and frame.keys() == {
        "origin", "session_id", "run_id", "segment_id", "environment_sha256", "backend_id",
        "backend_version", "source_sha256", "row", "layout", "split",
    } and type(frame["row"]) is dict, "unexpected controlled parent fields")
    row = frame["row"]
    item = frames.get(row.get("frame_uid"))
    _require(item is not None and item.split in coverage.SPLITS and item.layout is not None
             and frame["run_id"] == item.run and frame["segment_id"] == item.segment
             and io.digest(io.canonical(row)) == item.row_sha256
             and index.scope_key(frame) == index.canonical_json(scope).decode()
             and frame["source_sha256"] == item.source and frame["session_id"] == item.session
             and frame["split"] == item.split and frame["layout"] == item.layout
             and row["environment_sha256"] == scope[1] and row["pixels_sha256"] == item.pixels
             and row["bind_token"] == item.token and type(row["timestamp_ns"]) is int
             and row["timestamp_ns"] == item.timestamp and type(row["present_seq"]) is int
             and type(row["frame_id"]) is int and row["frame_id"] == row["present_seq"] == item.sequence,
             "frame outside the verified controlled selection")


def _room_purpose(baseline, room, boxes):
    """Assign one purpose to checked room structure, independently of type.

    Only original baseline membership comes from the regenerated recipe.
    The remaining cases use visible features of the validated projection.
    An effect entirely inside the rectangular floor proves a foreground
    distractor, not a particular occlusion, animation or curse.
    """
    if baseline:
        return "representative"
    if (room["entrances"] or room["functional_decorations"]
            or room["water_current_direction"] in ("up", "down", "left", "right")):
        return "entrances_decor_flow"
    if room["shape"] in ("tall", "tall_tight", "wide", "wide_tight", "large", "l_tl", "l_tr", "l_bl", "l_br"):
        return "scrolling_complex"
    floor = room["floor_box"]
    if room["shape"] == "normal" and floor and any(
            floor["x_min"] <= left / views.FRAME_WIDTH and right / views.FRAME_WIDTH <= floor["x_max"]
            and floor["y_min"] <= top / views.FRAME_HEIGHT and bottom / views.FRAME_HEIGHT <= floor["y_max"]
            for lane in ("projectile", "bomb", "creeps", "indicator", "landing_shadows")
            for left, top, right, bottom in boxes[lane]):
        return "visual_interference"
    _require(room["doors"], "no proved primary purpose for complete room")
    return "doors"


def _selection_coverage(rows, policy, frames):
    """Recompute selected-view quotas. A request or targeted hit earns no credit."""
    parents, passed, local, conditions = {}, set(), set(), set()
    approved_geometry_only = set()
    seen = set()
    kinds = domains.field_matrix()["room.room_type_id"]["enum"]
    room_types = {split: {str(kind): 0 for kind in kinds} for split in coverage.SPLITS}
    stream = hashlib.sha256()

    def keys():
        for uid, group in groupby(rows, lambda item: item["frame"]["row"]["frame_uid"]):
            _require(uid not in seen, "repeated controlled parent")
            seen.add(uid)
            first = next(group)
            frame, checks = first["frame"], first["tasks"]
            policy.validate_frame(frame)
            tasks = index.decode_task_checks(checks, policy)
            size = frame["row"]["width"], frame["row"]["height"]
            candidates = {(v["view"], v["subject"], v["route"]): v
                          for v in index.project_checked(policy, uid, tasks, checks, native_size=size)}
            binding = io.digest(io.canonical([frame, checks]))
            selected = []
            room = None
            for item in chain((first,), group):
                key = item["view"], item["subject"], item["route"]
                expected = candidates.pop(key, None)
                _require(expected is not None and item["split"] == frame["split"]
                         and type(item["subset"]) is int and item["subset"] in (25, 50, 100)
                         and (item["split"] == "train" or item["subset"] == 100)
                         and io.digest(io.canonical([item["frame"], item["tasks"]])) == binding,
                         "unbound or repeated selected view")
                expected["input"] = item["input"]
                expected["projection_sha256"] = index.projection_digest(uid, expected, checks)
                actual = {k: v for k, v in item.items() if k not in ("frame", "tasks", "split", "subset")}
                _require(io.canonical(actual) == io.canonical(expected), "changed selected projection")
                if key[0] == "B":
                    conditions.update((uid, c) for c in expected["conditions"])
                if key[0] == "E":
                    room = expected["supervision"]["labels"]["room"]
                    if key[1] == "frame":
                        room_types[frame["split"]][str(room["room_type_id"])] += 1
                    else:
                        # Projection checked the composition, approved decline
                        # and exact mask. A missing 6A alone earns no credit.
                        approved_geometry_only.add(uid)
                stream.update(io.canonical([binding, item["split"], item["subset"], expected]))
                selected.append((uid, *key))
            chosen = {key[1] for key in selected}
            boxes = None
            if "B" in chosen or room is not None:
                boxes = basic_world.detector_boxes(tasks[projection.WORLD].labels)
                if "B" in chosen and all(not items for lane, items in boxes.items() if lane != "player"):
                    conditions.add((uid, "no_attack_effects"))
            # Only selected views earn credit. E itself may have been
            # deduplicated even when its two checked tasks support B.
            parents[uid] = coverage.CoverageFrame(
                "controlled", frame["split"], True, scene_group=frames[uid].scene,
                world_boxes=boxes if "B" in chosen else None,
                room_purpose=_room_purpose(frames[uid].baseline, room, boxes) if room is not None else None)
            passed.update((uid, task) for task in tasks)
            local.update(key for key in selected if key[1] in ("A", "D"))
            yield from selected
            # The coverage audit consumes all evidence before advancing to
            # the next parent. Do not retain every box and task in the run.
            parents.clear()
            passed.clear()
            local.clear()
            conditions.clear()
            approved_geometry_only.clear()

    report = coverage.audit_controlled_coverage(
        parents, keys(), passed_frame_tasks=passed, passed_local_views=local, proved_conditions=conditions,
        approved_geometry_only=approved_geometry_only)
    _require(all(sum(counts.values()) == report["room_full_splits"][split]
                 and sum(counts.values()) + report["room_geometry_only"]["controlled"][split]
                 == report["room_splits"][split]
                 for split, counts in room_types.items()), "inconsistent room type coverage")
    report["room_type_frames"] = room_types
    # Diagnostic hits, held-out layouts, auxiliary geometry and a large
    # number of one easy type cannot satisfy a missing training positive.
    for kind in sorted(domains.TRAINING_ROOM_TYPES):
        if not room_types["train"][str(kind)]:
            report["gaps"][f"E.type.{kind}.train"] = {"actual": 0, "minimum": 1}
            report["quotas_met"] = False
    return {"selected_sha256": stream.hexdigest(), "quotas": report}


def _review(scope, rules, resources, report, approval):
    gaps = report["quotas"]["gaps"]
    _require(report["quotas"]["quotas_met"] and not gaps,
             f"controlled coverage incomplete: {len(gaps)} gaps, first: {next(iter(gaps), 'selection')}")
    _require(type(approval) is ReleaseReview, "independent dictionary and test approval required")
    proofs = {"rules": rules, "resources": resources, "coverage": io.digest(io.canonical(report))}
    for key in ("dictionary", "tests"):
        data = io.read(getattr(approval, key), 256 << 20)
        _require(bool(data), f"empty {key} evidence")
        proofs[key] = io.digest(data)
    _require(io.digest(io.canonical([scope, proofs])) == approval.pin, "controlled review pin mismatch")
    return proofs


def _rules_digest():
    pins = {k: io.fingerprint(recipe.ROOT / k) for k in (
        "schema/model_output.schema.json", "docs/architecture/label_sources.json",
        "configs/controlled/pedestal-boxes.json")}
    return io.digest(io.canonical([audit.rule_versions(), pins, views.VIEW_PROFILE,
                                   projection.PROJECTION_TASKS, sorted(projection.TASK_REJECTIONS)]))


def release_policy(captures: Iterable[tuple[Path, Path]], game: Path, wine: Path, *,
                   include: Path | None = None, review: ReleaseReview | None = None) -> index.ReleasePolicy:
    """Install a policy for sealed (plan directory, run directory) pairs.

    Reconcile each complete selection against the current game, environment,
    protocol, original room catalog and template readbacks. All runs must use
    the same environment. ``review=None`` is useful for checking the replay
    and projection paths; it cannot authorize publication. No bundled export
    or input metadata can register a policy.
    """
    rules = _rules_digest()
    frames, seals = {}, {}
    group_index, loaded = None, set()
    scope = registry = None
    matrix = domains.field_matrix()
    for folder, run in captures:
        plan, locked, config, episodes, selected, visual = audit.verified_inputs(
            folder, run, game, wine, None, tasks=True, include=include)
        _require(plan not in seals and len(frames) + len(episodes) <= recipe.MAX_TRACES,
                 "repeated plan or excessive controlled selection")
        _require(config["schema_version"] == "2.0" and config["view_profile"] == views.VIEW_PROFILE
                 and config["fields"] == {k: v["rule"] for k, v in matrix.items()},
                 "incompatible controlled field matrix")
        domain = ["controlled", io.digest(io.canonical(locked)), "linux-egl-ivg", "1", 854, 480]
        _require(scope is None or domain == scope, "mixed controlled environments")
        if scope is None:
            scope = domain
            registry = _registry(game, locked, visual)
            resources = io.digest(io.canonical([scope, locked["resources"], io.digest(io.canonical(visual))]))
        baselines = set()
        if any(ep["split"] != "targeted" for ep in episodes):
            _require(config["profile"] in ("rooms", *recipe.BALANCED_PROFILES),
                     "diagnostic profile cannot supply training frames")
            inventory = recipe.verify_original_plan(plan, locked, config, episodes, game, visual)
            roles = loaded_room_roles(inventory, episodes, {r["episode_id"] for r in selected})
            _require(len(roles) == len(episodes) and roles.keys() == {ep["episode_id"] for ep in episodes}
                     and set(roles.values()) <= {"baseline", "extra"}
                     and all(ep["split"] in coverage.SPLITS for ep in episodes),
                     "missing original template or targeted episode")
            baselines = {uid for uid, role in roles.items() if role == "baseline"}
            _require(not baselines or config["profile"] in ("rooms", "layouts"),
                     "unexpected original baseline in additional requests")
            groups = normal_group_index(inventory["rooms"])
            _require(group_index is None or group_index == groups, "inconsistent original room structures")
            group_index = groups
            loaded.update((ep["template"]["file"], ep["template"]["index"])
                          for ep in episodes if ep["episode_id"] in baselines)
            del inventory, roles
        frames.update(_selection(plan, episodes, selected, _sealed_rows(run, selected), baselines=baselines))
        seals[plan] = io.digest(runner.selection_bytes(selected))
    _require(frames and rules == _rules_digest(), "empty selection or rules changed during verification")

    def validate_frame(frame):
        _validate_frame(frame, scope, frames)

    def certify(domain, rows):
        _require(io.canonical(domain) == io.canonical(scope), "unregistered controlled domain")
        report = {**_selection_coverage(rows, policy, frames), "selections": seals}
        # The complete regenerated plans and every sealed parent are required.
        # A load proves structure coverage only. It is never a visual E credit.
        _require(group_index is not None, "no original room catalog")
        groups = normal_group_progress(group_index, loaded, loaded)
        quotas = report["quotas"]
        quotas["normal_group_progress"] = groups
        if groups["baseline_loaded"] < groups["addressable"]:
            quotas["gaps"]["rooms.baseline_groups"] = {
                "actual": groups["baseline_loaded"], "minimum": groups["addressable"]}
            quotas["quotas_met"] = False
        _require(rules == _rules_digest() and scope[1] == io.digest(io.canonical(
            recipe.environment(game, wine, include=include))), "rules or environment changed during replay")
        return _review(scope, rules, resources, report, review)

    policy = index.ReleasePolicy(
        rules, registry, projection.PROJECTION_TASKS, projection.project_checked_groups,
        projection.world_box, certify, task_rejections=projection.TASK_REJECTIONS,
        validate_frame=validate_frame, required_frames=frozenset(frames),
        validate_rejections=projection.validate_rejections)
    return policy

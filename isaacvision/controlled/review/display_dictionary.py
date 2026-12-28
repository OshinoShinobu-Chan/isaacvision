"""Build a reproducible, non-training visual dictionary for separated altars.

Only measured, independently editable pairs and triples are supported. Each row
describes a substitution, not an observed appearance in a captured scene.
In particular, the 721 alternatives never increment exposure or sample counts.
"""

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from isaacvision.dataset.index import crop_input_bytes
from isaacvision.dataset.replay import ReplayError, audit_presentations
from isaacvision.dataset.views import frame_norm_box, tight_box, world_crop_index

from .. import io
from ..capture import retention
from ..replay.backend import linux_registry
from ..visual.assets import upload_index
from ..visual.icon_layers import comparison_textures, item_candidates
from ..visual.screen import screen_rule
from ..world import pedestal_geometry, pedestals
from ..world.basic_scene import scene_proof
from ..world.basic_world import world_rules
from . import audit
from .task_batch import SCREEN, task_checks
from .view_checks import WORLD


def _collisions(inputs, shared):
    aliases = defaultdict(list)
    for item, key in sorted(inputs.items()):
        aliases[key].append(item)
    collisions = {key: group for key, group in aliases.items() if len(group) > 1}
    excluded = set(shared).union(*collisions.values())
    return {"distinct": len(aliases), "ambiguous": collisions, "excluded": sorted(excluded)}


def _addresses(replay, keys, count=2):
    """Bind B's left-to-right count to the complete separated display groups."""
    owners = {group.id: group.primitives for group in replay.inventory}
    if type(count) is not int or count not in (2, 3) or len(owners) != len(replay.inventory):
        raise ReplayError("AL-ENU-01", "invalid display count or duplicate inventory group")
    addresses = []
    for i, draw in enumerate((14, 12) if count == 2 else (15, 13, 11)):
        ids = (f"d{draw-1}-t0-n2", f"d{draw-1}-t2-n2", f"d{draw}-t0-n2")
        parts = owners.get(f"entity-{i+2}", ())
        if (tuple(p.id for p in parts) != ids or tuple(p.replacements for p in parts) != ((), (), keys)):
            raise ReplayError("AL-ENU-01", "expected complete separated display inventories")
        addresses.append(ids)
    return addresses


def _resources(visual, icons, keys):
    images, shared = {}, {}
    uploads = upload_index(visual)
    for icon in visual["icons"]:
        if icon["type"] == "trinket":
            continue
        item, name = icon["id"], icon["image"]
        key = f"item-{item}"
        spec = visual["textures"][name]
        sha = spec["upload_sha256"]
        if (type(item) is not int or key not in keys or key in images or spec["upload_size"] != [32, 32]
                or sha != io.digest(icons[key])):
            raise ReplayError("AL-SYS-02", "inconsistent collectible resource")
        images[key] = {"image": name, "png_sha256": spec["sha256"], "upload_sha256": sha}
        paths = uploads[32, 32, sha]
        if len(paths) > 1:
            shared[item] = paths
    if len(images) != len(keys):
        raise ReplayError("AL-SYS-02", "missing collectible resources")
    return images, shared


def _rgb(raw):
    return np.frombuffer(raw, np.uint8).reshape(480, 854, 3)


def _projection(replay, uid, side, parts, box, icons, keys, shared, *, triple):
    """Rebuild masks on the final RGB grid before deriving each candidate's own crop."""
    front = parts[-1]
    no_front = _rgb(replay.without_primitives_rgb(front))
    no_display = _rgb(replay.without_primitives_rgb(*parts))
    subject = f"pedestal-{side}"

    def crop(rect):
        return world_crop_index(uid, subject, "pedestal_item", rect, pedestals.ICON_POLICY)

    fixed = crop(box)
    baseline = crop_input_bytes(replay.model_rgb, fixed, expected=fixed)
    inputs, rows, matches = {}, {}, []
    for key in keys:
        item = int(key[5:])
        trial = replay.candidate_rgb(front, key)
        rgb = _rgb(trial)
        changed = np.any(rgb != no_front, axis=2)
        body = np.any(rgb != no_display, axis=2)
        measured = tight_box(body)
        if (pedestal_geometry.check_projection(side, icons[key], changed, changed, triple=triple) != measured
                or pedestal_geometry.measured_box(side, item, triple=triple) != measured):
            raise ReplayError("AL-RPL-03", "candidate and measured display envelopes disagree")
        # The actual target must be compared with a fixed crop. The separate
        # dictionary entry models a future frame with the candidate's own box.
        if crop_input_bytes(trial, fixed, expected=fixed) == baseline:
            matches.append(item)
        current = crop(measured)
        inputs[item] = io.digest(crop_input_bytes(trial, current, expected=current))
        rows[key] = {"source_px": measured, "input_sha256": inputs[item],
                     "front_mask_sha256": io.digest(changed.tobytes()),
                     "display_mask_sha256": io.digest(body.tobytes())}
    collisions = _collisions(inputs, shared)
    if not matches or set(matches) != {n for n, key in inputs.items() if key == io.digest(baseline)}:
        raise ReplayError("AL-RPL-04", "fixed crop match disagrees with the candidate geometry")
    excluded = sorted(n for n in inputs if pedestal_geometry.expected_box(side, n, triple=triple) is None)
    if collisions["excluded"] != excluded:
        raise ReplayError("AL-EQ-01", "unexpected actual-input aliases or shared uploads")
    return ({"primitive": front, "rows": rows, **collisions},
            {"crop": fixed, "matches": sorted(matches), "input_sha256": io.digest(baseline)})


def _checked_frame(segment, expected, registry, inspect):
    source = segment / "source.json"
    if io.fingerprint(source) != expected["source_sha256"]:
        raise ReplayError("AL-FRM-01", "source changed before dictionary replay")
    check, = audit_presentations(segment, registry, inspect)
    if (check["frame_uid"] != expected["frame_uid"] or check["training_eligible"] is not False
            or io.fingerprint(source) != expected["source_sha256"]):
        raise ReplayError("AL-FRM-01", "source changed during dictionary replay")
    return check


def _versions():
    return audit.rule_versions()


def build_dictionary(recipe: Path, run: Path, game: Path, wine: Path, report: Path, *,
                     number: int, include: Path | None = None) -> dict:
    """Verify a sealed baseline twice and atomically publish only hashes and geometry."""
    if type(number) is not int or number < 0:
        raise ValueError("expected a nonnegative episode number")
    versions = _versions()
    plan, locked, _, rows, selected, visual = audit.verified_inputs(
        recipe, run, game, wine, report, tasks=True, include=include)
    if number >= len(rows) or rows[number]["split"] != "targeted":
        raise ValueError("expected a dedicated calibration episode")
    expected = selected[number]
    segment = run / "segments" / rows[number]["episode_id"]
    icons = comparison_textures(game, visual)
    keys = tuple(sorted(item_candidates(icons)))
    images, shared = _resources(visual, icons, keys)
    registry = linux_registry(game, locked, icons, {})
    prove = scene_proof(game, visual, icons=icons)
    rules = {SCREEN: screen_rule(game, visual), WORLD: world_rules(prove)[WORLD]}
    previous = {}

    def inspect(evidence, replay):
        if (evidence.row["frame_uid"] != expected["frame_uid"]
                or evidence.row["pixels_sha256"] != expected["pixels_sha256"]):
            raise ReplayError("AL-FRM-01", "wrong calibration frame")
        for group in replay.inventory:
            replay.ablate(group.id)
        results = task_checks(evidence, replay, rules, previous)
        for task, result in results.items():
            if result["status"] != "checked":
                raise ReplayError(result["rule"], f"{task}: {result.get('detail', 'blocked')}")
        boxes = results[WORLD]["labels"]["world"]["pedestal_item"]
        sides, original = [], []
        for i, parts in enumerate(_addresses(replay, keys, len(boxes))):
            rect = tight_box(replay.ablate_primitives(*parts)[1])
            if (not rect or boxes[i] != {
                    "box": asdict(frame_norm_box(rect, 854, 480))}):
                raise ReplayError("AL-RPL-03", "display disagrees with the parent detector")
            side, match = _projection(replay, evidence.row["frame_uid"], i, parts, rect, icons, keys,
                                      shared, triple=len(boxes) == 3)
            sides.append(side)
            original.append(match)
        return {"sides": sides, "original": original, "parent_sha256": results[WORLD]["label_sha256"]}

    check = _checked_frame(segment, expected, registry, inspect)
    dictionary = {"resources": images, "shared_uploads": {f"item-{i}": paths for i, paths in shared.items()},
                  "policy": asdict(pedestals.ICON_POLICY),
                  "sides": check["diagnostics"].pop("sides")}
    summary = {"format": "iv-display-dictionary/1", "plan_id": plan, "number": number,
               "passes": 2, "candidates_per_side": len(keys), "certified": False,
               "training_eligible": False, "dictionary_sha256": io.digest(io.canonical(dictionary)),
               "projections": [{k: side[k] for k in ("primitive", "distinct", "ambiguous", "excluded")}
                               for side in dictionary["sides"]]}
    if versions != _versions():
        raise ValueError("attribution rules changed during dictionary replay")
    data = io.canonical({**summary, "versions": versions, "evidence": check,
                         "environment_sha256": io.digest(io.canonical(locked)),
                         "visual_sha256": io.digest(io.canonical(visual)),
                         "source_sha256": expected["source_sha256"], "dictionary": dictionary})
    retention.write_report(run, report, data)
    return summary

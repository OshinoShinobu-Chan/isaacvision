"""Reproduce material, geometry and model-input comparisons on sealed data."""

import os
import tempfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from threading import local

import zstandard as zstd

from isaacvision.dataset import hud_layout
from isaacvision.dataset.condition_gaps import ConditionGaps
from isaacvision.dataset.coverage import DOOR_TRANSITION
from isaacvision.dataset.index import crop_input_bytes, model_input_key
from isaacvision.dataset.observations import FieldObservations
from isaacvision.dataset.replay import ReplayError, audit_presentations
from isaacvision.dataset.views import hud_crop_index, world_crop_index

from .. import PACKAGE, ROOT
from ..capture.retention import report_space
from ..capture.runner import verified_selection
from ..effects.target_inputs import load_uploads
from ..hud.hud_active import slot_rules
from ..hud.hud_boss import boss_rule
from ..hud.hud_health import health_rule
from ..hud.hud_pocket import compare_tile
from ..hud.hud_resources import counter_evidence, icon_evidence, resource_rule
from ..hud.hud_spells import spell_evidence
from ..hud.layers.counter_layers import counter_index
from ..hud.layers.heart_templates import heart_templates, inspect_plain_hearts
from ..hud.layers.hearts import heart_index, inspect_hearts
from ..hud.layers.pocket_layers import inspect_pocket, pocket_index
from ..hud.layers.resource_icons import resource_index
from ..hud.layers.spell_layers import spell_index
from ..hud.passive_grid import passive_masks as _passive_masks
from ..hud.secondary_atlas import load_controls
from ..io import canonical, digest, fingerprint, sync_dir
from ..planning.recipe import environment, load_catalog, load_plan
from ..replay.backend import (
    hud_replacements,
    linux_registry,
    primitive_id,
    replay_stream,
)
from ..replay.materials import material_report
from ..room import dice_edits
from ..room.surface_evidence import geometry as _geometry
from ..room.surface_evidence import surface_evidence
from ..room.tutorial_floor import inspect_tutorial_floor
from ..visual.animation_index import animation_index, inspect_animation
from ..visual.animation_layers import inspect_layers, layer_index
from ..visual.assets import upload_index, visual_inventory
from ..visual.icon_layers import comparison_textures, edit_quads, pickup_edits
from ..visual.references import reference_gaps
from ..visual.screen import inspect_screen, screen_rule
from ..world.basic_scene import scene_proof
from ..world.basic_world import detector_load
from ..world.pedestals import ICON_POLICY
from .diagnostics import (
    FieldAudit,
    dice_comparison,
    effect_masks,
    is_effect,
    joint_effects,
)
from .exposure_stats import ExposureStats
from .realization import inspect_realization
from .task_batch import SCREEN, scene_rules, shared_rules, task_checks
from .task_stats import TaskStats
from .view_checks import check_views, check_world_conditions

_MAX_REPORT = 2_000_000_000
_MAX_REPORT_RAW = 16_000_000_000


def _door_masks(doors, replay, draws):
    # Enforce exclusive ownership even when the same door image was
    # batched across adjacent slots or rendered again in a water pass.
    occupied = set()
    for door in doors["doors"]:
        ids = []
        for draw, first, count in door["ranges"]:
            if (any(type(n) is not int for n in (draw, first, count))
                    or not 0 <= draw < len(draws) or first < 0 or count < 2
                    or first % 2 or count % 2 or first + count > draws[draw]["triangles"]):
                raise ValueError("invalid door layer range")
            ids.extend(primitive_id(draw, n, 2) for n in range(first, first+count, 2))
        if not ids:
            continue
        if len(set(ids)) != len(ids) or occupied.intersection(ids):
            raise ValueError("door layer claimed twice")
        occupied.update(ids)
        door["contribution"] = _geometry(*replay.ablate_primitives(*ids))


def _tile_mask(tile, replay, crop):
    x, y, r, b = crop["roi_px"]
    key = primitive_id(tile["draw"], tile["first"], 2)
    native, mask = replay.ablate_primitives(key)
    tile["contribution"] = _geometry(native, mask)
    tile["in_crop_rgb"] = int(mask[y:b, x:r].sum())


def _heart_masks(hearts, replay, uid):
    crop = hud_crop_index(uid, "health")
    for tile in hearts["tiles"]:
        _tile_mask(tile, replay, crop)


def _pocket_masks(pocket, replay, uid, index=None):
    for tile in pocket["tiles"]:
        crop = hud_crop_index(uid, "pocket", tile["slot"])
        _tile_mask(tile, replay, crop)
        if index is not None:
            try:
                result = compare_tile(tile, replay, uid, index)
            except ReplayError as exc:
                if exc.rule_id not in ("AL-RPL-04", "AL-HUD-03"):
                    raise
                tile["comparison"] = {"status": "unresolved", "reason": exc.detail}
            else:
                key = model_input_key(replay.model_rgb, "A", crop["route"], crop)
                tile["comparison"] = {"status": "matched", "input_sha256": key, **result}


def _inspect(evidence, replay, *, scene, game, digits, uploads, icons, animations, lookup,
             atlas, templates, pockets, counters, resources, spells=None, controls=None):
    from ..hud.layers.digits import inspect_digits
    from ..room.doors import inspect_doors
    from ..room.floor import inspect_floor

    observations = evidence.observation["offline_candidates"]
    trace = replay_stream(evidence)
    draws = evidence.snapshot["draws"]
    floor = inspect_floor(trace, draws, observations)
    doors = inspect_doors(game, trace, draws, observations, uploads)
    materials = material_report(trace, draws, uploads, floor)
    tutorial = inspect_tutorial_floor(game, trace, draws, observations, floor, materials)
    walls, shadows = surface_evidence(trace, draws, observations, uploads, floor, materials, replay)
    numbers = inspect_digits(digits, replay.model_rgb, observations)
    glyphs = counter_evidence(evidence, replay, trace, uploads, numbers, digits, counters)
    resource_icons = icon_evidence(evidence, replay, trace, uploads, resources)
    hearts = inspect_hearts(atlas, trace, draws, uploads)
    plain_hearts = inspect_plain_hearts(templates, hearts, replay.model_rgb)
    screen = inspect_screen(evidence, replay, trace, floor, materials, numbers, hearts, digits=digits)
    _heart_masks(hearts, replay, evidence.row["frame_uid"])
    pocket = inspect_pocket(pockets, trace, draws, uploads)
    _pocket_masks(pocket, replay, evidence.row["frame_uid"], pockets if icons else None)
    hud, grid = hud_replacements(trace, draws, evidence.snapshot["draw_groups"], icons, controls)
    hud = {primitive_id(n, first, 2): layer for (n, first), layer in hud.items()}
    world = pickup_edits(trace, draws, evidence.snapshot["draw_groups"], observations, icons, floor=floor)
    character = evidence.observation["external_values"].get("player_character_id")
    passive = _passive_masks(grid, replay, evidence.row["frame_uid"], character)
    spell_stack = None
    if character == 25 and spells is not None:
        try:
            spell_stack = spell_evidence(evidence, replay, trace, spells)
        except ReplayError as exc:
            if exc.rule_id not in ("AL-HUD-05", "AL-RPL-04"):
                raise
            spell_stack = {"status": "unresolved", "reason": exc.detail, "tiles": []}
    layers = inspect_layers(lookup, trace, draws, evidence.snapshot["draw_groups"], observations, uploads)
    _door_masks(doors, replay, draws)
    del trace
    groups = {}
    entries = {e["source"]: e for name in ("entities", "grid") for e in observations[name]
               if "source" in e}
    owners = {item["source"] for item in evidence.snapshot["draw_groups"] if item["source"]}
    by_id = {g["id"]: g for g in evidence.snapshot["draw_groups"]}
    for group in replay.inventory:
        native, mask = replay.ablate(group.id)
        result = _geometry(native, mask)
        box = result["box_px"]
        draw_ids = sorted({r["draw"] for r in by_id[group.id]["ranges"]})
        result["draws"] = draw_ids
        paths = {name for i in draw_ids for s in materials["draws"][i] for name in s["paths"]}
        source = by_id[group.id]["source"]
        if source is not None:
            entry = entries[source]
            result["animation"] = inspect_animation(animations, entry, paths)
            result["layers"] = layers[group.id]
            if icons and group.primitives[0].replacements == dice_edits.KEYS:
                result["dice_floor_comparison"] = dice_comparison(replay, group, result, (native, mask))
            if is_effect(entry):
                result["effect_masks"] = effect_masks(native, mask)
            if entry.get("type") == 5 and entry.get("variant") in (100, 350):
                result["icon_status"] = "not_isolated" if icons else "not_requested"
        # A shared shadow texture does not establish that an individual
        # projection is a landing warning. Measure each quad independently.
        if paths == {"gfx/shadow.png"}:
            result["shadow_quads"] = {
                p.id: _geometry(*replay.ablate_primitives(p.id)) for p in group.primitives}
        if icons:
            for primitive in group.primitives:
                if not primitive.replacements or not primitive.replacements[0].startswith(("item-", "trinket-")):
                    continue
                layer = hud.get(primitive.id)
                uid = evidence.row["frame_uid"]
                if layer:
                    location = layer["slot"][0]
                    selectors = {}
                    if location == "passive_items":
                        if passive["status"] != "candidate":
                            continue
                        selectors = {"player_character_id": character,
                                     "visible_grid": passive["visible_grid"]}
                    crop = hud_crop_index(uid, *layer["slot"], **selectors)
                    removed = [primitive_id(n, i, 2) for n, i in edit_quads(draws, layer)]
                    native, mask = replay.ablate_primitives(*removed)
                    left, top, right, bottom = crop["roi_px"]
                    if not mask[top:bottom, left:right].any():
                        continue
                    contribution = _geometry(native, mask)
                    targets = layer["draws"]
                elif box and by_id[group.id]["source"] is not None:
                    location = "pickup" if primitive.replacements[0].startswith("trinket-") else "pedestal_item"
                    crop = world_crop_index(uid, group.id, location, box, ICON_POLICY)
                    direct = int(primitive.id.split("-")[0][1:])
                    targets = world[direct]["draws"]
                    contribution = _geometry(*replay.ablate_primitives(
                        *(primitive_id(n, 0, 2) for n in targets)))
                    if not contribution["changed_rgb"]:
                        continue
                else:
                    continue
                matches = replay.matching_candidates(
                    primitive.id, group.id, lambda image, crop=crop: crop_input_bytes(image, crop, expected=crop))
                result.setdefault("icon_tests", []).append({
                    "primitive": primitive.id, "draws": targets, "tested": len(primitive.replacements),
                    "contribution": contribution, "location": location,
                    "input_sha256": model_input_key(replay.model_rgb, crop["view"], crop["route"], crop),
                    "matches": matches, "crop": crop,
                })
                result["icon_status"] = "compared"
        groups[group.id] = result
    unmarked = [e["source"] for e in observations["entities"] if e["source"] not in owners]
    grid = [e["index"] for e in observations["grid"] if e.get("source") not in owners]
    untagged = [{"source": key, "animation": inspect_animation(animations, entry, set()),
                 "frame": entry.get("animation_frame")} for key, entry in sorted(entries.items())
                if key not in owners]
    return {"groups": groups, "floor": floor, "tutorial": tutorial, "doors": doors,
            "digits": numbers, "materials": materials,
            "walls": walls, "shadows": shadows, "plain_hearts": plain_hearts,
            "protected_sources": observations.get("protected_sources", []),
            "screen": screen, "counters": glyphs, "resource_icons": resource_icons,
            "hearts": hearts, "pocket": pocket, "passive_grid": passive,
            "spell_stack": spell_stack,
            "spawn": inspect_realization(scene, observations, evidence.snapshot["draw_groups"], groups),
            "joint_effects": joint_effects(groups, replay),
            "unmarked": untagged,
            "entities_without_tagged_triangles": sorted(unmarked), "grid_without_tagged_triangles": sorted(grid),
            "unresolved_groups": sum(k.startswith("unresolved-") for k in groups)}


def _audit_frame(segment, expected, registry, inspect, rules, prove):
    """Run all diagnostics, rule projections and validators in each fresh restore."""
    previous = {}

    def measure(evidence, replay):
        if (evidence.row["frame_uid"] != expected["frame_uid"]
                or evidence.row["pixels_sha256"] != expected["pixels_sha256"]):
            raise ValueError("task frame or pixels changed during audit")
        diagnostics = inspect(evidence, replay)
        if rules:
            if set(diagnostics["groups"]) != {g.id for g in replay.inventory}:
                raise ValueError("incomplete group attribution before task checks")
            def record_player(facts):
                diagnostics["player_pose"] = facts

            local = {**rules, **shared_rules(prove, evidence, replay, player_report=record_player)}
            diagnostics["tasks"] = task_checks(evidence, replay, local, previous)
            diagnostics["views"] = check_views(evidence.row["frame_uid"], replay.model_rgb,
                                               diagnostics["tasks"])
        return diagnostics

    check, = audit_presentations(segment, registry, measure)
    if rules:
        check["tasks"] = check["diagnostics"].pop("tasks")
        check["views"] = check["diagnostics"].pop("views")
        # This is the common transcript of *all* checks for this presentation.
        for result in check["tasks"].values():
            if result["status"] == "checked":
                result["replay_sha256"] = check["replay_sha256"]
        world = check["tasks"]["TG-B-WORLD"]
        if world["status"] == "checked":
            check["world_load"] = detector_load(world["labels"])
    return check


def _write_report(path, checks, metadata, *, available=None):
    """Bound memory to a single frame. Never publish a partial audit.

    Reports ending in ``.json.zst`` stream into one checksummed Zstandard
    frame under separate raw-input and compressed-output limits.
    """
    counts, materials = Counter(), Counter()
    animations, layers, spawns = Counter(), Counter(), Counter()
    fields = FieldAudit()
    tasks = tuple(metadata["summary"].get("task_groups", ()))
    task_counts = TaskStats(tasks) if tasks else None
    observations = FieldObservations() if tasks else None
    gaps = ConditionGaps() if tasks else None
    load_bins = [0] * 7
    door_transitions = dict.fromkeys(("train", "validation", "test", "targeted"), 0)
    references = Counter()
    inputs = {view: set() for view in ("B", "E", "A")}
    limit = _MAX_REPORT if available is None else min(_MAX_REPORT, available)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".audit-") as out:
        encoder = (zstd.ZstdCompressor(write_checksum=True).compressobj()
                   if path.name.endswith(".json.zst") else None)
        raw_size = 0

        def emit(chunk):
            if chunk and (out.tell() + len(chunk) > limit or out.write(chunk) != len(chunk)):
                raise OSError("audit exceeds report limit or short write")

        def put(raw):
            nonlocal raw_size
            raw_size += len(raw)
            if encoder is not None and raw_size > _MAX_REPORT_RAW:
                raise OSError("audit exceeds report limit or short write")
            emit(encoder.compress(raw) if encoder is not None else raw)

        put(b'{"checks":[')
        for check in checks:
            diag = check["diagnostics"]
            if counts["frames"]:
                put(b",")
            put(canonical(check))
            counts["frames"] += 1
            counts["icon_tests"] += sum(len(g.get("icon_tests", ())) for g in diag["groups"].values())
            counts["icon_comparisons_per_pass"] += sum(
                t["tested"] for g in diag["groups"].values() for t in g.get("icon_tests", ()))
            counts["matched_floors"] += int(diag["floor"]["status"] == "matched")
            counts["tutorial_floor_candidates"] += int(diag["tutorial"]["status"] == "candidate")
            counts["wall_frames"] += int(diag["walls"]["status"] == "candidate")
            counts["visible_wall_strips"] += len(diag["walls"]["walls"])
            counts["persistent_shadow_frames"] += int(diag["shadows"]["status"] == "candidate")
            counts["persistent_shadow_quads"] += len(diag["shadows"]["shadows"])
            counts["protected_sources"] += len(diag["protected_sources"])
            counts["plain_heart_frames"] += int(diag["plain_hearts"]["status"] == "candidate")
            counts["plain_heart_slots"] += len(diag["plain_hearts"]["slots"])
            counts["water_transfers"] += int(bool(diag["floor"].get("water_transfer")))
            counts["matched_door_frames"] += int(diag["doors"]["status"] == "matched")
            counts["offscreen_doors"] += sum(
                d["status"] == "outside_viewport" for d in diag["doors"]["doors"])
            counts["visible_door_groups"] += sum(
                bool(d.get("contribution", {}).get("changed_rgb")) for d in diag["doors"]["doors"])
            counts["untagged_groups"] += diag["unresolved_groups"]
            counts["untagged_entities"] += len(diag["entities_without_tagged_triangles"])
            counts["untagged_grid"] += len(diag["grid_without_tagged_triangles"])
            animations.update(g["animation"]["reason"] for g in diag["groups"].values() if "animation" in g)
            layers.update(g["layers"]["reason"] for g in diag["groups"].values() if "layers" in g)
            counts["joint_effect_edits"] += int(diag["joint_effects"] is not None)
            counts["heart_atlas_frames"] += int(diag["hearts"]["status"] == "candidate")
            counts["heart_tiles_in_crop"] += sum(t["in_crop_rgb"] > 0 for t in diag["hearts"]["tiles"])
            counts["pocket_atlas_frames"] += int(diag["pocket"]["status"] == "candidate")
            counts["pocket_tiles_in_crop"] += sum(t["in_crop_rgb"] > 0 for t in diag["pocket"]["tiles"])
            counts["pocket_comparisons_per_pass"] += sum(
                t.get("comparison", {}).get("tested", 0) for t in diag["pocket"]["tiles"])
            if diag.get("spell_stack") is not None:
                counts["spell_comparisons_per_pass"] += sum(
                    t.get("tested", 0) for t in diag["spell_stack"]["tiles"])
            counts["icon_collisions_on_input"] += sum(
                len(t["matches"]) > 1 for g in diag["groups"].values() for t in g.get("icon_tests", ()))
            spawns.update(diag["spawn"]["counts"])
            counts["effect_source_components"] += sum(
                len(g.get("effect_masks", {}).get("model", ())) for g in diag["groups"].values())
            counts["matched_digits"] += sum(v["status"] == "matched" for v in diag["digits"].values())
            counts["digit_conflicts"] += sum(v["status"] == "conflict" for v in diag["digits"].values())
            counts["screen_candidates"] += int(diag["screen"]["status"] == "candidate")
            counts["nonplayable_candidates"] += int(diag["screen"].get("playable") is False)
            counts["counter_frames"] += int(diag["counters"]["status"] == "candidate")
            counts["bound_counter_frames"] += int(diag["counters"]["direct_bound"])
            counts["visible_glyphs"] += sum(len(r["glyphs"]) for r in diag["counters"]["rows"])
            counts["resource_icon_frames"] += int(diag["resource_icons"]["status"] == "candidate")
            counts["resource_comparisons_per_pass"] += sum(
                t.get("tested", 0) for t in diag["resource_icons"]["tiles"])
            if task_counts is not None:
                task_counts.add(check.get("tasks"))
                observations.add(check["tasks"])
                split = check["split"]
                if split not in ("train", "validation", "test", "targeted"):
                    raise ValueError("invalid controlled split")
                gaps.add(check["tasks"], split="val" if split == "validation" else split)
                views = check["views"]
                if (views["training_eligible"] is not False or check["training_eligible"] is not False
                        or any(task.get("replay_sha256") != check["replay_sha256"]
                               for task in check["tasks"].values() if task["status"] == "checked")):
                    raise ValueError("unexpected training authority or task transcript")
                counts["three_view_frames"] += int(views["three_views"])
                if DOOR_TRANSITION in check_world_conditions(check["tasks"], views):
                    door_transitions[split] += 1
                for entry in views["entries"]:
                    view = entry["view"]
                    references[view] += 1
                    if view == "D":
                        inputs.setdefault(view, set())
                    inputs[view].add(bytes.fromhex(entry["input"]))
                world = check["tasks"].get("TG-B-WORLD", {})
                if world.get("status") == "checked":
                    load = detector_load(world["labels"])
                    if canonical(load) != canonical(check.get("world_load")):
                        raise ValueError("inconsistent world load")
                    load_bins[load["bin"]] += 1
                elif "world_load" in check:
                    raise ValueError("world load without checked B supervision")
            elif "tasks" in check:
                raise ValueError("unregistered task check")
            materials.update(diag["materials"]["counts"])
            fields.add(diag)
        if not counts["frames"]:
            raise ValueError("empty attribution audit")
        summary = {**metadata["summary"], **counts, "material_inputs": dict(materials),
                   "tagged_animations": dict(animations), "current_layers": dict(layers),
                   "spawn_requests": dict(spawns)}
        details = dict(metadata["details"])
        if task_counts is not None:
            summary["task_results"] = task_counts.summary()
            summary["checked_world_bins"] = load_bins
            # Like the spell comparison count, include this diagnostic only
            # when there were observations.
            if any(door_transitions.values()):
                summary["checked_door_transition"] = door_transitions
            summary["view_inputs"] = {k: {"references": references[k], "distinct": len(v)}
                                      for k, v in inputs.items()}
            details["field_observations"] = observations.summary()
            details["condition_gaps"] = gaps.summary()
            summary["observed_paths"] = details["field_observations"]["observed_paths"]
        put(b'],"summary_version":8,')
        put(canonical({**summary, **details, "qualification": fields.summary()})[1:])
        if encoder is not None:
            emit(encoder.flush())
        out.flush()
        os.fsync(out.fileno())
        os.link(out.name, path)
        sync_dir(path.parent)
    return summary


def verified_inputs(recipe, run, game, wine, report, *, tasks, include):
    """Reconcile sealed selection, plan, live environment and task resources."""
    if report is not None and (report.exists() or report.is_symlink() or any(
            report.resolve().is_relative_to(root.resolve()) for root in (recipe, run, game))):
        raise ValueError("choose a new report path outside the capture")
    verified, selected = verified_selection(run, recipe)
    if verified["missing"]:
        raise ValueError("audit needs a sealed run")
    plan_id, locked, policy, rows = load_plan(recipe)
    if plan_id != verified["plan_id"]:
        raise ValueError("recipe changed during audit")
    current = environment(game, wine, mapped=policy["profile"] == "mapped", include=include)
    # Diagnostics can compare previous recorder revisions with a newer reader.
    # Game assets, shader whitelist, native configuration and renderer must agree.
    for key in ("game", "resources", "shaders", "gpu", "options", "render_pipeline"):
        if current[key] != locked[key]:
            raise ValueError(f"cannot audit a different {key}")
    visual = visual_inventory(game)
    if tasks:
        pins = {"label_sources_sha256": "docs/architecture/label_sources.json",
                "schema_sha256": "schema/model_output.schema.json"}
        if (current != locked or policy["format"] != "iv-plan/2"
                or policy.get("layout_sha256") != hud_layout.fingerprint()
                or any(policy.get(k) != fingerprint(ROOT / p) for k, p in pins.items())):
            raise ValueError("task checks require the current capture and protocol fingerprints")
        if canonical(load_catalog(recipe, plan_id).get("visual")) != canonical(visual):
            raise ValueError("visual inventory differs from locked catalog")
    return plan_id, locked, policy, rows, selected, visual


def _ordered(work, items, workers):
    """Bound both in-flight restores and results waiting for earlier frames."""
    if workers == 1:
        yield from map(work, items)
        return
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for item in items:
                pending.append(pool.submit(work, item))
                if len(pending) == 2 * workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def audit_run(recipe: Path, run: Path, game: Path, wine: Path, report: Path,
              *, substitutions: bool = False, tasks: bool = False, include: Path | None = None,
              workers: int = 1) -> dict:
    """Run two independent restores per frame and publish in sealed order.

    Each worker owns its mutable layer caches. Renderer processes, task
    labelers and proof objects are private to their respective restores.
    Only the calling thread accumulates exposures and writes the report.
    """
    from ..hud.layers.digits import load_digits

    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("expected 1..8 audit workers")
    versions = rule_versions()
    plan_id, locked, policy, rows, selected, visual = verified_inputs(
        recipe, run, game, wine, report, tasks=tasks, include=include)
    icons = comparison_textures(game, visual) if substitutions or tasks else {}
    controls = load_controls(game) if icons else None
    pockets, uploads = pocket_index(game, visual), upload_index(visual)
    spells = (spell_index(game, visual), uploads) if substitutions or tasks else None
    registry = linux_registry(game, locked, icons, {},
                              pockets=(pockets, uploads) if substitutions or tasks else None, spells=spells,
                              controls=controls, targets=load_uploads(game, visual) if tasks else None)
    rules = {}
    if tasks:
        rules = {SCREEN: screen_rule(game, visual), "TG-2A-HEALTH": health_rule(game, visual),
                 **slot_rules(game, visual, (pockets, uploads), icons, controls=controls),
                 "TG-2E-RESOURCES": resource_rule(game, visual, icon_pool=icons, spells=spells),
                 "TG-2F-BOSS-BAR": boss_rule(game, visual)}
    inspect = partial(_inspect, game=game, uploads=uploads, digits=load_digits(game),
                      icons=icons if substitutions else {}, controls=controls if substitutions else None,
                      animations=animation_index(visual),
                      atlas=heart_index(game, visual), templates=heart_templates(game, visual),
                      pockets=pockets, spells=spells if substitutions else None,
                      counters=counter_index(game, visual), resources=resource_index(game, visual))

    exposures = ExposureStats()
    worker = local()

    def prove(evidence, replay):
        if not hasattr(worker, "prove"):
            worker.prove = scene_proof(game, visual, icons=icons)
        return worker.prove(evidence, replay)

    def measure(pair):
        row, expected = pair
        segment = run / "segments" / row["episode_id"]
        source = segment / "source.json"
        if fingerprint(source) != expected["source_sha256"]:
            raise ValueError("sealed source changed before audit")
        if not hasattr(worker, "lookup"):
            worker.lookup = layer_index(game, visual)
        return _audit_frame(segment, expected, registry,
                            partial(inspect, scene=row["scene"], lookup=worker.lookup), rules, prove)

    def checks(results):
        for row, expected, check in zip(rows, selected, results, strict=True):
            source = run / "segments" / row["episode_id"] / "source.json"
            if (check["frame_uid"] != expected["frame_uid"]
                    or fingerprint(source) != expected["source_sha256"]):
                raise ValueError("frame changed during audit")
            exposures.add(row["scene"], check["diagnostics"])
            if tasks:
                check["split"] = row["split"]
            yield check
        details["exposure_stats"] = exposures.summary()
        if versions != rule_versions():
            raise ValueError("attribution rules changed during audit")

    summary = {"format": "iv-attribution/1", "plan_id": plan_id,
               "passes": 2, "icon_pool": dict(Counter(k.split("-")[0] for k in icons)),
               "task_groups": [*rules, *scene_rules(prove)] if tasks else [],
               "fields_pending": len(policy["fields"]), "training_eligible": False}
    details = {"versions": versions, "visual_sha256": digest(canonical(visual)),
               "icon_collisions": visual["icon_collisions"], "missing": visual["missing"],
               "invalid": visual["invalid"], "reference_gaps": reference_gaps(visual)}
    jobs = zip(rows, selected, strict=True)
    with report_space(run, report) as available, closing(_ordered(measure, jobs, workers)) as results:
        return _write_report(report, checks(results), {"summary": summary, "details": details},
                             available=available)


def rule_versions():
    """Pin the installed attribution and model-input implementations."""
    # Pin each implementation by its package-relative path. Adding another
    # rule or moving it between packages must change the reviewed policy.
    versions = {
        path.relative_to(PACKAGE).as_posix(): fingerprint(path)
        for path in sorted(PACKAGE.rglob("*.py"))
    }
    for name in ("bomb-geometry.jsonl", "bomb-absence.jsonl", "bomb-floor.jsonl",
                 "door-geometry.jsonl", "door-shot-geometry.jsonl", "effect-shot-geometry.jsonl",
                 "pure-shot-geometry.jsonl", "pedestal-boxes.json",
                 "tinted-screen.jsonl", "background-screen.jsonl",
                 "dice-screen.jsonl", "backdrop-screen.jsonl", "world-screen.jsonl", "scroll-screen.jsonl"):
        versions[name] = fingerprint(ROOT / "configs/controlled" / name)
    for path in sorted((ROOT / "isaacvision/dataset").glob("*.py")):
        versions[f"dataset/{path.name}"] = fingerprint(path)
    versions[hud_layout.LAYOUT_FILE] = hud_layout.fingerprint()
    for name in ("contracts/world", "contracts/geometry", "contracts/tasks", "capture/lossless",
                 "capture/aspect", "capture/trace", "capture/archive"):
        versions[name] = fingerprint(ROOT / f"isaacvision/{name}.py")
    return versions

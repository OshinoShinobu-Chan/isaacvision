"""Count observable field evidence separately from protocol acceptance."""

from collections import Counter

import numpy as np

from isaacvision.dataset.domains import pending_report
from isaacvision.dataset.index import model_input_key
from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import creep_components

from ..io import digest
from ..planning.creep_scenes import CREEP_EFFECTS
from ..replay.validation import effect_mask
from ..room import dice_edits


def dice_comparison(replay, group, attribution, masks):
    """Measure the numbered floor appearance on E without assigning gameplay semantics."""
    ids = [p.id for p in group.primitives]
    if (len(ids) not in (3, 4, 6, 7, 8)
            or ids != [f"d{dice_edits.DRAW}-t{2*i}-n2" for i in range(len(ids))]
            or group.primitives[0].replacements != dice_edits.KEYS
            or any(p.source_id != group.id for p in group.primitives)
            or any(p.replacements for p in group.primitives[1:])):
        raise ReplayError("AL-RPL-04", "incomplete dice floor comparison")
    group_mask = effect_mask(masks, "dice floor source")
    joint = effect_mask(replay.ablate_primitives(*ids), "dice floor layers")
    without = replay.without_primitives_rgb(*ids)
    shape = (480, 854, 3)
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(shape)
    bare = np.frombuffer(without, np.uint8).reshape(shape)
    if not np.array_equal(group_mask, joint) or not np.array_equal(joint, np.any(rgb != bare, axis=2)):
        raise ReplayError("AL-RPL-02", "inconsistent dice floor ablation")
    layers = []
    for key in ids:
        mask = effect_mask(replay.ablate_primitives(key), "dice floor layer")
        layers.append({"primitive": key, "changed_rgb": int(mask.sum()),
                       "mask_sha256": digest(mask.tobytes()), "rgb_sha256": digest(rgb[mask].tobytes())})
    matches = replay.matching_candidates(ids[0], "dice-floor", lambda image: image)
    animation = attribution["animation"]
    resolved = (len(matches) == 1 and animation["status"] == "candidate"
                and animation["sprite"] == "gfx/1000.076_dice floor.anm2"
                and animation["alternative_count"] == 0 and attribution["layers"]["status"] == "candidate"
                and all(item["changed_rgb"] for item in layers) and joint.any())
    return {"status": "candidate" if resolved else "unresolved",
            "tested": len(dice_edits.KEYS), "matches": matches, "layers": layers,
            "input_sha256": model_input_key(replay.model_rgb, "E", "room"),
            "without_sha256": digest(without)}


def is_effect(entry):
    """Select schema-cited sources for diagnostic edits only."""
    return entry.get("type") == 1000 and entry.get("variant") in CREEP_EFFECTS


def effect_masks(native, model):
    """Measure an edit on each grid without inferring any colour or identity."""
    def components(mask):
        height, width = mask.shape
        result = creep_components({None: mask}, width, height)
        for part in result:
            del part["kind"]
        return result

    return {"native": components(native), "model": components(model)}


def joint_effects(groups, replay):
    """Compare a joint edit with individual edits, including fully hidden layers.

    The joint geometry may contain several colours. It cannot be imported
    as one protocol instance or establish absence from a zero contribution.
    """
    ids = sorted(k for k, g in groups.items() if "effect_masks" in g)
    if len(ids) < 2:
        return None
    native, model = replay.ablate(*ids)
    return {"groups": ids, "changed_rgb": int(model.sum()),
            "masks": effect_masks(native, model)}


def _probes(diagnostics):
    """Map concrete candidate measurements to unexpanded field paths."""
    result = {}

    def geometry(path, status):
        for suffix in ("x_min", "x_max", "y_min", "y_max"):
            result[f"{path}.{suffix}"] = status

    floor = diagnostics["floor"]
    status = floor["status"]
    geometry("room.floor_box", status)
    for axis in "xy":
        result["room.floor_outline[]." + axis] = status
    doors = diagnostics["doors"]
    if doors["status"] != "matched":
        geometry("room.doors[].box", "unresolved")
    elif any(d.get("contribution", {}).get("box") for d in doors["doors"]):
        geometry("room.doors[].box", "matched")
    for key, item in diagnostics["digits"].items():
        result["hud.resources." + key] = item["status"]
    result["screen.playable"] = diagnostics["screen"]["status"]
    icons = diagnostics["resource_icons"]
    if icons["status"] == "candidate":
        for field, value in icons["values"].items():
            if value is not None:
                result["hud.resources." + field] = "single_crop_match"
            elif field == "golden_bomb" and icons["values"]["giga_bomb"] is True:
                result["hud.resources." + field] = "covered_by_giga"
            else:
                result["hud.resources." + field] = "not_applicable"
    pocket = diagnostics["pocket"]
    if pocket["status"] == "candidate" and pocket["tiles"]:
        tiles = pocket["tiles"]
        status = ("atlas_contribution" if all(t["in_crop_rgb"] for t in tiles)
                  else "incomplete_contribution")
        if len({t["slot"] for t in tiles}) != len(tiles):
            status = "ambiguous_slot"
        for key in ("slot", "present"):
            result["hud.pocket.slots[]." + key] = status
    passive = diagnostics.get("passive_grid", {})
    if passive.get("status") == "candidate":
        for key in ("slot", "present"):
            result["hud.passive_items.slots[]." + key] = "grid_contribution"
        if passive.get("selection") is not None:
            result["hud.passive_items.slots[].selected"] = "marker_contribution"
    spells = diagnostics.get("spell_stack")
    if spells and spells["status"] == "candidate":
        prefix = "hud.resources.character_specific.poop_spell_slots[]."
        result[prefix + "slot"] = "atlas_contribution"
        result[prefix + "spell"] = "single_crop_match"
        result[prefix + "active"] = "measured_tint"
        result[prefix + "selected"] = "marker_contribution"
    hearts = diagnostics["hearts"]
    if hearts["status"] == "candidate":
        status = ("atlas_contribution" if all(t["in_crop_rgb"] for t in hearts["tiles"])
                  else "incomplete_contribution")
        result["hud.health.visible"] = status
        if all(t["animations"] != ["CurseHeart"] for t in hearts["tiles"]):
            result["hud.health.hearts[].type"] = status
            result["hud.health.hearts[].fill"] = status
    for group in diagnostics["groups"].values():
        dice = group.get("dice_floor_comparison")
        if dice is not None:
            geometry("room.functional_decorations[].box", "per_source_only")
            result["room.functional_decorations[].dice_pips"] = (
                "single_pattern_match" if dice["status"] == "candidate" else "unresolved")
        if group.get("effect_masks", {}).get("model"):
            geometry("combat_effects.creeps[].box", "per_source_only")
            for suffix in ("width", "height", "counts"):
                result["combat_effects.creeps[].mask." + suffix] = "per_source_only"
        for icon in group.get("icon_tests", ()):
            path = {
                "active_items_top_left": "hud.active_items[].item_id",
                "passive_items": "hud.passive_items.slots[].collectible_id",
                "pocket": "hud.pocket.slots[].item_id",
                "held_trinkets": "hud.held_items.trinkets[].trinket_id",
                "pedestal_item": "scene_objects.pedestal_items[].item_id",
                "pickup": "scene_objects.pickups[].trinket.trinket_id",
            }[icon["location"]]
            # Multiple instances count once per field and frame. A collision on
            # any instance must stay visible, regardless of traversal order.
            if not icon["matches"]:
                result[path] = "no_match"
            elif len(icon["matches"]) > 1 and result.get(path) != "no_match":
                result[path] = "collision"
            else:
                result.setdefault(path, "single_crop_match")
    return result


class FieldAudit:
    """Summarize observed field evidence without granting training eligibility.

    Notes:
        One accumulator belongs to a single audit. Its summary is updated in
        place; callers must finish adding frames before publishing it.

    Attributes:
        report (dict): Pending qualification report keyed by protocol field.
        counts (dict[str, Counter]): Nonnegative outcome counts for each field.
        frames (int): Number of frames added to this audit, initially zero.
    """

    def __init__(self):
        self.report = pending_report()
        self.counts = {path: Counter() for path in self.report["fields"]}
        self.frames = 0

    def add(self, diagnostics):
        outcomes = _probes(diagnostics)
        self.frames += 1
        for path, outcome in outcomes.items():
            self.counts[path][outcome] += 1

    def summary(self):
        for path, data in self.report["fields"].items():
            counts = self.counts[path]
            data.update(observations=dict(counts), not_measured=self.frames - counts.total(),
                        rejected_frames=self.frames, rejection_rule="AL-CER-01")
        return self.report

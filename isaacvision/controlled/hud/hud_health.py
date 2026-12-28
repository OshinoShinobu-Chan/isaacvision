"""Check measured single-row and visually hidden character-0 health layouts."""

from pathlib import Path

import numpy as np

from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule
from isaacvision.dataset.views import hud_crop_index, restore_crop

from ..io import canonical, digest
from ..replay.backend import primitive_id, replay_stream
from ..replay.draw_templates import draw_signatures
from ..replay.materials import material_report
from ..room.floor import inspect_floor
from ..visual import screen, screen_calibration
from ..visual.assets import upload_index
from ..visual.screen import (
    check_geometry,
    check_layout,
    trinket_background,
    trinket_stack,
)
from .charge_bars import primary_stack
from .hud_composite import verify_stack
from .layers.heart_templates import heart_templates, inspect_plain_hearts
from .layers.hearts import heart_index, inspect_hearts

_HEART = "AL-HUD-01"
_OVERLAY = "AL-HUD-07"
_LIVES = "AL-HUD-08"


def _slots(evidence, replay, templates, hearts, draw, *, before_bar=None):
    visual = inspect_plain_hearts(
        templates, hearts, replay.model_rgb if before_bar is None else before_bar)
    if visual["status"] != "candidate":
        raise ReplayError(_HEART, visual["reason"])
    slots = visual["slots"]
    if (not 1 <= len(slots) <= 6 or any(s["draw"] != draw for s in slots)
            or {s["first"] for s in slots} != set(range(0, 2 * len(slots), 2))
            or evidence.snapshot["draws"][draw]["triangles"] != 2 * len(slots)):
        raise ReplayError(_HEART, "incomplete heart draw inventory")
    # CurseHeart occupies a different 32x32 rectangle. The ordinary, visible
    # 16x16 slot comparison includes the overlay tiles as additional controls.
    choices = {f"heart-{name}" for name, record in templates["animations"].items()
               if record["size"] == [16, 16]}
    inventory = {p.id: set(p.replacements) for group in replay.inventory for p in group.primitives}
    crop = hud_crop_index(evidence.row["frame_uid"], "health")
    left, top, right, bottom = crop["roi_px"]
    values = []
    for slot in slots:
        key = primitive_id(draw, slot["first"], 2)
        if (len(choices) != 23 or inventory.get(key) != choices
                or slot["animation"] != "RedHeartFull" or slot["slot"] != len(values)):
            raise ReplayError(_HEART, "unsupported heart tile or incomplete comparison set")
        x, y, r, b = slot["box_px"]
        _, mask = replay.ablate_primitives(key)
        if (not left <= x < r <= right or not top <= y < b <= bottom
                or not mask.any() or mask[y:b, x:r].sum() != mask.sum()):
            raise ReplayError(_HEART, "absent or displaced health crop contribution")
        matches = replay.matching_candidates(
            key, "health", lambda rgb: restore_crop(rgb, crop, expected=crop))
        if matches != ("heart-RedHeartFull",):
            raise ReplayError(_HEART, "ambiguous or conflicting visible heart")
        values.append({"type": "red", "fill": "full"})
    return values


def _labels(values):
    # In a closed single-row stack no x%d%s font draw follows the hearts
    # (008fb8d0:605-651). The protocol defines this confirmed absence as 0.
    # A displayed number would require a separate glyph-by-glyph proof.
    health = {"visible": True, "hearts": values, "eternal_heart": False, "gold_heart": False,
              "extra_lives": 0, "secondary": None}
    leaves = {"/hud/health/" + key: LeafConclusion("VALUE", _OVERLAY)
              for key in ("visible", "gold_heart", "eternal_heart")}
    leaves["/hud/health/extra_lives"] = LeafConclusion("VALUE", _LIVES)
    leaves["/hud/health/secondary"] = LeafConclusion("NA", _HEART, "single_health_bar")
    for i in range(len(values)):
        for key in ("type", "fill"):
            leaves[f"/hud/health/hearts/{i}/{key}"] = LeafConclusion("VALUE", _HEART)
    return TaskLabels({"hud": {"health": health}}, leaves)


def _hidden():
    rules = {"hearts": _HEART, "eternal_heart": _OVERLAY, "gold_heart": _OVERLAY,
             "extra_lives": _LIVES, "secondary": _HEART}
    leaves = {"/hud/health/" + key: LeafConclusion("NA", rule, "hidden_health_bar")
              for key, rule in rules.items()}
    leaves["/hud/health/visible"] = LeafConclusion("VALUE", _OVERLAY)
    return TaskLabels({"hud": {"health": {"visible": False, **dict.fromkeys(rules)}}}, leaves)


def _stack_rgb(replay, stack, hearts):
    """Prove the full image and every single ablation against the joint background."""
    return verify_stack(replay, stack, _OVERLAY, prefix=hearts)


def _layered(evidence, replay, templates, hearts, trace, draw, *, map_icon=False):
    """Verify the later BarEmpty shadow even when it darkens an opaque heart."""
    tiles = hearts["tiles"]
    draws = evidence.snapshot["draws"]
    if (hearts["status"] != "candidate" or len(tiles) not in (1, 3)
            or draws[draw]["triangles"] != len(tiles) * 2
            or any(t["draw"] != draw or t["first"] != i*2 for i, t in enumerate(tiles))):
        raise ReplayError(_HEART, "unexpected layered heart inventory")
    # FUN_008fb8d0:147-158 jumps to :666 past both the heart loop and
    # x%d%s counter. Verify the question mark without consulting curse flags.
    hidden = len(tiles) == 1
    if map_icon and (not hidden or draw != len(draws) - 2):
        raise ReplayError(_HEART, "unexpected map-room health layout")
    name = "CurseHeart" if hidden else "RedHeartFull"
    if (any(t["animations"] != [name] for t in tiles)
            or (hidden and tiles[0]["box_px"] != [104, 16, 168, 80])):
        raise ReplayError(_HEART, "unsupported layered heart template")
    face = templates["animations"][name]["premultiplied"].repeat(2, 0).repeat(2, 1)
    heart_stack = [(primitive_id(draw, t["first"], 2), t["box_px"], face) for t in tiles]
    stack = heart_stack if map_icon else heart_stack + primary_stack(trace, draws, draw)
    before_bar = _stack_rgb(replay, stack, len(tiles))
    if not hidden:
        return _labels(_slots(evidence, replay, templates, hearts, draw, before_bar=before_bar))

    key = heart_stack[0][0]
    crop = hud_crop_index(evidence.row["frame_uid"], "health")
    x, y, r, b = crop["roi_px"]
    native, visible = replay.ablate_primitives(key)
    # The transparent margins of this larger tile cross the crop boundary.
    # All visible support, including the distinguishing question mark, must fit.
    if (not np.array_equal(native, visible) or not visible.any()
            or visible[y:b, x:r].sum() != visible.sum()):
        raise ReplayError(_HEART, "missing or displaced hidden-health icon")
    # A same-size UV comparison would be a singleton. Exclude every ordinary
    # 16x16 heart by its actual opaque texels outside the bar and slot 1.
    image = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    alternatives = [record for record in templates["animations"].values() if record["size"] == [16, 16]]
    if len(alternatives) != 23:
        raise ReplayError(_HEART, "incomplete visible heart alternatives")
    for record in alternatives:
        alternative = record["premultiplied"].repeat(2, 0).repeat(2, 1)[:, 4:24]
        opaque = alternative[:, :, 3] == 255
        if (not opaque.any() or np.array_equal(image[32:64, 124:144][opaque], alternative[:, :, :3][opaque])):
            raise ReplayError(_HEART, "ordinary heart not excluded")
    return _hidden()


def _bar_layout(trace, draws):
    if len(draws) == 36:
        try:
            if digest(canonical(draw_signatures(trace, draws))) == screen.ACTIVE_LAYOUT:
                return 27
        except ValueError as exc:
            raise ReplayError(_HEART, "invalid active health presentation") from exc
    mixed = screen.mixed_hud(trace, draws)
    return mixed.heart if mixed else None


def health_rule(game: Path, visual: dict) -> TaskRule:
    """Build the character-0 single-row check. Requires the positive screen gate."""
    templates, atlas = heart_templates(game, visual), heart_index(game, visual)
    uploads = upload_index(visual)

    def label(evidence, replay):
        tables = screen_calibration.load_all()
        doc = evidence.observation
        character = doc["external_values"].get("player_character_id")
        if type(character) is not int or character != 0:
            raise ReplayError(_HEART, "unsupported health layout")
        trace = replay_stream(evidence)
        draws = evidence.snapshot["draws"]
        lives = doc["direct_values"].get("extra_lives")
        if lives is not None and (type(lives) is not int or lives != 0):
            raise ReplayError(_LIVES, "life counter conflicts with the plain HUD")
        draw = _bar_layout(trace, draws)
        if draw is not None:
            hearts = inspect_hearts(atlas, trace, draws, uploads)
            return _layered(evidence, replay, templates, hearts, trace, draw)
        floor = inspect_floor(trace, draws, doc["offline_candidates"])
        # Only the measured HUD suffix is accepted. Its font draws are
        # confined to the three resource rows, with no life counter, second
        # bar or overlay. The optional held trinket is outside this crop.
        materials = material_report(trace, draws, uploads, floor)
        tint = screen.tinted_hud(
            evidence.snapshot, trace, floor, materials, tables=tables)
        background = (None if tint else screen.background_hud(
            evidence.snapshot, trace, floor, materials, tables=tables))
        if tint or background:
            hearts = inspect_hearts(atlas, trace, draws, uploads)
            if background and background.hidden:
                return _layered(evidence, replay, templates, hearts, trace, len(draws) - 2, map_icon=True)
            return _labels(_slots(evidence, replay, templates, hearts, len(draws) - 2))
        if screen.map_room_hud(evidence.snapshot, trace, floor, materials):
            hearts = inspect_hearts(atlas, trace, draws, uploads)
            return _layered(evidence, replay, templates, hearts, trace, 29, map_icon=True)
        if trinket_stack(trace, draws):
            region = hud_crop_index(evidence.row["frame_uid"], "health")["roi_px"]
            grade, _, _ = trinket_background(materials, floor, [region])
        else:
            grade, shadow, player = check_layout(materials, floor, snapshot=evidence.snapshot, trace=trace)
            check_geometry(trace, draws, grade, shadow, player)
        hearts = inspect_hearts(atlas, trace, draws, uploads)
        return _labels(_slots(evidence, replay, templates, hearts, grade + 10))

    def validate(evidence, replay, result):
        expected = label(evidence, replay)
        if canonical(result.labels) != canonical(expected.labels) or result.leaves != expected.leaves:
            raise ReplayError(_HEART, "health labels differ from visible tiles")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: label(e, r), validate)

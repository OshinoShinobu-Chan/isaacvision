"""Plan controlled exposure requests for configured pickup and chest actors.

The requests only state what is submitted to the game. They do not claim that
a configured triple is reachable, visible, correctly labeled in the current
frame, or eligible for training.
"""

from __future__ import annotations

from ..io import canonical, digest
from ..replay.validation import require_type
from .exposures import EXPOSURE_CURSES, EXPOSURE_STAGES

# Exposures implemented by exposures.icon_scenes: collectible pedestal, cards,
# trinket and pill appearances are skipped here rather than requested twice.
_EXPOSURES_VARIANTS = {
    70: "pill appearance handled by exposures.icon_scenes",
    100: "pedestal collectible handled by exposures.icon_scenes",
    300: "card/rune/soul_stone/pocket_item handled by exposures.icon_scenes",
    350: "trinket handled by exposures.icon_scenes",
}
# Beds belong to 7.7 props; they are not 7.3 pickups or 7.4 chests.
_OUT_OF_PROTOCOL = {
    (5, 380, 0): "isaac bed belongs to 7.7 props",
    (5, 380, 10): "mom's bed belongs to 7.7 props",
}
# Decompiled pickup initialization (FUN_006b48b0 / FUN_006b6e70) treats 5.150
# as a random shop-item selector, not a concrete visible identity.
_RANDOM_PLACEHOLDERS = {
    (5, 150, 0): "shop item random selector placeholder",
}
# Explicit static visual identities from docs/schema categories 7.3 and 7.4.
# The actor subtype is retained in the candidate triple; for 5.10.9 the schema
# maps both normally visible and scared hearts to red_heart.
_PICKUPS = {
    (10, 1): ("heart", "red_heart"),
    (10, 2): ("heart", "half_red_heart"),
    (10, 3): ("heart", "soul_heart"),
    (10, 4): ("heart", "eternal_heart"),
    (10, 5): ("heart", "double_heart"),
    (10, 6): ("heart", "black_heart"),
    (10, 7): ("heart", "gold_heart"),
    (10, 8): ("heart", "half_soul_heart"),
    (10, 9): ("heart", "red_heart"),
    (10, 10): ("heart", "blended_heart"),
    (10, 11): ("heart", "bone_heart"),
    (10, 12): ("heart", "rotten_heart"),
    (20, 1): ("coin", "penny"),
    (20, 2): ("coin", "nickel"),
    (20, 3): ("coin", "dime"),
    (20, 4): ("coin", "double_penny"),
    (20, 5): ("coin", "lucky_penny"),
    (20, 6): ("coin", "sticky_nickel"),
    (20, 7): ("coin", "golden_penny"),
    (30, 1): ("key", "key"),
    (30, 2): ("key", "golden_key"),
    (30, 3): ("key", "key_ring"),
    (30, 4): ("key", "charged_key"),
    (40, 1): ("bomb", "bomb"),
    (40, 2): ("bomb", "double_bomb"),
    (40, 3): ("bomb", "troll_bomb"),
    (40, 4): ("bomb", "golden_bomb"),
    (40, 5): ("bomb", "mega_troll_bomb"),
    (40, 6): ("bomb", "golden_troll_bomb"),
    (40, 7): ("bomb", "giga_bomb"),
    (41, 0): ("bomb", "throwable_bomb"),
    (90, 1): ("battery", "lil_battery"),
    (90, 2): ("battery", "micro_battery"),
    (90, 3): ("battery", "mega_battery"),
    (90, 4): ("battery", "golden_battery"),
    (69, 1): ("bag", "grab_bag"),
    (69, 2): ("bag", "black_sack"),
    (42, 0): ("poop", "small_poop"),
    (42, 1): ("poop", "big_poop"),
    (110, 0): ("broken_shovel", None),
    (370, 0): ("trophy", None),
}
_CHESTS = {
    50: "chest",
    51: "bomb_chest",
    52: "spiked_chest",
    53: "eternal_chest",
    54: "mimic_chest",
    55: "old_chest",
    56: "wooden_chest",
    57: "mega_chest",
    58: "haunted_chest",
    60: "locked_chest",
    340: "big_chest",
    360: "red_chest",
    390: "moms_chest",
}


def _spawn_triple(actor):
    # FUN_006b48b0:293-330,682-806. The XML row names the graphics, but
    # subtype zero rerolls many chest variants. Preserve the XML index and
    # submit a concrete initial subtype, checked again by the control mod.
    kind, variant, subtype = actor
    if actor == (5, 110, 0):
        return kind, variant, 550  # FUN_006b48b0:878, FUN_006b6e70:180
    if variant in _CHESTS and variant != 340 and subtype == 0:
        return kind, variant, 2 if variant == 53 else 1
    return actor


# One schema pickup subtype has no visual actor in this build. Its empty
# 5.40.6 animation/4.18.0 transition is reported as a gap, not requested.
_PROTOCOL_WITHOUT_ACTOR = (
    ((5, 40, 6), "pickup", "bomb", "golden_troll_bomb",
     "no configured type-5 visual actor; 5.40.6 is the documented empty-animation transition"),
)
_TICKS = (0, 1, 2, 4, 3, 6, 8, 12, 16, 24, 32, 40, 9, 10, 17, 21)
_CENTER = (300, 240)
_ARRANGEMENTS = ("成对交叉", "成对近邻", "混合交叉", "混合近邻")
_MAX_ACTORS = 65536
_MAX_ANIMATIONS = 65536


def _protocol(variant: int, subtype: int) -> tuple[str, str, str | None] | None:
    if variant in _CHESTS and subtype == 0:
        return "chest", "chest", _CHESTS[variant]
    mapped = _PICKUPS.get((variant, subtype))
    if mapped is None:
        return None
    name, pickup_subtype = mapped
    return "pickup", name, pickup_subtype


def _texture_paths(visual: dict) -> tuple[set[str], set[str]]:
    missing = visual.get("missing", ())
    if not isinstance(missing, (list, tuple)) or any(not isinstance(p, str) for p in missing):
        raise ValueError("invalid missing texture inventory")
    colliding = set()
    for field in ("collisions", "upload_collisions"):
        groups = require_type(visual.get(field, {}), dict, "invalid collision inventory")
        for key, paths in groups.items():
            if (not isinstance(key, str) or not isinstance(paths, (list, tuple))
                    or any(not isinstance(path, str) for path in paths)):
                raise ValueError("invalid collision inventory")
            colliding.update(paths)
    return set(missing), colliding


def _visual_inventory(visual: dict):
    visual = require_type(visual, dict, "invalid visual inventory")
    actors = visual.get("actors")
    animations = visual.get("animations")
    actors = require_type(actors, list, "missing visual configuration")
    animations = require_type(animations, dict, "missing visual configuration")
    if len(actors) > _MAX_ACTORS or len(animations) > _MAX_ANIMATIONS:
        raise ValueError("excessive visual inventory")
    missing, colliding = _texture_paths(visual)

    entries = {}
    for actor in actors:
        if not isinstance(actor, dict) or not {"id", "animation"} <= actor.keys():
            raise ValueError("missing actor configuration")
        ident = actor["id"]
        if (not isinstance(ident, (list, tuple)) or len(ident) != 3
                or any(type(value) is not int for value in ident)):
            raise ValueError("invalid actor triple")
        triple = tuple(ident)
        if triple[0] != 5:
            continue
        if triple in entries:
            raise ValueError("duplicate type-5 actor triple")
        entries[triple] = actor

    candidates, exclusions, gaps = [], [], []
    for triple in sorted(entries):
        kind, variant, subtype = triple
        actor = entries[triple]
        animation = actor.get("animation")
        protocol = _protocol(variant, subtype)
        base = {"triple": list(triple), "variant": variant, "actor_subtype": subtype}
        if protocol is not None:
            category, protocol_kind, protocol_subtype = protocol
            base.update(category=category, kind=protocol_kind, subtype=protocol_subtype)

        if variant in _EXPOSURES_VARIANTS:
            reasons = ["exposures_implemented"]
            if subtype == 0:
                reasons.append("random_placeholder")
            exclusions.append({
                **base, "reason": "exposures_implemented", "reasons": reasons,
                "detail": _EXPOSURES_VARIANTS[variant],
            })
            continue
        if triple in _OUT_OF_PROTOCOL:
            exclusions.append({
                **base, "reason": "out_of_protocol", "reasons": ["out_of_protocol"],
                "detail": _OUT_OF_PROTOCOL[triple],
            })
            continue
        if triple in _RANDOM_PLACEHOLDERS:
            exclusions.append({
                **base, "reason": "random_placeholder", "reasons": ["random_placeholder"],
                "detail": _RANDOM_PLACEHOLDERS[triple],
            })
            continue

        if protocol is None:
            exclusions.append({
                **base, "reason": "out_of_protocol", "reasons": ["out_of_protocol"],
                "detail": "type-5 actor is not a configured 7.3 pickup or 7.4 chest",
            })
            continue

        if not isinstance(animation, str) or not animation or animation not in animations:
            raise ValueError(f"missing animation reference for {kind}.{variant}.{subtype}")
        spec = animations[animation]
        textures = spec.get("textures") if isinstance(spec, dict) else None
        if not isinstance(textures, (list, tuple)) or any(not isinstance(t, str) for t in textures):
            raise ValueError(f"invalid animation textures for {animation}")
        missing_textures = sorted(set(textures) & missing)
        colliding_textures = sorted(set(textures) & colliding)
        # A shared spritesheet need not imply the same current animation,
        # crop or visible appearance. Keep these as explicit test cases.
        if colliding_textures:
            base["colliding_textures"] = colliding_textures
        if missing_textures or not textures:
            exclusions.append({**base, "reason": "missing_texture", "reasons": ["missing_texture"],
                               "missing_textures": missing_textures,
                               "detail": "animation references missing static textures"})
            continue

        candidates.append({**base, "animation": animation, "spawn_triple": list(_spawn_triple(triple))})

    for triple, category, protocol_kind, protocol_subtype, detail in _PROTOCOL_WITHOUT_ACTOR:
        if triple in entries:
            continue
        gaps.append({
            "triple": list(triple), "variant": triple[1], "actor_subtype": triple[2],
            "category": category, "kind": protocol_kind, "subtype": protocol_subtype,
            "reason": "missing_actor_configuration", "detail": detail,
        })
    return candidates, exclusions, gaps


def _seeded_order(values: list[tuple[int, int, int]], seed: int, purpose: str):
    return sorted(values, key=lambda triple: (
        digest(canonical([seed, "pickups", purpose, list(triple)])), triple,
    ))


def _family(triple: tuple[int, int, int]):
    protocol = _protocol(*triple[1:])
    return (protocol[0], protocol[1]) if protocol is not None else triple


def _companion(
    ordered: list[tuple[int, int, int]], primary: tuple[int, int, int],
    seed: int, purpose: str, different_kind: bool,
) -> tuple[int, int, int]:
    family = _family(primary)
    pool = [triple for triple in ordered
            if triple != primary and (not different_kind or _family(triple) != family)]
    if not pool and different_kind:
        pool = [triple for triple in ordered if triple != primary]
    if not pool:
        return primary
    return min(
        pool,
        key=lambda triple: digest(canonical([seed, "pickups", purpose,
                                             list(primary), list(triple)])),
    )


def _spawn(triple: tuple[int, int, int], x: int, y: int,
           velocity: tuple[int, int] | None = None) -> str:
    triple = _spawn_triple(triple)
    command = f"spawn 5.{triple[1]}.{triple[2]} {x} {y}"
    if velocity is not None:
        command += f" {velocity[0]} {velocity[1]}"
    return command


def _request(
    ordered: list[tuple[int, int, int]], index: int, round_no: int, seed: int,
) -> tuple[str, list[str], int, list[str]]:
    primary = ordered[index]
    tick = _TICKS[round_no]
    target = f"5.{primary[1]}.{primary[2]}"
    if round_no < 4:
        phase = "清晰对照"
        stage, curse = "1", 0
        commands = [f"curse {curse}", _spawn(primary, *_CENTER)]
        tags = [phase, f"曝光 {round_no + 1}/16", f"关卡 {stage}", f"诅咒 {curse}",
                f"目标 {target}"]
        return stage, commands, tick, tags
    if round_no < 12:
        phase = "背景与诅咒"
        stage = EXPOSURE_STAGES[(round_no + index) % len(EXPOSURE_STAGES)]
        curse = EXPOSURE_CURSES[(round_no + index) % len(EXPOSURE_CURSES)]
        commands = [f"curse {curse}", _spawn(primary, *_CENTER)]
        tags = [phase, f"曝光 {round_no + 1}/16", f"关卡 {stage}", f"诅咒 {curse}",
                f"目标 {target}"]
        return stage, commands, tick, tags

    phase = "近邻与遮挡"
    stage = EXPOSURE_STAGES[(round_no + index) % len(EXPOSURE_STAGES)]
    curse = EXPOSURE_CURSES[(round_no + index) % len(EXPOSURE_CURSES)]
    arrangement = _ARRANGEMENTS[round_no - 12]
    companion = _companion(ordered, primary, seed, f"companion-{round_no}", round_no >= 14)
    if companion == primary:
        arrangement = "单候选复用回退"
    elif round_no >= 14 and _family(primary) == _family(companion):
        arrangement = "同类回退" + arrangement[2:]
    companion_text = f"5.{companion[1]}.{companion[2]}"
    if round_no == 12:
        commands = [
            f"curse {curse}",
            _spawn(primary, 230, 200, (12, 2)),
            _spawn(companion, 410, 205, (-12, 2)),
        ]
    elif round_no == 13:
        commands = [
            f"curse {curse}",
            _spawn(primary, 300, 240),
            _spawn(companion, 316, 246),
        ]
    elif round_no == 14:
        commands = [
            f"curse {curse}",
            _spawn(primary, 230, 200, (6, 2)),
            _spawn(companion, 410, 205, (-6, 2)),
        ]
    else:
        commands = [
            f"curse {curse}",
            _spawn(primary, 300, 240),
            _spawn(companion, 318, 238),
        ]
    tags = [phase, f"曝光 {round_no + 1}/16", f"关卡 {stage}", f"诅咒 {curse}",
            f"目标 {target}", arrangement, f"同伴 {companion_text}"]
    return stage, commands, tick, tags


def pickup_requests(visual: dict, seed: int) -> tuple[list[tuple[str, list[str], int, list[str]]], dict]:
    """Plan 16 independent requests for every configured pickup/chest identity.

    Args:
        visual: Visual inventory dictionary containing ``actors``,
            ``animations`` and optional missing/collision records. Only
            configured type-5 actors with a concrete docs/schema 7.3 or 7.4
            identity are requested. Pill, card, trinket and pedestal actors
            already covered by ``exposures.icon_scenes`` are skipped.
        seed: Integer seed controlling candidate ordering and companion choice.

    Returns:
        ``(requests, report)``. Each request is ``(stage, commands, tick,
        tags)`` compatible with ``combat_scenes`` and ``game._validate``.
        The report is JSON-compatible and lists confirmed candidate triples,
        gaps without configured visual actors, and every excluded type-5 actor
        with its reason.

    Raises:
        ValueError: If the visual inventory is malformed, a type-5 actor
            triple is duplicate or non-integer, a candidate animation
            reference is absent, or the seed is not an integer.

    Notes:
        This is a request plan only. It makes no reachability, visibility or
        training-eligibility claim. Cross-checked static exclusions are:
        pedestal/card/trinket/pill exposures, 7.7 props, random shop-item
        placeholders and actors whose animation references a missing texture.
        Collisions are reported on candidates. All runs require non-Greed mode.
    """
    if type(seed) is not int:
        raise ValueError("invalid pickup seed")
    candidates, exclusions, gaps = _visual_inventory(visual)
    if not candidates:
        raise ValueError("missing pickup configuration")
    ordered = _seeded_order([tuple(item["triple"]) for item in candidates], seed, "order")
    requests = []
    for index in range(len(ordered)):
        for round_no in range(16):
            requests.append(_request(ordered, index, round_no, seed))
    report = {
        "status": "planned_candidates_only",
        "training_eligible": False,
        "seed": seed,
        "per_identity": 16,
        "identity_count": len(candidates),
        "request_count": len(requests),
        "candidates": [[*item["triple"]] for item in candidates],
        "candidate_details": candidates,
        "identity_order": [list(triple) for triple in ordered],
        "mixed_fallback_requests": 2 * len(ordered) if len(set(map(_family, ordered))) == 1 else 0,
        "primary_reuse_requests": 4 if len(ordered) == 1 else 0,
        "gaps": gaps,
        "exclusions": exclusions,
        "excluded_count": len(exclusions),
        "gap_count": len(gaps),
    }
    return requests, report

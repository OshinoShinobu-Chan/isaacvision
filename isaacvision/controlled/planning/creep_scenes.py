"""Static effect-request plans for schema-cited creep appearance sources.

The plan only submits spellings accepted by ``game._validate``.  Schema
citations and animation paths inventory what can be requested; they do not
certify rendered color, gameplay mechanism, visibility or training value.
"""

from __future__ import annotations

from ..io import canonical, digest
from ..replay.validation import require_type
from .exposures import EXPOSURE_CURSES, EXPOSURE_STAGES

# Explicit Effect ids cited in schema/model_output.schema.json 8.4 kind text.
_SCHEMA_KIND_EFFECTS = (
    ("red", (22, 46, 54)),
    ("green", (23, 53)),
    ("yellow", (24, 32, 78)),
    ("white", (25, 44, 90)),
    ("black", (26, 45, 92)),
    ("brown", (56, 94, 155, 168, 195)),
    ("blue", (37,)),
    ("static", (169,)),
)
_EFFECT_KIND = {
    effect: kind
    for kind, effects in _SCHEMA_KIND_EFFECTS
    for effect in effects
}
CREEP_EFFECTS = tuple(_EFFECT_KIND)
_ROUNDS = 16
_CENTER = (300, 240)
_POSITIONS = (
    (300, 240), (260, 220), (340, 260), (300, 280),
    (260, 240), (340, 240), (300, 220), (300, 260),
)
# Four clear baselines, eight background/curse rotations, four interference rounds.
_TICKS = (0, 1, 2, 4, 1, 2, 3, 6, 8, 12, 16, 24, 4, 8, 12, 20)


def _spawn_effect(effect: int, x: int, y: int) -> str:
    return f"spawn 1000.{effect}.0 {x} {y}"


def _spawn_triple(triple: tuple[int, int, int], x: int, y: int) -> str:
    return f"spawn {triple[0]}.{triple[1]}.{triple[2]} {x} {y}"


def _actors(visual: dict) -> tuple[dict, dict, list, dict, set]:
    visual = require_type(visual, dict, "visual inventory must be a mapping")
    actors = visual.get("actors")
    animations = visual.get("animations")
    actors = require_type(actors, list, "missing visual actors or animations")
    animations = require_type(animations, dict, "missing visual actors or animations")

    by_effect = {}
    observed_subtypes = {}
    uncited = set()
    other_actors = []
    for actor in actors:
        if (not isinstance(actor, dict) or not {"id", "animation"} <= actor.keys()):
            raise ValueError("missing actor configuration")
        ident = actor["id"]
        if (not isinstance(ident, (list, tuple)) or len(ident) != 3
                or any(type(value) is not int for value in ident)):
            raise ValueError("invalid actor triple")
        triple = tuple(ident)
        animation = actor["animation"]
        kind, variant, subtype = triple
        if kind == 1000 and variant in _EFFECT_KIND:
            if subtype == 0:
                if variant in by_effect:
                    raise ValueError(f"duplicate creep effect actor 1000.{variant}.0")
                by_effect[variant] = (triple, animation)
            else:
                observed_subtypes.setdefault(variant, set()).add(subtype)
        elif kind == 1000 and subtype == 0:
            uncited.add(triple)
        elif kind != 1000:
            other_actors.append((triple, animation))
    return by_effect, observed_subtypes, other_actors, animations, uncited


def _occluder(other_actors: list, animations: dict) -> dict | None:
    pool = []
    for triple, animation in other_actors:
        if (triple in ((5, 50, 0), (4, 0, 0), (9, 0, 0))
                and isinstance(animation, str) and animation in animations):
            pool.append((triple, animation))
    if not pool:
        return None
    triple, animation = min(pool, key=lambda item: (item[0][0] != 5, item))
    spawn_triple = (5, 50, 1) if triple == (5, 50, 0) else triple
    return {
        "triple": list(triple),
        "spawn_triple": list(spawn_triple),
        "animation": animation,
        "status": "requested_occluder_candidate_unverified",
    }


def _sources(visual: dict) -> tuple[list[dict], list[dict], dict | None, int]:
    by_effect, observed_subtypes, other_actors, animations, uncited = _actors(visual)
    sources, gaps = [], []
    for effect in sorted(CREEP_EFFECTS):
        kind = _EFFECT_KIND[effect]
        triple = [1000, effect, 0]
        found = by_effect.get(effect)
        if found is None:
            gaps.append({
                "scope": "schema_effect_reference",
                "effect": effect,
                "triple": triple,
                "schema_kind_reference": kind,
                "reason": "missing_actor_subtype_0",
                "ignored_nonzero_subtypes": sorted(observed_subtypes.get(effect, ())),
            })
            continue
        _, animation = found
        if (not isinstance(animation, str) or not animation
                or animation not in animations):
            gaps.append({
                "scope": "schema_effect_reference",
                "effect": effect,
                "triple": triple,
                "schema_kind_reference": kind,
                "reason": "missing_animation_reference",
                "animation": animation if isinstance(animation, str) else None,
            })
            continue
        sources.append({
            "effect": effect,
            "triple": triple,
            "animation": animation,
            "schema_kind_reference": kind,
            "requests": _ROUNDS,
            "status": "requested_effect_only",
        })
        gaps.append({
            "scope": "schema_effect_reference",
            "effect": effect,
            "triple": triple,
            "schema_kind_reference": kind,
            "reason": "unverified_reference",
            "detail": (
                "static effect request only; schema citation and animation path do not "
                "verify rendered color, mechanism, visibility or training eligibility"
            ),
        })
    return sources, gaps, _occluder(other_actors, animations), len(uncited)


def _seeded_order(sources: list[dict], seed: int) -> list[dict]:
    return sorted(
        sources,
        key=lambda item: (
            digest(canonical([seed, "creep", "source-order", item["effect"]])),
            item["effect"],
        ),
    )


def _pick_companion(sources: list[dict], primary: dict, seed: int,
                    purpose: str, predicate) -> dict | None:
    pool = [item for item in sources if predicate(item)]
    if not pool:
        return None
    return min(
        pool,
        key=lambda item: (
            digest(canonical([
                seed, "creep", purpose, primary["effect"], item["effect"],
            ])),
            item["effect"],
        ),
    )


def _round_request(ordered: list[dict], primary: dict, index: int, round_no: int,
                   seed: int, occluder: dict | None,
                   fallbacks: dict[str, int]) -> tuple[str, list[str], int, list[str]]:
    effect = primary["effect"]
    triple = primary["triple"]
    kind = primary["schema_kind_reference"]
    tick = _TICKS[round_no]
    tags = [
        f"Effect {triple[0]}.{triple[1]}.{triple[2]}",
        f"引用类别 {kind}（未核实）",
    ]

    if round_no < 4:
        stage = "1"
        curse = 0
        commands = ["curse 0", _spawn_effect(effect, *_CENTER)]
        tags = ["清晰基准", f"轮次 {round_no+1}/{_ROUNDS}", f"关卡 {stage}",
                f"诅咒 {curse}", *tags]
        return stage, commands, tick, tags

    stage = EXPOSURE_STAGES[(round_no + index) % len(EXPOSURE_STAGES)]
    curse = EXPOSURE_CURSES[(round_no + index) % len(EXPOSURE_CURSES)]

    if round_no < 12:
        x, y = _POSITIONS[(round_no - 4 + index) % len(_POSITIONS)]
        commands = [f"curse {curse}", _spawn_effect(effect, x, y)]
        tags = ["背景与诅咒", f"轮次 {round_no+1}/{_ROUNDS}", f"关卡 {stage}",
                f"诅咒 {curse}", *tags]
        return stage, commands, tick, tags

    if round_no in (12, 13):
        same = _pick_companion(
            ordered, primary, seed, f"same-kind-{round_no}",
            lambda item: (item["effect"] != effect
                          and item["schema_kind_reference"] == kind),
        )
        if same is None:
            same = primary
            fallbacks["same_kind_primary_reuse"] += 1
        x = _CENTER[0] + (16 if round_no == 12 else 64)
        y = _CENTER[1] + (4 if round_no == 12 else 0)
        commands = [
            f"curse {curse}",
            _spawn_effect(effect, *_CENTER),
            _spawn_effect(same["effect"], x, y),
        ]
        phase = "联合消融·重叠" if round_no == 12 else "联合消融·相邻"
        tags = [phase, f"轮次 {round_no+1}/{_ROUNDS}", f"关卡 {stage}",
                f"诅咒 {curse}", *tags, f"同引用同伴 Effect {same['effect']}"]
        return stage, commands, tick, tags

    if round_no == 14:
        mixed = _pick_companion(
            ordered, primary, seed, "mixed-kind",
            lambda item: item["schema_kind_reference"] != kind,
        )
        if mixed is not None:
            phase = "混色干扰·重叠"
            companion_tag = f"异引用同伴 Effect {mixed['effect']}"
        else:
            mixed = _pick_companion(
                ordered, primary, seed, "mixed-kind-other",
                lambda item: item["effect"] != effect,
            )
            if mixed is not None:
                fallbacks["mixed_color_same_kind_fallback"] += 1
                phase = "同引用回退·重叠"
                companion_tag = f"同引用回退同伴 Effect {mixed['effect']}"
            else:
                mixed = primary
                fallbacks["mixed_color_primary_reuse"] += 1
                phase = "单引用回退·重叠"
                companion_tag = f"单引用回退复用 primary Effect {mixed['effect']}"
        commands = [
            f"curse {curse}",
            _spawn_effect(effect, *_CENTER),
            _spawn_effect(mixed["effect"], _CENTER[0] + 14, _CENTER[1] - 6),
        ]
        tags = [phase, f"轮次 {round_no+1}/{_ROUNDS}", f"关卡 {stage}",
                f"诅咒 {curse}", *tags, companion_tag]
        return stage, commands, tick, tags

    if occluder is None:
        same = _pick_companion(
            ordered, primary, seed, "occlusion-fallback",
            lambda item: (item["effect"] != effect
                          and item["schema_kind_reference"] == kind),
        )
        if same is None:
            same = primary
            fallbacks["same_kind_primary_reuse"] += 1
            companion_tag = f"遮挡回退复用 primary Effect {same['effect']}"
        else:
            companion_tag = f"遮挡回退同伴 Effect {same['effect']}"
        commands = [
            f"curse {curse}",
            _spawn_effect(effect, *_CENTER),
            _spawn_effect(same["effect"], _CENTER[0] + 16, _CENTER[1] + 4),
        ]
        tags = ["遮挡对照·缺口", f"轮次 {round_no+1}/{_ROUNDS}", f"关卡 {stage}",
                f"诅咒 {curse}", *tags, companion_tag]
        return stage, commands, tick, tags

    occ = occluder["triple"]
    spawn_occ = occluder["spawn_triple"]
    commands = [
        f"curse {curse}",
        _spawn_effect(effect, *_CENTER),
        _spawn_triple(tuple(spawn_occ), _CENTER[0] - 4, _CENTER[1] - 8),
    ]
    tags = ["遮挡对照", f"轮次 {round_no+1}/{_ROUNDS}", f"关卡 {stage}",
            f"诅咒 {curse}", *tags, f"遮挡候选 {occ[0]}.{occ[1]}.{occ[2]}"]
    return stage, commands, tick, tags


def creep_requests(visual: dict, seed: int) -> tuple[
        list[tuple[str, list[str], int, list[str]]], dict]:
    """Plan 16 static effect requests per configured, schema-cited source.

    Args:
        visual: Visual inventory mapping containing ``actors`` and
            ``animations``. Only kind 1000 actors with subtype 0 whose
            variant is an Effect id explicitly cited by schema 8.4 and whose
            animation path exists in ``animations`` are planned. Other actors
            are ignored except for selecting an unverified subtype-0 occluder
            candidate.
        seed: Integer seed controlling source order and companion selection.

    Returns:
        A pair ``(requests, report)``. Each request is
        ``(stage, commands, tick, tags)`` using only the existing ``curse``
        and ``spawn`` scene controls accepted by ``game._validate``. The
        JSON-compatible report lists candidate effect sources, unresolved
        gaps and counts; it is explicitly not a certification or training
        eligibility claim. An occluder candidate keeps its configured
        ``triple`` in the report and exposes the emitted spawn id as
        ``spawn_triple`` (the configured 5.50.0 candidate is spawned as
        5.50.1 to avoid subtype randomization; other candidates spawn
        unchanged). Rounds 1-4 are clear baselines, rounds 5-12 rotate
        room stage and curse, and rounds 13-16 cover same-kind overlap and
        adjacency (joint ablation), mixed-kind overlap and an occlusion
        candidate/fallback. When a distinct mixed-kind companion or same-kind
        companion is unavailable, the request uses a disclosed fallback and
        the report separates requested rounds from fallback rounds.

    Raises:
        ValueError: If ``visual``/``seed`` is malformed, actor configuration
            is invalid, or a cited subtype-0 source actor is duplicated.

    Notes:
        This function performs static planning only. It does not run the
        game, inspect rendered pixels or claim that a requested Effect spawns
        a creep or has the schema-cited color/mechanism. Missing source actors
        or animation references are recorded as gaps rather than guessed from
        filenames.
    """
    if type(seed) is not int:
        raise ValueError("invalid creep seed")

    sources, gaps, occluder, uncited_effect_actors = _sources(visual)
    ordered = _seeded_order(sources, seed)
    fallbacks = {
        "same_kind_primary_reuse": 0,
        "mixed_color_primary_reuse": 0,
        "mixed_color_same_kind_fallback": 0,
    }
    requests = []
    for index, primary in enumerate(ordered):
        for round_no in range(_ROUNDS):
            requests.append(_round_request(
                ordered, primary, index, round_no, seed, occluder, fallbacks,
            ))

    if occluder is None and sources:
        gaps.append({
            "scope": "scene_control",
            "reason": "occluder_candidate_unavailable",
            "detail": (
                "no supported occlusion candidate with an existing animation; "
                "occlusion rounds use a same-kind companion or primary reuse fallback"
            ),
            "count": len(sources),
        })
    mixed_fallbacks = (
        fallbacks["mixed_color_primary_reuse"]
        + fallbacks["mixed_color_same_kind_fallback"]
    )
    if mixed_fallbacks:
        gaps.append({
            "scope": "scene_control",
            "reason": "mixed_color_companion_unavailable",
            "detail": "source inventory lacked a distinct schema-kind reference companion",
            "count": mixed_fallbacks,
            "primary_reuse_count": fallbacks["mixed_color_primary_reuse"],
            "same_kind_fallback_count": fallbacks["mixed_color_same_kind_fallback"],
        })
    gaps.append({
        "scope": "schema_citation",
        "reason": "additional_effect_sources_unresolved",
        "detail": (
            "schema kind text uses '等'/'etc'; only explicitly cited Effect ids are "
            "planned and other potential sources are unverified"
        ),
    })

    requested = len(sources)
    by_kind = {
        kind: sum(item["schema_kind_reference"] == kind for item in sources)
        for kind, _ in _SCHEMA_KIND_EFFECTS
    }
    report = {
        "format": "iv-creep-requests/1",
        "status": "planned_effect_requests_only",
        "certification": False,
        "diagnostic_only": True,
        "training_eligible": False,
        "seed": seed,
        "rounds_per_source": _ROUNDS,
        "candidate_sources": sorted(sources, key=lambda item: item["effect"]),
        "occluder_candidate": occluder,
        "gaps": gaps,
        "counts": {
            "schema_effect_references": len(CREEP_EFFECTS),
            "requested_sources": requested,
            "missing_actor_sources": sum(
                gap.get("reason") == "missing_actor_subtype_0" for gap in gaps
            ),
            "missing_animation_sources": sum(
                gap.get("reason") == "missing_animation_reference" for gap in gaps
            ),
            "unverified_reference_gaps": sum(
                gap.get("reason") == "unverified_reference" for gap in gaps
            ),
            "gaps": len(gaps),
            "requests": len(requests),
            "clear_baseline_requests": requested * 4,
            "background_curse_requests": requested * 8,
            "joint_ablation_requests": requested * 2,
            "mixed_color_requests": requested - mixed_fallbacks,
            "mixed_color_fallback_requests": mixed_fallbacks,
            "occlusion_control_requests": requested if occluder is not None else 0,
            "occlusion_fallback_requests": requested if occluder is None else 0,
            "same_kind_primary_reuse": fallbacks["same_kind_primary_reuse"],
            "mixed_color_primary_reuse": fallbacks["mixed_color_primary_reuse"],
            "mixed_color_same_kind_fallback": fallbacks["mixed_color_same_kind_fallback"],
            "requested_sources_by_schema_kind_reference": by_kind,
            "uncited_subtype0_effect_actors": uncited_effect_actors,
        },
    }
    return requests, report

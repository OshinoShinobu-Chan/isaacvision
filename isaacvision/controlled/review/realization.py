"""Diagnose spawn-request realization without assigning semantic labels."""

from __future__ import annotations

from ..capture.game import (
    SPAWN,
    check_door_event,
    check_volley,
    parse_controls,
    validate_scene,
)

__all__ = ["REALIZATION_STATUSES", "inspect_realization", "parse_scene"]

REALIZATION_STATUSES = (
    "spawn_readback_conflict",
    "same_seed_ambiguity",
    "entity_changed_or_missing",
    "animation_missing",
    "untagged_primitive",
    "zero_contribution",
    "contributing_candidate",
)
_UINT32 = 2**32 - 1


def _field(entry, key, *, low=0, high=_UINT32):
    value = entry.get(key)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid or missing {key}")
    return value


def parse_scene(scene):
    if type(scene) is not dict:
        raise ValueError("scene must be a mapping")
    validate_scene({"tick": 0, "stage": None, "room": None, "expected": None, **scene})
    triples = [tuple(map(int, match.groups()[:3])) for command in scene["commands"]
               if (match := SPAWN.fullmatch(command))]
    return scene["seed"], scene.get("tick"), triples


def _parse_observations(observations, seed, tick):
    if type(observations) is not dict:
        raise ValueError("observations must be a mapping")
    observed_seed = observations.get("seed")
    if type(observed_seed) is not int or observed_seed != seed:
        raise ValueError("observation seed does not match scene")
    if tick is not None:
        if "tick" not in observations:
            raise ValueError("observation is missing tick")
        observed_tick = observations["tick"]
        if type(observed_tick) is not int or observed_tick != tick:
            raise ValueError("observation tick does not match scene")
    elif "tick" in observations:
        observed_tick = observations["tick"]
        if type(observed_tick) is not int or not 0 <= observed_tick <= 600:
            raise ValueError("invalid observation tick")
    spawned = observations.get("spawned")
    entities = observations.get("entities")
    if type(spawned) is not list:
        raise ValueError("missing or invalid spawned list")
    if type(entities) is not list or len(entities) > 4096:
        raise ValueError("missing or invalid entities list")
    return spawned, entities


def _validate_spawned(spawned, count):
    if len(spawned) != count:
        raise ValueError("spawned count does not match spawn requests")
    records = []
    for item in spawned:
        if type(item) is not dict:
            raise ValueError("spawned entry must be a mapping")
        animation = item.get("animation")
        if animation is not None and type(animation) is not str:
            raise ValueError("invalid spawned animation")
        records.append((
            _field(item, "type"),
            _field(item, "variant"),
            _field(item, "subtype"),
            _field(item, "init_seed"),
        ))
    return records


def _validate_entities(entities):
    sources = set()
    records = []
    for entity in entities:
        if type(entity) is not dict:
            raise ValueError("entity entry must be a mapping")
        source = _field(entity, "source", low=1, high=4096)
        if source in sources:
            raise ValueError("duplicate entity source")
        sources.add(source)
        animation = entity.get("animation")
        if animation is not None and type(animation) is not str:
            raise ValueError("invalid entity animation")
        frame = entity.get("animation_frame")
        if type(frame) is not int or frame < 0:
            animation = None
        records.append({
            "source": source,
            "type": _field(entity, "type"),
            "variant": _field(entity, "variant"),
            "subtype": _field(entity, "subtype"),
            "init_seed": _field(entity, "init_seed"),
            "animation": animation,
        })
    if sources != set(range(1, len(records) + 1)):
        raise ValueError("ambiguous entity source inventory")
    return records


def _validate_groups(draw_groups, groups):
    if type(draw_groups) is not list:
        raise ValueError("draw_groups must be a list")
    if type(groups) is not dict:
        raise ValueError("groups must be a mapping")
    ids = set()
    by_source = {}
    for item in draw_groups:
        if type(item) is not dict or "id" not in item or "source" not in item:
            raise ValueError("incomplete draw group")
        group_id = item["id"]
        if type(group_id) is not str or not group_id or not group_id.isascii() or group_id in ids:
            raise ValueError("invalid or duplicate draw group id")
        ids.add(group_id)
        source = item["source"]
        if source is not None:
            if type(source) is not int or source <= 0:
                raise ValueError("invalid draw group source")
            by_source.setdefault(source, []).append(group_id)
    if set(groups) != ids:
        raise ValueError("group results do not match draw inventory")
    changed = {}
    for group_id in ids:
        entry = groups[group_id]
        if type(entry) is not dict:
            raise ValueError("group result must be a mapping")
        value = entry.get("changed_rgb")
        if type(value) is not int or not 0 <= value <= 854 * 480:
            raise ValueError("invalid or missing changed_rgb")
        changed[group_id] = value
    return by_source, changed


def inspect_realization(
    scene: dict, observations: dict, draw_groups: list[dict], groups: dict
) -> dict:
    """Diagnose which draw groups correspond to each observed spawn request.

    Notes:
        This is diagnostic-only and never certifies semantics, labels or
        training eligibility. Group identifiers, command text, seeds and
        nonzero contributions are not treated as proof of meaning. Structural
        or cross-frame conflicts and incomplete inputs raise ``ValueError``;
        captured per-request mismatches are reported as request statuses.

    Args:
        scene: Scene request mapping containing ``seed``, ``commands`` and
            optionally ``tick``. Spawn commands follow ``game.py`` syntax;
            scene controls are ignored for request indexing.
        observations: Same-frame ``offline_candidates`` mapping containing
            ``seed``, ``spawned``, ``entities`` and, when the scene has a
            tick, ``tick``.
        draw_groups: Same-frame snapshot ``draw_groups`` list. Each item needs
            a unique ASCII ``id`` and a ``source`` of ``None`` or a positive
            integer entity/grid source.
        groups: Same-frame audit diagnostic groups mapping every ``draw_groups``
            id to a mapping with a nonnegative integer ``changed_rgb``.

    Returns:
        A JSON-compatible mapping with ``format``
        (``"iv-spawn-realization/1"``), ``diagnostic_only`` set to ``True``,
        ``training_eligible`` set to ``False``, ``counts`` mapping every status
        name to its request count, and ``requests`` in spawn-command order.
        Each request has ``index`` (zero-based spawn index), ``triple``
        (``[type, variant, subtype]``), ``candidate_group_ids`` and ``status``.
        Statuses are ``spawn_readback_conflict``, ``same_seed_ambiguity``,
        ``entity_changed_or_missing``, ``animation_missing``,
        ``untagged_primitive``, ``zero_contribution`` and
        ``contributing_candidate``.
    """
    seed, tick, triples = parse_scene(scene)
    spawned, entities = _parse_observations(observations, seed, tick)
    controls = parse_controls(scene["commands"])
    check_volley(observations, controls, scene["commands"])
    check_door_event(observations, controls, commands=scene["commands"])
    spawned_records = _validate_spawned(spawned, len(triples))
    entity_records = _validate_entities(entities)
    by_source, changed = _validate_groups(draw_groups, groups)

    by_seed = {}
    for entity in entity_records:
        by_seed.setdefault(entity["init_seed"], []).append(entity)

    counts = {status: 0 for status in REALIZATION_STATUSES}
    requests = []
    for index, (triple, spawned_record) in enumerate(zip(triples, spawned_records, strict=True)):
        expected_seed = seed + 3 + index
        candidate_ids = []
        spawned_triple = spawned_record[:3]
        if spawned_triple != triple or spawned_record[3] != expected_seed:
            status = "spawn_readback_conflict"
        else:
            matches = by_seed.get(expected_seed, [])
            if len(matches) > 1:
                status = "same_seed_ambiguity"
            elif not matches:
                status = "entity_changed_or_missing"
            else:
                entity = matches[0]
                if (entity["type"], entity["variant"], entity["subtype"]) != triple:
                    status = "entity_changed_or_missing"
                else:
                    candidate_ids = list(by_source.get(entity["source"], []))
                    animation = entity["animation"]
                    if not isinstance(animation, str) or not animation.strip():
                        status = "animation_missing"
                    elif not candidate_ids:
                        status = "untagged_primitive"
                    elif any(changed[group_id] > 0 for group_id in candidate_ids):
                        status = "contributing_candidate"
                    else:
                        status = "zero_contribution"
        counts[status] += 1
        requests.append({
            "index": index,
            "triple": list(triple),
            "candidate_group_ids": candidate_ids,
            "status": status,
        })
    return {
        "format": "iv-spawn-realization/1",
        "diagnostic_only": True,
        "training_eligible": False,
        "counts": counts,
        "requests": requests,
    }

"""Deterministically pack HUD and world exposure requests without running the game."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..capture.game import parse_controls, validate_scene
from ..io import canonical

_PROFILES = ("hud", "combat", "creeps", "pickups", "icons")
_WORLD_PROFILES = ("combat", "creeps", "pickups", "icons")
_SPLITS = ("train", "validation", "test", "targeted")
_SPLIT_ORDER = {split: index for index, split in enumerate(_SPLITS)}
_PROFILE_ORDER = {profile: index for index, profile in enumerate(_PROFILES)}

_HUD_ACTIVE_POCKET = frozenset({
    "active", "secondary", "pocketactive", "card", "backcard", "pill", "backpill",
})
_HUD_ALLOWED = _HUD_ACTIVE_POCKET | {"curse"}
_WORLD_ALLOWED = {
    profile: frozenset({"curse", "trinket"} if profile == "icons" else {"curse"})
    for profile in _WORLD_PROFILES
}

# hud_scenes._PHASES uses 近邻与干扰; exposures.icon_scenes uses 近邻与遮挡.
_PHASE_ALIASES = {
    "清晰对照": "clear",
    "背景与诅咒": "background",
    "近邻与干扰": "interference",
    "近邻与遮挡": "interference",
}
_ROUND_TAG = re.compile(r"曝光 ([1-9]|1[0-9]|2[0-4])/24")
_EPISODE_KEYS = frozenset({
    "episode_id", "number", "scene", "tags", "template", "split", "step_id",
})
_TEMPLATE_REQUIRED = ("file", "index", "layout_sha256", "record_sha256", "reason")
_TEMPLATE_ALLOWED = frozenset({*_TEMPLATE_REQUIRED, "config_sha256"})
_HEX64 = re.compile(r"[0-9a-f]{64}")

_MAX_TAGS = 32
_MAX_TAG_LENGTH = 96
_MAX_COMMANDS = 128


def _valid_tags(tags) -> bool:
    return (
        type(tags) is list
        and 1 <= len(tags) <= _MAX_TAGS
        and all(
            type(tag) is str and 1 <= len(tag) <= _MAX_TAG_LENGTH and tag.isprintable()
            for tag in tags
        )
    )


def _round_phase(tags: list[str]) -> tuple[int, str] | None:
    rounds, phases = [], []
    for tag in tags:
        if tag.startswith("曝光 "):
            match = _ROUND_TAG.fullmatch(tag)
            if match is None:
                return None
            rounds.append(int(match.group(1)))
        phase = _PHASE_ALIASES.get(tag)
        if phase is not None:
            phases.append(phase)
    if len(rounds) != 1 or len(phases) != 1:
        return None
    round_no, phase = rounds[0], phases[0]
    expected = (
        "clear" if round_no <= 8
        else "background" if round_no <= 16
        else "interference"
    )
    return (round_no, phase) if phase == expected else None


def _validate_template(template) -> None:
    if (type(template) is not dict
            or not set(_TEMPLATE_REQUIRED) <= template.keys()
            or template.keys() - _TEMPLATE_ALLOWED):
        raise ValueError("invalid exposure template")
    if (type(template["file"]) is not str or not template["file"]
            or not template["file"].isprintable()):
        raise ValueError("invalid exposure template file")
    if type(template["index"]) is not int or template["index"] < 0:
        raise ValueError("invalid exposure template index")
    for name in ("layout_sha256", "record_sha256"):
        value = template[name]
        if type(value) is not str or not _HEX64.fullmatch(value):
            raise ValueError(f"invalid exposure template {name}")
    if (type(template["reason"]) is not str or not template["reason"]
            or not template["reason"].isprintable()):
        raise ValueError("invalid exposure template reason")
    if "config_sha256" in template:
        value = template["config_sha256"]
        if type(value) is not str or not _HEX64.fullmatch(value):
            raise ValueError("invalid exposure template config_sha256")


def _validate_row(number: int, row) -> None:
    if type(row) is not dict or row.keys() != _EPISODE_KEYS:
        raise ValueError("invalid exposure episode fields")
    if type(row["number"]) is not int or row["number"] != number:
        raise ValueError("non-contiguous exposure request numbering")
    if type(row["episode_id"]) is not str or not row["episode_id"]:
        raise ValueError("invalid exposure episode ID")
    if type(row["step_id"]) is not str or not row["step_id"]:
        raise ValueError("invalid exposure step ID")
    if type(row["split"]) is not str or row["split"] not in _SPLITS:
        raise ValueError("invalid exposure split")
    _validate_template(row["template"])
    validate_scene(row["scene"])
    if not _valid_tags(row["tags"]):
        raise ValueError("invalid exposure tags")


def _copy_scene(scene: dict) -> dict:
    expected = scene["expected"]
    return {
        **scene,
        "expected": None if expected is None else dict(expected),
        "commands": list(scene["commands"]),
    }


def _scene_controls(scene: dict) -> tuple[dict, int]:
    controls = parse_controls(scene["commands"])
    return controls, len(scene["commands"]) - len(controls)


def _hud_ineligibility(record: dict) -> str | None:
    if record["split"] == "targeted":
        return "targeted_split"
    controls, spawns = _scene_controls(record["scene"])
    if spawns:
        return "spawn_present"
    disallowed = sorted(set(controls) - _HUD_ALLOWED)
    if disallowed:
        return f"control:{disallowed[0]}"
    if "curse" not in controls:
        return "missing_curse"
    if not (set(controls) & _HUD_ACTIVE_POCKET):
        return "no_active_or_pocket_control"
    return None


def _world_ineligibility(record: dict) -> str | None:
    if record["split"] == "targeted":
        return "targeted_split"
    controls, spawns = _scene_controls(record["scene"])
    disallowed = sorted(set(controls) - _WORLD_ALLOWED[record["profile"]])
    if disallowed:
        return f"control:{disallowed[0]}"
    if "curse" not in controls:
        return "missing_curse"
    if record["profile"] == "icons":
        if "trinket" not in controls:
            return "missing_trinket"
        if record["round_phase"] is None:
            return "invalid_round_phase_tags"
    if spawns < 1:
        return "no_spawn"
    return None


def _compatibility_key(record: dict) -> tuple:
    scene = record["scene"]
    controls, _ = _scene_controls(scene)
    return (
        record["split"],
        canonical(record["template"]),
        canonical(scene["expected"]),
        scene["stage"],
        scene["room"],
        scene["tick"],
        controls["curse"],
    )


def _merge_pair(hud: dict, world: dict) -> tuple[dict | None, str | None]:
    hud_scene = hud["scene"]
    world_scene = world["scene"]
    hud_controls, _ = _scene_controls(hud_scene)
    world_controls, _ = _scene_controls(world_scene)
    if hud_controls.get("curse") != world_controls.get("curse"):
        return None, "curse_mismatch"

    world_curse = f"curse {world_controls['curse']}"
    commands = [
        *hud_scene["commands"],
        *(command for command in world_scene["commands"] if command != world_curse),
    ]
    tags = [*hud["tags"], *world["tags"]]
    if len(commands) > _MAX_COMMANDS:
        return None, "merged_commands_too_long"
    if not _valid_tags(tags):
        return None, "merged_tags_too_long"
    scene = {**hud_scene, "commands": commands}
    try:
        validate_scene(scene)
    except ValueError:
        return None, "merged_scene_invalid"
    return {
        "scene": _copy_scene(scene),
        "tags": list(tags),
        "template": dict(hud["template"]),
        "split": hud["split"],
        "members": [
            [hud["profile"], hud["number"]],
            [world["profile"], world["number"]],
        ],
    }, None


def _standalone_item(record: dict) -> dict:
    return {
        "scene": _copy_scene(record["scene"]),
        "tags": list(record["tags"]),
        "template": dict(record["template"]),
        "split": record["split"],
        "members": [[record["profile"], record["number"]]],
    }


def _world_load(record: dict, reason: str) -> float:
    commands = len(record["scene"]["commands"]) - (record["profile"] != "hud")
    if reason == "merged_tags_too_long":
        return len(record["tags"]) / _MAX_TAGS
    if reason == "merged_commands_too_long":
        return commands / _MAX_COMMANDS
    return max(len(record["tags"]) / _MAX_TAGS, commands / _MAX_COMMANDS)


def _retire_hud_first(hud: dict, world: dict, reason: str) -> bool:
    return _world_load(hud, reason) >= _world_load(world, reason)


def _drain_buckets(hud_buckets: dict, world_buckets: dict, paired_hud: set,
                   merged: list, standalone: list, failures: Counter) -> int:
    shared = 0
    seen = set()
    for buckets in (hud_buckets, world_buckets):
        for key in buckets:
            if key in seen:
                continue
            seen.add(key)
            hud_queue = hud_buckets.get(key, ())
            world_queue = world_buckets.get(key, ())
            if hud_queue and world_queue:
                shared += 1
            hi = wi = 0
            while hi < len(hud_queue) and wi < len(world_queue):
                hud, world = hud_queue[hi], world_queue[wi]
                item, reason = _merge_pair(hud, world)
                if item is None:
                    failures[reason] += 1
                    if _retire_hud_first(hud, world, reason):
                        hi += 1
                    else:
                        standalone.append(world)
                        wi += 1
                    continue
                merged.append((hud, world, item))
                paired_hud.add((hud["profile"], hud["number"]))
                hi += 1
                wi += 1
            standalone.extend(world_queue[wi:])
    return shared


def pack_exposures(by_profile: dict[str, list[dict]]) -> tuple[list[dict], dict]:
    """Merge compatible HUD, world and icon exposure requests statically.

    Args:
        by_profile: Mapping with a non-empty subset of ``hud``, ``combat``,
            ``creeps``, ``pickups`` and ``icons``. Each value is a non-empty
            ordered episode list from ``recipe._exposure_rows`` with contiguous
            zero-based ``number`` values.

    Returns:
        ``(packed, report)``. Packed items have ``scene``, ``tags``,
        ``template``, ``split`` and ``members``. Incompatible requests remain
        single-member items. Items are ordered by fixed split order and HUD
        anchor (or standalone profile and number). The JSON report contains
        counts only and always sets ``training_eligible`` to ``False``.

    Raises:
        ValueError: If profiles, rows, templates, splits, tags, controls or
            scenes violate the exposure contract.

    Notes:
        World requests use only ``curse`` plus spawns, except icons, which must
        also carry exactly one ``trinket`` and no other control. Icons pair
        only with HUD requests sharing the same non-targeted split, template,
        stage, room, expected template, tick, curse, exposure round and phase
        (with explicit HUD/icon phase wording mapping). Missing or conflicting
        round/phase tags prevent pairing. Merged scenes use the HUD seed and
        command order, keep one curse and preserve every tag; overlength
        combinations stay separate. Per-key queues retire an overlength head so
        later mergeable requests are not blocked. Each clear-baseline round
        retains at least one independent HUD request. This is request planning
        only, not evidence of generation, visibility or training eligibility.
    """
    if type(by_profile) is not dict or not by_profile:
        raise ValueError("missing exposure profiles")
    if set(by_profile) - set(_PROFILES):
        raise ValueError("unknown exposure profile")

    records = []
    input_by_profile = {}
    input_by_split = Counter()
    for profile in _PROFILES:
        if profile not in by_profile:
            continue
        rows = by_profile[profile]
        if type(rows) is not list or not rows:
            raise ValueError(f"missing exposure requests for {profile}")
        input_by_profile[profile] = len(rows)
        for number, row in enumerate(rows):
            _validate_row(number, row)
            input_by_split[row["split"]] += 1
            records.append({
                "profile": profile,
                "number": number,
                "scene": row["scene"],
                "tags": row["tags"],
                "template": row["template"],
                "split": row["split"],
                "round_phase": _round_phase(row["tags"]),
            })

    ineligible = {"hud": Counter(), "world": Counter()}
    standalone = []
    hud_eligible = []
    world_eligible = []
    hud_buckets = defaultdict(list)
    old_world_buckets = defaultdict(list)
    icon_world_buckets = defaultdict(list)

    for record in records:
        if record["profile"] == "hud":
            reason = _hud_ineligibility(record)
            if reason is not None:
                ineligible["hud"][reason] += 1
                standalone.append(record)
                continue
            hud_eligible.append(record)
            hud_buckets[_compatibility_key(record)].append(record)
            continue
        reason = _world_ineligibility(record)
        if reason is not None:
            ineligible["world"][reason] += 1
            standalone.append(record)
            continue
        world_eligible.append(record)
        key = _compatibility_key(record)
        if record["profile"] == "icons":
            icon_world_buckets[key + record["round_phase"]].append(record)
        else:
            old_world_buckets[key].append(record)

    paired_hud = set()
    merged = []
    failures = Counter()
    shared_old = _drain_buckets(
        hud_buckets, old_world_buckets, paired_hud, merged, standalone, failures,
    )
    icon_hud_buckets = defaultdict(list)
    for record in hud_eligible:
        if ((record["profile"], record["number"]) not in paired_hud
                and record["round_phase"] is not None):
            key = _compatibility_key(record) + record["round_phase"]
            icon_hud_buckets[key].append(record)
    shared_icons = _drain_buckets(
        icon_hud_buckets, icon_world_buckets, paired_hud, merged, standalone, failures,
    )

    reserved = 0
    for round_no in range(1, 9):
        candidates = [
            record for record in hud_eligible
            if record["round_phase"] == (round_no, "clear")
        ]
        if not candidates or any(
            (record["profile"], record["number"]) not in paired_hud
            for record in candidates
        ):
            continue
        target = candidates[0]
        for index, (hud, world, _item) in enumerate(merged):
            if hud is target:
                del merged[index]
                paired_hud.remove((hud["profile"], hud["number"]))
                standalone.append(world)
                reserved += 1
                break

    for record in hud_eligible:
        if (record["profile"], record["number"]) not in paired_hud:
            standalone.append(record)

    entries = [(_standalone_item(record), record) for record in standalone]
    entries.extend((item, hud) for hud, _world, item in merged)
    entries.sort(key=lambda entry: (
        _SPLIT_ORDER[entry[0]["split"]],
        _PROFILE_ORDER[entry[1]["profile"]],
        entry[1]["number"],
    ))
    output = [item for item, _ in entries]

    paired = len(merged)
    merged_by_world_profile = Counter(world["profile"] for _, world, _ in merged)
    merged_by_split = Counter(item["split"] for _, _, item in merged)
    output_by_split = Counter(item["split"] for item in output)
    members_by_profile = Counter(
        member[0] for item in output for member in item["members"]
    )
    eligible_hud = len(hud_eligible)
    eligible_world = len(world_eligible)
    shared = shared_old + shared_icons
    gaps = []
    if paired == 0:
        if eligible_hud == 0:
            reason = "no_eligible_hud_requests"
            detail = "no HUD request satisfied the active/pocket base constraints"
        elif eligible_world == 0:
            reason = "no_eligible_world_requests"
            detail = "no world request satisfied its control constraints"
        elif shared == 0:
            reason = "no_shared_compatibility_key"
            detail = (
                "eligible HUD and world requests share no matching split, template, "
                "stage, room, expected template, tick, curse, round and phase"
            )
        elif reserved:
            reason = "clear_baseline_control_reserved"
            detail = "a clear-baseline HUD control was reserved from pairing"
        else:
            reason = "compatible_pairs_rejected"
            detail = (
                "compatible pairs exceeded tag/command limits or failed scene validation"
            )
        gaps.append({"scope": "pairing", "reason": reason, "detail": detail})

    report = {
        "format": "iv-exposure-packing/1",
        "status": "planned_request_packing_only",
        "training_eligible": False,
        "certification": False,
        "diagnostic_only": True,
        "non_training_notice": (
            "仅静态合并曝光请求；不证明实际生成、可见、合法或可训练，不生成答案。"
        ),
        "requests_before": {
            "total": len(records),
            "by_profile": {
                profile: input_by_profile[profile]
                for profile in _PROFILES if profile in input_by_profile
            },
            "by_split": {split: input_by_split.get(split, 0) for split in _SPLITS},
        },
        "requests_after": {
            "total": len(output),
            "merged": paired,
            "standalone": len(output) - paired,
            "by_split": {split: output_by_split.get(split, 0) for split in _SPLITS},
            "members_by_profile": {
                profile: members_by_profile.get(profile, 0)
                for profile in _PROFILES if profile in input_by_profile
            },
        },
        "merged_pairs": paired,
        "merged_by_world_profile": {
            profile: merged_by_world_profile.get(profile, 0)
            for profile in _WORLD_PROFILES
        },
        "merged_by_split": {split: merged_by_split.get(split, 0) for split in _SPLITS},
        "eligible": {"hud": eligible_hud, "world": eligible_world},
        "compatibility_keys": {
            "hud": len(hud_buckets),
            "world": len(old_world_buckets),
            "shared": shared_old,
            "icons_hud": len(icon_hud_buckets),
            "icons_world": len(icon_world_buckets),
            "icons_shared": shared_icons,
        },
        "unmerged": {
            "ineligible_hud": sum(ineligible["hud"].values()),
            "ineligible_world": sum(ineligible["world"].values()),
            "unmatched_hud": eligible_hud - paired,
            "unmatched_world": eligible_world - paired,
            "failed_pair_attempts": sum(failures.values()),
            "reserved_clear_hud": reserved,
        },
        "reasons": {
            "hud_ineligible": dict(sorted(ineligible["hud"].items())),
            "world_ineligible": dict(sorted(ineligible["world"].items())),
            "merge_failed": dict(sorted(failures.items())),
        },
        "gaps": gaps,
    }
    return output, report

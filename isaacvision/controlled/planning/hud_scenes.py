"""Plan controlled HUD exposure requests for slot, pocket and character controls.

The plan submits requests only. It never certifies or counts a requested slot,
item, layout, character state or interference as visible, legal, present,
recognized or eligible for training.
"""

from __future__ import annotations

from collections import Counter

from ..io import canonical, digest
from ..replay.validation import require_type
from .exposures import EXPOSURE_CURSES, EXPOSURE_STAGES

_ROUNDS = 24
_TICK = 30
_PHASES = ("清晰对照", "背景与诅咒", "近邻与干扰")
_CHARACTERS = (18, 25, 36)
_PILLS = tuple(n | flag for n in range(1, 15) for flag in (0, 0x800))
_POSITIONS = ((170, 210), (250, 190), (330, 220),
              (210, 290), (360, 280), (290, 300))
# One fixed mana value per round, attached to the existing character-25 scene.
# Constraints cannot all hold in 24 rounds: keeping 0/1/5/6/9 in every phase
# costs 15 slots and 2/3/4/7/8 at least twice costs 10 more (25 > 24). This
# table prioritises every digit 0..9 appearing at least twice, keeps
# 0/1/5/6 in all phases, keeps 0/1/5/6/9 in phases 1-2, omits 9 only from
# phase 3, and gives every phase at least one of 2..4. Every digit also
# appears in a round that is fully train under _exposure_split.
_MANA_VALUES = (
    0, 1, 2, 5, 6, 7, 8, 9,
    0, 1, 7, 9, 3, 4, 5, 6,
    0, 1, 2, 3, 4, 5, 6, 8,
)


def _order(values, seed, purpose, round_no):
    return sorted(values, key=lambda value: (
        digest(canonical([seed, "hud", purpose, round_no, value])), value))


def _identities(identities: dict):
    identities = require_type(identities, dict, "identities must be a mapping")
    names = ("collectible", "active", "card", "trinket")
    if any(name not in identities for name in names):
        raise ValueError("missing HUD identity domain")

    def domain(name, maximum, *, allow_zero=False):
        raw = require_type(identities[name], (set, frozenset, list, tuple),
                           f"invalid {name} identities")
        result = set()
        for value in raw:
            if (type(value) is not int or value < 0 or value > maximum
                    or (value == 0 and not allow_zero)):
                raise ValueError(f"invalid {name} identity")
            result.add(value)
        return result

    collectible = domain("collectible", 732)
    active = domain("active", 732)
    card = domain("card", 97, allow_zero=True)
    trinket = domain("trinket", 189)
    if not collectible or not active or len(active) < 2 or not active <= collectible:
        raise ValueError("insufficient HUD identities")
    cards = sorted(n for n in card if n)
    passives = sorted(collectible - active - {619, 656})
    return sorted(collectible), sorted(active), cards, sorted(trinket), passives


def _base_scenes(active, cards, passives, seed, round_no):
    active_order = _order(active, seed, "active", round_no)
    pocket_order = _order(active, seed, "pocketactive", round_no)
    card_order = _order(cards, seed, "card", round_no)
    passive_order = _order(passives, seed, "passive", round_no)
    scenes = []
    count = len(active_order)
    for k in range(count):
        main = active_order[(k + 1) % count]
        secondary = active_order[k]
        pocket = pocket_order[k]
        scenes.append({
            "key": ["pocket", k],
            "commands": [f"active {main}", f"secondary {secondary}",
                         f"pocketactive {pocket}"],
            "tags": ["主副+口袋", f"主主动 {main}", f"副槽 {secondary}",
                     f"口袋主动 {pocket}"],
        })
    offset = count
    for i, back in enumerate(card_order):
        k = offset + i
        main = active_order[(k + 1) % count]
        secondary = active_order[k % count]
        front = card_order[(i + 1) % len(card_order)]
        scenes.append({
            "key": ["backcard", i],
            "commands": [f"active {main}", f"secondary {secondary}",
                         f"card {front}", f"backcard {back}"],
            "tags": ["主副+后排", f"主主动 {main}", f"副槽 {secondary}",
                     f"前排卡牌 {front}", f"后排卡牌 {back}"],
        })
    offset += len(card_order)
    for i, back in enumerate(_PILLS):
        k = offset + i
        main = active_order[(k + 1) % count]
        secondary = active_order[k % count]
        front = _PILLS[(i + 1) % len(_PILLS)]
        scenes.append({
            "key": ["backpill", i],
            "commands": [f"active {main}", f"secondary {secondary}",
                         f"pill {front}", f"backpill {back}"],
            "tags": ["主副+后排", f"主主动 {main}", f"副槽 {secondary}",
                     f"前排药丸 {front}", f"后排药丸 {back}"],
        })
    birthright = round_no % 2 == 1
    count = max(1, (len(passive_order) + 3) // 4)
    for group in range(count):
        chunk = passive_order[group * 4:(group + 1) * 4]
        commands = ["character 21"]
        tags = ["被动网格", "角色 21",
                f"被动布局 {'12' if birthright else '8'}槽候选"]
        if birthright:
            commands.append("birthright 1")
        for slot, value in enumerate(chunk):
            commands.append(f"passive{slot} {value}")
            tags.append(f"被动槽{slot} {value}")
        scenes.append({"key": ["passive", group], "commands": commands, "tags": tags})
    for character in _CHARACTERS:
        commands = [f"character {character}"]
        tags = ["角色专属", f"角色 {character}"]
        if character == 25:
            mana = _MANA_VALUES[round_no]
            commands.append(f"mana {mana}")
            tags.append(f"法力 {mana}")
        scenes.append({
            "key": ["character", character],
            "commands": commands,
            "tags": tags,
        })
    return scenes


def _stage_curse(phase, round_no, position):
    if phase == 0:
        return "1", 0
    stage = EXPOSURE_STAGES[(round_no + position) % len(EXPOSURE_STAGES)]
    curse = EXPOSURE_CURSES[(round_no + position // len(EXPOSURE_STAGES)) % len(EXPOSURE_CURSES)]
    return stage, curse


def _ground_spawns(collectible, cards, trinket, round_no, position):
    kinds = []
    if collectible:
        kinds.append(("collectible", collectible))
    if trinket:
        kinds.append(("trinket", trinket))
    if cards:
        kinds.append(("card", cards))
    kinds.append(("pill", None))
    spawns = []
    for j in range(1 + (round_no + position) % 2):
        kind, values = kinds[(round_no + position + j) % len(kinds)]
        x, y = _POSITIONS[(round_no * 3 + position * 2 + j) % len(_POSITIONS)]
        x += (position % 3) * 4
        y += (round_no % 3) * 3
        if kind == "collectible":
            value = values[(round_no * 7 + position * 3 + j) % len(values)]
            spawns.append(f"spawn 5.100.{value} {x} {y}")
        elif kind == "trinket":
            value = values[(round_no * 5 + position * 2 + j) % len(values)]
            spawns.append(f"spawn 5.350.{value} {x} {y}")
        elif kind == "card":
            value = values[(round_no * 5 + position * 3 + j) % len(values)]
            spawns.append(f"spawn 5.300.{value} {x} {y}")
        else:
            base = 1 + (round_no * 3 + position * 5 + j) % 14
            value = base | (0x800 if (round_no + position + j) % 2 else 0)
            spawns.append(f"spawn 5.70.{value} {x} {y}")
    return spawns


def hud_requests(identities: dict, seed: int):
    """Plan 24 independently shuffled HUD exposure rounds.

    Args:
        identities: Mapping containing ``collectible``, ``active``, ``card``
            and ``trinket`` identity collections (normally from
            ``game._identities``). Card identity zero is ignored. Passive
            targets are derived as non-active collectibles excluding 619 and
            656.
        seed: Integer seed controlling per-round identity orders and scene
            shuffles.

    Returns:
        ``(requests, report)`` where each request is
        ``(stage, commands, tick, tags)``. Rounds 1-8 are clear baselines,
        rounds 9-16 rotate stage and curse, and rounds 17-24 add bounded
        ground spawn interference. Every round covers every active secondary,
        every pocket active, every back card, every normal and giant back pill,
        every passive target, and separate character 18/25/36 scenes; Tainted
        Isaac alternates 8/12-slot candidates by Birthright request. The report
        contains planned counts, dependency gaps and an explicit non-training
        notice.

    Raises:
        ValueError: If ``seed`` is not an integer or ``identities`` is missing,
            malformed, out of range or cannot form distinct primary/secondary
            active pairs.

    Notes:
        This function is static planning only. It does not run the game,
        inspect pixels, validate runtime legality or claim that any requested
        control is visible, present, recognized, accepted or training eligible.
    """
    if type(seed) is not int:
        raise ValueError("invalid HUD seed")
    collectible, active, cards, trinket, passives = _identities(identities)
    requests = []
    n_scenes = None
    for round_no in range(_ROUNDS):
        base = _base_scenes(active, cards, passives, seed, round_no)
        if n_scenes is None:
            n_scenes = len(base)
        elif len(base) != n_scenes:
            raise RuntimeError("inconsistent HUD scene count")
        phase = round_no // 8
        ordered = sorted(base, key=lambda scene: (
            digest(canonical([seed, "hud", "scene-order", round_no, scene["key"]])),
            scene["key"],
        ))
        for position, scene in enumerate(ordered):
            stage, curse = _stage_curse(phase, round_no, position)
            commands = [f"curse {curse}", *scene["commands"]]
            tags = [_PHASES[phase], f"曝光 {round_no + 1}/{_ROUNDS}",
                    f"关卡 {stage}", f"诅咒 {curse}", *scene["tags"]]
            if phase == 2:
                spawns = _ground_spawns(collectible, cards, trinket, round_no, position)
                commands.extend(spawns)
                tags.append("地面干扰")
            requests.append((stage, commands, _TICK, tags))

    controls = Counter()
    characters = {str(c): 0 for c in (*_CHARACTERS, 21)}
    manas = Counter()
    passive_count = normal_pills = giant_pills = ground = 0
    for _, commands, _, _ in requests:
        for command in commands:
            if command.startswith("spawn "):
                ground += 1
                continue
            name, value = command.split()
            if name.startswith("passive"):
                passive_count += 1
                continue
            controls[name] += 1
            if name == "character":
                characters[str(int(value))] += 1
            elif name == "mana":
                manas[int(value)] += 1
            elif name in ("pill", "backpill"):
                if int(value) & 0x800:
                    giant_pills += 1
                else:
                    normal_pills += 1

    gaps = [
        {
            "scope": "scene_control",
            "reason": "new_controls_integration_unverified",
            "detail": (
                "plan depends on game/mod support and readback for active/secondary, "
                "pocketactive, card/backcard, pill/backpill, character, passive and "
                "birthright; this planner does not verify them"
            ),
        },
        {
            "scope": "observation",
            "reason": "requested_appearance_unverified",
            "detail": (
                "requests do not prove visibility, legality, coexistence, replacement, "
                "occlusion, layout or accepted presentation"
            ),
        },
        {
            "scope": "passive_grid",
            "reason": "transition_and_availability_unverified",
            "detail": (
                "8/12-slot layout alternation, transition frames, Birthright "
                "availability and passive slot occupancy need separate runtime checks"
            ),
        },
        {
            "scope": "ground_interference",
            "reason": "ground_spawn_visibility_unverified",
            "detail": (
                "phase 3 ground spawns use only existing spawn forms and bounds; actual "
                "visibility, overlap and occlusion are not assumed"
            ),
        },
    ]
    if not cards:
        gaps.append({
            "scope": "identities", "reason": "no_valid_card_identities",
            "detail": "card and backcard requests are omitted",
        })
    if not passives:
        gaps.append({
            "scope": "identities", "reason": "no_passive_identities",
            "detail": "character 21 scenes carry no passive target parameters",
        })

    n_loadout = len(active) + len(cards) + len(_PILLS)
    n_passive_scenes = max(1, (len(passives) + 3) // 4)
    report = {
        "format": "iv-hud-requests/1",
        "status": "planned_hud_requests_only",
        "certification": False,
        "diagnostic_only": True,
        "training_eligible": False,
        "non_training_notice": (
            "仅静态请求计划；不证明实际可见、合法、出现、可辨或已认证，不计为命中，"
            "不可直接作为训练或验收样本。"
        ),
        "seed": seed,
        "rounds": _ROUNDS,
        "scenes_per_round": n_scenes,
        "counts": {
            "requests": len(requests),
            "clear_baseline_requests": 8 * n_scenes,
            "background_curse_requests": 8 * n_scenes,
            "neighbor_interference_requests": 8 * n_scenes,
            "loadout_scenes_per_round": n_loadout,
            "passive_scenes_per_round": n_passive_scenes,
            "character_scenes_per_round": n_passive_scenes + len(_CHARACTERS),
            "active_requests": controls["active"],
            "secondary_requests": controls["secondary"],
            "pocketactive_requests": controls["pocketactive"],
            "card_requests": controls["card"],
            "backcard_requests": controls["backcard"],
            "pill_requests": controls["pill"],
            "backpill_requests": controls["backpill"],
            "normal_pill_requests": normal_pills,
            "giant_pill_requests": giant_pills,
            "passive_requests": passive_count,
            "birthright_requests": controls["birthright"],
            "character_requests": characters,
            "mana_requests": controls["mana"],
            "mana_values": {str(v): manas[v] for v in range(10)},
            "ground_interference_requests": ground,
            "input_identities": {
                "collectible": len(collectible),
                "active": len(active),
                "card": len(cards),
                "trinket": len(trinket),
                "passive_targets": len(passives),
            },
        },
        "depends_on": [
            "active", "secondary", "pocketactive", "card", "backcard",
            "pill", "backpill", "character", "mana", "passive0..3",
            "birthright", "spawn",
        ],
        "mana_plan": {
            "values_by_round": list(_MANA_VALUES),
            "phase_values": [
                sorted(set(_MANA_VALUES[phase * 8:(phase + 1) * 8]))
                for phase in range(3)
            ],
            "constraint_note": (
                "约束：24轮中每个数字0..9至少2次；每个值至少一次出现在最坏情况仍为train"
                "的整轮；三阶段均有0、1、5、6且至少一个2..4；7、8各至少2次。"
                "评估：无法同时让三阶段都含0、1、5、6、9，因为核心值三阶段需15次，"
                "2、3、4、7、8各至少2次需10次，共25次>24轮；故优先每数字>=2，"
                "阶段1、2含0、1、5、6、9，阶段3缺9但含0、1、5、6及2..4，"
                "三阶段均含至少一个2..4，且每数字均在最坏情况仍为train的整轮出现。"
            ),
        },
        "gaps": gaps,
    }
    return requests, report

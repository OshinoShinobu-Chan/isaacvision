"""Plan controlled exposure requests for tear, bomb and projectile actor triples.

The requests only state what is submitted to the game. They do not claim that a
configured triple is visible, reachable, or eligible for training.
"""

from __future__ import annotations

from collections.abc import Iterator

from ..io import canonical, digest
from ..replay.validation import require_type
from .exposures import EXPOSURE_CURSES, EXPOSURE_STAGES

_KINDS = (2, 4, 9)
# Cover several settling points in the clear and rotated-background phases,
# then use two shared ticks for render ordinals 1 and 2 in the paired phase.
_TICKS = (0, 1, 2, 4, 1, 2, 3, 6, 8, 12, 16, 24, 8, 8, 16, 16)
_CENTER = (300, 240)


def _allowed(kind: int, variant: int, subtype: int) -> bool:
    if variant < 0 or subtype != 0:
        return False
    if kind == 2:
        return 0 <= variant <= 50
    if kind == 4:
        return 0 <= variant <= 20
    if kind == 9:
        return 0 <= variant <= 9 or 11 <= variant <= 16
    return False


def _candidates(visual: dict) -> dict[tuple[int, int, int], str]:
    visual = require_type(visual, dict, "invalid visual inventory")
    actors = visual.get("actors")
    animations = visual.get("animations")
    actors = require_type(actors, list, "missing visual configuration")
    animations = require_type(animations, dict, "missing visual configuration")

    result: dict[tuple[int, int, int], str] = {}
    seen: set[tuple[int, int, int]] = set()
    for actor in actors:
        if not isinstance(actor, dict) or not {"id", "animation"} <= actor.keys():
            raise ValueError("missing actor configuration")
        ident = actor["id"]
        if (not isinstance(ident, (list, tuple)) or len(ident) != 3
                or any(type(value) is not int for value in ident)):
            raise ValueError("invalid actor triple")
        triple = tuple(ident)
        kind, variant, subtype = triple
        if kind not in _KINDS:
            continue
        if triple in seen:
            raise ValueError("duplicate combat actor triple")
        seen.add(triple)
        if kind == 9 and variant == 10 and subtype == 0:
            continue
        if not _allowed(kind, variant, subtype):
            raise ValueError("combat actor triple outside allowed domain")
        animation = actor["animation"]
        if not isinstance(animation, str) or not animation or animation not in animations:
            raise ValueError(f"missing animation reference for {kind}.{variant}.{subtype}")
        result[triple] = animation
    if not result:
        raise ValueError("missing combat configuration")
    return result


def _seeded_order(values: list[tuple[int, int, int]], seed: int, purpose: str):
    return sorted(
        values,
        key=lambda triple: digest(canonical([seed, "combat", purpose, list(triple)])),
    )


def _companion(
    ordered: list[tuple[int, int, int]], primary: tuple[int, int, int],
    seed: int, purpose: str, different_kind: bool,
) -> tuple[int, int, int]:
    pool = [triple for triple in ordered
            if triple != primary and (not different_kind or triple[0] != primary[0])]
    if not pool and different_kind:
        pool = [triple for triple in ordered if triple != primary]
    if not pool:
        return primary
    return min(
        pool,
        key=lambda triple: digest(canonical([seed, "combat", purpose,
                                             list(primary), list(triple)])),
    )


def _spawn(triple: tuple[int, int, int], x: int, y: int,
           velocity: tuple[int, int] | None = None) -> str:
    command = f"spawn {triple[0]}.{triple[1]}.{triple[2]} {x} {y}"
    if velocity is not None:
        command += f" {velocity[0]} {velocity[1]}"
    return command


def _request(
    ordered: list[tuple[int, int, int]], index: int, round_no: int, seed: int,
) -> tuple[str, list[str], int, list[str]]:
    primary = ordered[index]
    tick = _TICKS[round_no]
    render = 1 + round_no % 2
    kind, variant, subtype = primary
    target = f"{kind}.{variant}.{subtype}"

    if round_no < 12:
        phase = "清晰对照" if round_no < 4 else "背景与诅咒"
        stage = "1" if round_no < 4 else EXPOSURE_STAGES[(round_no + index) % len(EXPOSURE_STAGES)]
        curse = 0 if round_no < 4 else EXPOSURE_CURSES[(round_no + index) % len(EXPOSURE_CURSES)]
        commands = [
            f"curse {curse}",
            _spawn(primary, *_CENTER),
            f"render {render}",
        ]
        tags = [phase, f"曝光 {round_no + 1}/16", f"关卡 {stage}", f"诅咒 {curse}",
                f"目标 {target}"]
        return stage, commands, tick, tags

    phase = "近邻与遮挡"
    stage = EXPOSURE_STAGES[(round_no + index) % len(EXPOSURE_STAGES)]
    curse = EXPOSURE_CURSES[(round_no + index) % len(EXPOSURE_CURSES)]
    companion = _companion(
        ordered, primary, seed, f"companion-{round_no}", round_no >= 14,
    )
    companion_text = f"{companion[0]}.{companion[1]}.{companion[2]}"
    self_reuse = companion == primary
    mixed_fallback = round_no >= 14 and companion[0] == primary[0]
    if round_no == 12:
        arrangement = "成对交叉"
    elif round_no == 13:
        arrangement = "成对近邻"
    elif not mixed_fallback:
        arrangement = "混合交叉" if round_no == 14 else "混合近邻"
    elif self_reuse:
        arrangement = "单候选回退交叉" if round_no == 14 else "单候选回退近邻"
    else:
        arrangement = "同类型回退交叉" if round_no == 14 else "同类型回退近邻"
    if round_no == 12:
        commands = [
            f"curse {curse}",
            _spawn(primary, 230, 200, (12, 2)),
            _spawn(companion, 410, 205, (-12, 2)),
            f"render {render}",
        ]
    elif round_no == 13:
        commands = [
            f"curse {curse}",
            _spawn(primary, 300, 240),
            _spawn(companion, 316, 246),
            f"render {render}",
        ]
    elif round_no == 14:
        commands = [
            f"curse {curse}",
            _spawn(primary, 230, 200, (6, 2)),
            _spawn(companion, 410, 205, (-6, 2)),
            f"render {render}",
        ]
    else:
        commands = [
            f"curse {curse}",
            _spawn(primary, 300, 240),
            _spawn(companion, 318, 238),
            f"render {render}",
        ]
    tags = [phase, f"曝光 {round_no + 1}/16", f"关卡 {stage}", f"诅咒 {curse}",
            f"目标 {target}", arrangement, f"同伴 {companion_text}"]
    if self_reuse:
        tags.append("回退：单候选自复用")
    elif mixed_fallback:
        tags.append("回退：无不同引用类别同伴")
    return stage, commands, tick, tags


def combat_scenes(visual: dict, seed: int) -> Iterator[tuple[str, list[str], int, list[str]]]:
    """Yield 16 independent requests for every configured combat actor triple.

    Args:
        visual: Visual inventory dictionary containing ``actors`` and
            ``animations``. Only configured kind 2, 4 and 9 triples with
            subtype 0 and an existing animation reference are selected; triple
            9.10.0 is excluded and unconfigured variant numbers are skipped.
        seed: Integer seed controlling candidate ordering and pair selection.

    Yields:
        ``(stage, commands, tick, tags)`` tuples. Commands use only the
        existing spawn, curse and render controls accepted by ``game._validate``.
        The first four requests are clear singles, the next eight rotate room
        stage and curse, and the final four use paired crossing, neighboring
        or mixed-type arrangements.

    Raises:
        ValueError: If the visual inventory or actor configuration is missing,
            duplicate target triples occur, a target triple is outside the
            allowed domain, or a required animation reference is absent.

    Notes:
        This is a request plan only. It does not assert actual appearance,
        reachability, visibility or training eligibility from the triple id.
    """
    if type(seed) is not int:
        raise ValueError("invalid combat seed")
    candidates = _candidates(visual)
    ordered = _seeded_order(list(candidates), seed, "order")
    for index in range(len(ordered)):
        for round_no in range(16):
            yield _request(ordered, index, round_no, seed)

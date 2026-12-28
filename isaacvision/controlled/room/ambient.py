"""Account for decorative sprites on the reproduced dry-room backgrounds.

FUN_007b0e80 and FUN_005b79c0 create these effects. Only their measured
layers can be excluded from B. An actor ID or an empty room template cannot
justify an empty detector lane. A fly's second layer belongs to that same
source and is separate from the player's persistent shadow surface.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import tight_box

from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.validation import checked_spans, effect_mask


@dataclass(frozen=True, slots=True)
class _Stack:
    wall: int
    door: int
    slot: int
    props: int
    sources: int
    bindings: str
    contributions: str
    doorway: str


@dataclass(frozen=True, slots=True)
class _ProjectileStack(_Stack):
    shots: int
    frame: int
    geometry: str
    masks: str
    occluders: tuple[tuple[str, str], ...]


# Complete ordered IVG1 stack -> source addresses and projections, individual
# and joint masks including revealed sprites, and three doorway ablations.
STACKS = MappingProxyType({
    "30080bbf49ddb85767358b2ef75887605ac5a555b25aef071d5428b83510b735": _Stack(
        7, 9, 3, 4, 13,
        "fcad1254a0444668a164c7ea3aef0e7ba8752ea09def0a6324656be968aa3386",
        "c2372824b24a347171520a80e83861b1e82581e0be355e144889ee29fcf96a4b",
        "4fd662357fdb6dd642d19314c2fc3d7b48b36aa7d0f9c027e32f0ab0f991e526"),
    "5fc784ec3f7b33302b0d222e0fe2fedd191fc226d6b78416a4e9c03e09585010": _Stack(
        7, 9, 1, 3, 22,
        "2b8e396e20dcccb4c046e2caf64ba94968df667e7db09f0a96c167d28d8cf333",
        "03c6e423f577e6e81de9fd7892ddc704053e55bd723e702bbbc4b61a70eecdfa",
        "9fedc2be5209c0fcb244b95833a086a189590399b16a01c1b6c6beab7189e918"),
    "580c5e6adf3e0c20357d3b75705266ab7b4156af38ccee2d18c9942a2afa0c8d": _Stack(
        6, 9, 2, 4, 16,
        "8c10b582e0150affd575d767405e52d29822fb025e1c3057e7c242ac9c66af7c",
        "a420b9973e2959c745f565d77c56abfac7c08a12ba532c0af0dee09923b00209",
        "74e804cfad8071bfe5e19c6811729a72c508c647de573d2fec3fb3bc5d727744"),
    "f4ccfa5a4600600146f1f4241c899ceb5bc52cb66685f4d451643a061b54630b": _Stack(
        5, 8, 1, 0, 17,
        "ebb3c9fac5ae29401d691ab296f111164598cdda8eb5dc65407922cdef15f516",
        "fa8faab84d675b388e038a346eb66e31f89f397325970995ae8d269ddfab3685",
        "924bbdb1a5fbcc514a2c3952502080aecf7daaf584711aa07bfb771b7fae3b56"),
    "c8ecde7547460113c39b160e4d5df559dd1f25d24fdf0f7ab42424653d4ae788": _Stack(
        7, 10, 1, 1, 51,
        "86a0ccac3ad3288da01af03fa513b3971d4c36428a7867afb68d61293091ac66",
        "05b28d8d6e9a64368464917bb1695fa139c5bbe8f56eb806d19ad17c8d4b0051",
        "9000040ff7d250c72d9ff6c6d154336434794aad85482e4776ba0fb8eb07b798"),
    "fbe4a1a7f0d389e10c1f15df72690fe65d44bba20df5cecb07c867c0ffb68fb2": _Stack(
        7, 10, 0, 3, 23,
        "de52f25f1ccef89cde35f343406ad07674b46147d446f69f93494661976d4cd7",
        "053730f26278c39e6da7ea541ebc3193e0d0758aa97c69cf366c4f6d64936444",
        "f5d59ea58fa79957d80a5a10425861383f7e80c70be54e6efe5de39c7cc02f65"),
})
# These two layouts are never eligible for the empty-room proof. The last
# two digests bind ordered detector geometry and per-source + joint ablations.
PROJECTILE_STACKS = MappingProxyType({
    "3856000b835c0e288dd1ecb0e46ab27cd0ef06336fd6bf63e8a2458df4b413a9": _ProjectileStack(
        7, 9, 0, 2, 7,
        "794eba6ffe89e464f4852b3bb80710f262113d4c100ce03ccac460c4b442016d",
        "21f14976b82cab2484480be7b5e7ec3d63b24dffea42143539dbc97772a2b103",
        "fa8163e21aea835d776c776bdc574928132e5580b036ac90e94819b4bdb273e4",
        6, 1,
        "d91d30e2fde0efc861c8e1becbcbd6199b21e794067cabf4f6ba70469a24c98e",
        "94b9192da469a4ea4539eaf498378805d32273284eca022a909386a3fde666fa", ()),
    "666d232b428fac0f8ed5c1d8c31061d77b94d8122cd142198cd919cfca9d937b": _ProjectileStack(
        7, 10, 0, 2, 13,
        "e2937680e7ab206f4770815cd1cbe36e27ffda17df2a10b3ac02f537dd06f441",
        "1d8b6fbcc11c2cbfa97d23c751377e0e1b409a2cbf782f5cfa9f9f3eeb14380d",
        "b28b865bdc8194c1aab81841811df5d6e8fe064d5acecf3090a08c1801d2ce9a",
        59, 2,
        "a1bd0e839f62bbb3b17997d19a3a477eb451567fce9beaeb001b6d6ed7e14f86",
        "8c04d143451fbd0b6e9b3c5356e28382ad348badf78497ec210a07e98dc90155",
        (("d16-t2-n2", "d17-t8-n2"), ("d9-t6-n2", "d13-t32-n2"))),
})
_IDENTITIES = frozenset(((21, 0), (33, 0), (63, 1), (65, 0), (68, 0)))
_FIELDS = ("type", "variant", "subtype", "visible", "sprite", "animation",
           "animation_frame", "screen_x", "screen_y")


def partition(stack, player, groups, entities, *, projectiles=()):
    """Bind every source and its projection to the measured unmodified stack."""
    expected = {1: ((player, 0, 4),)}
    count = stack.shots if isinstance(stack, _ProjectileStack) else 0
    if (len(projectiles) != count or type(entities) is not list
            or len(entities) != stack.sources + 1 + count):
        raise ReplayError("AL-ENU-01", "incomplete ambient inventory")
    for shot in projectiles:
        source = shot["source"]
        if source in expected:
            raise ReplayError("AL-ENU-01", "repeated projectile among ambient sources")
        expected[source] = ((shot["draw"], shot["first"], 2),)
    if type(groups) is not list:
        raise ReplayError("AL-ENU-01", "invalid ambient group")
    owners = {}
    for group in groups:
        ranges = checked_spans(group, "ambient")
        source = group["source"]
        if source is None:
            continue
        if source in owners:
            raise ReplayError("AL-ENU-01", "invalid ambient group")
        owners[source] = ranges
    mapping = []
    for entity in entities:
        if type(entity) is not dict or type(entity.get("source")) is not int:
            raise ReplayError("AL-ENU-01", "invalid ambient source")
        source = entity["source"]
        if source == 1:
            continue
        if count and entity.get("type") == 9:
            if source not in expected or entity.get("animation_frame") != stack.frame:
                raise ReplayError("AL-ENU-01", "unverified projectile among ambient sources")
            continue
        ranges = owners.get(source, ())
        variant = entity.get("variant")
        if (source in expected or len(ranges) != 1 or type(variant) is not int
                or type(entity.get("subtype")) is not int
                or (variant, entity["subtype"]) not in _IDENTITIES
                or entity.get("overlay_animation") != "" or type(entity.get("overlay_frame")) is not int
                or entity["overlay_frame"] != -1
                or type(entity.get("layers")) is not int or entity["layers"] != 1 + (variant == 33)
                or ranges[0][2] != 2 * entity["layers"]):
            raise ReplayError("AL-ENU-01", "unverified ambient layers")
        expected[source] = ranges
        mapping.append((source, *ranges[0], *(entity.get(k) for k in _FIELDS)))
    if owners != expected or digest(canonical(sorted(mapping))) != stack.bindings:
        raise ReplayError("AL-ENU-01", "changed ambient source or projection")
    return expected


def measure(stack, expected, entities, replay, *, shots=()):
    """Check each layer, the whole source and all sprites together before exclusion."""
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    actors = {e["source"]: e for e in entities}
    covers = tuple(primitive_id(draw, j, 2) for draw, count in ((stack.wall, 8), (stack.door, 4))
                   for j in range(0, count, 2))
    bare = None
    records, revealed, ids = [], [], []
    mixed = isinstance(stack, _ProjectileStack)
    occluders = dict(stack.occluders) if mixed else {}

    def record(name, keys):
        mask = effect_mask(replay.ablate_primitives(*keys), "ambient sprite")
        records.append((name, int(mask.sum()), digest(mask.tobytes()), digest(rgb[mask].tobytes())))
        return mask

    for source, ranges in sorted(expected.items()):
        if source == 1:
            continue
        (draw, first, count), = ranges
        keys = [primitive_id(draw, j, 2) for j in range(first, first + count, 2)]
        layers = [record(key, (key,)) for key in keys]
        group = effect_mask(replay.ablate(f"entity-{source}"), "ambient group")
        if len(keys) > 1:
            joint = effect_mask(replay.ablate_primitives(*keys), "ambient pair")
            if not np.array_equal(group, joint):
                raise ReplayError("AL-RPL-02", "inconsistent ambient pair")
        if not np.array_equal(group, np.logical_or.reduce(layers)):
            raise ReplayError("AL-RPL-02", "inconsistent ambient layers")
        ids.extend(keys)
        if mixed:
            # A hidden fly layer can have a visible sibling. Prove each
            # hidden layer independently, even when its group contributes.
            for key, mask in zip(keys, layers, strict=True):
                if mask.any():
                    continue
                cover = occluders.pop(key, None)
                if cover is None:
                    if actors[source]["variant"] != 68 or draw >= stack.wall:
                        raise ReplayError("AL-RPL-03", "unverified invisible ambient sprite")
                    removed_ids = covers
                else:
                    if cover not in shots:
                        raise ReplayError("AL-RPL-03", "unbound ambient occluder")
                    removed_ids = (cover,)
                before = np.frombuffer(replay.without_primitives_rgb(*removed_ids), np.uint8).reshape(rgb.shape)
                after = replay.without_primitives_rgb(*removed_ids, key)
                changed = np.any(before != np.frombuffer(after, np.uint8).reshape(rgb.shape), axis=2)
                if not changed.any() or not np.all(np.any(before[changed] != rgb[changed], axis=1)):
                    raise ReplayError("AL-RPL-03", "unverified ambient occlusion")
                revealed.append((key, int(changed.sum()), digest(changed.tobytes()), digest(before[changed].tobytes())))
            continue
        if group.any():
            continue
        # A wall alone does not expose every tiny bug: two of them are
        # behind a door as well. Require the full 4×4 support at the anchor.
        actor = actors[source]
        if actor["variant"] != 68 or draw >= stack.wall:
            raise ReplayError("AL-RPL-03", "unverified invisible ambient sprite")
        if bare is None:
            bare = np.frombuffer(replay.without_primitives_rgb(*covers), np.uint8).reshape(rgb.shape)
        removed = replay.without_primitives_rgb(*covers, *keys)
        changed = np.any(bare != np.frombuffer(removed, np.uint8).reshape(rgb.shape), axis=2)
        x, y = round(2 * actor["screen_x"]), round(2 * actor["screen_y"])
        if changed.sum() != 16 or tight_box(changed) != (x-2, y-2, x+2, y+2):
            raise ReplayError("AL-RPL-03", "unverified ambient occlusion")
        revealed.append((source, 16, digest(changed.tobytes())))
    record("all", ids)
    if occluders or digest(canonical([records, revealed])) != stack.contributions:
        raise ReplayError("AL-RPL-03", "changed ambient contribution")
    return tuple(ids)

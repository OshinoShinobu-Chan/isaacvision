"""Bind the 25 reproduced tinted presentations to their visible contributions.

The overlay aliases remain a set. Neither the source directory nor a name
on the extra surface is evidence of room type, water or object identity.
"""


from isaacvision.dataset.replay import ReplayError

from .. import CONFIG
from ..io import canonical, digest
from ..replay.draw_templates import draw_signatures
from . import screen_calibration

CALIBRATION_TABLE = CONFIG / "tinted-screen.jsonl"
CALIBRATION_SHA = "7e200d977b9f10e4f31151aa48d2a7d38b1dc1d9f9b3f39a929a1efc7a5d6888"
_RULE = "AL-SCR-01"
_GRADES = {
    "d6bbab8832ffce0c4931cdb3c1243e60ea36675caf79743b202d9ef707fb82c4": ((0., 1., -.8, 1.), -.08),
    "84d0d22972bb55a5e902f2b3359d12dab7cd793787f95f20b4500c98a1bee95e": ((0., 1., 1., 1.), -.4),
}


def match(trace, draws, floor, materials, *, tables=None):
    """Require the complete producer stack, surface, paths and sampler contents."""
    if tables is None:
        tables = screen_calibration.load_all()
    if not 29 <= len(draws) <= 50:
        return None
    tint = _GRADES.get(draws[5].get("samplers", {}).get("0", {}).get("rgba_sha256"))
    if tint is None:
        return None
    controls = tables["tinted"]
    try:
        stack = digest(canonical(draw_signatures(trace, draws)))
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(_RULE, "invalid tinted presentation") from exc
    expected = screen_calibration.match(stack, controls, draws, floor, materials)
    return None if expected is None else (tint, expected)


def contributions(replay, draws, grade, player, expected):
    """Verify the exact masks and final RGB of each pair and both joint removals."""
    # The minimap surface is transparent. The four extra quads may also have
    # zero net contribution; that is checked against each individual stack.
    pairs = (2, 4, 5, player, *range(grade + 1, len(draws) - 1))
    groups = [(f"draw-{n}", (n,)) for n in (5, player)]
    return screen_calibration.contributions(replay, draws, pairs, groups, expected)

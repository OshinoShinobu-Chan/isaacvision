"""Per-icon geometry for the separated pair and triple Idle:4 displays.

The small table records final RGB envelopes from replacing both fronts in
the measured 30-draw stack. Replaying all 721 candidates at each of the
three other positions gives the same relative envelopes. Each entry is
relative to the front quad: left, top, right, list of collectible numbers.
The table can veto a result, never choose an identity. Overlapping displays
use a different proof.
"""

from functools import cache
from types import MappingProxyType

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import tight_box

from .. import CONFIG
from ..io import decode, digest, read

_TABLE = CONFIG / "pedestal-boxes.json"
_SHA = "8d05270592f2ba13d2401d80fdf4e38b0bd5379010c06c1c1f178b5b86bdb73d"
_X = (245, 478)
_TRIPLE_X = (219, 362, 505)
# Two pairs of identical uploads; four other uploads also name familiars.
# They must still be tested in the full 721-entry replacement pool.
_UNRESOLVED = frozenset((34, 59, 577, 656, 319, 387, 500, 508))
# Some alpha=1 samples round back to the unmodified RGB. Pin all five final
# masks in pair then triple order; do not add invisible samples.
_GLASS = ("f27a40d1393d9e7f728362ef64de3667817b80e839c1ca59faa36b0471a72dec",
          "3fdbd7b0e82a6d14ea906af8d9c0a8d77e737342642f0e61792ef46b4c7cf354",
          "1bd27b7ddf252ed8eed0141546a2c4eba0128875d590d450b927da2303f2d376",
          "2d7d92a17144e2800d5e29813241b5f15442db3e0b30ff3d5477b76314f1b719",
          "8209456e251eb095d13d7dc7271eca16e3a83ecf87c7a754d8714baf575d921c")
_FAINT = {
    "45a75b63be3233bf1e9358dbd7a69a9e414c2fdc4c10db7acd6f070e19b93d5f": _GLASS,
    "7bf09c03c738bc4974dcdccc2a9d0c955a2c9fb7c197879b1b48d8461a091041": _GLASS,
    "09b428471e07a544acbf147882fb2a575a3442efca90f6b25fbf6bfa3c6ce755": (
        "689441eb9c144a9634ad0ae8a427e76f4ee52a2e16b20d72892de1f7aba3ce06",
        "37f011a74002c22882a3bb9cadca32aedaad4a3c0227469d6e10a5b0f5e7128a",
        "820a51a827b7659d01178608670275815bbb0af2732f14b0d7c85eb0a922e0a1",
        "8470f5840e10be41ab5b42167f8b4a100339044586bababd3ff729e25b7662a7",
        "dd3b64d2e6bc33b43eb05a1960d8121f5ad7ba52b420815674e42dd21093217e"),
}


@cache
def _geometry(triple=False):
    raw = read(_TABLE, 8192)
    if digest(raw) != _SHA:
        raise ReplayError("AL-SYS-02", "changed separated display geometry table")
    entries = decode(raw)
    sides = []
    top = 108 if triple else 95
    for origin in (_TRIPLE_X if triple else _X):
        boxes = {number: (origin + x, top + y, origin + right, top + 104)
                 for x, y, right, numbers in entries for number in numbers}
        sides.append((MappingProxyType(boxes), frozenset(boxes.values())))
    return tuple(sides)


def supported(boxes):
    """Only allow measured envelopes in the recorded left-to-right order."""
    return (type(boxes) is tuple and len(boxes) in (2, 3)
             and all(type(box) is tuple and len(box) == 4 and all(type(n) is int for n in box)
                     and box in _geometry(len(boxes) == 3)[i][1] for i, box in enumerate(boxes)))


def measured_box(side, item, *, triple=False):
    """Return the recorded envelope, including ambiguous calibration candidates."""
    if type(item) is int and type(side) is int and 0 <= side < (3 if triple else 2):
        return _geometry(triple)[side][0].get(item)
    return None


def expected_box(side, item, *, triple=False):
    """Validate a unique D match against its independently measured B envelope."""
    if type(item) is int and item not in _UNRESOLVED:
        return measured_box(side, item, triple=triple)
    return None


def check_projection(side, rgba, native, mask, *, triple=False):
    """Verify all front pixels, including the measured nearest-sampler ties.

    GL_NEAREST samples a 32² tile over 66×65 screen pixels. The center row
    and columns 16 and 49 lie on texel boundaries. Their values were
    measured on both triangles with binary stripe controls at each position.
    Require the *observed* contribution, even for barely visible alpha.
    """
    x, y = (_TRIPLE_X[side], 108) if triple else (_X[side], 95)
    rows, cols = np.indices((65, 66))
    rows = (rows * 2 + 1) * 32 // 130
    cols = (cols * 2 + 1) * 32 // 132
    rows[32, :] = 15
    if triple and side == 1:
        cols[:, 16] = 7
    elif triple and side == 2:
        cols[49:, 16] = 7
        cols[16:, 49] = 23
    elif not triple and side == 0:
        cols[16:, 49] = 23
    alpha = np.frombuffer(rgba, np.uint8).reshape(32, 32, 4)[rows, cols, 3]
    observed = mask[y:y + 65, x:x + 66]
    if (native.dtype != np.bool_ or mask.dtype != np.bool_ or mask.shape != (480, 854)
            or not np.array_equal(native, mask) or mask.sum() != observed.sum()
            or not observed.any()):
        raise ReplayError("AL-RPL-03", "incomplete or displaced collectible front")
    faint = _FAINT.get(digest(rgba))
    if faint is None:
        valid = np.array_equal(observed, alpha != 0)
    else:
        valid = (digest(observed.tobytes()) == faint[side + (2 if triple else 0)]
                 and not (observed & (alpha == 0)).any()
                 and not (~observed & (alpha > 1)).any())
    if not valid:
        raise ReplayError("AL-RPL-03", "incomplete or displaced collectible front")
    left, top, right, _ = tight_box(mask)
    return min(left, x + 5), top, max(right, x + 59), y + 104

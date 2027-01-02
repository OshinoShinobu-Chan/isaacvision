"""N1 action labels and key history over public game actions, excluding pause."""

from collections.abc import Sequence
from hashlib import sha256
from types import MappingProxyType

from isaacvision.gym.bridge.actions import CANDIDATES, ESC

MASKS = tuple(mask for mask in CANDIDATES if mask != ESC)
CLASSES = MappingProxyType({mask: i for i, mask in enumerate(MASKS)})
ACTION_VERSION = "iv720-v1-" + sha256(b"".join(m.to_bytes(2, "little") for m in MASKS)).hexdigest()
MAX_STEPS = 96


def advance(previous_held: Sequence[int], received: int) -> list[int]:
    """Advance the 12 individual key-duration counters by one raw receipt."""
    return [
        min(MAX_STEPS, prior + 1) if received & (1 << bit) else 0
        for bit, prior in enumerate(previous_held)
    ]

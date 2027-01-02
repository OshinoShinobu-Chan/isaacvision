import json
from hashlib import sha256
from math import prod

import pytest

from isaacvision.models.worldtoken.spec import (
    CELLS,
    CHANNELS,
    PADDED,
    RGB,
    inventory,
    trainable_shapes,
)


def test_only_the_registered_single_view_matrices_may_be_trained():
    shapes = trainable_shapes()
    counts = inventory(shapes)
    layout = json.dumps(shapes, sort_keys=True, separators=(",", ":")) + "\n"
    assert sha256(layout.encode()).hexdigest() == (
        "80d8c7a6fac02ad82d3495ce404c2f7a1b6b69baea426de8ae0b49350e24aa60"
    )
    assert counts["matrix_total"] == 22_839_936
    assert counts["frozen_parameters"] == 0
    assert counts["tensors"] == len(shapes)
    assert prod(RGB) * 16 * 2 == 39_352_320
    assert tuple(s // 2 ** len(CHANNELS) for s in PADDED) == CELLS
    assert counts["trainable"] == 22_839_936 + 2 * sum(CHANNELS[1:]) + 4 * 512 + 2048 + 7 * 512
    with pytest.raises(ValueError):
        inventory({**shapes, "other.weight": (1, 1)})
    shapes["goal.weight"] = (128, 512)
    with pytest.raises(ValueError):
        inventory(shapes)
    del shapes["goal.weight"]
    with pytest.raises(ValueError):
        inventory(shapes)

"""The N1 adapters preserve the registered feature and pixel layouts."""

from importlib.util import find_spec

import numpy as np
import pytest

from isaacvision.models.worldtoken.features import (
    auxiliary,
    decision_fields,
    feature_width,
    goal_vector,
)

__test__ = find_spec("torch") is not None


def test_native_rgb_preprocessing_matches_the_reference_layout():
    import torch

    from isaacvision.models.worldtoken.n1 import preprocess
    from isaacvision.models.worldtoken.spec import CHANNELS, PADDED, RGB

    rgb = torch.zeros((1, *RGB), dtype=torch.uint8)
    rgb[0, :2, :2, 0] = torch.tensor([[255, 64], [128, 0]], dtype=torch.uint8)
    pixels = preprocess(rgb)
    assert pixels.shape == (1, CHANNELS[0], PADDED[0] // 2, PADDED[1] // 2)
    assert pixels.dtype == torch.float32
    assert pixels[0, :4, 0, 0].tolist() == pytest.approx(
        [0.5, 64 / 255 - 0.5, 128 / 255 - 0.5, -0.5], abs=5e-8
    )
    torch.testing.assert_close(pixels, preprocess(rgb, reference=True), rtol=0, atol=0)


@pytest.mark.parametrize("slots", [4, 11, 32])
def test_compact_features_are_unpacked_into_the_public_network_arguments(slots):
    import torch

    from isaacvision.models.worldtoken.n1 import encode

    class _Probe:
        def encode(self, pixels, records, visible, goal):
            return pixels, records, visible, goal

    model = _Probe()
    model.slots = slots
    condition = goal_vector({"verb": "pickup", "object": "key"})
    args = [9, None, 0], [True, False, True], 8, [0, 0, 0, 1] + [0] * 8, slots
    expected, valid = auxiliary(*args)
    packed = decision_fields(*args, condition)
    assert packed.shape == (feature_width(slots),)
    pixels = object()
    actual, records, visible, goal = encode(model, pixels, torch.from_numpy(packed[None]))
    assert actual is pixels and visible.dtype == torch.bool
    np.testing.assert_array_equal(records.numpy(), expected[None])
    np.testing.assert_array_equal(visible.numpy(), valid[None])
    np.testing.assert_array_equal(goal.numpy(), condition[None])

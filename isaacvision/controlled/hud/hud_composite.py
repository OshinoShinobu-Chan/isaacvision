"""Reconstruct measured, nearest-sampled RGBA8 HUD layers in draw order."""

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH


def verify_stack(replay, stack, rule, *, prefix=None, masks=None):
    """Compare the original and each individual removal to a joint ablation.

    Callers bind the texture uploads, quad projections and blend state. Each
    stack entry is a primitive ID, its pixel box and its already projected
    premultiplied RGBA8 texels. If requested, return the frame just after
    ``prefix`` layers, e.g. the hearts before a later shadow darkens them.
    """
    keys = [key for key, _, _ in stack]
    if (not 1 <= len(keys) <= 6 or len(set(keys)) != len(keys)
            or (prefix is not None and not 0 <= prefix <= len(keys))
            or (masks is not None and len(masks) != len(keys))):
        raise ReplayError(rule, "invalid HUD layer inventory")
    layers = []
    for _, (x, y, r, b), rgba in stack:
        if not (0 <= x < r <= FRAME_WIDTH and 0 <= y < b <= FRAME_HEIGHT
                and rgba.dtype == np.uint8 and rgba.shape == (b-y, r-x, 4)):
            raise ReplayError(rule, "invalid HUD projection")
        layers.append((np.s_[y:b, x:r], rgba.astype(np.uint32)))

    background = replay.without_primitives_rgb(*keys)
    base = np.frombuffer(background, np.uint8).reshape(FRAME_HEIGHT, FRAME_WIDTH, 3)

    def composite(parts, skip=None):
        image = base.copy()
        for i, (region, src) in enumerate(parts):
            if i != skip:
                dest = image[region]
                dest[:] = np.minimum(255, src[:, :, :3] + ((255-src[:, :, 3:]) * dest + 127)//255)
        return image

    final = composite(layers)
    if final.tobytes() != replay.model_rgb:
        raise ReplayError(rule, "HUD composition differs from the final image")
    for i, key in enumerate(keys):
        without = composite(layers, i)
        if without.tobytes() != replay.without_primitives_rgb(key):
            raise ReplayError(rule, "unexplained HUD layer in individual ablation")
        if masks is not None and not np.array_equal((without != final).any(axis=2), masks[i]):
            raise ReplayError(rule, "HUD ablation mask differs from projected contribution")
    if prefix is not None:
        return composite(layers[:prefix]).tobytes()

"""Write each teacher draw to its reservation before returning the worker receipt."""

from collections.abc import Callable
from time import monotonic_ns
from typing import TYPE_CHECKING

import numpy as np

from ..runtime.artifacts import digest
from ..teacher.rollout import demonstrate

if TYPE_CHECKING:
    from isaacvision.config import Config

    from ..scenario.live import Opening
    from ..scenario.recipe import Recipe
    from .pool import FrameWriter, Ticket


def record_demonstration(
    config: "Config",
    recipe: "Recipe",
    env,
    opening: "Opening",
    name: str,
    writer: "FrameWriter",
    ticket: "Ticket",
    preview: Callable[[int, np.ndarray, dict[str, object], dict[str, object] | None], None],
    **options,
) -> tuple[dict, dict]:
    """Seal the opening and every outcome for independent review by the supervisor."""

    elapsed = 0

    def observe(step, rgb, row, decision):
        nonlocal elapsed
        begin = monotonic_ns()
        writer.put(ticket, step, rgb)
        elapsed += monotonic_ns() - begin
        preview(step, rgb, row, decision)

    trace, verdict = demonstrate(config, recipe, env, opening, name, observe=observe, **options)
    frames = len(trace["decisions"]) + 1
    writer.seal(ticket, frames)
    return trace, dict(write_ns=elapsed, frames=frames, review=digest(verdict))

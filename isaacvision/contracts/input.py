"""Input frame contract for the IsaacVision frontend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .external import ExternalContext

__all__ = ["FrameInput"]


@dataclass(frozen=True, slots=True)
class FrameInput:
    """Input envelope for a single frame processed by the visual frontend.

    Notes:
        * ``image`` is an immutable reference to a complete single-player
          frame with world and native HUD (no pre-crop, compositing, or
          overlays); derived crops/resizes/padding/masks must not mutate it.
          The input pipeline may pre-intercept non-playable/unknown frames so
          they are never sent to perception; if delivered, schema gate rules
          still require ``screen.playable`` false/null and classes 2..8 null.
        * ``frame_id`` is a mod-assigned internal handle bound to ``image`` and
          preserved unchanged; match ``external_ctx.frame_id``; never emitted.
        * Callers/input adapter enforce constraints; no runtime validation.
          No hidden identity, memory, or state direct reads beyond the existing
          whitelist and ``ExternalValues`` three fields. Main-character ID is
          limited to that whitelist; main/sub ``role``, sub-body ownership, and
          trinket identity follow visible evidence only.

    Attributes:
        frame_id (int): Non-negative non-boolean, unique and strictly increasing
            within one capture session (gaps allowed), continuing across
            run/floor/room transitions; only a new game process/mod session
            restarts it. Not a game-object identity; never reused or renumbered.
        image (Any): Complete input frame reference; adapter-defined, non-``None``.
        width (int): Positive non-boolean full-frame pixel width.
        height (int): Positive non-boolean full-frame pixel height.
        timestamp (float | None): Optional finite sync/diagnostic hint in source
            units; ``None`` unavailable.
        external_ctx (ExternalContext | None): Optional read-only context;
            ``None`` none supplied; when present shares ``frame_id``.
    """

    frame_id: int
    image: Any
    width: int
    height: int
    timestamp: float | None = None
    external_ctx: ExternalContext | None = None

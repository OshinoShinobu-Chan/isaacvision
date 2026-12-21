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

    A ``FrameInput`` binds one complete input frame to its mod-assigned
    capture-session identity, pixel geometry, optional timing hint, and
    optional external context. Instances are immutable after construction and
    are intended to be shared read-only across concurrent tasks for the same
    frame.

    Notes:
        * The image is expected to be a complete single-player in-game
          playable frame containing the game world and native HUD; it must not
          be pre-cropped (for example, by removing the HUD), composited from
          multiple frames, or overlaid with external graphics.
        * ``image`` is treated as an immutable reference. Cropping, resizing,
          padding, or masking must create a derived object and must not mutate
          the referenced image.
        * ``frame_id`` is assigned by the in-game mod that captures and
          delivers the frame. It must be bound atomically to that captured
          image and must be preserved unchanged end-to-end for the frame. It
          is a non-negative integer, strictly increasing within one capture
          session, and must never be regenerated, renumbered, or reused by the
          Python side.
        * ``frame_id`` is an internal correlation handle, not a game object
          identity, and must not be added to the final protocol JSON.
        * If ``external_ctx`` is provided, it must be bound to the same
          ``frame_id``; external information is read-only and may be shared by
          concurrent tasks for this frame.
        * This contract class does not perform runtime validation at
          construction; callers and the input adapter are responsible for
          enforcing these field constraints before creating an instance.

    Attributes:
        frame_id (int): Capture-session frame identifier supplied by the
            in-game capture mod. Must be a non-negative integer (booleans are
            rejected), unique and strictly increasing within one capture
            session, with no reuse or rollback. It continues across run,
            floor, and room transitions in the same game/mod session; only a
            new game process/mod session starts a new capture session. Values
            skipped or dropped by capture are allowed to leave gaps.
        image (Any): Immutable reference to the complete input frame image.
            The concrete image representation is defined by the input adapter;
            the value must not be ``None``.
        width (int): Pixel width of the full input frame. Must be a positive
            integer; booleans are rejected.
        height (int): Pixel height of the full input frame. Must be a positive
            integer; booleans are rejected.
        timestamp (float | None): Optional finite timestamp or frame-time hint
            used for synchronization and diagnostics, in the units supplied by
            the frame source. ``None`` means unavailable.
        external_ctx (ExternalContext | None): Optional read-only external
            context for this frame/run. ``None`` means no external information
            was supplied; when present, its ``frame_id`` must match
            ``frame_id``.
    """

    frame_id: int
    image: Any
    width: int
    height: int
    timestamp: float | None = None
    external_ctx: ExternalContext | None = None

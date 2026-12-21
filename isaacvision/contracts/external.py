"""External context contract for the IsaacVision frontend."""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["ExternalContext", "ExternalValues"]


@dataclass(frozen=True, slots=True)
class ExternalValues:
    """Typed external-information values for one frame.

    Values in this object represent facts supplied by the game or host side
    rather than visual recognition results or program-maintained run state.
    Instances are immutable after construction and are intended to be shared
    read-only across concurrent tasks for the same frame.

    Notes:
        * Every field is optional and uses ``None`` to mean unknown or
          unavailable; ``None`` does not mean ``False``.
        * This object contains only game/host-supplied external facts. Program
          local static lookups and per-run program state are not external
          context values. The pill appearance-to-function mapping is owned by
          the backend program; the frontend only outputs pill appearance.
        * Directly displayed text information (for example shop coin amounts
          and base resource counts) is not a visual-recognition target. When
          supplied to the frontend, such facts come from direct game reads or
          host-side/program backfill rather than visual task outputs.
        * The minimap/full-floor map is maintained internally by the backend
          decision program and is not a frontend recognition target or external
          context field.
        * Current-player character identity (``player_character_id``) is a
          game-supplied fact read by the mod rather than a visual-recognition
          result. The frontend uses it to select character-specific HUD output
          shapes: Bethany (18) soul charges, Tainted Bethany (36) blood
          charges, Tainted ??? (25) poop resources, and Tainted Isaac (21)
          passive item slots. When unknown, character-specific HUD structure
          fields stay null rather than being guessed from pixels.
        * This contract class does not perform runtime validation at
          construction; callers and the input adapter are responsible for
          enforcing these field constraints before creating an instance.

    Attributes:
        screen_playable (bool | None): Whether the current game state is a
            playable in-game frame as reported by external information. ``None``
            means unknown; the input adapter applies the project precondition
            default when no valid value is available.
        boss_hp_on_bottom (bool | None): Whether the Boss health bar is
            displayed at the bottom of the screen, matching the game option
            ``BossHpOnBottom``. ``True`` means bottom, ``False`` means top, and
            ``None`` means unknown or unavailable. Used to select the Boss
            health bar HUD layout variant.
        player_character_id (int | None): Character identity of the current
            main player body as a ``PlayerType`` enum integer ID (0..40),
            read directly from the game by the mod (for example via
            ``EntityPlayer:GetPlayerType()``). ``None`` means unknown or
            unavailable. This is not a visual recognition field; it selects
            the character-specific HUD output format (18 = Bethany,
            36 = Tainted Bethany, 25 = Tainted ???, 21 = Tainted Isaac;
            other IDs have no character-specific HUD structure).
    """

    screen_playable: bool | None = None
    boss_hp_on_bottom: bool | None = None
    player_character_id: int | None = None


@dataclass(frozen=True, slots=True)
class ExternalContext:
    """Read-only external context bound to one input frame.

    ``ExternalContext`` carries the external-information contract version and
    the frame-scoped external values associated with the frame identified by
    ``frame_id``. Instances are immutable after construction and are intended
    to be shared read-only across concurrent tasks for the same frame.

    Notes:
        * ``contract_version`` versions this external-information interface
          independently of the final output ``schema_version``. It is used by
          the input adapter to detect contract mismatches and is not written to
          the final output JSON.
        * ``frame_id`` must match the ``frame_id`` of the corresponding
          ``FrameInput``; the adapter is responsible for verifying the binding
          before creating this object.
        * External values are frame-scoped; this interface does not carry a
          run identifier or per-run program state.
        * This contract class does not perform runtime validation at
          construction; callers and the input adapter are responsible for
          enforcing these constraints before creating an instance.

    Attributes:
        contract_version (str): Version identifier of the external-context
            contract implemented by this object. It is independent of the final
            output ``schema_version`` and is not emitted in the final output.
        frame_id (int): Frame identifier supplied by the in-game capture mod for
            the frame this context belongs to. Must match the corresponding
            ``FrameInput.frame_id``.
        values (ExternalValues): Frame-scoped external-information values.
            Defaults to an empty ``ExternalValues`` instance in which all fields
            are unknown (``None``).
    """

    contract_version: str
    frame_id: int
    values: ExternalValues = field(default_factory=ExternalValues)

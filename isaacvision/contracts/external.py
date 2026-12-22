"""External context contracts.

Frozen contracts are not runtime-validated; callers and the input adapter
enforce constraints before construction. ``ExternalValues`` has exactly three
optional fields and holds only game/host-supplied frame facts, never visual
recognition results, hidden identities, memory/state reads, or per-run program
state. Offline ``IsPaused``/``AreControlsEnabled`` probes are not online fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["ExternalContext", "ExternalValues"]


@dataclass(frozen=True, slots=True)
class ExternalValues:
    """Game/host-supplied external values for one frame.

    Notes:
        * Exactly these three fields are allowed; do not add hidden identity,
          memory, or state direct reads. ``None`` means unknown/unavailable,
          not ``False``. Static lookups, per-run state, and backend-owned pill
          mappings/minimap are not external fields; directly displayed text is
          not a visual result and comes from the existing direct-read whitelist
          or program backfill.
        * ``screen_playable`` is a tri-state gate: ``False`` or ``None`` means
          final output classes 2..8 are all null. The input pipeline may
          pre-intercept non-playable frames so they never reach perception.
        * ``player_character_id`` is the existing whitelist read for the main
          player body only and selects character-specific HUD shapes; when
          unknown, those HUD fields stay null. It must not be used to infer
          sub-body/main-sub ``role`` or trinket identity, which follow visible
          evidence.

    Attributes:
        screen_playable (bool | None): Whether the frame is a playable in-game
            screen; ``True`` playable, ``False`` confirmed non-playable,
            ``None`` unknown. ``False``/``None`` gate classes 2..8 to null.
        boss_hp_on_bottom (bool | None): Match ``BossHpOnBottom``; ``True``
            bottom, ``False`` top, ``None`` unknown/unavailable.
        player_character_id (int | None): Main player ``PlayerType`` ID (0..40)
            read by the mod; ``None`` unknown/unavailable. Selects HUD output
            for 18 Bethany, 36 Tainted Bethany, 25 Tainted ???, 21 Tainted Isaac.
            Other IDs have no character-specific HUD structure.
    """

    screen_playable: bool | None = None
    boss_hp_on_bottom: bool | None = None
    player_character_id: int | None = None


@dataclass(frozen=True, slots=True)
class ExternalContext:
    """Read-only external context bound to one input frame.

    Notes:
        * ``contract_version`` is independent of output ``schema_version``
          (protocol 2.0), detects adapter mismatches, and is not emitted in
          final output.
        * ``frame_id`` must match the bound ``FrameInput.frame_id``;
          frame-scoped only, with no run identifier or per-run state.

    Attributes:
        contract_version (str): External-context contract version; not emitted.
        frame_id (int): Capture frame identifier matching ``FrameInput.frame_id``.
        values (ExternalValues): Frame-scoped values; defaults to all ``None``.
    """

    contract_version: str
    frame_id: int
    values: ExternalValues = field(default_factory=ExternalValues)

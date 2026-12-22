"""World detection contracts.

World outputs follow schema 2.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .tasks import ModuleIssue, TargetCandidate, TaskResult, TaskStatus

__all__ = ["WorldDetectionResult", "WorldLabel"]


class WorldLabel(StrEnum):
    """Coarse target labels produced by the world detection stage.

    Notes:
        * Exactly 19 fixed detector classes, not expert-recognized identities;
          only a confirmed ``BOSS_PART`` may reference a confirmed ``BOSS``.
        * ``INDICATOR`` is the only newly added coarse class (recognizable
          visible aim/tracking lines and target markers, category 8.7); all 19
          classes route to experts, while ``landing_shadows`` and ``creeps``
          remain the two direct arrays without a ``WorldLabel``.

    Attributes:
        PLAYER (str): Player character or controllable body (category 3).
        FAMILIAR (str): Familiar or friendly summon (category 3).
        ENEMY (str): Normal enemy or mob (category 4.1).
        BOSS (str): Boss or miniboss main entity (category 4.2).
        BOSS_PART (str): Fixed boss part/companion/segment (category 4.2).
        NEUTRAL (str): Neutral unit (category 5.1).
        OBSTACLE (str): Obstacle or destructible terrain (category 7.1).
        MECHANISM (str): Functional mechanism or trigger terrain (category 7.2).
        PICKUP (str): Pickup or drop (category 7.3).
        CHEST (str): Chest or container (category 7.4).
        PEDESTAL_ITEM (str): Pedestal or shop display item (category 7.5).
        INTERACTABLE (str): Interactable machine/beggar/minigame (category 7.6).
        PROP (str): Other scene prop or furniture (category 7.7).
        PROJECTILE (str): Projectile or tear (category 8.1).
        BEAM_OR_MELEE (str): Beam or melee attack (category 8.2).
        BOMB (str): Active bomb (category 8.3).
        AREA_EFFECT (str): Area effect (category 8.3).
        ENVIRONMENTAL_EFFECT (str): Environmental effect (category 8.5).
        INDICATOR (str): Visible aim/tracking line or target marker
            (category 8.7); routed to an expert, not a direct array.
    """

    PLAYER = "player"
    FAMILIAR = "familiar"
    ENEMY = "enemy"
    BOSS = "boss"
    BOSS_PART = "boss_part"
    NEUTRAL = "neutral"
    OBSTACLE = "obstacle"
    MECHANISM = "mechanism"
    PICKUP = "pickup"
    CHEST = "chest"
    PEDESTAL_ITEM = "pedestal_item"
    INTERACTABLE = "interactable"
    PROP = "prop"
    PROJECTILE = "projectile"
    BEAM_OR_MELEE = "beam_or_melee"
    BOMB = "bomb"
    AREA_EFFECT = "area_effect"
    ENVIRONMENTAL_EFFECT = "environmental_effect"
    INDICATOR = "indicator"


@dataclass(frozen=True, slots=True)
class WorldDetectionResult:
    """World detection stage result for one frame, grouping candidate detections
    and two parallel forward-pass subtasks over the complete original frame.

    Notes:
        * No HUD or input-obscuring mask may be applied. ``frame_id`` must match
          ``FrameInput.frame_id`` and is an internal handle (never emitted).
        * Single-frame visible detections only; motion, risk, history and map
          inference belong to the backend, and unknown values stay ``None``.
        * Candidate status/count rules follow ``TaskStatus``; candidates have
          unique IDs, and only confirmed ``BOSS_PART`` items may reference a
          confirmed ``BOSS`` parent. All 19 ``WorldLabel`` coarse classes route
          to experts; ``landing_shadows`` and ``creeps`` are the only two direct
          arrays.
        * ``landing_shadows`` and ``creeps`` are independent subtasks with
          distinct non-empty ``request_id`` values; ``OK``/``PARTIAL`` carries
          one complete-array fragment at its ``output_path`` (``PARTIAL``
          non-empty), while other statuses carry no fragments and mean unknown
          (``null``).
        * Payload items follow schema 2.0: landing shadows ``{box}`` (8.6);
          creeps ``{kind, box, mask}`` with inline full-frame row-major RLE mask
          or ``None``. Unknown-range confirmed items may use ``box=None``
          (creeps only when ``mask=None``). Indicator candidates use
          ``WorldLabel.INDICATOR`` and are filled by experts into
          ``combat_effects.indicators`` (8.7).

    Attributes:
        frame_id (int): Frame identifier matching ``FrameInput.frame_id``.
        candidate_status (TaskStatus): Candidate detection status.
        candidates (tuple[TargetCandidate, ...]): Detected candidates; empty on
            non-success statuses, non-empty on ``PARTIAL``.
        landing_shadows (TaskResult): 8.6 landing-shadow subtask; output path
            ``combat_effects.landing_shadows``.
        creeps (TaskResult): 8.4 ground-creep subtask; output path
            ``combat_effects.creeps``.
        issues (tuple[ModuleIssue, ...]): Internal diagnostics; empty by default.
    """

    frame_id: int
    candidate_status: TaskStatus
    candidates: tuple[TargetCandidate, ...]
    landing_shadows: TaskResult
    creeps: TaskResult
    issues: tuple[ModuleIssue, ...] = ()

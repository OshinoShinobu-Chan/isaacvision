"""Unit tests for the world detection contracts."""

from __future__ import annotations

import unittest

from isaacvision.contracts import (
    Box,
    ModuleIssue,
    RecognizedFragment,
    TargetCandidate,
    TargetRef,
    TaskResult,
    TaskStatus,
    WorldDetectionResult,
    WorldLabel,
)

LANDING_PATH = "combat_effects.landing_shadows"
CREEP_PATH = "combat_effects.creeps"
_UNSET = object()


def make_box(
    x_min: float = 0.1,
    y_min: float = 0.2,
    x_max: float = 0.3,
    y_max: float = 0.4,
) -> Box:
    return Box(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def make_candidate(
    target_id: str,
    *,
    label: object = WorldLabel.ENEMY,
    score: object = 0.75,
    parent_id: str | None = None,
    box: object = _UNSET,
    mask_ref: str | None = None,
) -> TargetCandidate:
    return TargetCandidate(
        target_ref=TargetRef(target_id=target_id, parent_target_id=parent_id),
        box=make_box() if box is _UNSET else box,
        detector_label=label,
        mask_ref=mask_ref,
        score=score,
    )


class WorldLabelTests(unittest.TestCase):
    def test_world_label_has_exactly_19_fixed_values(self) -> None:
        expected = [
            "player",
            "familiar",
            "enemy",
            "boss",
            "boss_part",
            "neutral",
            "obstacle",
            "mechanism",
            "pickup",
            "chest",
            "pedestal_item",
            "interactable",
            "prop",
            "projectile",
            "beam_or_melee",
            "bomb",
            "area_effect",
            "environmental_effect",
            "indicator",
        ]
        self.assertEqual([member.value for member in WorldLabel], expected)
        self.assertEqual(len(WorldLabel), 19)
        self.assertEqual(WorldLabel.INDICATOR.value, "indicator")

    def test_target_candidate_legacy_construction_without_score(self) -> None:
        candidate = TargetCandidate(
            target_ref=TargetRef("legacy"),
            box=make_box(),
            detector_label="enemy",
            mask_ref="mask-handle",
        )
        self.assertIsNone(candidate.score)


class WorldDetectionResultTests(unittest.TestCase):
    def test_complete_world_detection_result_example(self) -> None:
        candidates = (
            make_candidate(
                "boss-1",
                label=WorldLabel.BOSS,
                score=0.98,
                box=make_box(0.3, 0.3, 0.7, 0.7),
            ),
            make_candidate(
                "boss-part-1",
                label=WorldLabel.BOSS_PART,
                score=0.81,
                parent_id="boss-1",
                box=make_box(0.35, 0.3, 0.45, 0.4),
            ),
            make_candidate(
                "enemy-1",
                label=WorldLabel.ENEMY,
                score=0.73,
                box=make_box(0.1, 0.5, 0.2, 0.65),
                mask_ref="internal-enemy-mask",
            ),
            make_candidate(
                "unknown-1",
                label=None,
                score=0.4,
                box=make_box(0.8, 0.1, 0.9, 0.2),
            ),
        )
        landing_shadows = TaskResult(
            request_id="req-landing-shadows",
            status=TaskStatus.OK,
            fragments=(
                RecognizedFragment(
                    output_path=LANDING_PATH,
                    payload=[
                        {
                            "box": {
                                "x_min": 0.2,
                                "y_min": 0.6,
                                "x_max": 0.3,
                                "y_max": 0.7,
                            }
                        }
                    ],
                ),
            ),
        )
        creeps = TaskResult(
            request_id="req-creeps",
            status=TaskStatus.OK,
            fragments=(
                RecognizedFragment(
                    output_path=CREEP_PATH,
                    payload=[
                        {
                            "kind": "red",
                            "box": {
                                "x_min": 0.0,
                                "y_min": 0.0,
                                "x_max": 1.0,
                                "y_max": 0.1,
                            },
                            "mask": {
                                "width": 10,
                                "height": 10,
                                "counts": [0, 10, 90],
                            },
                        }
                    ],
                ),
            ),
        )
        result = WorldDetectionResult(
            frame_id=42,
            candidate_status=TaskStatus.OK,
            candidates=candidates,
            landing_shadows=landing_shadows,
            creeps=creeps,
            issues=(ModuleIssue(code="demo", message="internal example issue"),),
        )

        self.assertEqual(result.frame_id, 42)
        self.assertEqual(result.candidate_status, TaskStatus.OK)
        self.assertEqual(len(result.candidates), 4)
        self.assertEqual(result.landing_shadows.fragments[0].output_path, LANDING_PATH)
        self.assertEqual(result.creeps.fragments[0].output_path, CREEP_PATH)
        self.assertEqual(result.issues[0].code, "demo")


if __name__ == "__main__":
    unittest.main()

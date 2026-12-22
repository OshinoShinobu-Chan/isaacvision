"""Contract tests for the world model output schema and example.

Runs JSON Schema checks plus creep pixel-mask reference-decoder semantics.
Missing examples or wrong protocol versions fail instead of skipping.

Notes:
    Run with ``uv run --no-project --with jsonschema python -m unittest -v
    tests/test_world_output.py``.
"""

from __future__ import annotations

import copy
import json
import math
import unittest
from pathlib import Path
from typing import Any

try:
    import jsonschema
except ImportError:  # pragma: no cover - exercised only without test tooling
    jsonschema = None

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schema" / "model_output.schema.json"
EXAMPLE_PATH = ROOT / "docs" / "architecture" / "world_detection" / "world_output.json"

SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
SCHEMA_VALIDATOR = jsonschema.Draft7Validator(SCHEMA) if jsonschema is not None else None

_UNIT_BOX = {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}
_FACINGS = [
    "up",
    "up_right",
    "right",
    "down_right",
    "down",
    "down_left",
    "left",
    "up_left",
]
_ACTION_PHASES = ["neutral", "windup", "attack", "recovery", "hurt"]
_STATE_VALUES = ["idle", "active", "inactive", "transition"]
_CARD_IDS_BY_KIND = {
    "card": (1, 31, 42, 48, 51, 54, 56, 77, 79, 80),
    "rune": (32, 41, 55),
    "pocket_item": (49, 50, 78),
    "soul_stone": (81, 97),
}
_INVALID_CARD_IDS_BY_KIND = {
    "card": (0, 32, 41, 49, 55, 78, 81, 98),
    "rune": (0, 31, 42, 49, 78, 81, 98),
    "pocket_item": (0, 31, 32, 41, 48, 51, 55, 77, 79, 81, 98),
    "soul_stone": (0, 31, 32, 49, 78, 80, 98),
}
_FAMILIAR_CHARGE_IDS = (80, 61, 108, 230, 87, 125, 62)


class _MaskSemanticError(ValueError):
    """Raised when a creep pixel mask violates semantic contract rules."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise _MaskSemanticError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_box_shape(box: Any) -> None:
    _require(isinstance(box, dict), "box must be an object")
    keys = {"x_min", "y_min", "x_max", "y_max"}
    _require(set(box) == keys, f"box keys must be {sorted(keys)}")
    for key in keys:
        value = box[key]
        _require(_is_number(value), f"box.{key} must be a finite number")
        _require(0.0 <= value <= 1.0, f"box.{key} must be within [0, 1]")
    _require(box["x_min"] < box["x_max"], "box must have positive width: x_min < x_max")
    _require(box["y_min"] < box["y_max"], "box must have positive height: y_min < y_max")


def _assert_boxes_match(got: dict[str, Any], expected: dict[str, Any]) -> None:
    _validate_box_shape(got)
    for key in ("x_min", "y_min", "x_max", "y_max"):
        _require(
            math.isclose(float(got[key]), float(expected[key]), rel_tol=0.0, abs_tol=1e-9),
            f"box.{key}={got[key]!r} does not match tight pixel boundary {expected[key]!r}",
        )


def _decode_mask(mask: Any) -> tuple[int, int, set[tuple[int, int]], dict[str, float]]:
    """Reference decoder for the row-major run-length creep mask."""
    _require(isinstance(mask, dict), "mask must be an object or null")
    _require(
        set(mask) == {"width", "height", "counts"},
        "mask must contain exactly width, height, counts",
    )
    width = mask["width"]
    height = mask["height"]
    counts = mask["counts"]
    _require(_is_int(width) and width >= 1, "mask.width must be a positive integer")
    _require(_is_int(height) and height >= 1, "mask.height must be a positive integer")
    _require(isinstance(counts, list) and len(counts) >= 2, "counts needs at least 2 runs")

    for index, count in enumerate(counts):
        _require(_is_int(count), f"counts[{index}] must be an integer")
        if index == 0:
            _require(count >= 0, "first background run may be 0 but not negative")
        else:
            _require(count >= 1, "subsequent runs must be positive")

    total = width * height
    _require(sum(counts) == total, f"counts sum must equal width*height={total}")

    foreground_cells: list[int] = []
    position = 0
    for index, count in enumerate(counts):
        if index % 2 == 1:
            foreground_cells.extend(range(position, position + count))
        position += count
    _require(position == total, "decoded run length must cover the full frame")
    _require(bool(foreground_cells), "foreground must be non-empty")

    cells = {(index % width, index // width) for index in foreground_cells}
    seed = next(iter(cells))
    seen = {seed}
    stack = [seed]
    while stack:
        x, y = stack.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                neighbor = (x + dx, y + dy)
                if neighbor in cells and neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
    _require(len(seen) == len(cells), "foreground must be one 8-connected component")

    xs = [x for x, _ in cells]
    ys = [y for _, y in cells]
    tight_box = {
        "x_min": min(xs) / width,
        "y_min": min(ys) / height,
        "x_max": (max(xs) + 1) / width,
        "y_max": (max(ys) + 1) / height,
    }
    return width, height, cells, tight_box


def _validate_creep_item(item: Any) -> tuple[int, int, set[tuple[int, int]]] | None:
    _require(isinstance(item, dict), "creep item must be an object")
    _require("mask" in item, "creep item requires mask")
    _require("box" in item, "creep item requires box")
    mask = item["mask"]
    box = item["box"]
    if mask is None:
        if box is not None:
            _validate_box_shape(box)
        return None

    _require(box is not None, "non-null mask requires a non-null box")
    width, height, cells, tight_box = _decode_mask(mask)
    _assert_boxes_match(box, tight_box)
    return width, height, cells


def _validate_creeps_semantics(creeps: Any) -> None:
    """Validate all creep masks, tight boxes, frame size, and merge rules."""
    if creeps is None:
        return
    _require(isinstance(creeps, list), "creeps must be an array or null")
    decoded: list[tuple[int, Any, set[tuple[int, int]]]] = []
    frame_size: tuple[int, int] | None = None
    for index, item in enumerate(creeps):
        result = _validate_creep_item(item)
        if result is None:
            continue
        width, height, cells = result
        if frame_size is None:
            frame_size = (width, height)
        else:
            _require(
                (width, height) == frame_size,
                f"creeps[{index}] mask resolution differs from full input frame {frame_size}",
            )
        decoded.append((index, item.get("kind"), cells))

    for left in range(len(decoded)):
        index_a, kind_a, cells_a = decoded[left]
        for right in range(left + 1, len(decoded)):
            index_b, kind_b, cells_b = decoded[right]
            if kind_a != kind_b:
                continue
            touching = any(
                (x + dx, y + dy) in cells_b
                for x, y in cells_a
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            )
            _require(
                not touching,
                f"creeps[{index_a}] and creeps[{index_b}] have same kind {kind_a!r} "
                "and are 8-adjacent or overlapping; they must be merged",
            )


def _validate_landing_shadows_semantics(shadows: Any) -> None:
    """Validate the unified 8.6 landing-shadow list and its boxes."""
    if shadows is None:
        return
    _require(isinstance(shadows, list), "landing_shadows must be an array or null")
    for index, item in enumerate(shadows):
        _require(
            isinstance(item, dict),
            f"landing_shadows[{index}] must be an object",
        )
        _require(
            set(item) == {"box"},
            f"landing_shadows[{index}] must contain only box",
        )
        box = item["box"]
        if box is not None:
            _validate_box_shape(box)


def _base_document() -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "screen": {"playable": True},
        "hud": None,
        "friendly_units": None,
        "enemy_units": None,
        "neutral_units": None,
        "room": None,
        "scene_objects": None,
        "combat_effects": None,
    }


def _combat_effects_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "projectiles": None,
        "beams_and_melee": None,
        "bombs": None,
        "area_effects": None,
        "creeps": None,
        "environmental_effects": None,
        "landing_shadows": None,
        "indicators": None,
    }
    payload.update(overrides)
    return payload


def _creep_document(creeps: Any) -> dict[str, Any]:
    document = _base_document()
    document["combat_effects"] = _combat_effects_payload(creeps=creeps)
    return document


def _projectile_document(projectiles: Any) -> dict[str, Any]:
    document = _base_document()
    document["combat_effects"] = _combat_effects_payload(projectiles=projectiles)
    return document


def _bomb_document(bombs: Any) -> dict[str, Any]:
    document = _base_document()
    document["combat_effects"] = _combat_effects_payload(bombs=bombs)
    return document


def _indicators_document(indicators: Any) -> dict[str, Any]:
    document = _base_document()
    document["combat_effects"] = _combat_effects_payload(indicators=indicators)
    return document


def _landing_shadows_document(landing_shadows: Any) -> dict[str, Any]:
    document = _base_document()
    document["combat_effects"] = _combat_effects_payload(
        landing_shadows=landing_shadows
    )
    return document


def _enemy_document(enemy_units: Any) -> dict[str, Any]:
    document = _base_document()
    document["enemy_units"] = enemy_units
    return document


def _friendly_units_document(player_units: Any) -> dict[str, Any]:
    document = _base_document()
    document["friendly_units"] = {"player_units": player_units, "familiars": None}
    return document


def _familiar(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "familiar_id": 80,
        "subtype": None,
        "box": copy.deepcopy(_UNIT_BOX),
        "charge_state": "none",
    }
    item.update(overrides)
    return item


def _familiars_document(familiars: Any) -> dict[str, Any]:
    document = _base_document()
    document["friendly_units"] = {
        "player_units": None,
        "familiars": familiars,
    }
    return document


def _room_document(**overrides: Any) -> dict[str, Any]:
    room: dict[str, Any] = {
        "shape": "normal",
        "floor_box": copy.deepcopy(_UNIT_BOX),
        "floor_outline": [
            {"x": 0.0, "y": 0.0},
            {"x": 1.0, "y": 0.0},
            {"x": 1.0, "y": 1.0},
        ],
        "doors": None,
        "entrances": None,
        "room_type_id": 1,
        "functional_decorations": None,
        "water_current_direction": None,
    }
    room.update(overrides)
    document = _base_document()
    document["room"] = room
    return document


def _scene_objects_document(**overrides: Any) -> dict[str, Any]:
    scene_objects: dict[str, Any] = {
        "obstacles": None,
        "mechanisms": None,
        "pickups": None,
        "chests": None,
        "pedestal_items": None,
        "interactables": None,
        "props": None,
    }
    scene_objects.update(overrides)
    document = _base_document()
    document["scene_objects"] = scene_objects
    return document


def _player_unit(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "character_id": 1,
        "role": "main",
        "box": copy.deepcopy(_UNIT_BOX),
        "state": "controllable",
        "flying": False,
        "shielded": False,
        "charge_bars": [],
        "foot_point": {"x": 0.5, "y": 0.6},
        "facing": "down",
        "action_phase": "neutral",
    }
    item.update(overrides)
    return item


def _normal_enemy(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "entity_type": 10,
        "variant": 0,
        "subtype": None,
        "champion": "none",
        "box": copy.deepcopy(_UNIT_BOX),
        "status_effects": [],
        "foot_point": {"x": 0.25, "y": 0.75},
        "facing": "left",
        "action_phase": "windup",
    }
    item.update(overrides)
    return item


def _boss_unit(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "entity_type": 19,
        "variant": 0,
        "subtype": None,
        "boss_variant": "none",
        "box": copy.deepcopy(_UNIT_BOX),
        "status_effects": [],
        "foot_point": {"x": 0.5, "y": 0.5},
        "facing": "right",
        "action_phase": "attack",
        "parts": [],
    }
    item.update(overrides)
    return item


def _boss_part(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "part_type": "attached_part",
        "entity_type": 213,
        "variant": 0,
        "subtype": None,
        "box": copy.deepcopy(_UNIT_BOX),
        "status_effects": [],
        "foot_point": {"x": 0.45, "y": 0.5},
        "facing": "up",
        "action_phase": "attack",
    }
    item.update(overrides)
    return item


def _entrance(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "type": "downstairs",
        "shape": "standard",
        "box": copy.deepcopy(_UNIT_BOX),
        "center": {"x": 0.5, "y": 0.5},
        "state": "idle",
    }
    item.update(overrides)
    return item


def _interactable(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "variant_id": 8,
        "box": copy.deepcopy(_UNIT_BOX),
        "state": "active",
    }
    item.update(overrides)
    return item


def _price(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": "coins",
        "coins": 5,
        "hearts": None,
        "soul_hearts": None,
        "three_soul_icon": False,
    }
    item.update(overrides)
    return item


def _pedestal_item(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "item_id": 1,
        "pickup": None,
        "price": _price(),
        "box": copy.deepcopy(_UNIT_BOX),
    }
    item.update(overrides)
    return item


def _pickup_info(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": "card",
        "subtype": None,
        "card_id": 1,
        "pill": None,
        "trinket": None,
    }
    item.update(overrides)
    return item


def _pickup(**overrides: Any) -> dict[str, Any]:
    item = _pickup_info()
    item["box"] = copy.deepcopy(_UNIT_BOX)
    item.update(overrides)
    return item


def _indicator(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": "line",
        "box": copy.deepcopy(_UNIT_BOX),
        "start": {"x": 0.1, "y": 0.2},
        "end": {"x": 0.8, "y": 0.9},
    }
    item.update(overrides)
    return item


def _format_errors(errors: list[Any]) -> str:
    return "; ".join(
        f"{'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
        for error in errors[:5]
    )


@unittest.skipUnless(jsonschema is not None, "jsonschema test tooling is unavailable")
class Draft7SchemaTests(unittest.TestCase):
    """Check draft-07 use and meta-schema validity.

    Notes:
        Independent of the finalized protocol version.

    Attributes:
        None.
    """

    def test_schema_is_draft7_and_meta_schema_valid(self) -> None:
        self.assertIsInstance(SCHEMA, dict)
        self.assertEqual(SCHEMA.get("$schema"), "http://json-schema.org/draft-07/schema#")
        jsonschema.Draft7Validator.check_schema(SCHEMA)


class WorldOutputSchemaTests(unittest.TestCase):
    """Validate expressible structural boundaries of the 2.0 schema.

    Notes:
        Semantic mask rules are covered by reference decoding, not JSON Schema.

    Attributes:
        None.
    """

    def _assert_valid(self, document: dict[str, Any]) -> None:
        errors = list(SCHEMA_VALIDATOR.iter_errors(document))
        self.assertEqual(errors, [], _format_errors(errors))

    def _assert_invalid(self, document: dict[str, Any]) -> None:
        errors = list(SCHEMA_VALIDATOR.iter_errors(document))
        self.assertTrue(errors, "expected schema validation failure")

    def test_version_is_2_0_and_minimal_document_is_valid(self) -> None:
        self.assertEqual(SCHEMA["properties"]["schema_version"]["const"], "2.0")
        self._assert_valid(_base_document())
        wrong_version = _base_document()
        wrong_version["schema_version"] = "1.8"
        self._assert_invalid(wrong_version)

    def test_landing_shadows_is_required_combat_effect_and_one_class(self) -> None:
        valid_variants: list[Any] = [None, [], [{"box": None}]]
        for shadows in valid_variants:
            with self.subTest(shadows=shadows):
                self._assert_valid(_landing_shadows_document(copy.deepcopy(shadows)))

        self._assert_valid(
            _landing_shadows_document([{"box": copy.deepcopy(_UNIT_BOX)}, {"box": None}])
        )
        self._assert_valid(_enemy_document({"normal_enemies": None, "bosses": None}))

        missing_shadows = _base_document()
        missing_shadows["combat_effects"] = {
            "projectiles": None,
            "beams_and_melee": None,
            "bombs": None,
            "area_effects": None,
            "creeps": None,
            "environmental_effects": None,
            "indicators": None,
        }
        invalid_shadows: list[Any] = [
            {},
            [None],
            [{}],
            [{"box": None, "entity_type": 10}],
            [{"box": None, "source": "enemy"}],
            [{"box": None, "kind": "enemy"}],
            [{"box": {"x_min": 0.0, "y_min": 0.0}}],
            [{"box": {"x_min": 0.0, "y_min": 0.0, "x_max": 1.01, "y_max": 1.0}}],
        ]
        self._assert_invalid(missing_shadows)
        for shadows in invalid_shadows:
            with self.subTest(shadows=shadows):
                self._assert_invalid(_landing_shadows_document(copy.deepcopy(shadows)))

        old_location = _enemy_document(
            {
                "normal_enemies": None,
                "bosses": None,
                "landing_shadows": [{"box": copy.deepcopy(_UNIT_BOX)}],
            }
        )
        self._assert_invalid(old_location)

    def test_creep_mask_schema_shape_and_box_dependency(self) -> None:
        valid_mask = {"width": 2, "height": 2, "counts": [1, 2, 1]}
        valid_items = [
            (None, None),
            (None, copy.deepcopy(_UNIT_BOX)),
            (valid_mask, copy.deepcopy(_UNIT_BOX)),
        ]
        self._assert_valid(_creep_document(None))
        self._assert_valid(_creep_document([]))
        for mask, box in valid_items:
            item = {"kind": "red", "box": box, "mask": mask}
            with self.subTest(item=item):
                self._assert_valid(_creep_document([item]))

        missing_mask = [
            {"kind": "red", "box": _UNIT_BOX},
        ]
        invalid_items = [
            {"kind": "red", "box": _UNIT_BOX, "mask": 1},
            {"kind": "red", "box": _UNIT_BOX, "mask": {}},
            {"kind": "red", "box": _UNIT_BOX, "mask": {"width": 2, "height": 2}},
            {"kind": "red", "box": _UNIT_BOX, "mask": {"width": 2, "counts": [0, 4]}},
            {"kind": "red", "box": _UNIT_BOX, "mask": {"height": 2, "counts": [0, 4]}},
            {
                "kind": "red",
                "box": _UNIT_BOX,
                "mask": {"width": 2, "height": 2, "counts": "04"},
            },
            {
                "kind": "red",
                "box": _UNIT_BOX,
                "mask": {"width": 2, "height": 2, "counts": [0, 4], "extra": 0},
            },
            {
                "kind": "red",
                "box": _UNIT_BOX,
                "mask": {"width": 0, "height": 2, "counts": [0, 0]},
            },
            {
                "kind": "red",
                "box": _UNIT_BOX,
                "mask": {"width": 2, "height": -1, "counts": [0, 0]},
            },
            {
                "kind": "red",
                "box": _UNIT_BOX,
                "mask": {"width": "2", "height": 2, "counts": [0, 4]},
            },
            {
                "kind": "red",
                "box": _UNIT_BOX,
                "mask": {"width": 2.5, "height": 2, "counts": [0, 5]},
            },
            {"kind": "red", "box": None, "mask": valid_mask},
        ]
        for item in missing_mask + invalid_items:
            with self.subTest(item=item):
                self._assert_invalid(_creep_document([item]))

    def test_unknown_projectile_and_creep_identity_keeps_geometry_without_source_fields(
        self,
    ) -> None:
        unknown_projectile = {
            "kind": None,
            "variant": None,
            "box": copy.deepcopy(_UNIT_BOX),
        }
        self._assert_valid(
            _projectile_document([{"kind": None, "variant": None, "box": None}])
        )
        self._assert_valid(_projectile_document([copy.deepcopy(unknown_projectile)]))

        unknown_mask = {"width": 2, "height": 2, "counts": [1, 2, 1]}
        unknown_creep = {
            "kind": None,
            "box": copy.deepcopy(_UNIT_BOX),
            "mask": unknown_mask,
        }
        self._assert_valid(_creep_document([copy.deepcopy(unknown_creep)]))

        forbidden_extras = (
            ("source", "player"),
            ("faction", "enemy"),
            ("team", "enemy"),
            ("enemy", True),
            ("ally", False),
            ("damage", 1),
        )
        for field, value in forbidden_extras:
            projectile = copy.deepcopy(unknown_projectile)
            projectile[field] = value
            creep = copy.deepcopy(unknown_creep)
            creep[field] = value
            shadow = {"box": copy.deepcopy(_UNIT_BOX), field: value}
            with self.subTest(field=field, target="projectile"):
                self._assert_invalid(_projectile_document([projectile]))
            with self.subTest(field=field, target="creep"):
                self._assert_invalid(_creep_document([creep]))
            with self.subTest(field=field, target="landing_shadow"):
                self._assert_invalid(_landing_shadows_document([shadow]))

    def test_stone_boss_health_bar_independent_example(self) -> None:
        document = _base_document()
        document["hud"] = {
            "health": None,
            "active_items": None,
            "pocket": None,
            "held_items": None,
            "resources": None,
            "passive_items": None,
            "boss_health_bar": {
                "visible": True,
                "style": "stone",
                "position": "bottom",
                "fill": None,
                "wave_current": 3,
                "wave_total": 6,
            },
        }
        self._assert_valid(document)

    def test_unit_motion_fields_are_required_and_enumerated(self) -> None:
        targets = [
            (
                "player",
                _player_unit,
                lambda item: _friendly_units_document([item]),
            ),
            (
                "normal_enemy",
                _normal_enemy,
                lambda item: _enemy_document(
                    {"normal_enemies": [item], "bosses": None}
                ),
            ),
            (
                "boss",
                _boss_unit,
                lambda item: _enemy_document(
                    {"normal_enemies": None, "bosses": [item]}
                ),
            ),
            (
                "boss_part",
                _boss_part,
                lambda item: _enemy_document(
                    {
                        "normal_enemies": None,
                        "bosses": [_boss_unit(parts=[item])],
                    }
                ),
            ),
        ]
        for name, factory, build_document in targets:
            with self.subTest(target=name, variant="default"):
                self._assert_valid(build_document(factory()))
            with self.subTest(target=name, variant="nullable"):
                self._assert_valid(
                    build_document(
                        factory(
                            foot_point=None,
                            facing=None,
                            action_phase=None,
                        )
                    )
                )
            for facing in _FACINGS:
                with self.subTest(target=name, facing=facing):
                    self._assert_valid(build_document(factory(facing=facing)))
            for phase in _ACTION_PHASES:
                with self.subTest(target=name, action_phase=phase):
                    self._assert_valid(build_document(factory(action_phase=phase)))
            for field in ("foot_point", "facing", "action_phase"):
                item = factory()
                del item[field]
                with self.subTest(target=name, missing=field):
                    self._assert_invalid(build_document(item))
            invalid_overrides = [
                ("foot_point", {"x": 1.2, "y": 0.5}),
                ("foot_point", {"x": 0.5}),
                ("foot_point", {"x": 0.5, "y": 0.5, "z": 0.0}),
                ("facing", "north"),
                ("action_phase", "idle"),
            ]
            for field, value in invalid_overrides:
                with self.subTest(target=name, invalid_field=field, value=value):
                    self._assert_invalid(build_document(factory(**{field: value})))

    def test_entrance_and_interactable_state_are_required_and_enumerated(
        self,
    ) -> None:
        for state in [*_STATE_VALUES, None]:
            with self.subTest(target="entrance", state=state):
                self._assert_valid(
                    _room_document(entrances=[_entrance(state=state)])
                )
            with self.subTest(target="interactable", state=state):
                self._assert_valid(
                    _scene_objects_document(
                        interactables=[_interactable(state=state)]
                    )
                )

        targets = [
            (
                "entrance",
                _entrance,
                lambda item: _room_document(entrances=[item]),
            ),
            (
                "interactable",
                _interactable,
                lambda item: _scene_objects_document(interactables=[item]),
            ),
        ]
        for name, factory, build_document in targets:
            missing = factory()
            del missing["state"]
            with self.subTest(target=name, variant="missing"):
                self._assert_invalid(build_document(missing))
            for state in ("open", "closed"):
                with self.subTest(target=name, state=state):
                    self._assert_invalid(build_document(factory(state=state)))

    def test_price_three_soul_icon_semantics(self) -> None:
        valid_prices = [
            _price(kind="coins", coins=5, three_soul_icon=False),
            _price(kind="hearts", coins=None, hearts=1, three_soul_icon=False),
            _price(
                kind="soul_hearts",
                coins=None,
                soul_hearts=1,
                three_soul_icon=False,
            ),
            _price(
                kind="soul_hearts",
                coins=None,
                soul_hearts=3,
                three_soul_icon=True,
            ),
            _price(kind="free_heart", coins=None, three_soul_icon=True),
            _price(kind=None, coins=None, three_soul_icon=True),
            _price(kind=None, coins=None, three_soul_icon=None),
        ]
        for price in valid_prices:
            with self.subTest(valid=price):
                self._assert_valid(
                    _scene_objects_document(
                        pedestal_items=[_pedestal_item(price=copy.deepcopy(price))]
                    )
                )

        missing_icon = _price()
        del missing_icon["three_soul_icon"]
        invalid_prices = [
            missing_icon,
            _price(kind="free_heart", coins=None, three_soul_icon=False),
            _price(kind="free_heart", coins=None, three_soul_icon=None),
            _price(
                kind="soul_hearts",
                coins=None,
                soul_hearts=3,
                three_soul_icon=False,
            ),
            _price(
                kind="soul_hearts",
                coins=None,
                soul_hearts=3,
                three_soul_icon=None,
            ),
            _price(
                kind="soul_hearts",
                coins=None,
                soul_hearts=1,
                three_soul_icon=True,
            ),
            _price(kind="coins", coins=5, three_soul_icon=True),
            _price(three_soul_icon="yes"),
        ]
        for price in invalid_prices:
            with self.subTest(invalid=price):
                self._assert_invalid(
                    _scene_objects_document(
                        pedestal_items=[_pedestal_item(price=copy.deepcopy(price))]
                    )
                )

    def test_indicators_are_required_with_endpoint_rules(self) -> None:
        missing_indicators = _base_document()
        missing_indicators["combat_effects"] = _combat_effects_payload()
        del missing_indicators["combat_effects"]["indicators"]
        self._assert_invalid(missing_indicators)

        valid_indicators = [
            None,
            [],
            [_indicator()],
            [_indicator(kind="target", start=None, end=None)],
            [_indicator(kind=None, box=None, start=None, end=None)],
        ]
        for indicators in valid_indicators:
            with self.subTest(indicators=indicators):
                self._assert_valid(_indicators_document(copy.deepcopy(indicators)))

        invalid_indicators: list[Any] = [
            [None],
            [{}],
            [_indicator(kind="circle")],
            [_indicator(kind="ring", start=None, end=None)],
            [_indicator(kind="target", start=None, end={"x": 0.8, "y": 0.9})],
            [_indicator(kind=None, start={"x": 0.1, "y": 0.2}, end=None)],
            [_indicator(start={"x": 1.2, "y": 0.2})],
        ]
        for field in ("kind", "box", "start", "end"):
            item = _indicator()
            del item[field]
            invalid_indicators.append([item])
        extra_field = _indicator()
        extra_field["source"] = "enemy"
        invalid_indicators.append([extra_field])
        for indicators in invalid_indicators:
            with self.subTest(indicators=indicators):
                self._assert_invalid(_indicators_document(copy.deepcopy(indicators)))

    def test_bombs_flashing_is_required_and_nullable(self) -> None:
        valid_bombs = [
            None,
            [],
            [{"kind": "bomb", "box": copy.deepcopy(_UNIT_BOX), "flashing": True}],
            [{"kind": "bomb", "box": None, "flashing": False}],
            [{"kind": None, "box": None, "flashing": None}],
        ]
        for bombs in valid_bombs:
            with self.subTest(valid=bombs):
                self._assert_valid(_bomb_document(copy.deepcopy(bombs)))

        invalid_bombs = [
            [{"kind": "bomb", "box": copy.deepcopy(_UNIT_BOX)}],
            [
                {
                    "kind": "bomb",
                    "box": copy.deepcopy(_UNIT_BOX),
                    "flashing": "true",
                }
            ],
            [
                {
                    "kind": "bomb",
                    "box": copy.deepcopy(_UNIT_BOX),
                    "flashing": 1,
                }
            ],
        ]
        for bombs in invalid_bombs:
            with self.subTest(invalid=bombs):
                self._assert_invalid(_bomb_document(copy.deepcopy(bombs)))

    def test_projectile_variant_10_excluded_for_projectile_only(self) -> None:
        for variant in (0, 9, 11, 16):
            with self.subTest(kind="projectile", variant=variant):
                self._assert_valid(
                    _projectile_document(
                        [
                            {
                                "kind": "projectile",
                                "variant": variant,
                                "box": copy.deepcopy(_UNIT_BOX),
                            }
                        ]
                    )
                )
        self._assert_valid(
            _projectile_document(
                [{"kind": "projectile", "variant": None, "box": None}]
            )
        )
        self._assert_invalid(
            _projectile_document(
                [
                    {
                        "kind": "projectile",
                        "variant": 10,
                        "box": copy.deepcopy(_UNIT_BOX),
                    }
                ]
            )
        )
        self._assert_valid(
            _projectile_document(
                [
                    {
                        "kind": "tear",
                        "variant": 10,
                        "box": copy.deepcopy(_UNIT_BOX),
                    }
                ]
            )
        )

    def test_room_water_current_and_room_types(self) -> None:
        for direction in ("none", "up", "down", "left", "right", None):
            with self.subTest(direction=direction):
                self._assert_valid(
                    _room_document(water_current_direction=direction)
                )
        for direction in (
            "up_left",
            "up_right",
            "down_left",
            "down_right",
            "north",
        ):
            with self.subTest(invalid_direction=direction):
                self._assert_invalid(
                    _room_document(water_current_direction=direction)
                )
        for room_type in (1, 25, 26, None):
            with self.subTest(room_type=room_type):
                self._assert_valid(_room_document(room_type_id=room_type))
        for room_type in (0, 30):
            with self.subTest(invalid_room_type=room_type):
                self._assert_invalid(_room_document(room_type_id=room_type))

    def test_status_effects_exclude_overlapping_burn_poison_fear(self) -> None:
        def status_document(status_effects: Any) -> dict[str, Any]:
            return _enemy_document(
                {
                    "normal_enemies": [
                        _normal_enemy(
                            status_effects=copy.deepcopy(status_effects)
                        )
                    ],
                    "bosses": None,
                }
            )

        valid_effects: list[Any] = [
            None,
            [],
            ["burn"],
            ["poison"],
            ["fear"],
            ["burn", "frozen"],
            ["poison", "frozen", "bleed"],
            ["fear", "petrified"],
            ["charm", "confusion", "slow", "chained", "baited", "magnetized"],
        ]
        for effects in valid_effects:
            with self.subTest(valid_effects=effects):
                self._assert_valid(status_document(effects))

        for left, right in (
            ("burn", "poison"),
            ("burn", "fear"),
            ("poison", "fear"),
        ):
            for effects in ([left, right], [right, left]):
                with self.subTest(mutually_exclusive=effects):
                    self._assert_invalid(status_document(effects))

        self._assert_invalid(status_document(["burn", "poison", "fear"]))

    def test_pickup_and_pickup_info_card_ids_follow_kind_ranges(self) -> None:
        for kind, valid_ids in _CARD_IDS_BY_KIND.items():
            for card_id in (*valid_ids, None):
                with self.subTest(target="pickup", kind=kind, card_id=card_id):
                    self._assert_valid(
                        _scene_objects_document(
                            pickups=[_pickup(kind=kind, card_id=card_id)]
                        )
                    )
                with self.subTest(
                    target="pickup_info", kind=kind, card_id=card_id
                ):
                    self._assert_valid(
                        _scene_objects_document(
                            pedestal_items=[
                                _pedestal_item(
                                    item_id=None,
                                    pickup=_pickup_info(
                                        kind=kind, card_id=card_id
                                    ),
                                )
                            ]
                        )
                    )

            for card_id in _INVALID_CARD_IDS_BY_KIND[kind]:
                with self.subTest(
                    target="pickup",
                    kind=kind,
                    invalid_card_id=card_id,
                ):
                    self._assert_invalid(
                        _scene_objects_document(
                            pickups=[_pickup(kind=kind, card_id=card_id)]
                        )
                    )
                with self.subTest(
                    target="pickup_info",
                    kind=kind,
                    invalid_card_id=card_id,
                ):
                    self._assert_invalid(
                        _scene_objects_document(
                            pedestal_items=[
                                _pedestal_item(
                                    item_id=None,
                                    pickup=_pickup_info(
                                        kind=kind, card_id=card_id
                                    ),
                                )
                            ]
                        )
                    )

    def test_body_segment_identity_fields_are_null(self) -> None:
        def part_document(part: dict[str, Any]) -> dict[str, Any]:
            return _enemy_document(
                {
                    "normal_enemies": None,
                    "bosses": [_boss_unit(parts=[part])],
                }
            )

        segment = _boss_part(
            part_type="body_segment",
            entity_type=None,
            variant=None,
            subtype=None,
        )
        self._assert_valid(part_document(copy.deepcopy(segment)))
        self._assert_valid(part_document(_boss_part()))

        for field, value in (
            ("entity_type", 213),
            ("variant", 0),
            ("subtype", 1),
        ):
            part = copy.deepcopy(segment)
            part[field] = value
            with self.subTest(body_segment_field=field):
                self._assert_invalid(part_document(part))

    def test_familiar_charge_state_fixed_none_for_known_non_charging_variants(
        self,
    ) -> None:
        for familiar_id in _FAMILIAR_CHARGE_IDS:
            for state in ("none", "charging", "full", None):
                with self.subTest(familiar_id=familiar_id, state=state):
                    self._assert_valid(
                        _familiars_document(
                            [
                                _familiar(
                                    familiar_id=familiar_id,
                                    charge_state=state,
                                )
                            ]
                        )
                    )

        for state in ("none", "charging", "full", None):
            with self.subTest(unknown_familiar_id=True, state=state):
                self._assert_valid(
                    _familiars_document(
                        [_familiar(familiar_id=None, charge_state=state)]
                    )
                )

        for familiar_id in (1, 201, 235):
            with self.subTest(familiar_id=familiar_id, state="none"):
                self._assert_valid(
                    _familiars_document(
                        [_familiar(familiar_id=familiar_id, charge_state="none")]
                    )
                )
            for bad_state in ("charging", "full", None):
                with self.subTest(
                    familiar_id=familiar_id, invalid_state=bad_state
                ):
                    self._assert_invalid(
                        _familiars_document(
                            [
                                _familiar(
                                    familiar_id=familiar_id,
                                    charge_state=bad_state,
                                )
                            ]
                        )
                    )


class CreepMaskSemanticsTests(unittest.TestCase):
    """Reference-decoder semantic tests for independent creep mask rules.

    Notes:
        Covers run sums, connectivity, tight boxes, frame size, and merge rules.

    Attributes:
        None.
    """

    @staticmethod
    def _mask(width: int, height: int, counts: list[Any]) -> dict[str, Any]:
        return {"width": width, "height": height, "counts": counts}

    @staticmethod
    def _box(x_min: float, y_min: float, x_max: float, y_max: float) -> dict[str, float]:
        return {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}

    def _item(
        self,
        kind: Any,
        box: Any,
        mask: Any,
    ) -> dict[str, Any]:
        return {"kind": kind, "box": box, "mask": mask}

    def test_decoder_handles_hole_all_foreground_and_boundaries(self) -> None:
        ring = self._mask(3, 3, [0, 4, 1, 4])
        width, height, cells, tight = _decode_mask(ring)
        self.assertEqual((width, height), (3, 3))
        self.assertEqual(
            cells,
            {(x, y) for y in range(3) for x in range(3) if (x, y) != (1, 1)},
        )
        self.assertEqual(tight, self._box(0.0, 0.0, 1.0, 1.0))
        _validate_creeps_semantics(
            [self._item("red", self._box(0.0, 0.0, 1.0, 1.0), ring)]
        )

        for width, height in ((1, 1), (2, 3), (4, 4)):
            mask = self._mask(width, height, [0, width * height])
            _, _, cells, tight = _decode_mask(mask)
            self.assertEqual(len(cells), width * height)
            self.assertEqual(tight, self._box(0.0, 0.0, 1.0, 1.0))

        bottom_right = self._mask(3, 2, [5, 1])
        _, _, cells, tight = _decode_mask(bottom_right)
        self.assertEqual(cells, {(2, 1)})
        self.assertEqual(tight, self._box(2 / 3, 1 / 2, 1.0, 1.0))
        _validate_creeps_semantics(
            [self._item("blue", self._box(2 / 3, 1 / 2, 1.0, 1.0), bottom_right)]
        )

        top_left = self._mask(3, 2, [0, 1, 5])
        _, _, cells, tight = _decode_mask(top_left)
        self.assertEqual(cells, {(0, 0)})
        self.assertEqual(tight, self._box(0.0, 0.0, 1 / 3, 1 / 2))

    def test_decoder_is_row_major_x_fast_and_cross_row_continuous(self) -> None:
        vertical = self._mask(3, 2, [1, 1, 2, 1, 1])
        _, _, cells, tight = _decode_mask(vertical)
        self.assertEqual(cells, {(1, 0), (1, 1)})
        self.assertEqual(tight, self._box(1 / 3, 0.0, 2 / 3, 1.0))

        top_right = self._mask(3, 2, [2, 1, 3])
        _, _, cells, tight = _decode_mask(top_right)
        self.assertEqual(cells, {(2, 0)})
        self.assertEqual(tight, self._box(2 / 3, 0.0, 1.0, 1 / 2))

        diagonal = self._mask(2, 2, [0, 1, 2, 1])
        _, _, cells, tight = _decode_mask(diagonal)
        self.assertEqual(cells, {(0, 0), (1, 1)})
        self.assertEqual(tight, self._box(0.0, 0.0, 1.0, 1.0))

    def test_decoder_uses_each_frame_resolution(self) -> None:
        cases = [
            (1, 1, [0, 1], self._box(0.0, 0.0, 1.0, 1.0)),
            (4, 4, [15, 1], self._box(3 / 4, 3 / 4, 1.0, 1.0)),
            (8, 8, [0, 64], self._box(0.0, 0.0, 1.0, 1.0)),
            (5, 3, [7, 1, 7], self._box(2 / 5, 1 / 3, 3 / 5, 2 / 3)),
        ]
        for width, height, counts, expected_box in cases:
            mask = self._mask(width, height, counts)
            _, _, _, tight = _decode_mask(mask)
            with self.subTest(width=width, height=height):
                self.assertEqual(tight, expected_box)
                _validate_creeps_semantics([self._item("green", expected_box, mask)])

    def test_semantic_rejects_bad_counts_width_height(self) -> None:
        bad_masks = [
            self._mask(0, 1, [0, 0]),
            self._mask(1, 0, [0, 0]),
            self._mask(-1, 2, [0, 2]),
            self._mask(2, -2, [0, 4]),
            self._mask("2", 2, [0, 4]),
            self._mask(2, 2, []),
            self._mask(2, 2, [4]),
            self._mask(2, 2, [-1, 5]),
            self._mask(2, 2, [1, 0, 3]),
            self._mask(2, 2, [0, 4, 0]),
            self._mask(2, 2, [0, 2, -1, 3]),
            self._mask(2, 2, [0, 3]),
            self._mask(2, 2, [0, 5]),
            self._mask(2, 2, [0, 1.5, 2.5]),
            self._mask(2, 2, [True, 3]),
        ]
        for mask in bad_masks:
            with self.subTest(mask=mask):
                with self.assertRaises(_MaskSemanticError):
                    _decode_mask(mask)

    def test_semantic_rejects_disconnected_foreground(self) -> None:
        disconnected = [
            self._mask(4, 1, [0, 1, 2, 1]),
            self._mask(3, 3, [0, 1, 7, 1]),
        ]
        for mask in disconnected:
            with self.subTest(mask=mask):
                with self.assertRaises(_MaskSemanticError):
                    _decode_mask(mask)

    def test_semantic_requires_tight_box_only_when_mask_present(self) -> None:
        mask = self._mask(2, 2, [0, 1, 3])
        good_box = self._box(0.0, 0.0, 0.5, 0.5)
        _validate_creeps_semantics([self._item("red", good_box, mask)])

        bad_boxes = [
            None,
            self._box(0.0, 0.0, 1.0, 1.0),
            self._box(0.0, 0.25, 0.5, 0.75),
            self._box(0.0, 0.0, 0.75, 0.5),
        ]
        for box in bad_boxes:
            with self.subTest(box=box):
                with self.assertRaises(_MaskSemanticError):
                    _validate_creeps_semantics([self._item("red", box, mask)])

        _validate_creeps_semantics([self._item("red", None, None)])
        _validate_creeps_semantics([self._item("red", copy.deepcopy(_UNIT_BOX), None)])

    def test_semantic_unknown_creep_kind_keeps_mask(self) -> None:
        mask = self._mask(2, 2, [1, 2, 1])
        box = self._box(0.0, 0.0, 1.0, 1.0)
        _validate_creeps_semantics([self._item(None, box, mask)])

    def test_semantic_box_requires_strict_positive_area_for_mask_none_and_shadows(self) -> None:
        valid_box = self._box(0.1, 0.2, 0.4, 0.6)
        _validate_box_shape(valid_box)
        _validate_creeps_semantics([self._item("red", valid_box, None)])
        _validate_landing_shadows_semantics([{"box": None}, {"box": valid_box}])

        bad_boxes = [
            self._box(0.5, 0.1, 0.4, 0.5),
            self._box(0.1, 0.5, 0.5, 0.4),
            self._box(0.25, 0.1, 0.25, 0.5),
            self._box(0.1, 0.25, 0.5, 0.25),
            self._box(0.0, 0.0, 0.0, 1.0),
        ]
        for box in bad_boxes:
            with self.subTest(box=box):
                with self.assertRaises(_MaskSemanticError):
                    _validate_box_shape(box)
                with self.assertRaises(_MaskSemanticError):
                    _validate_creeps_semantics([self._item("red", box, None)])
                with self.assertRaises(_MaskSemanticError):
                    _validate_landing_shadows_semantics([{"box": box}])

        for shadow in (
            {"box": valid_box, "source": "enemy"},
            {"box": valid_box, "kind": "enemy"},
        ):
            with self.subTest(shadow=shadow):
                with self.assertRaises(_MaskSemanticError):
                    _validate_landing_shadows_semantics([shadow])

    def test_cross_item_same_kind_merge_rules(self) -> None:
        cell_00 = self._mask(4, 4, [0, 1, 15])
        cell_00_box = self._box(0.0, 0.0, 0.25, 0.25)
        cell_01 = self._mask(4, 4, [1, 1, 14])
        cell_01_box = self._box(0.25, 0.0, 0.5, 0.25)
        cell_02 = self._mask(4, 4, [2, 1, 13])
        cell_02_box = self._box(0.5, 0.0, 0.75, 0.25)
        cell_11 = self._mask(4, 4, [5, 1, 10])
        cell_11_box = self._box(0.25, 0.25, 0.5, 0.5)

        same_kind_invalid = [
            [
                self._item("red", cell_00_box, cell_00),
                self._item("red", cell_00_box, cell_00),
            ],
            [
                self._item("red", cell_00_box, cell_00),
                self._item("red", cell_01_box, cell_01),
            ],
            [
                self._item("red", cell_00_box, cell_00),
                self._item("red", cell_11_box, cell_11),
            ],
            [
                self._item(None, cell_00_box, cell_00),
                self._item(None, cell_11_box, cell_11),
            ],
        ]
        for items in same_kind_invalid:
            with self.subTest(items=items):
                with self.assertRaises(_MaskSemanticError):
                    _validate_creeps_semantics(copy.deepcopy(items))

        _validate_creeps_semantics(
            [
                self._item("red", cell_00_box, cell_00),
                self._item("red", cell_02_box, cell_02),
            ]
        )
        _validate_creeps_semantics(
            [
                self._item("red", cell_00_box, cell_00),
                self._item("green", cell_00_box, cell_00),
                self._item("blue", cell_11_box, cell_11),
            ]
        )

    def test_semantic_requires_consistent_frame_size(self) -> None:
        items = [
            self._item("red", self._box(0.0, 0.0, 0.5, 0.5), self._mask(2, 2, [0, 1, 3])),
            self._item(
                "green",
                self._box(0.0, 0.0, 0.25, 0.25),
                self._mask(4, 4, [0, 1, 15]),
            ),
        ]
        with self.assertRaises(_MaskSemanticError):
            _validate_creeps_semantics(items)


class WorldOutputExampleTests(unittest.TestCase):
    """Validate the full example against schema and mask semantics.

    Notes:
        Missing example, non-2.0 version, or semantic violations fail, not skip.

    Attributes:
        None.
    """

    def test_full_example_schema_and_creep_semantics(self) -> None:
        self.assertTrue(EXAMPLE_PATH.is_file(), f"missing full example: {EXAMPLE_PATH}")
        example = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(example.get("schema_version"), "2.0")
        self.assertIsInstance(SCHEMA_VALIDATOR, jsonschema.Draft7Validator)
        errors = list(SCHEMA_VALIDATOR.iter_errors(example))
        self.assertEqual(errors, [], _format_errors(errors))
        combat_effects = example.get("combat_effects")
        if combat_effects is not None:
            _validate_creeps_semantics(combat_effects.get("creeps"))
            _validate_landing_shadows_semantics(combat_effects.get("landing_shadows"))
        enemy_units = example.get("enemy_units")
        if enemy_units is not None:
            self.assertNotIn("landing_shadows", enemy_units)


if __name__ == "__main__":
    unittest.main()

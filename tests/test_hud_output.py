"""Draft-07 contract tests for the HUD portion of the model output schema.

The tests exercise the fixed HUD field boundaries with positive and negative
whole-document cases: health groups, the four-slot pocket, active-item charge
rules, ``extra_hud`` per-kind payloads, trinket display metadata, Tainted ???
bomb-line nulling, and boss health bar style/visibility rules.

Notes:
    Run with ``uv run --no-project --with jsonschema python -m unittest
    discover -s tests -v``. The schema version is read from the schema itself so
    these HUD checks stay independent of the protocol version constant.
"""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from typing import Any

try:
    import jsonschema
except ImportError:  # pragma: no cover - exercised only without test tooling
    jsonschema = None

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schema" / "model_output.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
SCHEMA_VALIDATOR = jsonschema.Draft7Validator(SCHEMA) if jsonschema is not None else None

_JSONSCHEMA_REASON = "jsonschema test tooling is unavailable"

_COUNT_EXTRA_HUD_LIMITS = {
    "jar_of_wisps": 12,
    "everything_jar": 12,
    "urn_of_souls": 20,
    "urn_of_souls_belial": 20,
    "jar_of_flies": 20,
    "bag_of_crafting": 8,
    "the_jar": 4,
}
_ACTIVE_EXTRA_HUD_KINDS = (
    "smelter",
    "glowing_hour_glass",
    "glass_cannon",
    "broken_glass_cannon",
    "mama_mega",
    "breath_of_life",
    "flip",
    "moving_box",
)
_KIND_ONLY_EXTRA_HUD_KINDS = (
    "book_of_virtues",
    "book_of_belial",
    "book_of_virtues_with_belial",
)
_ICON_EXTRA_HUD_KINDS = ("d_infinity", "hold")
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


def _format_errors(errors: list[Any]) -> str:
    return "; ".join(
        f"{'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
        for error in errors[:5]
    )


def _base_document() -> dict[str, Any]:
    version = SCHEMA.get("properties", {}).get("schema_version", {}).get("const")
    return {
        "schema_version": version,
        "screen": {"playable": True},
        "hud": None,
        "friendly_units": None,
        "enemy_units": None,
        "neutral_units": None,
        "room": None,
        "scene_objects": None,
        "combat_effects": None,
    }


def _hud_document(hud: dict[str, Any]) -> dict[str, Any]:
    document = _base_document()
    document["hud"] = hud
    return document


def _hud(**overrides: Any) -> dict[str, Any]:
    hud = {
        "health": None,
        "active_items": None,
        "pocket": None,
        "held_items": None,
        "resources": None,
        "passive_items": None,
        "boss_health_bar": None,
    }
    hud.update(overrides)
    return hud


def _heart(kind: str = "red", fill: str = "full") -> dict[str, Any]:
    return {"type": kind, "fill": fill}


def _secondary(**overrides: Any) -> dict[str, Any]:
    secondary = {"hearts": [], "eternal_heart": False, "gold_heart": False}
    secondary.update(overrides)
    return secondary


def _health(**overrides: Any) -> dict[str, Any]:
    health = {
        "visible": True,
        "hearts": [],
        "secondary": None,
        "eternal_heart": False,
        "gold_heart": False,
        "extra_lives": 0,
    }
    health.update(overrides)
    return health


def _pocket_slot(slot: int, **overrides: Any) -> dict[str, Any]:
    item = {
        "slot": slot,
        "present": False,
        "kind": None,
        "item_id": None,
        "card_id": None,
        "card_back": None,
        "rune_back": None,
        "pill": None,
        "charge_mode": None,
        "charge": None,
        "full": None,
        "overcharge": None,
        "extra_hud": None,
    }
    item.update(overrides)
    return item


def _four_empty_pocket_slots() -> list[dict[str, Any]]:
    return [_pocket_slot(index) for index in range(4)]


def _pocket_document(pocket: Any) -> dict[str, Any]:
    return _hud_document(_hud(pocket=pocket))


def _pill(color_id: Any = 1, giant: Any = False) -> dict[str, Any]:
    return {"color_id": color_id, "giant": giant}


def _active_item(**overrides: Any) -> dict[str, Any]:
    item = {
        "slot": "primary",
        "selected": True,
        "item_id": 105,
        "charge_mode": "rooms",
        "charge": None,
        "full": None,
        "overcharge": None,
        "extra_hud": [],
    }
    item.update(overrides)
    return item


def _active_document(items: Any) -> dict[str, Any]:
    return _hud_document(_hud(active_items=items))


def _extra_hud_entry(
    kind: Any,
    *,
    count: Any = None,
    active: Any = None,
    icon_index: Any = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "count": count,
        "active": active,
        "icon_index": icon_index,
    }


def _extra_hud_document(entries: Any) -> dict[str, Any]:
    return _active_document([_active_item(extra_hud=entries)])


def _trinket(
    slot: Any = 0,
    *,
    trinket_id: Any = 166,
    golden: Any = False,
    display_collectible_id: Any = None,
) -> dict[str, Any]:
    return {
        "slot": slot,
        "trinket_id": trinket_id,
        "golden": golden,
        "display_collectible_id": display_collectible_id,
    }


def _held_document(trinkets: Any) -> dict[str, Any]:
    return _hud_document(_hud(held_items={"trinkets": trinkets}))


def _passive_slot(
    slot: Any = 0,
    *,
    present: Any = False,
    collectible_id: Any = None,
    selected: Any = False,
) -> dict[str, Any]:
    return {
        "slot": slot,
        "present": present,
        "collectible_id": collectible_id,
        "selected": selected,
    }


def _passive_document(slots: Any) -> dict[str, Any]:
    return _hud_document(_hud(passive_items={"slots": slots}))


def _poop_slot(
    slot: Any = 0,
    *,
    spell: Any = "poop",
    active: Any = False,
    selected: Any = False,
) -> dict[str, Any]:
    return {
        "slot": slot,
        "spell": spell,
        "active": active,
        "selected": selected,
    }


def _poop_resource() -> dict[str, Any]:
    return {"kind": "poop", "poop_mana": 0, "poop_spell_slots": None}


def _poop_document(slots: Any) -> dict[str, Any]:
    resource = {
        "kind": "poop",
        "poop_mana": 0,
        "poop_spell_slots": slots,
    }
    return _hud_document(_hud(resources=_resources(character_specific=resource)))


def _resources(**overrides: Any) -> dict[str, Any]:
    resources = {
        "coins": 10,
        "bombs": None,
        "keys": 1,
        "golden_key": False,
        "golden_bomb": None,
        "giga_bomb": None,
        "character_specific": None,
    }
    resources.update(overrides)
    return resources


def _resources_document(resources: dict[str, Any]) -> dict[str, Any]:
    return _hud_document(_hud(resources=resources))


def _boss_bar(**overrides: Any) -> dict[str, Any]:
    bar = {
        "visible": True,
        "style": "normal",
        "position": "bottom",
        "fill": 0.5,
        "wave_current": None,
        "wave_total": None,
    }
    bar.update(overrides)
    return bar


def _boss_bar_document(bar: Any) -> dict[str, Any]:
    return _hud_document(_hud(boss_health_bar=bar))


class _HudSchemaTestBase(unittest.TestCase):
    """Shared Draft-07 validation helpers for HUD protocol tests.

    Notes:
        Requires ``jsonschema`` so module-level ``SCHEMA_VALIDATOR`` exists.
        Helpers validate complete documents, including root-level version and
        cross-field schema conditionals.

    Attributes:
        None.
    """

    def _assert_valid(self, document: dict[str, Any]) -> None:
        errors = list(SCHEMA_VALIDATOR.iter_errors(document))
        self.assertEqual(errors, [], _format_errors(errors))

    def _assert_invalid(self, document: dict[str, Any]) -> None:
        errors = list(SCHEMA_VALIDATOR.iter_errors(document))
        self.assertTrue(errors, "expected schema validation failure")


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class HudDraft7SchemaTests(unittest.TestCase):
    """Check that the protocol schema remains draft-07 and meta-schema valid.

    Notes:
        Independent of HUD field values; schema version is intentionally not
        fixed here because HUD tests run against the current protocol upgrade.

    Attributes:
        None.
    """

    def test_schema_is_draft7_and_meta_schema_valid(self) -> None:
        self.assertIsInstance(SCHEMA, dict)
        self.assertEqual(SCHEMA.get("$schema"), "http://json-schema.org/draft-07/schema#")
        jsonschema.Draft7Validator.check_schema(SCHEMA)


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class HealthSchemaTests(_HudSchemaTestBase):
    """Validate heart-slot limits, dual health groups, and hidden health.

    Notes:
        A single health bar keeps ``secondary=null`` and allows up to 24 heart
        slots. A dual bar uses the structured secondary object and caps both
        groups at six visible slots. Hidden health requires every other field
        to be ``null``.

    Attributes:
        None.
    """

    def test_hearts_accepts_24_slots_and_rejects_25(self) -> None:
        twenty_four = _health(hearts=[_heart() for _ in range(24)])
        self._assert_valid(_hud_document(_hud(health=twenty_four)))
        self._assert_valid(_hud_document(_hud(health=_health(hearts=[]))))

        twenty_five = _health(hearts=[_heart() for _ in range(25)])
        self._assert_invalid(_hud_document(_hud(health=twenty_five)))

    def test_secondary_is_required_null_for_single_and_structured_for_dual(self) -> None:
        missing_secondary = _health()
        del missing_secondary["secondary"]
        self._assert_invalid(_hud_document(_hud(health=missing_secondary)))

        single = _health(secondary=None)
        self._assert_valid(_hud_document(_hud(health=single)))

        dual = _health(
            hearts=[_heart("bone", "full")],
            secondary=_secondary(
                hearts=[_heart("soul", "full")],
                eternal_heart=None,
                gold_heart=None,
            ),
        )
        self._assert_valid(_hud_document(_hud(health=dual)))

        for field in ("hearts", "eternal_heart", "gold_heart"):
            broken = _secondary()
            del broken[field]
            with self.subTest(missing_secondary_field=field):
                self._assert_invalid(
                    _hud_document(_hud(health=_health(secondary=broken)))
                )

        extra_secondary = _secondary()
        extra_secondary["extra"] = None
        self._assert_invalid(
            _hud_document(_hud(health=_health(secondary=extra_secondary)))
        )

    def test_dual_groups_are_each_capped_at_six_slots(self) -> None:
        both_six = _health(
            hearts=[_heart("bone", "full") for _ in range(6)],
            secondary=_secondary(hearts=[_heart("soul", "full") for _ in range(6)]),
        )
        self._assert_valid(_hud_document(_hud(health=both_six)))

        primary_seven = _health(
            hearts=[_heart("bone", "full") for _ in range(7)],
            secondary=_secondary(hearts=[_heart("soul", "full")]),
        )
        self._assert_invalid(_hud_document(_hud(health=primary_seven)))

        secondary_seven = _health(
            hearts=[_heart("bone", "full")],
            secondary=_secondary(
                hearts=[_heart("soul", "full") for _ in range(7)]
            ),
        )
        self._assert_invalid(_hud_document(_hud(health=secondary_seven)))

    def test_hidden_health_requires_all_other_fields_null(self) -> None:
        hidden = _health(
            visible=False,
            hearts=None,
            secondary=None,
            eternal_heart=None,
            gold_heart=None,
            extra_lives=None,
        )
        self._assert_valid(_hud_document(_hud(health=hidden)))

        non_null_variants: list[dict[str, Any]] = [
            {"hearts": []},
            {"secondary": _secondary(hearts=None, eternal_heart=None, gold_heart=None)},
            {"eternal_heart": False},
            {"gold_heart": False},
            {"extra_lives": 0},
        ]
        for overrides in non_null_variants:
            health = copy.deepcopy(hidden)
            health.update(overrides)
            with self.subTest(overrides=overrides):
                self._assert_invalid(_hud_document(_hud(health=health)))


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class PocketSchemaTests(_HudSchemaTestBase):
    """Validate the four-slot pocket, card backs, and pill appearance.

    Notes:
        ``pocket.slots`` is either ``null`` or exactly four ordered entries with
        integer slots ``0..3``. Slot 0 is the readable front face; slots 1..3
        share card/rune back categories and cannot expose concrete card IDs for
        those kinds. Pill appearance requires ``giant`` and color IDs 1..14.

    Attributes:
        None.
    """

    def test_pocket_accepts_null_and_exactly_four_ordered_slots(self) -> None:
        self._assert_valid(_pocket_document(None))
        self._assert_valid(_pocket_document({"slots": None}))
        self._assert_valid(_pocket_document({"slots": _four_empty_pocket_slots()}))

        four_pills = [
            _pocket_slot(index, present=True, kind="pill", pill=_pill(1, False))
            for index in range(4)
        ]
        self._assert_valid(_pocket_document({"slots": four_pills}))

        three_pills = _four_empty_pocket_slots()
        for index in range(3):
            three_pills[index] = _pocket_slot(
                index, present=True, kind="pill", pill=_pill(14, True)
            )
        self._assert_valid(_pocket_document({"slots": three_pills}))

        invalid_pockets: list[Any] = [
            {},
            {"slots": [], },
            {"slots": _four_empty_pocket_slots()[:3]},
            {"slots": _four_empty_pocket_slots() + [_pocket_slot(4)]},
            {"front": _pocket_slot(0), "middle": _pocket_slot(1), "back": _pocket_slot(2)},
            {"slots": None, "front": None},
            {"slots": "not-a-list"},
        ]
        for pocket in invalid_pockets:
            with self.subTest(pocket=pocket):
                self._assert_invalid(_pocket_document(pocket))

        bad_orders = (
            [0, 1, 1, 3],
            [0, 0, 2, 3],
            [0, 2, 1, 3],
            [1, 0, 2, 3],
            [0, 1, 3, 2],
        )
        for order in bad_orders:
            slots = [_pocket_slot(number) for number in order]
            with self.subTest(order=order):
                self._assert_invalid(_pocket_document({"slots": slots}))

        for bad_slot in (None, -1, 4, "0", True):
            slots = _four_empty_pocket_slots()
            slots[2]["slot"] = bad_slot
            with self.subTest(bad_slot=bad_slot):
                self._assert_invalid(_pocket_document({"slots": slots}))

        missing_slot = _four_empty_pocket_slots()
        del missing_slot[0]["slot"]
        self._assert_invalid(_pocket_document({"slots": missing_slot}))

    def test_empty_slot_requires_null_payload_fields(self) -> None:
        slots = _four_empty_pocket_slots()
        slots[2] = _pocket_slot(2, present=False)
        self._assert_valid(_pocket_document({"slots": slots}))

        non_null_payloads: dict[str, Any] = {
            "kind": "card",
            "item_id": 1,
            "card_id": 1,
            "card_back": "tarot",
            "rune_back": "rune1",
            "pill": _pill(),
            "charge_mode": "rooms",
            "charge": 0,
            "full": False,
            "overcharge": 0,
            "extra_hud": [],
        }
        for field, value in non_null_payloads.items():
            bad_slots = _four_empty_pocket_slots()
            bad_slots[1] = _pocket_slot(1, present=False, **{field: value})
            with self.subTest(field=field, value=value):
                self._assert_invalid(_pocket_document({"slots": bad_slots}))

        unknown_presence = _four_empty_pocket_slots()
        unknown_presence[0] = _pocket_slot(0, present=None, kind="card")
        self._assert_invalid(_pocket_document({"slots": unknown_presence}))

    def test_front_slot_zero_and_rear_slots_use_shared_card_backs(self) -> None:
        valid_slots = [
            _pocket_slot(0, present=True, kind="card", card_id=22),
            _pocket_slot(1, present=True, kind="card", card_back="tarot"),
            _pocket_slot(2, present=True, kind="rune", rune_back="rune1"),
            _pocket_slot(3, present=True, kind="card", card_back="credit_card"),
        ]
        self._assert_valid(_pocket_document({"slots": valid_slots}))

        front_rune = _four_empty_pocket_slots()
        front_rune[0] = _pocket_slot(
            0, present=True, kind="rune", card_id=32
        )
        self._assert_valid(_pocket_document({"slots": front_rune}))

        invalid_slots: list[list[dict[str, Any]]] = []

        front_card_back = _four_empty_pocket_slots()
        front_card_back[0] = _pocket_slot(
            0,
            present=True,
            kind="card",
            card_id=22,
            card_back="tarot",
        )
        invalid_slots.append(front_card_back)

        front_rune_back = _four_empty_pocket_slots()
        front_rune_back[0] = _pocket_slot(
            0,
            present=True,
            kind="rune",
            card_id=32,
            rune_back="rune1",
        )
        invalid_slots.append(front_rune_back)

        for index in range(1, 4):
            rear_card_id = _four_empty_pocket_slots()
            rear_card_id[index] = _pocket_slot(
                index,
                present=True,
                kind="card",
                card_id=22,
                card_back="tarot",
            )
            invalid_slots.append(rear_card_id)

            rear_rune_id = _four_empty_pocket_slots()
            rear_rune_id[index] = _pocket_slot(
                index,
                present=True,
                kind="rune",
                card_id=32,
                rune_back="rune1",
            )
            invalid_slots.append(rear_rune_id)

        card_back_on_pill = _four_empty_pocket_slots()
        card_back_on_pill[1] = _pocket_slot(
            1,
            present=True,
            kind="pill",
            pill=_pill(),
            card_back="tarot",
        )
        invalid_slots.append(card_back_on_pill)

        rune_back_on_card = _four_empty_pocket_slots()
        rune_back_on_card[2] = _pocket_slot(
            2,
            present=True,
            kind="card",
            card_back="tarot",
            rune_back="rune1",
        )
        invalid_slots.append(rune_back_on_card)

        for slots in invalid_slots:
            with self.subTest(slots=slots):
                self._assert_invalid(_pocket_document({"slots": slots}))

    def test_pill_requires_giant_and_color_id_1_to_14(self) -> None:
        def pill_document(pill: dict[str, Any]) -> dict[str, Any]:
            slots = _four_empty_pocket_slots()
            slots[0] = _pocket_slot(
                0, present=True, kind="pill", pill=pill
            )
            return _pocket_document({"slots": slots})

        valid_pills = (
            {"color_id": 1, "giant": False},
            {"color_id": 14, "giant": True},
            {"color_id": None, "giant": None},
            {"color_id": 7, "giant": None},
        )
        for pill in valid_pills:
            with self.subTest(valid_pill=pill):
                self._assert_valid(pill_document(copy.deepcopy(pill)))

        invalid_pills: list[dict[str, Any]] = [
            {"color_id": 0, "giant": False},
            {"color_id": 15, "giant": True},
            {"color_id": -1, "giant": False},
            {"color_id": 7},
            {"giant": False},
            {"color_id": "7", "giant": False},
            {"color_id": 7, "giant": "false"},
            {"color_id": 7, "giant": 1},
            {"color_id": 7, "giant": False, "extra": None},
        ]
        for pill in invalid_pills:
            with self.subTest(invalid_pill=pill):
                self._assert_invalid(pill_document(copy.deepcopy(pill)))

    def test_pocket_active_item_charge_rules(self) -> None:
        for charge, full, overcharge in (
            (3, None, 1),
            (None, True, None),
        ):
            slots = _four_empty_pocket_slots()
            slots[0] = _pocket_slot(
                0,
                present=True,
                kind="active_item",
                item_id=None,
                charge_mode=None,
                charge=charge,
                full=full,
                overcharge=overcharge,
                extra_hud=[],
            )
            with self.subTest(unknown_id=True, charge=charge, full=full):
                self._assert_valid(_pocket_document({"slots": slots}))

        for mode in ("rooms", "timed", "special", "none"):
            slots = _four_empty_pocket_slots()
            slots[0] = _pocket_slot(
                0,
                present=True,
                kind="active_item",
                item_id=None,
                charge_mode=mode,
            )
            with self.subTest(unknown_item_mode=mode):
                self._assert_invalid(_pocket_document({"slots": slots}))

        slots = _four_empty_pocket_slots()
        slots[0] = _pocket_slot(
            0,
            present=True,
            kind="active_item",
            item_id=105,
            charge_mode="none",
            charge=None,
            full=None,
            overcharge=None,
        )
        self._assert_valid(_pocket_document({"slots": slots}))

        for overrides in (
            {"charge": 0},
            {"charge": 3},
            {"full": False},
            {"full": True},
            {"charge": 1, "overcharge": 0},
        ):
            slots = _four_empty_pocket_slots()
            slot = _pocket_slot(
                0,
                present=True,
                kind="active_item",
                item_id=105,
                charge_mode="none",
            )
            slot.update(overrides)
            slots[0] = slot
            with self.subTest(mode_none_invalid=overrides):
                self._assert_invalid(_pocket_document({"slots": slots}))

    def test_pocket_active_item_id_is_1_to_732_or_null(self) -> None:
        for item_id, charge_mode in ((1, "rooms"), (732, "rooms"), (None, None)):
            slots = _four_empty_pocket_slots()
            slots[0] = _pocket_slot(
                0,
                present=True,
                kind="active_item",
                item_id=item_id,
                charge_mode=charge_mode,
            )
            with self.subTest(valid_item_id=item_id):
                self._assert_valid(_pocket_document({"slots": slots}))

        for bad_id in (0, -1, 733):
            slots = _four_empty_pocket_slots()
            slots[0] = _pocket_slot(
                0,
                present=True,
                kind="active_item",
                item_id=bad_id,
                charge_mode="rooms",
            )
            with self.subTest(bad_item_id=bad_id):
                self._assert_invalid(_pocket_document({"slots": slots}))

    def test_pocket_card_ids_follow_kind_ranges_and_allow_null(self) -> None:
        for kind, valid_ids in _CARD_IDS_BY_KIND.items():
            for card_id in (*valid_ids, None):
                slots = _four_empty_pocket_slots()
                slots[0] = _pocket_slot(
                    0, present=True, kind=kind, card_id=card_id
                )
                with self.subTest(kind=kind, valid_card_id=card_id):
                    self._assert_valid(_pocket_document({"slots": slots}))

            for bad_id in _INVALID_CARD_IDS_BY_KIND[kind]:
                slots = _four_empty_pocket_slots()
                slots[0] = _pocket_slot(
                    0, present=True, kind=kind, card_id=bad_id
                )
                with self.subTest(kind=kind, invalid_card_id=bad_id):
                    self._assert_invalid(_pocket_document({"slots": slots}))

        rear_slots = _four_empty_pocket_slots()
        rear_slots[1] = _pocket_slot(
            1, present=True, kind="soul_stone", card_id=81
        )
        rear_slots[2] = _pocket_slot(
            2, present=True, kind="pocket_item", card_id=78
        )
        self._assert_valid(_pocket_document({"slots": rear_slots}))

        bad_kind_slots = _four_empty_pocket_slots()
        bad_kind_slots[0] = _pocket_slot(
            0, present=True, kind="pill", pill=_pill(), card_id=1
        )
        self._assert_invalid(_pocket_document({"slots": bad_kind_slots}))


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class ActiveItemsSchemaTests(_HudSchemaTestBase):
    """Validate active item slot/selected and charge field rules.

    Notes:
        Primary and secondary slot entries must agree with ``selected``, and
        an unknown slot requires ``selected=null``. A non-selected secondary
        slot can expose the same visible charge shapes as the primary slot
        (ticks with ``charge``/``overcharge`` or no-tick ``full``), while no
        visible bar requires all three charge fields to be null. ``selected=true``
        for a secondary slot, ``charge_mode=none`` with visible charge, and
        simultaneous ``charge``/``full`` remain invalid. Unknown ``item_id``
        requires ``charge_mode=null`` while still allowing visible charge
        fields; ``charge_mode=none`` requires all visual charge fields to be
        null. Collectible IDs are 1..732 or null.

    Attributes:
        None.
    """

    def test_slot_and_selected_are_consistent(self) -> None:
        valid_primary = _active_item(slot="primary", selected=True)
        valid_secondary = _active_item(slot="secondary", selected=False)
        self._assert_valid(
            _active_document([valid_primary, valid_secondary])
        )

        invalid_pairs = (
            ("primary", False),
            ("primary", None),
            ("secondary", True),
            ("secondary", None),
        )
        for slot, selected in invalid_pairs:
            item = _active_item(slot=slot, selected=selected)
            with self.subTest(slot=slot, selected=selected):
                self._assert_invalid(_active_document([item]))

    def test_secondary_visual_charge_rules(self) -> None:
        valid_secondary_payloads = (
            {"charge_mode": "rooms", "charge": None, "full": None, "overcharge": None},
            {"charge_mode": "rooms", "charge": 3, "full": None, "overcharge": 0},
            {"charge_mode": "rooms", "charge": 3, "full": None, "overcharge": 1},
            {"charge_mode": "rooms", "charge": None, "full": True, "overcharge": None},
            {"charge_mode": "rooms", "charge": None, "full": False, "overcharge": None},
        )
        for payload in valid_secondary_payloads:
            secondary = _active_item(
                slot="secondary",
                selected=False,
                extra_hud=[],
                **payload,
            )
            with self.subTest(valid_secondary=payload):
                self._assert_valid(_active_document([secondary]))

        invalid_secondary_payloads = (
            {
                "selected": True,
                "charge_mode": "rooms",
                "charge": 3,
                "full": None,
                "overcharge": 0,
            },
            {
                "selected": False,
                "charge_mode": "none",
                "charge": 3,
                "full": None,
                "overcharge": 0,
            },
            {
                "selected": False,
                "charge_mode": "none",
                "charge": None,
                "full": True,
                "overcharge": None,
            },
            {
                "selected": False,
                "charge_mode": "rooms",
                "charge": 3,
                "full": True,
                "overcharge": None,
            },
            {
                "selected": False,
                "charge_mode": "rooms",
                "charge": 3,
                "full": False,
                "overcharge": None,
            },
            {
                "selected": False,
                "charge_mode": "rooms",
                "charge": None,
                "full": None,
                "overcharge": 0,
            },
            {
                "selected": False,
                "charge_mode": "rooms",
                "charge": None,
                "full": None,
                "overcharge": 2,
            },
        )
        for payload in invalid_secondary_payloads:
            secondary = _active_item(
                slot="secondary",
                selected=payload["selected"],
                extra_hud=[],
            )
            for field in ("charge_mode", "charge", "full", "overcharge"):
                secondary[field] = payload[field]
            with self.subTest(invalid_secondary=payload):
                self._assert_invalid(_active_document([secondary]))

        primary_charged = _active_item(
            slot="primary", selected=True, charge=6, full=None, overcharge=0
        )
        self._assert_valid(_active_document([primary_charged]))

        primary_full = _active_item(
            slot="primary", selected=True, charge=None, full=True, overcharge=None
        )
        self._assert_valid(_active_document([primary_full]))

    def test_charge_and_full_are_mutually_exclusive(self) -> None:
        for charge, full in (
            (None, None),
            (0, None),
            (6, None),
            (None, False),
            (None, True),
        ):
            item = _active_item(charge=charge, full=full)
            with self.subTest(charge=charge, full=full):
                self._assert_valid(_active_document([item]))

        for charge, full in ((0, False), (6, True), (1, False)):
            item = _active_item(charge=charge, full=full)
            with self.subTest(invalid_charge=charge, invalid_full=full):
                self._assert_invalid(_active_document([item]))

        for field, value in (
            ("charge", -1),
            ("overcharge", -1),
            ("charge", 1.5),
            ("charge", True),
        ):
            item = _active_item()
            item[field] = value
            with self.subTest(field=field, value=value):
                self._assert_invalid(_active_document([item]))

    def test_unknown_slot_requires_selected_null(self) -> None:
        self._assert_valid(
            _active_document([_active_item(slot=None, selected=None)])
        )
        for selected in (False, True):
            with self.subTest(slot=None, selected=selected):
                self._assert_invalid(
                    _active_document(
                        [_active_item(slot=None, selected=selected)]
                    )
                )

    def test_unknown_item_id_allows_visual_charge_with_null_mode(self) -> None:
        for overrides in (
            {"charge": 3, "full": None, "overcharge": 1},
            {"charge": None, "full": True, "overcharge": None},
        ):
            item = _active_item(item_id=None, charge_mode=None, **overrides)
            with self.subTest(valid_visual_charge=overrides):
                self._assert_valid(_active_document([item]))

        for charge_mode in ("rooms", "timed", "special", "none"):
            item = _active_item(item_id=None, charge_mode=charge_mode)
            with self.subTest(unknown_item_mode=charge_mode):
                self._assert_invalid(_active_document([item]))

    def test_charge_mode_none_requires_null_visual_charge(self) -> None:
        self._assert_valid(
            _active_document(
                [
                    _active_item(
                        item_id=105,
                        charge_mode="none",
                        charge=None,
                        full=None,
                        overcharge=None,
                    )
                ]
            )
        )
        for overrides in (
            {"charge": 0},
            {"charge": 3},
            {"full": False},
            {"full": True},
            {"overcharge": 0},
            {"overcharge": 1},
        ):
            item = _active_item(item_id=105, charge_mode="none", **overrides)
            with self.subTest(mode_none_invalid=overrides):
                self._assert_invalid(_active_document([item]))

    def test_active_item_id_is_1_to_732_or_null(self) -> None:
        for item_id in (1, 732, None):
            item = _active_item(
                item_id=item_id,
                charge_mode=None if item_id is None else "rooms",
            )
            with self.subTest(valid_item_id=item_id):
                self._assert_valid(_active_document([item]))

        for bad_id in (0, -1, 733):
            item = _active_item(item_id=bad_id, charge_mode="rooms")
            with self.subTest(bad_item_id=bad_id):
                self._assert_invalid(_active_document([item]))


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class PassiveItemsSchemaTests(_HudSchemaTestBase):
    """Validate Tainted Isaac passive slots and collectible ID bounds.

    Notes:
        ``passive_items.slots`` is either ``null`` or exactly 8 (default) or
        12 (Birthright) entries; each entry's ``slot`` must equal its display
        position 0..7/0..11 with no duplicate, missing, null, or reordered
        index. Non-null collectible IDs are 1..732.

    Attributes:
        None.
    """

    def test_passive_slots_follow_8_or_12_display_positions(self) -> None:
        for count in (8, 12):
            slots = [_passive_slot(index) for index in range(count)]
            with self.subTest(valid_count=count):
                self._assert_valid(_passive_document(slots))

        invalid_orders = (
            [0, 1, 1, 3, 4, 5, 6, 7],
            [0, 2, 1, 3, 4, 5, 6, 7],
            [1, 2, 3, 4, 5, 6, 7, 0],
            [0, 1, None, 3, 4, 5, 6, 7],
            [0, 1, 2, 3, 4, 5, 6, 8],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 10],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0],
        )
        for order in invalid_orders:
            slots = [_passive_slot(number) for number in order]
            with self.subTest(invalid_order=order):
                self._assert_invalid(_passive_document(slots))

        for count in (0, 7, 9, 13):
            slots = [_passive_slot(index) for index in range(count)]
            with self.subTest(invalid_count=count):
                self._assert_invalid(_passive_document(slots))

    def test_passive_collectible_ids_are_1_to_732_or_null(self) -> None:
        for collectible_id in (1, 732, None):
            slots = [_passive_slot(index) for index in range(8)]
            slots[0] = _passive_slot(
                0, present=True, collectible_id=collectible_id
            )
            with self.subTest(valid_collectible_id=collectible_id):
                self._assert_valid(_passive_document(slots))

        for bad_id in (0, -1, 733):
            slots = [_passive_slot(index) for index in range(8)]
            slots[3] = _passive_slot(3, present=True, collectible_id=bad_id)
            with self.subTest(bad_collectible_id=bad_id):
                self._assert_invalid(_passive_document(slots))


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class ExtraHudSchemaTests(_HudSchemaTestBase):
    """Validate extra_hud icon indexes and per-kind count/active fields.

    Notes:
        ``icon_index`` is required on each entry: ``d_infinity`` permits
        integer indexes 0..9, ``hold`` permits 1..11, and all other kinds
        (including unknown kind) require ``icon_index=null``. Numeric count
        kinds allow only bounded ``count``, state kinds allow only ``active``,
        and kind-only rows (Book of Virtues/Belial variants) allow no payload
        field.

    Attributes:
        None.
    """

    def test_icon_index_is_required_and_limited_to_d_infinity_and_hold(self) -> None:
        valid_indexes = {
            "d_infinity": (0, 9, None),
            "hold": (1, 11, None),
        }
        invalid_indexes = {
            "d_infinity": (-1, 10),
            "hold": (-1, 0, 12),
        }

        for kind, values in valid_indexes.items():
            for value in values:
                with self.subTest(kind=kind, icon_index=value):
                    self._assert_valid(
                        _extra_hud_document([_extra_hud_entry(kind, icon_index=value)])
                    )

        for kind, values in invalid_indexes.items():
            for bad_value in values:
                with self.subTest(kind=kind, out_of_range=bad_value):
                    self._assert_invalid(
                        _extra_hud_document(
                            [_extra_hud_entry(kind, icon_index=bad_value)]
                        )
                    )

            for bad_type in ("1", 1.5, True):
                with self.subTest(kind=kind, bad_type=bad_type):
                    self._assert_invalid(
                        _extra_hud_document(
                            [_extra_hud_entry(kind, icon_index=bad_type)]
                        )
                    )

            missing_icon_index = _extra_hud_entry(kind, icon_index=0)
            del missing_icon_index["icon_index"]
            with self.subTest(missing_kind=kind):
                self._assert_invalid(_extra_hud_document([missing_icon_index]))

        all_kinds = SCHEMA["definitions"]["extraHudEntry"]["properties"]["kind"][
            "enum"
        ]
        other_kinds = [
            kind
            for kind in all_kinds
            if isinstance(kind, str) and kind not in _ICON_EXTRA_HUD_KINDS
        ]
        for kind in other_kinds:
            with self.subTest(kind=kind, icon_index=None):
                self._assert_valid(
                    _extra_hud_document([_extra_hud_entry(kind, icon_index=None)])
                )
            for forbidden in (0, 1, 9):
                with self.subTest(kind=kind, forbidden_icon_index=forbidden):
                    self._assert_invalid(
                        _extra_hud_document(
                            [_extra_hud_entry(kind, icon_index=forbidden)]
                        )
                    )

    def test_count_and_active_are_restricted_by_kind(self) -> None:
        for kind, maximum in _COUNT_EXTRA_HUD_LIMITS.items():
            for count in (0, 1, maximum):
                with self.subTest(kind=kind, count=count):
                    self._assert_valid(
                        _extra_hud_document(
                            [_extra_hud_entry(kind, count=count, active=None)]
                        )
                    )
            with self.subTest(kind=kind, over_max_count=maximum + 1):
                self._assert_invalid(
                    _extra_hud_document(
                        [_extra_hud_entry(kind, count=maximum + 1, active=None)]
                    )
                )
            for active in (False, True):
                with self.subTest(kind=kind, forbidden_active=active):
                    self._assert_invalid(
                        _extra_hud_document(
                            [_extra_hud_entry(kind, count=None, active=active)]
                        )
                    )
            with self.subTest(kind=kind, negative_count=-1):
                self._assert_invalid(
                    _extra_hud_document(
                        [_extra_hud_entry(kind, count=-1, active=None)]
                    )
                )

        for kind in _ACTIVE_EXTRA_HUD_KINDS:
            for active in (False, True):
                with self.subTest(kind=kind, active=active):
                    self._assert_valid(
                        _extra_hud_document(
                            [_extra_hud_entry(kind, count=None, active=active)]
                        )
                    )
            for count in (0, 1):
                with self.subTest(kind=kind, forbidden_count=count):
                    self._assert_invalid(
                        _extra_hud_document(
                            [_extra_hud_entry(kind, count=count, active=None)]
                        )
                    )

        for kind in _KIND_ONLY_EXTRA_HUD_KINDS:
            with self.subTest(kind=kind, empty_payload=True):
                self._assert_valid(
                    _extra_hud_document(
                        [
                            _extra_hud_entry(
                                kind, count=None, active=None, icon_index=None
                            )
                        ]
                    )
                )
            for payload in (
                {"count": 0},
                {"active": False},
                {"icon_index": 0},
            ):
                with self.subTest(kind=kind, forbidden=payload):
                    self._assert_invalid(
                        _extra_hud_document([_extra_hud_entry(kind, **payload)])
                    )

        for kind in _ICON_EXTRA_HUD_KINDS:
            for payload in ({"count": 0}, {"active": False}):
                with self.subTest(kind=kind, forbidden=payload):
                    self._assert_invalid(
                        _extra_hud_document(
                            [_extra_hud_entry(kind, icon_index=None, **payload)]
                        )
                    )
            with self.subTest(kind=kind, payload_with_icon_index=1):
                self._assert_invalid(
                    _extra_hud_document(
                        [
                            _extra_hud_entry(
                                kind, count=0, active=None, icon_index=1
                            )
                        ]
                    )
                )

        self._assert_valid(
            _extra_hud_document(
                [_extra_hud_entry(None, count=None, active=None, icon_index=None)]
            )
        )
        for payload in (
            {"count": 0},
            {"active": False},
            {"icon_index": 1},
        ):
            with self.subTest(kind=None, forbidden=payload):
                self._assert_invalid(
                    _extra_hud_document([_extra_hud_entry(None, **payload)])
                )

        self._assert_valid(
            _extra_hud_document(
                [_extra_hud_entry("jar_of_wisps", count=None, active=None)]
            )
        )
        self._assert_valid(_extra_hud_document([]))


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class HeldItemsSchemaTests(_HudSchemaTestBase):
    """Validate held trinket count limits and display collectible metadata.

    Notes:
        ``held_items.trinkets`` holds at most two entries. Trinket IDs are
        1..189 or ``null``, and known slots are limited to 0/1 with no
        duplicate known index. Each entry requires ``display_collectible_id``,
        which is only non-null for Modeling Clay (trinket 166) and captures
        the currently displayed collectible icon independently from the base
        ``trinket_id``.

    Attributes:
        None.
    """

    def test_trinkets_accept_at_most_two_entries(self) -> None:
        self._assert_valid(_held_document(None))
        self._assert_valid(_held_document([]))
        self._assert_valid(
            _held_document([_trinket(0, trinket_id=166, display_collectible_id=461)])
        )
        self._assert_valid(
            _held_document(
                [
                    _trinket(0, trinket_id=166, display_collectible_id=461),
                    _trinket(1, trinket_id=189, display_collectible_id=None),
                ]
            )
        )
        self._assert_invalid(
            _held_document(
                [
                    _trinket(0, trinket_id=1),
                    _trinket(1, trinket_id=2),
                    _trinket(2, trinket_id=3),
                ]
            )
        )

    def test_display_collectible_id_is_required_and_nullable(self) -> None:
        self._assert_valid(
            _held_document(
                [
                    _trinket(
                        0,
                        trinket_id=166,
                        golden=False,
                        display_collectible_id=None,
                    ),
                    _trinket(
                        1,
                        trinket_id=166,
                        golden=False,
                        display_collectible_id=1,
                    ),
                ]
            )
        )
        self._assert_valid(
            _held_document(
                [
                    _trinket(
                        0,
                        trinket_id=166,
                        golden=False,
                        display_collectible_id=732,
                    )
                ]
            )
        )

        missing = _trinket(0, trinket_id=166)
        del missing["display_collectible_id"]
        self._assert_invalid(_held_document([missing]))

        for bad_value in (0, -1, 733, "461", 461.5, True):
            entry = _trinket(0, display_collectible_id=bad_value)
            with self.subTest(display_collectible_id=bad_value):
                self._assert_invalid(_held_document([entry]))

        for non_clay in (0, 189):
            entry = _trinket(
                0,
                trinket_id=non_clay,
                display_collectible_id=461,
            )
            with self.subTest(non_modeling_clay=non_clay):
                self._assert_invalid(_held_document([entry]))

    def test_trinket_ids_slots_and_known_index_uniqueness(self) -> None:
        for trinket_id in (1, 189, None):
            entry = _trinket(0, trinket_id=trinket_id)
            with self.subTest(valid_trinket_id=trinket_id):
                self._assert_valid(_held_document([entry]))

        for bad_id in (0, -1, 190):
            entry = _trinket(0, trinket_id=bad_id)
            with self.subTest(bad_trinket_id=bad_id):
                self._assert_invalid(_held_document([entry]))

        for slots in (
            [_trinket(0), _trinket(1)],
            [_trinket(0), _trinket(None)],
            [_trinket(None), _trinket(None)],
        ):
            with self.subTest(valid_trinket_slots=slots):
                self._assert_valid(_held_document(slots))

        for slots in (
            [_trinket(0), _trinket(0)],
            [_trinket(1), _trinket(1)],
        ):
            with self.subTest(duplicate_known_slots=slots):
                self._assert_invalid(_held_document(slots))

        for bad_slot in (-1, 2, "0", True):
            entry = _trinket(bad_slot)
            with self.subTest(bad_trinket_slot=bad_slot):
                self._assert_invalid(_held_document([entry]))


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class ResourcesPoopSchemaTests(_HudSchemaTestBase):
    """Validate Tainted ??? resources null out the replaced bomb line.

    Notes:
        When ``resources.character_specific`` has ``kind=poop``, the bomb line
        is replaced by the poop counter, so ``bombs``, ``golden_bomb``, and
        ``giga_bomb`` must all be ``null``. Six poop spell slots are ordered
        structural constants 0..5. Control resources with no poop variant
        retain normal bomb fields.

    Attributes:
        None.
    """

    def test_poop_requires_all_bomb_line_fields_null(self) -> None:
        valid_poop = _resources(
            bombs=None,
            golden_bomb=None,
            giga_bomb=None,
            character_specific=_poop_resource(),
        )
        self._assert_valid(_resources_document(valid_poop))

        control = _resources(
            bombs=1,
            golden_bomb=False,
            giga_bomb=False,
            character_specific=None,
        )
        self._assert_valid(_resources_document(control))

        for field, values in (
            ("bombs", (0, 3)),
            ("golden_bomb", (False, True)),
            ("giga_bomb", (False, True)),
        ):
            for value in values:
                resources = _resources(character_specific=_poop_resource())
                resources[field] = value
                with self.subTest(field=field, value=value):
                    self._assert_invalid(_resources_document(resources))

    def test_poop_spell_slots_follow_display_positions_0_to_5(self) -> None:
        valid_slots = [
            _poop_slot(index, active=index == 0, selected=index == 0)
            for index in range(6)
        ]
        self._assert_valid(_poop_document(valid_slots))
        self._assert_valid(_poop_document(None))

        invalid_orders = (
            [0, 1, 1, 3, 4, 5],
            [0, 2, 1, 3, 4, 5],
            [1, 2, 3, 4, 5, 0],
            [0, 1, None, 3, 4, 5],
            [0, 1, 2, 3, 4, 6],
        )
        for order in invalid_orders:
            slots = [_poop_slot(number) for number in order]
            with self.subTest(invalid_order=order):
                self._assert_invalid(_poop_document(slots))

        for slots in (
            [_poop_slot(index) for index in range(5)],
            [_poop_slot(index) for index in range(7)],
        ):
            with self.subTest(invalid_count=len(slots)):
                self._assert_invalid(_poop_document(slots))


@unittest.skipUnless(jsonschema is not None, _JSONSCHEMA_REASON)
class BossHealthBarSchemaTests(_HudSchemaTestBase):
    """Validate boss health bar stone waves and hidden payload rules.

    Notes:
        ``style=stone`` requires ``fill=null`` and wave counters are positive
        integers or ``null``. Non-stone styles require both wave counters to be
        ``null``. ``visible=false`` requires every other field to be ``null``.

    Attributes:
        None.
    """

    def test_stone_requires_null_fill_and_valid_wave_counters(self) -> None:
        self._assert_valid(
            _boss_bar_document(
                _boss_bar(
                    style="stone",
                    position="bottom",
                    fill=None,
                    wave_current=1,
                    wave_total=6,
                )
            )
        )
        self._assert_valid(
            _boss_bar_document(
                _boss_bar(
                    style="stone",
                    position="top",
                    fill=None,
                    wave_current=None,
                    wave_total=None,
                )
            )
        )

        for fill in (0, 0.0, 0.5, 1):
            bar = _boss_bar(
                style="stone",
                fill=fill,
                wave_current=1,
                wave_total=6,
            )
            with self.subTest(stone_fill=fill):
                self._assert_invalid(_boss_bar_document(bar))

        for field in ("wave_current", "wave_total"):
            for bad_value in (0, -1, 1.5, "1", True):
                bar = _boss_bar(
                    style="stone",
                    fill=None,
                    wave_current=1,
                    wave_total=6,
                )
                bar[field] = bad_value
                with self.subTest(field=field, bad_value=bad_value):
                    self._assert_invalid(_boss_bar_document(bar))

            missing = _boss_bar(
                style="stone",
                fill=None,
                wave_current=1,
                wave_total=6,
            )
            del missing[field]
            with self.subTest(missing_stone_field=field):
                self._assert_invalid(_boss_bar_document(missing))

    def test_non_stone_styles_require_null_wave_counters(self) -> None:
        for style in ("normal", "mini", "static"):
            for fill in (0, 0.5, 1, None):
                bar = _boss_bar(
                    style=style,
                    fill=fill,
                    wave_current=None,
                    wave_total=None,
                )
                with self.subTest(style=style, fill=fill):
                    self._assert_valid(_boss_bar_document(bar))

            for field, value in (
                ("wave_current", 1),
                ("wave_total", 6),
            ):
                bar = _boss_bar(
                    style=style,
                    fill=0.5,
                    wave_current=None,
                    wave_total=None,
                )
                bar[field] = value
                with self.subTest(style=style, field=field, value=value):
                    self._assert_invalid(_boss_bar_document(bar))

        self._assert_valid(
            _boss_bar_document(
                _boss_bar(
                    style=None,
                    position=None,
                    fill=None,
                    wave_current=None,
                    wave_total=None,
                )
            )
        )
        self._assert_invalid(
            _boss_bar_document(
                _boss_bar(
                    style=None,
                    position=None,
                    fill=None,
                    wave_current=1,
                    wave_total=None,
                )
            )
        )

        for field in ("wave_current", "wave_total"):
            missing = _boss_bar(wave_current=None, wave_total=None)
            del missing[field]
            with self.subTest(missing_non_stone_field=field):
                self._assert_invalid(_boss_bar_document(missing))

    def test_hidden_boss_bar_requires_all_other_fields_null(self) -> None:
        hidden = _boss_bar(
            visible=False,
            style=None,
            position=None,
            fill=None,
            wave_current=None,
            wave_total=None,
        )
        self._assert_valid(_boss_bar_document(hidden))

        non_null_variants = (
            {"style": "normal"},
            {"style": "stone"},
            {"position": "bottom"},
            {"fill": 0},
            {"fill": 1},
            {"wave_current": 1},
            {"wave_total": 1},
        )
        for overrides in non_null_variants:
            bar = copy.deepcopy(hidden)
            bar.update(overrides)
            with self.subTest(overrides=overrides):
                self._assert_invalid(_boss_bar_document(bar))


if __name__ == "__main__":
    unittest.main()

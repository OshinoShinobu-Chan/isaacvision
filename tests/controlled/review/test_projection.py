from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from isaacvision.controlled.hud import hud_empty, hud_resources
from isaacvision.controlled.review.projection import (
    DISPLAY_TASK,
    DOOR_TASK,
    HUD_TASKS,
    ROOM_TASK,
    WORLD,
    display_rule,
    project,
    project_checked_groups,
    world_box,
)
from isaacvision.controlled.review.task_batch import SCREEN
from isaacvision.controlled.room import basic_room, dry_room
from isaacvision.controlled.world import basic_world, pedestals
from isaacvision.dataset import index as dataset_index
from isaacvision.dataset import views
from isaacvision.dataset.coverage import ROOM_GEOMETRY_TASK, WORLD_LANES
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    TaskRule,
    validate_labels,
)
from tests.controlled.hud.test_hud_resources import _proof as resource_proof
from tests.controlled.room.test_basic_room import _REPLAY as ROOM_REPLAY
from tests.controlled.room.test_basic_room import _proof as room_proof
from tests.controlled.world.test_pedestals import (
    _accepted_replay,
    _FakeReplay,
    _outside,
)

_UID = "frame-a"
_ACTIVE = "TG-2B-ACTIVE"
_DISPLAYS = ("d14-t0-n2", "d12-t0-n2")
_SCREEN = TaskLabels(
    {"screen": {"playable": True}},
    {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")},
)
_D_RULE = "AL-OBJ-03"


def _world_proof(boxes=()):
    lanes = {lane: [] for lane in WORLD_LANES}
    lanes["player"] = [(399, 308, 455, 374)]
    proof = {"world": lanes}
    if boxes:
        lanes["pedestal_item"] = list(boxes)
        proof["displays"] = _DISPLAYS
    return proof


def _world_labels(boxes=()):
    return basic_world.world_labels(WORLD, _world_proof(boxes))


def _dry_proof(slot, *, displays=False):
    # The right entrance is measured in blank-contrast 0 with only the player.
    draw, player = {0: (7, (87, 178, 143, 244)), 1: (7, (399, 22, 455, 88)),
                    2: (7, (711, 178, 767, 244)), 3: (6, (399, 334, 455, 400))}[slot]
    proof = {**room_proof(), **_world_proof()}
    del proof["tutorial"], proof["open_doors"]
    proof["world"]["player"] = [player]
    if displays:
        draw = 7
        proof["world"]["pedestal_item"] = [
            (224, 124, 278, 212), (367, 124, 421, 212), (510, 114, 564, 212)]
        proof["displays"] = ("d15-t0-n2", "d13-t0-n2", "d11-t0-n2")
    elif slot not in (1, 2):
        proof["world"]["projectile"] = [(143, 52, 167, 74)]
    else:
        proof["empty_props"] = 6
        proof["empty_stack"] = {
            1: "1d99ecfbfbf9621eba6c55e2edbbb9dd1bd3703ce649b2b418d41bf0cbeff463",
            2: "8c48751ebfad90e2f4b930487d37652734fec5e2af157229077593e111123e25",
        }[slot]
        for wall in proof["walls"]["walls"]:
            wall["draw"] = 6
    proof["single_door"] = (draw, slot)
    return proof


def single_door(slot):
    box = dict(dry_room.normal_door_boxes())[slot]
    return basic_room._door_projection([basic_room._door_box(slot, "normal", box)])


def _dry_tasks(slot, *, displays=False):
    tasks = checked_tasks()
    del tasks[ROOM_TASK]
    proof = _dry_proof(slot, displays=displays)
    tasks[DOOR_TASK] = single_door(slot)
    tasks[WORLD] = basic_world.world_labels(WORLD, proof)
    tasks[DISPLAY_TASK] = (pedestals._labels((519, 511, 667), proof["world"]["pedestal_item"])
                           if displays else basic_world.world_labels(pedestals.TASK, proof))
    return tasks


def _objects():
    return pedestals.pedestal_labels(_UID, _accepted_replay(), _DISPLAYS, pedestals.BOXES)


def _room_pair():
    return (basic_room._room_labels(room_proof()),
            basic_room._door_labels(room_proof(), ROOM_REPLAY))


def checked_tasks():
    """Build independent labels for the shared three-door, two-pedestal scene."""
    room, doors = _room_pair()
    geometry = basic_room.geometry_rule(lambda e, r: room_proof()).new_labeler()
    return {
        SCREEN: deepcopy(_SCREEN),
        WORLD: _world_labels(pedestals.BOXES),
        ROOM_TASK: room,
        ROOM_GEOMETRY_TASK: geometry(None, ROOM_REPLAY),
        DOOR_TASK: doors,
        **{task: hud_empty.slot_labels(task) for task in (_ACTIVE, "TG-2C-POCKET", "TG-2D-TRINKET")},
        "TG-2E-RESOURCES": hud_resources._plain_labels(0, *resource_proof()),
        **{task: basic_world.world_labels(task, _world_proof()) for task in
           ("TG-8D-CREEP", "TG-8E-SHADOW", "TG-8F-INDICATOR")},
        "TG-D-INDICATOR": basic_world.world_labels("TG-8F-INDICATOR", _world_proof()),
        "TG-D-PROP": basic_world.world_labels("TG-7A-OBST-MECH-PROP", _world_proof()),
        DISPLAY_TASK: _objects(),
    }


class _ProjectionTests(TestCase):
    def test_projects_b_e_a_d_and_exact_per_object_d_leaves(self):
        room, doors = _room_pair()
        objects = _objects()
        tasks = {
            SCREEN: _SCREEN,
            WORLD: _world_labels(pedestals.BOXES),
            ROOM_TASK: room,
            DOOR_TASK: doors,
            _ACTIVE: hud_empty.slot_labels(_ACTIVE),
            DISPLAY_TASK: objects,
        }
        before = deepcopy(tasks)
        result = project(_UID, tasks)
        self.assertEqual(tasks, before)
        self.assertEqual([item.view for item in result], ["B", "E", "A", "A", "D", "D"])
        self.assertTrue(all(type(item) is dataset_index.Projection for item in result))
        self.assertTrue(all(item.conditions == () for item in result))

        _, _, active_0, active_1, display_0, display_1 = result
        b, e = result[0], result[1]
        self.assertEqual((b.subject, b.route, b.crop), ("frame", "world", None))
        self.assertEqual(b.supervision, tasks[WORLD])
        self.assertIsNot(b.supervision, tasks[WORLD])
        self.assertEqual((e.subject, e.route, e.crop), ("frame", "room", None))
        self.assertEqual(e.supervision.labels, {
            "room": {**room.labels["room"], **doors.labels["room"]},
        })
        self.assertEqual(e.supervision.leaves, {**room.leaves, **doors.leaves})

        for item, physical in ((active_0, "active_primary"),
                               (active_1, "active_secondary")):
            self.assertEqual(item.crop, views.hud_crop_index(
                _UID, "active_items_top_left", physical))
            self.assertEqual(item.supervision, TaskLabels(
                {"present": False},
                {"/present": LeafConclusion("VALUE", "AL-HUD-02")},
            ))

        for index, item in enumerate((display_0, display_1)):
            self.assertEqual((item.subject, item.route), (f"pedestal-{index}", "pedestal_item"))
            self.assertEqual(item.crop, views.world_crop_index(
                _UID, f"pedestal-{index}", "pedestal_item",
                pedestals.BOXES[index], pedestals.ICON_POLICY))
            self.assertEqual(item.supervision, TaskLabels(
                {"item_id": index + 1, "pickup": None, "price": None},
                {
                    "/item_id": LeafConclusion("VALUE", _D_RULE),
                    "/pickup": LeafConclusion("NA", _D_RULE, "collectible_display"),
                    "/price": LeafConclusion("NA", _D_RULE, "no_displayed_price"),
                },
            ))
            self.assertNotIn("box", item.supervision.labels)
            self.assertEqual(set(item.supervision.leaves),
                             {"/item_id", "/pickup", "/price"})
            validate_labels(item.supervision, frozenset(item.supervision.leaves))

    def test_7b_is_not_tg_d_and_screen_gate_is_exact(self):
        objects = _objects()
        world = _world_labels(pedestals.BOXES)
        for tasks in (
            {SCREEN: _SCREEN, "TG-7B-PICKUP-CHEST-PEDESTAL": objects},
            {SCREEN: _SCREEN, WORLD: world, DISPLAY_TASK: objects,
             "TG-7B-PICKUP-CHEST-PEDESTAL": objects},
            {SCREEN: _SCREEN, DISPLAY_TASK: objects},
            None,
            [],
            {SCREEN: _SCREEN, "TG-UNKNOWN": _SCREEN},
            {SCREEN: _SCREEN, WORLD: "not-task-labels"},
        ):
            with self.subTest(tasks=tasks), self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                project(_UID, tasks)
        self.assertEqual(project(_UID, {SCREEN: _SCREEN}), [])
        bad_screens = (
            None,
            TaskLabels({"screen": {"playable": False}},
                       {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")}),
            TaskLabels({"screen": {"playable": True, "hidden": 1}},
                       {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")}),
            TaskLabels({"screen": {"playable": True}},
                       {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-02")}),
        )
        for screen in bad_screens:
            tasks = {} if screen is None else {SCREEN: screen}
            with self.subTest(screen=screen), self.assertRaisesRegex(ReplayError, "AL-SCR-01"):
                project(_UID, tasks)

    def test_world_box_and_d_reject_wrong_parent_missing_siblings_and_bad_geometry(self):
        world = _world_labels(pedestals.BOXES)
        for index, box in enumerate(pedestals.BOXES):
            self.assertEqual(
                world_box(world.labels, f"pedestal-{index}", "pedestal_item"),
                (box, pedestals.ICON_POLICY),
            )
        for subject, route in (
            (None, "pedestal_item"),
            ("pedestal-x", "pedestal_item"),
            ("pedestal-0", "player"),
            ("pedestal-3", "pedestal_item"),
            ("pedestal-2", "pedestal_item"),
        ):
            with self.subTest(subject=subject, route=route), \
                    self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                world_box(world.labels, subject, route)
        bad_labels = deepcopy(world.labels)
        bad_labels["world"]["pedestal_item"][0]["box"]["x_min"] -= 1e-7
        for labels in (bad_labels, None, {"world": {}}):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                world_box(labels, "pedestal-0", "pedestal_item")

        objects = _objects()
        for name, parent in (
            ("missing parent display", _world_labels()),
            ("occluded parent for separated displays", _world_labels(pedestals.OCCLUDED)),
        ):
            with self.subTest(parent=name), self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                project(_UID, {SCREEN: _SCREEN, WORLD: parent, DISPLAY_TASK: objects})
        for name, mutate in (
            ("missing sibling array", lambda o: o.leaves.pop("/scene_objects/pickups")),
            ("missing object sibling", lambda o: o.leaves.pop(
                "/scene_objects/pedestal_items/0/pickup")),
            ("missing object label", lambda o: o.labels["scene_objects"][
                "pedestal_items"][1].pop("price")),
            ("changed object geometry", lambda o: o.labels["scene_objects"][
                "pedestal_items"][0]["box"].update(x_min=0.0)),
        ):
            bad = deepcopy(objects)
            mutate(bad)
            with self.subTest(sibling=name), self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                project(_UID, {SCREEN: _SCREEN, WORLD: world, DISPLAY_TASK: bad})
        bad_world = deepcopy(world)
        bad_world.labels["world"]["pedestal_item"][0]["box"]["y_max"] -= 1e-7
        with self.assertRaises(ValueError):
            project(_UID, {SCREEN: _SCREEN, WORLD: bad_world, DISPLAY_TASK: objects})

    def test_incomplete_or_invalid_room_pair_is_rejected(self):
        room, doors = _room_pair()
        for tasks in (
            {SCREEN: _SCREEN, ROOM_TASK: room},
            {SCREEN: _SCREEN, DOOR_TASK: doors},
        ):
            with self.subTest(tasks=sorted(tasks)), \
                    self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                project(_UID, tasks)
        bad_doors = deepcopy(doors)
        bad_doors.labels["room"]["doors"][0]["slot"] = 1
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            project(_UID, {SCREEN: _SCREEN, ROOM_TASK: room, DOOR_TASK: bad_doors})


class _CheckedGroupTests(TestCase):
    def test_room_explanation_is_retained_only_on_a_valid_type_leaf(self):
        tasks = checked_tasks()
        pointer = "/room/room_type_id"
        leaf = LeafConclusion("VALUE", "AL-ROOM-04", "visible tutorial strokes")
        tasks[ROOM_TASK].leaves[pointer] = leaf
        item, = (p for p in project_checked_groups(_UID, tasks) if p.view == "E")
        self.assertEqual(item.supervision.leaves[pointer], leaf)
        for bad in (LeafConclusion("VALUE", "AL-ROOM-04", " "),
                    LeafConclusion("VALUE", "AL-ROOM-01", "wrong rule"),
                    LeafConclusion("UNK", "AL-ROOM-04", "undetermined")):
            tasks[ROOM_TASK].leaves[pointer] = bad
            with self.subTest(leaf=bad), self.assertRaisesRegex(ReplayError, "AL-ROOM-01"):
                project_checked_groups(_UID, tasks)

    def test_mixed_bomb_and_projectile_require_the_measured_door(self):
        lanes = _dry_proof(1)["world"]
        lanes["bomb"] = [(281, 150, 315, 192)]
        lanes["projectile"] = [(472, 170, 496, 194)]
        tasks = {SCREEN: _SCREEN, WORLD: basic_world._detector(lanes),
                 ROOM_GEOMETRY_TASK: basic_room._geometry_projection(),
                 DOOR_TASK: single_door(1)}
        self.assertEqual(project(_UID, tasks)[1].subject, "room_geometry")
        tasks[DOOR_TASK] = single_door(0)
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            project(_UID, tasks)

    def test_incomplete_dry_proof_cannot_supply_an_empty_world(self):
        proof = _dry_proof(1)
        for change in ([], {}, {"empty_stack": proof["empty_stack"]},
                       *({**proof, "walls": value} for value in (
                           {}, None, {"walls": None}, {"walls": [None] * 4}, {"walls": [{}] * 4})),
                       {**proof, "single_door": (7, True)}):
            with self.subTest(change=change), self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
                basic_world.check_dry_inventory(proof["world"], 1, proof=change)
        for slot in (False, -1, 4, 1.0, None):
            with self.subTest(slot=slot), self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
                basic_world.check_dry_inventory(proof["world"], slot, proof=proof)

    def test_requires_every_required_task_and_rejects_extra_tasks(self):
        tasks = checked_tasks()
        self.assertEqual(
            [item.view for item in project_checked_groups(_UID, tasks)],
            ["B", "E", *(["A"] * 8), "D", "D"],
        )
        for task in (DOOR_TASK, *HUD_TASKS):
            missing = deepcopy(tasks)
            missing.pop(task)
            with self.subTest(missing=task), \
                    self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                project_checked_groups(_UID, missing)

        for key, value in (
            ("TG-7B-PICKUP-CHEST-PEDESTAL", _objects()),
            ("TG-UNKNOWN", _SCREEN),
            ("TG-UNKNOWN", "not-task-labels"),
        ):
            extra = deepcopy(tasks)
            extra[key] = value
            with self.subTest(key=key, value_type=type(value).__name__), \
                    self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                project_checked_groups(_UID, extra)

    def test_valid_single_door_with_geometry_only_produces_masked_e(self):
        for slot, displays in ((0, False), (1, False), (2, False), (3, False), (3, True)):
            tasks = _dry_tasks(slot, displays=displays)
            result = project_checked_groups(_UID, tasks)
            with self.subTest(slot=slot, displays=displays):
                self.assertEqual(
                    [item.view for item in result],
                    ["B", "E", *(["A"] * 8), *(["D"] * (3 if displays else 0))],
                )
                self.assertEqual(result[1].subject, "room_geometry")
                self.assertNotIn("room_type_id", result[1].supervision.labels["room"])
                self.assertEqual(result[1].supervision.labels["room"]["doors"],
                                 tasks[DOOR_TASK].labels["room"]["doors"])
                self.assertEqual(result[0].supervision, tasks[WORLD])
                self.assertEqual(
                    [item.subject for item in result if item.view == "D"],
                    ["pedestal-0", "pedestal-1", "pedestal-2"] if displays else [],
                )

    def test_single_door_cannot_be_paired_with_another_measured_world(self):
        for slot, other in ((0, 1), (1, 3), (3, 0), (2, 1)):
            tasks = _dry_tasks(slot)
            tasks[WORLD] = _dry_tasks(other)[WORLD]
            with self.subTest(slot=slot), self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
                project_checked_groups(_UID, tasks)
        tasks = _dry_tasks(2)
        proof = _dry_proof(2)
        proof["world"]["projectile"] = [(143, 52, 167, 74)]
        tasks[WORLD] = basic_world.world_labels(WORLD, proof)
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            project_checked_groups(_UID, tasks)
        tasks = _dry_tasks(0)
        tasks[WORLD] = _world_labels()
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            project_checked_groups(_UID, tasks)
        pair = _world_proof(pedestals.BOXES)
        pair["world"]["player"] = _dry_proof(3)["world"]["player"]
        tasks = _dry_tasks(3)
        tasks[WORLD] = basic_world.world_labels(WORLD, pair)
        tasks[DISPLAY_TASK] = _objects()
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            project_checked_groups(_UID, tasks)

    def test_rejected_6a_still_rejects_bad_single_door_slot_box_or_state(self):
        tasks = _dry_tasks(0)
        single = tasks[DOOR_TASK]
        mutations = (
            ("slot", lambda d: d.labels["room"]["doors"][0].update(slot=1)),
            ("box", lambda d: d.labels["room"]["doors"][0]["box"].update(
                x_min=28 / 854)),
            ("type", lambda d: d.labels["room"]["doors"][0].update(type="curse")),
            ("state", lambda d: d.labels["room"]["doors"][0].update(state="open")),
            ("extra door", lambda d: d.labels["room"]["doors"].append(
                deepcopy(d.labels["room"]["doors"][0]))),
        )
        for name, mutate in mutations:
            doors = deepcopy(single)
            mutate(doors)
            bad = deepcopy(tasks)
            bad[DOOR_TASK] = doors
            with self.subTest(name=name), \
                    self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
                project_checked_groups(_UID, bad)

    def test_declined_display_keeps_b_and_checks_target_and_empty_siblings(self):
        tasks = checked_tasks()
        del tasks[DISPLAY_TASK]
        result = project_checked_groups(_UID, tasks)
        self.assertEqual(
            [item.view for item in result],
            ["B", "E", *(["A"] * 8)],
        )
        self.assertEqual(result[0].supervision, tasks[WORLD])

        missing_target = deepcopy(tasks)
        missing_target[WORLD] = _world_labels()
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            project_checked_groups(_UID, missing_target)

        empty_world = _world_labels()
        empty_objects = basic_world.expected_labels(
            pedestals.TASK, empty_world.labels)
        empty_tasks = deepcopy(tasks)
        empty_tasks[WORLD] = empty_world
        empty_tasks[DISPLAY_TASK] = empty_objects
        self.assertEqual(
            [item.view for item in project_checked_groups(_UID, empty_tasks)],
            ["B", "E", *(["A"] * 8)],
        )
        for name, mutate in (
            ("extra sibling array", lambda o: o.labels["scene_objects"][
                "pickups"].append({"box": {}})),
            ("wrong sibling leaf", lambda o: o.leaves.update({
                "/scene_objects/pickups": LeafConclusion("VALUE", "AL-OBJ-03")})),
        ):
            bad_objects = deepcopy(empty_objects)
            mutate(bad_objects)
            bad = deepcopy(empty_tasks)
            bad[DISPLAY_TASK] = bad_objects
            with self.subTest(sibling=name), \
                    self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                project_checked_groups(_UID, bad)


class _DisplayRuleTests(TestCase):
    def test_labeler_and_validator_measure_independently(self):
        proof = _world_proof(pedestals.BOXES)
        prove = Mock(side_effect=lambda evidence, replay: deepcopy(proof))
        rule = display_rule(prove)
        self.assertIs(type(rule), TaskRule)
        self.assertIsNot(rule.new_labeler(), rule.new_labeler())
        evidence = SimpleNamespace(row={"frame_uid": _UID})
        replay = _FakeReplay(_accepted_replay().steps * 2)
        labeler = rule.new_labeler()
        result = labeler(evidence, replay)
        self.assertEqual(result, _objects())
        self.assertEqual(prove.call_count, 1)
        leaves = rule.validator(evidence, replay, deepcopy(result))
        self.assertEqual(prove.call_count, 2)
        self.assertEqual(leaves, frozenset(result.leaves))

        # A changed second measurement must reject the old result rather than
        # replaying its labels or consulting its leaf keys.
        swapped = ((250, 111, 304, 199), (483, 103, 537, 199))
        swapped_proof = _world_proof(swapped)
        changed_prove = Mock(side_effect=[deepcopy(proof), deepcopy(swapped_proof)])
        changed_replay = _FakeReplay(
            _accepted_replay().steps + [[("item-2", _outside())], [("item-1", _outside())]])
        changed_rule = display_rule(changed_prove)
        old = changed_rule.new_labeler()(evidence, changed_replay)
        self.assertEqual([row["item_id"] for row in old.labels["scene_objects"]["pedestal_items"]],
                         [1, 2])
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            changed_rule.validator(evidence, changed_replay, deepcopy(old))
        self.assertEqual(changed_prove.call_count, 2)

        tampered = deepcopy(old)
        tampered.leaves.pop("/scene_objects/pickups")
        fresh_prove = Mock(side_effect=lambda evidence, replay: deepcopy(proof))
        fresh_replay = _FakeReplay(_accepted_replay().steps)
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            display_rule(fresh_prove).validator(evidence, fresh_replay, tampered)

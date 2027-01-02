from isaacvision.gym.bridge.actions import BASE_ACTIONS, CANDIDATES, CTRL, ESC, MOVE
from isaacvision.pretrain.scenario.permissions import permissions


def test_task_groups_use_model_order_and_never_include_escape():
    assert permissions(("move",)) == MOVE
    assert permissions(("shoot", "move")) == BASE_ACTIONS
    assert permissions(("Ctrl", "move")) == MOVE + tuple(CTRL | m for m in MOVE)
    all_groups = ("move", "shoot", "Ctrl", "E", "Space", "Q")
    assert permissions(all_groups) == tuple(m for m in CANDIDATES if m != ESC)
